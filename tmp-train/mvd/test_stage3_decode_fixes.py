"""Focused CPU unit tests for Stage3-Fix-1 (C2.1..C2.5 decode/grammar/verifier fixes)."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import bar_kv_rewind as bkr
import bekern_full
import decode_flags as DF
import dual_verifier as dv
import eval_uni_suite31 as E
import grammar


# ---------------------------------------------------------------------------
# C2.1: _NON_TEXT_STRUCT_TAGS completeness (<pickup>, <inst-change>)
# ---------------------------------------------------------------------------


def test_c2_1_non_text_struct_tags_covers_full_vocab_and_does_not_trap_state():
    angle_toks = [t for t in bekern_full.FULL_VOCAB if t.startswith("<") and t.endswith(">")]
    non_text = [
        t
        for t in angle_toks
        if t not in bekern_full.TEXT_SPAN_OPEN_TOKENS and not t.startswith("<schema:")
    ]
    missing = [t for t in non_text if t not in DF._NON_TEXT_STRUCT_TAGS]
    assert missing == [], f"Missing non-text struct tags: {missing}"
    assert "<pickup>" in DF._NON_TEXT_STRUCT_TAGS
    assert "<inst-change>" in DF._NON_TEXT_STRUCT_TAGS

    st = DF.DecodeGuardState(DF.DecodeGuardConfig(header_staff_cap_margin=1))
    st.update("<schema:full>")
    st.update("<pickup>")
    assert st.in_text_span is False
    st.update("<inst-change>")
    assert st.in_text_span is False
    st.update("C")
    assert st.sys_has_note is True
    st.update("bar")
    assert st.last_tok_is_barline is True


# ---------------------------------------------------------------------------
# C2.2: bar_kv_rewind DecodeGuardState constructor kwargs
# ---------------------------------------------------------------------------


def test_c2_2_bar_kv_rewind_instantiates_decode_guard_state_cleanly():
    vocab_size = len(bekern_full.FULL_VOCAB)
    bos_id = bekern_full.FULL_TOKEN_TO_ID["<bos>"]
    eos_id = bekern_full.FULL_TOKEN_TO_ID["<eos>"]

    class _DummyCfg:
        def __init__(self) -> None:
            self.vocab_size = vocab_size
            self.bekern_full = False
            self.mode_gate_conf_thresh = 0.0

        def resolved_bos_id(self) -> int:
            return bos_id

        def resolved_eos_id(self) -> int:
            return eos_id

    class _DummyModel:
        def __init__(self) -> None:
            self.cfg = _DummyCfg()
            self.tok_emb_text = None
            self.lm_head_text = None
            self.text_mode_gate = None

        def encode_image(self, images: torch.Tensor, return_aux: bool = True):
            mem = torch.zeros((1, 4, 8), dtype=torch.float32)
            aux = {"sys_count_pred": torch.tensor([3.0], dtype=torch.float32)}
            return mem, aux, {"coord_feat": None}

        def precompute_cross_kv(self, mem: torch.Tensor, coord_feat=None):
            return [(torch.zeros((1, 1, 0, 8)), torch.zeros((1, 1, 0, 8)))]

        def _decode_tokens_impl(self, cur_t, **kwargs):
            logits = torch.full((1, 1, vocab_size), -10.0, dtype=torch.float32)
            logits[0, 0, eos_id] = 10.0
            past = kwargs.get("past_kvs")
            return logits, None, None, None, past

    dummy_model = _DummyModel()
    guard_cfg = DF.DecodeGuardConfig(max_sys_overrun=1, max_in_sys_measure_repeat=3)
    seq, info = bkr.generate_with_bar_kv_rewind(
        dummy_model,
        torch.zeros((1, 3, 16, 16)),
        max_len=16,
        use_grammar=False,
        cfg=bkr.BarRewindConfig(enabled=False),
        decode_guard_cfg=guard_cfg,
    )
    assert seq.shape[0] == 1
    assert int(seq[0, -1].item()) == eos_id
    assert isinstance(info, dict)


# ---------------------------------------------------------------------------
# C2.3: truncate_duplicate_trailing_systems (Layer-3 trailing text + Case 3)
# ---------------------------------------------------------------------------


def _make_bar(step: str) -> list[str]:
    return ["voice-1", "quarter", step, "4", "quarter", step, "4", "half", step, "4", "bar"]


def test_c2_3_truncate_dup_trailing_skips_trailing_layer3_text_span():
    sys_body = ["clef-G-2", "key+0", "time-4-4"] + _make_bar("C") + _make_bar("D")
    sys1 = sys_body + ["<sys_lyr>", "H", "e", "l", "l", "o", "</text_span>"]
    sys2 = list(sys_body)
    toks = sys1 + ["<sys>"] + sys2
    cleaned = E.truncate_duplicate_trailing_systems(toks)
    assert cleaned == sys1


def test_c2_3_case3_restricted_to_adjacent_and_len_ge_16():
    # Non-adjacent earlier short motif (idx=0) must NOT be deleted when last (idx=2)
    # starts with the same motif and is longer.
    sys0 = ["clef-G-2", "key+0", "time-4-4"] + _make_bar("C") + _make_bar("D")  # body len=22
    sys1 = ["clef-G-2", "key+0", "time-4-4"] + _make_bar("E") + _make_bar("F")  # distinct middle
    sys2 = sys0 + _make_bar("G") + _make_bar("A")  # longer continuation of sys0
    toks_non_adj = sys0 + ["<sys>"] + sys1 + ["<sys>"] + sys2
    assert E.truncate_duplicate_trailing_systems(toks_non_adj) == toks_non_adj

    # Adjacent short chunk (len(prev_body) < 16) must NOT be deleted by Case 3.
    short_prev = ["clef-G-2", "key+0", "time-4-4"] + _make_bar("C")  # body len=11 < 16
    longer_last = short_prev + _make_bar("D")
    toks_short = short_prev + ["<sys>"] + longer_last
    assert E.truncate_duplicate_trailing_systems(toks_short) == toks_short

    # Adjacent longer repeat with len(prev_body) >= 16 DOES drop earlier & preserve <schema:full>.
    prev_long = ["<schema:full>", "clef-G-2", "key+0", "time-4-4"] + _make_bar("C") + _make_bar("D")
    last_longer = ["clef-G-2", "key+0", "time-4-4"] + _make_bar("C") + _make_bar("D") + _make_bar("E")
    toks_adj = prev_long + ["<sys>"] + last_longer
    cleaned = E.truncate_duplicate_trailing_systems(toks_adj)
    assert cleaned == ["<schema:full>"] + last_longer


# ---------------------------------------------------------------------------
# C2.4(d): inline-clef 3+-staff Bar 1 must not be amputated
# ---------------------------------------------------------------------------


def test_c2_4d_inline_clef_multistaff_bar1_not_amputated():
    cfg = DF.DecodeGuardConfig(header_staff_cap_margin=1)
    st = DF.DecodeGuardState(cfg)
    # Legacy inline-clef 4-staff score: only 1 clef seen before first note C.
    st.update("clef-G-2")
    st.update("key+0")
    st.update("time-4-4")
    assert st.cur_sys_staff_defs == 0
    assert st.sys1_staves == 0
    assert st.effective_max_staves_per_measure() is None

    # All 4 staves in Bar 1 pass with zero suppression.
    for _ in range(3):
        st.update("C")
        assert st.should_suppress_staff() is False
        st.update("<staff>")
        st.update("clef-G-2")
    st.update("C")
    assert st.cur_measure_staves == 4
    assert st.should_suppress_staff() is False

    # Closing Bar 1 locks sys1_staves=4 -> cap engages at 4 + 1 = 5 for Bar 2+.
    st.update("bar")
    assert st.sys1_staves == 4
    assert st.effective_max_staves_per_measure() == 5


# ---------------------------------------------------------------------------
# C2.4(a/b): allow_sys fallback to eos_id & needs_expected_sys_count
# ---------------------------------------------------------------------------


def test_c2_4a_allow_sys_false_falls_back_to_eos_boost_on_loop_breaks():
    # 1. Consecutive pure-rest bar loop break
    cfg_rest = DF.DecodeGuardConfig(max_consec_rest_bars=2, consec_rest_loop_break_boost=30.0)
    st_rest = DF.DecodeGuardState(cfg_rest, expected_sys_count=4.0, expected_from_sys_count_pred=True)
    for _ in range(2):
        st_rest.update("bar-rest")
        st_rest.update("bar")
    assert st_rest.should_break_consec_rest_bar_loop() is True

    pens_allow = st_rest.logit_penalties(eos_id=2, sys_id=181, allow_sys=True)
    assert pens_allow.get(181) == -30.0
    assert 2 not in pens_allow

    pens_deny = st_rest.logit_penalties(eos_id=2, sys_id=181, allow_sys=False)
    assert pens_deny.get(2) == -30.0
    assert 181 not in pens_deny

    # 2. In-system measure repeat loop break + _apply_decode_guard_logits forwarding
    cfg_rep = DF.DecodeGuardConfig(max_in_sys_measure_repeat=2, in_sys_loop_break_boost=30.0)
    st_rep = DF.DecodeGuardState(cfg_rep, expected_sys_count=4.0, expected_from_sys_count_pred=True)
    for _ in range(2):
        for tok in ("quarter", "C", "4", "quarter", "D", "4", "bar"):
            st_rep.update(tok)
    assert st_rep.should_break_in_sys_measure_loop() is True

    logits = torch.zeros(200)
    adj_allow = E._apply_decode_guard_logits(
        logits, st_rep, eos_id=2, rest_ids=(), sys_id=181, allow_sys=True
    )
    assert float(adj_allow[181].item()) == 30.0
    assert float(adj_allow[2].item()) == 0.0

    adj_deny = E._apply_decode_guard_logits(
        logits, st_rep, eos_id=2, rest_ids=(), sys_id=181, allow_sys=False
    )
    assert float(adj_deny[2].item()) == 30.0
    assert float(adj_deny[181].item()) == 0.0


def test_c2_4b_max_in_sys_measure_repeat_sets_needs_expected_sys_count():
    cfg = DF.DecodeGuardConfig(max_in_sys_measure_repeat=3)
    assert cfg.needs_expected_sys_count is True
    assert DF.DecodeGuardConfig(max_in_sys_measure_repeat=0).needs_expected_sys_count is False


# ---------------------------------------------------------------------------
# C2.5(a/b/c): grammar.TAB_CLEFS, dual_verifier text tags & MAX_SYSTEMS
# ---------------------------------------------------------------------------


def test_c2_5a_tab_clefs_includes_clef_t_variants_and_aliases():
    for clef in ("clef-T-2", "clef-T-4", "clef-T-5", "clef-T-6", "clef-TAB-4", "clef-TAB-5", "clef-TAB-6"):
        assert clef in grammar.TAB_CLEFS

    vm = dict(grammar._T)
    next_id = max(vm.values()) + 1
    for clef in ("clef-T-2", "clef-T-4", "clef-T-5", "clef-T-6"):
        if clef not in vm:
            vm[clef] = next_id
            next_id += 1

    st = grammar.PrefixState(strict=False, allow_percussion_tab=True, vocab_map=vm)
    allow, _ = st.allowed()
    for clef in ("clef-T-2", "clef-T-4", "clef-T-5", "clef-T-6"):
        assert vm[clef] in allow
    st.step("clef-T-6")


def test_c2_5b_dual_verifier_count_chunk_measures_skips_legacy_txt_and_lyr():
    base = ["clef-G-2", "key+0", "time-4-4", "quarter", "C", "4", "bar"]
    with_txt = base + ["<txt>", "Fine", "</txt>"]
    with_lyr = base + ["<lyr>", "la", "la", "</txt>"]
    with_l3 = base + ["<sys_lyr>", "l", "a", "</text_span>"]
    assert dv._count_chunk_measures(base) == 1
    assert dv._count_chunk_measures(with_txt) == 1
    assert dv._count_chunk_measures(with_lyr) == 1
    assert dv._count_chunk_measures(with_l3) == 1


def test_c2_5c_detect_sys_loop_default_matches_grammar_max_systems():
    sig = inspect.signature(dv.detect_sys_loop)
    assert sig.parameters["max_systems"].default == grammar.MAX_SYSTEMS
    assert grammar.MAX_SYSTEMS == 24

    def _distinct_systems(n: int) -> list[str]:
        toks: list[str] = []
        steps = ("C", "D", "E", "F", "G", "A", "B")
        for i in range(n):
            if i > 0:
                toks.append("<sys>")
            toks.extend(["clef-G-2", "quarter", steps[i % 7], str(2 + (i // 7)), "bar"])
        return toks

    assert dv.detect_sys_loop(_distinct_systems(24)) is False
    assert dv.detect_sys_loop(_distinct_systems(25)) is True

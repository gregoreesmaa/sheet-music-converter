"""Fast CPU unit tests for EXP-INF-04 (Bug 1 bekern-full parser + Bug 2 grammar/text-span sampling)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple

import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
for p in (THIS_DIR, MVD_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bekern_full as bf
import eval_uni_suite31 as E
import run_exp_inf04 as inf04


def _sample_clean_bekern_full_tokens() -> List[str]:
    return (
        "<schema:full> <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 "
        "voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar "
        "voice-1 half G 4 half A 4 bar "
        "voice-1 whole B 4 bar "
        "<sys> "
        "<part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 "
        "voice-1 quarter C 5 quarter B 4 quarter A 4 quarter G 4 bar "
        "voice-1 half F 4 half E 4 bar "
        "voice-1 whole C 4 bar"
    ).split()


def test_clean_bekern_full_parses_and_does_not_false_trigger() -> None:
    cfg = inf04.load_config(inf04.DEFAULT_CONFIG_PATH)
    toks = _sample_clean_bekern_full_tokens()

    parse_ok, n_notes, n_valid, n_int = inf04.walk_parse_and_meter_compat(toks)
    assert parse_ok is True
    assert n_notes == 14
    assert n_int >= 2
    assert n_valid == n_int

    rep_ratio, consec_rest, rest_frac = inf04.compute_repeat_and_rest_stats(toks)
    assert rep_ratio == 0.0
    assert consec_rest == 0
    assert rest_frac == 0.0

    cand = inf04.CandidateEval(
        name="pass1",
        toks=toks,
        hyp_toks=toks,
        hit_eos=True,
        mean_logprob=-0.04,
        emitted_sys=2,
        sys_count_pred=2.0,
        parse_ok=parse_ok,
        rust_compile_ok=True,
        n_notes=n_notes,
        r_meter=float(n_valid) / float(n_int),
        n_interior_bars=n_int,
        repeat_ratio=rep_ratio,
        consec_rest_bars=consec_rest,
        rest_bar_frac=rest_frac,
        loop_detected=False,
        decode_warnings_total=0,
        is_empty_abstention=False,
        used_dewarp=True,
    )
    should_trig, reasons = inf04.check_hard_failure_triggers(cand, cfg)
    assert not should_trig, f"Clean bekern-full page false-triggered: {reasons}"


def test_hard_failure_triggers_on_broken_bekern_full_or_rest_loop() -> None:
    cfg = inf04.load_config(inf04.DEFAULT_CONFIG_PATH)

    # Unclosed text span -> parse_ok=False
    broken = "<schema:full> <part> <part_name> Piano <staff-def> clef-G-2 quarter C 4 bar".split()
    parse_ok, _, _, _ = inf04.walk_parse_and_meter_compat(broken)
    assert parse_ok is False

    # Consecutive rest bars in bekern-full detected as rest loop
    rest_loop = (
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 "
        "voice-1 bar-rest bar voice-1 bar-rest bar voice-1 bar-rest bar voice-1 bar-rest bar-end"
    ).split()
    _, consec_rest, rest_frac = inf04.compute_repeat_and_rest_stats(rest_loop)
    assert consec_rest >= 4
    assert rest_frac > 0.8

    bad_cand = inf04.CandidateEval(
        name="pass1",
        toks=broken,
        hyp_toks=broken,
        hit_eos=False,
        mean_logprob=-0.40,
        emitted_sys=1,
        sys_count_pred=4.0,
        parse_ok=False,
        rust_compile_ok=False,
        n_notes=1,
        r_meter=0.0,
        n_interior_bars=0,
        repeat_ratio=0.0,
        consec_rest_bars=0,
        rest_bar_frac=0.0,
        loop_detected=False,
        decode_warnings_total=0,
        is_empty_abstention=False,
        used_dewarp=True,
    )
    should_trig, reasons = inf04.check_hard_failure_triggers(bad_cand, cfg)
    assert should_trig is True
    assert "no_eos" in reasons
    assert "parse_or_compile_fail" in reasons


def test_sample_constrained_token_strictly_obeys_allowed_mask() -> None:
    vocab_size = bf.FULL_VOCAB_SIZE
    logits = torch.full((vocab_size,), 1000.0)
    allowed = [10, 25, 42]
    logits[10] = 0.5
    logits[25] = 0.8
    logits[42] = 0.2
    gen = torch.Generator(device="cpu").manual_seed(123)
    for _ in range(30):
        tok = inf04._sample_constrained_token(
            logits, allowed, temperature=0.70, top_p=0.92, generator=gen
        )
        assert tok in allowed, f"Sampled disallowed token {tok} not in {allowed}"


class _DummyBekernFullModel:
    """Minimal CPU mock that steers through a valid bekern-full sequence with a text span."""

    def __init__(self, target_ids: List[int], vocab_size: int) -> None:
        self.cfg = SimpleNamespace(bekern_full=True, vocab_size=vocab_size, mode_gate_conf_thresh=0.70)
        self.target_ids = list(target_ids)
        self.step_idx = 0
        self.text_mode_gate = None

    def decode_tokens(
        self,
        cur_ids: torch.Tensor,
        *,
        memory: Any = None,
        return_mtp: bool = False,
        past_kvs: Any = None,
        use_cache: bool = True,
        coord_feat: Any = None,
    ) -> Tuple[torch.Tensor, None, List[int]]:
        logits = torch.full((1, 1, self.cfg.vocab_size), -20.0)
        if self.step_idx < len(self.target_ids):
            logits[0, 0, self.target_ids[self.step_idx]] = 20.0
        self.step_idx += 1
        return logits, None, [self.step_idx]

    @staticmethod
    def _slice_mem_batch(mem: Any, b: int) -> Any:
        return mem

    @staticmethod
    def _slice_past_kvs_batch(past_kvs: Any, b: int) -> Any:
        return past_kvs

    @staticmethod
    def _decode_utf8_text_span(
        mem_b: Any,
        coord_b: Any,
        *,
        max_len: Optional[int] = None,
        past_kvs_b: Any = None,
        open_tok_id: int = 0,
    ) -> List[int]:
        return list(b"Piano")


def test_sample_from_memory_grammar_and_text_span_constrained() -> None:
    vocab_size = bf.FULL_VOCAB_SIZE
    bos_id, _, eos_id, pad_id, _, id_to_tok = E._vocab_spec(vocab_size)
    tok_to_id = {v: k for k, v in id_to_tok.items()}

    # Sequence includes <part_name> (triggers _decode_utf8_text_span + forced </text_span>!)
    # Note: the mock does NOT even need to predict </text_span>; _sample_from_memory forces it!
    target_toks = [
        "<schema:full>", "<part>", "<part_name>",
        # step after <part_name> is forced to </text_span> by _sample_from_memory
        "<staff-def>", "clef-G-2", "key+0", "time-4-4",
        "voice-1", "whole", "C", "4", "bar",
    ]
    # Insert a placeholder at index 3 (consumed by decode_tokens on the forced </text_span> step)
    target_ids = [tok_to_id[t] for t in target_toks[:3]] + [0] + [tok_to_id[t] for t in target_toks[3:]] + [eos_id]

    model = _DummyBekernFullModel(target_ids=target_ids, vocab_size=vocab_size)
    mem = torch.zeros((1, 4, 8), dtype=torch.float32)

    out_ids, mean_lp, text_spans = inf04._sample_from_memory(
        model,
        mem,
        max_len=64,
        temperature=0.70,
        top_p=0.92,
        seed=101,
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        vocab_size=vocab_size,
        use_bf16=False,
        use_grammar=True,
        strict_grammar=False,
    )
    assert eos_id in out_ids[1:], f"Expected EOS in rollout: {out_ids}"
    assert text_spans == [list(b"Piano")]
    decoded = E.decode_uni_compat(out_ids, vocab_size=vocab_size, skip_special=True, text_spans=text_spans)
    assert "Piano" in decoded
    parse_ok, n_notes, _, _ = inf04.walk_parse_and_meter_compat(decoded)
    assert parse_ok is True and n_notes == 1

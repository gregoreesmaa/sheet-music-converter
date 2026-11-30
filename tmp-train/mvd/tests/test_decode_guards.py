"""Fast CPU unit tests for D1-04 active decode guards (early-EOS suppression & all-rest gate)."""

from __future__ import annotations

import pathlib
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pytest
import torch

MVD_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import decode_flags as df  # noqa: E402
import eval_uni_suite31 as ev  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: tiny deterministic mock model for end-to-end decode loop tests
# ---------------------------------------------------------------------------


class _ScriptedMockModel:
    """Minimal KV-cached UniOMR-compatible mock model with scripted step logits."""

    def __init__(
        self,
        vocab_size: int,
        step_logits_fn: Any,
        sys_count_pred: Optional[float] = None,
    ) -> None:
        self.cfg = SimpleNamespace(vocab_size=int(vocab_size))
        self.mtp_heads: List[Any] = []
        self._step_logits_fn = step_logits_fn
        self._sys_count_pred = sys_count_pred

    def encode_image(
        self,
        images: torch.Tensor,
        keep_ratio_override: Optional[float] = None,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any], Dict[str, Any]]:
        B = int(images.shape[0])
        mem = torch.zeros((B, 4, 8), dtype=torch.float32, device=images.device)
        aux: Dict[str, Any] = {}
        if return_aux and self._sys_count_pred is not None:
            aux["sys_count_pred"] = torch.full(
                (B,), float(self._sys_count_pred), dtype=torch.float32, device=images.device
            )
        return mem, aux, {}

    def decode_tokens(
        self,
        cur_ids: torch.Tensor,
        memory: Any = None,
        return_mtp: bool = False,
        past_kvs: Any = None,
        use_cache: bool = True,
        coord_feat: Any = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]]:
        B, T = cur_ids.shape
        device = cur_ids.device
        prev_len = int(past_kvs[0][0][0].shape[2]) if past_kvs is not None else 0
        logits = torch.full((B, T, self.cfg.vocab_size), -20.0, dtype=torch.float32, device=device)
        for b in range(B):
            for t in range(T):
                step = prev_len + t
                last_tok = int(cur_ids[b, t].item())
                self._step_logits_fn(logits[b, t], step, last_tok)
        new_len = prev_len + T
        k_self = torch.zeros((B, 1, new_len, 4), dtype=torch.float32, device=device)
        v_self = torch.zeros((B, 1, new_len, 4), dtype=torch.float32, device=device)
        k_cross = torch.zeros((B, 1, 4, 4), dtype=torch.float32, device=device)
        v_cross = torch.zeros((B, 1, 4, 4), dtype=torch.float32, device=device)
        return logits, [], [((k_self, v_self), (k_cross, v_cross))]


# ---------------------------------------------------------------------------
# 1. Pure unit tests: Early-EOS suppression triggers & non-triggers
# ---------------------------------------------------------------------------


def test_early_eos_guard_triggers_when_sys_gap_and_short_tokens() -> None:
    cfg = df.DecodeGuardConfig(
        suppress_early_eos=True,
        eos_penalty=8.0,
        eos_min_sys_gap=2,
        eos_min_tokens_per_sys=28,
    )
    st = df.DecodeGuardState(cfg, expected_sys_count=6.0)
    # Emit 1 system of 10 tokens (emitted_systems=1, gap=5 >= 2, n_tokens=10 < 168)
    for tok in ("clef-G-2", "key+0", "time-4-4", "voice-1", "quarter", "C", "4", "bar"):
        st.update(tok)
    assert st.emitted_systems == 1
    assert st.should_suppress_eos() is True
    pens = st.logit_penalties(eos_id=99)
    assert pens == {99: 8.0}
    assert st.early_eos_suppressions == 1

    # Even after emitting system 2 (<sys>), gap=4 >= 2 and n_tokens < 168 -> still triggers
    st.update("<sys>")
    st.update("clef-G-2")
    assert st.emitted_systems == 2
    assert st.should_suppress_eos() is True


def test_early_eos_guard_non_triggers_near_completion_or_long_output_or_single_sys() -> None:
    cfg = df.DecodeGuardConfig(
        suppress_early_eos=True,
        eos_penalty=8.0,
        eos_min_sys_gap=2,
        eos_min_tokens_per_sys=20,
    )
    # Case A: near completion (5 of 6 systems emitted -> gap = 1 < 2)
    st_near = df.DecodeGuardState(cfg, expected_sys_count=6.0)
    st_near.update("clef-G-2")
    for _ in range(4):
        st_near.update("<sys>")
    assert st_near.emitted_systems == 5
    assert st_near.should_suppress_eos() is False
    assert st_near.logit_penalties(eos_id=99) == {}

    # Case B: token length >= floor (expected 4 sys -> floor 80 tokens, emitted 85)
    st_long = df.DecodeGuardState(cfg, expected_sys_count=4.0)
    for _ in range(85):
        st_long.update("quarter")
    assert st_long.emitted_systems == 1
    assert st_long.should_suppress_eos() is False

    # Case C: single-system strip (expected 1.0 -> gap 0 < 2)
    st_strip = df.DecodeGuardState(cfg, expected_sys_count=1.0)
    st_strip.update("clef-G-2")
    assert st_strip.should_suppress_eos() is False

    # Case D: disabled (default)
    st_off = df.DecodeGuardState(df.DecodeGuardConfig(), expected_sys_count=6.0)
    st_off.update("clef-G-2")
    assert st_off.should_suppress_eos() is False


def test_visual_sys_count_estimator_counts_bands_and_blank_zero() -> None:
    # Blank white page -> 0 systems
    blank = torch.ones((1, 3, 256, 200), dtype=torch.float32)
    assert ev._estimate_visual_sys_count(blank) == [0.0]

    # Synthetic 4-system page: 4 dark horizontal bands separated by white gaps
    page = torch.ones((1, 3, 400, 300), dtype=torch.float32)
    for y0 in (40, 130, 220, 310):
        page[:, :, y0 : y0 + 24, 20:280] = 0.2
    counts = ev._estimate_visual_sys_count(page)
    assert counts == [4.0]


# ---------------------------------------------------------------------------
# 2. Pure unit tests: All-rest hallucination gate triggers & non-triggers
# ---------------------------------------------------------------------------


def test_all_rest_decode_guard_triggers_only_on_noteless_systems() -> None:
    cfg = df.DecodeGuardConfig(
        all_rest_gate=True,
        all_rest_max_bars=3,
        all_rest_penalty=10.0,
    )
    st = df.DecodeGuardState(cfg)
    for tok in ("clef-G-2", "key+0", "time-4-4"):
        st.update(tok)
    assert st.should_suppress_rest() is False

    # 2 rest bars -> below threshold (3)
    st.update("bar-rest")
    st.update("bar")
    st.update("bar-rest")
    st.update("bar")
    assert st.should_suppress_rest() is False

    # 3rd rest bar with zero pitched notes -> triggers!
    st.update("bar-rest")
    assert st.should_suppress_rest() is True
    pens = st.logit_penalties(eos_id=99, rest_ids=(50, 51))
    assert pens == {50: 10.0, 51: 10.0}
    assert st.all_rest_suppressions == 1

    # Once a real pitched note appears in the system, guard disengages
    st.update("quarter")
    st.update("C")
    st.update("4")
    assert st.sys_has_note is True
    assert st.should_suppress_rest() is False
    assert st.logit_penalties(eos_id=99, rest_ids=(50, 51)) == {}

    # Next system resets state cleanly
    st.update("<sys>")
    assert st.sys_has_note is False
    assert st.sys_rest_bars == 0
    assert st.should_suppress_rest() is False


def test_filter_all_rest_systems_drops_margin_hallucinations_preserves_real_music() -> None:
    # Real music system (has pitched note + rest bar) + hallucinated margin system (pure all-rest)
    real_sys = (
        "clef-G-2 key+0 time-4-4 voice-1 quarter C 4 quarter D 4 bar "
        "bar-rest bar bar-rest bar"
    ).split()
    halluc_sys = (
        "clef-G-2 key+0 time-4-4 bar-rest bar bar-rest bar bar-rest bar"
    ).split()
    stream = real_sys + ["<sys>"] + halluc_sys

    filtered, n_dropped = df.filter_all_rest_systems(stream, min_rest_bars=2)
    assert n_dropped == 1
    assert filtered == real_sys

    # Real music with 2 pitched systems -> 0 dropped, exact identity
    two_real = real_sys + ["<sys>"] + real_sys
    filtered_real, n_dropped_real = df.filter_all_rest_systems(two_real, min_rest_bars=2)
    assert n_dropped_real == 0
    assert filtered_real == two_real

    # Blank / non-music page with ONLY pure all-rest systems -> empty output
    only_rest = halluc_sys + ["<sys>"] + halluc_sys
    filtered_blank, n_dropped_blank = df.filter_all_rest_systems(only_rest, min_rest_bars=2)
    assert n_dropped_blank == 2
    assert filtered_blank == []


# ---------------------------------------------------------------------------
# 3. End-to-end decoder integration & default-OFF bit-identity tests
# ---------------------------------------------------------------------------


def test_end_to_end_early_eos_suppression_prevents_premature_stop() -> None:
    vocab_size = ev.uni_omr.VOCAB_SIZE
    _, _, eos_id, sys_id, tok_to_id, _ = ev._vocab_spec(vocab_size)
    clef_id = tok_to_id["clef-G-2"]
    key_id = tok_to_id["key+0"]
    time_id = tok_to_id["time-4-4"]
    q_id = tok_to_id["quarter"]
    c_id = tok_to_id["C"]
    oct4_id = tok_to_id["4"]
    bar_id = tok_to_id["bar"]

    # Script: system 1 is valid, then at step 7 model slightly prefers <eos> (+5.0)
    # over <sys> (+2.0). With eos_penalty=8.0, <eos> drops to -3.0 < +2.0 so <sys> wins!
    prefix = [clef_id, key_id, time_id, q_id, c_id, oct4_id, bar_id]

    def step_fn(row: torch.Tensor, step: int, last_tok: int) -> None:
        if step < len(prefix):
            row[prefix[step]] = 10.0
        elif step == len(prefix):
            row[eos_id] = 5.0
            row[sys_id] = 2.0
        else:
            # After <sys>, emit a short second system then strongly emit <eos>
            sub = step - (len(prefix) + 1)
            if sub < len(prefix):
                row[prefix[sub]] = 10.0
            else:
                row[eos_id] = 20.0  # strong genuine EOS beats penalty

    model = _ScriptedMockModel(vocab_size, step_fn, sys_count_pred=5.0)
    img = torch.ones((1, 3, 64, 64), dtype=torch.float32)

    # Default OFF: stops prematurely at step 7 (1 system)
    seq_off, _ = ev.generate_mtp_spec(
        model, img, max_len=32, use_grammar=False, return_stats=True
    )
    toks_off = ev.decode_uni_compat(seq_off[0].tolist(), vocab_size=vocab_size, skip_special=True)
    assert "<sys>" not in toks_off

    # Opt-in ON: suppresses early EOS at step 7 and continues into system 2!
    guard_cfg = df.DecodeGuardConfig(
        suppress_early_eos=True,
        eos_penalty=8.0,
        eos_min_sys_gap=2,
        eos_min_tokens_per_sys=28,
    )
    seq_on, _ = ev.generate_mtp_spec(
        model,
        img,
        max_len=32,
        use_grammar=False,
        return_stats=True,
        decode_guard_cfg=guard_cfg,
    )
    toks_on = ev.decode_uni_compat(seq_on[0].tolist(), vocab_size=vocab_size, skip_special=True)
    assert "<sys>" in toks_on
    assert len(toks_on) > len(toks_off)

    # Beam search (beam_size=2) also suppresses premature EOS
    seq_beam_on = ev.generate_beam(
        model,
        img,
        max_len=32,
        beam_size=2,
        use_grammar=False,
        decode_guard_cfg=guard_cfg,
    )
    toks_beam_on = ev.decode_uni_compat(
        seq_beam_on[0].tolist(), vocab_size=vocab_size, skip_special=True
    )
    assert "<sys>" in toks_beam_on


def test_end_to_end_all_rest_gate_breaks_bar_rest_loop() -> None:
    vocab_size = ev.uni_omr.VOCAB_SIZE
    _, _, eos_id, _, tok_to_id, _ = ev._vocab_spec(vocab_size)
    clef_id = tok_to_id["clef-G-2"]
    bar_rest_id = tok_to_id["bar-rest"]
    bar_id = tok_to_id["bar"]

    # Script: model loops `bar-rest bar bar-rest bar ...` with score +5.0 vs <eos> +1.0
    def step_fn(row: torch.Tensor, step: int, last_tok: int) -> None:
        if step == 0:
            row[clef_id] = 10.0
        elif step % 2 == 1:
            row[bar_rest_id] = 5.0
            row[eos_id] = 1.0
        else:
            row[bar_id] = 10.0

    model = _ScriptedMockModel(vocab_size, step_fn)
    img = torch.ones((1, 3, 64, 64), dtype=torch.float32)

    # Default OFF: loops until max_len=20 emitting 10 bar-rest tokens
    seq_off, _ = ev.generate_mtp_spec(
        model, img, max_len=20, use_grammar=False, return_stats=True
    )
    toks_off = ev.decode_uni_compat(seq_off[0].tolist(), vocab_size=vocab_size, skip_special=True)
    assert toks_off.count("bar-rest") >= 9

    # Opt-in ON: after 3 bar-rest tokens, bar-rest gets -10.0 penalty -> <eos> wins!
    guard_cfg = df.DecodeGuardConfig(
        all_rest_gate=True, all_rest_max_bars=3, all_rest_penalty=10.0
    )
    seq_on, _ = ev.generate_mtp_spec(
        model,
        img,
        max_len=20,
        use_grammar=False,
        return_stats=True,
        decode_guard_cfg=guard_cfg,
    )
    toks_on = ev.decode_uni_compat(seq_on[0].tolist(), vocab_size=vocab_size, skip_special=True)
    assert toks_on.count("bar-rest") == 3
    assert eos_id in seq_on[0].tolist()[1:]


def test_default_off_bit_identity_and_cli_defaults() -> None:
    # CLI defaults must be OFF
    ap = ev.build_arg_parser()
    ns = ap.parse_args(["--ckpt", "dummy.pt"])
    assert ns.suppress_early_eos is False
    assert ns.all_rest_gate is False
    assert ev._build_decode_guard_cfg(ns) is None

    ns_on = ap.parse_args(
        ["--ckpt", "dummy.pt", "--suppress-early-eos", "--eos-penalty", "6.5", "--all-rest-gate"]
    )
    cfg_on = ev._build_decode_guard_cfg(ns_on)
    assert cfg_on is not None
    assert cfg_on.suppress_early_eos is True
    assert cfg_on.eos_penalty == 6.5
    assert cfg_on.all_rest_gate is True

    # Decode bit-identity: decode_guard_cfg=None vs DecodeGuardConfig() (defaults OFF)
    vocab_size = ev.uni_omr.VOCAB_SIZE
    _, _, eos_id, _, tok_to_id, _ = ev._vocab_spec(vocab_size)
    seq_plan = [
        tok_to_id["clef-G-2"],
        tok_to_id["key+0"],
        tok_to_id["time-4-4"],
        tok_to_id["quarter"],
        tok_to_id["C"],
        tok_to_id["4"],
        tok_to_id["bar"],
        eos_id,
    ]

    def step_fn(row: torch.Tensor, step: int, last_tok: int) -> None:
        tok = seq_plan[min(step, len(seq_plan) - 1)]
        row[tok] = 10.0

    model = _ScriptedMockModel(vocab_size, step_fn, sys_count_pred=6.0)
    img = torch.ones((1, 3, 64, 64), dtype=torch.float32)
    off_cfg = df.DecodeGuardConfig()  # both flags False

    s_none_mtp, _ = ev.generate_mtp_spec(model, img, max_len=16, use_grammar=True, return_stats=True)
    s_off_mtp, _ = ev.generate_mtp_spec(
        model, img, max_len=16, use_grammar=True, return_stats=True, decode_guard_cfg=off_cfg
    )
    assert torch.equal(s_none_mtp, s_off_mtp)

    s_none_con = ev.generate_constrained(model, img, max_len=16)
    s_off_con = ev.generate_constrained(model, img, max_len=16, decode_guard_cfg=off_cfg)
    assert torch.equal(s_none_con, s_off_con)

    s_none_beam = ev.generate_beam(model, img, max_len=16, beam_size=2, use_grammar=True)
    s_off_beam = ev.generate_beam(
        model, img, max_len=16, beam_size=2, use_grammar=True, decode_guard_cfg=off_cfg
    )
    assert torch.equal(s_none_beam, s_off_beam)

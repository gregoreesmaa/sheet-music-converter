#!/usr/bin/env python3
"""CPU unit tests for EXP-V3-06 (Bar-Level Verifier-Triggered past_kvs Rewind + Visual-KL).

Covers:
  1. Tiny UniOMRv2Net (CPU): exact _slice_music_prefix_kvs bit-parity vs fresh prefill
     from <bos> and bit-identical output when no bar triggers.
  2. Trigger A — meter overflow & within-system staff-count mismatch rewind recovery
     (banning failed argmax bar, selecting valid k=4 bar, verifying max_rewinds cap).
  3. <pickup> exemption & opening anacrusis / partial final bar (0 false meter triggers).
  4. Trigger B — Visual-KL silent-hallucination detection on identical img vs blank logits.
  5. Opt-in CLI flag defaults (all False) + aliases + --raw-decode override.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest
import torch

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import bar_kv_rewind  # noqa: E402
import bekern_full  # noqa: E402
import eval_uni_northstar_infer  # noqa: E402
import eval_uni_suite31  # noqa: E402
import uni_omr_v2  # noqa: E402


def _make_tiny_uni_v2() -> uni_omr_v2.UniOMRv2Net:
    cfg = uni_omr_v2.UniOMRv2Config(
        d_model=64,
        n_dec_layers=2,
        n_heads=4,
        n_kv_heads=2,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        bekern_full=True,
        max_mem_tokens=64,
        mtp_k=0,
    )
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    return model


def test_tiny_uni_v2_slice_music_prefix_kvs_exact_parity_and_no_trigger_identity():
    torch.manual_seed(0)
    model = _make_tiny_uni_v2()
    img = torch.rand((1, 3, 64, 64), dtype=torch.float32)

    with torch.no_grad():
        mem, _, rinfo = model.encode_image(img, return_aux=False)
        coord_feat = rinfo.get("coord_feat")
        kv_full = model.precompute_cross_kv(mem, coord_feat=coord_feat)

        bos = model.cfg.resolved_bos_id()
        t_seq = [bos, bekern_full.FULL_TOKEN_TO_ID["<schema:full>"], bekern_full.FULL_TOKEN_TO_ID["clef-G-2"], bekern_full.FULL_TOKEN_TO_ID["time-4-4"]]
        # Run step-by-step through all 4 tokens
        kv_step = kv_full
        for tid in t_seq:
            _, _, _, _, kv_step = model._decode_tokens_impl(
                torch.tensor([[tid]], dtype=torch.long),
                memory=None,
                past_kvs=kv_step,
                use_cache=True,
            )
        # Rewind back to prefix length 2 (<bos>, <schema:full>) and replay token 2 (clef-G-2)
        kv_rewound = model._slice_music_prefix_kvs(kv_step, 0, 2)
        lg_rewound, _, _, _, _ = model._decode_tokens_impl(
            torch.tensor([[t_seq[2]]], dtype=torch.long),
            memory=None,
            past_kvs=kv_rewound,
            use_cache=True,
        )

        # Fresh prefill of [bos, <schema:full>, clef-G-2]
        kv_fresh = model.precompute_cross_kv(mem, coord_feat=coord_feat)
        lg_fresh, _, _, _, _ = model._decode_tokens_impl(
            torch.tensor([t_seq[:3]], dtype=torch.long),
            memory=None,
            past_kvs=kv_fresh,
            use_cache=True,
        )
        assert torch.allclose(lg_rewound[0, -1], lg_fresh[0, -1], atol=1e-5)

        # Disabled rewind config runs cleanly with 0 triggers
        seq_off, st_off = bar_kv_rewind.generate_with_bar_kv_rewind(
            model,
            img,
            max_len=12,
            cfg=bar_kv_rewind.BarRewindConfig(enabled=False),
            use_grammar=True,
        )
        assert seq_off.shape[0] == 1 and seq_off.shape[1] >= 2
        assert st_off["rewind_telemetry"]["n_triggered"] == 0
        assert st_off["rewind_telemetry"]["n_accepted"] == 0


def test_pickup_and_anacrusis_exempt_from_meter_trigger():
    mon = bar_kv_rewind.BarAnchorMonitor(vocab_size=bekern_full.FULL_VOCAB_SIZE)
    t2i = bekern_full.FULL_TOKEN_TO_ID

    # Opening anacrusis bar: 1 quarter note in 4/4 (total_bars == 0 -> exempt!)
    for tok in ("<schema:full>", "clef-G-2", "key+0", "time-4-4", "quarter", "C", "4"):
        mon.observe_token(t2i[tok])
    ev = mon.observe_token(t2i["bar"])
    assert ev == "bar_close"
    reason, errs = mon.evaluate_trigger_a("bar")
    assert reason is None and errs["meter_err"] == 0.0
    mon.commit_bar_close("bar")

    # Explicit <pickup> mid-piece bar: 1 quarter note in 4/4 -> exempt!
    for tok in ("<pickup>", "quarter", "D", "4"):
        mon.observe_token(t2i[tok])
    ev2 = mon.observe_token(t2i["bar"])
    assert ev2 == "bar_close"
    reason2, errs2 = mon.evaluate_trigger_a("bar")
    assert reason2 is None and errs2["meter_err"] == 0.0
    mon.commit_bar_close("bar")

    # Non-pickup underfilled mid-piece bar: 1 quarter note in 4/4 -> MUST trigger "meter"!
    for tok in ("quarter", "E", "4"):
        mon.observe_token(t2i[tok])
    ev3 = mon.observe_token(t2i["bar"])
    assert ev3 == "bar_close"
    reason3, errs3 = mon.evaluate_trigger_a("bar")
    assert reason3 == "meter" and errs3["meter_err"] > 2.5


def test_trigger_a_staff_mismatch_and_register_jump():
    mon = bar_kv_rewind.BarAnchorMonitor(vocab_size=bekern_full.FULL_VOCAB_SIZE)
    t2i = bekern_full.FULL_TOKEN_TO_ID

    # Bar 0: 2 staves in 4/4 -> sets expected_sys_staves = 2 and median midi on staff 0 = C4 (60)
    for tok in ("<schema:full>", "clef-G-2", "time-4-4", "half", "C", "4", "half", "D", "4", "<staff>", "whole", "C", "3"):
        mon.observe_token(t2i[tok])
    mon.observe_token(t2i["bar"])
    assert mon.evaluate_trigger_a("bar")[0] is None
    mon.commit_bar_close("bar")
    assert mon.expected_sys_staves == 2

    # Bar 1: only 1 staff (missing <staff>) -> MUST trigger "staff"!
    for tok in ("whole", "E", "4"):
        mon.observe_token(t2i[tok])
    mon.observe_token(t2i["bar"])
    reason_st, errs_st = mon.evaluate_trigger_a("bar")
    assert reason_st == "staff" and errs_st["staff_err"] == 1.0
    mon.commit_bar_close("bar")

    # Bar 2: 2 staves, but staff 0 jumps +24 semitones (C4 -> C6) with no clef change -> MUST trigger "register"!
    for tok in ("half", "C", "6", "half", "D", "6", "<staff>", "whole", "C", "3"):
        mon.observe_token(t2i[tok])
    mon.observe_token(t2i["bar"])
    reason_reg, errs_reg = mon.evaluate_trigger_a("bar")
    assert reason_reg == "register" and errs_reg["max_reg_jump"] >= 24.0


class _ScriptedFakeModel:
    """Minimal deterministic mock of UniOMRv2 for testing exact Trigger A rewind & Trigger B Visual-KL."""

    def __init__(self, *, mode: str = "meter_overflow") -> None:
        self.mode = mode
        self.cfg = uni_omr_v2.UniOMRv2Config(
            vocab_size=bekern_full.FULL_VOCAB_SIZE,
            bekern_full=True,
        )
        self.tok_emb_text = None
        self.lm_head_text = None
        self.text_mode_gate = None
        self._last_text_gate_prob = None
        self.t2i = bekern_full.FULL_TOKEN_TO_ID
        self.vocab_size = bekern_full.FULL_VOCAB_SIZE

    def encode_image(self, images: torch.Tensor, return_aux: bool = False):
        # Mark blank image (all ones) vs real image via mem[0,0,0]
        is_blank = bool((images > 0.99).all().item())
        mem = torch.full((1, 4, 8), 1.0 if is_blank else 0.0, device=images.device)
        return mem, {}, {"coord_feat": None}

    def precompute_cross_kv(self, mem: torch.Tensor, coord_feat: Any = None):
        return {"self_banks": [(torch.zeros((1, 1, 0, 1), device=mem.device), torch.zeros((1, 1, 0, 1), device=mem.device))], "cross_banks": [(mem, mem)]}

    def _slice_music_prefix_kvs(self, past_kvs: Any, b: int, end_pos: int):
        sk, sv = past_kvs["self_banks"][0]
        return {
            "self_banks": [(sk[b : b + 1, :, :end_pos, :], sv[b : b + 1, :, :end_pos, :])],
            "cross_banks": past_kvs["cross_banks"],
        }

    def _decode_tokens_impl(
        self,
        cur_ids: torch.Tensor,
        memory: Any = None,
        return_mtp: bool = False,
        return_aux: bool = False,
        past_kvs: Any = None,
        use_cache: bool = True,
        apply_tok_dropout: bool = False,
        out_extra: Any = None,
    ):
        # Store token IDs directly in self_banks[0][0] so KV prefix slicing is exact!
        sk, sv = past_kvs["self_banks"][0]
        new_toks = cur_ids.to(sk.dtype).view(1, 1, -1, 1)
        sk_new = torch.cat([sk, new_toks], dim=2)
        sv_new = torch.cat([sv, new_toks], dim=2)
        new_kv = {"self_banks": [(sk_new, sv_new)], "cross_banks": past_kvs["cross_banks"]}

        seq_hist = [int(x) for x in sk_new[0, 0, :, 0].tolist()]
        T_in = cur_ids.shape[1]
        logits = torch.full((1, T_in, self.vocab_size), -20.0, device=cur_ids.device)

        t2i = self.t2i
        # Prefix length up to each step in cur_ids
        base_len = len(seq_hist) - T_in
        for step_i in range(T_in):
            hist = seq_hist[: base_len + step_i + 1]
            # Header: <bos> -> <schema:full> -> clef-G-2 -> time-4-4 -> whole C 4 bar (valid bar 0)
            hdr = [
                self.cfg.resolved_bos_id(),
                t2i["<schema:full>"],
                t2i["clef-G-2"],
                t2i["time-4-4"],
                t2i["whole"],
                t2i["C"],
                t2i["4"],
                t2i["bar"],
            ]
            if len(hist) < len(hdr) and hist == hdr[: len(hist)]:
                logits[0, step_i, hdr[len(hist)]] = 10.0
                continue
            if self.mode == "meter_overflow":
                # Bar 1 after hdr:
                # Greedy path emits: half C 4 bar (underfilled 2/4 in 4/4 -> triggers meter rewind!)
                # Runner-up valid path: whole D 4 bar (4/4 exact, lp slightly lower by 0.4) -> then <eos>
                bar1 = hist[len(hdr) :]
                if bar1 == []:
                    logits[0, step_i, t2i["half"]] = 10.0
                    logits[0, step_i, t2i["whole"]] = 9.6
                elif bar1 == [t2i["half"]]:
                    logits[0, step_i, t2i["C"]] = 10.0
                elif bar1 == [t2i["half"], t2i["C"]]:
                    logits[0, step_i, t2i["4"]] = 10.0
                elif bar1 == [t2i["half"], t2i["C"], t2i["4"]]:
                    logits[0, step_i, t2i["bar"]] = 10.0
                elif bar1 == [t2i["whole"]]:
                    logits[0, step_i, t2i["D"]] = 10.0
                elif bar1 == [t2i["whole"], t2i["D"]]:
                    logits[0, step_i, t2i["4"]] = 10.0
                elif bar1 == [t2i["whole"], t2i["D"], t2i["4"]]:
                    logits[0, step_i, t2i["bar"]] = 10.0
                else:
                    logits[0, step_i, self.cfg.resolved_eos_id()] = 10.0
            elif self.mode == "visual_kl_hallucination":
                # Bar 1 emits 4 confident quarter notes identically for img and blank -> D_KL == 0.0 < 0.35!
                bar1_seq = [
                    t2i["quarter"], t2i["C"], t2i["4"],
                    t2i["quarter"], t2i["D"], t2i["4"],
                    t2i["quarter"], t2i["E"], t2i["4"],
                    t2i["quarter"], t2i["F"], t2i["4"],
                    t2i["bar"],
                ]
                bar1 = hist[len(hdr) :]
                if len(bar1) < len(bar1_seq) and bar1 == bar1_seq[: len(bar1)]:
                    logits[0, step_i, bar1_seq[len(bar1)]] = 12.0
                else:
                    logits[0, step_i, self.cfg.resolved_eos_id()] = 10.0

        return logits, None, None, None, new_kv


def test_trigger_a_meter_rewind_recovers_valid_bar():
    fake = _ScriptedFakeModel(mode="meter_overflow")
    img = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    seq, stats = bar_kv_rewind.generate_with_bar_kv_rewind(
        fake,
        img,
        max_len=30,
        cfg=bar_kv_rewind.BarRewindConfig(enabled=True, beam_k=4, max_rewinds_per_page=3),
        use_grammar=True,
    )
    toks = [bekern_full.FULL_ID_TO_TOKEN[int(i)] for i in seq[0].tolist()]
    tel = stats["rewind_telemetry"]
    assert tel["n_triggered"] == 1
    assert tel["trigger_reasons"]["meter"] == 1
    assert tel["n_accepted"] == 1
    # Failed greedy bar 1 (`half C 4 bar`) was rewound and replaced by valid `whole D 4 bar`!
    assert toks[8:12] == ["whole", "D", "4", "bar"]


def test_trigger_b_visual_kl_detects_silent_hallucination():
    fake = _ScriptedFakeModel(mode="visual_kl_hallucination")
    img = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    _, stats = bar_kv_rewind.generate_with_bar_kv_rewind(
        fake,
        img,
        max_len=32,
        cfg=bar_kv_rewind.BarRewindConfig(
            enabled=True,
            beam_k=4,
            max_rewinds_per_page=2,
            visual_kl_enabled=True,
            visual_kl_thr=0.35,
            visual_kl_conf_thr=0.90,
        ),
        use_grammar=True,
    )
    tel = stats["rewind_telemetry"]
    assert tel["visual_kl_checks"] >= 1
    assert tel["trigger_reasons"]["visual_kl"] >= 1
    assert tel["n_triggered"] >= 1


def test_bar_kv_rewind_cli_flags_opt_in_defaults_and_aliases():
    ns_def = eval_uni_northstar_infer.build_args(
        ["--ckpt", "x.pt", "--manifest", "m.json", "--pred-dir", "out"]
    )
    assert ns_def.bar_kv_rewind is False
    assert ns_def.bar_kv_rewind_max_per_page == 3
    assert ns_def.bar_kv_rewind_beam == 4
    assert ns_def.bar_kv_rewind_visual_kl is False
    assert ns_def.rewind_visual_kl_thr is None

    # PLAN.md aliases
    ns_plan = eval_uni_northstar_infer.build_args(
        [
            "--ckpt", "x.pt", "--manifest", "m.json", "--pred-dir", "out",
            "--bar-kv-rewind", "--rewind-beam-k", "4", "--rewind-max-per-page", "2",
            "--rewind-max-bar-toks", "48", "--rewind-visual-kl-thr", "0.35",
        ]
    )
    assert ns_plan.bar_kv_rewind is True
    assert ns_plan.bar_kv_rewind_beam == 4
    assert ns_plan.bar_kv_rewind_max_per_page == 2
    assert ns_plan.bar_kv_rewind_max_bar_toks == 48
    assert ns_plan.rewind_visual_kl_thr == pytest.approx(0.35)

    # --raw-decode disables bar_kv_rewind
    ns_raw = eval_uni_northstar_infer.build_args(
        [
            "--ckpt", "x.pt", "--manifest", "m.json", "--pred-dir", "out",
            "--bar-kv-rewind", "--raw-decode",
        ]
    )
    eval_uni_suite31.apply_raw_decode_overrides(ns_raw)
    assert ns_raw.bar_kv_rewind is False


def test_grammar_eos_allowed_and_real_uniomrv2_generate_parity():
    """Regression for 13/13 truncated-no-eos bug: _allowed_id_set MUST include EOS_ID when allow_eos=True,
    and generate_with_bar_kv_rewind(enabled=False) MUST be bit-identical to UniOMRv2Net.generate()."""
    # 1. After a complete valid bar, BekernFullGrammarState sets allow_eos=True -> EOS_ID must be allowed!
    mon = bar_kv_rewind.BarAnchorMonitor(vocab_size=bekern_full.FULL_VOCAB_SIZE)
    for tok in [
        "<schema:full>", "<staff-def>", "clef-G-2", "key+0", "time-4-4",
        "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4", "bar",
    ]:
        mon.grammar_state.step(tok)
    allowed = bar_kv_rewind._allowed_id_set(mon.grammar_state, eos_id=bekern_full.EOS_ID)
    assert bekern_full.EOS_ID in allowed, "EOS_ID was stripped from allowed set -> causes 100% truncated-no-eos!"

    # 2. Scripted model must terminate with EOS_ID (never truncated-no-eos) and stay <= max_len
    fake = _ScriptedFakeModel(mode="meter_overflow")
    img_z = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    seq_f, _ = bar_kv_rewind.generate_with_bar_kv_rewind(
        fake,
        img_z,
        max_len=30,
        cfg=bar_kv_rewind.BarRewindConfig(enabled=True, beam_k=4, max_rewinds_per_page=3),
        use_grammar=True,
    )
    assert int(seq_f[0, -1].item()) == fake.cfg.resolved_eos_id()
    assert seq_f.shape[1] - 1 <= 30

    # 3. Bit-exact CPU parity against real UniOMRv2Net.generate() when enabled=False, use_grammar=False
    from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net

    torch.manual_seed(7)
    cfg = UniOMRv2Config(
        backbone_channels=(16, 32, 48, 64),
        d_model=64,
        n_dec_layers=1,
        n_heads=4,
        n_kv_heads=2,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        bekern_full=True,
        max_mem_tokens=128,
        mtp_k=0,
    )
    model = UniOMRv2Net(cfg).eval()
    img = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        seq_ref = model.generate(img, max_len=16)
        seq_rw, _ = bar_kv_rewind.generate_with_bar_kv_rewind(
            model,
            img,
            max_len=16,
            cfg=bar_kv_rewind.BarRewindConfig(enabled=False),
            use_grammar=False,
        )
    assert torch.equal(seq_rw, seq_ref), f"Diverged from UniOMRv2Net.generate(): {seq_rw.tolist()} vs {seq_ref.tolist()}"


def test_bar_anchor_leading_header_and_conflicting_staff_only_bar_rest_ban():
    t2i = bekern_full.FULL_TOKEN_TO_ID
    mon = bar_kv_rewind.BarAnchorMonitor(vocab=bekern_full.FULL_VOCAB)
    for j, tok in enumerate(["<bos>", "<schema:full>", "<part_name>", "Fl", "</text_span>", "clef-G-2", "time-4-4"]):
        tid = t2i.get(tok, -1)
        mon.update(tid, tok, kv_len=j + 1)
    assert mon.in_leading_bar_header is True
    assert mon.anchor is not None
    assert mon.anchor.kv_len == 7
    assert mon.anchor.trigger_id == t2i["time-4-4"]

    # Non-header token clears in_leading_bar_header permanently until next <sys>
    mon.update(t2i["whole"], "whole", kv_len=8)
    assert mon.in_leading_bar_header is False
    # Mid-bar clef must NOT overwrite bar-start anchor
    mon.update(t2i["clef-F-4"], "clef-F-4", kv_len=9)
    assert mon.in_leading_bar_header is False
    assert mon.anchor.kv_len == 7

    # _remaining_beat_forbidden_ids: when ms_mode="rest" or "unpitched", never forbid "rest"/"unpitched" or all durations
    forb_rest = bar_kv_rewind._remaining_beat_forbidden_ids(
        ms_mode="rest", rem=0.01, base_beats=bar_kv_rewind._DUR_BASE_BEATS, tok_to_id=t2i
    )
    assert t2i["rest"] not in forb_rest and t2i["unpitched"] not in forb_rest
    assert len(forb_rest) == 0

    # When ms_mode="bound" and rem < 0.03125 - 1e-4, forbid "rest" and "unpitched" alongside durations
    forb_bound = bar_kv_rewind._remaining_beat_forbidden_ids(
        ms_mode="bound", rem=0.01, base_beats=bar_kv_rewind._DUR_BASE_BEATS, tok_to_id=t2i
    )
    assert t2i["rest"] in forb_bound and t2i["unpitched"] in forb_bound

    # Conflicting-staff-only bar-rest ban: Bar 0 valid, Bar 1 Staff 0 has valid bar-rest, Staff 1 underfills 3.5 beats
    mon2 = bar_kv_rewind.BarAnchorMonitor(vocab=bekern_full.FULL_VOCAB)
    for tok in ("<schema:full>", "clef-G-2", "time-4-4", "whole", "C", "4", "<staff>", "whole", "C", "3"):
        mon2.observe_token(t2i[tok])
    mon2.observe_token(t2i["bar"])
    mon2.commit_bar_close("bar")
    for tok in ("bar-rest", "<staff>", "half", "C", "3", "quarter", "D", "3", "eighth", "E", "3"):
        mon2.observe_token(t2i[tok])
    mon2.observe_token(t2i["bar"])
    errs = mon2.compute_bar_errors("bar")
    assert errs["meter_err"] > 0.4
    assert mon2.conflicting_staves == {1}


def test_alt_meter_and_prev_state_staff_delimiter():
    import data
    import grammar

    # 1. Alternating dual meter in grammar.PrefixState: time-3-4 time-2-4 alternates 3.0 -> 2.0 -> 3.0
    st = grammar.PrefixState(strict=False, allow_percussion_tab=True)
    for tok in ("clef-G-2", "key+0", "time-3-4", "time-2-4"):
        st.step(tok)
    assert st.first_sys_staves <= 1  # 2nd time-* must not inflate first_sys_staves
    assert st._active_tsig() == pytest.approx(3.0)
    for tok in ("half", "C", "4", "quarter", "D", "4", "bar"):
        st.step(tok)
    assert st._active_tsig() == pytest.approx(2.0)
    for tok in ("half", "E", "4", "bar"):
        st.step(tok)
    assert st._active_tsig() == pytest.approx(3.0)

    # 2. Lax cadenza ceiling on cue: max(32.0, 4.0 * tsig)
    st_cue = grammar.PrefixState(strict=False, allow_percussion_tab=True)
    for tok in ("clef-G-2", "time-4-4", "quarter", "C", "4", "cue"):
        st_cue.step(tok)
    assert st_cue._beat_limit() >= 32.0

    # 3. data.py: post-barline L3 <dir> does NOT trigger has_bar_content
    assert data.has_bar_content(["bar", "<dir>", "p", "</text_span>"]) is False

    # 4. data.py: extract_page_tail_state preserves alt_meter_parity & uses <staff> delimiter
    alt_page = "clef-G-2 key+0 time-3-4 time-2-4 half C 4 quarter D 4 bar"
    tail_alt = data.extract_page_tail_state(alt_page)
    # 1 measure completed -> parity=1 -> swapped time-2-4 time-3-4
    assert tail_alt == ["clef-G-2", "key+0", "time-2-4", "time-3-4"]

    # Measure-local <staff> split
    ms_page = "<schema:full> clef-G-2 key+0 time-4-4 clef-F-4 key+0 time-4-4 whole C 4 <staff> whole C 3 bar"
    ms_tail = data.extract_page_tail_state(ms_page)
    assert "<staff>" in ms_tail and "<sys>" not in ms_tail

    # 5. format_prev_state_prefix protects "<staff>" delimiter under corrupt_prob=1.0
    prefix = data.format_prev_state_prefix(["clef-G-2", "<staff>", "clef-F-4"], empty_prob=0.0, corrupt_prob=1.0)
    assert prefix[0] == "<prev_state>" and prefix[-1] == "</prev_state>"
    inner = prefix[1:-1]
    assert not (inner and inner[0] == "<staff>") and not (inner and inner[-1] == "<staff>")

    # 6. eval CLI flags: --gated-no-dewarp present in both suite31 & northstar
    ns_args = eval_uni_northstar_infer.build_args(
        ["--ckpt", "x.pt", "--manifest", "m.json", "--pred-dir", "out", "--gated-no-dewarp"]
    )
    assert ns_args.gated_no_dewarp is True
    s31_ap = eval_uni_suite31.build_arg_parser()
    s31_args = s31_ap.parse_args(["--ckpt", "x.pt", "--gated-no-dewarp"])
    assert s31_args.gated_no_dewarp is True


class _ScriptedMtpFakeModel(_ScriptedFakeModel):
    """Deterministic mock with 3 MTP lookahead heads (MTP-4) and forward-call counting."""

    def __init__(self, *, mode: str = "meter_overflow") -> None:
        super().__init__(mode=mode)
        self.mtp_heads = [object(), object(), object()]
        self.decode_calls = 0

    def _greedy_next_id(self, hist: List[int]) -> int:
        t2i = self.t2i
        hdr = [
            self.cfg.resolved_bos_id(),
            t2i["<schema:full>"],
            t2i["clef-G-2"],
            t2i["time-4-4"],
            t2i["whole"],
            t2i["C"],
            t2i["4"],
            t2i["bar"],
        ]
        if len(hist) < len(hdr) and hist == hdr[: len(hist)]:
            return hdr[len(hist)]
        bar1 = hist[len(hdr) :]
        if self.mode in ("meter_overflow", "meter_overflow_flagged"):
            if bar1 == []:
                return t2i["half"]
            if bar1 == [t2i["half"]]:
                return t2i["C"]
            if bar1 == [t2i["half"], t2i["C"]]:
                return t2i["4"]
            if bar1 == [t2i["half"], t2i["C"], t2i["4"]]:
                return t2i["bar"]
            if bar1 == [t2i["whole"]]:
                return t2i["D"]
            if bar1 == [t2i["whole"], t2i["D"]]:
                return t2i["4"]
            if bar1 == [t2i["whole"], t2i["D"], t2i["4"]]:
                return t2i["bar"]
            # Second valid bar after bar 1 so MTP-4 drafts across bar close too
            if len(bar1) >= 4 and bar1[:4] in (
                [t2i["whole"], t2i["D"], t2i["4"], t2i["bar"]],
                [t2i["half"], t2i["C"], t2i["4"], t2i["bar"]],
            ):
                bar2_seq = [t2i["whole"], t2i["E"], t2i["4"], t2i["bar"]]
                bar2 = bar1[4:]
                if len(bar2) < len(bar2_seq) and bar2 == bar2_seq[: len(bar2)]:
                    return bar2_seq[len(bar2)]
            return self.cfg.resolved_eos_id()
        return self.cfg.resolved_eos_id()

    def _decode_tokens_impl(
        self,
        cur_ids: torch.Tensor,
        memory: Any = None,
        return_mtp: bool = False,
        return_aux: bool = False,
        past_kvs: Any = None,
        use_cache: bool = True,
        apply_tok_dropout: bool = False,
        out_extra: Any = None,
    ):
        self.decode_calls += 1
        sk, sv = past_kvs["self_banks"][0]
        new_toks = cur_ids.to(sk.dtype).view(1, 1, -1, 1)
        sk_new = torch.cat([sk, new_toks], dim=2)
        sv_new = torch.cat([sv, new_toks], dim=2)
        new_kv = {"self_banks": [(sk_new, sv_new)], "cross_banks": past_kvs["cross_banks"]}

        seq_hist = [int(x) for x in sk_new[0, 0, :, 0].tolist()]
        T_in = cur_ids.shape[1]
        logits = torch.full((1, T_in, self.vocab_size), -20.0, device=cur_ids.device)
        mtp_list = (
            [torch.full((1, T_in, self.vocab_size), -20.0, device=cur_ids.device) for _ in self.mtp_heads]
            if return_mtp
            else None
        )

        t2i = self.t2i
        hdr_len = 8
        base_len = len(seq_hist) - T_in
        for step_i in range(T_in):
            hist = seq_hist[: base_len + step_i + 1]
            nxt = self._greedy_next_id(hist)
            logits[0, step_i, nxt] = 10.0
            # In meter_overflow mode, offer a valid runner-up (`whole D 4 bar`) at bar1 start;
            # in meter_overflow_flagged mode, omit the runner-up so rewind is rejected and flagged.
            if self.mode == "meter_overflow" and len(hist) == hdr_len:
                logits[0, step_i, t2i["whole"]] = 9.6
            if mtp_list is not None:
                sim_hist = list(hist) + [nxt]
                for k_idx in range(len(self.mtp_heads)):
                    pred_k = self._greedy_next_id(sim_hist)
                    mtp_list[k_idx][0, step_i, pred_k] = 10.0
                    sim_hist.append(pred_k)

        return logits, mtp_list, None, None, new_kv


def test_mtp4_speculative_bar_kv_rewind_bit_identical_and_fewer_forwards():
    img = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    rw_cfg = bar_kv_rewind.BarRewindConfig(enabled=True, beam_k=4, max_rewinds_per_page=3)

    # 1. Accepted rewind triggered mid-MTP-batch: bit-identical tokens & flagged_measures, fewer forward calls
    m_single = _ScriptedMtpFakeModel(mode="meter_overflow")
    m_mtp = _ScriptedMtpFakeModel(mode="meter_overflow")
    seq_single, st_single = bar_kv_rewind.generate_with_bar_kv_rewind(
        m_single, img, max_len=40, cfg=rw_cfg, use_grammar=True, use_mtp_spec=False
    )
    seq_mtp, st_mtp = bar_kv_rewind.generate_with_bar_kv_rewind(
        m_mtp, img, max_len=40, cfg=rw_cfg, use_grammar=True, use_mtp_spec=True
    )
    assert torch.equal(seq_mtp, seq_single)
    assert st_mtp["flagged_measures"] == st_single["flagged_measures"] == []
    assert st_mtp["rewind_telemetry"]["n_triggered"] == st_single["rewind_telemetry"]["n_triggered"] == 1
    assert st_mtp["rewind_telemetry"]["n_accepted"] == st_single["rewind_telemetry"]["n_accepted"] == 1
    assert st_mtp["rewind_telemetry"]["mtp_k"] == 4
    assert st_single["rewind_telemetry"]["mtp_k"] == 1
    assert st_mtp["rewind_telemetry"]["draft_accepted"] > 0
    assert st_mtp["rewind_telemetry"]["verify_passes"] < st_single["rewind_telemetry"]["verify_passes"]
    assert m_mtp.decode_calls < m_single.decode_calls

    # 2. Rejected rewind mid-MTP-batch: preserves exact flagged_measures ("printed_meter_mismatch") & tokens
    f_single = _ScriptedMtpFakeModel(mode="meter_overflow_flagged")
    f_mtp = _ScriptedMtpFakeModel(mode="meter_overflow_flagged")
    seq_fs, st_fs = bar_kv_rewind.generate_with_bar_kv_rewind(
        f_single, img, max_len=40, cfg=rw_cfg, use_grammar=True, use_mtp_spec=False
    )
    seq_fm, st_fm = bar_kv_rewind.generate_with_bar_kv_rewind(
        f_mtp, img, max_len=40, cfg=rw_cfg, use_grammar=True, use_mtp_spec=True
    )
    assert torch.equal(seq_fm, seq_fs)
    assert st_fm["flagged_measures"] == st_fs["flagged_measures"]
    assert len(st_fm["flagged_measures"]) == 1
    assert st_fm["flagged_measures"][0]["flags"] == ["printed_meter_mismatch"]
    assert st_fm["rewind_telemetry"]["verify_passes"] < st_fs["rewind_telemetry"]["verify_passes"]
    assert f_mtp.decode_calls < f_single.decode_calls

    # 3. Real UniOMRv2Net with mtp_k=4 on CPU: bit-identical parity between use_mtp_spec=True vs False
    torch.manual_seed(11)
    real_cfg = uni_omr_v2.UniOMRv2Config(
        backbone_channels=(16, 32, 48, 64),
        d_model=64,
        n_dec_layers=1,
        n_heads=4,
        n_kv_heads=2,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        bekern_full=True,
        max_mem_tokens=128,
        mtp_k=4,
    )
    real_model = uni_omr_v2.UniOMRv2Net(real_cfg).eval()
    real_img = torch.rand((1, 3, 64, 64), dtype=torch.float32)
    with torch.no_grad():
        r_single, rst_single = bar_kv_rewind.generate_with_bar_kv_rewind(
            real_model, real_img, max_len=20, cfg=rw_cfg, use_grammar=True, use_mtp_spec=False
        )
        r_mtp, rst_mtp = bar_kv_rewind.generate_with_bar_kv_rewind(
            real_model, real_img, max_len=20, cfg=rw_cfg, use_grammar=True, use_mtp_spec=True
        )
    assert torch.equal(r_mtp, r_single)
    assert rst_mtp["flagged_measures"] == rst_single["flagged_measures"]
    assert rst_mtp["rewind_telemetry"]["mtp_k"] == 4
    assert rst_mtp["rewind_telemetry"]["draft_proposed"] > 0
    assert rst_mtp["rewind_telemetry"]["verify_passes"] <= rst_single["rewind_telemetry"]["verify_passes"]


def test_effective_max_bar_toks_scales_with_staff_count():
    assert bar_kv_rewind.effective_max_bar_toks(64, 1) == 64
    assert bar_kv_rewind.effective_max_bar_toks(64, 4) == 192
    assert bar_kv_rewind.effective_max_bar_toks(64, 18) == 864
    assert bar_kv_rewind.effective_max_bar_toks(64, 26) == 1248
    assert bar_kv_rewind.effective_max_bar_toks(100, 1) == 100


def test_cross_system_and_two_bar_loop_dice_trigger():
    cfg = bar_kv_rewind.BarRewindConfig(enabled=True, loop_dice_thr=0.90, loop_min_toks=8)
    mon = bar_kv_rewind.BarKvRewindController(vocab_size=bekern_full.FULL_VOCAB_SIZE, cfg=cfg)
    t2i = bekern_full.FULL_TOKEN_TO_ID

    def _feed_bar(toks):
        ev = "normal"
        for t in toks:
            ev = mon.observe_token(t2i[t])
        return ev

    # 1. Multi-bar verbatim 2-bar loop (percussion/piano pattern repeated across bars 1-2 and 3-4)
    for t in ("<schema:full>", "clef-G-2", "key+0", "time-4-4"):
        mon.observe_token(t2i[t])
    bar_a = ["quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4", "bar"]
    bar_b = ["quarter", "G", "4", "quarter", "A", "4", "quarter", "B", "4", "quarter", "C", "5", "bar"]

    assert _feed_bar(bar_a) == "bar_close"
    reason, _ = mon.evaluate_trigger_a("bar")
    assert reason is None
    mon.commit_bar_close("bar")

    assert _feed_bar(bar_b) == "bar_close"
    reason, _ = mon.evaluate_trigger_a("bar")
    assert reason is None
    mon.commit_bar_close("bar")

    assert _feed_bar(bar_a) == "bar_close"
    reason, _ = mon.evaluate_trigger_a("bar")
    assert reason is None
    mon.commit_bar_close("bar")

    assert _feed_bar(bar_b) == "bar_close"
    reason, errs = mon.evaluate_trigger_a("bar")
    assert reason == "loop_2bar"
    assert errs["loop_dice"] >= 0.90
    mon.commit_bar_close("bar")

    # 2. Cross-system verbatim loop: emit <sys> then repeat identical system tokens -> triggers cross_sys_loop
    mon2 = bar_kv_rewind.BarKvRewindController(vocab_size=bekern_full.FULL_VOCAB_SIZE, cfg=cfg)
    sys_toks = ["clef-G-2", "key+0", "time-4-4", "quarter", "C", "4", "quarter", "E", "4", "half", "G", "4", "bar"]
    for t in sys_toks[:-1]:
        mon2.observe_token(t2i[t])
    assert mon2.observe_token(t2i["bar"]) == "bar_close"
    mon2.commit_bar_close("bar")
    assert mon2.observe_token(t2i["<sys>"]) == "sys"
    assert mon2.last_sys_loop_flagged is False

    # Repeat identical system
    for t in sys_toks[:-1]:
        mon2.observe_token(t2i[t])
    assert mon2.observe_token(t2i["bar"]) == "bar_close"
    reason2, errs2 = mon2.evaluate_trigger_a("bar")
    assert reason2 == "cross_sys_loop"
    assert errs2["loop_dice"] >= 0.90
    mon2.commit_bar_close("bar")
    assert mon2.observe_token(t2i["<sys>"]) == "sys"
    assert mon2.last_sys_loop_flagged is True
    assert mon2.last_sys_loop_dice >= 0.90

    # 3. Legitimate consecutive bar-rest measures (no pitched/unpitched notes) must NOT false-trigger loop
    mon3 = bar_kv_rewind.BarKvRewindController(vocab_size=bekern_full.FULL_VOCAB_SIZE, cfg=cfg)
    for t in ("clef-G-2", "key+0", "time-4-4"):
        mon3.observe_token(t2i[t])
    rest_bar = ["bar-rest", "<staff>", "bar-rest", "<staff>", "bar-rest", "<staff>", "bar-rest", "bar"]
    for _ in range(4):
        assert _feed_bar_on(mon3, t2i, rest_bar) == "bar_close"
        r3, _ = mon3.evaluate_trigger_a("bar")
        assert r3 is None
        mon3.commit_bar_close("bar")


def _feed_bar_on(mon, t2i, toks):
    ev = "normal"
    for t in toks:
        ev = mon.observe_token(t2i[t])
    return ev


def test_zero_bar_eos_trigger_and_rewind_recovery():
    cfg = bar_kv_rewind.BarRewindConfig(enabled=True, beam_k=4, max_rewinds_per_page=2)
    t2i = bekern_full.FULL_TOKEN_TO_ID

    # Unit check on BarAnchorMonitor: blank/schema-only -> False, musical header + 0 bars -> True, after 1 bar -> False
    mon = bar_kv_rewind.BarAnchorMonitor(vocab_size=bekern_full.FULL_VOCAB_SIZE, cfg=cfg)
    assert mon.evaluate_zero_bar_eos() is False
    mon.observe_token(t2i["<schema:full>"])
    assert mon.evaluate_zero_bar_eos() is False
    mon.observe_token(t2i["clef-G-2"])
    mon.observe_token(t2i["time-4-4"])
    assert mon.evaluate_zero_bar_eos() is True
    mon.observe_token(t2i["whole"])
    mon.observe_token(t2i["C"])
    mon.observe_token(t2i["4"])
    assert mon.observe_token(t2i["bar"]) == "bar_close"
    mon.commit_bar_close("bar")
    assert mon.evaluate_zero_bar_eos() is False

    # End-to-end rewind recovery from header-only <eos> collapse
    import types

    class _HeaderOnlyCollapseModel:
        def __init__(self):
            self.cfg = types.SimpleNamespace(
                vocab_size=bekern_full.FULL_VOCAB_SIZE,
                bekern_full=True,
                mode_gate_conf_thresh=0.5,
                resolved_bos_id=lambda: bekern_full.BOS_ID,
                resolved_eos_id=lambda: bekern_full.EOS_ID,
            )
            self.mtp_heads = None
            self.tok_emb_text = None
            self.lm_head_text = None
            self.text_mode_gate = None
            self.header = [t2i["<schema:full>"], t2i["clef-G-2"], t2i["key+0"], t2i["time-4-4"]]
            self.recovery_bar = [t2i["whole"], t2i["C"], t2i["4"], t2i["bar"]]

        def encode_image(self, images, return_aux=True):
            return torch.zeros((1, 4, 8)), {}, {}

        def precompute_cross_kv(self, mem, coord_feat=None):
            return []

        def _slice_music_prefix_kvs(self, past_kvs, start, end):
            return list(past_kvs[start:end])

        def _decode_tokens_impl(self, tok_ids, memory=None, return_mtp=False, return_aux=False, past_kvs=None, use_cache=True, apply_tok_dropout=False, out_extra=None):
            hist = list(past_kvs or [])
            seq = tok_ids[0].tolist()
            logits = torch.full((1, len(seq), bekern_full.FULL_VOCAB_SIZE), -20.0)
            for i, tid in enumerate(seq):
                hist.append(tid)
                # hist[0] is <bos>; header follows at hist[1..4]
                n_emitted = len(hist) - 1
                if n_emitted < len(self.header):
                    logits[0, i, self.header[n_emitted]] = 10.0
                elif n_emitted == len(self.header):
                    # Greedily collapse to <eos>, with second choice `whole` for rewind recovery!
                    logits[0, i, bekern_full.EOS_ID] = 10.0
                    logits[0, i, t2i["whole"]] = 8.0
                else:
                    bar_pos = n_emitted - len(self.header)
                    if bar_pos < len(self.recovery_bar):
                        logits[0, i, self.recovery_bar[bar_pos]] = 10.0
                    else:
                        logits[0, i, bekern_full.EOS_ID] = 10.0
            return logits, None, None, None, hist

    img = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    seq, stats = bar_kv_rewind.generate_with_bar_kv_rewind(
        _HeaderOnlyCollapseModel(), img, max_len=24, cfg=cfg, use_grammar=False, use_mtp_spec=False
    )
    toks = [bekern_full.FULL_ID_TO_TOKEN[int(i)] for i in seq[0].tolist()]
    assert "bar" in toks, f"Expected zero_bar_eos rewind to recover a valid bar, got {toks}"
    assert stats["rewind_telemetry"]["trigger_reasons"]["zero_bar_eos"] == 1
    assert stats["rewind_telemetry"]["n_accepted"] == 1


def test_apply_selective_vcd_logits_eos_exempt_and_apc():
    # Vocab of 6 tokens: 0=eos, 1=dominant, 2=plausible_runner_up, 3=implausible_tail, 4=masked(-inf), 5=plausible_halluc
    eos_id = 0
    img_logits = torch.tensor([1.0, 5.0, 3.8, -4.0, float("-inf"), 4.2], dtype=torch.float32)
    # Blank image strongly prefers eos (20.0) and hallucinated token 5 (8.0), dislikes token 2 (-2.0)
    blank_logits = torch.tensor([20.0, 4.0, -2.0, -10.0, 0.0, 8.0], dtype=torch.float32)

    # alpha == 0.0 is an exact no-op
    out_zero = bar_kv_rewind.apply_selective_vcd_logits(img_logits, blank_logits, alpha=0.0, beta=0.1, eos_id=eos_id)
    assert torch.equal(out_zero, img_logits)

    # Selective VCD with alpha=0.4, beta=0.1, eos_id=0
    out = bar_kv_rewind.apply_selective_vcd_logits(img_logits, blank_logits, alpha=0.4, beta=0.1, eos_id=eos_id)
    # 1. eos_id is strictly exempt even though it is outside APC head AND blank_logits[0] == 20.0!
    assert float(out[eos_id].item()) == pytest.approx(float(img_logits[eos_id].item()))
    # 2. Implausible tail token 3 (P << 0.1 * max_P) is masked to -inf by APC
    assert out[3].item() == float("-inf")
    # 3. Grammar-masked token 4 stays -inf
    assert out[4].item() == float("-inf")
    # 4. Plausible tokens (1, 2, 5) follow exact (1 + alpha) * img - alpha * blank
    for idx in (1, 2, 5):
        expected = 1.4 * float(img_logits[idx].item()) - 0.4 * float(blank_logits[idx].item())
        assert float(out[idx].item()) == pytest.approx(expected, abs=1e-5)
    # 5. Visually grounded runner-up token 2 is boosted relative to blank-preferred token 5
    assert float(out[2].item()) > float(out[5].item())

    # Also verify eos_id exemption when eos_id IS the argmax (e.g. negative control abstention)
    nc_img = torch.tensor([8.0, 2.0, 1.0, -5.0], dtype=torch.float32)
    nc_blank = torch.tensor([15.0, 1.0, 1.0, -5.0], dtype=torch.float32)
    nc_out = bar_kv_rewind.apply_selective_vcd_logits(nc_img, nc_blank, alpha=0.5, beta=0.1, eos_id=0)
    assert float(nc_out[0].item()) == pytest.approx(8.0)
    assert int(nc_out.argmax().item()) == 0


def test_evaluate_sys_loop_visual_band_cosine_gate():
    cfg = bar_kv_rewind.BarRewindConfig(
        enabled=True,
        loop_dice_thr=0.90,
        loop_min_toks=8,
        sys_visual_cos_thr=0.85,
    )
    mon = bar_kv_rewind.BarKvRewindController(vocab_size=bekern_full.FULL_VOCAB_SIZE, cfg=cfg)
    t2i = bekern_full.FULL_TOKEN_TO_ID
    sys_toks = ["clef-G-2", "key+0", "time-4-4", "quarter", "C", "4", "quarter", "E", "4", "half", "G", "4", "bar"]

    # System 0
    for t in sys_toks[:-1]:
        mon.observe_token(t2i[t])
    assert mon.observe_token(t2i["bar"]) == "bar_close"
    mon.commit_bar_close("bar")
    assert mon.observe_token(t2i["<sys>"]) == "sys"

    # System 1 repeats identical tokens
    for t in sys_toks[:-1]:
        mon.observe_token(t2i[t])
    assert mon.observe_token(t2i["bar"]) == "bar_close"

    # Real musical repeat (clara-polonaise-op1n1): sys_visual_cos >= 0.85 -> NOT flagged!
    flagged_hi, dice_hi = mon.evaluate_sys_loop(sys_visual_cos=0.92)
    assert flagged_hi is False
    assert dice_hi >= 0.90
    r_hi, _ = mon.evaluate_trigger_a("bar", sys_visual_cos=0.92)
    assert r_hi is None

    # Exact threshold boundary 0.85 -> preserved (not flagged)
    flagged_eq, _ = mon.evaluate_sys_loop(sys_visual_cos=0.85)
    assert flagged_eq is False

    # Visually distinct copy-loop (debussy-lindaraja): sys_visual_cos < 0.85 -> FLAGGED!
    flagged_lo, dice_lo = mon.evaluate_sys_loop(sys_visual_cos=0.40)
    assert flagged_lo is True
    assert dice_lo >= 0.90
    r_lo, errs_lo = mon.evaluate_trigger_a("bar", sys_visual_cos=0.40)
    assert r_lo == "cross_sys_loop"
    assert errs_lo["loop_dice"] >= 0.90

    # Backward compatibility when sys_visual_cos is None -> still flags
    flagged_none, _ = mon.evaluate_sys_loop(sys_visual_cos=None)
    assert flagged_none is True


class _ScriptedKvModel:
    """Minimal CPU-only scripted KV model for deterministic _beam_redecode_bar / generate tests."""

    def __init__(self, vocab_size: int, step_logits_fn):
        self.vocab_size = int(vocab_size)
        self._step_logits_fn = step_logits_fn
        self.mtp_heads = None

        class _Cfg:
            def __init__(self, vs: int):
                self.vocab_size = vs
                self.bekern_full = True
                self.mode_gate_conf_thresh = 0.5

            def resolved_bos_id(self) -> int:
                return bekern_full.BOS_ID

            def resolved_eos_id(self) -> int:
                return bekern_full.EOS_ID

        self.cfg = _Cfg(vocab_size)
        self.tok_emb_text = None
        self.lm_head_text = None
        self.text_mode_gate = None

    def encode_image(self, images: torch.Tensor, return_aux: bool = True):
        mem = torch.zeros((images.shape[0], 4, 8), dtype=torch.float32)
        return mem, ({} if return_aux else None), {"coord_feat": None}

    def precompute_cross_kv(self, mem: torch.Tensor, coord_feat=None):
        return []

    def _slice_music_prefix_kvs(self, past_kvs, start: int, end: int):
        return list(past_kvs[start:end])

    def _decode_tokens_impl(
        self,
        tok_ids: torch.Tensor,
        memory=None,
        return_mtp: bool = False,
        return_aux: bool = False,
        past_kvs=None,
        use_cache: bool = True,
        apply_tok_dropout: bool = False,
        out_extra=None,
    ):
        hist = list(past_kvs) if past_kvs is not None else []
        seq = tok_ids[0].tolist()
        out_lg = []
        for tid in seq:
            hist.append(int(tid))
            lg = self._step_logits_fn(list(hist), self.vocab_size)
            out_lg.append(lg)
        logits = torch.stack(out_lg, dim=0).unsqueeze(0)
        return logits, None, None, None, hist


def test_fix_a_visual_kl_rejects_barline_only_swap():
    """Fix A: pure visual_kl rewind on a 0-err bar must NEVER accept a barline-only swap."""
    t2i = bekern_full.FULL_TOKEN_TO_ID
    vs = bekern_full.FULL_VOCAB_SIZE
    cfg = bar_kv_rewind.BarRewindConfig(enabled=True, beam_k=4, max_lp_drop=2.5, visual_kl_enabled=True)
    mon = bar_kv_rewind.BarAnchorMonitor(vocab_size=vs, cfg=cfg)
    for tok in ("<schema:full>", "clef-G-2", "key+0", "time-4-4"):
        mon.observe_token(t2i[tok])
    anchor = mon.snapshot_anchor(
        kv_len=4,
        out_len=5,
        trigger_id=t2i["time-4-4"],
        guard_state=None,
        text_span_count=0,
        pending_close=False,
    )
    failed_toks = ["whole", "C", "4", "bar"]
    failed_ids = [t2i[t] for t in failed_toks]

    # Model strongly prefers the exact same body `whole C 4` and at the barline prefers
    # `bar` (banned) then `bar-double` / `bar-light-heavy` (must also be rejected!).
    def _logits_fn(hist, vocab_size):
        lg = torch.full((vocab_size,), -20.0, dtype=torch.float32)
        pos = len(hist) - 1  # 0 after trigger_id
        if pos == 0:
            lg[t2i["whole"]] = 10.0
        elif pos == 1:
            lg[t2i["C"]] = 10.0
        elif pos == 2:
            lg[t2i["4"]] = 10.0
        elif pos == 3:
            lg[t2i["bar"]] = 10.0
            lg[t2i["bar-double"]] = 9.9
            lg[t2i["bar-light-heavy"]] = 9.8
        return lg

    model = _ScriptedKvModel(vs, _logits_fn)
    win = bar_kv_rewind._beam_redecode_bar(
        model=model,
        past_kvs_anchor=[],
        anchor=anchor,
        monitor=mon,
        failed_bar_ids=failed_ids,
        failed_raw_lp=-0.1,
        eos_id=bekern_full.EOS_ID,
        cfg=cfg,
        device=torch.device("cpu"),
        trig_reason="visual_kl",
        failed_errs={"meter_err": 0.0, "voice_err": 0.0, "staff_err": 0.0, "max_reg_jump": 0.0},
    )
    assert win is None, f"visual_kl must never accept a barline-only swap, got {win}"


def test_fix_b_rejects_partial_staff_fragment_bar_on_conductor_score():
    """Fix B: reject rewind candidates that worsen |staves - header_staves| or fragment 8+st bars."""
    t2i = bekern_full.FULL_TOKEN_TO_ID
    vs = bekern_full.FULL_VOCAB_SIZE
    cfg = bar_kv_rewind.BarRewindConfig(enabled=True, beam_k=4, max_lp_drop=5.0)
    mon = bar_kv_rewind.BarAnchorMonitor(vocab_size=vs, cfg=cfg)
    mon.observe_token(t2i["<schema:full>"])
    for _ in range(8):
        for tok in ("<part>", "<staff-def>", "clef-G-2", "key+0", "time-4-4"):
            mon.observe_token(t2i[tok])
    anchor = mon.snapshot_anchor(
        kv_len=10,
        out_len=11,
        trigger_id=t2i["time-4-4"],
        guard_state=None,
        text_span_count=0,
        pending_close=False,
    )
    # Failed bar had all 8 staves (7 <staff> separators) with a minor meter error on staff 0
    failed_toks = ["half", "C", "4"] + ["<staff>", "whole", "C", "4"] * 7 + ["bar"]
    failed_ids = [t2i[t] for t in failed_toks]

    # Model proposes a 1-staff fragment bar (`whole C 4 bar`) — must be REJECTED!
    def _logits_fn(hist, vocab_size):
        lg = torch.full((vocab_size,), -20.0, dtype=torch.float32)
        pos = len(hist) - 1
        if pos == 0:
            lg[t2i["whole"]] = 10.0
        elif pos == 1:
            lg[t2i["C"]] = 10.0
        elif pos == 2:
            lg[t2i["4"]] = 10.0
        elif pos == 3:
            lg[t2i["bar"]] = 10.0
        return lg

    model = _ScriptedKvModel(vs, _logits_fn)
    win = bar_kv_rewind._beam_redecode_bar(
        model=model,
        past_kvs_anchor=[],
        anchor=anchor,
        monitor=mon,
        failed_bar_ids=failed_ids,
        failed_raw_lp=-0.5,
        eos_id=bekern_full.EOS_ID,
        cfg=cfg,
        device=torch.device("cpu"),
        trig_reason="meter",
        failed_errs={"meter_err": 2.0, "voice_err": 0.0, "staff_err": 0.0, "max_reg_jump": 0.0},
    )
    assert win is None, f"8-staff conductor score must reject 1-staff fragment bar, got {win}"


def test_fix_c_tab_staff_guard_and_4bar_percussion_loop():
    """Fix C: TAB staves exempt from meter/visual_kl triggers; 4-bar unpitched loop caught at 3x."""
    t2i = bekern_full.FULL_TOKEN_TO_ID
    vs = bekern_full.FULL_VOCAB_SIZE
    cfg = bar_kv_rewind.BarRewindConfig(
        enabled=True,
        visual_kl_enabled=True,
        visual_kl_conf_thr=0.80,
        loop_dice_thr=0.90,
        loop_min_toks=6,
    )
    mon_tab = bar_kv_rewind.BarAnchorMonitor(vocab_size=vs, cfg=cfg)
    for tok in ("<schema:full>", "<part>", "<staff-def>", "lines-6", "clef-T-6", "key+0", "time-4-4"):
        mon_tab.observe_token(t2i[tok])
    assert 0 in mon_tab.tab_staves
    # Prime bar 0 so anacrusis exemption is off
    for tok in ("whole", "E", "2"):
        mon_tab.observe_token(t2i[tok])
    mon_tab.observe_token(t2i["bar"])
    mon_tab.commit_bar_close("bar")
    # Bar 1: severe underfill/overflow (5 quarter notes in 4/4) on TAB staff -> meter_err MUST be 0.0
    for _ in range(5):
        for tok in ("quarter", "E", "2"):
            mon_tab.observe_token(t2i[tok], prob=0.99, logprob=-0.01)
    errs = mon_tab.compute_bar_errors("bar")
    assert errs["meter_err"] == 0.0
    assert mon_tab.should_check_visual_kl() is False

    # 4-bar unpitched percussion cycle repeated 3 times (12 bars total)
    mon_perc = bar_kv_rewind.BarAnchorMonitor(vocab_size=vs, cfg=cfg)
    for tok in ("<schema:full>", "clef-G-2", "key+0", "time-4-4"):
        mon_perc.observe_token(t2i[tok])
    cycle4 = [
        ["unpitched", "quarter", "nh-x", "unpitched", "quarter", "nh-x", "unpitched", "half", "nh-x"],
        ["unpitched", "half", "nh-x", "unpitched", "half", "nh-x"],
        ["unpitched", "quarter", "nh-x", "unpitched", "half", "nh-x", "unpitched", "quarter", "nh-x"],
        ["unpitched", "whole", "nh-x"],
    ]
    for rep in range(3):
        for b_i, bar_body in enumerate(cycle4):
            for tok in bar_body:
                mon_perc.observe_token(t2i[tok])
            ev = mon_perc.observe_token(t2i["bar"])
            assert ev == "bar_close"
            reason, dice = mon_perc.evaluate_bar_loop()
            if rep == 2 and b_i == 3:
                assert reason == "loop_4bar"
                assert dice >= 0.90
            mon_perc.commit_bar_close("bar")


def test_fix_d_header_barline_ignored_and_cross_sys_loop_slot_reserved():
    """Fix D: ignore BAR_LIKES in leading header; reserve >=1 rewind slot for cross_sys_loop."""
    t2i = bekern_full.FULL_TOKEN_TO_ID
    vs = bekern_full.FULL_VOCAB_SIZE
    cfg = bar_kv_rewind.BarRewindConfig(enabled=True, max_rewinds_per_page=3, cross_sys_loop_enabled=True)
    mon = bar_kv_rewind.BarAnchorMonitor(vocab_size=vs, cfg=cfg)

    for tok in ("<schema:full>", "<group>", "brace", "<part>", "<staff-def>"):
        assert mon.observe_token(t2i[tok]) == "normal"
    assert mon.in_leading_bar_header is True
    # Stray barline inside leading header must be ignored (returns "normal", NOT "bar_close")
    assert mon.observe_token(t2i["bar"]) == "normal"
    assert mon.observe_token(t2i["bar-double"]) == "normal"
    assert mon.in_leading_bar_header is True

    # Now finish header and emit a real bar -> must return "bar_close"
    for tok in ("clef-G-2", "key+0", "time-4-4", "whole", "C", "4"):
        assert mon.observe_token(t2i[tok]) == "normal"
    assert mon.in_leading_bar_header is False
    assert mon.observe_token(t2i["bar"]) == "bar_close"

    # End-to-end budget reservation test: 4 meter-failing bars in sys0 with max_rewinds_per_page=3
    # must spend at most 2 slots on `meter`, preserving 1 dedicated slot for `cross_sys_loop`.
    script = [
        "<schema:full>", "clef-G-2", "key+0", "time-4-4",
        # Bar 0 (valid)
        "whole", "C", "4", "bar",
        # Bar 1, 2, 3, 4 (all underfilled: half C 4 bar -> meter error)
        "half", "C", "4", "bar",
        "half", "D", "4", "bar",
        "half", "E", "4", "bar",
        "half", "F", "4", "bar",
    ]
    script_ids = [t2i[t] for t in script] + [bekern_full.EOS_ID]

    def _script_logits(hist, vocab_size):
        lg = torch.full((vocab_size,), -20.0, dtype=torch.float32)
        idx = len(hist) - 1  # hist starts with [BOS]
        if 0 <= idx < len(script_ids):
            lg[script_ids[idx]] = 10.0
        else:
            lg[bekern_full.EOS_ID] = 10.0
        return lg

    model = _ScriptedKvModel(vs, _script_logits)
    img = torch.zeros((1, 1, 32, 32), dtype=torch.float32)
    _seq, stats = bar_kv_rewind.generate_with_bar_kv_rewind(
        model,
        img,
        max_len=64,
        cfg=bar_kv_rewind.BarRewindConfig(enabled=True, max_rewinds_per_page=3, cross_sys_loop_enabled=True),
        use_grammar=False,
        use_mtp_spec=False,
    )
    tel = stats["rewind_telemetry"]
    assert tel["trigger_reasons"]["meter"] == 2, f"expected meter capped at 2 (1 slot reserved for cross_sys_loop), got {tel}"
    assert tel["n_triggered"] == 2


def test_init_decode_out_extra_populates_for_query_spatial_bias():
    """_init_decode_out_extra must return populated dict with mem_y_norm when use_query_spatial_bias=True."""
    import types
    import eval_uni_suite31 as E

    mem_y = torch.linspace(0.0, 1.0, 8, dtype=torch.float32).unsqueeze(0)
    router_info = {"mem_y_norm": mem_y}

    model_off = types.SimpleNamespace(
        cfg=types.SimpleNamespace(use_query_spatial_bias=False),
        band_bias_alpha=None,
        eos_progress_gate=None,
    )
    assert E._init_decode_out_extra(model_off, router_info, 1, torch.device("cpu")) is None

    model_on = types.SimpleNamespace(
        cfg=types.SimpleNamespace(use_query_spatial_bias=True),
        band_bias_alpha=None,
        eos_progress_gate=None,
    )
    extra = E._init_decode_out_extra(model_on, router_info, 1, torch.device("cpu"))
    assert extra is not None
    assert "mem_y_norm" in extra
    assert torch.equal(extra["mem_y_norm"], mem_y)


def test_bar_kv_rewind_threads_out_extra_with_query_spatial_bias():
    """bar_kv_rewind must thread out_extra (with mem_y_norm) into _decode_tokens_impl across main loop & rewind."""
    import types

    t2i = bekern_full.FULL_TOKEN_TO_ID
    vs = bekern_full.FULL_VOCAB_SIZE
    mem_y = torch.linspace(0.0, 1.0, 4, dtype=torch.float32).unsqueeze(0)
    seen_out_extras = []

    class _QsbCaptureModel:
        def __init__(self):
            self.cfg = types.SimpleNamespace(
                vocab_size=vs,
                bekern_full=True,
                mode_gate_conf_thresh=0.5,
                use_query_spatial_bias=True,
                resolved_bos_id=lambda: bekern_full.BOS_ID,
                resolved_eos_id=lambda: bekern_full.EOS_ID,
            )
            self.band_bias_alpha = None
            self.eos_progress_gate = None
            self.mtp_heads = None
            self.tok_emb_text = None
            self.lm_head_text = None
            self.text_mode_gate = None
            # Header + underfilled bar 1 (triggers meter rewind) + EOS
            self.header = [t2i["<schema:full>"], t2i["clef-G-2"], t2i["key+0"], t2i["time-4-4"]]
            self.bar0 = [t2i["whole"], t2i["C"], t2i["4"], t2i["bar"]]
            self.bad_bar1 = [t2i["half"], t2i["D"], t2i["4"], t2i["bar"]]
            self.good_bar1 = [t2i["whole"], t2i["D"], t2i["4"], t2i["bar"]]

        def encode_image(self, images, return_aux=True):
            return torch.zeros((1, 4, 8)), {}, {"mem_y_norm": mem_y}

        def precompute_cross_kv(self, mem, coord_feat=None):
            return []

        def _slice_music_prefix_kvs(self, past_kvs, start, end):
            return list(past_kvs[start:end])

        def _decode_tokens_impl(
            self,
            tok_ids,
            memory=None,
            return_mtp=False,
            return_aux=False,
            past_kvs=None,
            use_cache=True,
            apply_tok_dropout=False,
            out_extra=None,
        ):
            seen_out_extras.append(out_extra)
            hist = list(past_kvs or [])
            seq = tok_ids[0].tolist()
            logits = torch.full((1, len(seq), vs), -20.0)
            prefix_end = len(self.header) + len(self.bar0)
            for i, tid in enumerate(seq):
                hist.append(tid)
                n_emitted = len(hist) - 1
                if n_emitted < len(self.header):
                    logits[0, i, self.header[n_emitted]] = 10.0
                elif n_emitted < prefix_end:
                    logits[0, i, self.bar0[n_emitted - len(self.header)]] = 10.0
                elif n_emitted == prefix_end:
                    # Prefer bad `half` first, runner-up `whole` for rewind
                    logits[0, i, t2i["half"]] = 10.0
                    logits[0, i, t2i["whole"]] = 9.0
                elif n_emitted < prefix_end + len(self.bad_bar1):
                    idx = n_emitted - prefix_end
                    chosen_start = hist[1 + prefix_end] if len(hist) > 1 + prefix_end else t2i["half"]
                    bar_seq = self.good_bar1 if chosen_start == t2i["whole"] else self.bad_bar1
                    logits[0, i, bar_seq[idx]] = 10.0
                else:
                    logits[0, i, bekern_full.EOS_ID] = 10.0
            return logits, None, None, None, hist

    img = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    cfg = bar_kv_rewind.BarRewindConfig(enabled=True, beam_k=4, max_rewinds_per_page=2)
    _seq, stats = bar_kv_rewind.generate_with_bar_kv_rewind(
        _QsbCaptureModel(), img, max_len=32, cfg=cfg, use_grammar=False, use_mtp_spec=False
    )
    assert stats["rewind_telemetry"]["n_triggered"] >= 1
    assert stats["rewind_telemetry"]["n_accepted"] == 1
    assert len(seen_out_extras) > 5
    for idx, ex in enumerate(seen_out_extras):
        assert ex is not None, f"call #{idx} received out_extra=None"
        assert "mem_y_norm" in ex, f"call #{idx} missing mem_y_norm"
        assert torch.equal(ex["mem_y_norm"], mem_y)


def test_zero_bar_eos_rejects_content_free_bar_rest_or_staff_bar():
    """zero_bar_eos must reject degenerate content-free bars (e.g. `bar-rest bar`) so it does not explode empty measures."""
    import types

    t2i = bekern_full.FULL_TOKEN_TO_ID
    vs = bekern_full.FULL_VOCAB_SIZE

    class _EmptyBarOnlyCollapseModel:
        def __init__(self):
            self.cfg = types.SimpleNamespace(
                vocab_size=vs,
                bekern_full=True,
                mode_gate_conf_thresh=0.5,
                resolved_bos_id=lambda: bekern_full.BOS_ID,
                resolved_eos_id=lambda: bekern_full.EOS_ID,
            )
            self.mtp_heads = None
            self.tok_emb_text = None
            self.lm_head_text = None
            self.text_mode_gate = None
            self.header = [t2i["<schema:full>"], t2i["clef-G-2"], t2i["key+0"], t2i["time-4-4"]]

        def encode_image(self, images, return_aux=True):
            return torch.zeros((1, 4, 8)), {}, {}

        def precompute_cross_kv(self, mem, coord_feat=None):
            return []

        def _slice_music_prefix_kvs(self, past_kvs, start, end):
            return list(past_kvs[start:end])

        def _decode_tokens_impl(
            self, tok_ids, memory=None, return_mtp=False, return_aux=False,
            past_kvs=None, use_cache=True, apply_tok_dropout=False, out_extra=None,
        ):
            hist = list(past_kvs or [])
            seq = tok_ids[0].tolist()
            logits = torch.full((1, len(seq), vs), -20.0)
            for i, tid in enumerate(seq):
                hist.append(tid)
                n_emitted = len(hist) - 1
                if n_emitted < len(self.header):
                    logits[0, i, self.header[n_emitted]] = 10.0
                elif n_emitted == len(self.header):
                    # Greedily terminate with <eos>; runner-up is content-free `bar-rest`
                    logits[0, i, bekern_full.EOS_ID] = 10.0
                    logits[0, i, t2i["bar-rest"]] = 8.0
                elif n_emitted == len(self.header) + 1:
                    logits[0, i, t2i["bar"]] = 10.0
                else:
                    logits[0, i, bekern_full.EOS_ID] = 10.0
            return logits, None, None, None, hist

    img = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    cfg = bar_kv_rewind.BarRewindConfig(enabled=True, beam_k=4, max_rewinds_per_page=2)
    seq, stats = bar_kv_rewind.generate_with_bar_kv_rewind(
        _EmptyBarOnlyCollapseModel(), img, max_len=24, cfg=cfg, use_grammar=False, use_mtp_spec=False
    )
    toks = [bekern_full.FULL_ID_TO_TOKEN[int(i)] for i in seq[0].tolist()]
    assert "bar-rest" not in toks and "bar" not in toks, f"Expected content-free zero_bar_eos candidate rejected, got {toks}"
    assert stats["rewind_telemetry"]["trigger_reasons"]["zero_bar_eos"] == 1
    assert stats["rewind_telemetry"]["n_accepted"] == 0


def test_consecutive_text_span_loop_cap_breaks_sys_lyr_loop():
    """Consecutive <sys_lyr> spans with zero intervening bar/note tokens must be capped and suppressed."""
    import types

    t2i = bekern_full.FULL_TOKEN_TO_ID
    vs = bekern_full.FULL_VOCAB_SIZE
    sys_lyr_id = t2i["<sys_lyr>"]
    close_id = int(bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID)

    class _SysLyrLoopModel:
        def __init__(self):
            self.cfg = types.SimpleNamespace(
                vocab_size=vs,
                bekern_full=True,
                mode_gate_conf_thresh=0.5,
                resolved_bos_id=lambda: bekern_full.BOS_ID,
                resolved_eos_id=lambda: bekern_full.EOS_ID,
            )
            self.mtp_heads = None
            self.tok_emb_text = None
            self.lm_head_text = None
            self.text_mode_gate = None

        def encode_image(self, images, return_aux=True):
            return torch.zeros((1, 4, 8)), {}, {}

        def precompute_cross_kv(self, mem, coord_feat=None):
            return []

        def _slice_music_prefix_kvs(self, past_kvs, start, end):
            return list(past_kvs[start:end])

        def _decode_tokens_impl(
            self, tok_ids, memory=None, return_mtp=False, return_aux=False,
            past_kvs=None, use_cache=True, apply_tok_dropout=False, out_extra=None,
        ):
            hist = list(past_kvs or [])
            seq = tok_ids[0].tolist()
            logits = torch.full((1, len(seq), vs), -20.0)
            for i, tid in enumerate(seq):
                hist.append(tid)
                if tid == sys_lyr_id:
                    logits[0, i, close_id] = 10.0
                else:
                    # Keep proposing <sys_lyr> forever unless suppressed, with <eos> as runner-up
                    logits[0, i, sys_lyr_id] = 10.0
                    logits[0, i, bekern_full.EOS_ID] = 5.0
            return logits, None, None, None, hist

    img = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    cfg = bar_kv_rewind.BarRewindConfig(
        enabled=True,
        max_consec_identical_text_spans=8,
        max_consec_same_tag_text_spans=16,
    )
    seq, stats = bar_kv_rewind.generate_with_bar_kv_rewind(
        _SysLyrLoopModel(), img, max_len=100, cfg=cfg, use_grammar=False, use_mtp_spec=False
    )
    ids = seq[0].tolist()
    n_sys_lyr = sum(1 for t in ids if t == sys_lyr_id)
    assert n_sys_lyr == 6, f"Expected loop capped at 6 <sys_lyr> spans, got {n_sys_lyr}"
    assert ids[-1] == bekern_full.EOS_ID
    assert stats["rewind_telemetry"]["trigger_reasons"]["text_span_loop"] >= 1


def test_bar_kv_rewind_forwards_scale_id_and_y_range_norm():
    """generate_with_bar_kv_rewind must forward optional scale_id and y_range_norm to model.encode_image."""
    import types

    vs = bekern_full.FULL_VOCAB_SIZE
    seen_enc_kwargs = []

    class _ScaleCaptureModel:
        def __init__(self):
            self.cfg = types.SimpleNamespace(
                vocab_size=vs,
                bekern_full=True,
                mode_gate_conf_thresh=0.5,
                resolved_bos_id=lambda: bekern_full.BOS_ID,
                resolved_eos_id=lambda: bekern_full.EOS_ID,
            )
            self.mtp_heads = None
            self.tok_emb_text = None
            self.lm_head_text = None
            self.text_mode_gate = None

        def encode_image(self, images, **kwargs):
            seen_enc_kwargs.append(kwargs)
            return torch.zeros((1, 4, 8)), {}, {}

        def precompute_cross_kv(self, mem, coord_feat=None):
            return []

        def _slice_music_prefix_kvs(self, past_kvs, start, end):
            return list(past_kvs[start:end])

        def _decode_tokens_impl(
            self, tok_ids, memory=None, return_mtp=False, return_aux=False,
            past_kvs=None, use_cache=True, apply_tok_dropout=False, out_extra=None,
        ):
            logits = torch.full((1, tok_ids.shape[1], vs), -20.0)
            logits[0, :, bekern_full.EOS_ID] = 10.0
            return logits, None, None, None, list(past_kvs or []) + tok_ids[0].tolist()

    img = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    cfg = bar_kv_rewind.BarRewindConfig(enabled=True)
    bar_kv_rewind.generate_with_bar_kv_rewind(
        _ScaleCaptureModel(),
        img,
        max_len=8,
        cfg=cfg,
        use_grammar=False,
        use_mtp_spec=False,
        scale_id=[2],
        y_range_norm=[[0.15, 0.85]],
    )
    assert len(seen_enc_kwargs) == 1
    assert torch.equal(seen_enc_kwargs[0]["scale_id"], torch.tensor([2], dtype=torch.long))
    assert torch.allclose(seen_enc_kwargs[0]["y_range_norm"], torch.tensor([[0.15, 0.85]], dtype=torch.float32))


def test_load_uni_checkpoint_autodetects_heads_and_warns_unexpected(tmp_path, capsys):
    """load_uni_checkpoint must auto-detect optional head/router flags from state_dict and warn on unexpected_keys."""
    import eval_uni_suite31 as E
    import uni_omr_v2

    full_cfg = uni_omr_v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=1,
        backbone_channels=(16, 32, 48, 64),
        vocab_size=64,
        max_mem_tokens=64,
        use_query_spatial_bias=True,
        use_upgear_head=True,
        use_system_ribbon_head=True,
        use_tag_insert_editor=True,
        learnable_router_blend=True,
    )
    model_src = uni_omr_v2.UniOMRv2Net(full_cfg)
    sd = dict(model_src.state_dict())
    # Inject a stray unexpected key to trigger the warning
    sd["stray_unexpected_module.weight"] = torch.zeros(1)

    # Save checkpoint with a legacy/stripped cfg omitting the 5 boolean flags
    stripped_cfg = {
        "d_model": 64,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_axial_layers": 1,
        "n_global_layers": 1,
        "n_dec_layers": 1,
        "backbone_channels": (16, 32, 48, 64),
        "vocab_size": 64,
        "max_mem_tokens": 64,
    }
    ckpt_path = tmp_path / "autodetect_test.pt"
    torch.save({"arch": "uni_omr_v2", "cfg": stripped_cfg, "model": sd, "step": 1}, ckpt_path)

    _, loaded_cfg, meta = E.load_uni_checkpoint(ckpt_path, torch.device("cpu"))
    assert loaded_cfg.use_query_spatial_bias is True
    assert loaded_cfg.use_upgear_head is True
    assert loaded_cfg.use_system_ribbon_head is True
    assert loaded_cfg.use_tag_insert_editor is True
    assert loaded_cfg.learnable_router_blend is True
    assert meta["unexpected_keys"] == ["stray_unexpected_module.weight"]
    captured = capsys.readouterr()
    assert "WARNING: 1 unexpected keys" in captured.out
    assert "stray_unexpected_module.weight" in captured.out


def test_bar_kv_rewind_strips_text_bos_eos_in_span_payload():
    """generate_with_bar_kv_rewind must strip TEXT_BOS_ID (256) / TEXT_EOS_ID (257) before bytes()."""
    import types

    vs = bekern_full.FULL_VOCAB_SIZE
    sys_lyr_id = int(bekern_full.FULL_TOKEN_TO_ID["<sys_lyr>"])
    close_id = int(bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID)

    class _DualTextSpanModel:
        def __init__(self):
            self.cfg = types.SimpleNamespace(
                vocab_size=vs,
                bekern_full=True,
                mode_gate_conf_thresh=0.5,
                resolved_bos_id=lambda: bekern_full.BOS_ID,
                resolved_eos_id=lambda: bekern_full.EOS_ID,
            )
            self.mtp_heads = None
            self.tok_emb_text = object()
            self.lm_head_text = object()
            self.text_mode_gate = None

        def encode_image(self, images, **kwargs):
            return torch.zeros((1, 4, 8)), {}, {}

        def precompute_cross_kv(self, mem, coord_feat=None):
            return []

        def _slice_mem_batch(self, mem, b):
            return mem[b : b + 1]

        def _slice_past_kvs_batch(self, past_kvs, b):
            return list(past_kvs)

        def _slice_music_prefix_kvs(self, past_kvs, start, end):
            return list(past_kvs[start:end])

        def _decode_utf8_text_span(self, mem_b, coord_b, past_kvs_b=None, open_tok_id=None, disable_cycle_guard=False):
            return [bekern_full.TEXT_BOS_ID, ord("l"), ord("a"), bekern_full.TEXT_EOS_ID]

        def _decode_tokens_impl(
            self, tok_ids, memory=None, return_mtp=False, return_aux=False,
            past_kvs=None, use_cache=True, apply_tok_dropout=False, out_extra=None,
        ):
            hist = list(past_kvs or [])
            seq = tok_ids[0].tolist()
            logits = torch.full((1, len(seq), vs), -20.0)
            for i, tid in enumerate(seq):
                hist.append(tid)
                if tid == sys_lyr_id:
                    logits[0, i, close_id] = 10.0
                else:
                    logits[0, i, sys_lyr_id] = 10.0
                    logits[0, i, bekern_full.EOS_ID] = 5.0
            return logits, None, None, None, hist

    img = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    cfg = bar_kv_rewind.BarRewindConfig(
        enabled=True,
        max_consec_identical_text_spans=3,
        max_consec_same_tag_text_spans=16,
    )
    seq, stats = bar_kv_rewind.generate_with_bar_kv_rewind(
        _DualTextSpanModel(), img, max_len=40, cfg=cfg, use_grammar=False, use_mtp_spec=False
    )
    ids = seq[0].tolist()
    assert ids[-1] == bekern_full.EOS_ID
    assert sum(1 for t in ids if t == sys_lyr_id) == 3
    assert len(stats["text_spans"]) == 3
    assert stats["text_spans"][0] == [bekern_full.TEXT_BOS_ID, ord("l"), ord("a"), bekern_full.TEXT_EOS_ID]


def test_part_name_span_clears_leading_header_and_hardens_zero_bar_eos():
    """P0 deadlock fix: <part_name> ... </text_span> must clear _in_part_name_span and in_leading_bar_header."""
    import types

    t2i = bekern_full.FULL_TOKEN_TO_ID
    vs = bekern_full.FULL_VOCAB_SIZE
    cfg = bar_kv_rewind.BarRewindConfig(enabled=True, beam_k=4, max_rewinds_per_page=2)

    # 1. Monitor unit test via observe_token() (both with empty dual-head payload and with body tokens)
    mon = bar_kv_rewind.BarAnchorMonitor(vocab_size=vs, cfg=cfg)
    for tok in ("<schema:full>", "<part>", "<staff-def>", "lines-5", "<part_name>"):
        assert mon.observe_token(t2i[tok]) == "normal"
    assert mon._in_part_name_span is True
    assert mon.in_leading_bar_header is True
    assert mon.in_text_span() is True

    # Closing </text_span> while in_txt=True MUST clear _in_part_name_span
    assert mon.observe_token(t2i["</text_span>"]) == "normal"
    assert mon._in_part_name_span is False
    assert mon.in_text_span() is False
    assert mon.in_leading_bar_header is True

    for tok in ("clef-G-2", "key+0", "time-4-4"):
        assert mon.observe_token(t2i[tok]) == "normal"
    assert mon.in_leading_bar_header is True

    # First musical note clears in_leading_bar_header -> barline MUST be counted (NOT swallowed!)
    assert mon.observe_token(t2i["quarter"]) == "normal"
    assert mon.in_leading_bar_header is False
    for tok in ("C", "4", "quarter", "D", "4", "half", "E", "4"):
        assert mon.observe_token(t2i[tok]) == "normal"
    assert mon.observe_token(t2i["bar"]) == "bar_close"
    mon.commit_bar_close("bar")
    assert mon.total_bars == 1
    assert mon.evaluate_zero_bar_eos() is False

    # Belt-and-suspenders: evaluate_zero_bar_eos() never fires if a barline token is in cur_sys_toks or decoded_toks
    mon_b = bar_kv_rewind.BarAnchorMonitor(vocab_size=vs, cfg=cfg)
    for tok in ("<schema:full>", "clef-G-2", "time-4-4"):
        mon_b.observe_token(t2i[tok])
    assert mon_b.evaluate_zero_bar_eos() is True
    assert mon_b.evaluate_zero_bar_eos(decoded_toks=["clef-G-2", "time-4-4", "whole", "C", "4", "bar"]) is False
    mon_b.cur_sys_toks.append("bar")
    assert mon_b.evaluate_zero_bar_eos() is False

    # 2. Non-header musical tokens (rest, bar-rest, voice-1, <chord>) clear in_leading_bar_header outside text span
    for mtok in ("rest", "bar-rest", "voice-1", "<chord>"):
        mon_m = bar_kv_rewind.BarAnchorMonitor(vocab_size=vs, cfg=cfg)
        for tok in ("<schema:full>", "<part_name>", "</text_span>", "clef-G-2", "time-4-4"):
            mon_m.observe_token(t2i[tok])
        assert mon_m.in_leading_bar_header is True
        mon_m.observe_token(t2i[mtok])
        assert mon_m.in_leading_bar_header is False, f"{mtok} failed to clear in_leading_bar_header"

    # 3. End-to-end generate_with_bar_kv_rewind with `<part_name> Piano </text_span>`
    part_name_id = t2i["<part_name>"]
    close_id = int(bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID)
    seq_toks = [
        "<schema:full>",
        "<part>",
        "<staff-def>",
        "lines-5",
        "<part_name>",
        # `</text_span>` is injected automatically by pending_close when can_decode_text=True
        "clef-G-2",
        "key+0",
        "time-4-4",
        "quarter",
        "C",
        "4",
        "quarter",
        "D",
        "4",
        "half",
        "E",
        "4",
        "bar",
        "whole",
        "F",
        "4",
        "bar-light-heavy",
    ]
    seq_ids = [t2i[t] for t in seq_toks] + [bekern_full.EOS_ID]

    class _PartNamePianoModel:
        def __init__(self):
            self.cfg = types.SimpleNamespace(
                vocab_size=vs,
                bekern_full=True,
                mode_gate_conf_thresh=0.5,
                resolved_bos_id=lambda: bekern_full.BOS_ID,
                resolved_eos_id=lambda: bekern_full.EOS_ID,
            )
            self.mtp_heads = None
            self.tok_emb_text = object()
            self.lm_head_text = object()
            self.text_mode_gate = None

        def encode_image(self, images, **kwargs):
            return torch.zeros((1, 4, 8)), {}, {}

        def precompute_cross_kv(self, mem, coord_feat=None):
            return []

        def _slice_mem_batch(self, mem, b):
            return mem[b : b + 1]

        def _slice_past_kvs_batch(self, past_kvs, b):
            return list(past_kvs)

        def _slice_music_prefix_kvs(self, past_kvs, start, end):
            return list(past_kvs[start:end])

        def _decode_utf8_text_span(self, mem_b, coord_b, past_kvs_b=None, open_tok_id=None, disable_cycle_guard=False):
            return [bekern_full.TEXT_BOS_ID, *b"Piano", bekern_full.TEXT_EOS_ID]

        def _decode_tokens_impl(
            self, tok_ids, memory=None, return_mtp=False, return_aux=False,
            past_kvs=None, use_cache=True, apply_tok_dropout=False, out_extra=None,
        ):
            hist = list(past_kvs or [])
            seq = tok_ids[0].tolist()
            logits = torch.full((1, len(seq), vs), -20.0)
            for i, tid in enumerate(seq):
                hist.append(tid)
                # Count emitted tokens ignoring injected </text_span>
                n_emitted = sum(1 for x in hist[1:] if x != close_id)
                if n_emitted < len(seq_ids):
                    logits[0, i, seq_ids[n_emitted]] = 10.0
                else:
                    logits[0, i, bekern_full.EOS_ID] = 10.0
            return logits, None, None, None, hist

    img = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    out_seq, stats = bar_kv_rewind.generate_with_bar_kv_rewind(
        _PartNamePianoModel(),
        img,
        max_len=64,
        cfg=cfg,
        use_grammar=True,
        use_mtp_spec=False,
    )
    tel = stats["rewind_telemetry"]
    out_toks = [bekern_full.FULL_ID_TO_TOKEN[int(i)] for i in out_seq[0].tolist()]
    assert out_toks.count("bar") == 1 and out_toks.count("bar-light-heavy") == 1
    assert part_name_id in out_seq[0].tolist() and close_id in out_seq[0].tolist()
    assert tel["bars_checked"] == 2
    assert tel["trigger_reasons"]["zero_bar_eos"] == 0
    assert tel["n_triggered"] == 0


def test_cross_sys_loop_catches_non_adjacent_sys0_copy_after_bar_light_heavy():
    """als03-fiddle-strathspey: sys[3] copying sys[0] after bar-light-heavy + bar-rests must trigger cross_sys_loop."""
    t2i = bekern_full.FULL_TOKEN_TO_ID
    cfg = bar_kv_rewind.BarRewindConfig(
        enabled=True,
        loop_dice_thr=0.90,
        loop_min_toks=8,
        max_prior_sys_history=8,
    )
    mon = bar_kv_rewind.BarAnchorMonitor(vocab_size=bekern_full.FULL_VOCAB_SIZE, cfg=cfg)

    def _emit(toks):
        ev = "normal"
        for t in toks:
            ev = mon.observe_token(t2i[t])
        return ev

    # sys[0]: Full Layer-0 header + 2 bars of notes
    sys0_body = [
        "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4", "bar",
        "quarter", "G", "4", "quarter", "A", "4", "quarter", "B", "4", "quarter", "C", "5", "bar",
    ]
    _emit(["<schema:full>", "<part>", "<staff-def>", "lines-5", "<part_name>", "</text_span>", "clef-G-2", "key+0", "time-4-4"])
    _emit(sys0_body[:13])
    mon.commit_bar_close("bar")
    _emit(sys0_body[13:])
    mon.commit_bar_close("bar")
    assert _emit(["<sys>"]) == "sys"
    assert mon.last_sys_loop_flagged is False

    # sys[1]: Different music
    _emit(["clef-G-2", "key+0", "half", "D", "4", "half", "E", "4", "bar", "half", "F", "4", "half", "G", "4", "bar"])
    mon.commit_bar_close("bar")
    assert _emit(["<sys>"]) == "sys"
    assert mon.last_sys_loop_flagged is False

    # sys[2]: Ends with bar-light-heavy + bar-rests (totally different from sys[0])
    _emit(["clef-G-2", "key+0", "half", "A", "4", "half", "B", "4", "bar-light-heavy"])
    mon.commit_bar_close("bar-light-heavy")
    _emit(["bar-rest", "bar"])
    mon.commit_bar_close("bar")
    _emit(["bar-rest", "bar"])
    mon.commit_bar_close("bar")
    assert _emit(["<sys>"]) == "sys"
    assert mon.last_sys_loop_flagged is False

    # sys[3]: Copies sys[0] (shorter header + bar-light-heavy) -> MUST catch non-adjacent sys[0] copy!
    _emit(["clef-G-2", "key+0"])
    _emit(sys0_body[:13])
    mon.commit_bar_close("bar")
    assert _emit(sys0_body[13:-1]) == "normal"
    assert mon.observe_token(t2i["bar-light-heavy"]) == "bar_close"

    reason, errs = mon.evaluate_trigger_a("bar-light-heavy")
    assert reason == "cross_sys_loop"
    assert errs["loop_dice"] >= 0.90

    # Visual cosine gate for non-adjacent pair (0, 3): >= 0.85 exempts, < 0.85 flags
    flagged_hi, _ = mon.evaluate_sys_loop(sys_visual_cos_pair_fn=lambda a, b: 0.91 if (a, b) == (0, 3) else 0.10)
    assert flagged_hi is False
    flagged_lo, dice_lo = mon.evaluate_sys_loop(sys_visual_cos_pair_fn=lambda a, b: 0.35 if (a, b) == (0, 3) else 0.95)
    assert flagged_lo is True and dice_lo >= 0.90

    # At <sys>, monitor records last_sys_loop_flagged
    assert mon.observe_token(t2i["<sys>"]) == "sys"
    assert mon.last_sys_loop_flagged is True
    assert mon.last_sys_loop_dice >= 0.90


def test_anchor_spam_cap_and_repeated_dir_span_guard():
    """@N anchor spam (> max(32, 2*n_notes)) & consecutive identical <dir> spans (percussion-01/aloha-oe)."""
    import types

    t2i = bekern_full.FULL_TOKEN_TO_ID
    vs = bekern_full.FULL_VOCAB_SIZE
    close_id = int(bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID)
    sys_lyr_id = t2i["<sys_lyr>"]
    dir_id = t2i["<dir>"]

    # 1. Single-head @N anchor runaway (@25..@69 on a 4-note system -> cap = max(32, 8) = 32)
    class _AnchorSpamModel:
        def __init__(self, anchors):
            self.cfg = types.SimpleNamespace(
                vocab_size=vs,
                bekern_full=True,
                mode_gate_conf_thresh=0.5,
                resolved_bos_id=lambda: bekern_full.BOS_ID,
                resolved_eos_id=lambda: bekern_full.EOS_ID,
            )
            self.mtp_heads = None
            self.tok_emb_text = None
            self.lm_head_text = None
            self.text_mode_gate = None
            self.prefix = [
                t2i["<schema:full>"], t2i["clef-G-2"], t2i["key+0"], t2i["time-4-4"],
                t2i["quarter"], t2i["C"], t2i["4"],
                t2i["quarter"], t2i["D"], t2i["4"],
                t2i["quarter"], t2i["E"], t2i["4"],
                t2i["quarter"], t2i["F"], t2i["4"],
                t2i["bar"], sys_lyr_id,
            ]
            self.anchors = [t2i[a] for a in anchors]

        def encode_image(self, images, **kwargs):
            return torch.zeros((1, 4, 8)), {}, {}

        def precompute_cross_kv(self, mem, coord_feat=None):
            return []

        def _slice_music_prefix_kvs(self, past_kvs, start, end):
            return list(past_kvs[start:end])

        def _decode_tokens_impl(
            self, tok_ids, memory=None, return_mtp=False, return_aux=False,
            past_kvs=None, use_cache=True, apply_tok_dropout=False, out_extra=None,
        ):
            hist = list(past_kvs or [])
            seq = tok_ids[0].tolist()
            logits = torch.full((1, len(seq), vs), -20.0)
            for i, tid in enumerate(seq):
                hist.append(tid)
                n_emitted = len(hist) - 1
                if close_id in hist[1:]:
                    logits[0, i, bekern_full.EOS_ID] = 10.0
                elif n_emitted < len(self.prefix):
                    logits[0, i, self.prefix[n_emitted]] = 10.0
                else:
                    a_idx = n_emitted - len(self.prefix)
                    if a_idx < len(self.anchors):
                        logits[0, i, self.anchors[a_idx]] = 10.0
                    else:
                        logits[0, i, close_id] = 10.0
            return logits, None, None, None, hist

    img = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    cfg = bar_kv_rewind.BarRewindConfig(enabled=True, max_text_span_anchors_min=32)

    # Case 1a: @25..@69 runaway -> must force </text_span> at @32, stopping @33..@69
    spam_seq1, spam_stats1 = bar_kv_rewind.generate_with_bar_kv_rewind(
        _AnchorSpamModel([f"@{i}" for i in range(25, 70)]),
        img,
        max_len=120,
        cfg=cfg,
        use_grammar=True,
        use_mtp_spec=False,
    )
    toks1 = [bekern_full.FULL_ID_TO_TOKEN[int(i)] for i in spam_seq1[0].tolist()]
    assert "</text_span>" in toks1
    assert "@33" not in toks1 and "@69" not in toks1
    assert spam_stats1["rewind_telemetry"]["trigger_reasons"]["text_span_loop"] >= 1

    # Case 1b: @132..@148 runaway -> must stop immediately after @132
    spam_seq2, spam_stats2 = bar_kv_rewind.generate_with_bar_kv_rewind(
        _AnchorSpamModel([f"@{i}" for i in range(132, 149)]),
        img,
        max_len=80,
        cfg=cfg,
        use_grammar=False,
        use_mtp_spec=False,
    )
    toks2 = [bekern_full.FULL_ID_TO_TOKEN[int(i)] for i in spam_seq2[0].tolist()]
    assert "</text_span>" in toks2
    assert "@133" not in toks2 and "@148" not in toks2
    assert spam_stats2["rewind_telemetry"]["trigger_reasons"]["text_span_loop"] >= 1

    # Case 1c: Dual-head @N anchor trim helper respects cap=32 and sys_lyr max_note_count=4
    raw_dual = [bekern_full.TEXT_BOS_ID, *(" ".join(f"@{i}" for i in range(25, 70))).encode("utf-8"), bekern_full.TEXT_EOS_ID]
    trimmed_dual, did_trim = bar_kv_rewind._trim_excess_text_span_anchors(raw_dual, max_anchors=32)
    assert did_trim is True
    assert "@32" not in bekern_full.decode_text_span_utf8(trimmed_dual)
    assert "@31" in bekern_full.decode_text_span_utf8(trimmed_dual)

    # Case 1d: 20-note system tightens <sys_lyr> cap to max(16, 20) = 20 (1x, not 2x) -> @0..@19 preserved, @20+ stopped
    lyr_ext_id = t2i["lyr-ext"]

    class _TwentyNoteAnchorModel(_AnchorSpamModel):
        def __init__(self, anchors_and_affixes):
            super().__init__(anchors_and_affixes)
            self.prefix = [
                t2i["<schema:full>"], t2i["clef-G-2"], t2i["key+0"], t2i["time-4-4"],
                *([t2i["16th"], t2i["C"], t2i["4"]] * 20),
                t2i["bar"], sys_lyr_id,
            ]

    affixed_50 = [tok for i in range(0, 50) for tok in (f"@{i}", "lyr-ext")]
    seq_20, stats_20 = bar_kv_rewind.generate_with_bar_kv_rewind(
        _TwentyNoteAnchorModel(affixed_50),
        img,
        max_len=160,
        cfg=cfg,
        use_grammar=False,
        use_mtp_spec=False,
    )
    toks_20 = [bekern_full.FULL_ID_TO_TOKEN[int(i)] for i in seq_20[0].tolist()]
    assert "@19" in toks_20
    assert "@20" not in toks_20 and "@49" not in toks_20
    assert stats_20["rewind_telemetry"]["trigger_reasons"]["text_span_loop"] >= 1

    # Case 1e: Bare monotonic counting loop (@0 @1 @2 ... @19 without affixes) breaks early at min_run=8
    seq_bare, stats_bare = bar_kv_rewind.generate_with_bar_kv_rewind(
        _TwentyNoteAnchorModel([f"@{i}" for i in range(0, 20)]),
        img,
        max_len=160,
        cfg=cfg,
        use_grammar=True,
        use_mtp_spec=False,
    )
    toks_bare = [bekern_full.FULL_ID_TO_TOKEN[int(i)] for i in seq_bare[0].tolist()]
    assert "</text_span>" in toks_bare
    assert "@8" not in toks_bare and "@19" not in toks_bare
    assert stats_bare["rewind_telemetry"]["trigger_reasons"]["text_span_loop"] >= 1

    # 2. Repeated identical closed <dir> spans (e.g. "R" repeated 10x with notes between) vs alternating R/L
    class _DirRepeatModel:
        def __init__(self, payloads):
            self.cfg = types.SimpleNamespace(
                vocab_size=vs,
                bekern_full=True,
                mode_gate_conf_thresh=0.5,
                resolved_bos_id=lambda: bekern_full.BOS_ID,
                resolved_eos_id=lambda: bekern_full.EOS_ID,
            )
            self.mtp_heads = None
            self.tok_emb_text = object()
            self.lm_head_text = object()
            self.text_mode_gate = None
            self.payloads = list(payloads)
            self._dir_idx = 0
            self.header = [t2i["<schema:full>"], t2i["clef-p-2"], t2i["key+0"], t2i["time-4-4"]]
            # Each note unit emits: unpitched quarter nh-x [<dir> (suppressed after 6 identical)]
            self.note_unit = [t2i["unpitched"], t2i["quarter"], t2i["nh-x"]]

        def encode_image(self, images, **kwargs):
            return torch.zeros((1, 4, 8)), {}, {}

        def precompute_cross_kv(self, mem, coord_feat=None):
            return []

        def _slice_mem_batch(self, mem, b):
            return mem[b : b + 1]

        def _slice_past_kvs_batch(self, past_kvs, b):
            return list(past_kvs)

        def _slice_music_prefix_kvs(self, past_kvs, start, end):
            return list(past_kvs[start:end])

        def _decode_utf8_text_span(self, mem_b, coord_b, past_kvs_b=None, open_tok_id=None, disable_cycle_guard=False):
            p = self.payloads[min(self._dir_idx, len(self.payloads) - 1)]
            self._dir_idx += 1
            return [bekern_full.TEXT_BOS_ID, *p.encode("utf-8"), bekern_full.TEXT_EOS_ID]

        def _decode_tokens_impl(
            self, tok_ids, memory=None, return_mtp=False, return_aux=False,
            past_kvs=None, use_cache=True, apply_tok_dropout=False, out_extra=None,
        ):
            hist = list(past_kvs or [])
            seq = tok_ids[0].tolist()
            logits = torch.full((1, len(seq), vs), -20.0)
            for i, tid in enumerate(seq):
                hist.append(tid)
                body = hist[1:]
                if len(body) < len(self.header):
                    logits[0, i, self.header[len(body)]] = 10.0
                else:
                    # Count notes started so far
                    n_notes = sum(1 for x in body if x == t2i["unpitched"])
                    last_tok = body[-1]
                    if last_tok == t2i["nh-x"]:
                        # Propose <dir> with bar-close / next-note fallback if <dir> is masked
                        logits[0, i, dir_id] = 10.0
                        if n_notes < len(self.payloads):
                            logits[0, i, t2i["unpitched"]] = 5.0
                        else:
                            logits[0, i, t2i["bar"]] = 5.0
                    elif last_tok == t2i["unpitched"]:
                        logits[0, i, t2i["quarter"]] = 10.0
                    elif last_tok == t2i["quarter"]:
                        logits[0, i, t2i["nh-x"]] = 10.0
                    elif last_tok == t2i["bar"]:
                        logits[0, i, bekern_full.EOS_ID] = 10.0
                    elif n_notes < len(self.payloads):
                        logits[0, i, t2i["unpitched"]] = 10.0
                    else:
                        logits[0, i, t2i["bar"]] = 10.0
            return logits, None, None, None, hist

    dir_cfg = bar_kv_rewind.BarRewindConfig(enabled=True, max_consec_identical_dir_spans=6)
    # 2a: 10 identical <dir> R </text_span> interleaved with notes -> capped at 6!
    rep_seq, rep_stats = bar_kv_rewind.generate_with_bar_kv_rewind(
        _DirRepeatModel(["R"] * 10),
        img,
        max_len=120,
        cfg=dir_cfg,
        use_grammar=False,
        use_mtp_spec=False,
    )
    assert sum(1 for t in rep_seq[0].tolist() if t == dir_id) == 6
    assert rep_stats["rewind_telemetry"]["trigger_reasons"]["text_span_loop"] >= 1

    # 2b: Alternating R / L sticking (12 spans) -> ALL 12 preserved!
    alt_seq, alt_stats = bar_kv_rewind.generate_with_bar_kv_rewind(
        _DirRepeatModel(["R", "L"] * 6),
        img,
        max_len=150,
        cfg=dir_cfg,
        use_grammar=False,
        use_mtp_spec=False,
    )
    assert sum(1 for t in alt_seq[0].tolist() if t == dir_id) == 12
    assert alt_stats["rewind_telemetry"]["trigger_reasons"]["text_span_loop"] == 0


def test_header_declared_staves_catches_bar0_mid_measure_split():
    """Bucket C Fix 1: leading header with >=2 <staff-def>s locks expected_sys_staves at header close."""
    t2i = bekern_full.FULL_TOKEN_TO_ID
    cfg = bar_kv_rewind.BarRewindConfig(enabled=True)
    mon = bar_kv_rewind.BarAnchorMonitor(vocab_size=bekern_full.FULL_VOCAB_SIZE, cfg=cfg)

    # 17-staff header (like holy-holy-holy)
    mon.observe_token(t2i["<schema:full>"])
    mon.observe_token(t2i["<group>"])
    mon.observe_token(t2i["brace"])
    mon.observe_token(t2i["<part>"])
    for _ in range(17):
        for tok in ("<staff-def>", "lines-5", "clef-G-2", "key+0", "time-4-4"):
            mon.observe_token(t2i[tok])
    assert mon.in_leading_bar_header is True
    assert mon.expected_sys_staves is None

    # First musical body token closes leading header and locks expected_sys_staves = 17
    mon.observe_token(t2i["quarter"])
    assert mon.in_leading_bar_header is False
    assert mon.expected_sys_staves == 17

    # Spurious BAR 0 mid-measure split after staff 7 of 17 (even underfilled on BAR 0!)
    mon.observe_token(t2i["C"])
    mon.observe_token(t2i["4"])
    for _ in range(6):
        for tok in ("<staff>", "quarter", "D", "4"):
            mon.observe_token(t2i[tok])
    assert mon.observe_token(t2i["bar"]) == "bar_close"
    reason, errs = mon.evaluate_trigger_a("bar")
    assert reason == "staff"
    assert errs["staff_err"] == 10.0
    assert errs["n_staves"] == 7.0

    # Multirest bar on BAR 0 remains exempt from staff_err while preserving expected_sys_staves == 17
    mon_mr = bar_kv_rewind.BarAnchorMonitor(vocab_size=bekern_full.FULL_VOCAB_SIZE, cfg=cfg)
    mon_mr.observe_token(t2i["<schema:full>"])
    for _ in range(17):
        for tok in ("<staff-def>", "lines-5", "clef-G-2", "key+0", "time-4-4"):
            mon_mr.observe_token(t2i[tok])
    for tok in ("<multirest>", "4"):
        mon_mr.observe_token(t2i[tok])
    assert mon_mr.expected_sys_staves == 17
    assert mon_mr.cur_bar_is_multirest is True
    assert mon_mr.observe_token(t2i["bar"]) == "bar_close"
    reason_mr, errs_mr = mon_mr.evaluate_trigger_a("bar")
    assert reason_mr is None and errs_mr["staff_err"] == 0.0
    mon_mr.commit_bar_close("bar")
    assert mon_mr.expected_sys_staves == 17


def test_loop_1bar_and_post_final_bar_loop_preserve_2x_repeats():
    """Bucket C Fix 2: loop_1bar (>=3x identical non-rest bar) + post_final_bar_loop (>=2 bars after bar-light-heavy)."""
    t2i = bekern_full.FULL_TOKEN_TO_ID
    cfg = bar_kv_rewind.BarRewindConfig(enabled=True, loop_dice_thr=0.90, loop_min_toks=8)

    # 1. Pitched 1-bar repeat: 2x is preserved (normal musical repeat), 3x triggers loop_1bar
    mon = bar_kv_rewind.BarAnchorMonitor(vocab_size=bekern_full.FULL_VOCAB_SIZE, cfg=cfg)
    for tok in ("<schema:full>", "clef-G-2", "key+0", "time-4-4"):
        mon.observe_token(t2i[tok])
    rep_bar = ["quarter", "D", "4", "quarter", "D", "4", "quarter", "D", "4", "quarter", "D", "4", "bar"]

    # Bar 0 (contains leading header in cur_bar_toks!) & Bar 1 (2x identical -> allowed!)
    for _ in range(2):
        assert _feed_bar_on(mon, t2i, rep_bar) == "bar_close"
        r, _ = mon.evaluate_trigger_a("bar")
        assert r is None
        mon.commit_bar_close("bar")

    # Bar 2 (3rd consecutive identical non-rest bar -> loop_1bar!)
    assert _feed_bar_on(mon, t2i, rep_bar) == "bar_close"
    r3, errs3 = mon.evaluate_trigger_a("bar")
    assert r3 == "loop_1bar"
    assert errs3["loop_dice"] == 1.0

    # 2. Unpitched short 1-bar repeat (< loop_min_toks per bar) also caught at 3x
    mon_u = bar_kv_rewind.BarAnchorMonitor(vocab_size=bekern_full.FULL_VOCAB_SIZE, cfg=cfg)
    for tok in ("<schema:full>", "clef-p-2", "key+0", "time-4-4"):
        mon_u.observe_token(t2i[tok])
    u_bar = ["unpitched", "whole", "nh-x", "bar"]
    for i in range(3):
        assert _feed_bar_on(mon_u, t2i, u_bar) == "bar_close"
        ru, _ = mon_u.evaluate_trigger_a("bar")
        if i < 2:
            assert ru is None
            mon_u.commit_bar_close("bar")
        else:
            assert ru == "loop_1bar"

    # 3. Post-bar-light-heavy continuation loop (>=2 rest/identical bars without <sys>)
    mon_f = bar_kv_rewind.BarAnchorMonitor(vocab_size=bekern_full.FULL_VOCAB_SIZE, cfg=cfg)
    for tok in ("<schema:full>", "clef-G-2", "key+0", "time-4-4", "whole", "C", "4"):
        mon_f.observe_token(t2i[tok])
    assert mon_f.observe_token(t2i["bar-light-heavy"]) == "bar_close"
    assert mon_f.evaluate_trigger_a("bar-light-heavy")[0] is None
    mon_f.commit_bar_close("bar-light-heavy")
    assert mon_f.cur_sys_has_final_bar is True

    # 1st trailing rest bar after bar-light-heavy -> not yet 2 bars
    assert _feed_bar_on(mon_f, t2i, ["bar-rest", "bar"]) == "bar_close"
    assert mon_f.evaluate_trigger_a("bar")[0] is None
    mon_f.commit_bar_close("bar")

    # 2nd trailing rest bar after bar-light-heavy without <sys> -> post_final_bar_loop!
    assert _feed_bar_on(mon_f, t2i, ["bar-rest", "bar"]) == "bar_close"
    rf, _ = mon_f.evaluate_trigger_a("bar")
    assert rf == "post_final_bar_loop"

    # <sys> resets post_final_bar_loop tracking
    assert mon_f.observe_token(t2i["<sys>"]) == "sys"
    assert mon_f.cur_sys_has_final_bar is False
    for _ in range(2):
        assert _feed_bar_on(mon_f, t2i, ["bar-rest", "bar"]) == "bar_close"
        assert mon_f.evaluate_trigger_a("bar")[0] is None
        mon_f.commit_bar_close("bar")

    # 4. End-to-end generate_with_bar_kv_rewind truncates post-bar-light-heavy loop to <eos>
    import types

    vs = bekern_full.FULL_VOCAB_SIZE

    class _PostFinalLoopModel:
        def __init__(self):
            self.cfg = types.SimpleNamespace(
                vocab_size=vs,
                bekern_full=True,
                mode_gate_conf_thresh=0.5,
                resolved_bos_id=lambda: bekern_full.BOS_ID,
                resolved_eos_id=lambda: bekern_full.EOS_ID,
            )
            self.mtp_heads = None
            self.tok_emb_text = None
            self.lm_head_text = None
            self.text_mode_gate = None
            self.seq = [
                t2i["<schema:full>"], t2i["clef-G-2"], t2i["key+0"], t2i["time-4-4"],
                t2i["whole"], t2i["C"], t2i["4"], t2i["bar-light-heavy"],
                *([t2i["bar-rest"], t2i["bar"]] * 5),
                bekern_full.EOS_ID,
            ]

        def encode_image(self, images, **kwargs):
            return torch.zeros((1, 4, 8)), {}, {}

        def precompute_cross_kv(self, mem, coord_feat=None):
            return []

        def _slice_music_prefix_kvs(self, past_kvs, start, end):
            return list(past_kvs[start:end])

        def _decode_tokens_impl(
            self, tok_ids, memory=None, return_mtp=False, return_aux=False,
            past_kvs=None, use_cache=True, apply_tok_dropout=False, out_extra=None,
        ):
            hist = list(past_kvs or [])
            seq = tok_ids[0].tolist()
            logits = torch.full((1, len(seq), vs), -20.0)
            for i, tid in enumerate(seq):
                hist.append(tid)
                pos = len(hist) - 1
                next_tid = self.seq[pos] if pos < len(self.seq) else bekern_full.EOS_ID
                logits[0, i, next_tid] = 10.0
            return logits, None, None, None, hist

    img = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    out_seq, out_stats = bar_kv_rewind.generate_with_bar_kv_rewind(
        _PostFinalLoopModel(),
        img,
        max_len=64,
        cfg=bar_kv_rewind.BarRewindConfig(enabled=True, max_rewinds_per_page=3),
        use_grammar=True,
        use_mtp_spec=False,
    )
    out_toks = [bekern_full.FULL_ID_TO_TOKEN[int(i)] for i in out_seq[0].tolist()]
    assert out_toks[-2:] == ["bar-light-heavy", "<eos>"]
    assert "bar-rest" not in out_toks
    assert out_stats["rewind_telemetry"]["trigger_reasons"]["post_final_bar_loop"] == 1


def test_prefix_cross_sys_loop_catches_78pct_partial_copy_with_visual_cos_gate():
    """Bucket C Fix 3: >=128-tok / 2-bar prefix Dice >= 0.78 catches partial-system copy-loops (debussy-lindaraja)."""
    t2i = bekern_full.FULL_TOKEN_TO_ID
    cfg = bar_kv_rewind.BarRewindConfig(
        enabled=True,
        loop_dice_thr=0.90,
        sys_prefix_loop_dice_thr=0.78,
        sys_prefix_loop_min_toks=128,
        sys_visual_cos_thr=0.85,
    )
    mon = bar_kv_rewind.BarAnchorMonitor(vocab_size=bekern_full.FULL_VOCAB_SIZE, cfg=cfg)

    def _make_bar(pitches):
        toks = []
        for p in pitches:
            toks.extend(["16th", p, "4"])
        toks.append("bar")
        return toks

    # Build a >=128-token metrically valid 4/4 system (4 bars x 49 toks = 196 toks)
    bar1 = _make_bar(["C", "D", "E", "F"] * 4)  # 49 toks (16x 16th = 4 beats)
    bar2 = _make_bar(["G", "A", "B", "C"] * 4)  # 49 toks
    bar3 = _make_bar(["D", "E", "F", "G"] * 4)  # 49 toks
    bar4 = _make_bar(["A", "B", "C", "D"] * 4)  # 49 toks
    bar_div = _make_bar(["F", "E", "D", "C"] * 4)  # 49 toks (divergent bar 4)

    for tok in ("<schema:full>", "clef-G-2", "key+0", "time-4-4"):
        mon.observe_token(t2i[tok])
    for b in (bar1, bar2, bar3, bar4):
        assert _feed_bar_on(mon, t2i, b) == "bar_close"
        mon.commit_bar_close("bar")
    assert mon.observe_token(t2i["<sys>"]) == "sys"

    # System 1 copies bars 1-3 (~76% of 148-tok system) + diverges in bar 4 -> whole-system Dice ~0.76 < 0.90,
    # while first 128 tokens / first 2 bars have >= 0.78 Dice match!
    for tok in ("clef-G-2", "key+0"):
        mon.observe_token(t2i[tok])
    for b in (bar1, bar2, bar3):
        assert _feed_bar_on(mon, t2i, b) == "bar_close"
        mon.commit_bar_close("bar")
    assert _feed_bar_on(mon, t2i, bar_div) == "bar_close"

    # Visually distinct band (cos=0.35 < 0.85) -> MUST flag cross_sys_loop!
    flagged_lo, dice_lo = mon.evaluate_sys_loop(sys_visual_cos=0.35)
    assert flagged_lo is True
    assert 0.78 <= dice_lo <= 1.0
    r_trig, errs_trig = mon.evaluate_trigger_a("bar", sys_visual_cos=0.35)
    assert r_trig == "cross_sys_loop"
    assert errs_trig["loop_dice"] >= 0.78

    # Visually identical band (cos=0.92 >= 0.85) -> exempt as real musical repeat!
    flagged_hi, _ = mon.evaluate_sys_loop(sys_visual_cos=0.92)
    assert flagged_hi is False

    # Partial 78%-82% prefix match within first 128 tokens (whole-system Dice < 0.90) -> caught by 0.78 prefix gate!
    mon_p = bar_kv_rewind.BarAnchorMonitor(vocab_size=bekern_full.FULL_VOCAB_SIZE, cfg=cfg)
    for tok in ("<schema:full>", "clef-G-2", "key+0", "time-4-4"):
        mon_p.observe_token(t2i[tok])
    for b in (bar1, bar2, bar3, bar4):
        _feed_bar_on(mon_p, t2i, b)
        mon_p.commit_bar_close("bar")
    mon_p.observe_token(t2i["<sys>"])

    # Replace 2nd half of bar3 + all of bar4 (~80% match on first 128 tokens, ~63% whole-system)
    bar3_jitter = _make_bar(["D", "E", "F", "G"] * 2 + ["A", "B", "C", "D"] * 2)
    for tok in ("clef-G-2", "key+0"):
        mon_p.observe_token(t2i[tok])
    for b in (bar1, bar2, bar3_jitter):
        _feed_bar_on(mon_p, t2i, b)
        mon_p.commit_bar_close("bar")
    assert _feed_bar_on(mon_p, t2i, bar_div) == "bar_close"
    cur_n = bar_kv_rewind._normalize_sys_bar_note_toks(mon_p.cur_sys_toks)
    prev_n = mon_p.prior_sys_norm_toks[-1]
    assert bar_kv_rewind._token_sequence_dice(cur_n, prev_n) < 0.90
    flagged_p, dice_p = mon_p.evaluate_sys_loop(sys_visual_cos=0.35)
    assert flagged_p is True and 0.78 <= dice_p <= 1.0
    assert mon_p.evaluate_sys_loop(sys_visual_cos=0.90)[0] is False


def test_sys_lyr_oob_hard_cap_verse_dedup_and_cross_system_counting_loop():
    """Verify @nidx < cur_sys_note_count, same-verse v=N dedup, 6-verse sys cap, and monotonic loop guards."""
    import types
    import decode_flags
    import text_decode_guards

    t2i = bekern_full.FULL_TOKEN_TO_ID
    vs = bekern_full.FULL_VOCAB_SIZE
    sys_lyr_id = t2i["<sys_lyr>"]
    dir_id = t2i["<dir>"]
    close_id = int(bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID)

    # 1. Monitor anchor cap: <sys_lyr> uses max(16, n_notes) (1x), non-<sys_lyr> keeps max(32, 2*n_notes)
    mon = bar_kv_rewind.BarAnchorMonitor(vocab_size=vs, cfg=bar_kv_rewind.BarRewindConfig(enabled=True))
    mon.cur_sys_note_count = 20
    assert mon.text_span_anchor_cap("<sys_lyr>") == 20
    assert mon.text_span_anchor_cap("<dir>") == 40
    mon.cur_sys_note_count = 4
    assert mon.text_span_anchor_cap("<sys_lyr>") == 16

    # 2. sys_lyr_structural_next_byte_mask with max_note_count=12 blocks >=12 while allowing 0..11
    m_at = text_decode_guards.sys_lyr_structural_next_byte_mask(b"@", max_note_count=5)
    assert [chr(d) for d in range(ord("0"), ord("9") + 1) if m_at[d]] == ["0", "1", "2", "3", "4"]
    m_at1 = text_decode_guards.sys_lyr_structural_next_byte_mask(b"@1", max_note_count=12)
    assert [chr(d) for d in range(ord("0"), ord("9") + 1) if m_at1[d]] == ["0", "1"]
    assert m_at1[ord(" ")] is True
    m_at12 = text_decode_guards.sys_lyr_structural_next_byte_mask(b"@12", max_note_count=12)
    assert m_at12[ord(" ")] is False and m_at12[text_decode_guards.DEFAULT_TEXT_EOS_ID] is True

    # 3. detect_and_trim_text_loop trims bare monotonic @0..@9 loop while keeping short @0 @1 @2
    assert text_decode_guards.should_break_text_loop(list(b"v=1 @0 @1 @2")) is False
    broke_m, trimmed_m = text_decode_guards.detect_and_trim_text_loop(
        list(b"v=1 @0 lyr-beg @1 lyr-end @2 @3 @4 @5 @6 @7 @8 @9")
    )
    assert broke_m is True
    assert bytes(trimmed_m).decode("utf-8") == "v=1 @0 lyr-beg @1 lyr-end"

    # 4. Dual-head <sys_lyr> OOB trimming + same-verse v=1 dedup with intervening notes/bars + cross-system loop dedup
    class _DualSysLyrAbuseModel:
        def __init__(self, payloads, *, two_systems: bool = False):
            self.cfg = types.SimpleNamespace(
                vocab_size=vs,
                bekern_full=True,
                mode_gate_conf_thresh=0.5,
                resolved_bos_id=lambda: bekern_full.BOS_ID,
                resolved_eos_id=lambda: bekern_full.EOS_ID,
            )
            self.mtp_heads = None
            self.tok_emb_text = object()
            self.lm_head_text = object()
            self.text_mode_gate = None
            self.payloads = list(payloads)
            self._p_idx = 0
            self.two_systems = two_systems
            self.header = [t2i["<schema:full>"], t2i["clef-G-2"], t2i["key+0"], t2i["time-4-4"]]
            self.notes_bar = [
                t2i["half"], t2i["C"], t2i["4"],
                t2i["half"], t2i["D"], t2i["4"],
                t2i["bar"],
            ]

        def encode_image(self, images, **kwargs):
            return torch.zeros((1, 4, 8)), {}, {}

        def precompute_cross_kv(self, mem, coord_feat=None):
            return []

        def _slice_mem_batch(self, mem, b):
            return mem[b : b + 1]

        def _slice_past_kvs_batch(self, past_kvs, b):
            return list(past_kvs)

        def _slice_music_prefix_kvs(self, past_kvs, start, end):
            return list(past_kvs[start:end])

        def _decode_utf8_text_span(self, mem_b, coord_b, past_kvs_b=None, open_tok_id=None, disable_cycle_guard=False):
            p = self.payloads[min(self._p_idx, len(self.payloads) - 1)]
            self._p_idx += 1
            return [bekern_full.TEXT_BOS_ID, *p.encode("utf-8"), bekern_full.TEXT_EOS_ID]

        def _decode_tokens_impl(
            self, tok_ids, memory=None, return_mtp=False, return_aux=False,
            past_kvs=None, use_cache=True, apply_tok_dropout=False, out_extra=None,
        ):
            hist = list(past_kvs or [])
            seq = tok_ids[0].tolist()
            logits = torch.full((1, len(seq), vs), -20.0)
            for i, tid in enumerate(seq):
                hist.append(tid)
                body = hist[1:]
                if len(body) < len(self.header):
                    logits[0, i, self.header[len(body)]] = 10.0
                else:
                    n_bars = sum(1 for x in body if x == t2i["bar"])
                    n_sys = sum(1 for x in body if x == t2i["<sys>"])
                    if not self.two_systems:
                        if n_bars < len(self.payloads) or body[-1] == t2i["bar"]:
                            if body[-1] == t2i["bar"]:
                                if n_bars < len(self.payloads) and body[-2] != close_id:
                                    # Wait: only propose <sys_lyr> right after closing a bar, fallback to next bar or EOS
                                    pass
                                if n_bars <= len(self.payloads):
                                    logits[0, i, sys_lyr_id] = 10.0
                                if n_bars < len(self.payloads):
                                    logits[0, i, self.notes_bar[0]] = 5.0
                                else:
                                    logits[0, i, bekern_full.EOS_ID] = 5.0
                            elif body[-1] == close_id:
                                if n_bars < len(self.payloads):
                                    logits[0, i, self.notes_bar[0]] = 10.0
                                else:
                                    logits[0, i, bekern_full.EOS_ID] = 10.0
                            else:
                                # Position in current bar (count tokens since header / last bar / close_id)
                                tail = body[len(self.header):]
                                pos = 0
                                for prev_t in reversed(tail):
                                    if prev_t in (t2i["bar"], close_id):
                                        break
                                    pos += 1
                                logits[0, i, self.notes_bar[min(pos, len(self.notes_bar) - 1)]] = 10.0
                        else:
                            logits[0, i, bekern_full.EOS_ID] = 10.0
                    else:
                        # 2 systems: each has 6 notes + bar + <sys_lyr> (with <sys> or EOS fallback)
                        sys_start = len(self.header)
                        for idx_b, bt in enumerate(body):
                            if bt == t2i["<sys>"]:
                                sys_start = idx_b + 1
                        cur_s = body[sys_start:]
                        six_bar = [t2i["quarter"], t2i["C"], t2i["4"]] * 6 + [t2i["bar"]]
                        if len(cur_s) < len(six_bar):
                            logits[0, i, six_bar[len(cur_s)]] = 10.0
                        elif cur_s[-1] == t2i["bar"]:
                            logits[0, i, sys_lyr_id] = 10.0
                            if n_sys == 0:
                                logits[0, i, t2i["<sys>"]] = 5.0
                            else:
                                logits[0, i, bekern_full.EOS_ID] = 5.0
                        elif n_sys == 0:
                            logits[0, i, t2i["<sys>"]] = 10.0
                        else:
                            logits[0, i, bekern_full.EOS_ID] = 10.0
            return logits, None, None, None, hist

    img = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    rw_cfg = bar_kv_rewind.BarRewindConfig(enabled=True)

    # 4a: First bar has 2 notes -> v=1 @0 lyr-beg @1 lyr-end @2 lyr-ext @3 lyr-ext trims OOB @2+@3!
    #     Second bar tries duplicate v=1 -> suppressed! Third bar tries v=2 -> allowed!
    seq_a, stats_a = bar_kv_rewind.generate_with_bar_kv_rewind(
        _DualSysLyrAbuseModel([
            "v=1 @0 lyr-beg @1 lyr-end @2 lyr-ext @3 lyr-ext",
            "v=1 @0 lyr-ext @1 lyr-ext",
            "v=2 @0 lyr-ext @1 lyr-ext",
        ]),
        img,
        max_len=80,
        cfg=rw_cfg,
        use_grammar=False,
        use_mtp_spec=False,
    )
    decoded_spans_a = [bekern_full.decode_text_span_utf8(sp) for sp in stats_a["text_spans"]]
    assert decoded_spans_a == [
        "v=1 @0 lyr-beg @1 lyr-end",
        "v=2 @0 lyr-ext @1 lyr-ext",
    ]
    assert stats_a["rewind_telemetry"]["trigger_reasons"]["text_span_loop"] >= 2

    # 4b: Cross-system identical monotonic @0..@5 counting loop on sys1 is suppressed
    seq_b, stats_b = bar_kv_rewind.generate_with_bar_kv_rewind(
        _DualSysLyrAbuseModel([
            "v=1 @0 lyr-ext @1 lyr-ext @2 lyr-ext @3 lyr-ext @4 lyr-ext @5 lyr-ext",
            "v=1 @0 lyr-ext @1 lyr-ext @2 lyr-ext @3 lyr-ext @4 lyr-ext @5 lyr-ext",
        ], two_systems=True),
        img,
        max_len=100,
        cfg=rw_cfg,
        use_grammar=False,
        use_mtp_spec=False,
    )
    assert len(stats_b["text_spans"]) == 1
    assert stats_b["rewind_telemetry"]["trigger_reasons"]["text_span_loop"] >= 1

    # 5. DecodeGuardState enforces OOB @nidx < cur_sys_note_count and same-verse v=N dedup
    dcfg = decode_flags.DecodeGuardConfig(max_lyrics_per_notehead=4, dedup_sys_lyr_verses=True, enforce_sys_lyr_note_cap=True)
    dst = decode_flags.DecodeGuardState(dcfg)
    for tok in ("clef-G-2", "quarter", "C", "4", "quarter", "D", "4", "bar"):
        dst.update(tok)
    assert dst.cur_sys_note_count == 2
    dst.update("<sys_lyr>")
    dst.update("v=1")
    dst.update("@0")
    assert dst.should_force_close_lyric_span() is False
    dst.update("@2")  # OOB (>= 2)
    assert dst.should_force_close_lyric_span() is True
    dst.update("</text_span>")
    assert 1 in dst.sys_lyr_verses_seen
    dst.update("<sys_lyr>")
    dst.update("v=1")  # Duplicate v=1 in same system
    assert dst.should_force_close_lyric_span() is True


def test_loop_1bar_decoupled_from_max_rewinds_and_hard_breaks_after_budget_exhausted():
    """P0 (tons-of-funk): loop_1bar still triggers and hard-breaks >=3 verbatim bars even after max_rewinds_per_page=3 is exhausted."""
    t2i = bekern_full.FULL_TOKEN_TO_ID
    i2t = bekern_full.FULL_ID_TO_TOKEN
    vs = bekern_full.FULL_VOCAB_SIZE

    header = ["<schema:full>", "clef-G-2", "key+0", "time-4-4"]
    # 2 meter-failing bars (5 beats in 4/4) in sys 0 -> spend 2 general slots
    bad_bar1 = ["quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4", "quarter", "G", "4", "bar"]
    bad_bar2 = ["quarter", "G", "4", "quarter", "F", "4", "quarter", "E", "4", "quarter", "D", "4", "quarter", "C", "4", "bar"]
    # Sys 1: repeats sys 0 identically -> spends the 3rd (reserved cross_sys_loop) general slot!
    # Now ALL 3 max_rewinds_per_page=3 general slots are EXHAUSTED!
    # Sys 2: emits 10 consecutive verbatim identical 13-token 4/4 bars (tons-of-funk drum groove loop!)
    loop_bar = ["quarter", "C", "4", "quarter", "E", "4", "quarter", "G", "4", "quarter", "A", "4", "bar"]

    full_script = (
        header
        + bad_bar1
        + bad_bar2
        + ["<sys>", "clef-G-2", "key+0"]
        + bad_bar1
        + bad_bar2
        + ["<sys>", "clef-G-2", "key+0"]
        + loop_bar * 10
        + ["<eos>"]
    )
    script_ids = [t2i[t] for t in full_script]

    def _step_logits(hist, _vs):
        lg = torch.full((vs,), -20.0)
        pos = len(hist) - 1  # excluding <bos>
        if 0 <= pos < len(script_ids):
            lg[script_ids[pos]] = 10.0
        else:
            lg[bekern_full.EOS_ID] = 10.0
        return lg

    model = _ScriptedKvModel(vs, _step_logits)
    img = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    cfg = bar_kv_rewind.BarRewindConfig(
        enabled=True,
        beam_k=2,
        max_rewinds_per_page=3,
        cross_sys_loop_enabled=True,
    )
    seq, stats = bar_kv_rewind.generate_with_bar_kv_rewind(
        model,
        img,
        max_len=len(script_ids) + 16,
        cfg=cfg,
        use_grammar=True,
        use_mtp_spec=False,
    )
    toks = [i2t[int(i)] for i in seq[0].tolist()]
    tel = stats["rewind_telemetry"]

    # General budget (max_rewinds_per_page=3) was exhausted by 2 meter + 1 cross_sys_loop,
    # YET loop_1bar STILL triggered and hard-broke the 10-bar verbatim loop on bar 3!
    assert tel["trigger_reasons"]["meter"] == 2
    assert tel["trigger_reasons"]["cross_sys_loop"] == 1
    assert tel["trigger_reasons"]["loop_1bar"] >= 1
    assert tel["trigger_reasons"]["loop_hard_break"] >= 1
    assert toks[-1] == "<eos>"
    # At most 2 copies of loop_bar preserved (never 3..10!)
    sys_chunks = " ".join(toks).split("<sys>")
    assert len(sys_chunks) == 3
    sys2_bars = [b.strip() for b in sys_chunks[2].split("bar") if "quarter" in b]
    assert len(sys2_bars) == 2, f"Expected hard loop-break to truncate at 2 bars, got {len(sys2_bars)}: {sys2_bars}"


def test_cross_sys_loop_tightened_default_and_no_single_bar_prefix_fp():
    """Tightened cross_sys_loop: default sys_prefix_loop_dice_thr=0.86 and 1-bar dense system never triggers prefix gate."""
    cfg_default = bar_kv_rewind.BarRewindConfig(enabled=True)
    assert cfg_default.sys_prefix_loop_dice_thr == pytest.approx(0.86)

    t2i = bekern_full.FULL_TOKEN_TO_ID
    mon = bar_kv_rewind.BarAnchorMonitor(
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        cfg=bar_kv_rewind.BarRewindConfig(
            enabled=True,
            sys_prefix_loop_dice_thr=0.78,
            sys_prefix_loop_min_toks=32,
            sys_prefix_loop_min_bars=2,
        ),
    )
    dense_bar = ["16th", "C", "4", "16th", "D", "4", "16th", "E", "4", "16th", "F", "4"] * 4 + ["bar"]
    diff_bar = ["16th", "G", "4", "16th", "A", "4", "16th", "B", "4", "16th", "C", "5"] * 4 + ["bar"]

    for t in ("<schema:full>", "clef-G-2", "key+0", "time-4-4"):
        mon.observe_token(t2i[t])
    _feed_bar_on(mon, t2i, dense_bar)
    mon.commit_bar_close("bar")
    _feed_bar_on(mon, t2i, diff_bar)
    mon.commit_bar_close("bar")
    mon.observe_token(t2i["<sys>"])

    # System 1 has emitted ONLY 1 bar (49 tokens >= 32, matches sys0 bar 1) -> must NOT trigger dice_pref yet!
    for t in ("clef-G-2", "key+0"):
        mon.observe_token(t2i[t])
    _feed_bar_on(mon, t2i, dense_bar)
    flagged_1bar, _ = mon.evaluate_sys_loop(sys_visual_cos=0.30)
    assert flagged_1bar is False


def test_zero_bar_eos_mid_measure1_recovery_with_already_emitted_staves():
    """P0 (cdr-national-anthem): premature <eos> mid-measure-1 (staff 3 of 6) recovers remaining staves with staff_err==0."""
    t2i = bekern_full.FULL_TOKEN_TO_ID
    i2t = bekern_full.FULL_ID_TO_TOKEN
    vs = bekern_full.FULL_VOCAB_SIZE

    # 6-staff orchestral header + staves 0..2 of measure 1 (pitched notes) + premature <eos>!
    header_6st = ["<schema:full>"]
    for _ in range(6):
        header_6st.extend(["<part>", "<staff-def>", "lines-5", "clef-G-2"])
    header_6st.extend(["key+0", "time-4-4"])

    staves_0_to_2 = [
        "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4",
        "<staff>",
        "quarter", "G", "4", "quarter", "A", "4", "quarter", "B", "4", "quarter", "C", "5",
        "<staff>",
        "half", "E", "4", "half", "G", "4",
    ]
    # Remaining staves 3..5 of measure 1 are bar-rest (common in orchestral pickup/opening!), then bar, then bar 2 + <eos>
    rem_staves_3_to_5 = [
        "<staff>", "bar-rest",
        "<staff>", "bar-rest",
        "<staff>", "bar-rest",
        "bar",
    ]
    bar2_6st = [
        "whole", "C", "4",
        "<staff>", "bar-rest",
        "<staff>", "bar-rest",
        "<staff>", "bar-rest",
        "<staff>", "bar-rest",
        "<staff>", "bar-rest",
        "bar",
        "<eos>",
    ]

    prefix_ids = [t2i[t] for t in (header_6st + staves_0_to_2)]
    rem_ids = [t2i[t] for t in rem_staves_3_to_5]
    bar2_ids = [t2i[t] for t in bar2_6st]
    full_recovered = prefix_ids + rem_ids + bar2_ids

    def _step_logits(hist, _vs):
        lg = torch.full((vs,), -20.0)
        pos = len(hist) - 1  # excluding <bos>
        if pos < len(prefix_ids):
            lg[prefix_ids[pos]] = 10.0
        elif pos == len(prefix_ids):
            # Greedy emits premature <eos> mid-measure-1; 2nd choice is <staff> to continue staff 3!
            lg[bekern_full.EOS_ID] = 10.0
            lg[rem_ids[0]] = 8.0
        elif pos < len(full_recovered):
            lg[full_recovered[pos]] = 10.0
        else:
            lg[bekern_full.EOS_ID] = 10.0
        return lg

    model = _ScriptedKvModel(vs, _step_logits)
    img = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
    cfg = bar_kv_rewind.BarRewindConfig(enabled=True, beam_k=4, max_rewinds_per_page=2)

    seq, stats = bar_kv_rewind.generate_with_bar_kv_rewind(
        model,
        img,
        max_len=len(full_recovered) + 16,
        cfg=cfg,
        use_grammar=True,
        use_mtp_spec=False,
    )
    toks = [i2t[int(i)] for i in seq[0].tolist()]
    tel = stats["rewind_telemetry"]

    assert tel["trigger_reasons"]["zero_bar_eos"] == 1
    assert tel["n_accepted"] == 1, f"Expected mid-measure-1 zero_bar_eos recovery accepted, got tel={tel}, toks={toks}"
    bar_positions = [idx for idx, t in enumerate(toks) if t == "bar"]
    assert len(bar_positions) == 2, f"Expected 2 bars recovered, got {len(bar_positions)}: {toks}"
    m1_toks = toks[: bar_positions[0]]
    assert m1_toks.count("<staff>") == 5, f"Expected all 6 staves (5 <staff> seps) in bar 1, got {m1_toks.count('<staff>')}"
    assert toks[-1] == "<eos>"












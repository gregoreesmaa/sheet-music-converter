"""CPU unit tests for the 3 Bucket C NorthStar inference guards in eval_uni_northstar_infer.py.

Covers:
  1. Within-system tail-bar verbatim repetition & earlier-system suffix replay guard
     (`trim_trailing_bar_repetition_loop`) — fixes `palestrina-agnus`, `percussion-01/02`,
     `melody-chain` without ever trimming legitimate 2x repeats or empty NC abstentions.
  2. `--eos-retry` gating (including `--two-gear` compatibility) and hard `<eos>` logit
     suppression (`should_suppress_eos_on_retry`, `apply_eos_retry_suppression`,
     `build_eos_retry_dec_args(..., hard_suppress_eos=True)`) — fixes `debussy-lindaraja`
     and `percussion-03` while guaranteeing 0/24 NC pages can ever trigger.
  3. Landscape short-edge upscaling floor (`upscale_landscape_short_edge`,
     `prepare_eval_pil`, `--landscape-min-short-edge`) — fixes `952x673` Mozart K421/K387/K464
     resolution starvation while keeping portrait pages and `--raw-decode` untouched.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import eval_uni_northstar_infer as nsi


def _bar(pitches: list[str], *, unpitched: bool = False) -> list[str]:
    toks = ["voice-1"]
    for p in pitches:
        if unpitched:
            toks.extend(["eighth", "unpitched"])
        else:
            toks.extend(["quarter", p, "4"])
    toks.append("bar")
    return toks


# ---------------------------------------------------------------------------
# 1. Within-system tail-bar repetition & earlier-system suffix replay guard
# ---------------------------------------------------------------------------


def test_trim_trailing_bar_loop_3x_single_bar_in_final_sys():
    hdr = ["<schema:full>", "<staff-def>", "clef-perc", "time-4-4"]
    b_intro = _bar(["1", "2"], unpitched=True)
    b_loop = ["voice-1", "eighth", "unpitched", "quarter", "unpitched", "eighth", "unpitched", "bar"]
    toks = hdr + b_intro + b_loop + b_loop + b_loop

    trimmed, n_trimmed = nsi.trim_trailing_bar_repetition_loop(toks)
    assert n_trimmed == 2
    assert trimmed == hdr + b_intro + b_loop


def test_trim_trailing_bar_loop_3x_multibar_phrase_in_final_sys():
    hdr = ["clef-G-2", "key+0", "time-4-4"]
    b_a = _bar(["C", "D", "E", "F"])
    b_b = _bar(["G", "A", "B", "C"])
    toks = hdr + b_a + b_b + b_a + b_b + b_a + b_b

    trimmed, n_trimmed = nsi.trim_trailing_bar_repetition_loop(toks)
    assert n_trimmed == 4
    assert trimmed == hdr + b_a + b_b


def test_trim_trailing_bar_loop_5bar_system_replay_palestrina_agnus():
    hdr0 = ["<schema:full>", "<staff-def>", "clef-G-2", "key+0", "time-4-4"]
    hdr_next = ["<staff-def>", "clef-G-2", "key+0"]
    sys0_bars = [
        _bar(["C", "D"]),
        _bar(["E", "F"]),
        _bar(["G", "A"]),
        _bar(["B", "C"]),
        _bar(["A", "G"]),
    ]
    sys1_bars = [
        _bar(["F", "E"]),
        _bar(["D", "C"]),
        _bar(["E", "G"]),
        _bar(["F", "A"]),
        _bar(["G", "C"]),
    ]
    sys0 = hdr0 + [t for b in sys0_bars for t in b]
    sys1 = hdr_next + [t for b in sys1_bars for t in b]

    # Case A: entire final system replays System 0 (5 bars verbatim) -> trims all 5 bars + <sys>.
    sys2_full_replay = hdr_next + [t for b in sys0_bars for t in b]
    toks_full = sys0 + ["<sys>"] + sys1 + ["<sys>"] + sys2_full_replay
    trimmed_full, n_trimmed_full = nsi.trim_trailing_bar_repetition_loop(toks_full)
    assert n_trimmed_full == 5
    assert trimmed_full == sys0 + ["<sys>"] + sys1

    # Case B: final system has 2 real bars followed by a 5-bar suffix replaying System 0.
    real_bars = [_bar(["D", "F"]), _bar(["E", "C"])]
    sys2_suffix_replay = (
        hdr_next
        + [t for b in real_bars for t in b]
        + [t for b in sys0_bars for t in b]
    )
    toks_suffix = sys0 + ["<sys>"] + sys1 + ["<sys>"] + sys2_suffix_replay
    trimmed_suffix, n_trimmed_suffix = nsi.trim_trailing_bar_repetition_loop(toks_suffix)
    assert n_trimmed_suffix == 5
    assert trimmed_suffix == sys0 + ["<sys>"] + sys1 + ["<sys>"] + hdr_next + [
        t for b in real_bars for t in b
    ]


def test_trim_trailing_bar_loop_preserves_legitimate_2x_repeats():
    hdr = ["clef-G-2", "key+0", "time-4-4"]
    b1 = _bar(["C", "E", "G", "C"])
    b2 = _bar(["D", "F", "A", "B"])

    # 1) Single-bar 2x repeat (m1 == m2 once) -> MUST NOT trim.
    toks_2x_bar = hdr + b2 + b1 + b1
    trimmed, n_trimmed = nsi.trim_trailing_bar_repetition_loop(toks_2x_bar)
    assert n_trimmed == 0
    assert trimmed == toks_2x_bar

    # 2) Two-bar phrase 2x repeat (A B A B) -> MUST NOT trim.
    toks_2x_phrase = hdr + b1 + b2 + b1 + b2
    trimmed2, n_trimmed2 = nsi.trim_trailing_bar_repetition_loop(toks_2x_phrase)
    assert n_trimmed2 == 0
    assert trimmed2 == toks_2x_phrase

    # 3) Two-bar cross-system repeat (< 3 bars) -> MUST NOT trim.
    toks_2x_cross = hdr + b1 + b2 + ["<sys>"] + hdr + b1 + b2
    trimmed3, n_trimmed3 = nsi.trim_trailing_bar_repetition_loop(toks_2x_cross)
    assert n_trimmed3 == 0
    assert trimmed3 == toks_2x_cross


def test_trim_trailing_bar_loop_preserves_empty_nc_abstention_and_rest_runs():
    for empty_seq in ([], ["<bos>", "<eos>"], ["<schema:full>"], ["<sys>"]):
        out, n_trimmed = nsi.trim_trailing_bar_repetition_loop(empty_seq)
        assert n_trimmed == 0
        assert out == list(empty_seq)

    # Pure bar-rest run (no noteheads) -> untouched.
    rest_seq = ["clef-G-2", "time-4-4"] + ["voice-1", "bar-rest", "bar"] * 4
    out_r, n_r = nsi.trim_trailing_bar_repetition_loop(rest_seq)
    assert n_r == 0
    assert out_r == rest_seq


# ---------------------------------------------------------------------------
# 2. --eos-retry gating & premature <eos> suppression
# ---------------------------------------------------------------------------


def test_eos_retry_trigger_debussy_lindaraja_and_nc_safety():
    # hwm-clean-hw-debussy-lindaraja: cur_sys=1 vs sysP=3.54 -> MUST trigger.
    lindaraja = {
        "hit_eos": True,
        "emitted_sys": 1,
        "sys_count_pred": 3.54,
        "toks": ["<schema:full>", "clef-G-2", "quarter", "C", "4", "bar"],
    }
    assert nsi.should_trigger_eos_retry(lindaraja) is True

    # percussion-03: cur_sys=2 vs sysP=5.04 -> MUST trigger.
    perc03 = {
        "hit_eos": True,
        "emitted_sys": 2,
        "sys_count_pred": 5.04,
        "toks": ["clef-perc", "quarter", "unpitched", "bar", "<sys>", "quarter", "unpitched", "bar"],
    }
    assert nsi.should_trigger_eos_retry(perc03) is True

    # Negative-control page (sysP=0.0017): MUST NEVER trigger (empty OR even with stray notes).
    nc_empty = {
        "hit_eos": True,
        "emitted_sys": 0,
        "sys_count_pred": 0.0017,
        "toks": [],
    }
    assert nsi.should_trigger_eos_retry(nc_empty) is False

    nc_stray = {
        "hit_eos": True,
        "emitted_sys": 1,
        "sys_count_pred": 0.0017,
        "toks": ["clef-G-2", "quarter", "C", "4", "bar"],
    }
    assert nsi.should_trigger_eos_retry(nc_stray) is False


def test_eos_retry_suppression_helper_and_hard_penalty():
    eos_id = 2
    logits = torch.tensor([0.5, 1.0, 25.0, 2.0, -1.0], dtype=torch.float32)

    # cur_sys=1, sysP=3.54 (round=4, min_target=3): MUST hard-suppress <eos>.
    assert nsi.should_suppress_eos_on_retry(cur_sys=1, sys_count_pred=3.54) is True
    assert nsi.should_suppress_eos_on_retry(cur_sys=2, sys_count_pred=3.54) is True
    adj = nsi.apply_eos_retry_suppression(logits, eos_id=eos_id, cur_sys=1, sys_count_pred=3.54)
    assert int(adj.argmax().item()) != eos_id
    assert float(adj[eos_id].item()) < -1e8
    # Original tensor is not mutated in place.
    assert float(logits[eos_id].item()) == 25.0

    # Once cur_sys >= round(sysP) - 1 (3 >= 3), suppression turns OFF cleanly.
    assert nsi.should_suppress_eos_on_retry(cur_sys=3, sys_count_pred=3.54) is False
    unchanged = nsi.apply_eos_retry_suppression(
        logits, eos_id=eos_id, cur_sys=3, sys_count_pred=3.54
    )
    assert int(unchanged.argmax().item()) == eos_id

    # Safe token cap turns suppression OFF cleanly.
    assert (
        nsi.should_suppress_eos_on_retry(
            cur_sys=1, sys_count_pred=3.54, n_tokens=4000, max_len=4096
        )
        is False
    )

    # Negative-control page (sysP=0.0017 or cur_sys=0) NEVER suppresses <eos>.
    assert nsi.should_suppress_eos_on_retry(cur_sys=1, sys_count_pred=0.0017) is False
    assert nsi.should_suppress_eos_on_retry(cur_sys=0, sys_count_pred=3.54) is False
    nc_out = nsi.apply_eos_retry_suppression(
        logits, eos_id=eos_id, cur_sys=1, sys_count_pred=0.0017
    )
    assert int(nc_out.argmax().item()) == eos_id

    # build_eos_retry_dec_args with hard_suppress_eos=True applies 1e9 penalty.
    base_args = SimpleNamespace(
        suppress_early_eos=True,
        eos_penalty=8.0,
        eos_min_sys_gap=2,
        eos_min_tokens_per_sys=180,
    )
    hard_args = nsi.build_eos_retry_dec_args(
        base_args, retry_eos_penalty=20.0, hard_suppress_eos=True
    )
    assert hard_args.suppress_early_eos is True
    assert hard_args.eos_penalty >= 1e9
    assert hard_args.eos_min_sys_gap == 1
    assert hard_args.eos_min_tokens_per_sys == 0

    # Verify eval_uni_northstar_infer.py no longer gates eos_retry on `active_pil is not None`.
    src = (_MVD_DIR / "eval_uni_northstar_infer.py").read_text(encoding="utf-8")
    assert "if use_eos_retry and active_pil is not None:" not in src
    assert "if use_eos_retry:" in src


# ---------------------------------------------------------------------------
# 3. Landscape short-edge upscaling floor
# ---------------------------------------------------------------------------


def test_landscape_short_edge_upscaling_mozart_and_portrait_untouched():
    # Mozart K421/K387/K464 landscape 952x673 -> upscaled proportionally so H >= 1152.
    land_im = Image.new("RGB", (952, 673), color=(255, 255, 255))
    up_im, did_up = nsi.upscale_landscape_short_edge(land_im, min_short_edge=1152, max_long_edge=2048)
    assert did_up is True
    assert up_im.height >= 1152
    assert up_im.width > up_im.height
    assert up_im.width % 16 == 0 and up_im.height % 16 == 0
    # Aspect ratio closely preserved (952/673 = 1.4146 vs 1632/1152 = 1.4167).
    assert abs((up_im.width / up_im.height) - (952 / 673)) < 0.02

    # Portrait 1000x1400 -> completely untouched.
    port_im = Image.new("RGB", (1000, 1400), color=(255, 255, 255))
    port_out, port_did_up = nsi.upscale_landscape_short_edge(port_im, min_short_edge=1152)
    assert port_did_up is False
    assert port_out.size == (1000, 1400)

    # Landscape already meeting short-edge floor (1800x1200) -> untouched.
    big_land = Image.new("RGB", (1800, 1200), color=(255, 255, 255))
    big_out, big_did_up = nsi.upscale_landscape_short_edge(big_land, min_short_edge=1152)
    assert big_did_up is False
    assert big_out.size == (1800, 1200)

    # Disabled (min_short_edge=0) or raw_decode=True -> untouched.
    off_out, off_did_up = nsi.upscale_landscape_short_edge(land_im, min_short_edge=0)
    assert off_did_up is False
    assert off_out.size == (952, 673)

    raw_im, raw_did_up = nsi.prepare_eval_pil(
        land_im, max_dim=1536, min_max_dim=0, landscape_min_short_edge=1152, raw_decode=True
    )
    assert raw_did_up is False
    assert raw_im.height < 1152

    # Extreme panoramic strip (1000x200) -> capped safely by max_long_edge=2048.
    strip_im = Image.new("RGB", (1000, 200), color=(255, 255, 255))
    strip_out, strip_did_up = nsi.upscale_landscape_short_edge(
        strip_im, min_short_edge=1152, max_long_edge=2048
    )
    assert strip_did_up is True
    assert strip_out.width <= 2048

    # CLI flag default & override.
    base = ["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"]
    args_def = nsi.build_args(base)
    assert args_def.landscape_min_short_edge == 1152
    args_off = nsi.build_args(base + ["--landscape-min-short-edge", "0"])
    assert args_off.landscape_min_short_edge == 0

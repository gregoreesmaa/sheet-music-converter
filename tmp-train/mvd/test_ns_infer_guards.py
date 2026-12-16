"""CPU unit tests for the 3 Bucket C NorthStar inference guards in eval_uni_northstar_infer.py.

Covers:
  1. Within-system tail-bar verbatim repetition & earlier-system suffix replay guard
     (`trim_trailing_bar_repetition_loop`) — fixes `palestrina-agnus`, `percussion-01/02`,
     `melody-chain` without ever trimming legitimate 2x repeats, `airds-air`-style 3-bar
     recapitulations on clean-EOS pages at expected system count, or empty NC abstentions.
  2. `--eos-retry` gating (including `--two-gear` compatibility) and real trajectory
     diversity (`prepare_eos_retry_pil`, `build_eos_retry_dec_args(..., hard_suppress_eos=True)`)
     with scale jitter + `beam_size=2` while guaranteeing 0/24 NC pages can ever trigger.
  3. Landscape short-edge upscaling floor with `<= 1.45x` max scale cap
     (`upscale_landscape_short_edge`, `prepare_eval_pil`, `--landscape-min-short-edge`) —
     keeps Mozart K421/K387/K464 gains without over-blurring tiny `906x668` phone photos
     while keeping portrait pages and `--raw-decode` untouched.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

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


def test_trim_trailing_bar_loop_preserves_airds_air_3bar_recapitulation():
    hdr0 = ["<schema:full>", "<staff-def>", "clef-G-2", "key+0", "time-4-4"]
    hdr_next = ["<staff-def>", "clef-G-2", "key+0"]
    recap_bars = [
        _bar(["C", "D"]),
        _bar(["E", "F"]),
        _bar(["G", "A"]),
    ]
    mid_bars = [
        _bar(["B", "C"]),
        _bar(["A", "G"]),
        _bar(["F", "E"]),
    ]
    sys0 = hdr0 + [t for b in recap_bars for t in b]
    sys1 = hdr_next + [t for b in mid_bars for t in b]
    sys2 = hdr_next + _bar(["D", "F"]) + [t for b in recap_bars for t in b]
    toks = sys0 + ["<sys>"] + sys1 + ["<sys>"] + sys2

    # Clean EOS at expected system count (emitted_sys=3 == round(3.04)): MUST NOT trim 3-bar recap!
    out_clean, n_clean = nsi.trim_trailing_bar_repetition_loop(
        toks,
        emitted_sys=3,
        sys_count_pred=3.04,
        hit_eos=True,
    )
    assert n_clean == 0
    assert out_clean == toks

    # System overrun (emitted_sys=3 > round(2.1)): Mode 2 DOES trim the 3-bar suffix replay.
    out_over, n_over = nsi.trim_trailing_bar_repetition_loop(
        toks,
        emitted_sys=3,
        sys_count_pred=2.1,
        hit_eos=True,
    )
    assert n_over == 3
    assert out_over == sys0 + ["<sys>"] + sys1 + ["<sys>"] + hdr_next + _bar(["D", "F"])

    # Truncated decode (hit_eos=False) even at expected system count: Mode 2 DOES trim.
    out_trunc, n_trunc = nsi.trim_trailing_bar_repetition_loop(
        toks,
        emitted_sys=3,
        sys_count_pred=3.04,
        hit_eos=False,
    )
    assert n_trunc == 3
    assert out_trunc == sys0 + ["<sys>"] + sys1 + ["<sys>"] + hdr_next + _bar(["D", "F"])


# ---------------------------------------------------------------------------
# 2. --eos-retry gating & trajectory diversity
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


def test_eos_retry_trajectory_diversity_and_dead_helper_removed():
    # Dead/uncalled apply_eos_retry_suppression helper has been cleaned up.
    assert not hasattr(nsi, "apply_eos_retry_suppression")

    # prepare_eos_retry_pil produces a scale-jittered, mult-16 view with preserved aspect ratio.
    base_im = Image.new("RGB", (1088, 1536), color=(255, 255, 255))
    retry_im = nsi.prepare_eos_retry_pil(base_im, scale_factor=1.06, max_edge=2048)
    assert retry_im.size != base_im.size
    assert retry_im.width % 16 == 0 and retry_im.height % 16 == 0
    assert abs((retry_im.width / retry_im.height) - (base_im.width / base_im.height)) < 0.02

    # When already at max_edge=2048, upscaling would clamp -> falls back to 0.94x downscale.
    edge_im = Image.new("RGB", (2048, 1440), color=(255, 255, 255))
    retry_edge = nsi.prepare_eos_retry_pil(edge_im, scale_factor=1.06, max_edge=2048)
    assert retry_edge.size != edge_im.size
    assert retry_edge.width < edge_im.width and retry_edge.height < edge_im.height
    assert retry_edge.width % 16 == 0 and retry_edge.height % 16 == 0

    # build_eos_retry_dec_args applies hard EOS penalty + beam_size=2 + scale jitter.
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
    assert hard_args.beam_size == 2
    assert hard_args.eos_retry_scale_factor == 1.06

    # Verify eval_uni_northstar_infer.py wires scale jitter + beam_size into eos_retry and
    # no longer gates eos_retry on `active_pil is not None`.
    src = (_MVD_DIR / "eval_uni_northstar_infer.py").read_text(encoding="utf-8")
    assert "if use_eos_retry and active_pil is not None:" not in src
    assert "if use_eos_retry:" in src
    assert "prepare_eos_retry_pil(" in src
    assert "beam_size=_eos_retry_beam" in src


# ---------------------------------------------------------------------------
# 3. Landscape short-edge upscaling floor (capped at <= 1.45x)
# ---------------------------------------------------------------------------


def test_landscape_short_edge_upscaling_mozart_phone_cap_and_portrait_untouched():
    # Low-res phone photo 906x668 -> upscaled proportionally, strictly capped at <= 1.45x.
    phone_im = Image.new("RGB", (906, 668), color=(255, 255, 255))
    phone_up, phone_did_up = nsi.upscale_landscape_short_edge(
        phone_im, min_short_edge=1152, max_long_edge=2048
    )
    assert phone_did_up is True
    assert phone_up.width > 906 and phone_up.height > 668
    assert phone_up.width / 906.0 <= 1.45
    assert phone_up.height / 668.0 <= 1.45
    assert phone_up.width % 16 == 0 and phone_up.height % 16 == 0
    assert abs((phone_up.width / phone_up.height) - (906 / 668)) < 0.02

    # Mozart K421/K387/K464 landscape 952x673 -> upscaled cleanly within <= 1.45x cap.
    land_im = Image.new("RGB", (952, 673), color=(255, 255, 255))
    up_im, did_up = nsi.upscale_landscape_short_edge(land_im, min_short_edge=1152, max_long_edge=2048)
    assert did_up is True
    assert up_im.width > 952 and up_im.height > 673
    assert up_im.width / 952.0 <= 1.45
    assert up_im.height / 673.0 <= 1.45
    assert up_im.width > up_im.height
    assert up_im.width % 16 == 0 and up_im.height % 16 == 0
    assert abs((up_im.width / up_im.height) - (952 / 673)) < 0.02

    # Moderate landscape 1200x850 (1152/850 = 1.355 <= 1.45) -> reaches full H >= 1152.
    mod_im = Image.new("RGB", (1200, 850), color=(255, 255, 255))
    mod_up, mod_did_up = nsi.upscale_landscape_short_edge(mod_im, min_short_edge=1152, max_long_edge=2048)
    assert mod_did_up is True
    assert mod_up.height >= 1152
    assert mod_up.width / 1200.0 <= 1.45
    assert mod_up.height / 850.0 <= 1.45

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

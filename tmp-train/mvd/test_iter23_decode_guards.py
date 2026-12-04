"""CPU unit tests for Iter-23 FixWave-B decode guards, max-len default, and upscale floor."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import decode_flags as DF  # noqa: E402
import eval_uni_northstar_infer as nsi  # noqa: E402
import eval_uni_suite31 as E  # noqa: E402
import uni_omr  # noqa: E402


def _feed(state: DF.DecodeGuardState, tokens: List[str]) -> None:
    for tok in tokens:
        state.update(tok)


def test_step0_eos_never_suppressed_even_with_high_sys_count_pred() -> None:
    """Test 1: Step-0 abstention must never be blocked, while mid-page early-EOS still triggers."""
    cfg = DF.DecodeGuardConfig(suppress_early_eos=True, eos_penalty=8.0, eos_min_sys_gap=2)
    st = DF.DecodeGuardState(
        cfg,
        expected_sys_count=25.0,
        expected_from_sys_count_pred=True,
        max_len=4096,
    )
    # Step 0 (n_tokens == 0): must NOT suppress <eos> (preserves negative-control abstention)
    assert st.n_tokens == 0
    assert st.should_suppress_eos() is False
    pen0 = st.logit_penalties(eos_id=2, sys_id=264)
    assert 2 not in pen0

    # Mid-page (n_tokens > 0, still far below expected_sys_count=25.0): MUST suppress <eos>
    _feed(st, ["<schema:full>", "clef-G-2", "key+0", "time-4-4", "quarter", "C", "4", "bar"])
    assert st.n_tokens > 0
    assert st.should_suppress_eos() is True
    pen1 = st.logit_penalties(eos_id=2, sys_id=264)
    assert pen1[2] == 8.0


def test_in_sys_measure_loop_guard_1bar_2bar_reset_and_short_rests() -> None:
    """Test 2: In-system measure-loop guard fires on 3x 1-bar & 2-bar cycles, resets on <sys>, ignores short rests."""
    cfg = DF.DecodeGuardConfig(max_in_sys_measure_repeat=3)
    assert cfg.active is True

    # (a) 1-bar cycle repeated 3x (each measure >= 4 tokens), under expected_sys -> boosts <sys>
    st1 = DF.DecodeGuardState(cfg, expected_sys_count=4.0)
    m_a = ["quarter", "C", "4", "quarter", "D", "4", "="]
    _feed(st1, m_a * 2)
    assert st1.should_break_in_sys_measure_loop() is False
    _feed(st1, m_a)
    assert st1.should_break_in_sys_measure_loop() is True
    pens = st1.logit_penalties(eos_id=2, sys_id=264)
    assert pens[264] < 0.0
    assert st1.in_sys_measure_loop_breaks == 1

    # Reset on <sys>: must NOT fire after moving to next system
    st1.update("<sys>")
    assert st1.should_break_in_sys_measure_loop() is False
    _feed(st1, m_a)
    assert st1.should_break_in_sys_measure_loop() is False

    # (b) 2-bar cycle repeated 3x at/above expected_sys -> boosts <eos>
    st2 = DF.DecodeGuardState(cfg, expected_sys_count=1.0)
    m_b1 = ["eighth", "E", "4", "eighth", "F", "4", "bar"]
    m_b2 = ["eighth", "G", "4", "eighth", "A", "4", "bar"]
    _feed(st2, (m_b1 + m_b2) * 2)
    assert st2.should_break_in_sys_measure_loop() is False
    _feed(st2, m_b1 + m_b2)
    assert st2.should_break_in_sys_measure_loop() is True
    pens2 = st2.logit_penalties(eos_id=2, sys_id=264)
    assert pens2[2] < 0.0
    assert st2.in_sys_measure_loop_breaks == 1

    # (c) Short (<4-token) bar-rest measures must NOT falsely trigger loop break
    st3 = DF.DecodeGuardState(cfg, expected_sys_count=4.0)
    _feed(st3, ["voice-1", "bar-rest", "bar"] * 5)
    assert st3.should_break_in_sys_measure_loop() is False

    # (d) Non-repeating distinct music must NOT trigger
    st4 = DF.DecodeGuardState(cfg, expected_sys_count=4.0)
    for pitch in ("C", "D", "E", "F", "G", "A"):
        _feed(st4, ["quarter", pitch, "4", "quarter", pitch, "5", "bar"])
    assert st4.should_break_in_sys_measure_loop() is False

    # (e) Near-duplicate multi-staff loop (1-token jitter in 1 staff across 3 bars, like als-mozart-k458-1)
    st5 = DF.DecodeGuardState(cfg, expected_sys_count=2.0)
    base_4st = [
        "voice-1", "eighth", "B", "5", "16th", "B", "4", "16th", "A", "4",
        "<staff>", "voice-1", "eighth", "D", "4", "eighth", "B", "4",
        "<staff>", "voice-1", "eighth", "F", "4", "quarter", "F", "4",
        "<staff>", "voice-1", "eighth", "B", "2", "quarter", "F", "3",
    ]
    _feed(st5, base_4st + ["bar"])
    _feed(st5, base_4st[:12] + ["stacc"] + base_4st[12:] + ["bar"])  # 1-token jitter in P2
    assert st5.should_break_in_sys_measure_loop() is False
    _feed(st5, base_4st + ["bar"])
    assert st5.should_break_in_sys_measure_loop() is True


def test_eval_uni_suite31_default_max_len_is_4096_and_cli_defaults() -> None:
    """Test 3: eval_uni_suite31.py defaults --max-len to 4096, --min-max-dim 0, --max-in-sys-measure-repeat 3."""
    import argparse

    # Parse eval_uni_suite31 CLI parser defaults without running main()
    src = Path(E.__file__).read_text(encoding="utf-8")
    assert 'default=4096' in src[src.index('"--max-len"') : src.index('"--max-len"') + 200]
    assert 'default=1280' in src[src.index('"--min-max-dim"') : src.index('"--min-max-dim"') + 200]
    ns_args = nsi.build_args(["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"])
    assert ns_args.max_len == 4096
    assert ns_args.min_max_dim == 1280
    assert ns_args.max_in_sys_measure_repeat == 3

    # Verify _build_decode_guard_cfg forwards max_in_sys_measure_repeat
    gcfg = E._build_decode_guard_cfg(argparse.Namespace(max_in_sys_measure_repeat=3))
    assert gcfg is not None
    assert gcfg.max_in_sys_measure_repeat == 3


def test_min_max_dim_upscales_low_res_and_leaves_high_res_untouched() -> None:
    """Test 4: --min-max-dim 1280 upscales 952x673 -> 1280x905 and leaves 2480x3508 untouched."""
    low = Image.new("RGB", (952, 673), color=(240, 235, 220))
    up = uni_omr._resize_fullpage_pil(low, fullpage_max_dim=1536, min_max_dim=1280)
    assert up.size == (1280, 905)

    # Disabled (min_max_dim=0): 952x673 stays near original (rounded to mult16, no upscale to 1280)
    no_up = uni_omr._resize_fullpage_pil(low, fullpage_max_dim=1536, min_max_dim=0)
    assert max(no_up.size) < 1000

    # High-res 2480x3508 is untouched when fullpage_max_dim >= 3508 (and identical to min_max_dim=0 at 1536)
    hi = Image.new("RGB", (2480, 3508), color=(255, 255, 255))
    hi_untouched = uni_omr._resize_fullpage_pil(hi, fullpage_max_dim=4096, min_max_dim=1280)
    assert hi_untouched.size == (2480, 3504) or hi_untouched.size == (2480, 3508)
    hi_1536_a = uni_omr._resize_fullpage_pil(hi, fullpage_max_dim=1536, min_max_dim=0)
    hi_1536_b = uni_omr._resize_fullpage_pil(hi, fullpage_max_dim=1536, min_max_dim=1280)
    assert hi_1536_a.size == hi_1536_b.size


def test_build_ns_flags_summary_counts_flat_legacy_headers() -> None:
    """Verify flat_legacy_header_count & sys_count_pred telemetry in ns_infer_flags.json."""
    f1 = DF.decode_flags(hit_eos=True, hyp_toks=["<schema:full>", "clef-G-2", "quarter", "C", "4"])
    f1["flat_legacy_header"] = True
    f1["sys_count_pred"] = 4.2
    f2 = DF.decode_flags(hit_eos=True, hyp_toks=["<schema:full>", "<staff-def>", "clef-G-2"])
    f2["flat_legacy_header"] = False
    f2["sys_count_pred"] = 2.0
    summ = nsi.build_ns_flags_summary(
        {"p1": f1, "p2": f2},
        n_pages=2,
        n_ok_rust=2,
        n_ok_empty=0,
        n_ok_py=0,
        n_fail=0,
        max_len=4096,
    )
    assert summ["flat_legacy_header_count"] == 1
    assert summ["pages"]["p1"]["sys_count_pred"] == 4.2

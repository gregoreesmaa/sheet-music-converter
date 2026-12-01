"""CPU unit tests for the 4 P0 zero-retrain inference & grammar wins.

Covers:
1. Per-staff multi-measure (n in {2, 3, 4}) loop breaker across <sys> in
   ``grammar.PrefixState.cycle_forbidden()``.
2. Default ``--max-len 4096`` and ``--suppress-early-eos`` enabled by default in
   ``watch_milestones.py`` and ``eval_uni_northstar_infer.py``.
3. Rigid deskew before ``preprocess_dewarp.oemer_staffline_vertical_dewarp``
   with ``min(40px, 0.04 * H)`` residual curvature guard.
4. Honest ``rest_bar_hyp_unreferenced`` labeling alongside backward-compatible
   ``rest_bar_excess`` in ``watch_milestones.py`` & ``eval_uni_northstar_infer.py``.
"""

from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import decode_flags as DF
import eval_uni_northstar_infer as nsi
import grammar
import preprocess_dewarp as pdw
import watch_milestones as wm


def _step_tokens(st: grammar.PrefixState, toks: list[str]) -> None:
    for t in toks:
        if t == "<sys>":
            st.reset_system()
        else:
            st.step(t)


def _make_staves(w: int = 1200, h: int = 1600, angle_deg: float = 0.0, bow_px: float = 0.0) -> Image.Image:
    arr = np.full((h, w, 3), 255, dtype=np.uint8)
    xs = np.arange(w, dtype=np.float32)
    slope = math.tan(math.radians(angle_deg))
    bow = bow_px * ((xs - w * 0.5) / (w * 0.5)) ** 2
    for sys_y in (300, 700, 1100):
        for k in range(5):
            for x in range(80, w - 80):
                y = int(round(sys_y + k * 14 + (x - w * 0.5) * slope + bow[x]))
                if 0 <= y < h - 2:
                    arr[y : y + 2, x, :] = 20
    return Image.fromarray(arr, mode="RGB")


# ---------------------------------------------------------------------------
# Fix 1: Per-Staff Multi-Measure (n = 2..4) Loop Breaker Across <sys>
# ---------------------------------------------------------------------------


def test_per_staff_2bar_loop_across_sys_in_2staff_piano():
    """2-bar loop on staff 0 crossing <sys> is broken on 3rd repeat; staff 1 stays independent."""
    st = grammar.PrefixState(strict=False)
    bar_a_s0 = ["quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4"]
    bar_b_s0 = ["half", "G", "4", "half", "A", "4"]
    # Staff 1 plays distinct bars every measure so raw token n-grams cannot match!
    s1_bars = [
        ["whole", "C", "3"],
        ["whole", "D", "3"],
        ["whole", "E", "3"],
        ["whole", "F", "3"],
    ]

    # System 1: bar 1 (A), bar 2 (B)
    _step_tokens(st, ["clef-G-2", "key+0", "time-4-4", "clef-F-4", "key+0", "time-4-4"])
    _step_tokens(st, bar_a_s0 + ["<staff>"] + s1_bars[0] + ["bar"])
    _step_tokens(st, bar_b_s0 + ["<staff>"] + s1_bars[1] + ["bar"])

    # System 2: <sys>, bar 3 (A), bar 4 (B) — 2nd consecutive repeat across <sys>
    _step_tokens(st, ["<sys>", "clef-G-2", "key+0", "clef-F-4", "key+0"])
    _step_tokens(st, bar_a_s0 + ["<staff>"] + s1_bars[2] + ["bar"])
    _step_tokens(st, bar_b_s0 + ["<staff>"] + s1_bars[3] + ["bar"])
    assert st.cycle_forbidden() is None

    # System 3: <sys>, starting 3rd repeat of bar A on staff 0
    _step_tokens(st, ["<sys>", "clef-G-2", "key+0", "clef-F-4", "key+0"])
    st.step("quarter")
    assert st.cycle_forbidden() is None  # only 1 note token so far
    st.step("C")
    # 2 note tokens match pat[0][:2] -> forbids next loop-continuing token '4'
    assert st.cycle_forbidden() == "4"

    # If decoder diverges to a different octave ('5'), loop guard clears immediately
    st.step("5")
    assert st.cycle_forbidden() is None


def test_per_staff_3bar_and_4bar_loop_in_4staff_quartet():
    """3-bar and 4-bar per-staff loops in 4-staff string quartet break on 3rd repeat."""
    for pat_n in (3, 4):
        st = grammar.PrefixState(strict=False)
        _step_tokens(
            st,
            ["clef-G-2", "key+0", "time-4-4", "clef-G-2", "clef-C-3", "clef-F-4"],
        )
        pat_s2 = [
            ["half", "C", "3", "half", "G", "3"],
            ["half", "D", "3", "half", "A", "3"],
            ["half", "E", "3", "half", "B", "3"],
            ["half", "F", "3", "half", "C", "4"],
        ][:pat_n]

        steps = ["C", "D", "E", "F", "G", "A", "B"]
        for rep in range(2):
            if rep == 1:
                _step_tokens(st, ["<sys>", "clef-G-2", "clef-G-2", "clef-C-3", "clef-F-4"])
            for b_idx in range(pat_n):
                k = rep * pat_n + b_idx
                s0 = ["whole", steps[k % 7], "5"]
                s1 = ["whole", steps[(k + 2) % 7], "4"]
                s2 = pat_s2[b_idx]
                s3 = ["whole", steps[(k + 4) % 7], "2"]
                _step_tokens(st, s0 + ["<staff>"] + s1 + ["<staff>"] + s2 + ["<staff>"] + s3 + ["bar"])

        # Start 3rd repeat on staff 2
        _step_tokens(st, ["whole", "A", "5", "<staff>", "whole", "B", "4", "<staff>"])
        assert st.staves_in_bar == 2
        assert st.cycle_forbidden() is None
        st.step("half")
        st.step("C")
        assert st.cycle_forbidden() == "3"


def test_per_staff_loop_breaker_copy_isolation_and_no_false_trigger_on_1bar():
    """copy() isolates staff_bar_history; 1-bar repeats do not trigger n=2 multi-bar guard."""
    st = grammar.PrefixState(strict=False)
    _step_tokens(st, ["clef-G-2", "key+0", "time-4-4", "clef-F-4", "key+0", "time-4-4"])
    bar_a = ["quarter", "C", "4", "quarter", "E", "4", "half", "G", "4"]
    # 4 identical 1-bar repeats on staff 0 (period 1, NOT period 2), with distinct staff-1 bars
    # so raw token n-grams do not match.
    for s1_step in ("C", "D", "E", "F"):
        _step_tokens(st, bar_a + ["<staff>", "whole", s1_step, "3", "bar"])
    st_copy = st.copy()
    st.step("quarter")
    st.step("C")
    # 1-bar guard only fires at BAR_HASH_CONSEC_LIMIT=5; n=2 multi-bar guard must NOT fire on period-1
    assert st.cycle_forbidden() is None
    # Verify copy isolation
    assert st_copy.cur_staff_bar_notes == []
    assert len(st_copy.staff_bar_history[0]) == 4


# ---------------------------------------------------------------------------
# Fix 2: Default --max-len 4096 & --suppress-early-eos ON by default
# ---------------------------------------------------------------------------


def test_default_max_len_4096_and_suppress_early_eos_enabled():
    # watch_milestones CLI defaults
    wa = wm.parse_args(["--run-tag", "t1", "--hf-prefix", "ck/t1/ms"])
    assert wa.max_len == 4096
    assert wa.suppress_early_eos is True
    wa_off = wm.parse_args(["--run-tag", "t1", "--hf-prefix", "ck/t1/ms", "--no-suppress-early-eos"])
    assert wa_off.suppress_early_eos is False

    # watch_milestones function signature defaults
    s31_sig = inspect.signature(wm.run_suite31_eval)
    assert s31_sig.parameters["max_len"].default == 4096
    assert s31_sig.parameters["suppress_early_eos"].default is True
    ns_sig = inspect.signature(wm.run_northstar_eval)
    assert ns_sig.parameters["max_len"].default == 4096
    assert ns_sig.parameters["suppress_early_eos"].default is True

    # eval_uni_northstar_infer CLI defaults
    na = nsi.build_args(["--ckpt", "c.pt", "--manifest", "m.json", "--pred-dir", "out"])
    assert na.max_len == 4096
    assert na.suppress_early_eos is True
    na_off = nsi.build_args(
        ["--ckpt", "c.pt", "--manifest", "m.json", "--pred-dir", "out", "--no-suppress-early-eos"]
    )
    assert na_off.suppress_early_eos is False


# ---------------------------------------------------------------------------
# Fix 3: Rigid Deskew Before oemer_staffline_vertical_dewarp
# ---------------------------------------------------------------------------


def test_rigid_deskew_corrects_phone_tilt_without_tripping_guard():
    for deg in (4.0, -5.0):
        im = _make_staves(w=1200, h=1600, angle_deg=deg, bow_px=0.0)
        out1, meta1 = pdw.oemer_staffline_vertical_dewarp(im)
        out2, meta2 = pdw.oemer_staffline_vertical_dewarp(im)
        assert meta1["deskew_applied"] is True
        assert abs(meta1["deskew_angle_deg"] - deg) <= 0.3
        assert meta1["guard_triggered"] is False
        assert meta1["max_dy_px"] < 5.0
        # Deterministic bit-identical output
        assert meta1["deskew_angle_deg"] == meta2["deskew_angle_deg"]
        assert np.array_equal(np.asarray(out1), np.asarray(out2))


def test_rigid_deskew_preserves_flat_page_and_scales_guard_by_height():
    flat = _make_staves(w=640, h=800, angle_deg=0.0, bow_px=0.0)
    out_flat, meta_flat = pdw.oemer_staffline_vertical_dewarp(flat)
    assert meta_flat["deskew_applied"] is False
    assert meta_flat["skipped"] is True
    assert out_flat is flat

    # Tilted + curved page: both deskew and vertical dewarp succeed
    combo = _make_staves(w=1200, h=1600, angle_deg=3.5, bow_px=14.0)
    out_combo, meta_combo = pdw.oemer_staffline_vertical_dewarp(combo)
    assert meta_combo["deskew_applied"] is True
    assert abs(meta_combo["deskew_angle_deg"] - 3.5) <= 0.4
    assert meta_combo["guard_triggered"] is False
    assert meta_combo["skipped"] is False
    assert out_combo.size == combo.size

    # Scaled residual guard: on H=600, min(40px, 0.04 * 600) = 24px
    # Construct 48px tilt with rigid_deskew=False -> measured ~32px (between 24px and 40px) trips scaled guard!
    w_s, h_s = 600, 600
    arr = np.full((h_s, w_s, 3), 255, dtype=np.uint8)
    xs = np.arange(w_s, dtype=np.float32)
    tilt = 48.0 * (xs / float(w_s - 1))
    for sys_y in (120, 280, 440):
        for k in range(5):
            for x in range(20, w_s - 20):
                y = int(round(sys_y + k * 8 + tilt[x]))
                if 0 <= y < h_s - 1:
                    arr[y : y + 2, x, :] = 15
    small_pil = Image.fromarray(arr, mode="RGB")
    out_sg, meta_sg = pdw.oemer_staffline_vertical_dewarp(small_pil, rigid_deskew=False)
    assert meta_sg["guard_triggered"] is True
    assert meta_sg["skip_reason"] == "max_dy_guard"
    assert 24.0 < meta_sg["max_dy_px"] < 40.0
    assert out_sg is small_pil


# ---------------------------------------------------------------------------
# Fix 4: Honest rest_bar_hyp_unreferenced Labeling
# ---------------------------------------------------------------------------


def test_honest_rest_bar_hyp_unreferenced_labeling():
    f1 = DF.decode_flags(hit_eos=True, hyp_toks=["bar-rest", "bar-rest", "quarter", "C", "4"])
    f2 = DF.decode_flags(hit_eos=True, hyp_toks=["bar-rest"])

    # watch_milestones.conversion_counters
    c = wm.conversion_counters({"p1": "ok-rust", "p2": "ok-rust"}, {"p1": f1, "p2": f2})
    assert c["rest_bar_hyp_unreferenced"] == 3
    assert c["rest_bar_excess_unreferenced"] is True
    assert c["rest_bar_excess"] == 3  # backward-compatible key preserved

    # eval_uni_northstar_infer.build_ns_flags_summary
    summ = nsi.build_ns_flags_summary(
        {"p1": f1, "p2": f2},
        n_pages=2,
        n_ok_rust=2,
        n_ok_empty=0,
        n_ok_py=0,
        n_fail=0,
        max_len=4096,
    )
    assert summ["rest_bar_hyp_unreferenced"] == 3
    assert summ["rest_bar_hyp_total"] == 3
    assert summ["rest_bar_excess_unreferenced"] is True
    assert summ["rest_bar_excess_total"] == 3

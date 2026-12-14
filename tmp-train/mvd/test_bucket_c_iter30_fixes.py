"""Fast CPU unit tests for Bucket C (`learn-from-northstar` on `iter30_s2_12k_ema`) fixes.

Covers:
  1. Fix 1: Post-``<multirest>`` ``bar-rest`` suppression on single-staff parts
     (prevents 6 + 8 = 14 rest-bar blowup on ``single-multirest-01/02/03``).
  2. Fix 2: Cross-system near-identical bar loop breaker (catches ``lindaraja``,
     ``vetement-du-blesse``, ``tons-of-funk``, and ``percussion-01`` while
     exempting pure rest bars, single-note pedals, and 2-bar ostinatos).
  3. Fix 3: ``sys_count_pred``-guided ``<eos>``-penalized retry in
     ``eval_uni_northstar_infer.py`` (recovers ``percussion-03`` &
     ``joplin-maple-leaf`` with airtight 0.0% NMHR negative-control safety).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import decode_flags as DF
import eval_uni_northstar_infer as nsi


def _feed(st: DF.DecodeGuardState, toks: list[str]) -> None:
    for t in toks:
        st.update(t)


# ---------------------------------------------------------------------------
# Fix 1: Post-<multirest> bar-rest suppression
# ---------------------------------------------------------------------------


def test_fix1_single_staff_post_multirest_suppresses_bar_rest():
    cfg = DF.DecodeGuardConfig(suppress_post_multirest_bar_rest=True)
    assert cfg.post_multirest_bar_rest_penalty == 50.0
    for mr_seq in (
        ["<schema:full>", "<staff-def>", "clef-G-2", "key+0", "time-4-4", "<multirest>", "6", "bar"],
        ["clef-G-2", "key+0", "time-4-4", "<multirest>", "multirest-6", "bar"],
        ["clef-G-2", "key+0", "time-4-4", "multi-rest", "bar"],
    ):
        st = DF.DecodeGuardState(cfg)
        _feed(st, mr_seq)
        assert st.just_closed_multirest is True
        assert st.should_suppress_post_multirest_bar_rest() is True
        # Only bar-rest (id=10) is penalized, NOT intra-bar rest (id=11).
        pens = st.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10)
        assert pens == {10: 50.0}
        assert st.post_multirest_bar_rest_suppressions == 1

        # voice-1 before bar-rest must NOT clear suppression.
        st.update("voice-1")
        assert st.should_suppress_post_multirest_bar_rest() is True
        assert st.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10) == {10: 50.0}

        # copy() preserves post-multirest state independently.
        cloned = st.copy()
        assert cloned.just_closed_multirest is True
        assert cloned.post_multirest_bar_rest_suppressions == 2

        # If a bar-rest bar still slips through, keep suppressing subsequent bar-rests.
        _feed(cloned, ["bar-rest", "bar"])
        assert cloned.should_suppress_post_multirest_bar_rest() is True

        # A pitched note clears suppression immediately.
        st_note = st.copy()
        _feed(st_note, ["quarter", "C", "4"])
        assert st_note.just_closed_multirest is False
        assert st_note.should_suppress_post_multirest_bar_rest() is False

        # An unpitched percussion note also clears suppression.
        st_unp = st.copy()
        _feed(st_unp, ["quarter", "unpitched"])
        assert st_unp.should_suppress_post_multirest_bar_rest() is False

        # Intra-bar rest clears suppression.
        st_rest = st.copy()
        _feed(st_rest, ["quarter", "rest"])
        assert st_rest.should_suppress_post_multirest_bar_rest() is False

        # <sys> (and its new-system header clef/key) must preserve suppression until real notes appear.
        st_sys = st.copy()
        _feed(st_sys, ["<sys>", "<staff-def>", "clef-G-2", "key+0", "voice-1"])
        assert st_sys.just_closed_multirest is True
        assert st_sys.should_suppress_post_multirest_bar_rest() is True
        assert st_sys.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10) == {10: 50.0}
        # Once genuine pitched notes appear on the new system, suppression clears cleanly.
        _feed(st_sys, ["quarter", "G", "4", "bar"])
        assert st_sys.just_closed_multirest is False
        assert st_sys.should_suppress_post_multirest_bar_rest() is False
        assert st_sys.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10) == {}

        # Rehearsal mark or meter change clears suppression.
        st_reh = st.copy()
        _feed(st_reh, ["<reh>", "A", "</text_span>"])
        assert st_reh.should_suppress_post_multirest_bar_rest() is False

        st_time = st.copy()
        st_time.update("time-3-4")
        assert st_time.should_suppress_post_multirest_bar_rest() is False


def test_fix1_multi_staff_score_is_exempt_from_post_multirest_suppression():
    cfg = DF.DecodeGuardConfig(suppress_post_multirest_bar_rest=True, post_multirest_bar_rest_penalty=20.0)
    st = DF.DecodeGuardState(cfg)
    _feed(
        st,
        [
            "<schema:full>",
            "<staff-def>", "clef-G-2", "key+0", "time-4-4",
            "<staff-def>", "clef-F-4", "key+0", "time-4-4",
            "<multirest>", "6", "bar",
        ],
    )
    assert st.effective_staves_for_lyrics() == 2
    assert st.should_suppress_post_multirest_bar_rest() is False
    assert st.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10) == {}


def test_fix1_can_be_disabled_via_config():
    cfg = DF.DecodeGuardConfig(suppress_post_multirest_bar_rest=False)
    st = DF.DecodeGuardState(cfg)
    _feed(st, ["clef-G-2", "key+0", "time-4-4", "<multirest>", "6", "bar"])
    assert st.should_suppress_post_multirest_bar_rest() is False
    assert st.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10) == {}


# ---------------------------------------------------------------------------
# Fix 2: Cross-system & near-identical bar loop breaker
# ---------------------------------------------------------------------------


def _make_pitched_bar(pitches: list[str]) -> list[str]:
    toks = ["voice-1"]
    for p in pitches:
        toks.extend(["eighth", p, "4"])
    toks.append("bar")
    return toks


def test_fix2_lindaraja_cross_system_identical_bars_caught():
    cfg = DF.DecodeGuardConfig(max_in_sys_measure_repeat=3)
    assert cfg.active and cfg.needs_expected_sys_count
    st = DF.DecodeGuardState(cfg, expected_sys_count=4.0, expected_from_sys_count_pred=True)
    assert st.effective_max_cross_sys_measure_repeat() == 4

    bar_a = _make_pitched_bar(["C", "D", "E", "F", "G", "A"])
    # System 1: 2 bars of bar_a (below in-sys threshold 3)
    _feed(st, ["<staff-def>", "clef-G-2", "key+0", "time-4-4"] + bar_a + bar_a)
    assert st.should_break_in_sys_measure_loop() is False
    assert st.should_break_cross_sys_measure_loop() is False

    # <sys> resets sys_measures, NOT cross_sys_measures!
    st.update("<sys>")
    # System 2 Bar 1 has header tokens + bar_a (3rd consecutive bar_a)
    _feed(st, ["<staff-def>", "clef-G-2", "key+0", "time-4-4"] + bar_a)
    assert st.should_break_cross_sys_measure_loop() is False

    # System 2 Bar 2: 4th consecutive identical bar across <sys> -> CAUGHT!
    _feed(st, bar_a)
    assert st.should_break_in_sys_measure_loop() is False
    assert st.should_break_cross_sys_measure_loop() is True
    # First break while emitted_systems (2) < expected (4) boosts <sys> (id=181)
    pens1 = st.logit_penalties(eos_id=2, sys_id=181, allow_sys=True)
    assert pens1[181] == -cfg.cross_sys_loop_break_boost
    assert st.cross_sys_measure_loop_breaks == 1
    assert st.cross_sys_consecutive_breaks == 1

    # If model emits <sys> and STILL repeats bar_a on System 3, break straight to <eos>!
    st.update("<sys>")
    _feed(st, ["<staff-def>", "clef-G-2", "key+0", "time-4-4"] + bar_a)
    assert st.should_break_cross_sys_measure_loop() is True
    pens2 = st.logit_penalties(eos_id=2, sys_id=181, allow_sys=True)
    assert pens2[2] == -cfg.cross_sys_loop_break_boost
    assert st.cross_sys_measure_loop_breaks == 2

    # If model instead emits a genuinely different bar, consecutive break counter resets.
    bar_new = _make_pitched_bar(["B", "B", "A", "A", "G", "F"])
    _feed(st, bar_new)
    assert st.should_break_cross_sys_measure_loop() is False
    assert st.cross_sys_consecutive_breaks == 0


def test_fix2_tons_of_funk_near_identical_drift_caught():
    cfg = DF.DecodeGuardConfig(max_in_sys_measure_repeat=3)
    st = DF.DecodeGuardState(cfg, expected_sys_count=2.0, expected_from_sys_count_pred=True)

    b1 = _make_pitched_bar(["C", "D", "E", "F", "G"])
    b2 = _make_pitched_bar(["C", "D", "E", "F", "A"])  # 1-note drift (Dice = 30/32 = 0.9375 >= 0.85)
    b3 = _make_pitched_bar(["C", "D", "E", "F", "G"])
    b4 = _make_pitched_bar(["C", "D", "E", "F", "B"])  # 1-note drift vs b1/b3, 1-note drift vs b2

    _feed(st, ["clef-G-2", "key+0", "time-4-4"] + b1 + b2)
    st.update("<sys>")
    _feed(st, ["clef-G-2", "key+0", "time-4-4"] + b3 + b4)
    assert st.should_break_cross_sys_measure_loop() is True
    # emitted_systems == 2 == expected -> breaks directly to <eos>
    pens = st.logit_penalties(eos_id=2, sys_id=181, allow_sys=True)
    assert pens[2] == -cfg.cross_sys_loop_break_boost


def test_fix2_percussion_unpitched_cross_system_loop_caught():
    cfg = DF.DecodeGuardConfig(max_in_sys_measure_repeat=3)
    st = DF.DecodeGuardState(cfg, expected_sys_count=2.0, expected_from_sys_count_pred=True)

    perc_bar = ["voice-1", "eighth", "unpitched", "eighth", "unpitched", "quarter", "unpitched", "bar"]
    _feed(st, ["clef-perc", "time-4-4"] + perc_bar + perc_bar)
    st.update("<sys>")
    _feed(st, ["clef-perc", "time-4-4"] + perc_bar + perc_bar)
    assert st.should_break_cross_sys_measure_loop() is True


def test_fix2_exemptions_rest_bars_single_note_pedals_and_2bar_ostinatos():
    cfg = DF.DecodeGuardConfig(max_in_sys_measure_repeat=3, max_consec_rest_bars=0)

    # 1) Pure rest bars are exempt.
    st_rest = DF.DecodeGuardState(cfg)
    _feed(st_rest, ["clef-G-2", "key+0", "time-4-4"])
    for _ in range(6):
        _feed(st_rest, ["voice-1", "bar-rest", "bar"])
    assert st_rest.should_break_cross_sys_measure_loop() is False

    # 2) Single-note pedal bars (e.g., berceuse-heroique whole-note Eb drone) are exempt.
    st_pedal = DF.DecodeGuardState(cfg)
    _feed(st_pedal, ["clef-F-4", "key-3", "time-4-4"])
    for _ in range(6):
        _feed(st_pedal, ["voice-1", "whole", "E", "flat", "2", "bar"])
    assert st_pedal.should_break_cross_sys_measure_loop() is False

    # 3) 2-bar ostinato A B A B A B across systems is exempt (k=1 only).
    bar_a = _make_pitched_bar(["C", "E", "G", "C"])
    bar_b = _make_pitched_bar(["D", "F", "A", "B"])
    st_ost = DF.DecodeGuardState(cfg)
    _feed(st_ost, ["clef-G-2", "key+0", "time-4-4"] + bar_a + bar_b + bar_a)
    st_ost.update("<sys>")
    _feed(st_ost, ["clef-G-2", "key+0", "time-4-4"] + bar_b + bar_a + bar_b)
    assert st_ost.should_break_cross_sys_measure_loop() is False

    # 4) Only 3 consecutive identical multi-note bars (below threshold 4) does NOT trigger.
    st_three = DF.DecodeGuardState(cfg)
    _feed(st_three, ["clef-G-2", "key+0", "time-4-4"] + bar_a + bar_a)
    st_three.update("<sys>")
    _feed(st_three, ["clef-G-2", "key+0", "time-4-4"] + bar_a)
    assert st_three.should_break_cross_sys_measure_loop() is False


def test_fix2_auto_derivation_and_explicit_disable():
    st_auto = DF.DecodeGuardState(DF.DecodeGuardConfig(max_in_sys_measure_repeat=3))
    assert st_auto.effective_max_cross_sys_measure_repeat() == 4

    st_off = DF.DecodeGuardState(
        DF.DecodeGuardConfig(max_in_sys_measure_repeat=3, max_cross_sys_measure_repeat=0)
    )
    assert st_off.effective_max_cross_sys_measure_repeat() == 0

    st_none = DF.DecodeGuardState(DF.DecodeGuardConfig(max_in_sys_measure_repeat=0))
    assert st_none.effective_max_cross_sys_measure_repeat() == 0


# ---------------------------------------------------------------------------
# Fix 3: sys_count_pred-guided <eos>-penalized retry
# ---------------------------------------------------------------------------


def test_fix3_eos_retry_triggers_on_percussion03_and_joplin_maple_leaf():
    # percussion-03: emitted_sys=2 vs sys_count_pred=5.0 (2 < round(5.0)-1 = 4)
    perc03 = {
        "hit_eos": True,
        "emitted_sys": 2,
        "sys_count_pred": 5.0,
        "toks": ["clef-perc", "quarter", "unpitched", "bar", "<sys>", "quarter", "unpitched", "bar"],
    }
    assert nsi.should_trigger_eos_retry(perc03) is True

    # joplin-maple-leaf: emitted_sys=2 vs sys_count_pred=3.26 (2 == floor(3.26)-1 and 0.26 >= 0.15)
    joplin = {
        "hit_eos": True,
        "emitted_sys": 2,
        "sys_count_pred": 3.26,
        "toks": ["clef-G-2", "quarter", "C", "4", "bar", "<sys>", "quarter", "D", "4", "bar"],
    }
    assert nsi.should_trigger_eos_retry(joplin) is True

    # build_eos_retry_dec_args strengthens EOS penalty without mutating original args.
    orig_args = SimpleNamespace(
        suppress_early_eos=True,
        eos_penalty=8.0,
        eos_min_sys_gap=2,
        eos_min_tokens_per_sys=180,
    )
    retry_args = nsi.build_eos_retry_dec_args(orig_args, retry_eos_penalty=20.0)
    assert retry_args.suppress_early_eos is True
    assert retry_args.eos_penalty == 20.0
    assert retry_args.eos_min_sys_gap == 1
    assert retry_args.eos_min_tokens_per_sys == 0
    assert orig_args.eos_penalty == 8.0
    assert orig_args.eos_min_sys_gap == 2


def test_fix3_eos_retry_nc_safety_zero_nmhr():
    # 1) Clean NC abstention (0.0% NMHR invariant): NEVER trigger, even if sys_count_pred is noisy!
    for noisy_pred in (0.0, 0.05, 2.5, 4.8):
        nc_empty = {
            "hit_eos": True,
            "emitted_sys": 0,
            "sys_count_pred": noisy_pred,
            "toks": [],
        }
        assert nsi.should_trigger_eos_retry(nc_empty) is False

    # 2) Rest-only / note-less page NEVER triggers retry.
    rest_only = {
        "hit_eos": True,
        "emitted_sys": 1,
        "sys_count_pred": 4.0,
        "toks": ["clef-G-2", "key+0", "time-4-4", "bar-rest", "bar"],
    }
    assert nsi.should_trigger_eos_retry(rest_only) is False

    # 3) Borderline 2-system page (2 vs 2.60) does NOT trigger.
    borderline = {
        "hit_eos": True,
        "emitted_sys": 2,
        "sys_count_pred": 2.60,
        "toks": ["clef-G-2", "quarter", "C", "4", "bar", "<sys>", "quarter", "D", "4", "bar"],
    }
    assert nsi.should_trigger_eos_retry(borderline) is False

    # 4) Low fractional confidence above floor (2 vs 3.05, frac=0.05 < 0.15) does NOT trigger.
    low_conf = {
        "hit_eos": True,
        "emitted_sys": 2,
        "sys_count_pred": 3.05,
        "toks": ["clef-G-2", "quarter", "C", "4", "bar", "<sys>", "quarter", "D", "4", "bar"],
    }
    assert nsi.should_trigger_eos_retry(low_conf) is False

    # 5) Already truncated (hit_eos=False) does NOT trigger.
    trunc = {
        "hit_eos": False,
        "emitted_sys": 2,
        "sys_count_pred": 5.0,
        "toks": ["clef-G-2", "quarter", "C", "4", "bar", "<sys>", "quarter", "D", "4", "bar"],
    }
    assert nsi.should_trigger_eos_retry(trunc) is False


def test_fix3_eos_retry_adoption_gate():
    orig = {
        "hit_eos": True,
        "emitted_sys": 2,
        "sys_count_pred": 3.26,
        "toks": ["quarter", "C", "4", "bar", "<sys>", "quarter", "D", "4", "bar"],
    }

    # Clean recovery (3 systems, more notes, hit_eos=True) -> ADOPTED.
    good_retry = {
        "hit_eos": True,
        "emitted_sys": 3,
        "toks": orig["toks"] + ["<sys>", "quarter", "E", "4", "bar"],
    }
    assert nsi.should_adopt_eos_retry(orig, good_retry) is True

    # Max-len truncation (hit_eos=False) -> REJECTED.
    trunc_retry = dict(good_retry, hit_eos=False)
    assert nsi.should_adopt_eos_retry(orig, trunc_retry) is False

    # Pure-rest extra system (zero new notes) -> REJECTED.
    rest_retry = {
        "hit_eos": True,
        "emitted_sys": 3,
        "toks": orig["toks"] + ["<sys>", "bar-rest", "bar"],
    }
    assert nsi.should_adopt_eos_retry(orig, rest_retry) is False

    # System explosion (9 systems vs ceil(3.26)+1 = 5) -> REJECTED.
    exploded_retry = {
        "hit_eos": True,
        "emitted_sys": 9,
        "toks": orig["toks"] + ["<sys>", "quarter", "E", "4", "bar"] * 7,
    }
    assert nsi.should_adopt_eos_retry(orig, exploded_retry) is False

    # Same system count (no recovery) -> REJECTED.
    same_sys_retry = {
        "hit_eos": True,
        "emitted_sys": 2,
        "toks": orig["toks"] + ["quarter", "E", "4", "bar"],
    }
    assert nsi.should_adopt_eos_retry(orig, same_sys_retry) is False


def test_fix3_cli_flags_defaults_and_opt_out():
    base = ["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"]
    args_def = nsi.build_args(base)
    assert args_def.eos_retry is True
    assert args_def.eos_retry_penalty == 20.0
    assert args_def.eos_retry_min_frac == 0.15

    args_off = nsi.build_args(base + ["--no-eos-retry", "--eos-retry-penalty", "25.0"])
    assert args_off.eos_retry is False
    assert args_off.eos_retry_penalty == 25.0

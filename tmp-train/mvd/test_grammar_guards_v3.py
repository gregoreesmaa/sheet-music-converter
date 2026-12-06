"""CPU-only unit tests for zero-GPU-cost FSA structural guards in grammar.py (RW-07, RW-09, RW-12).

Covers:
1. RW-07 (`enforce_chord_order`): chord pitch dedup `(step, oct, alter)` and ascending-MIDI ordering,
   including accidental disambiguation, deadlock-free top-of-range gating, onset resets, and mask/step parity.
2. RW-09 (`enforce_declared_staff_cap`): caps `<staff>` separators per bar to `max(header_clefs, first_sys_staves) - 1`
   so runaway `<staff>` loops cannot explode `raw_max_staves` to 24.
3. RW-12 (`check_tie_stop_consistency`): cross-bar & cross-system `(step, oct, alter)` tie tracking,
   3-note tie chains, polyphonic chord ties, multi-staff isolation, and module-level stream audit helper.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import data  # noqa: E402
import grammar  # noqa: E402

_T = data.TOKEN_TO_ID
_ID_TO_TOK = {v: k for k, v in _T.items()}


class TestChordOrderGuardRW07(unittest.TestCase):
    def test_opt_in_default_off_allows_descending_and_duplicate(self):
        st = grammar.PrefixState(strict=False)
        for t in ["clef-G-2", "key+0", "time-4-4", "quarter", "E", "4", "chord", "quarter", "C", "4", "chord", "quarter", "C", "4", "bar"]:
            st.step(t)
        self.assertFalse(st.enforce_chord_order)
        self.assertFalse(st.broken)

    def test_ascending_triad_allowed_and_accepted(self):
        st = grammar.PrefixState(strict=False, enforce_chord_order=True)
        seq = [
            "clef-G-2", "key+0", "time-4-4",
            "quarter", "C", "4",
            "chord", "quarter", "E", "4",
            "chord", "quarter", "G", "4",
            "bar",
        ]
        for t in seq:
            allow, _ = st.allowed()
            self.assertIn(_T[t], allow, f"token {t!r} should be allowed")
            st.step(t)
        self.assertFalse(st.broken)

    def test_duplicate_pitch_forces_sharpening_alter_or_blocks(self):
        st = grammar.PrefixState(strict=False, enforce_chord_order=True)
        for t in ["clef-G-2", "key+0", "time-4-4", "quarter", "C", "4", "chord", "quarter", "C", "4"]:
            st.step(t)
        # At pitch-tail for duplicate ('C', 4, 0), ONLY a1 and a2 make the pitch valid!
        allow, eos_ok = st.allowed()
        self.assertFalse(eos_ok)
        self.assertEqual(allow, {_T["a1"], _T["a2"]})
        # Attempting to close or add dot/chord without alter raises ValueError.
        for bad in ["bar", "chord", "dot", "quarter", "a-1", "a-2", "tie-start", "tie-stop"]:
            c = st.copy()
            with self.assertRaises(ValueError, msg=f"{bad!r} should raise on duplicate chord pitch"):
                c.step(bad)
        # Adding a1 -> C#4 (MIDI 61 > 60, non-duplicate) unblocks boundary & chord.
        st.step("a1")
        allow_after, eos_after = st.allowed()
        self.assertTrue(eos_after)
        self.assertIn(_T["bar"], allow_after)
        self.assertIn(_T["chord"], allow_after)
        st.step("bar")

    def test_descending_midi_octave_masked_and_rejected(self):
        st = grammar.PrefixState(strict=False, enforce_chord_order=True)
        for t in ["clef-G-2", "key+0", "time-4-4", "quarter", "E", "4", "chord", "quarter", "C"]:
            st.step(t)
        # C4 + a2 = MIDI 62 < E4 (MIDI 64), so octaves <= 4 must be masked out.
        allow, _ = st.allowed()
        for low_oct in ["0", "1", "2", "3", "4"]:
            self.assertNotIn(_T[low_oct], allow)
            c = st.copy()
            with self.assertRaises(ValueError):
                c.step(low_oct)
        for hi_oct in ["5", "6", "7", "8"]:
            self.assertIn(_T[hi_oct], allow)
        st.step("5")
        st.step("bar")

    def test_alter_dropping_below_last_midi_blocked_while_enharmonic_allowed(self):
        st = grammar.PrefixState(strict=False, enforce_chord_order=True)
        # Base note C#4 = MIDI 61. Next chord tone D4 = MIDI 62.
        for t in ["clef-G-2", "key+0", "time-4-4", "quarter", "C", "4", "a1", "chord", "quarter", "D", "4"]:
            st.step(t)
        allow, _ = st.allowed()
        # Db4 (D 4 a-1) = MIDI 61 >= 61 and distinct spelling ('D', 4, -1) -> ALLOWED!
        self.assertIn(_T["a-1"], allow)
        # Dbb4 (D 4 a-2) = MIDI 60 < 61 -> MASKED & REJECTED!
        self.assertNotIn(_T["a-2"], allow)
        with self.assertRaises(ValueError):
            st.copy().step("a-2")
        st.step("a-1")
        st.step("bar")

    def test_top_of_range_g8_a2_masks_chord_no_deadlock(self):
        # B8 a2 is MIDI 121 (highest pitch in STEPS x OCTAVES x ALTERS).
        st = grammar.PrefixState(strict=False, enforce_chord_order=True)
        for t in ["clef-G-2", "key+0", "time-4-4", "quarter", "B", "8", "a2"]:
            st.step(t)
        allow, _ = st.allowed()
        self.assertNotIn(_T["chord"], allow)
        with self.assertRaises(ValueError):
            st.copy().step("chord")

    def test_onset_resets_on_new_note_voice_bar_staff_sys(self):
        st = grammar.PrefixState(strict=False, enforce_chord_order=True)
        for t in ["clef-G-2", "key+0", "time-4-4", "clef-F-4", "key+0", "time-4-4"]:
            st.step(t)
        # Onset 1: E5 -> G5
        for t in ["quarter", "E", "5", "chord", "quarter", "G", "5"]:
            st.step(t)
        # New non-chord note can be lower (C4)
        st.step("quarter")
        st.step("C")
        st.step("4")
        # Voice switch clears onset
        for t in ["voice-2", "quarter", "A", "3", "chord", "quarter", "C", "4"]:
            st.step(t)
        # <staff> clears onset
        for t in ["<staff>", "quarter", "F", "3", "chord", "quarter", "A", "3"]:
            st.step(t)
        # bar clears onset
        for t in ["bar", "quarter", "C", "3"]:
            st.step(t)
        # reset_system clears onset
        st.reset_system()
        for t in ["clef-G-2", "key+0", "time-4-4", "quarter", "C", "4"]:
            st.step(t)
        self.assertFalse(st.broken)

    def test_allowed_implies_step_accepts_under_chord_guard(self):
        st = grammar.PrefixState(strict=True, enforce_chord_order=True)
        for t in ["clef-G-2", "key+0", "time-4-4", "quarter", "F", "4", "chord", "quarter"]:
            st.step(t)
        # Check dur -> step -> pitch-tail parity on every allowed token
        allow_steps, _ = st.allowed()
        self.assertGreater(len(allow_steps), 0)
        for sid in allow_steps:
            c1 = st.copy()
            c1.step(_ID_TO_TOK[sid])
            allow_octs, _ = c1.allowed()
            self.assertGreater(len(allow_octs), 0)
            for oid in allow_octs:
                c2 = c1.copy()
                c2.step(_ID_TO_TOK[oid])
                allow_tail, _ = c2.allowed()
                self.assertGreater(len(allow_tail), 0)
                # Sample at least one allowed continuation from pitch-tail
                sample_tok = _ID_TO_TOK[next(iter(allow_tail))]
                c2.copy().step(sample_tok)


class TestDeclaredStaffCapRW09(unittest.TestCase):
    def test_opt_in_default_off_allows_many_staves(self):
        st = grammar.PrefixState(strict=False)
        for t in ["clef-G-2", "key+0", "time-4-4", "quarter", "C", "4"]:
            st.step(t)
        allow, _ = st.allowed()
        self.assertIn(_T["<staff>"], allow)
        st.step("<staff>")
        self.assertEqual(st.staves_in_bar, 1)

    def test_single_staff_blocks_staff_sep(self):
        st = grammar.PrefixState(strict=False, enforce_declared_staff_cap=True)
        for t in ["clef-G-2", "key+0", "time-4-4", "quarter", "C", "4"]:
            st.step(t)
        allow, _ = st.allowed()
        self.assertNotIn(_T["<staff>"], allow)
        with self.assertRaises(ValueError):
            st.step("<staff>")

    def test_two_staff_piano_allows_one_sep_blocks_second_and_resets_at_bar(self):
        st = grammar.PrefixState(strict=False, enforce_declared_staff_cap=True)
        for t in ["clef-G-2", "key+0", "time-4-4", "clef-F-4", "key+0", "time-4-4"]:
            st.step(t)
        # Bar 1: staff 0 -> <staff> -> staff 1
        for t in ["quarter", "C", "4"]:
            st.step(t)
        allow, _ = st.allowed()
        self.assertIn(_T["<staff>"], allow)
        st.step("<staff>")
        self.assertEqual(st.staves_in_bar, 1)
        for t in ["quarter", "C", "3"]:
            st.step(t)
        # Second <staff> would be 3rd staff -> blocked!
        allow2, _ = st.allowed()
        self.assertNotIn(_T["<staff>"], allow2)
        with self.assertRaises(ValueError):
            st.copy().step("<staff>")
        # After bar, staves_in_bar resets to 0 -> 1 <staff> allowed again!
        st.step("bar")
        for t in ["quarter", "D", "4"]:
            st.step(t)
        self.assertIn(_T["<staff>"], st.allowed()[0])
        st.step("<staff>")
        self.assertEqual(st.staves_in_bar, 1)

    def test_four_staff_quartet_caps_at_three_separators(self):
        st = grammar.PrefixState(strict=False, enforce_declared_staff_cap=True)
        hdr = [
            "clef-G-2", "key+0", "time-4-4",
            "clef-G-2", "key+0", "time-4-4",
            "clef-C-3", "key+0", "time-4-4",
            "clef-F-4", "key+0", "time-4-4",
        ]
        for t in hdr:
            st.step(t)
        for i in range(3):
            for t in ["whole", "C", "4"]:
                st.step(t)
            self.assertIn(_T["<staff>"], st.allowed()[0])
            st.step("<staff>")
            self.assertEqual(st.staves_in_bar, i + 1)
        for t in ["whole", "C", "3"]:
            st.step(t)
        self.assertNotIn(_T["<staff>"], st.allowed()[0])
        with self.assertRaises(ValueError):
            st.step("<staff>")

    def test_second_system_declaring_more_staves_expands_cap(self):
        st = grammar.PrefixState(strict=False, enforce_declared_staff_cap=True)
        for t in ["clef-G-2", "key+0", "time-4-4", "clef-F-4", "key+0", "time-4-4", "whole", "C", "4", "<staff>", "whole", "C", "3", "bar"]:
            st.step(t)
        self.assertEqual(st.first_sys_staves, 2)
        st.reset_system()
        # System 2 declares 3 clefs (e.g. voice + piano)
        for t in ["clef-G-2", "key+0", "clef-G-2", "key+0", "clef-F-4", "key+0"]:
            st.step(t)
        self.assertEqual(st.header_clefs, 3)
        for _ in range(2):
            for t in ["whole", "C", "4"]:
                st.step(t)
            self.assertIn(_T["<staff>"], st.allowed()[0])
            st.step("<staff>")
        for t in ["whole", "C", "3"]:
            st.step(t)
        self.assertNotIn(_T["<staff>"], st.allowed()[0])


class TestTieStopConsistencyRW12(unittest.TestCase):
    def test_cross_bar_exact_pitch_match(self):
        st = grammar.PrefixState(strict=False)
        for t in ["clef-G-2", "key+0", "time-4-4", "whole", "C", "4", "a1", "tie-start", "bar"]:
            st.step(t)
        self.assertEqual(st.open_ties_for_staff(0), frozenset({("C", 4, 1)}))
        self.assertTrue(st.check_tie_stop_consistency(("C", 4, 1)))
        self.assertTrue(st.check_tie_stop_consistency(("C", "4", "a1")))
        self.assertFalse(st.check_tie_stop_consistency(("C", 4, 0)))
        self.assertFalse(st.check_tie_stop_consistency(("D", 4, 1)))
        # Mid-note check before tie-stop
        for t in ["whole", "C", "4", "a1"]:
            st.step(t)
        self.assertTrue(st.check_tie_stop_consistency())
        st.step("tie-stop")
        self.assertEqual(st.open_ties_for_staff(0), frozenset())
        self.assertTrue(st.check_tie_stop_consistency())
        self.assertEqual(len(st.tie_stop_mismatches), 0)

    def test_cross_bar_alter_mismatch_recorded_without_raising(self):
        st = grammar.PrefixState(strict=False)
        for t in ["clef-G-2", "key+0", "time-4-4", "whole", "C", "4", "a1", "tie-start", "bar", "whole", "C", "4"]:
            st.step(t)
        # Current note is C4 natural, open tie is C#4 -> mid-note consistency is False
        self.assertFalse(st.check_tie_stop_consistency())
        # GT-safe: tie-stop does NOT raise ValueError, but records the mismatch
        st.step("tie-stop")
        self.assertFalse(st.check_tie_stop_consistency())
        self.assertEqual(len(st.tie_stop_mismatches), 1)
        staff_idx, pitch, open_set = st.tie_stop_mismatches[0]
        self.assertEqual(staff_idx, 0)
        self.assertEqual(pitch, ("C", 4, 0))
        self.assertEqual(open_set, frozenset({("C", 4, 1)}))

    def test_three_note_tie_chain_across_bars(self):
        toks = [
            "clef-G-2", "key+0", "time-4-4",
            "whole", "E", "4", "tie-start", "bar",
            "whole", "E", "4", "tie-start", "tie-stop", "bar",
            "whole", "E", "4", "tie-stop", "bar",
        ]
        res = grammar.check_tie_stop_consistency(toks)
        self.assertTrue(res["consistent"])
        self.assertEqual(res["mismatches"], [])
        self.assertEqual(res["unclosed_ties"], {})
        self.assertFalse(res["broken"])

    def test_cross_system_and_polyphonic_chord_ties(self):
        toks = [
            "clef-G-2", "key+0", "time-4-4",
            "whole", "C", "4", "tie-start",
            "chord", "whole", "E", "4", "tie-start", "bar",
            "<sys>",
            "clef-G-2", "key+0", "time-4-4",
            "whole", "C", "4", "tie-stop",
            "chord", "whole", "E", "4", "tie-stop", "bar",
        ]
        res = grammar.check_tie_stop_consistency(toks)
        self.assertTrue(res["consistent"])
        self.assertEqual(res["mismatches"], [])
        self.assertEqual(res["unclosed_ties"], {})

    def test_multi_staff_tie_isolation(self):
        toks = [
            "clef-G-2", "key+0", "time-4-4", "clef-F-4", "key+0", "time-4-4",
            "whole", "C", "4", "tie-start", "<staff>",
            "whole", "C", "4", "tie-stop", "bar",
        ]
        res = grammar.check_tie_stop_consistency(toks)
        self.assertFalse(res["consistent"])
        self.assertEqual(len(res["mismatches"]), 1)
        self.assertEqual(res["mismatches"][0][0], 1)  # staff 1 had no open tie
        self.assertEqual(res["unclosed_ties"], {0: [("C", 4, 0)]})

    def test_copy_preserves_and_isolates_guard_state(self):
        st = grammar.PrefixState(
            strict=False,
            enforce_chord_order=True,
            enforce_declared_staff_cap=True,
        )
        for t in ["clef-G-2", "key+0", "time-4-4", "quarter", "C", "4", "tie-start", "bar"]:
            st.step(t)
        c = st.copy()
        self.assertTrue(c.enforce_chord_order)
        self.assertTrue(c.enforce_declared_staff_cap)
        self.assertEqual(c.open_ties_for_staff(0), frozenset({("C", 4, 0)}))
        # Mutate copy and verify original is unaffected
        for t in ["quarter", "C", "4", "tie-stop"]:
            c.step(t)
        self.assertEqual(c.open_ties_for_staff(0), frozenset())
        self.assertEqual(st.open_ties_for_staff(0), frozenset({("C", 4, 0)}))


if __name__ == "__main__":
    unittest.main()

"""Spike S6: MaxSAT confusion-lattice repair (TDD).

RED-first tests for the pure pieces: ``fallback_repair`` stat
extraction (clean / trimmed / spliced), tie-balance checking, and
lexicographic candidate ranking (fewer splices > fewer trims >
closed ties > higher logprob). Net-dependent rescoring is proven by
the 20-piece repair eval, not here.

Bekern note order is duration-pitch-octave (e.g. ``quarter A 4``),
verified against sys-dev refs.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import measure_decode as mdec


HEAD = ['clef-G-2', 'key+0', 'time-4-4']
FULL44 = ['quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4',
          'quarter', 'F', '4']


class FallbackRepairTest(unittest.TestCase):
    def test_clean_stream_untouched(self):
        toks = HEAD + FULL44 + ['bar']
        fixed, touched, spliced = mdec.fallback_repair(toks)
        self.assertEqual(fixed, toks)
        self.assertEqual((touched, spliced), (0, 0))

    def test_partial_measure_passes_through_untouched(self):
        # Strict-incomplete but loose-whole: trim returns the input
        # itself, so it counts as untouched (trim-to-self semantics).
        toks = HEAD + ['quarter', 'C', '4'] + ['bar']
        fixed, touched, spliced = mdec.fallback_repair(toks)
        self.assertEqual((fixed, touched, spliced), (toks, 0, 0))

    def test_garbage_measure_trimmed_not_spliced(self):
        toks = HEAD + ['grace', 'grace', 'tie-stop'] + ['bar']
        fixed, touched, spliced = mdec.fallback_repair(toks)
        self.assertEqual((touched, spliced), (1, 0))
        self.assertEqual(fixed, HEAD + ['bar'])
        self.assertNotIn('bar-rest', fixed)


class TiesBalancedTest(unittest.TestCase):
    def test_balanced(self):
        import lattice_repair as lr
        toks = ['quarter', 'C', '4', 'tie-start', 'quarter', 'C', '4',
                'tie-stop']
        self.assertTrue(lr.ties_balanced(toks))

    def test_unclosed(self):
        import lattice_repair as lr
        self.assertFalse(lr.ties_balanced(['quarter', 'C', '4',
                                           'tie-start']))

    def test_lone_stop(self):
        import lattice_repair as lr
        self.assertFalse(lr.ties_balanced(['quarter', 'C', '4',
                                           'tie-stop']))


class RankTest(unittest.TestCase):
    def test_prefers_bar_math_clean(self):
        import lattice_repair as lr
        clean = HEAD + FULL44 + ['bar']
        overfull = HEAD + FULL44 + ['quarter', 'G', '4', 'bar']
        # Overfull is invisible to trim counts (trim-to-self) but
        # strict-fails; it loses despite the better logprob.
        best = lr.rank_candidates([(overfull, 100.0), (clean, -50.0)])
        self.assertEqual(best, clean)

    def test_prefers_closed_ties(self):
        import lattice_repair as lr
        open_tie = HEAD + FULL44 + ['tie-start', 'bar']
        closed = HEAD + FULL44 + ['bar']
        best = lr.rank_candidates([(open_tie, 10.0), (closed, 9.0)])
        self.assertEqual(best, closed)

    def test_logprob_breaks_ties(self):
        import lattice_repair as lr
        a = HEAD + FULL44 + ['bar']
        b = HEAD + FULL44 + ['bar']
        best = lr.rank_candidates([(a, 1.0), (b, 2.0)])
        self.assertEqual(best, b)


if __name__ == '__main__':
    unittest.main()

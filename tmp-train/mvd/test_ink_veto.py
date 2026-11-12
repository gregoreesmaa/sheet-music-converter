"""Spike S1: unconsumed-ink EOS veto (TDD).

RED-first tests for the beam-search EOS veto: EOS must be masked while
HeatNet notehead peaks outnumber decoded note steps (plus tolerance),
and allowed once the decode catches up. No veto on RGB-only input
(fail open) — covered by the default-off kwarg.
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

import data
import grammar
import model


def _stub_net():
    vocab = len(data.VOCAB) + 3
    return SimpleNamespace(vocab=vocab, pad_id=vocab - 3,
                           bos_id=vocab - 2, eos_id=vocab - 1)


def _open_row(n_peaks, n_steps):
    # Grammar-open state (header only: EOS legal, no structural
    # spans rule engaged) so the tests isolate the veto: the ONLY
    # thing that may close EOS is the ink budget.
    toks = ['clef-G-2', 'key+0', 'time-4-4']
    st = grammar.PrefixState(strict=True)
    for t in toks:
        st.step(t)
    assert st.allowed()[1] is True
    hist = [grammar._T[t] for t in toks]
    return {'state': st, 'hist': hist, 'ngrams': set(),
            'gen_len': len(hist), 'closed': False,
            'ink_peaks': n_peaks, 'ink_steps': n_steps}


class InkVetoTest(unittest.TestCase):
    def test_peak_count_isolated_maxima(self):
        m = torch.zeros(1, 1, 32, 64)
        m[0, 0, 5, 5] = 0.9
        m[0, 0, 10, 40] = 0.7
        m[0, 0, 20, 60] = 0.99
        m[0, 0, 21, 60] = 0.4  # shoulder, not a peak
        self.assertEqual(model.count_notehead_peaks(m[0, 0]), 3)

    def test_peak_count_empty_map(self):
        m = torch.zeros(24, 96)
        self.assertEqual(model.count_notehead_peaks(m), 0)

    def test_veto_masks_eos_while_ink_unread(self):
        net = _stub_net()
        logits = torch.zeros(1, net.vocab)
        row = _open_row(n_peaks=10, n_steps=0)  # 0 steps vs 10 peaks
        model.MvdNet._apply_knobs(net, logits, [row], 0, 0.0, 1.0,
                                  0, 0, 0, ink_tol=2)
        self.assertEqual(logits[0, net.eos_id].item(), float('-inf'))

    def test_veto_releases_eos_when_caught_up(self):
        net = _stub_net()
        logits = torch.zeros(1, net.vocab)
        row = _open_row(n_peaks=5, n_steps=4)  # 4 steps vs 5 peaks, tol 2
        model.MvdNet._apply_knobs(net, logits, [row], 0, 0.0, 1.0,
                                  0, 0, 0, ink_tol=2)
        self.assertEqual(logits[0, net.eos_id].item(), 0.0)

    def test_no_veto_by_default(self):
        net = _stub_net()
        logits = torch.zeros(1, net.vocab)
        row = _open_row(n_peaks=10, n_steps=0)
        # legacy call shape (no ink_tol): EOS stays grammar-legal
        model.MvdNet._apply_knobs(net, logits, [row], 0, 0.0, 1.0,
                                  0, 0, 0)
        self.assertEqual(logits[0, net.eos_id].item(), 0.0)


if __name__ == '__main__':
    unittest.main()

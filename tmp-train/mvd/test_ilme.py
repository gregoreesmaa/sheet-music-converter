"""Spike S2: ILME dual-pass debias (TDD).

ILME (internal-LM estimation, shallow-fusion style): run the decoder a
second time with zeroed cross-attention memory to estimate the
decoder-only prior, then subtract ``lam * log P_ILM`` from the acoustic
log-probs on a restricted sub-vocab (articulation/dot/tie modifiers +
EOS) during beam search. Zero-train: no weights change.

RED-first tests: the pure subtraction, the default id set, and the
modifier-F1 gate metric. No ILME on RGB-only... (nothing input-gated:
the zero-memory pass works for any input; ``ilme_lambda=0`` keeps the
exact legacy path).
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

import data
import model


class ApplyIlmeTest(unittest.TestCase):
    def test_lambda_zero_identity(self):
        logp = torch.tensor([[-0.5, -1.2, -2.0]])
        ilm = torch.tensor([[-0.1, -3.0, -0.2]])
        out = model.apply_ilme(logp, ilm, 0.0, [0, 1, 2])
        self.assertTrue(torch.equal(out, logp))

    def test_only_restricted_ids_change(self):
        logp = torch.tensor([[-0.5, -1.2, -2.0, -0.7]])
        ilm = torch.tensor([[-0.1, -3.0, -0.2, -5.0]])
        out = model.apply_ilme(logp, ilm, 0.4, [1, 3])
        self.assertAlmostEqual(float(out[0, 0]), -0.5)
        self.assertAlmostEqual(float(out[0, 2]), -2.0)
        self.assertAlmostEqual(float(out[0, 1]), -1.2 - 0.4 * -3.0)
        self.assertAlmostEqual(float(out[0, 3]), -0.7 - 0.4 * -5.0)

    def test_higher_prior_gets_larger_penalty(self):
        # Same acoustic score; the token the ILM loves more must end
        # up ranked lower after debias.
        logp = torch.tensor([[-1.0, -1.0]])
        ilm = torch.tensor([[-0.2, -4.0]])
        out = model.apply_ilme(logp, ilm, 0.5, [0, 1])
        self.assertLess(float(out[0, 0]), float(out[0, 1]))

    def test_does_not_mutate_inputs(self):
        logp = torch.tensor([[-0.5, -1.2]])
        ilm = torch.tensor([[-0.1, -3.0]])
        before = logp.clone()
        model.apply_ilme(logp, ilm, 0.5, [0, 1])
        self.assertTrue(torch.equal(logp, before))


class DefaultIlmeIdsTest(unittest.TestCase):
    def test_contains_modifiers_and_eos_only(self):
        eos = len(data.VOCAB)  # any out-of-band marker for the test
        ids = model.default_ilme_ids(eos)
        toks = {data.VOCAB[i] for i in ids if i < len(data.VOCAB)}
        for m in ('dot', 'stacc', 'accent', 'tenuto', 'fermata',
                  'tie-start', 'tie-stop', 'slur-start', 'slur-stop',
                  'grace'):
            self.assertIn(m, toks)
        self.assertIn(eos, ids)
        for keep in ('C', 'quarter', 'bar', 'clef-G-2', 'key+0',
                     'time-4-4', 'rest'):
            self.assertNotIn(data.VOCAB.index(keep), ids)


class ModifierF1Test(unittest.TestCase):
    def test_perfect_match_scores_one(self):
        import eval_sys_gate as ev
        ref = ['clef-G-2', 'C', '4', 'quarter', 'dot', 'D', '4']
        self.assertAlmostEqual(ev.modifier_f1(ref, list(ref)), 1.0)

    def test_missed_modifier_hurts_recall(self):
        import eval_sys_gate as ev
        ref = ['C', '4', 'quarter', 'dot', 'D', '4', 'quarter', 'stacc']
        hyp = ['C', '4', 'quarter', 'D', '4', 'quarter']
        f1 = ev.modifier_f1(ref, hyp)
        # 0 modifier TP / 2 ref mods -> recall 0 -> f1 0, even though
        # every pitch/duration token matches.
        self.assertAlmostEqual(f1, 0.0)

    def test_pitch_only_errors_ignored(self):
        import eval_sys_gate as ev
        ref = ['C', '4', 'quarter', 'dot']
        hyp = ['D', '4', 'quarter', 'dot']
        self.assertAlmostEqual(ev.modifier_f1(ref, hyp), 1.0)

    def test_empty_both_sides_scores_one(self):
        import eval_sys_gate as ev
        self.assertAlmostEqual(ev.modifier_f1(['C', 'quarter'],
                                              ['C', 'quarter']), 1.0)


if __name__ == '__main__':
    unittest.main()

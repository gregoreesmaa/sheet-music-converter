"""Regression test for the T2.4 Gate 4 eval empty-decode bug.

``measure_decode.decode_system_with_measure_fallback`` /
``decode_multi_staff_system`` return bekern STRING token lists (via
``_ids_to_tokens``), but ``decode_system_v2`` validated them with
``data.decode``, which takes INT ids only and raises ``ValueError``
on strings — so every T2.4 hypothesis was discarded (empty hyp file,
``f1=0``) while in-memory ``ntokens`` stayed nonzero. Run with the
repo-root .venv python:

    .\\.venv\\Scripts\\python.exe -m unittest tmp-train/mvd/test_eval_sys_gate.py -v
"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch  # noqa: E402

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data  # noqa: E402
import eval_sys_gate as esg  # noqa: E402


class TestHypTokensValid(unittest.TestCase):
    def test_string_tokens_in_vocab_are_valid(self):
        toks = ['clef-G-2', 'key+0', 'time-4-4', 'quarter', 'C', '4',
                'bar']
        self.assertTrue(esg.hyp_tokens_valid(toks))
        # Pins the bug mechanism: the old data.decode check rejects
        # these outright (INT ids only).
        with self.assertRaises(ValueError):
            data.decode(toks)

    def test_string_tokens_outside_vocab_are_invalid(self):
        self.assertFalse(esg.hyp_tokens_valid(
            ['quarter', 'C', '4', 'not-a-bekern-token']))

    def test_empty_stream_is_valid(self):
        self.assertTrue(esg.hyp_tokens_valid([]))

    def test_int_ids_still_validate(self):
        self.assertTrue(esg.hyp_tokens_valid(
            [data.TOKEN_TO_ID['bar'], data.TOKEN_TO_ID['quarter']]))

    def test_int_ids_out_of_range_rejected(self):
        self.assertFalse(esg.hyp_tokens_valid([len(data.VOCAB) + 99]))


class FakeNet:
    """Stands in for MvdNet.beam_search (returns one row of ids)."""

    def __init__(self, ids):
        self._ids = list(ids)

    def beam_search(self, *args, **kwargs):
        return [list(self._ids)]


class TestDecodeSystemV2KeepsStringHypotheses(unittest.TestCase):
    def test_string_hypothesis_survives_validation(self):
        t = data.TOKEN_TO_ID
        beam_ids = [t['clef-G-2'], t['key+0'], t['time-4-4'],
                    t['quarter'], t['C'], t['4'], t['bar']]
        net = FakeNet(beam_ids)
        with tempfile.TemporaryDirectory(prefix='t24_fix_') as tmp:
            tmpd = Path(tmp)
            img_path = tmpd / 'strip.png'
            Image.new('RGB', (64, 64), (255, 255, 255)).save(img_path)
            staves = [[50.0, 60.0, 70.0, 80.0, 90.0]]
            with mock.patch.object(
                    esg, 'rect_staves_for',
                    return_value=(staves, 'test')), mock.patch.object(
                    esg, 'rectified_input_tensor',
                    return_value=torch.zeros(1, 3, 256, 64)):
                dec = esg.decode_system_v2(
                    net, str(img_path), {'img': 'strip.png'}, None,
                    'cpu', 256, 3, 576, False, tmpd, 'strip-clean-hyp')
            self.assertTrue(dec['vocab_valid'])
            self.assertGreater(len(dec['tokens']), 0)
            self.assertTrue(all(isinstance(x, str) for x in dec['tokens']))
            self.assertEqual(dec['ntokens'], len(dec['tokens']))
            on_disk = (tmpd / 'strip-clean-hyp-bekern.txt').read_text(
                encoding='utf-8').split()
            self.assertEqual(on_disk, dec['tokens'])
            self.assertGreater(len(on_disk), 0)


if __name__ == '__main__':
    unittest.main()

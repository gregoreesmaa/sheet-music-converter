"""Spike S8: pitch-shear SpecAugment (TDD).

RED-first tests for latent augmentation applied after CNN block 2
(encoder stage-1 blocks output): vertical pitch-shear by column,
staff-band row masks, micro-time column masks. The augmentation is a
pure function of explicit params (seeded per (seed, step) in train.py),
train-only, and strictly opt-in: augment=None keeps the legacy encode
path bitwise identical.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data
import model
import train


def _feats(h=8, w=16):
    import torch
    f = torch.arange(2 * 3 * h * w, dtype=torch.float32).reshape(2, 3, h, w)
    return f / float(h * w)


class SpecAugmentLatentTest(unittest.TestCase):
    def test_zero_shear_no_masks_is_identity(self):
        import torch
        f = _feats()
        out = model.specaugment_latent(
            f, {'slope': 0.0, 'bands': (), 'slices': ()})
        self.assertTrue(torch.equal(out, f))

    def test_same_params_bitwise_identical(self):
        import torch
        f = _feats()
        spec = {'slope': 0.02, 'bands': ((0.0, 0.125),), 'slices': ((0.5, 0.625),)}
        a = model.specaugment_latent(f, spec)
        b = model.specaugment_latent(f, spec)
        self.assertTrue(torch.equal(a, b))

    def test_shape_dtype_preserved(self):
        import torch
        f = _feats()
        spec = {'slope': -0.03, 'bands': ((0.25, 0.375),),
                'slices': ((0.0, 0.125), (0.875, 1.0))}
        out = model.specaugment_latent(f, spec)
        self.assertEqual(tuple(out.shape), tuple(f.shape))
        self.assertEqual(out.dtype, f.dtype)

    def test_bands_zero_expected_rows(self):
        import torch
        f = _feats() + 1.0  # nowhere zero, so zeros prove masking
        out = model.specaugment_latent(
            f, {'slope': 0.0, 'bands': ((0.25, 0.5),), 'slices': ()})
        # H=8: rows 2,3 zeroed across batch/channels/width.
        self.assertTrue(bool((out[:, :, 2:4, :] == 0).all()))
        self.assertTrue(bool((out[:, :, :2, :] != 0).all()))
        self.assertTrue(bool((out[:, :, 4:, :] != 0).all()))

    def test_slices_zero_expected_cols(self):
        import torch
        f = _feats() + 1.0
        out = model.specaugment_latent(
            f, {'slope': 0.0, 'bands': (), 'slices': ((0.5, 0.75),)})
        # W=16: cols 8..11 zeroed.
        self.assertTrue(bool((out[:, :, :, 8:12] == 0).all()))
        self.assertTrue(bool((out[:, :, :, :8] != 0).all()))
        self.assertTrue(bool((out[:, :, :, 12:] != 0).all()))

    def test_shear_moves_content(self):
        import torch
        f = _feats() + 1.0
        out = model.specaugment_latent(
            f, {'slope': 0.5, 'bands': (), 'slices': ()})
        self.assertFalse(bool((out == f).all()))

    def test_shear_zero_fill_not_wrap(self):
        import torch
        f = torch.zeros(1, 1, 8, 16)
        f[0, 0, 4, 8] = 1.0  # single content pixel
        out = model.specaugment_latent(
            f, {'slope': 2.0, 'bands': (), 'slices': ()})
        # Column 8 shifts down by round(2*(8-7.5)) = +1: the pixel
        # moves to row 5 and row 4 goes zero (not wrapped).
        self.assertEqual(float(out[0, 0, 5, 8]), 1.0)
        self.assertEqual(float(out[0, 0, 4, 8]), 0.0)
        # Column 0 shifts by round(2*(0-7.5)) = -15 (>= H): fully
        # zero-filled, nothing wrapped in from the bottom.
        self.assertTrue(bool((out[0, 0, :, 0] == 0).all()))


class SampleSpecAugTest(unittest.TestCase):
    def test_sampler_deterministic_per_stream(self):
        import random
        a = train.sample_specaug_params(random.Random('7:42:specaug'))
        b = train.sample_specaug_params(random.Random('7:42:specaug'))
        self.assertEqual(a, b)

    def test_sampler_off_switch(self):
        import random
        rng = random.Random('7:42:specaug')
        self.assertIsNone(train.maybe_specaug(rng, 0.0))
        rng = random.Random('7:42:specaug')
        got = train.maybe_specaug(rng, 1.0)
        self.assertIsNotNone(got)
        self.assertIn('slope', got)


class EncodeHookTest(unittest.TestCase):
    def test_none_augment_matches_plain_encode(self):
        import torch
        net = model.MvdNet(vocab=90, anisotropic=True,
                           d_model=32, layers=1)
        net.eval()
        img = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            a = net.encode(img)
            b = net.encode(img, augment=None)
        self.assertTrue(torch.equal(a, b))

    def test_neutral_spec_matches_plain_encode(self):
        # The stage-split path itself must be bitwise neutral: a
        # no-op spec through encoder[:4]/[4:] equals full encode.
        import torch
        net = model.MvdNet(vocab=90, anisotropic=True,
                           d_model=32, layers=1)
        net.eval()
        img = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            a = net.encode(img)
            b = net.encode(
                img, augment={'slope': 0.0, 'bands': (), 'slices': ()})
        self.assertTrue(torch.equal(a, b))

    def test_active_spec_changes_memory(self):
        import torch
        net = model.MvdNet(vocab=90, anisotropic=True,
                           d_model=32, layers=1)
        net.eval()
        img = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            a = net.encode(img)
            b = net.encode(img, augment={
                'slope': 0.02, 'bands': ((0.0, 0.0625),),
                'slices': ((0.0, 0.0625),)})
        self.assertFalse(bool(torch.equal(a, b)))

    def test_loss_accepts_augment_kwarg(self):
        import torch
        net = model.MvdNet(vocab=90, anisotropic=True,
                           d_model=32, layers=1)
        net.eval()
        tgt = torch.randint(0, 87, (1, 16))
        tgt[:, -1] = net.eos_id
        img = torch.randn(1, 3, 256, 256)
        l0 = net.loss(img, tgt)
        l1 = net.loss(img, tgt, augment=None)
        self.assertTrue(bool(torch.equal(l0, l1)))


if __name__ == '__main__':
    unittest.main()

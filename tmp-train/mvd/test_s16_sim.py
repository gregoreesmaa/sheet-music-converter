"""S16b simulator tests: deterministic, quad-recovering screen photos.

The simulator stands in for the one-phone captures: every test uses
seeded randomness only, and the TRUE page quad is known, so the S16
aligner is validated end-to-end without any real photos.
"""

import unittest

import cv2
import numpy as np

import s16_align as align
import s16_sim as sim


def small_page():
    img = np.full((160, 120), 235, np.uint8)
    for k in range(5):
        y = 30 + k * 12
        img[y - 1:y + 2, 10:110] = 60
    return img


def set_match(got, want, tol):
    """Max over true corners of min distance to a detection."""
    return max(min(float(np.linalg.norm(g - w)) for g in got)
               for w in want)


class TestS16Sim(unittest.TestCase):
    def test_deterministic_bytes(self):
        page = small_page()
        a, _ = sim.simulate_screen_photo(page, seed=16)
        b, _ = sim.simulate_screen_photo(page, seed=16)
        self.assertTrue(np.array_equal(a, b))
        c, _ = sim.simulate_screen_photo(page, seed=17)
        self.assertFalse(np.array_equal(a, c))

    def test_white_page_stays_bright(self):
        # Regression: an unmetered pipeline rendered white as ~98 max.
        # A metered exposure of a white screen is bright; desk surround
        # stays dark, so assert on the bright screen body (p90), not the
        # whole-frame mean.
        white = np.full((64, 64), 235, dtype=np.uint8)
        photo, _ = sim.simulate_screen_photo(white, seed=16)
        gray = photo.mean(axis=2)
        self.assertGreater(float(np.percentile(gray, 90)), 150.0)

    def test_quad_recovery(self):
        page = small_page()
        for seed in (16, 17, 18, 21, 22):
            photo, true_quad = sim.simulate_screen_photo(
                page, seed=seed)
            found = align.find_page_quad(photo)
            self.assertLess(set_match(found, true_quad, 0), 3.0)

    def test_align_recovers_page(self):
        # Full chain: sim photo -> quad -> frame ~= original page
        # (gain/offset-invariant correlation; moire + noise survive).
        # Measured 0.75-0.76 (metered exposure) vs wrong-frame nulls
        # at -0.14 (identity) and 0.42-0.44 (20 px-shifted quad), so
        # 0.60 separates with margin on both sides.
        page = small_page()
        h, w = page.shape[:2]
        for seed in (16, 17, 18):
            photo, _ = sim.simulate_screen_photo(page, seed=seed)
            quad = align.find_page_quad(photo)
            back = align.warp_to_frame(cv2.cvtColor(photo,
                                                    cv2.COLOR_BGR2GRAY),
                                       quad, w, h)
            a = back.astype(float).ravel()
            b = page.astype(float).ravel()
            a -= a.mean()
            b -= b.mean()
            corr = float(a @ b / np.sqrt((a @ a) * (b @ b)))
            self.assertGreater(corr, 0.60)


if __name__ == '__main__':
    unittest.main()

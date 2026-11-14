"""S16 aligner slice 1 tests: page-quad detection + homography recovery.

Synthetic pairs with KNOWN warps (no repo binaries, no camera): a white
page with staff-like lines on a dark desk, warped by a known
perspective. The aligner must recover the page frame to <= 2 px corner
error — the same bar the real-photo aligner must meet.
"""

import unittest

import cv2
import numpy as np

import s16_align as align


def synth_page(w=400, h=560):
    """White page, 5 staff lines, on a dark desk pad (larger canvas)."""
    desk = np.full((h + 80, w + 80), 40, np.uint8)
    page = np.full((h, w), 235, np.uint8)
    for k in range(5):
        y = 100 + k * 20
        page[y - 1:y + 2, 30:w - 30] = 60
    desk[40:40 + h, 40:40 + w] = page
    return desk


def warp_known(img, seed=16):
    """Perspective warp with a recorded homography (corner jitter)."""
    rng = np.random.RandomState(seed)
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + rng.uniform(-25, 25, size=(4, 2)).astype(np.float32)
    h_mat, _ = cv2.findHomography(src, dst)
    return cv2.warpPerspective(img, h_mat, (w, h),
                               borderValue=40), h_mat, dst


class TestS16Quad(unittest.TestCase):
    def test_quad_on_unwarped_page(self):
        img = synth_page()
        quad = align.find_page_quad(img)
        # Ordered tl, tr, br, bl against the true page rect.
        self.assertEqual(quad.shape, (4, 2))
        for got, want in zip(quad.tolist(),
                             [(40, 40), (440, 40), (440, 600), (40, 600)]):
            self.assertLess(abs(got[0] - want[0]), 3.0)
            self.assertLess(abs(got[1] - want[1]), 3.0)

    def test_quad_fails_loud_on_blank(self):
        with self.assertRaises(ValueError):
            align.find_page_quad(np.full((100, 100), 40, np.uint8))

    def test_homography_recovers_frame(self):
        img = synth_page()
        warped, h_mat, _ = warp_known(img)
        rect = np.float32([[40, 40], [40 + 400, 40],
                           [40 + 400, 40 + 560], [40, 40 + 560]])
        expected = cv2.perspectiveTransform(rect.reshape(1, 4, 2),
                                            h_mat).reshape(4, 2)
        quad = align.find_page_quad(warped)
        # Set matching: every true corner needs a detection within 2 px.
        err = max(min(float(np.linalg.norm(q - e)) for q in quad)
                  for e in expected)
        self.assertLess(err, 2.0)

    def test_identity_roundtrip_stable(self):
        img = synth_page()
        h, w = img.shape[:2]
        full = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        back = align.warp_to_frame(img, full, w, h)
        self.assertLess(float(np.abs(back.astype(int)
                                     - img.astype(int)).mean()), 1.0)


if __name__ == '__main__':
    unittest.main()

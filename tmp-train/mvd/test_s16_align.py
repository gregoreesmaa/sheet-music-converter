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


def smooth_field(h, w, seed=7):
    """Deterministic page-curl-like displacement (x, y) in pixels."""
    rng = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    dx = 6.0 * np.sin(2 * np.pi * yy / h) + rng.uniform(-0.5, 0.5)
    dy = 4.0 * np.sin(2 * np.pi * xx / w + 1.0) + rng.uniform(-0.5, 0.5)
    return dx, dy


def warp_field(img, dx, dy, fill=40):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return cv2.remap(img, xx + dx.astype(np.float32),
                     yy + dy.astype(np.float32),
                     cv2.INTER_LINEAR, borderValue=fill)


class TestS16Tps(unittest.TestCase):
    def test_identity_is_exact(self):
        rng = np.random.RandomState(0)
        pts = rng.uniform(0, 100, size=(12, 2))
        tps = align.tps_fit(pts, pts, lam=1e-6)
        got = align.tps_apply(tps, pts)
        self.assertLess(float(np.abs(got - pts).max()), 1e-3)

    def test_recovers_smooth_curl(self):
        # 7x5 control grid; hold out interior columns (edges stay in
        # the training hull — no extrapolation allowed).
        h, w = 200, 160
        dx, dy = smooth_field(h, w)
        ys, xs = np.mgrid[10:h:30, 10:w:30].reshape(2, -1)
        grid = np.stack([xs, ys], axis=1)
        moved = grid + np.stack(
            [dx[ys.astype(int), xs.astype(int)],
             dy[ys.astype(int), xs.astype(int)]], axis=1)
        ncols = len(np.unique(xs))
        train_idx = [i for i in range(len(grid)) if (i % ncols) in (0, 2, 4)]
        test_idx = [i for i in range(len(grid)) if (i % ncols) in (1, 3)]
        tps = align.tps_fit(grid[train_idx], moved[train_idx], lam=1.0)
        pred = align.tps_apply(tps, grid[test_idx])
        err = float(np.abs(pred - moved[test_idx]).max())
        self.assertLess(err, 2.0)

    def test_noisy_points_fail_soft(self):
        # Heavy noise + strong regularization: bounded output, no crash.
        rng = np.random.RandomState(3)
        pts = rng.uniform(0, 100, size=(10, 2))
        noisy = pts + rng.normal(0, 5.0, size=pts.shape)
        tps = align.tps_fit(pts, noisy, lam=100.0)
        got = align.tps_apply(tps, pts)
        self.assertTrue(bool(np.isfinite(got).all()))
        self.assertLess(float(np.abs(got - pts).max()), 15.0)

    def test_end_to_end_curl_correction(self):
        # Warp a page with curl, fit TPS on a control grid, unwarp a
        # held-out staff point back to within 2 px of truth.
        img = synth_page(160, 200)
        h, w = img.shape[:2]
        dx, dy = smooth_field(h, w, seed=11)
        warped = warp_field(img, dx, dy)
        ys, xs = np.mgrid[10:h:25, 10:w:25].reshape(2, -1)
        grid = np.stack([xs, ys], axis=1).astype(float)
        moved = grid + np.stack(
            [dx[ys, xs], dy[ys, xs]], axis=1)
        # Map warped -> original: fit inverse on moved->grid.
        tps = align.tps_fit(moved, grid, lam=1.0)
        probe = np.array([[80.0, 100.0]])
        truth = probe  # straight-line point in the original frame
        warped_probe = probe + np.stack(
            [dx[[100], [80]], dy[[100], [80]]], axis=1)
        back = align.tps_apply(tps, warped_probe)
        self.assertLess(float(np.abs(back - truth).max()), 2.0)


def staff_peak_rows(img, margin=45):
    """Row positions of dark staff lines (middle-third profile).

    Ignores ``margin`` rows at the top/bottom: the desk/page edge
    leaves a strong border gradient after any warp, and staff lines
    never live there in the test setup.
    """
    h, w = img.shape[:2]
    x0, x1 = w // 3, 2 * w // 3
    prof = 255.0 - img[:, x0:x1].astype(float).mean(axis=1)
    neigh = np.maximum(np.maximum(prof[:-2], prof[1:-1]), prof[2:])
    is_peak = np.zeros(h, dtype=bool)
    is_peak[1:-1] = (prof[1:-1] >= neigh) & (prof[1:-1] > 20.0)
    rows = [int(y) for y in np.where(is_peak)[0]
            if margin <= y < h - margin]
    # One row per line: merge runs within 2 px.
    merged = []
    for y in rows:
        if merged and y - merged[-1] <= 2:
            merged[-1] = (merged[-1] + y) // 2
        else:
            merged.append(y)
    return merged


class TestS16TpsRefine(unittest.TestCase):
    def test_tps_warp_image_identity(self):
        img = synth_page(160, 200)
        h, w = img.shape[:2]
        ys, xs = np.mgrid[0:h:40, 0:w:40].reshape(2, -1)
        grid = np.stack([xs, ys], axis=1).astype(float)
        tps = align.tps_fit(grid, grid, lam=1e-6)
        back = align.tps_warp_image(img, tps, (w, h))
        self.assertLess(float(np.abs(back.astype(int)
                                     - img.astype(int)).mean()), 1.0)

    def test_refine_straightens_staff(self):
        # Curl-warped page + TRUE moved staff curves (perfect
        # detection); refined staff rows must match canonical rows.
        # NOTE: synth_page pads the page with a 40 px desk margin, so
        # its staff lines (page rows 100..180) sit at image rows
        # 140..220.
        img = synth_page(160, 200)
        h, w = img.shape[:2]
        dx, dy = smooth_field(h, w, seed=21)
        warped = warp_field(img, dx, dy)
        canon = [140, 160, 180, 200, 220]
        # Staff curves in the warped frame: remap samples
        # warped[y, x] = img[y + dy, x + dx], so the photo position of
        # original (x, y0) solves yw + dy = y0, xw + dx = x. Fixed-point
        # iteration converges (|grad| << 1); simulates perfect staff
        # detection in warped coordinates.
        xs = np.arange(0, w, 10, dtype=float)
        curves = []
        for y0 in canon:
            xw = xs.copy()
            yw = np.full_like(xs, float(y0))
            for _ in range(6):
                xi = np.clip(xw.astype(int), 0, w - 1)
                yi = np.clip(yw.astype(int), 0, h - 1)
                xw = xs - dx[yi, xi]
                yw = float(y0) - dy[yi, xi]
            curves.append(np.stack([xw, yw], axis=1))
        out = align.refine_with_staff(warped, [(curves, canon)],
                                      n_per_line=16, lam=1.0)
        self.assertEqual(out.shape, (h, w))
        peaks = staff_peak_rows(out)
        self.assertEqual(len(peaks), 5)
        for got, want in zip(sorted(peaks), canon):
            self.assertLess(abs(got - want), 3.0)


if __name__ == '__main__':
    unittest.main()

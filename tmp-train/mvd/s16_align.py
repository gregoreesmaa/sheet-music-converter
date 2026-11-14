"""S16/S16b page-frame aligner, slice 1: quad detection + homography.

Given a phone photo of a page on a contrasting pad, finds the page
quadrilateral and warps it back to a fixed ``(W, H)`` frame. Slice 2
(TPS refine from engraver staff tables) builds on the recovered frame.
Pure OpenCV + numpy; deterministic (no RNG).

Slice-1 scope is the GLOBAL stage only; local curl/keystone stays for
the TPS refine. Verified against synthetic pairs with known warps
(``test_s16_align.py``): recovered corners within 2 px.
"""

import cv2
import numpy as np

__all__ = ['find_page_quad', 'warp_to_frame', 'order_points',
           'tps_fit', 'tps_apply', 'tps_warp_image',
           'refine_with_staff']


def _tps_kernel(r):
    """Thin-plate radial basis ``U(r) = r^2 log r`` (``U(0) = 0``)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        out = r ** 2 * np.log(r, out=np.zeros_like(r), where=r > 0)
    return np.where(r > 0, out, 0.0)


def tps_fit(src, dst, lam=1.0):
    """Fit a thin-plate spline mapping ``src -> dst`` control points.

    Both are ``[N, 2]`` float arrays (``N >= 4`` non-collinear points).
    Solves the regularized TPS system by least squares (robust to
    near-duplicate control points); ``lam`` is the bending-energy
    weight (``0`` interpolates, large values approach affine).
    Returns a dict with control points, nonlinear weights and affine
    part (float64). Deterministic; raises ``ValueError`` on fewer
    than 4 points.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape[0] < 4 or src.shape != dst.shape or src.shape[1] != 2:
        raise ValueError('need >= 4 (x, y) control point pairs')
    n = src.shape[0]
    diff = src[:, None, :] - src[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    k = _tps_kernel(dist)
    p = np.hstack([np.ones((n, 1)), src])
    upper = np.hstack([k + lam * np.eye(n), p])
    lower = np.hstack([p.T, np.zeros((3, 3))])
    big_l = np.vstack([upper, lower])
    y = np.vstack([dst, np.zeros((3, 2))])
    coef, _, _, _ = np.linalg.lstsq(big_l, y, rcond=None)
    return {'ctrl': src, 'w': coef[:n], 'a': coef[n:]}


def tps_apply(tps, pts):
    """Apply a fitted TPS to ``[M, 2]`` query points -> ``[M, 2]``."""
    pts = np.asarray(pts, dtype=np.float64)
    ctrl, w, a = tps['ctrl'], tps['w'], tps['a']
    diff = pts[:, None, :] - ctrl[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    k = _tps_kernel(dist)
    lin = np.hstack([np.ones((pts.shape[0], 1)), pts])
    return k @ w + lin @ a


def tps_warp_image(img, tps, out_wh):
    """Remap ``img`` through a fitted TPS to ``(w, h)`` output.

    Evaluates the TPS on the regular output grid (output pixel ->
    source coordinate) and resamples with bilinear interpolation.
    Grayscale or BGR; out-of-frame samples replicate the edge.
    """
    w, h = out_wh
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    grid = np.stack([xx.ravel(), yy.ravel()], axis=1)
    src = tps_apply(tps, grid).reshape(h, w, 2)
    return cv2.remap(img, src[:, :, 0].astype(np.float32),
                     src[:, :, 1].astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def refine_with_staff(img, staves, n_per_line=16, lam=1.0):
    """TPS-refine a page frame against staff-line control points.

    ``staves`` is ``[(curves, rows), ...]``: per staff, ``curves`` is
    the 5 detected staff-line polylines (``[N, 2]`` arrays in this
    image's coordinates) and ``rows`` the 5 canonical straight-row
    targets (production: ``rectify.canon_y`` values for that staff).
    Control points sample each curve uniformly in x (``n_per_line``
    points). Rendering needs the reverse map (output pixel -> warped
    source pixel), so the TPS is fit FROM the canonical grid TO the
    warped curves and evaluated on the regular output grid; the whole
    image follows. Returns the dewarped image (same shape).
    """
    src, dst = [], []
    for curves, rows in staves:
        if len(curves) != 5 or len(rows) != 5:
            raise ValueError('need 5 curves + 5 canonical rows per staff')
        for curve, row in zip(curves, rows):
            c = np.asarray(curve, dtype=np.float64)
            xs = np.linspace(c[:, 0].min(), c[:, 0].max(), n_per_line)
            ys = np.interp(xs, c[:, 0], c[:, 1])
            # photo coords (warped frame) ...
            src.append(np.stack([xs, ys], axis=1))
            # ... corresponding canonical grid coords.
            dst.append(np.stack([xs, np.full_like(xs, float(row))],
                                axis=1))
    # Reverse fit: canonical output pixel -> warped source pixel.
    tps = tps_fit(np.vstack(dst), np.vstack(src), lam=lam)
    h, w = img.shape[:2]
    return tps_warp_image(img, tps, (w, h))


def order_points(quad):
    """Order 4 points as tl, tr, br, bl (sums/diffs method)."""
    q = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    sums = q.sum(axis=1)
    diffs = np.diff(q, axis=1).ravel()  # y - x
    tl = q[int(np.argmin(sums))]
    br = q[int(np.argmax(sums))]
    tr = q[int(np.argmin(diffs))]
    bl = q[int(np.argmax(diffs))]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def find_page_quad(img):
    """Largest bright quadrilateral in a BGR/gray photo.

    Paper is the brightest large region against a darker pad: blur,
    Otsu-threshold, keep the largest external contour, approximate to
    a polygon. Returns ordered ``(4, 2)`` float32 corners or raises
    ``ValueError`` when no quadrilateral is found (fail loud — a
    missing page is a rejected pair, never a silent crop). Assumes a
    visible pad margin (page area 5–98% of the frame); full-bleed
    tight crops belong to the TPS slice.
    """
    gray = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if img.ndim == 3 else img)
    if float(np.std(gray.astype(np.float32))) < 1.0:
        raise ValueError('no contrast: uniform image')
    h, w = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError('no contours found')
    biggest = max(contours, key=cv2.contourArea)
    area_ratio = float(cv2.contourArea(biggest)) / (h * w)
    if not 0.05 <= area_ratio <= 0.98:
        raise ValueError(
            'page area ratio %.3f outside [0.05, 0.98]' % area_ratio)
    peri = cv2.arcLength(biggest, True)
    for eps in (0.02, 0.05, 0.10):
        approx = cv2.approxPolyDP(biggest, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            pts = approx.reshape(4, 2).astype(np.float32)
            # Subpixel refinement: integer poly corners sit up to
            # ~1 px off the true edge intersection; blurred/noisy
            # phone photos need the extra precision.
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                    40, 0.001)
            cv2.cornerSubPix(gray, pts, (5, 5), (-1, -1), crit)
            return order_points(pts)
    raise ValueError('no quadrilateral page contour found')


def warp_to_frame(img, quad, w, h):
    """Warp the page quad back to a ``(w, h)`` frame (BGR/gray kept)."""
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    h_mat, _ = cv2.findHomography(np.asarray(quad, dtype=np.float32),
                                  dst)
    return cv2.warpPerspective(img, h_mat, (w, h),
                               borderMode=cv2.BORDER_REPLICATE)

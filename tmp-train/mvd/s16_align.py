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

__all__ = ['find_page_quad', 'warp_to_frame', 'order_points']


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
            return order_points(approx.reshape(4, 2))
    raise ValueError('no quadrilateral page contour found')


def warp_to_frame(img, quad, w, h):
    """Warp the page quad back to a ``(w, h)`` frame (BGR/gray kept)."""
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    h_mat, _ = cv2.findHomography(np.asarray(quad, dtype=np.float32),
                                  dst)
    return cv2.warpPerspective(img, h_mat, (w, h),
                               borderMode=cv2.BORDER_REPLICATE)

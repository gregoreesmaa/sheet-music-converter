"""S16b screen-shoot simulator (stand-in for the one-phone captures).

Honest two-stage physics, no camera needed:
1. DISPLAY: the page is rendered onto an LCD subpixel lattice (each
   gray pixel -> one RGB vertical stripe triple, slight aperture
   blur). This is what moire comes from — a periodic emitter grid.
2. CAPTURE: the screen is perspectively placed on a dark room
   background (tilt + yaw), then defocus blur, auto-exposure
   gain/offset, vignetting, sensor noise, and a JPEG round-trip.

Deterministic per ``seed`` (stdlib RNG only): same inputs always give
byte-identical outputs, so the simulated set is regenerable and never
needs committing. Returns the photo plus the TRUE page quad, which is
what validates the S16 aligner without any real photos.
"""

import math
import random

import cv2
import numpy as np

__all__ = ['simulate_screen_photo', 'simulate_screen_variant',
           'warp_table']


def _display_lattice(page):
    """Gray page -> RGB LCD stripe image (3x wide), then camera-side
    integration.

    Each LCD pixel emits its gray value split across 3 subpixels
    (R/G/B-only columns). A real sensor integrates light over its
    pixel footprint, so the second blur (~1 LCD pixel) mixes every
    subpixel group back toward the emitted (v, v, v): without it the
    pipeline point-samples the stripe pattern and the photo comes out
    ~3x too dark. The blur kills most moire carrier; the warp
    resampling at non-integer ratios leaves a faint beating texture.
    """
    g = np.asarray(page, dtype=np.float32)
    if g.ndim == 3:
        g = g.mean(axis=2)
    h, w = g.shape
    scr = np.zeros((h, w * 3, 3), dtype=np.float32)
    scr[:, 0::3, 0] = g
    scr[:, 1::3, 1] = g
    scr[:, 2::3, 2] = g
    scr = cv2.GaussianBlur(scr, (0, 0), 0.8)
    return cv2.GaussianBlur(scr, (0, 0), 1.5)


def _room_background(photo_w, photo_h, rng):
    """Near-black room surround with a faint vertical gradient."""
    base = rng.uniform(6.0, 16.0)
    yy = np.linspace(0, 1, photo_h, dtype=np.float32)[:, None, None]
    return (np.full((photo_h, photo_w, 3), base, dtype=np.float32)
            * (0.85 + 0.3 * yy))


def simulate_screen_photo(page, seed=0, photo_wh=(800, 600),
                          tilt_deg=8.0, jpeg_quality=None):
    """Simulate photographing ``page`` on a monitor with a phone.

    ``page`` is HxW grayscale/RGB uint8 (a print render). Returns
    ``(photo_bgr_uint8, true_quad)`` where ``true_quad`` is the
    ordered (tl, tr, br, bl) screen-corner position in photo pixels.
    All randomness derives from ``seed``.
    """
    rng = random.Random(seed)
    screen = _display_lattice(page)
    sh, sw = screen.shape[:2]
    photo_w, photo_h = photo_wh

    # Screen placement: centered, ~78% width, small seeded offsets.
    cx, cy = photo_w / 2.0, photo_h / 2.0
    dw = 0.78 * photo_w
    dh = dw * (sh / sw)
    if dh > 0.92 * photo_h:
        dh = 0.92 * photo_h
        dw = dh * (sw / sh)
    ox = rng.uniform(-8.0, 8.0)
    oy = rng.uniform(-8.0, 8.0)
    hw, hh = dw / 2.0, dh / 2.0
    tilt = math.radians(tilt_deg + rng.uniform(-3.0, 3.0))
    yaw = math.radians(rng.uniform(-4.0, 4.0))
    # Corner offsets: yaw shears x with y, tilt shears y with x.
    corners = []
    for sx, sy in ((-1.0, -1.0), (1.0, -1.0),
                   (1.0, 1.0), (-1.0, 1.0)):
        px = sx * hw + math.tan(yaw) * sy * hh
        py = sy * hh + math.tan(tilt) * sx * hw * 0.3
        corners.append([cx + ox + px, cy + oy + py])
    dst = np.float32(corners)
    src = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
    h_mat, _ = cv2.findHomography(src, dst)

    photo = _room_background(photo_w, photo_h, rng)
    layer = cv2.warpPerspective(screen, h_mat, (photo_w, photo_h),
                                borderValue=(0, 0, 0))
    coverage = (layer.sum(axis=2) > 1.0).astype(np.float32)
    photo = np.where(coverage[:, :, None] > 0, layer, photo)

    # Defocus, then metered auto-exposure: a real camera gains up for
    # its subject (the screen), which is what makes a white page read
    # ~200 instead of ~78 despite the 1-in-3 subpixel duty cycle.
    photo = cv2.GaussianBlur(photo, (0, 0),
                             rng.uniform(0.3, 1.0))
    cov = coverage.astype(bool)
    subj = photo[cov].mean() if cov.any() else photo.mean()
    gain = min(max(170.0 / max(subj, 1.0), 0.5), 5.0)
    photo = photo * gain + rng.uniform(-6.0, 6.0)
    ys, xs = np.mgrid[0:photo_h, 0:photo_w].astype(np.float32)
    r2 = (((xs - photo_w / 2) / (photo_w / 2)) ** 2
          + ((ys - photo_h / 2) / (photo_h / 2)) ** 2) / 2.0
    photo = photo * (1.0 - 0.25 * np.clip(r2, 0.0, 1.0))[:, :, None]
    photo = np.clip(photo, 0, 255)
    poisson = (np.sqrt(np.maximum(photo, 0.0))
               * rng.uniform(0.010, 0.025)
               * np.random.RandomState(seed + 1).randn(*photo.shape))
    photo = np.clip(photo + poisson
                    + np.random.RandomState(seed + 2).randn(*photo.shape)
                    * rng.uniform(0.8, 1.8), 0, 255).astype(np.uint8)

    if jpeg_quality is None:
        jpeg_quality = rng.randint(82, 95)
    ok, buf = cv2.imencode('.jpg', photo,
                           [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    if not ok:
        raise RuntimeError('jpeg encode failed')
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), dst


def simulate_screen_variant(page, seed=0, jpeg_quality=None):
    """Post-alignment training variant: same frame, camera photometrics.

    The S16 pipeline aligns photos BEFORE training (homography+TPS),
    so training sees geometry-correct pages with camera photometrics:
    subpixel-mosaic resampling (mild rotation/scale for moire),
    defocus, metered exposure, light vignette, sensor noise, JPEG.
    Output has the input's ``(h, w)`` frame. Returns ``(img, H)`` with
    the exact warp applied, so callers warp the strip's rectify table
    with :func:`warp_table` instead of trusting stale geometry.
    Deterministic by seed.
    """
    rng = random.Random(seed)
    screen = _display_lattice(page)
    sh, sw = screen.shape[:2]
    h, w = screen.shape[:2][0], sw // 3
    ang = rng.uniform(-0.5, 0.5)
    scl = rng.uniform(1.0, 1.05)
    mat = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), ang, scl)
    shot = cv2.warpAffine(screen, mat, (sw, sh),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    H = np.eye(3)
    H[:2, :] = mat
    # Strip-frame equivalent of the screen-frame warp: screen coords
    # are 3x-stretched strips (S), the output downsamples 3:1 in x
    # (D); tables live in strip coordinates, so they take D @ H @ S.
    S = np.diag([3.0, 1.0, 1.0])
    D = np.diag([1.0 / 3.0, 1.0, 1.0])
    H = D @ H @ S
    # Downsample the 3x subpixel width back to page frame.
    shot = cv2.resize(shot, (w, h), interpolation=cv2.INTER_AREA)
    shot = cv2.GaussianBlur(shot, (0, 0), rng.uniform(0.3, 0.8))
    subj = float(shot.reshape(-1, 3).mean())
    gain = min(max(170.0 / max(subj, 1.0), 0.5), 4.0)
    shot = shot * gain + rng.uniform(-4.0, 4.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = (((xx - w / 2) / (w / 2)) ** 2
          + ((yy - h / 2) / (h / 2)) ** 2) / 2.0
    shot = shot * (1.0 - 0.12 * np.clip(r2, 0.0, 1.0))[:, :, None]
    shot = np.clip(shot, 0, 255)
    shot = (shot + np.random.RandomState(seed + 1).randn(*shot.shape)
            * rng.uniform(0.6, 1.4))
    shot = np.clip(shot, 0, 255).astype(np.uint8)
    if jpeg_quality is None:
        jpeg_quality = rng.randint(85, 95)
    ok, buf = cv2.imencode('.jpg', shot,
                           [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    if not ok:
        raise RuntimeError('jpeg encode failed')
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), H


def warp_table(table, H, out_w):
    """Map a staff table through a projective warp, analytically.

    ``table`` is the ``curves_to_table`` format (``w_in`` width,
    per-line y-values at ``stride`` columns). Every dense curve point
    is pushed through ``H`` and resampled onto the output grid, so the
    returned table describes the warped image exactly (up to the
    format's native stride-8 quantization) — no detection needed, no
    silent mismatch. Raises on control-point/width mismatch like
    ``table_to_curves`` does.
    """
    w_in = int(table['w_in'])
    stride = int(table.get('stride', 8))
    H = np.asarray(H, dtype=np.float64)
    grid = np.arange(w_in, dtype=np.float64)
    src = np.array([i for i in range(0, w_in, stride)]
                   + ([w_in - 1] if (w_in - 1) % stride else []),
                   dtype=np.float64)
    out = {'stride': stride, 'w_in': int(out_w), 'staves': []}
    for staff in table['staves']:
        lines = []
        for rows in staff:
            a = np.asarray(rows, dtype=np.float64)
            if a.shape[0] != src.shape[0]:
                raise ValueError('table/w_in shape mismatch: '
                                 '%s vs %s' % (a.shape, src.shape))
            y = np.interp(grid, src, a)
            pts = np.stack([grid, y], axis=1)
            hp = (H @ np.hstack(
                [pts, np.ones((len(pts), 1))]).T).T
            hp = hp[:, :2] / hp[:, 2:3]
            order = np.argsort(hp[:, 0])
            gx = np.array(
                [i for i in range(0, out_w, stride)]
                + ([out_w - 1] if (out_w - 1) % stride else []),
                dtype=np.float64)
            gy = np.interp(gx, hp[order][:, 0], hp[order][:, 1])
            lines.append([round(float(v), 2) for v in gy])
        out['staves'].append(lines)
    return out

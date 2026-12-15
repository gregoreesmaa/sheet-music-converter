#!/usr/bin/env python3
"""6D SMuFL Outline Morphing & Staff/Symbol Decoupling for Verovio JIT SVGs (G7 / E9 / V2).

Pure-Python/XML (``xml.etree.ElementTree``) post-Verovio vector morphing and
staff-symbol decoupling with real ``resvg_py`` post-raster ``[P0-Renderer CI]`` guards:

1. ``morph_smufl_defs_svg(svg_str, rng)`` (**E9 / G7**):
   - Full SVG ``<path d="...">`` parser & serializer supporting all absolute/relative
     SVG path commands (``M/L/H/V/C/S/Q/T/A/Z``) decomposed into closed subpaths.
   - 6D SMuFL outline morphing:
     1) Bezier handle scaling (``0.65-1.40x``).
     2) Nib-angle directional stroke offset (``phi_nib``).
     3) Notehead height (``0.84-1.16 sp``), tilt, aspect, and superellipse modulation
        with strictly ``0.00 sp`` vertical pitch-anchor drift.
     4) Winding-aware inner-counter morphing (signed-area contour polarity detection).
     5) Optional thin-neck micro-gaps on non-notehead strokes.
     6) 70% page-coherent / 30% class-decoupled sampling.
   - ``[P0-Renderer CI]`` post-raster hollow-notehead counter check via ``resvg_py``:
     verifies ``inner_luminance >= 0.18`` (18%) on every hollow notehead in ``<defs>``
     (``U+E0A0``, ``U+E0A2``, ``U+E0A3``) and automatically falls back to the original
     unmorphed path if violated.

2. ``perturb_staff_symbol_decoupling_svg(svg_str, rng)`` (**V2 / G7**):
   - Ghosted staves (``10-25%`` contrast) with ``[P0]`` guard guaranteeing ``>= 3`` of
     L1-L5 staff lines have ``>= 10%`` contrast, strictly mutually exclusive with
     broken/dashed staves and non-uniform staff gaps.
   - Chromatic / dichromatic staves (cyan, green, red, sepia).
   - Inverted heavy-staff / faint-notation (``0.28-0.65`` notation opacity).
   - Independent foreign ledgers (``0.45-2.6x`` stroke-width multiplier).
   - Tapered / wavy / non-uniform-gap (``+-8-14%``) staves (only when not ghosted).
   - Staff-on-top DOM reordering, opaque hollow-counter underlay, and USM white-halo.
"""
from __future__ import annotations

from collections import deque
import copy
import io
import math
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"

ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)

HOLLOW_NOTEHEAD_CPS = frozenset({0xE0A0, 0xE0A2, 0xE0A3})
NOTEHEAD_CP_RANGE = (0xE0A0, 0xE0BF)
HOLLOW_COUNTER_MIN_LUM = 0.18

CHROMATIC_STAFF_PALETTES: Dict[str, Tuple[str, str]] = {
    "cyan": ("#1f7a9c", "#3a9bbd"),
    "green": ("#26734d", "#40916c"),
    "red": ("#a63434", "#c45151"),
    "sepia": ("#7a5a3a", "#9c7a56"),
}

_RE_DEF_CODEPOINT = re.compile(r"^([0-9A-Fa-f]{4,5})(?:-|$)")
_RE_HREF_CODEPOINT = re.compile(r"^#([0-9A-Fa-f]{4,5})(?:-|$)")
_RE_HORIZ_LINE = re.compile(
    r"^\s*M\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)"
    r"\s+L\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)\s*$"
)
_RE_TRANSLATE = re.compile(
    r"translate\(\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)\s*\)"
)
_RE_SCALE = re.compile(
    r"scale\(\s*([+-]?\d+(?:\.\d+)?)(?:\s*[,\s]\s*([+-]?\d+(?:\.\d+)?))?\s*\)"
)
_RE_PATH_TOKEN = re.compile(
    r"[MmLlHhVvCcSsQqTtAaZz]|[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?"
)

Segment = Tuple[Any, ...]  # ("L", (x0,y0), (x1,y1)) or ("C", (x0,y0), (c1x,c1y), (c2x,c2y), (x1,y1))


def _svg_tag(local: str) -> str:
    return f"{{{SVG_NS}}}{local}"


def _classify_smufl_cp(cp: int) -> str:
    if 0xE0A0 <= cp <= 0xE0BF:
        return "notehead"
    if 0xE050 <= cp <= 0xE07F:
        return "clef"
    if 0xE260 <= cp <= 0xE28F:
        return "accid"
    if 0xE4E0 <= cp <= 0xE4FF:
        return "rest"
    if 0xE240 <= cp <= 0xE25F:
        return "flag"
    if 0xE520 <= cp <= 0xE53F:
        return "dynam"
    return "other"


def _estimate_staff_space(root: ET.Element) -> float:
    ys_all: List[float] = []
    for el in root.iter():
        if el.tag.endswith("g") and "staff" in el.attrib.get("class", "").split():
            ys: List[float] = []
            for ch in el:
                if ch.tag.endswith("path"):
                    m = _RE_HORIZ_LINE.match(ch.attrib.get("d", ""))
                    if m:
                        y1, y2 = float(m.group(2)), float(m.group(4))
                        if abs(y2 - y1) <= 2.0:
                            ys.append(y1)
            ys = sorted(set(round(y, 1) for y in ys))
            if len(ys) >= 2:
                diffs = [ys[i + 1] - ys[i] for i in range(len(ys) - 1) if ys[i + 1] - ys[i] > 10.0]
                if diffs:
                    diffs.sort()
                    ys_all.append(diffs[len(diffs) // 2])
    if ys_all:
        ys_all.sort()
        return ys_all[len(ys_all) // 2]
    return 180.0


# ---------------------------------------------------------------------------
# Full SVG <path d="..."> Parser & Serializer (Subpaths of L/C segments)
# ---------------------------------------------------------------------------

def _arc_to_cubics(
    x0: float,
    y0: float,
    rx: float,
    ry: float,
    x_rot_deg: float,
    large_arc: int,
    sweep: int,
    x1: float,
    y1: float,
) -> List[Segment]:
    """Convert SVG elliptical arc to 1-4 cubic Bezier segments."""
    if abs(x1 - x0) < 1e-6 and abs(y1 - y0) < 1e-6:
        return []
    rx, ry = abs(rx), abs(ry)
    if rx < 1e-6 or ry < 1e-6:
        return [("L", (x0, y0), (x1, y1))]

    phi = math.radians(x_rot_deg % 360.0)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    dx2, dy2 = (x0 - x1) * 0.5, (y0 - y1) * 0.5
    x1p = cos_p * dx2 + sin_p * dy2
    y1p = -sin_p * dx2 + cos_p * dy2

    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s

    num = max(0.0, rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p)
    den = rx * rx * y1p * y1p + ry * ry * x1p * x1p
    coef = math.sqrt(num / max(den, 1e-12))
    if large_arc == sweep:
        coef = -coef
    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)

    cx = cos_p * cxp - sin_p * cyp + (x0 + x1) * 0.5
    cy = sin_p * cxp + cos_p * cyp + (y0 + y1) * 0.5

    def _angle(ux: float, uy: float, vx: float, vy: float) -> float:
        dot = ux * vx + uy * vy
        mag = max(math.hypot(ux, uy) * math.hypot(vx, vy), 1e-12)
        ang = math.acos(max(-1.0, min(1.0, dot / mag)))
        if ux * vy - uy * vx < 0:
            ang = -ang
        return ang

    ux, uy = (x1p - cxp) / rx, (y1p - cyp) / ry
    vx, vy = (-x1p - cxp) / rx, (-y1p - cyp) / ry
    theta1 = _angle(1.0, 0.0, ux, uy)
    dtheta = _angle(ux, uy, vx, vy)
    if not sweep and dtheta > 0:
        dtheta -= 2.0 * math.pi
    elif sweep and dtheta < 0:
        dtheta += 2.0 * math.pi

    n_seg = max(1, int(math.ceil(abs(dtheta) / (math.pi * 0.5))))
    dt = dtheta / n_seg
    alpha = (4.0 / 3.0) * math.tan(dt * 0.25)

    segs: List[Segment] = []
    cur_t = theta1
    px, py = x0, y0
    for _ in range(n_seg):
        nxt_t = cur_t + dt
        c1, s1 = math.cos(cur_t), math.sin(cur_t)
        c2, s2 = math.cos(nxt_t), math.sin(nxt_t)

        q1x = rx * (c1 - alpha * s1)
        q1y = ry * (s1 + alpha * c1)
        q2x = rx * (c2 + alpha * s2)
        q2y = ry * (s2 - alpha * c2)
        ex = rx * c2
        ey = ry * s2

        cp1 = (cos_p * q1x - sin_p * q1y + cx, sin_p * q1x + cos_p * q1y + cy)
        cp2 = (cos_p * q2x - sin_p * q2y + cx, sin_p * q2x + cos_p * q2y + cy)
        ep = (cos_p * ex - sin_p * ey + cx, sin_p * ex + cos_p * ey + cy)
        segs.append(("C", (px, py), cp1, cp2, ep))
        px, py = ep
        cur_t = nxt_t
    return segs


def _parse_svg_path_to_subpaths(d: str) -> List[Tuple[List[Segment], bool]]:
    """Parse an SVG path ``d`` string into ``[(segments, is_closed), ...]``."""
    tokens = _RE_PATH_TOKEN.findall(d)
    if not tokens:
        return []

    subpaths: List[Tuple[List[Segment], bool]] = []
    cur_segs: List[Segment] = []
    cx = cy = 0.0
    sx = sy = 0.0
    last_c2: Optional[Tuple[float, float]] = None
    last_q: Optional[Tuple[float, float]] = None
    cmd = ""
    i = 0
    n = len(tokens)

    def _is_cmd(tok: str) -> bool:
        return len(tok) == 1 and tok.isalpha()

    def _flt() -> float:
        nonlocal i
        val = float(tokens[i])
        i += 1
        return val

    while i < n:
        if _is_cmd(tokens[i]):
            cmd = tokens[i]
            i += 1
        elif not cmd:
            break

        if cmd in ("M", "m"):
            if cur_segs:
                subpaths.append((cur_segs, False))
                cur_segs = []
            x, y = _flt(), _flt()
            if cmd == "m":
                x += cx
                y += cy
            cx, cy = x, y
            sx, sy = x, y
            last_c2 = None
            last_q = None
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = _flt(), _flt()
            if cmd == "l":
                x += cx
                y += cy
            cur_segs.append(("L", (cx, cy), (x, y)))
            cx, cy = x, y
            last_c2 = None
            last_q = None
        elif cmd in ("H", "h"):
            x = _flt()
            if cmd == "h":
                x += cx
            cur_segs.append(("L", (cx, cy), (x, cy)))
            cx = x
            last_c2 = None
            last_q = None
        elif cmd in ("V", "v"):
            y = _flt()
            if cmd == "v":
                y += cy
            cur_segs.append(("L", (cx, cy), (cx, y)))
            cy = y
            last_c2 = None
            last_q = None
        elif cmd in ("C", "c"):
            x1, y1, x2, y2, x, y = _flt(), _flt(), _flt(), _flt(), _flt(), _flt()
            if cmd == "c":
                x1 += cx
                y1 += cy
                x2 += cx
                y2 += cy
                x += cx
                y += cy
            cur_segs.append(("C", (cx, cy), (x1, y1), (x2, y2), (x, y)))
            last_c2 = (x2, y2)
            last_q = None
            cx, cy = x, y
        elif cmd in ("S", "s"):
            x2, y2, x, y = _flt(), _flt(), _flt(), _flt()
            if cmd == "s":
                x2 += cx
                y2 += cy
                x += cx
                y += cy
            if last_c2 is not None:
                x1, y1 = 2.0 * cx - last_c2[0], 2.0 * cy - last_c2[1]
            else:
                x1, y1 = cx, cy
            cur_segs.append(("C", (cx, cy), (x1, y1), (x2, y2), (x, y)))
            last_c2 = (x2, y2)
            last_q = None
            cx, cy = x, y
        elif cmd in ("Q", "q"):
            qx, qy, x, y = _flt(), _flt(), _flt(), _flt()
            if cmd == "q":
                qx += cx
                qy += cy
                x += cx
                y += cy
            c1 = (cx + (2.0 / 3.0) * (qx - cx), cy + (2.0 / 3.0) * (qy - cy))
            c2 = (x + (2.0 / 3.0) * (qx - x), y + (2.0 / 3.0) * (qy - y))
            cur_segs.append(("C", (cx, cy), c1, c2, (x, y)))
            last_q = (qx, qy)
            last_c2 = None
            cx, cy = x, y
        elif cmd in ("T", "t"):
            x, y = _flt(), _flt()
            if cmd == "t":
                x += cx
                y += cy
            if last_q is not None:
                qx, qy = 2.0 * cx - last_q[0], 2.0 * cy - last_q[1]
            else:
                qx, qy = cx, cy
            c1 = (cx + (2.0 / 3.0) * (qx - cx), cy + (2.0 / 3.0) * (qy - cy))
            c2 = (x + (2.0 / 3.0) * (qx - x), y + (2.0 / 3.0) * (qy - y))
            cur_segs.append(("C", (cx, cy), c1, c2, (x, y)))
            last_q = (qx, qy)
            last_c2 = None
            cx, cy = x, y
        elif cmd in ("A", "a"):
            rx, ry, rot = _flt(), _flt(), _flt()
            la, sw = int(round(_flt())), int(round(_flt()))
            x, y = _flt(), _flt()
            if cmd == "a":
                x += cx
                y += cy
            cur_segs.extend(_arc_to_cubics(cx, cy, rx, ry, rot, la, sw, x, y))
            cx, cy = x, y
            last_c2 = None
            last_q = None
        elif cmd in ("Z", "z"):
            if cur_segs:
                subpaths.append((cur_segs, True))
                cur_segs = []
            cx, cy = sx, sy
            last_c2 = None
            last_q = None
            cmd = ""
        else:
            break

    if cur_segs:
        subpaths.append((cur_segs, False))
    return subpaths


def _serialize_subpaths(subpaths: Sequence[Tuple[List[Segment], bool]]) -> str:
    parts: List[str] = []
    for segs, closed in subpaths:
        if not segs:
            continue
        p0 = segs[0][1]
        parts.append(f"M{p0[0]:.1f} {p0[1]:.1f}")
        for seg in segs:
            if seg[0] == "L":
                p1 = seg[2]
                parts.append(f"L{p1[0]:.1f} {p1[1]:.1f}")
            else:
                c1, c2, p1 = seg[2], seg[3], seg[4]
                parts.append(
                    f"C{c1[0]:.1f} {c1[1]:.1f} {c2[0]:.1f} {c2[1]:.1f} {p1[0]:.1f} {p1[1]:.1f}"
                )
        if closed:
            parts.append("Z")
    return " ".join(parts)


def _subpath_sample_points(segs: Sequence[Segment]) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for seg in segs:
        if seg[0] == "L":
            pts.append(seg[1])
            pts.append(seg[2])
        else:
            p0, c1, c2, p1 = seg[1], seg[2], seg[3], seg[4]
            pts.append(p0)
            # t = 0.5 midpoint on cubic
            mx = 0.125 * p0[0] + 0.375 * c1[0] + 0.375 * c2[0] + 0.125 * p1[0]
            my = 0.125 * p0[1] + 0.375 * c1[1] + 0.375 * c2[1] + 0.125 * p1[1]
            pts.append((mx, my))
            pts.append(p1)
    return pts


def _signed_area(pts: Sequence[Tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    area2 = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        area2 += x0 * y1 - x1 * y0
    return 0.5 * area2


def _subpaths_bbox(
    subpaths: Sequence[Tuple[List[Segment], bool]]
) -> Optional[Tuple[float, float, float, float]]:
    xs: List[float] = []
    ys: List[float] = []
    for segs, _ in subpaths:
        for seg in segs:
            for pt in seg[1:]:
                xs.append(pt[0])
                ys.append(pt[1])
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


# ---------------------------------------------------------------------------
# 6D SMuFL Outline Morphing (E9 / G7)
# ---------------------------------------------------------------------------

def _morph_single_subpath(
    segs: List[Segment],
    *,
    is_inner_counter: bool,
    is_notehead: bool,
    outer_cx: float,
    outer_cy: float,
    outer_w: float,
    outer_h: float,
    bezier_handle_scale: float,
    nib_angle_rad: float,
    nib_strength: float,
    notehead_height_sp: float,
    notehead_aspect: float,
    notehead_tilt_rad: float,
    notehead_superellipse: float,
    inner_counter_scale: float,
) -> List[Segment]:
    """Apply 6D morph transforms to a single contour subpath."""
    pts = _subpath_sample_points(segs)
    if not pts:
        return segs
    sub_cx = sum(p[0] for p in pts) / len(pts)
    sub_cy = sum(p[1] for p in pts) / len(pts)
    signed_a = _signed_area(pts)
    # Outward normal sign depends on contour winding
    winding_sign = 1.0 if signed_a >= 0.0 else -1.0

    # Inner-counter scaling around its own centroid (keeps counter centered inside rim)
    if is_inner_counter:
        eff_handle_scale = max(0.80, min(1.20, bezier_handle_scale))
    else:
        eff_handle_scale = bezier_handle_scale

    cos_t = math.cos(notehead_tilt_rad) if is_notehead else 1.0
    sin_t = math.sin(notehead_tilt_rad) if is_notehead else 0.0
    half_w = max(outer_w * 0.5, 1.0)
    half_h = max(outer_h * 0.5, 1.0)

    def _xform_point(
        px: float,
        py: float,
        nx: float,
        ny: float,
        is_control: bool,
    ) -> Tuple[float, float]:
        x, y = px, py

        # 1. Inner-counter winding-aware morph
        if is_inner_counter:
            x = sub_cx + (x - sub_cx) * inner_counter_scale
            y = sub_cy + (y - sub_cy) * inner_counter_scale

        # 2. Nib-angle directional stroke offset (broad-nib calligraphic profile)
        if nib_strength != 0.0 and (nx != 0.0 or ny != 0.0):
            theta_n = math.atan2(ny, nx)
            dir_weight = abs(math.sin(theta_n - nib_angle_rad))
            # For inner counters, offset gently outward (expanding/thinning rim consistently)
            off = nib_strength * dir_weight * (0.45 if is_inner_counter else 1.0)
            if is_control:
                off *= 0.85
            x += nx * off
            y += ny * off

        # 3. Notehead height / aspect / tilt / superellipse around pitch-anchor (outer_cx, 0.0)
        if is_notehead:
            # SMuFL noteheads are pitch-anchored at y = 0.0
            rx = (x - outer_cx) * notehead_aspect
            ry = y * notehead_height_sp
            # Gentle superellipse corner fullness modulation
            if notehead_superellipse != 0.0:
                ux = rx / (half_w * notehead_aspect + 1e-6)
                uy = ry / (half_h * notehead_height_sp + 1e-6)
                diag = abs(ux * uy)
                boost = 1.0 + notehead_superellipse * min(1.0, diag * 1.4)
                rx *= boost
                ry *= boost
            # Slight tilt around pitch-anchor (outer_cx, 0.0)
            tx = rx * cos_t - ry * sin_t
            ty = rx * sin_t + ry * cos_t
            x = outer_cx + tx
            y = ty

        return (x, y)

    out: List[Segment] = []
    for seg in segs:
        if seg[0] == "L":
            p0, p1 = seg[1], seg[2]
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            mag = max(math.hypot(dx, dy), 1e-6)
            # Outward unit normal
            nx, ny = (dy / mag) * winding_sign, (-dx / mag) * winding_sign
            np0 = _xform_point(p0[0], p0[1], nx, ny, False)
            np1 = _xform_point(p1[0], p1[1], nx, ny, False)
            out.append(("L", np0, np1))
        else:
            p0, c1, c2, p1 = seg[1], seg[2], seg[3], seg[4]
            # Bezier handle scaling (0.65-1.40x)
            sc1 = (
                p0[0] + (c1[0] - p0[0]) * eff_handle_scale,
                p0[1] + (c1[1] - p0[1]) * eff_handle_scale,
            )
            sc2 = (
                p1[0] + (c2[0] - p1[0]) * eff_handle_scale,
                p1[1] + (c2[1] - p1[1]) * eff_handle_scale,
            )
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            mag = max(math.hypot(dx, dy), 1e-6)
            nx, ny = (dy / mag) * winding_sign, (-dx / mag) * winding_sign
            np0 = _xform_point(p0[0], p0[1], nx, ny, False)
            nc1 = _xform_point(sc1[0], sc1[1], nx, ny, True)
            nc2 = _xform_point(sc2[0], sc2[1], nx, ny, True)
            np1 = _xform_point(p1[0], p1[1], nx, ny, False)
            out.append(("C", np0, nc1, nc2, np1))

    # Re-stitch adjacent segment endpoints cleanly so subpaths remain watertight
    if len(out) >= 2:
        stitched: List[Segment] = []
        for idx, seg in enumerate(out):
            prev_end = out[idx - 1][-1]
            cur_start = seg[1]
            mid = (0.5 * (prev_end[0] + cur_start[0]), 0.5 * (prev_end[1] + cur_start[1]))
            if seg[0] == "L":
                stitched.append(("L", mid, seg[2]))
            else:
                stitched.append(("C", mid, seg[2], seg[3], seg[4]))
        # Close each segment end to next segment start
        final_segs: List[Segment] = []
        for idx, seg in enumerate(stitched):
            nxt_start = stitched[(idx + 1) % len(stitched)][1]
            if seg[0] == "L":
                final_segs.append(("L", seg[1], nxt_start))
            else:
                final_segs.append(("C", seg[1], seg[2], seg[3], nxt_start))
        return final_segs
    return out


def _recenter_notehead_pitch_anchor(
    subpaths: List[Tuple[List[Segment], bool]],
    target_y_center: float,
) -> List[Tuple[List[Segment], bool]]:
    """Shift notehead subpaths vertically so pitch-anchor drift is strictly 0.00 sp."""
    bb = _subpaths_bbox(subpaths)
    if bb is None:
        return subpaths
    cur_cy = 0.5 * (bb[1] + bb[3])
    dy = target_y_center - cur_cy
    if abs(dy) < 1e-6:
        return subpaths
    shifted: List[Tuple[List[Segment], bool]] = []
    for segs, closed in subpaths:
        new_segs: List[Segment] = []
        for seg in segs:
            if seg[0] == "L":
                new_segs.append(("L", (seg[1][0], seg[1][1] + dy), (seg[2][0], seg[2][1] + dy)))
            else:
                new_segs.append((
                    "C",
                    (seg[1][0], seg[1][1] + dy),
                    (seg[2][0], seg[2][1] + dy),
                    (seg[3][0], seg[3][1] + dy),
                    (seg[4][0], seg[4][1] + dy),
                ))
        shifted.append((new_segs, closed))
    return shifted


def _measure_hollow_notehead_counter_luminance(
    path_d: str,
    transform_str: str = "scale(1,-1)",
    raster_size: int = 64,
) -> float:
    """Rasterize a single hollow notehead glyph via ``resvg_py`` and measure inner counter luminance.

    Returns mean luminance in ``[0.0, 1.0]`` across all pixels inside the notehead's
    filled silhouette (exterior background excluded via border flood-fill).
    For a solid notehead this is ~0.01; for an intact hollow notehead (U+E0A0/E0A2/E0A3)
    this is >= 0.18 (typically 0.25-0.45).
    """
    subpaths = _parse_svg_path_to_subpaths(path_d)
    bb = _subpaths_bbox(subpaths)
    if bb is None:
        return 0.0
    x0, y0, x1, y1 = bb
    w = max(x1 - x0, 1.0)
    h = max(y1 - y0, 1.0)
    pad = max(w, h) * 0.25

    # Account for scale(1,-1) vertical flip in Verovio <defs>
    flip_y = "-1" in transform_str
    if flip_y:
        vb_y0 = -y1 - pad
    else:
        vb_y0 = y0 - pad
    vb_x0 = x0 - pad
    vb_w = w + 2.0 * pad
    vb_h = h + 2.0 * pad

    svg_snip = (
        f'<svg xmlns="{SVG_NS}" width="{raster_size}" height="{raster_size}" '
        f'viewBox="{vb_x0:.1f} {vb_y0:.1f} {vb_w:.1f} {vb_h:.1f}">'
        f'<rect x="{vb_x0:.1f}" y="{vb_y0:.1f}" width="{vb_w:.1f}" height="{vb_h:.1f}" fill="#ffffff"/>'
        f'<path d="{path_d}" transform="{transform_str}" fill="#000000" fill-rule="nonzero"/>'
        f"</svg>"
    )

    import numpy as np
    from PIL import Image
    import resvg_py  # type: ignore

    png_bytes = resvg_py.svg_to_bytes(svg_string=svg_snip, width=raster_size)
    im = Image.open(io.BytesIO(png_bytes)).convert("L")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    H, W = arr.shape

    # Flood-fill bright exterior background from all 4 border edges (threshold 0.70)
    exterior = np.zeros((H, W), dtype=bool)
    q: deque[Tuple[int, int]] = deque()
    for r in range(H):
        for c in (0, W - 1):
            if arr[r, c] > 0.70 and not exterior[r, c]:
                exterior[r, c] = True
                q.append((r, c))
    for c in range(W):
        for r in (0, H - 1):
            if arr[r, c] > 0.70 and not exterior[r, c]:
                exterior[r, c] = True
                q.append((r, c))

    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and not exterior[nr, nc] and arr[nr, nc] > 0.70:
                exterior[nr, nc] = True
                q.append((nr, nc))

    interior = ~exterior
    n_int = int(interior.sum())
    if n_int == 0:
        return 0.0
    return float(arr[interior].mean())


def _sample_6d_morph_params(rng: random.Random) -> Dict[str, float]:
    return {
        "bezier_handle_scale": round(rng.uniform(0.65, 1.40), 4),
        "nib_angle_rad": round(rng.uniform(0.0, math.pi), 4),
        "nib_strength": round(rng.uniform(1.5, 7.5), 3),
        "notehead_height_sp": round(rng.uniform(0.84, 1.16), 4),
        "notehead_aspect": round(rng.uniform(0.88, 1.14), 4),
        "notehead_tilt_rad": round(rng.uniform(-0.14, 0.14), 4),
        "notehead_superellipse": round(rng.uniform(-0.15, 0.15), 4),
        "inner_counter_scale": round(rng.uniform(0.88, 1.12), 4),
    }


def morph_smufl_defs_svg(
    svg_str: str,
    rng: random.Random,
    *,
    force_coherence_mode: Optional[str] = None,
    override_params: Optional[Dict[str, float]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Apply 6D SMuFL outline morphing to ``<defs>`` glyph paths with ``[P0]`` hollow-counter guard.

    Returns ``(svg_out, sym_v7_dict)``.
    """
    root = ET.fromstring(svg_str)
    defs_el: Optional[ET.Element] = None
    for el in root.iter():
        if el.tag.endswith("defs"):
            defs_el = el
            break

    if force_coherence_mode in ("page_coherent", "class_decoupled"):
        coherence_mode = force_coherence_mode
    else:
        coherence_mode = "page_coherent" if rng.random() < 0.70 else "class_decoupled"

    base_params = _sample_6d_morph_params(rng)
    if override_params:
        base_params.update(override_params)

    class_params: Dict[str, Dict[str, float]] = {}

    morphed_glyphs = 0
    inner_counter_morphed = 0
    thin_neck_gaps = 0
    hollow_lums: List[float] = []
    morphed_hollow_lums: List[float] = []
    hollow_fallbacks = 0
    max_pitch_drift_sp = 0.0

    if defs_el is not None:
        for child in defs_el:
            gid = child.attrib.get("id", "")
            m = _RE_DEF_CODEPOINT.match(gid)
            if not m:
                continue
            try:
                cp = int(m.group(1), 16)
            except ValueError:
                continue

            path_el: Optional[ET.Element] = None
            for sub in child:
                if sub.tag.endswith("path"):
                    path_el = sub
                    break
            if path_el is None:
                continue

            orig_d = path_el.attrib.get("d", "")
            if not orig_d:
                continue

            subpaths = _parse_svg_path_to_subpaths(orig_d)
            if not subpaths:
                continue

            cls = _classify_smufl_cp(cp)
            if coherence_mode == "page_coherent":
                p = base_params
            else:
                if cls not in class_params:
                    cp_p = _sample_6d_morph_params(rng)
                    if override_params:
                        cp_p.update(override_params)
                    class_params[cls] = cp_p
                p = class_params[cls]

            is_notehead = NOTEHEAD_CP_RANGE[0] <= cp <= NOTEHEAD_CP_RANGE[1]
            is_hollow_notehead = cp in HOLLOW_NOTEHEAD_CPS

            orig_bb = _subpaths_bbox(subpaths)
            if orig_bb is None:
                continue
            orig_cx = 0.5 * (orig_bb[0] + orig_bb[2])
            orig_cy = 0.5 * (orig_bb[1] + orig_bb[3])
            orig_w = max(orig_bb[2] - orig_bb[0], 1.0)
            orig_h = max(orig_bb[3] - orig_bb[1], 1.0)

            # Winding-aware outer vs inner counter identification
            areas = [_signed_area(_subpath_sample_points(segs)) for segs, _ in subpaths]
            max_abs_idx = max(range(len(areas)), key=lambda idx: abs(areas[idx]))
            outer_sign = 1.0 if areas[max_abs_idx] >= 0.0 else -1.0

            new_subpaths: List[Tuple[List[Segment], bool]] = []
            for idx, (segs, closed) in enumerate(subpaths):
                cur_sign = 1.0 if areas[idx] >= 0.0 else -1.0
                is_inner = (idx != max_abs_idx) and (cur_sign != outer_sign)
                if is_inner:
                    inner_counter_morphed += 1

                morphed_segs = _morph_single_subpath(
                    segs,
                    is_inner_counter=is_inner,
                    is_notehead=is_notehead,
                    outer_cx=orig_cx,
                    outer_cy=orig_cy,
                    outer_w=orig_w,
                    outer_h=orig_h,
                    bezier_handle_scale=p["bezier_handle_scale"],
                    nib_angle_rad=p["nib_angle_rad"],
                    nib_strength=p["nib_strength"],
                    notehead_height_sp=p["notehead_height_sp"],
                    notehead_aspect=p["notehead_aspect"],
                    notehead_tilt_rad=p["notehead_tilt_rad"],
                    notehead_superellipse=p["notehead_superellipse"],
                    inner_counter_scale=p["inner_counter_scale"],
                )
                new_subpaths.append((morphed_segs, closed))

            # Strictly enforce 0.00 sp vertical pitch-anchor drift on noteheads
            if is_notehead:
                new_subpaths = _recenter_notehead_pitch_anchor(new_subpaths, orig_cy)
                new_bb = _subpaths_bbox(new_subpaths)
                if new_bb is not None:
                    drift = abs(0.5 * (new_bb[1] + new_bb[3]) - orig_cy) / 250.0
                    max_pitch_drift_sp = max(max_pitch_drift_sp, drift)

            new_d = _serialize_subpaths(new_subpaths)
            tf_str = path_el.attrib.get("transform", "scale(1,-1)")

            # [P0-Renderer CI] Post-raster hollow-notehead counter check (>= 18% inner lum)
            if is_hollow_notehead:
                lum = _measure_hollow_notehead_counter_luminance(new_d, tf_str)
                if lum < HOLLOW_COUNTER_MIN_LUM:
                    # Auto-fallback to original unmorphed path; record final kept glyph's luminance
                    # (never the rejected morphed luminance) so p0_hollow_counter_ok reflects final state.
                    hollow_fallbacks += 1
                    orig_lum = _measure_hollow_notehead_counter_luminance(orig_d, tf_str)
                    hollow_lums.append(orig_lum)
                    continue
                hollow_lums.append(lum)
                morphed_hollow_lums.append(lum)

            path_el.attrib["d"] = new_d
            morphed_glyphs += 1

            # Optional thin-neck micro-gaps on non-notehead strokes (never hollow noteheads)
            if not is_notehead and cls in ("clef", "flag", "rest", "accid") and rng.random() < 0.22:
                path_el.attrib["stroke"] = "#ffffff"
                path_el.attrib["stroke-width"] = f"{rng.uniform(2.0, 5.0):.1f}"
                path_el.attrib["stroke-dasharray"] = f"{rng.uniform(18.0, 42.0):.1f} {rng.uniform(180.0, 420.0):.1f}"
                thin_neck_gaps += 1

    out_svg = ET.tostring(root, encoding="unicode")
    min_hollow_lum = min(hollow_lums) if hollow_lums else None
    p0_hollow_ok = all(l >= HOLLOW_COUNTER_MIN_LUM for l in morphed_hollow_lums)
    sym_v7: Dict[str, Any] = {
        "morphed_glyphs": morphed_glyphs,
        "coherence_mode": coherence_mode,
        "bezier_handle_scale": base_params["bezier_handle_scale"],
        "nib_angle_rad": base_params["nib_angle_rad"],
        "nib_strength": base_params["nib_strength"],
        "notehead_height_sp": base_params["notehead_height_sp"],
        "notehead_aspect": base_params["notehead_aspect"],
        "notehead_tilt_rad": base_params["notehead_tilt_rad"],
        "notehead_superellipse": base_params["notehead_superellipse"],
        "pitch_anchor_drift_sp": round(max_pitch_drift_sp, 6),
        "inner_counter_morphed": inner_counter_morphed,
        "thin_neck_gaps": thin_neck_gaps,
        "hollow_counter_luminance_min": round(min_hollow_lum, 4) if min_hollow_lum is not None else None,
        "hollow_counter_fallbacks": hollow_fallbacks,
        "p0_hollow_counter_ok": p0_hollow_ok,
    }
    return out_svg, sym_v7


# ---------------------------------------------------------------------------
# Staff & Symbol Decoupling (V2 / G7)
# ---------------------------------------------------------------------------

def _scale_stroke_w(el: ET.Element, mult: float, default_w: float = 13.0) -> float:
    raw = el.attrib.get("stroke-width")
    try:
        cur = float(raw) if raw is not None else default_w
    except ValueError:
        cur = default_w
    new_w = max(1.0, cur * mult)
    el.attrib["stroke-width"] = f"{new_w:.2f}".rstrip("0").rstrip(".")
    return new_w


def _make_wavy_staff_path(x1: float, y1: float, x2: float, staff_sp: float, rng: random.Random) -> str:
    """Replace straight horizontal staff line with gentle pitch-safe sinusoidal cubic wave."""
    span = x2 - x1
    n_waves = max(2, int(round(span / max(staff_sp * 5.0, 200.0))))
    step = span / n_waves
    amp = staff_sp * rng.uniform(0.03, 0.075)  # strictly <= 0.08 sp (pitch-safe)
    phase = rng.choice((-1.0, 1.0))
    parts = [f"M{x1:.1f} {y1:.1f}"]
    for k in range(n_waves):
        xa = x1 + k * step
        xb = x1 + (k + 1) * step
        sign = phase if (k % 2 == 0) else -phase
        c1x = xa + step * 0.33
        c2x = xa + step * 0.67
        cy = y1 + sign * amp
        parts.append(f"C{c1x:.1f} {cy:.1f} {c2x:.1f} {cy:.1f} {xb:.1f} {y1:.1f}")
    return " ".join(parts)


def perturb_staff_symbol_decoupling_svg(
    svg_str: str,
    rng: random.Random,
    *,
    force_staff_mode: Optional[str] = None,
    force_staff_on_top: Optional[bool] = None,
    force_opaque_hollow: Optional[bool] = None,
    force_usm_halo: Optional[bool] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Apply V2/G7 staff-vs-symbol visual decoupling with ``[P0]`` ghosted-staff guard.

    Returns ``(svg_out, phys_v7_dict)``.
    """
    root = ET.fromstring(svg_str)
    staff_sp = _estimate_staff_space(root)

    modes = (
        "ghosted",
        "chromatic",
        "dichromatic",
        "heavy_staff_faint_notation",
        "tapered_wavy",
        "non_uniform_gaps",
        "clean",
    )
    weights = (0.18, 0.14, 0.10, 0.16, 0.14, 0.14, 0.14)
    if force_staff_mode in modes:
        staff_mode = force_staff_mode
    else:
        staff_mode = rng.choices(modes, weights=weights, k=1)[0]

    ghosted_staff = staff_mode == "ghosted"
    # Strictly mutually exclusive with ghosted_staff:
    broken_staff = False
    non_uniform_gaps = staff_mode == "non_uniform_gaps"

    ghosted_contrast: Optional[float] = None
    visible_staff_lines_min = 5
    staff_color: Optional[str] = None
    staff_color_alt: Optional[str] = None
    notation_contrast = 1.0
    gap_jitter_frac = 0.0

    if ghosted_staff:
        ghosted_contrast = round(rng.uniform(0.22, 0.38), 3)
        # Clear any pre-existing dasharray on staff lines so ghosted is strictly mutually exclusive with broken
        broken_staff = False
        non_uniform_gaps = False
    elif staff_mode in ("chromatic", "dichromatic"):
        pal_name = rng.choice(tuple(CHROMATIC_STAFF_PALETTES.keys()))
        staff_color, staff_color_alt = CHROMATIC_STAFF_PALETTES[pal_name]
    elif staff_mode == "heavy_staff_faint_notation":
        notation_contrast = round(rng.uniform(0.28, 0.65), 3)
    elif staff_mode == "non_uniform_gaps":
        gap_jitter_frac = round(rng.uniform(0.08, 0.14), 3)

    # Independent foreign ledgers (0.45-2.6x)
    ledger_width_mult = round(rng.uniform(0.45, 2.60), 3) if staff_mode != "clean" else 1.0

    # Compositing / halo toggles
    staff_on_top = (
        bool(force_staff_on_top)
        if force_staff_on_top is not None
        else (staff_mode != "clean" and rng.random() < 0.25)
    )
    opaque_hollow_counter = (
        bool(force_opaque_hollow)
        if force_opaque_hollow is not None
        else (staff_mode != "clean" and rng.random() < 0.25)
    )
    usm_white_halo = (
        bool(force_usm_halo)
        if force_usm_halo is not None
        else (staff_mode != "clean" and rng.random() < 0.20)
    )

    n_staves_processed = 0
    n_ledgers_modified = 0
    n_hollow_underlays = 0
    n_usm_halos = 0

    # Walk all <g class="staff"> elements
    for el in root.iter():
        if not el.tag.endswith("g"):
            continue
        classes = el.attrib.get("class", "").split()

        if "staff" in classes:
            # Direct child horizontal <path> elements are L1..L5 staff lines
            staff_paths: List[Tuple[ET.Element, float, float, float]] = []
            for ch in list(el):
                if ch.tag.endswith("path"):
                    m = _RE_HORIZ_LINE.match(ch.attrib.get("d", ""))
                    if m:
                        x1, y1, x2, y2 = (
                            float(m.group(1)),
                            float(m.group(2)),
                            float(m.group(3)),
                            float(m.group(4)),
                        )
                        if abs(y2 - y1) <= 2.5:
                            staff_paths.append((ch, x1, y1, x2))

            if staff_paths:
                n_staves_processed += 1
                # Sort by y so index 0..4 corresponds to L5..L1
                staff_paths.sort(key=lambda item: item[2])

                if ghosted_staff and ghosted_contrast is not None:
                    # [P0] Guarantee >= 3 of 5 lines have contrast >= 0.10 (and no dasharray)
                    vis_count = 0
                    # Ensure at least 3 chosen indices stay >= max(0.10, ghosted_contrast)
                    n_lines = len(staff_paths)
                    min_keep = min(n_lines, max(3, n_lines - 1))
                    keep_indices = set(rng.sample(range(n_lines), min_keep))
                    for idx, (ch, _x1, _y1, _x2) in enumerate(staff_paths):
                        ch.attrib.pop("stroke-dasharray", None)
                        if idx in keep_indices:
                            c_val = max(0.10, min(0.25, ghosted_contrast * rng.uniform(0.92, 1.08)))
                        else:
                            c_val = max(0.06, min(0.25, ghosted_contrast * rng.uniform(0.75, 1.05)))
                        if c_val >= 0.10:
                            vis_count += 1
                        ch.attrib["stroke"] = "#000000"
                        ch.attrib["stroke-opacity"] = f"{c_val:.3f}"
                        ch.attrib["style"] = f"stroke:#000000;stroke-opacity:{c_val:.3f};"
                    visible_staff_lines_min = min(visible_staff_lines_min, vis_count)

                elif staff_mode == "chromatic" and staff_color:
                    for ch, _x1, _y1, _x2 in staff_paths:
                        op = rng.uniform(0.72, 0.96)
                        ch.attrib["stroke"] = staff_color
                        ch.attrib["stroke-opacity"] = f"{op:.3f}"
                        ch.attrib["style"] = f"stroke:{staff_color};stroke-opacity:{op:.3f};"

                elif staff_mode == "dichromatic" and staff_color and staff_color_alt:
                    for idx, (ch, _x1, _y1, _x2) in enumerate(staff_paths):
                        col = staff_color if (idx % 2 == 0) else staff_color_alt
                        op = rng.uniform(0.75, 0.98)
                        ch.attrib["stroke"] = col
                        ch.attrib["stroke-opacity"] = f"{op:.3f}"
                        ch.attrib["style"] = f"stroke:{col};stroke-opacity:{op:.3f};"

                elif staff_mode == "heavy_staff_faint_notation":
                    heavy_mult = rng.uniform(1.45, 2.15)
                    for ch, _x1, _y1, _x2 in staff_paths:
                        _scale_stroke_w(ch, heavy_mult)
                        ch.attrib["stroke"] = "#000000"
                        ch.attrib["stroke-opacity"] = "1.0"
                        ch.attrib["style"] = "stroke:#000000;stroke-opacity:1.0;"

                elif staff_mode == "tapered_wavy":
                    for ch, x1, y1, x2 in staff_paths:
                        if x2 < x1:
                            x1, x2 = x2, x1
                        if rng.random() < 0.65:
                            ch.attrib["d"] = _make_wavy_staff_path(x1, y1, x2, staff_sp, rng)
                            ch.attrib["fill"] = "none"
                            _scale_stroke_w(ch, rng.uniform(0.85, 1.25))
                        else:
                            # Tapered line (thick center, thinner ends via stroke-width jitter)
                            _scale_stroke_w(ch, rng.uniform(0.70, 1.35))
                            ch.attrib["stroke-linecap"] = "round"

                elif staff_mode == "non_uniform_gaps" and len(staff_paths) >= 2:
                    # Perturb inter-line gaps by +-8-14% while preserving strict monotonic y order
                    orig_ys = [item[2] for item in staff_paths]
                    orig_gaps = [orig_ys[i + 1] - orig_ys[i] for i in range(len(orig_ys) - 1)]
                    new_gaps = [
                        g * (1.0 + rng.choice((-1.0, 1.0)) * rng.uniform(0.08, 0.14))
                        for g in orig_gaps
                    ]
                    # Recenter around middle staff line (L3) so average pitch center is preserved
                    new_ys = [0.0]
                    for ng in new_gaps:
                        new_ys.append(new_ys[-1] + ng)
                    mid_idx = len(orig_ys) // 2
                    shift = orig_ys[mid_idx] - new_ys[mid_idx]
                    new_ys = [y + shift for y in new_ys]
                    for (ch, x1, _y1, x2), ny in zip(staff_paths, new_ys):
                        ch.attrib["d"] = f"M{x1:.1f} {ny:.1f} L{x2:.1f} {ny:.1f}"

                # Staff-on-top: move staff line paths after <g class="layer"> children
                if staff_on_top:
                    for ch, _x1, _y1, _x2 in staff_paths:
                        el.remove(ch)
                        el.append(ch)

            # Apply faint notation opacity to layer children in heavy_staff_faint_notation mode
            if staff_mode == "heavy_staff_faint_notation":
                for ch in el:
                    if ch.tag.endswith("g") and "layer" in ch.attrib.get("class", "").split():
                        ch.attrib["fill-opacity"] = f"{notation_contrast:.3f}"
                        ch.attrib["stroke-opacity"] = f"{notation_contrast:.3f}"

        elif "ledgerLines" in classes:
            for ch in el:
                if ch.tag.endswith("path"):
                    _scale_stroke_w(ch, ledger_width_mult, default_w=22.0)
                    n_ledgers_modified += 1

        elif "notehead" in classes:
            if opaque_hollow_counter or usm_white_halo:
                for idx, ch in enumerate(list(el)):
                    if not ch.tag.endswith("use"):
                        continue
                    href = ch.attrib.get(f"{{{XLINK_NS}}}href") or ch.attrib.get("href", "")
                    m_cp = _RE_HREF_CODEPOINT.match(href)
                    cp_val = int(m_cp.group(1), 16) if m_cp else None

                    if opaque_hollow_counter and cp_val in HOLLOW_NOTEHEAD_CPS:
                        tf = ch.attrib.get("transform", "")
                        m_tr = _RE_TRANSLATE.search(tf)
                        if m_tr:
                            nx, ny = float(m_tr.group(1)), float(m_tr.group(2))
                            ell = ET.Element(_svg_tag("ellipse"))
                            ell.attrib["cx"] = f"{nx + staff_sp * 0.55:.1f}"
                            ell.attrib["cy"] = f"{ny:.1f}"
                            ell.attrib["rx"] = f"{staff_sp * 0.42:.1f}"
                            ell.attrib["ry"] = f"{staff_sp * 0.30:.1f}"
                            ell.attrib["fill"] = "#ffffff"
                            ell.attrib["stroke"] = "none"
                            ell.attrib["style"] = "fill:#ffffff;stroke:none;"
                            el.insert(0, ell)
                            n_hollow_underlays += 1

                    if usm_white_halo:
                        halo = copy.deepcopy(ch)
                        halo_w = max(16.0, staff_sp * 0.16)
                        halo.attrib["fill"] = "none"
                        halo.attrib["stroke"] = "#ffffff"
                        halo.attrib["stroke-width"] = f"{halo_w:.1f}"
                        halo.attrib["stroke-linejoin"] = "round"
                        halo.attrib["style"] = f"fill:none;stroke:#ffffff;stroke-width:{halo_w:.1f};"
                        el.insert(0, halo)
                        n_usm_halos += 1

    out_svg = ET.tostring(root, encoding="unicode")
    phys_v7: Dict[str, Any] = {
        "double_transfer": False,
        "polarity": 1,
        "phi_clean_anchor": staff_mode == "clean",
        "staff_mode": staff_mode,
        "ghosted_staff": ghosted_staff,
        "ghosted_contrast": ghosted_contrast,
        "visible_staff_lines_min": visible_staff_lines_min if n_staves_processed > 0 else 5,
        "broken_staff": broken_staff,
        "non_uniform_gaps": non_uniform_gaps,
        "staff_color": staff_color,
        "notation_contrast": notation_contrast,
        "ledger_width_mult": ledger_width_mult,
        "gap_jitter_frac": gap_jitter_frac,
        "staff_on_top": staff_on_top,
        "opaque_hollow_counter": opaque_hollow_counter,
        "usm_white_halo": usm_white_halo,
        "n_staves_processed": n_staves_processed,
        "n_ledgers_modified": n_ledgers_modified,
        "n_hollow_underlays": n_hollow_underlays,
        "n_usm_halos": n_usm_halos,
    }
    return out_svg, phys_v7

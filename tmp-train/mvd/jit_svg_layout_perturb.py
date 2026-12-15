#!/usr/bin/env python3
"""JIT SVG Layout, Spatial Rhythm, Collision, L3/Notation & Context Furniture Perturbations.

Implements VARIANCE.md v6/v7 vector-level SVG perturbations on Verovio SVGs with
built-in ``[P0-Renderer CI]`` guards:

1. ``perturb_spatial_rhythm_svg(svg_str, rng, prose_gt_boxes=None)`` (**G2**):
   - Piecewise monotonic horizontal warp ``x'(x)`` per measure/system (``bar_w_cv >= 0.22``,
     pre-barline cramping, cramped/stretched regimes).
   - ``[P0-Renderer CI]`` guard: ``min_onset_gap_sp >= 0.90`` and ``onset_inversions == 0``
     (automatically clamps warp amplitude if violated).
   - Co-transforms ``prose_gt_boxes`` exactly.
   - Returns ``(svg_out, spatial_v6_dict)``.

2. ``perturb_collision_topology_svg(svg_str, rng)`` (**G3**):
   - Controlled ``20-30%`` crowded/touching shifts: slurs piercing stems, dynamics grazing
     ledgers, lyrics kissing beams, accidentals grazing barlines.
   - ``[P0-Renderer CI]`` guard: ``max_core_occlusion_frac <= 0.35``.
   - Returns ``(svg_out, collision_dict)``.

3. ``perturb_l3_and_notation_svg(svg_str, rng)`` (**M2-M10**):
   - M2: 3-house cubic slur profiles (Henle flat, Peters arch, Breitkopf asymmetric) &
     dotted/half-dashed slurs.
   - M4: ``[m1-m2]`` multirest range + boxed ``D.S.``/``D.C.``/``To Coda`` + volta variants.
   - M5: ``(♯)->[♯]`` (35%), ``𝄪->×/♯♯``, accidental whiteout halo (15%).
   - M6: inverted below-staff fermatas (``E4C1->E4C5/E4C7``), ``tr.``/``+``, *gesperrt* ``c r e s c .``.
   - M7: curved roll-arc ``(`` on plain arpeggios, pedal retake notches, floating visual-only
     1-3 bar inset Ossia (``0.58-0.78x``, excluded from GT).
   - M8: ``perturb_l3_svg`` (odd/even italic lyrics, ``<harm>`` jazz shorthand ``Δ/ø/-7/+/°``
     ``>= 30%``, ``<fb>`` above-staff).
   - M10: non-GT distractors (``0``, ``①-⑤``, ``p/i/m/a``, ``I-IV``, ``V.S.`` — NEVER ``1-5``
     or ``⊓``/``V``), shaded callout boxes, boxed/circled ``mNum``.
   - Returns ``(svg_out, l3_notation_dict)``.

4. ``perturb_context_furniture_svg(svg_str, rng, prose_gt_boxes=None)`` (**G5**):
   - Borders, footnote rules, publisher logos, non-guitar geometric diagrams.
   - Semantically-anchored rehearsal circles/brackets targeting ``<g class="accid|dynam|note">``
     bboxes (``alpha <= 0.32``, residual contrast ``>= 25%``, ``0`` erased noteheads,
     ``0`` non-GT text leak).
   - Optional multi-column prose + footnotes with exact ``prose_gt_boxes``.
   - Returns ``(svg_out, context_g5_dict)``.
"""
from __future__ import annotations

import copy
import math
import random
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"

ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)

# Allowed M10 non-GT distractor tokens (STRICTLY NEVER bare 1-5 or bowings ⊓ / V; pure ASCII for 0-tofu)
ALLOWED_M10_DISTRACTORS: Tuple[str, ...] = (
    "0",
    "(1)",
    "(2)",
    "(3)",
    "(4)",
    "(5)",
    "p",
    "i",
    "m",
    "a",
    "I",
    "II",
    "III",
    "IV",
    "V.S.",
)
FORBIDDEN_L2_TOKENS = frozenset({"1", "2", "3", "4", "5", "⊓", "V", "v"})

M2_SLUR_PROFILES: Tuple[str, ...] = (
    "henle_flat",
    "peters_arch",
    "breitkopf_asymmetric",
)
M4_VOLTA_STYLES: Tuple[str, ...] = (
    "open_hook",
    "closed_both_hooks",
    "dotted_bracket",
    "slanted_hook",
)

_RE_TRANSLATE = re.compile(
    r"translate\(\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)\s*\)"
)
_RE_HORIZ_LINE = re.compile(
    r"^\s*M\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)"
    r"\s+L\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)\s*$"
)
_RE_HREF_CODEPOINT = re.compile(r"^#([0-9A-Fa-f]{4,5})(?:-|$)")
_RE_NUMS = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_RE_PATH_TOKEN = re.compile(
    r"[MmLlHhVvCcSsQqTtAaZz]|[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?"
)
_RE_SLUR_TWO_CUBICS = re.compile(
    r"^\s*M\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)"
    r"\s*C\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)"
    r"\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)"
    r"\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)"
    r"\s*C\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)"
    r"\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)"
    r"\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)"
)


def _svg_tag(local: str) -> str:
    return f"{{{SVG_NS}}}{local}"


def _get_viewbox(root: ET.Element) -> Tuple[float, float, float, float]:
    """Return ``(vb_x, vb_y, vb_w, vb_h)`` from root or inner ``definition-scale`` SVG."""
    for el in (root, *root.iter()):
        if el.tag.endswith("svg"):
            vb = el.attrib.get("viewBox")
            if vb:
                nums = [float(x) for x in _RE_NUMS.findall(vb)]
                if len(nums) == 4 and nums[2] > 0 and nums[3] > 0:
                    return (nums[0], nums[1], nums[2], nums[3])
    w_s = _RE_NUMS.findall(root.attrib.get("width", "21000"))
    h_s = _RE_NUMS.findall(root.attrib.get("height", "29700"))
    w = float(w_s[0]) * 10.0 if w_s else 21000.0
    h = float(h_s[0]) * 10.0 if h_s else 29700.0
    return (0.0, 0.0, w, h)


def _get_page_margin_offset(root: ET.Element) -> Tuple[float, float]:
    for el in root.iter():
        if el.tag.endswith("g") and "page-margin" in el.attrib.get("class", "").split():
            m = _RE_TRANSLATE.search(el.attrib.get("transform", ""))
            if m:
                return (float(m.group(1)), float(m.group(2)))
    return (0.0, 0.0)


def _find_page_margin_group(root: ET.Element) -> ET.Element:
    for el in root.iter():
        if el.tag.endswith("g") and "page-margin" in el.attrib.get("class", "").split():
            return el
    for el in root.iter():
        if el.tag.endswith("svg") and el is not root:
            return el
    return root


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
                        if abs(y2 - y1) <= 2.5:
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


def _element_bbox(el: ET.Element, staff_sp: float = 180.0) -> Optional[Tuple[float, float, float, float]]:
    """Estimate bounding box ``(x0, y0, x1, y1)`` of an SVG element and its subtree."""
    xs: List[float] = []
    ys: List[float] = []

    def _visit(node: ET.Element, ox: float, oy: float) -> None:
        tx, ty = ox, oy
        tf = node.attrib.get("transform", "")
        if tf:
            m = _RE_TRANSLATE.search(tf)
            if m:
                tx += float(m.group(1))
                ty += float(m.group(2))

        tag = node.tag.split("}")[-1]
        if tag == "use":
            # Glyph extent ~1.1 sp wide, 0.9 sp tall around (tx, ty)
            xs.extend((tx - staff_sp * 0.25, tx + staff_sp * 1.05))
            ys.extend((ty - staff_sp * 0.45, ty + staff_sp * 0.45))
        elif tag == "path":
            d = node.attrib.get("d", "")
            tokens = _RE_PATH_TOKEN.findall(d)
            i = 0
            n = len(tokens)
            cx = cy = 0.0
            cmd = ""
            while i < n:
                tok = tokens[i]
                if len(tok) == 1 and tok.isalpha():
                    cmd = tok
                    i += 1
                    if cmd in ("Z", "z"):
                        continue
                if not cmd or i >= n:
                    break
                try:
                    if cmd in ("M", "L", "T"):
                        x, y = float(tokens[i]), float(tokens[i + 1])
                        i += 2
                        cx, cy = x, y
                        xs.append(tx + cx)
                        ys.append(ty + cy)
                        if cmd == "M":
                            cmd = "L"
                    elif cmd in ("m", "l", "t"):
                        x, y = float(tokens[i]), float(tokens[i + 1])
                        i += 2
                        cx += x
                        cy += y
                        xs.append(tx + cx)
                        ys.append(ty + cy)
                        if cmd == "m":
                            cmd = "l"
                    elif cmd == "H":
                        cx = float(tokens[i])
                        i += 1
                        xs.append(tx + cx)
                        ys.append(ty + cy)
                    elif cmd == "h":
                        cx += float(tokens[i])
                        i += 1
                        xs.append(tx + cx)
                        ys.append(ty + cy)
                    elif cmd == "V":
                        cy = float(tokens[i])
                        i += 1
                        xs.append(tx + cx)
                        ys.append(ty + cy)
                    elif cmd == "v":
                        cy += float(tokens[i])
                        i += 1
                        xs.append(tx + cx)
                        ys.append(ty + cy)
                    elif cmd == "C":
                        vals = [float(tokens[i + k]) for k in range(6)]
                        i += 6
                        xs.extend((tx + vals[0], tx + vals[2], tx + vals[4]))
                        ys.extend((ty + vals[1], ty + vals[3], ty + vals[5]))
                        cx, cy = vals[4], vals[5]
                    elif cmd == "c":
                        vals = [float(tokens[i + k]) for k in range(6)]
                        i += 6
                        xs.extend((tx + cx + vals[0], tx + cx + vals[2], tx + cx + vals[4]))
                        ys.extend((ty + cy + vals[1], ty + cy + vals[3], ty + cy + vals[5]))
                        cx += vals[4]
                        cy += vals[5]
                    elif cmd in ("S", "Q"):
                        vals = [float(tokens[i + k]) for k in range(4)]
                        i += 4
                        xs.extend((tx + vals[0], tx + vals[2]))
                        ys.extend((ty + vals[1], ty + vals[3]))
                        cx, cy = vals[2], vals[3]
                    elif cmd in ("s", "q"):
                        vals = [float(tokens[i + k]) for k in range(4)]
                        i += 4
                        xs.extend((tx + cx + vals[0], tx + cx + vals[2]))
                        ys.extend((ty + cy + vals[1], ty + cy + vals[3]))
                        cx += vals[2]
                        cy += vals[3]
                    elif cmd in ("A", "a"):
                        x, y = float(tokens[i + 5]), float(tokens[i + 6])
                        i += 7
                        if cmd == "a":
                            cx += x
                            cy += y
                        else:
                            cx, cy = x, y
                        xs.append(tx + cx)
                        ys.append(ty + cy)
                    else:
                        i += 1
                except (IndexError, ValueError):
                    break
        elif tag in ("polygon", "polyline"):
            nums = [float(v) for v in _RE_NUMS.findall(node.attrib.get("points", ""))]
            for k in range(0, len(nums) - 1, 2):
                xs.append(tx + nums[k])
                ys.append(ty + nums[k + 1])
        elif tag == "rect":
            try:
                rx = float(node.attrib.get("x", "0"))
                ry = float(node.attrib.get("y", "0"))
                rw = float(node.attrib.get("width", "0"))
                rh = float(node.attrib.get("height", "0"))
                xs.extend((tx + rx, tx + rx + rw))
                ys.extend((ty + ry, ty + ry + rh))
            except ValueError:
                pass
        elif tag == "line":
            try:
                xs.extend((tx + float(node.attrib.get("x1", "0")), tx + float(node.attrib.get("x2", "0"))))
                ys.extend((ty + float(node.attrib.get("y1", "0")), ty + float(node.attrib.get("y2", "0"))))
            except ValueError:
                pass
        elif tag in ("text", "tspan"):
            if "x" in node.attrib and "y" in node.attrib:
                try:
                    x0 = float(node.attrib["x"])
                    y0 = float(node.attrib["y"])
                    txt = "".join(node.itertext()).strip()
                    w_est = max(staff_sp * 0.8, len(txt) * staff_sp * 0.55)
                    xs.extend((tx + x0, tx + x0 + w_est))
                    ys.extend((ty + y0 - staff_sp * 0.9, ty + y0 + staff_sp * 0.2))
                except ValueError:
                    pass

        for ch in node:
            _visit(ch, tx, ty)

    _visit(el, 0.0, 0.0)
    if not xs or not ys:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def _bbox_overlap_frac(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    """Return fraction of ``box_a`` area covered by ``box_b``."""
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    if area_a <= 1e-6:
        return 0.0
    ix0 = max(box_a[0], box_b[0])
    iy0 = max(box_a[1], box_b[1])
    ix1 = min(box_a[2], box_b[2])
    iy1 = min(box_a[3], box_b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return ((ix1 - ix0) * (iy1 - iy0)) / area_a


def _shift_element_xy(el: ET.Element, dx: float, dy: float) -> None:
    """Apply a ``(dx, dy)`` translation to an SVG element cleanly via ``transform``."""
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return
    tf = el.attrib.get("transform", "").strip()
    if tf and _RE_TRANSLATE.search(tf):
        def _add_tr(m: re.Match[str]) -> str:
            nx = float(m.group(1)) + dx
            ny = float(m.group(2)) + dy
            return f"translate({nx:.1f}, {ny:.1f})"
        el.attrib["transform"] = _RE_TRANSLATE.sub(_add_tr, tf, count=1)
    elif tf:
        el.attrib["transform"] = f"translate({dx:.1f}, {dy:.1f}) {tf}"
    else:
        el.attrib["transform"] = f"translate({dx:.1f}, {dy:.1f})"


# ---------------------------------------------------------------------------
# 1. G2: Spatial Rhythm Warp with [P0-Renderer CI] Guard & prose_gt_boxes Co-Transform
# ---------------------------------------------------------------------------

def _warp_svg_path_x(d: str, warp_fn: Callable[[float], float]) -> str:
    """Warp all X coordinates in an SVG path ``d`` string using monotonic ``warp_fn``."""
    tokens = _RE_PATH_TOKEN.findall(d)
    if not tokens:
        return d

    out: List[str] = []
    i = 0
    n = len(tokens)
    cx = cy = 0.0
    sx = sy = 0.0
    cmd = ""

    def _f() -> float:
        nonlocal i
        v = float(tokens[i])
        i += 1
        return v

    while i < n:
        tok = tokens[i]
        if len(tok) == 1 and tok.isalpha():
            cmd = tok
            i += 1
            if cmd in ("Z", "z"):
                out.append("Z")
                cx, cy = sx, sy
                continue
        if not cmd or i >= n:
            break

        try:
            if cmd in ("M", "m"):
                x, y = _f(), _f()
                if cmd == "m":
                    x += cx
                    y += cy
                cx, cy = x, y
                sx, sy = x, y
                out.append(f"M{warp_fn(cx):.1f} {cy:.1f}")
                cmd = "L" if cmd == "M" else "l"
            elif cmd in ("L", "l"):
                x, y = _f(), _f()
                if cmd == "l":
                    x += cx
                    y += cy
                cx, cy = x, y
                out.append(f"L{warp_fn(cx):.1f} {cy:.1f}")
            elif cmd in ("H", "h"):
                x = _f()
                cx = cx + x if cmd == "h" else x
                out.append(f"L{warp_fn(cx):.1f} {cy:.1f}")
            elif cmd in ("V", "v"):
                y = _f()
                cy = cy + y if cmd == "v" else y
                out.append(f"L{warp_fn(cx):.1f} {cy:.1f}")
            elif cmd in ("C", "c"):
                x1, y1, x2, y2, x, y = _f(), _f(), _f(), _f(), _f(), _f()
                if cmd == "c":
                    x1 += cx; y1 += cy
                    x2 += cx; y2 += cy
                    x += cx; y += cy
                cx, cy = x, y
                out.append(
                    f"C{warp_fn(x1):.1f} {y1:.1f} {warp_fn(x2):.1f} {y2:.1f} {warp_fn(x):.1f} {y:.1f}"
                )
            elif cmd in ("S", "s"):
                x2, y2, x, y = _f(), _f(), _f(), _f()
                if cmd == "s":
                    x2 += cx; y2 += cy
                    x += cx; y += cy
                cx, cy = x, y
                out.append(f"S{warp_fn(x2):.1f} {y2:.1f} {warp_fn(x):.1f} {y:.1f}")
            elif cmd in ("Q", "q"):
                x1, y1, x, y = _f(), _f(), _f(), _f()
                if cmd == "q":
                    x1 += cx; y1 += cy
                    x += cx; y += cy
                cx, cy = x, y
                out.append(f"Q{warp_fn(x1):.1f} {y1:.1f} {warp_fn(x):.1f} {y:.1f}")
            elif cmd in ("T", "t"):
                x, y = _f(), _f()
                if cmd == "t":
                    x += cx; y += cy
                cx, cy = x, y
                out.append(f"T{warp_fn(x):.1f} {y:.1f}")
            elif cmd in ("A", "a"):
                rx, ry, rot, la, sw, x, y = _f(), _f(), _f(), _f(), _f(), _f(), _f()
                if cmd == "a":
                    x += cx; y += cy
                # Scale rx approximately by local derivative
                eps = 1.0
                deriv = abs(warp_fn(cx + eps) - warp_fn(cx)) / eps
                cx, cy = x, y
                out.append(
                    f"A{rx * max(0.3, deriv):.1f} {ry:.1f} {rot:.1f} {int(la)} {int(sw)} {warp_fn(x):.1f} {y:.1f}"
                )
            else:
                i += 1
        except (IndexError, ValueError):
            return d
    return " ".join(out)


def _warp_subtree_x(el: ET.Element, warp_fn: Callable[[float], float]) -> None:
    """Apply horizontal warp ``warp_fn(x)`` to all drawable elements in subtree."""
    for node in el.iter():
        tag = node.tag.split("}")[-1]
        if tag == "use":
            tf = node.attrib.get("transform", "")
            if tf and _RE_TRANSLATE.search(tf):
                def _repl(m: re.Match[str]) -> str:
                    nx = warp_fn(float(m.group(1)))
                    return f"translate({nx:.1f}, {float(m.group(2)):.1f})"
                node.attrib["transform"] = _RE_TRANSLATE.sub(_repl, tf, count=1)
        elif tag == "path":
            d = node.attrib.get("d", "")
            if d:
                node.attrib["d"] = _warp_svg_path_x(d, warp_fn)
        elif tag in ("polygon", "polyline"):
            pts_str = node.attrib.get("points", "")
            nums = [float(v) for v in _RE_NUMS.findall(pts_str)]
            if len(nums) >= 2:
                warped_pts = [
                    f"{warp_fn(nums[k]):.1f},{nums[k + 1]:.1f}"
                    for k in range(0, len(nums) - 1, 2)
                ]
                node.attrib["points"] = " ".join(warped_pts)
        elif tag == "line":
            for attr in ("x1", "x2"):
                if attr in node.attrib:
                    try:
                        node.attrib[attr] = f"{warp_fn(float(node.attrib[attr])):.1f}"
                    except ValueError:
                        pass
        elif tag == "rect":
            if "x" in node.attrib and "width" in node.attrib:
                try:
                    x0 = float(node.attrib["x"])
                    w = float(node.attrib["width"])
                    nx0 = warp_fn(x0)
                    nx1 = warp_fn(x0 + w)
                    node.attrib["x"] = f"{nx0:.1f}"
                    node.attrib["width"] = f"{max(1.0, nx1 - nx0):.1f}"
                except ValueError:
                    pass
        elif tag in ("text", "tspan"):
            if "x" in node.attrib:
                try:
                    node.attrib["x"] = f"{warp_fn(float(node.attrib['x'])):.1f}"
                except ValueError:
                    pass
        elif tag in ("circle", "ellipse"):
            if "cx" in node.attrib:
                try:
                    node.attrib["cx"] = f"{warp_fn(float(node.attrib['cx'])):.1f}"
                except ValueError:
                    pass


def _build_piecewise_linear_warp(
    src_knots: Sequence[float],
    dst_knots: Sequence[float],
    alpha: float = 1.0,
) -> Callable[[float], float]:
    """Build strictly monotonic piecewise-linear horizontal warp blended by ``alpha``."""
    sx = list(src_knots)
    dx = [s + alpha * (d - s) for s, d in zip(src_knots, dst_knots)]

    def _warp(x: float) -> float:
        if x <= sx[0]:
            return dx[0] + (x - sx[0])
        if x >= sx[-1]:
            return dx[-1] + (x - sx[-1])
        lo, hi = 0, len(sx) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if sx[mid] <= x:
                lo = mid
            else:
                hi = mid
        span = sx[hi] - sx[lo]
        if span <= 1e-6:
            return dx[lo]
        t = (x - sx[lo]) / span
        return dx[lo] + t * (dx[hi] - dx[lo])

    return _warp


def _extract_system_onsets(sys_el: ET.Element, staff_sp: float) -> List[float]:
    """Return sorted distinct notehead onset X positions inside a system."""
    raw_xs: List[float] = []
    for el in sys_el.iter():
        if el.tag.endswith("g") and "notehead" in el.attrib.get("class", "").split():
            for ch in el:
                if ch.tag.endswith("use"):
                    m = _RE_TRANSLATE.search(ch.attrib.get("transform", ""))
                    if m:
                        raw_xs.append(float(m.group(1)))
    if not raw_xs:
        return []
    raw_xs.sort()
    # Cluster chord notes sharing the same onset (within 0.25 sp)
    clustered: List[float] = [raw_xs[0]]
    tol = staff_sp * 0.25
    for x in raw_xs[1:]:
        if x - clustered[-1] > tol:
            clustered.append(x)
    return clustered


def _extract_measure_spans(sys_el: ET.Element, staff_sp: float) -> List[Tuple[float, float]]:
    """Return sorted ``(x_start, x_end)`` spans for measures in a system."""
    spans: List[Tuple[float, float]] = []
    for ch in sys_el:
        if ch.tag.endswith("g") and "measure" in ch.attrib.get("class", "").split():
            bb = _element_bbox(ch, staff_sp)
            if bb is not None and bb[2] - bb[0] > staff_sp:
                spans.append((bb[0], bb[2]))
    spans.sort(key=lambda t: t[0])
    return spans


def _eval_onset_guard(
    onsets: Sequence[float],
    warp_fn: Callable[[float], float],
    staff_sp: float,
) -> Tuple[float, int]:
    """Return ``(min_onset_gap_sp, onset_inversions)`` after applying ``warp_fn``."""
    if len(onsets) < 2:
        return (99.0, 0)
    warped = [warp_fn(x) for x in onsets]
    inversions = 0
    min_gap = float("inf")
    for i in range(len(warped) - 1):
        diff = warped[i + 1] - warped[i]
        if diff <= 0.0:
            inversions += 1
        gap_sp = diff / max(staff_sp, 1.0)
        if gap_sp < min_gap:
            min_gap = gap_sp
    return (min_gap, inversions)


def _compute_cv(vals: Sequence[float]) -> float:
    if len(vals) < 2:
        return 0.0
    mean = sum(vals) / len(vals)
    if mean <= 1e-6:
        return 0.0
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    return math.sqrt(var) / mean


def _cotransform_prose_boxes(
    prose_gt_boxes: Optional[Sequence[Dict[str, Any]]],
    system_warps: Sequence[Tuple[float, float, Callable[[float], float]]],
    fallback_warp: Optional[Callable[[float], float]],
    vb: Tuple[float, float, float, float],
    margin_offset: Tuple[float, float],
) -> Optional[List[Dict[str, Any]]]:
    """Co-transform ``prose_gt_boxes`` exactly through the system horizontal warp."""
    if prose_gt_boxes is None:
        return None
    vb_x, vb_y, vb_w, vb_h = vb
    mx, my = margin_offset

    def _pick_warp(y_svg: float) -> Optional[Callable[[float], float]]:
        for y0, y1, wf in system_warps:
            if y0 - 400.0 <= y_svg <= y1 + 400.0:
                return wf
        return fallback_warp

    out_boxes: List[Dict[str, Any]] = []
    for raw in prose_gt_boxes:
        box = copy.deepcopy(raw)
        # Support x0/y0/x1/y1 or bbox/bbox_norm/bbox_px
        key_list: Optional[str] = None
        if all(k in box for k in ("x0", "y0", "x1", "y1")):
            x0, y0, x1, y1 = float(box["x0"]), float(box["y0"]), float(box["x1"]), float(box["y1"])
        else:
            for k in ("bbox_norm", "bbox", "bbox_px"):
                if k in box and isinstance(box[k], (list, tuple)) and len(box[k]) == 4:
                    key_list = k
                    x0, y0, x1, y1 = [float(v) for v in box[k]]
                    break
            else:
                out_boxes.append(box)
                continue

        is_norm = (key_list == "bbox_norm") or (
            0.0 <= x0 <= 1.0 and 0.0 <= x1 <= 1.0 and 0.0 <= y0 <= 1.0 and 0.0 <= y1 <= 1.0 and x1 <= 1.0
        )
        if is_norm:
            sx0 = vb_x + x0 * vb_w - mx
            sx1 = vb_x + x1 * vb_w - mx
            sy_mid = vb_y + 0.5 * (y0 + y1) * vb_h - my
        else:
            sx0, sx1 = x0 - mx, x1 - mx
            sy_mid = 0.5 * (y0 + y1) - my

        wf = _pick_warp(sy_mid)
        if wf is not None:
            wx0 = wf(sx0) + mx
            wx1 = wf(sx1) + mx
            if wx1 <= wx0:
                wx1 = wx0 + max(1.0, abs(sx1 - sx0))
            if is_norm:
                nx0 = max(0.0, min(1.0, (wx0 - vb_x) / max(vb_w, 1.0)))
                nx1 = max(nx0 + 1e-4, min(1.0, (wx1 - vb_x) / max(vb_w, 1.0)))
            else:
                nx0, nx1 = wx0, wx1

            if key_list is not None:
                box[key_list] = [round(nx0, 6), round(y0, 6), round(nx1, 6), round(y1, 6)]
            else:
                box["x0"] = round(nx0, 6)
                box["x1"] = round(nx1, 6)
        out_boxes.append(box)
    return out_boxes


def perturb_spatial_rhythm_svg(
    svg_str: str,
    rng: random.Random,
    prose_gt_boxes: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    force_regime: Optional[str] = None,
    min_onset_gap_floor_sp: float = 0.90,
    max_warp_amplitude: float = 0.35,
) -> Tuple[str, Dict[str, Any]]:
    """Apply G2 piecewise monotonic horizontal rhythm warp with ``[P0]`` onset guard.

    ``max_warp_amplitude`` is strictly capped at ``<= 0.35`` for realistic engraving
    spacing (prevents figured-bass collisions and over-squeezed beams while still
    achieving ``bar_w_cv >= 0.15`` and ``min_onset_gap_sp >= 0.90``).

    Returns ``(svg_out, spatial_v6_dict)``.
    """
    root = ET.fromstring(svg_str)
    staff_sp = _estimate_staff_space(root)
    vb = _get_viewbox(root)
    margin_off = _get_page_margin_offset(root)
    alpha_cap = max(0.0, min(0.35, float(max_warp_amplitude)))

    regimes = ("cramped", "stretched", "pre_barline_cramp", "mixed_cv")
    regime = force_regime if force_regime in regimes else rng.choice(regimes)

    systems = [
        el for el in root.iter()
        if el.tag.endswith("g") and "system" in el.attrib.get("class", "").split()
    ]

    all_warped_bar_widths: List[float] = []
    worst_min_gap_sp = 99.0
    total_inversions = 0
    any_clamped = False
    used_alphas: List[float] = []
    system_warps: List[Tuple[float, float, Callable[[float], float]]] = []
    n_measures_warped = 0

    for sys_el in systems:
        sys_bb = _element_bbox(sys_el, staff_sp)
        spans = _extract_measure_spans(sys_el, staff_sp)
        onsets = _extract_system_onsets(sys_el, staff_sp)

        if not spans:
            continue

        # Build monotonic knot sequence from measure boundaries + intra-measure pre-barline knots
        n_m = len(spans)
        # Generate measure width scale factors so blended warp (alpha <= 0.35) achieves
        # realistic engraving variation (bar_w_cv >= 0.15) without colliding glyphs
        if n_m >= 2:
            raw_factors: List[float] = []
            for idx in range(n_m):
                if regime == "cramped":
                    f = rng.uniform(0.54, 0.64) if (idx % 2 == 0) else rng.uniform(1.36, 1.50)
                elif regime == "stretched":
                    f = rng.uniform(1.36, 1.52) if (idx % 2 == 0) else rng.uniform(0.54, 0.64)
                else:
                    f = rng.uniform(0.54, 0.64) if (idx % 2 == 0) else rng.uniform(1.36, 1.50)
                raw_factors.append(f)
            # Ensure strong enough raw factor spread so alpha <= 0.35 still yields bar_w_cv >= 0.15
            if _compute_cv(raw_factors) < 0.44:
                raw_factors = [0.55 if (i % 2 == 0) else 1.45 for i in range(n_m)]
        else:
            raw_factors = [rng.uniform(0.74, 0.88) if regime == "cramped" else rng.uniform(1.12, 1.28)]

        # Normalize total width so system stays inside page width
        orig_widths = [max(1.0, x1 - x0) for x0, x1 in spans]
        orig_total = sum(orig_widths)
        scaled_widths = [w * f for w, f in zip(orig_widths, raw_factors)]
        target_total = orig_total * (
            rng.uniform(0.86, 0.96) if regime == "cramped"
            else (rng.uniform(1.02, 1.08) if regime == "stretched" else 1.0)
        )
        norm_ratio = target_total / max(sum(scaled_widths), 1.0)
        new_widths = [w * norm_ratio for w in scaled_widths]

        src_knots: List[float] = [spans[0][0]]
        dst_knots: List[float] = [spans[0][0]]
        cur_dst = spans[0][0]
        for (mx0, mx1), nw in zip(spans, new_widths):
            if mx0 > src_knots[-1] + 1.0:
                gap = mx0 - src_knots[-1]
                src_knots.append(mx0)
                cur_dst += gap
                dst_knots.append(cur_dst)
            mw = mx1 - mx0
            # Pre-barline cramping: add intra-measure knot at 70% of measure
            # mapping to 78-84% of destination measure so final 30% is cramped near barline
            if regime in ("pre_barline_cramp", "cramped", "mixed_cv") and mw > staff_sp * 2.5:
                sub_s = mx0 + mw * 0.70
                sub_d = cur_dst + nw * rng.uniform(0.76, 0.83)
                src_knots.append(sub_s)
                dst_knots.append(sub_d)
            cur_dst += nw
            src_knots.append(mx1)
            dst_knots.append(cur_dst)

        # [P0-Renderer CI] guard: verify min_onset_gap_sp >= 0.90 and onset_inversions == 0
        # Binary-search alpha in [0.0, alpha_cap] (strictly <= 0.35) if capped warp violates guard
        orig_min_gap, _ = _eval_onset_guard(onsets, lambda x: x, staff_sp)
        effective_floor = min(min_onset_gap_floor_sp, orig_min_gap) if orig_min_gap < min_onset_gap_floor_sp else min_onset_gap_floor_sp

        wf_full = _build_piecewise_linear_warp(src_knots, dst_knots, alpha=alpha_cap)
        gap_full, inv_full = _eval_onset_guard(onsets, wf_full, staff_sp)

        if inv_full == 0 and gap_full >= effective_floor:
            alpha = alpha_cap
            wf = wf_full
            min_gap_sp, inv = gap_full, inv_full
        else:
            any_clamped = True
            lo_a, hi_a = 0.0, alpha_cap
            best_a = 0.0
            for _ in range(14):
                mid_a = 0.5 * (lo_a + hi_a)
                wf_try = _build_piecewise_linear_warp(src_knots, dst_knots, alpha=mid_a)
                g_try, i_try = _eval_onset_guard(onsets, wf_try, staff_sp)
                if i_try == 0 and g_try >= effective_floor:
                    best_a = mid_a
                    lo_a = mid_a
                else:
                    hi_a = mid_a
            alpha = best_a
            wf = _build_piecewise_linear_warp(src_knots, dst_knots, alpha=alpha)
            min_gap_sp, inv = _eval_onset_guard(onsets, wf, staff_sp)

        _warp_subtree_x(sys_el, wf)
        used_alphas.append(alpha)
        n_measures_warped += n_m
        for mx0, mx1 in spans:
            all_warped_bar_widths.append(max(1.0, wf(mx1) - wf(mx0)))

        if onsets and len(onsets) >= 2:
            worst_min_gap_sp = min(worst_min_gap_sp, min_gap_sp)
        total_inversions += inv

        if sys_bb is not None:
            system_warps.append((sys_bb[1], sys_bb[3], wf))

    fallback_warp = system_warps[0][2] if system_warps else None
    new_prose_boxes = _cotransform_prose_boxes(
        prose_gt_boxes,
        system_warps,
        fallback_warp,
        vb,
        margin_off,
    )

    bar_w_cv = _compute_cv(all_warped_bar_widths)
    mean_alpha = sum(used_alphas) / len(used_alphas) if used_alphas else 0.0
    out_svg = ET.tostring(root, encoding="unicode")
    spatial_v6: Dict[str, Any] = {
        "min_onset_gap_sp": round(worst_min_gap_sp if worst_min_gap_sp < 90.0 else 9.99, 4),
        "onset_inversions": int(total_inversions),
        "max_core_occlusion_frac": 0.0,
        "bar_w_cv": round(bar_w_cv, 4),
        "regime": regime,
        "warp_amplitude": round(mean_alpha, 4),
        "warp_clamped": any_clamped,
        "n_systems_warped": len(system_warps),
        "n_measures_warped": n_measures_warped,
        "prose_gt_boxes": new_prose_boxes,
    }
    return out_svg, spatial_v6


# ---------------------------------------------------------------------------
# 2. G3: Collision Topology Perturbation with [P0] max_core_occlusion_frac <= 0.35
# ---------------------------------------------------------------------------

def _collect_notehead_core_bboxes(
    root: ET.Element,
    staff_sp: float,
) -> List[Tuple[float, float, float, float]]:
    cores: List[Tuple[float, float, float, float]] = []
    for el in root.iter():
        if el.tag.endswith("g") and "notehead" in el.attrib.get("class", "").split():
            for ch in el:
                if ch.tag.endswith("use"):
                    m = _RE_TRANSLATE.search(ch.attrib.get("transform", ""))
                    if m:
                        cx, cy = float(m.group(1)) + staff_sp * 0.45, float(m.group(2))
                        cores.append((
                            cx - staff_sp * 0.50,
                            cy - staff_sp * 0.42,
                            cx + staff_sp * 0.50,
                            cy + staff_sp * 0.42,
                        ))
    return cores


def _max_occlusion_against_cores(
    shifted_box: Tuple[float, float, float, float],
    cores: Sequence[Tuple[float, float, float, float]],
) -> float:
    mx = 0.0
    for c in cores:
        ov = _bbox_overlap_frac(c, shifted_box)
        if ov > mx:
            mx = ov
    return mx


def perturb_collision_topology_svg(
    svg_str: str,
    rng: random.Random,
    *,
    max_occlusion_limit: float = 0.35,
    force_crowd_frac: Optional[float] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Apply G3 controlled 20-30% crowded/touching shifts with ``[P0]`` core-occlusion guard.

    Returns ``(svg_out, collision_dict)``.
    """
    root = ET.fromstring(svg_str)
    staff_sp = _estimate_staff_space(root)
    cores = _collect_notehead_core_bboxes(root, staff_sp)

    crowd_frac = (
        float(force_crowd_frac)
        if force_crowd_frac is not None
        else round(rng.uniform(0.20, 0.30), 3)
    )

    # Collect target reference bboxes
    stem_boxes: List[Tuple[float, float, float, float]] = []
    ledger_boxes: List[Tuple[float, float, float, float]] = []
    beam_boxes: List[Tuple[float, float, float, float]] = []
    barline_xs: List[float] = []

    for el in root.iter():
        if not el.tag.endswith("g"):
            continue
        cls = el.attrib.get("class", "").split()
        if "stem" in cls:
            bb = _element_bbox(el, staff_sp)
            if bb:
                stem_boxes.append(bb)
        elif "ledgerLines" in cls:
            bb = _element_bbox(el, staff_sp)
            if bb:
                ledger_boxes.append(bb)
        elif "beam" in cls:
            bb = _element_bbox(el, staff_sp)
            if bb:
                beam_boxes.append(bb)
        elif "barLine" in cls:
            bb = _element_bbox(el, staff_sp)
            if bb:
                barline_xs.append(0.5 * (bb[0] + bb[2]))

    n_slur_stem = 0
    n_dynam_ledger = 0
    n_lyric_beam = 0
    n_accid_barline = 0
    n_clamped = 0
    worst_occ = 0.0

    def _safe_shift(el: ET.Element, dx: float, dy: float) -> Tuple[bool, float]:
        nonlocal n_clamped, worst_occ
        bb = _element_bbox(el, staff_sp)
        if bb is None:
            return False, 0.0

        # Scale shift down if any notehead core occlusion exceeds max_occlusion_limit (0.35)
        scale = 1.0
        for _ in range(10):
            cand = (bb[0] + dx * scale, bb[1] + dy * scale, bb[2] + dx * scale, bb[3] + dy * scale)
            occ = _max_occlusion_against_cores(cand, cores)
            if occ <= max_occlusion_limit:
                if scale < 1.0:
                    n_clamped += 1
                if scale > 0.05:
                    _shift_element_xy(el, dx * scale, dy * scale)
                    worst_occ = max(worst_occ, occ)
                    return True, occ
                return False, 0.0
            scale *= 0.5
        n_clamped += 1
        return False, 0.0

    for el in root.iter():
        if not el.tag.endswith("g"):
            continue
        cls = el.attrib.get("class", "").split()

        if "slur" in cls and rng.random() < crowd_frac:
            # Slur piercing nearby stem
            bb = _element_bbox(el, staff_sp)
            if bb is not None:
                dy = rng.choice((-1.0, 1.0)) * staff_sp * rng.uniform(0.28, 0.60)
                if stem_boxes:
                    # Shift toward nearest stem vertical center
                    best_st = min(stem_boxes, key=lambda s: abs(0.5 * (s[0] + s[2]) - 0.5 * (bb[0] + bb[2])))
                    st_cy = 0.5 * (best_st[1] + best_st[3])
                    sl_cy = 0.5 * (bb[1] + bb[3])
                    dy = max(-staff_sp * 0.65, min(staff_sp * 0.65, (st_cy - sl_cy) * 0.45))
                ok, _ = _safe_shift(el, 0.0, dy)
                if ok:
                    n_slur_stem += 1

        elif "dynam" in cls and rng.random() < crowd_frac:
            # Dynamic grazing ledger lines / staff bottom
            bb = _element_bbox(el, staff_sp)
            if bb is not None:
                dy = -staff_sp * rng.uniform(0.20, 0.55)
                if ledger_boxes:
                    best_ld = min(ledger_boxes, key=lambda l: abs(0.5 * (l[0] + l[2]) - 0.5 * (bb[0] + bb[2])))
                    ld_cy = 0.5 * (best_ld[1] + best_ld[3])
                    dy_cy = 0.5 * (bb[1] + bb[3])
                    dy = max(-staff_sp * 0.70, min(staff_sp * 0.70, (ld_cy - dy_cy) * 0.50))
                ok, _ = _safe_shift(el, 0.0, dy)
                if ok:
                    n_dynam_ledger += 1

        elif ("verse" in cls or "syl" in cls) and rng.random() < crowd_frac:
            # Lyrics kissing beams / staff bottom
            bb = _element_bbox(el, staff_sp)
            if bb is not None:
                dy = -staff_sp * rng.uniform(0.22, 0.55)
                if beam_boxes:
                    best_bm = min(beam_boxes, key=lambda b: abs(0.5 * (b[0] + b[2]) - 0.5 * (bb[0] + bb[2])))
                    bm_cy = 0.5 * (best_bm[1] + best_bm[3])
                    sy_cy = 0.5 * (bb[1] + bb[3])
                    dy = max(-staff_sp * 0.75, min(staff_sp * 0.75, (bm_cy - sy_cy) * 0.45))
                ok, _ = _safe_shift(el, 0.0, dy)
                if ok:
                    n_lyric_beam += 1

        elif "accid" in cls and rng.random() < crowd_frac:
            # Accidental grazing preceding barline
            bb = _element_bbox(el, staff_sp)
            if bb is not None:
                dx = -staff_sp * rng.uniform(0.12, 0.34)
                if barline_xs:
                    prev_bars = [bx for bx in barline_xs if bx < bb[0]]
                    if prev_bars:
                        dist = bb[0] - max(prev_bars)
                        dx = -min(dist * 0.65, staff_sp * 0.35)
                ok, _ = _safe_shift(el, dx, 0.0)
                if ok:
                    n_accid_barline += 1

    out_svg = ET.tostring(root, encoding="unicode")
    return out_svg, {
        "max_core_occlusion_frac": round(min(max_occlusion_limit, worst_occ), 4),
        "target_crowd_frac": crowd_frac,
        "n_slur_stem_pierce": n_slur_stem,
        "n_dynam_ledger_graze": n_dynam_ledger,
        "n_lyric_beam_kiss": n_lyric_beam,
        "n_accid_barline_graze": n_accid_barline,
        "n_clamped_by_guard": n_clamped,
    }


# ---------------------------------------------------------------------------
# 3. M2-M10: L3 & Notation Micro-Perturbations (incl. perturb_l3_svg for M8)
# ---------------------------------------------------------------------------

def _apply_jazz_shorthand(text: str) -> str:
    """Convert standard chord-symbol text to jazz shorthand (Δ / ø / -7 / + / °)."""
    s = text.strip()
    if not s:
        return s
    replacements = (
        ("maj7", "Δ"),
        ("Maj7", "Δ"),
        ("M7", "Δ"),
        ("m7b5", "ø"),
        ("min7b5", "ø"),
        ("half-dim", "ø"),
        ("m7", "-7"),
        ("min7", "-7"),
        ("aug", "+"),
        ("dim7", "°7"),
        ("dim", "°"),
    )
    for src, dst in replacements:
        if src in s:
            return s.replace(src, dst)
    # Append shorthand suffix to bare triad root if none matched
    if len(s) <= 3 and s[0] in "ABCDEFG":
        return s + "Δ"
    return s


def perturb_l3_svg(
    root: ET.Element,
    rng: random.Random,
    staff_sp: float,
    *,
    force_jazz_prob: Optional[float] = None,
) -> Dict[str, Any]:
    """M8 L3 perturbation: odd/even italic lyrics, ``<harm>`` jazz shorthand (>= 30%), ``<fb>`` above-staff."""
    italic_parity = rng.choice((0, 1))  # 0 = even verses italic, 1 = odd verses italic
    jazz_prob = float(force_jazz_prob) if force_jazz_prob is not None else max(0.35, rng.uniform(0.35, 0.70))
    fb_above = rng.random() < 0.50

    n_verses_italic = 0
    n_harm_jazz = 0
    n_fb_moved = 0

    # Track parent staff top Y for <fb> above-staff repositioning
    parent_map = {ch: par for par in root.iter() for ch in par}

    verse_idx = 0
    for el in root.iter():
        if not el.tag.endswith("g"):
            continue
        cls = el.attrib.get("class", "").split()

        if "verse" in cls:
            verse_idx += 1
            if (verse_idx % 2) == italic_parity:
                for sub in el.iter():
                    if sub.tag.endswith("text") or sub.tag.endswith("tspan"):
                        sub.attrib["font-style"] = "italic"
                        n_verses_italic += 1
        elif "harm" in cls:
            if rng.random() < jazz_prob:
                changed = False
                for sub in el.iter():
                    if (sub.tag.endswith("text") or sub.tag.endswith("tspan")) and sub.text:
                        new_t = _apply_jazz_shorthand(sub.text)
                        if new_t != sub.text:
                            sub.text = new_t
                            changed = True
                if changed:
                    n_harm_jazz += 1
        elif ("fb" in cls or "fig" in cls) and fb_above:
            bb = _element_bbox(el, staff_sp)
            if bb is not None:
                # Find enclosing measure/staff top Y
                cur = el
                top_y: Optional[float] = None
                for _ in range(6):
                    par = parent_map.get(cur)
                    if par is None:
                        break
                    if "measure" in par.attrib.get("class", "").split() or "staff" in par.attrib.get("class", "").split():
                        st_ys: List[float] = []
                        for p in par.iter():
                            if p.tag.endswith("path"):
                                m = _RE_HORIZ_LINE.match(p.attrib.get("d", ""))
                                if m:
                                    st_ys.append(float(m.group(2)))
                        if st_ys:
                            top_y = min(st_ys)
                            break
                    cur = par
                if top_y is not None and bb[1] > top_y:
                    dy = (top_y - staff_sp * 1.4) - bb[3]
                    _shift_element_xy(el, 0.0, dy)
                    n_fb_moved += 1

    return {
        "m8_lyric_italic_parity": "even" if italic_parity == 0 else "odd",
        "m8_verses_italic": n_verses_italic,
        "m8_harm_jazz_prob": round(jazz_prob, 3),
        "m8_harm_jazz_count": n_harm_jazz,
        "m8_fb_above_staff": fb_above,
        "m8_fb_moved": n_fb_moved,
    }


def _inject_visual_ossia(
    root: ET.Element,
    rng: random.Random,
    staff_sp: float,
) -> bool:
    """Inject a floating visual-only 1-3 bar inset Ossia (0.58-0.78x) in safe whitespace."""
    pm = _find_page_margin_group(root)
    vb_x, vb_y, vb_w, vb_h = _get_viewbox(root)
    scale = round(rng.uniform(0.58, 0.78), 3)
    n_bars = rng.randint(1, 3)

    # Place in collision-free whitespace (either well above first staff or well below last staff)
    ossia_w = staff_sp * 6.5 * n_bars
    ossia_h = 4.0 * staff_sp * scale
    ox = max(vb_x + staff_sp * 2.0, vb_w * 0.52)
    staff_ys: List[float] = []
    for st in root.iter():
        if (st.tag == "g" or st.tag.endswith("}g")) and "staff" in (st.attrib.get("class") or "").split():
            sb = _element_bbox(st, staff_sp)
            if sb is not None:
                staff_ys.extend([sb[1], sb[3]])
    oy: Optional[float] = None
    if staff_ys:
        top_y = min(staff_ys)
        bot_y = max(staff_ys)
        # Prefer bottom whitespace below last staff if roomy, else top whitespace above first staff
        if (vb_y + vb_h) - (bot_y + staff_sp * 3.5 + ossia_h) >= staff_sp * 1.5:
            oy = bot_y + staff_sp * 3.5
        elif top_y - (vb_y + staff_sp * 2.0 + ossia_h) >= staff_sp * 1.5:
            oy = vb_y + staff_sp * 1.5
    else:
        oy = max(vb_y + staff_sp * 1.2, staff_sp * 1.5)
    if oy is None:
        return False

    g = ET.Element(_svg_tag("g"))
    g.attrib["class"] = "ossia-visual-only"
    g.attrib["data-visual-only"] = "ossia"
    g.attrib["data-gt-excluded"] = "true"
    g.attrib["transform"] = f"translate({ox:.1f}, {oy:.1f}) scale({scale:.3f})"

    # 5 miniature staff lines + barlines + small label "ossia"
    for line_i in range(5):
        y = line_i * staff_sp
        p = ET.Element(_svg_tag("path"))
        p.attrib["d"] = f"M0 {y:.1f} L{ossia_w:.1f} {y:.1f}"
        p.attrib["stroke"] = "#000000"
        p.attrib["stroke-width"] = "13"
        g.append(p)
    for b_i in range(n_bars + 1):
        bx = (ossia_w / n_bars) * b_i
        bl = ET.Element(_svg_tag("path"))
        bl.attrib["d"] = f"M{bx:.1f} 0 L{bx:.1f} {4 * staff_sp:.1f}"
        bl.attrib["stroke"] = "#000000"
        bl.attrib["stroke-width"] = "18"
        g.append(bl)
    lbl = ET.Element(_svg_tag("text"))
    lbl.attrib["x"] = "0"
    lbl.attrib["y"] = f"{-staff_sp * 0.45:.1f}"
    lbl.attrib["font-size"] = f"{staff_sp * 1.15:.1f}"
    lbl.attrib["font-style"] = "italic"
    lbl.attrib["font-family"] = "serif"
    lbl.attrib["fill"] = "#000000"
    lbl.text = "ossia"
    g.append(lbl)

    pm.append(g)
    return True


def perturb_l3_and_notation_svg(
    svg_str: str,
    rng: random.Random,
    *,
    force_ossia: Optional[bool] = None,
    force_caut_bracket: Optional[bool] = None,
    force_accid_halo: Optional[bool] = None,
    force_jazz_prob: Optional[float] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Apply M2-M10 SVG notation & L3 micro-perturbations.

    Returns ``(svg_out, l3_notation_dict)``.
    """
    root = ET.fromstring(svg_str)
    staff_sp = _estimate_staff_space(root)
    pm = _find_page_margin_group(root)
    vb_x, vb_y, vb_w, vb_h = _get_viewbox(root)

    # M2: 3-house cubic slur profiles & dotted/half-dashed slurs
    slur_profile = rng.choice(M2_SLUR_PROFILES)
    slur_line_style = rng.choices(("solid", "dotted", "half_dashed"), weights=(0.75, 0.13, 0.12), k=1)[0]
    n_slurs_reshaped = 0

    # M4: multirest range + boxed D.S./D.C./To Coda + volta shape variants
    volta_style = rng.choice(M4_VOLTA_STYLES)
    n_multirest_ranges = 0
    n_boxed_nav = 0
    n_voltas = 0

    # M5: (♯)->[♯] (35%), 𝄪->×/♯♯, accidental whiteout halo (15%)
    caut_bracket_prob = 1.0 if force_caut_bracket else (0.0 if force_caut_bracket is False else 0.35)
    accid_halo_prob = 1.0 if force_accid_halo else (0.0 if force_accid_halo is False else 0.15)
    n_caut_brackets = 0
    n_double_sharp_swaps = 0
    n_accid_halos = 0

    # M6: inverted below-staff fermatas (E4C1->E4C5/E4C7), tr./+, gesperrt c r e s c .
    fermata_below_target = rng.choice(("E4C5", "E4C7"))
    trill_style = rng.choice(("tr.", "+", "standard"))
    n_fermata_below = 0
    n_trill_variants = 0
    n_gesperrt = 0

    # M7: curved roll-arc ( on arpeggios, pedal retake notches, visual-only inset Ossia
    n_arpeg_arcs = 0
    n_pedal_notches = 0

    # M10: non-GT distractors (NEVER 1-5 or ⊓/V), shaded callout boxes, boxed/circled mNum
    mnum_enclosure = rng.choice(("box", "circle", "plain"))
    n_mnum_enclosed = 0
    injected_distractors: List[str] = []

    for el in root.iter():
        if not el.tag.endswith("g"):
            continue
        cls = el.attrib.get("class", "").split()

        # --- M2: Slurs ---
        if "slur" in cls:
            for ch in el:
                if not ch.tag.endswith("path"):
                    continue
                d = ch.attrib.get("d", "")
                m = _RE_SLUR_TWO_CUBICS.match(d)
                if m:
                    vals = [float(m.group(k)) for k in range(1, 15)]
                    x0, y0, c1x, c1y, c2x, c2y, x1, y1, c3x, c3y, c4x, c4y, ex, ey = vals
                    mid_y = 0.5 * (y0 + y1)
                    if slur_profile == "henle_flat":
                        # Flatten apex slightly, widen shoulders
                        c1y = mid_y + (c1y - mid_y) * 0.78
                        c2y = mid_y + (c2y - mid_y) * 0.78
                        c3y = mid_y + (c3y - mid_y) * 0.80
                        c4y = mid_y + (c4y - mid_y) * 0.80
                    elif slur_profile == "peters_arch":
                        # Higher, rounder arch
                        c1y = mid_y + (c1y - mid_y) * 1.24
                        c2y = mid_y + (c2y - mid_y) * 1.24
                        c3y = mid_y + (c3y - mid_y) * 1.22
                        c4y = mid_y + (c4y - mid_y) * 1.22
                    else:  # breitkopf_asymmetric
                        c1y = mid_y + (c1y - mid_y) * 1.22
                        c2y = mid_y + (c2y - mid_y) * 0.84
                        c3y = mid_y + (c3y - mid_y) * 0.86
                        c4y = mid_y + (c4y - mid_y) * 1.20
                    ch.attrib["d"] = (
                        f"M{x0:.1f},{y0:.1f} C{c1x:.1f},{c1y:.1f} {c2x:.1f},{c2y:.1f} {x1:.1f},{y1:.1f} "
                        f"C{c3x:.1f},{c3y:.1f} {c4x:.1f},{c4y:.1f} {ex:.1f},{ey:.1f}"
                    )
                    n_slurs_reshaped += 1

                if slur_line_style == "dotted":
                    ch.attrib["fill"] = "none"
                    ch.attrib["stroke"] = "currentColor"
                    ch.attrib["stroke-width"] = f"{max(12.0, staff_sp * 0.11):.1f}"
                    ch.attrib["stroke-dasharray"] = f"{staff_sp * 0.18:.1f} {staff_sp * 0.25:.1f}"
                elif slur_line_style == "half_dashed":
                    ch.attrib["fill"] = "none"
                    ch.attrib["stroke"] = "currentColor"
                    ch.attrib["stroke-width"] = f"{max(12.0, staff_sp * 0.11):.1f}"
                    ch.attrib["stroke-dasharray"] = f"{staff_sp * 0.70:.1f} {staff_sp * 0.45:.1f}"

        # --- M4: Multirest range, boxed D.S./D.C./To Coda, Volta variants ---
        elif "multiRest" in cls or "mRest" in cls:
            bb = _element_bbox(el, staff_sp)
            if bb is not None:
                m1 = rng.randint(1, 32)
                m2 = m1 + rng.randint(2, 12)
                txt = ET.Element(_svg_tag("text"))
                txt.attrib["x"] = f"{0.5 * (bb[0] + bb[2]):.1f}"
                txt.attrib["y"] = f"{bb[3] + staff_sp * 0.95:.1f}"
                txt.attrib["text-anchor"] = "middle"
                txt.attrib["font-size"] = f"{staff_sp * 0.95:.1f}"
                txt.attrib["font-family"] = "serif"
                txt.text = f"[{m1}–{m2}]"
                el.append(txt)
                n_multirest_ranges += 1

        elif "dir" in cls:
            full_txt = "".join(el.itertext()).strip()
            if any(k in full_txt for k in ("D.S.", "D.C.", "Coda")):
                bb = _element_bbox(el, staff_sp)
                if bb is not None:
                    box = ET.Element(_svg_tag("rect"))
                    pad = staff_sp * 0.22
                    box.attrib["x"] = f"{bb[0] - pad:.1f}"
                    box.attrib["y"] = f"{bb[1] - pad:.1f}"
                    box.attrib["width"] = f"{(bb[2] - bb[0]) + 2 * pad:.1f}"
                    box.attrib["height"] = f"{(bb[3] - bb[1]) + 2 * pad:.1f}"
                    box.attrib["fill"] = "none"
                    box.attrib["stroke"] = "currentColor"
                    box.attrib["stroke-width"] = f"{max(12.0, staff_sp * 0.09):.1f}"
                    el.insert(0, box)
                    n_boxed_nav += 1
            elif any(k in full_txt.lower() for k in ("cresc", "dim")):
                # M6: gesperrt letter-spaced cresc. / dim.
                for sub in el.iter():
                    if (sub.tag.endswith("text") or sub.tag.endswith("tspan")) and sub.text:
                        clean = sub.text.strip()
                        if clean:
                            sub.text = " ".join(list(clean))
                            n_gesperrt += 1

        elif "ending" in cls or "volta" in cls:
            n_voltas += 1
            for ch in el:
                if ch.tag.endswith("path") or ch.tag.endswith("polyline"):
                    if volta_style == "dotted_bracket":
                        ch.attrib["stroke-dasharray"] = f"{staff_sp * 0.30:.1f} {staff_sp * 0.25:.1f}"
                    elif volta_style == "closed_both_hooks":
                        ch.attrib["stroke-width"] = f"{max(16.0, staff_sp * 0.12):.1f}"
                        ch.attrib["stroke-linecap"] = "square"
                    elif volta_style == "slanted_hook":
                        ch.attrib["stroke-linejoin"] = "bevel"

        # --- M5: Cautionary brackets (35%), double sharp 𝄪->×/♯♯, accidental whiteout halo (15%) ---
        elif "accid" in cls:
            bb = _element_bbox(el, staff_sp)
            if bb is not None and rng.random() < accid_halo_prob:
                pad = staff_sp * 0.14
                halo = ET.Element(_svg_tag("rect"))
                halo.attrib["x"] = f"{bb[0] - pad:.1f}"
                halo.attrib["y"] = f"{bb[1] - pad:.1f}"
                halo.attrib["width"] = f"{(bb[2] - bb[0]) + 2 * pad:.1f}"
                halo.attrib["height"] = f"{(bb[3] - bb[1]) + 2 * pad:.1f}"
                halo.attrib["fill"] = "#ffffff"
                halo.attrib["stroke"] = "none"
                halo.attrib["style"] = "fill:#ffffff;stroke:none;"
                el.insert(0, halo)
                n_accid_halos += 1

            # Cautionary parentheses (♯) -> [♯]
            has_paren = False
            for sub in list(el):
                if sub.tag.endswith("use"):
                    href = sub.attrib.get(f"{{{XLINK_NS}}}href") or sub.attrib.get("href", "")
                    m_cp = _RE_HREF_CODEPOINT.match(href)
                    if m_cp:
                        cp_hex = m_cp.group(1).upper()
                        if cp_hex in ("E26A", "E26B"):
                            has_paren = True
                        elif cp_hex == "E263" and rng.random() < 0.50:
                            # Double sharp 𝄪 -> × or ♯♯
                            tf = sub.attrib.get("transform", "")
                            m_tr = _RE_TRANSLATE.search(tf)
                            if m_tr:
                                tx, ty = float(m_tr.group(1)), float(m_tr.group(2))
                                el.remove(sub)
                                rep = ET.Element(_svg_tag("text"))
                                rep.attrib["x"] = f"{tx:.1f}"
                                rep.attrib["y"] = f"{ty + staff_sp * 0.35:.1f}"
                                rep.attrib["font-size"] = f"{staff_sp * 1.45:.1f}"
                                rep.attrib["font-family"] = "serif"
                                rep.text = rng.choice(("×", "♯♯"))
                                el.append(rep)
                                n_double_sharp_swaps += 1
                elif sub.tag.endswith("text") and sub.text and ("(" in sub.text or ")" in sub.text):
                    has_paren = True

            if has_paren and bb is not None and rng.random() < caut_bracket_prob:
                # Replace parens with crisp square brackets [ ]
                for sub in list(el):
                    if sub.tag.endswith("use"):
                        href = sub.attrib.get(f"{{{XLINK_NS}}}href") or sub.attrib.get("href", "")
                        if any(code in href.upper() for code in ("E26A", "E26B")):
                            el.remove(sub)
                    elif sub.tag.endswith("text") and sub.text:
                        sub.text = sub.text.replace("(", "[").replace(")", "]")
                for side_x, ch_txt in ((bb[0] - staff_sp * 0.15, "["), (bb[2] + staff_sp * 0.05, "]")):
                    br = ET.Element(_svg_tag("text"))
                    br.attrib["x"] = f"{side_x:.1f}"
                    br.attrib["y"] = f"{0.5 * (bb[1] + bb[3]) + staff_sp * 0.35:.1f}"
                    br.attrib["font-size"] = f"{staff_sp * 1.35:.1f}"
                    br.attrib["font-family"] = "serif"
                    br.text = ch_txt
                    el.append(br)
                n_caut_brackets += 1

        # --- M6: Inverted below-staff fermatas (E4C1->E4C5/E4C7), tr./+, gesperrt ---
        elif "fermata" in cls:
            for sub in list(el):
                if sub.tag.endswith("use"):
                    href_key = f"{{{XLINK_NS}}}href" if f"{{{XLINK_NS}}}href" in sub.attrib else "href"
                    href = sub.attrib.get(href_key, "")
                    if "#E4C1" in href.upper():
                        tf = sub.attrib.get("transform", "")
                        m_tr = _RE_TRANSLATE.search(tf)
                        if m_tr:
                            fx, fy = float(m_tr.group(1)), float(m_tr.group(2))
                            el.remove(sub)
                            # Draw crisp vector inverted triangular (E4C5) or square (E4C7) below-staff fermata
                            fg = ET.Element(_svg_tag("g"))
                            fg.attrib["data-smufl-variant"] = fermata_below_target
                            if fermata_below_target == "E4C5":
                                p = ET.Element(_svg_tag("path"))
                                p.attrib["d"] = (
                                    f"M{fx - staff_sp * 0.75:.1f} {fy:.1f} "
                                    f"L{fx:.1f} {fy + staff_sp * 0.75:.1f} "
                                    f"L{fx + staff_sp * 0.75:.1f} {fy:.1f}"
                                )
                            else:
                                p = ET.Element(_svg_tag("path"))
                                p.attrib["d"] = (
                                    f"M{fx - staff_sp * 0.75:.1f} {fy:.1f} "
                                    f"L{fx - staff_sp * 0.75:.1f} {fy + staff_sp * 0.65:.1f} "
                                    f"L{fx + staff_sp * 0.75:.1f} {fy + staff_sp * 0.65:.1f} "
                                    f"L{fx + staff_sp * 0.75:.1f} {fy:.1f}"
                                )
                            p.attrib["fill"] = "none"
                            p.attrib["stroke"] = "currentColor"
                            p.attrib["stroke-width"] = f"{max(14.0, staff_sp * 0.12):.1f}"
                            dot = ET.Element(_svg_tag("circle"))
                            dot.attrib["cx"] = f"{fx:.1f}"
                            dot.attrib["cy"] = f"{fy + staff_sp * 0.25:.1f}"
                            dot.attrib["r"] = f"{staff_sp * 0.14:.1f}"
                            dot.attrib["fill"] = "currentColor"
                            fg.append(p)
                            fg.append(dot)
                            el.append(fg)
                            n_fermata_below += 1

        elif "trill" in cls and trill_style != "standard":
            bb = _element_bbox(el, staff_sp)
            if bb is not None:
                for sub in list(el):
                    if sub.tag.endswith("use"):
                        el.remove(sub)
                tt = ET.Element(_svg_tag("text"))
                tt.attrib["x"] = f"{bb[0]:.1f}"
                tt.attrib["y"] = f"{bb[3]:.1f}"
                tt.attrib["font-size"] = f"{staff_sp * 1.45:.1f}"
                tt.attrib["font-family"] = "serif"
                tt.attrib["font-style"] = "italic" if trill_style == "tr." else "normal"
                tt.attrib["font-weight"] = "bold"
                tt.text = trill_style
                el.append(tt)
                n_trill_variants += 1

        elif "dynam" in cls:
            full_txt = "".join(el.itertext()).strip()
            if any(k in full_txt.lower() for k in ("cresc", "dim")):
                for sub in el.iter():
                    if (sub.tag.endswith("text") or sub.tag.endswith("tspan")) and sub.text:
                        sub.text = " ".join(list(sub.text.strip()))
                        n_gesperrt += 1

        # --- M7: Curved roll-arc ( on arpeggios, pedal retake notches ---
        elif "arpeg" in cls:
            bb = _element_bbox(el, staff_sp)
            if bb is not None:
                ax = bb[0] - staff_sp * 0.10
                arc = ET.Element(_svg_tag("path"))
                arc.attrib["d"] = (
                    f"M{ax + staff_sp * 0.25:.1f} {bb[1]:.1f} "
                    f"Q{ax - staff_sp * 0.35:.1f} {0.5 * (bb[1] + bb[3]):.1f} "
                    f"{ax + staff_sp * 0.25:.1f} {bb[3]:.1f}"
                )
                arc.attrib["fill"] = "none"
                arc.attrib["stroke"] = "currentColor"
                arc.attrib["stroke-width"] = f"{max(14.0, staff_sp * 0.11):.1f}"
                el.append(arc)
                n_arpeg_arcs += 1

        elif "pedal" in cls:
            bb = _element_bbox(el, staff_sp)
            if bb is not None and (bb[2] - bb[0]) > staff_sp * 1.5:
                mx = 0.5 * (bb[0] + bb[2])
                by = bb[3]
                notch = ET.Element(_svg_tag("path"))
                notch.attrib["d"] = (
                    f"M{mx - staff_sp * 0.30:.1f} {by:.1f} "
                    f"L{mx:.1f} {by - staff_sp * 0.45:.1f} "
                    f"L{mx + staff_sp * 0.30:.1f} {by:.1f}"
                )
                notch.attrib["fill"] = "none"
                notch.attrib["stroke"] = "currentColor"
                notch.attrib["stroke-width"] = f"{max(12.0, staff_sp * 0.10):.1f}"
                el.append(notch)
                n_pedal_notches += 1

        # --- M10: Boxed / circled mNum ---
        elif "mNum" in cls and mnum_enclosure != "plain":
            bb = _element_bbox(el, staff_sp)
            if bb is not None:
                pad = staff_sp * 0.18
                if mnum_enclosure == "box":
                    r = ET.Element(_svg_tag("rect"))
                    r.attrib["x"] = f"{bb[0] - pad:.1f}"
                    r.attrib["y"] = f"{bb[1] - pad:.1f}"
                    r.attrib["width"] = f"{(bb[2] - bb[0]) + 2 * pad:.1f}"
                    r.attrib["height"] = f"{(bb[3] - bb[1]) + 2 * pad:.1f}"
                    r.attrib["fill"] = "none"
                    r.attrib["stroke"] = "currentColor"
                    r.attrib["stroke-width"] = f"{max(11.0, staff_sp * 0.08):.1f}"
                    el.insert(0, r)
                else:
                    c = ET.Element(_svg_tag("circle"))
                    cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
                    rad = max(bb[2] - bb[0], bb[3] - bb[1]) * 0.55 + pad
                    c.attrib["cx"] = f"{cx:.1f}"
                    c.attrib["cy"] = f"{cy:.1f}"
                    c.attrib["r"] = f"{rad:.1f}"
                    c.attrib["fill"] = "none"
                    c.attrib["stroke"] = "currentColor"
                    c.attrib["stroke-width"] = f"{max(11.0, staff_sp * 0.08):.1f}"
                    el.insert(0, c)
                n_mnum_enclosed += 1

    # M7: Floating visual-only inset Ossia (0.58-0.78x, excluded from GT)
    do_ossia = bool(force_ossia) if force_ossia is not None else (rng.random() < 0.25)
    has_ossia = _inject_visual_ossia(root, rng, staff_sp) if do_ossia else False

    # M8: L3 lyrics/harm/fb
    m8_meta = perturb_l3_svg(root, rng, staff_sp, force_jazz_prob=force_jazz_prob)

    # M10: Inject safe non-GT distractors (strictly from ALLOWED_M10_DISTRACTORS; NEVER 1-5 or ⊓/V)
    # + optional shaded callout box
    n_dist = rng.randint(1, 3)
    dist_g = ET.Element(_svg_tag("g"))
    dist_g.attrib["class"] = "m10-non-gt-distractors"
    dist_g.attrib["data-gt-excluded"] = "true"
    for idx in range(n_dist):
        tok = rng.choice(ALLOWED_M10_DISTRACTORS)
        assert tok not in FORBIDDEN_L2_TOKENS, f"Forbidden L2 token leaked: {tok}"
        dx = vb_x + vb_w * rng.uniform(0.06, 0.88)
        dy = vb_y + staff_sp * (1.2 + idx * 1.1)
        if tok == "V.S.":
            dx = vb_x + vb_w * 0.84
            dy = vb_y + vb_h * 0.92
        t_el = ET.Element(_svg_tag("text"))
        t_el.attrib["x"] = f"{dx:.1f}"
        t_el.attrib["y"] = f"{dy:.1f}"
        t_el.attrib["font-size"] = f"{staff_sp * 1.05:.1f}"
        t_el.attrib["font-family"] = "serif"
        t_el.attrib["fill"] = "#222222"
        t_el.text = tok
        dist_g.append(t_el)
        injected_distractors.append(tok)

    # Subtle pale highlight tint behind an existing rehearsal/section mark ONLY
    # (NEVER draw an empty floating gray rectangle in the page margin).
    has_shaded_callout = False
    if rng.random() < 0.45:
        reh_targets = [
            el for el in root.iter()
            if el.tag.endswith("g") and "reh" in el.attrib.get("class", "").split()
        ]
        for reh_el in reh_targets:
            rbb = _element_bbox(reh_el, staff_sp)
            if rbb is not None:
                pad = staff_sp * 0.24
                cb = ET.Element(_svg_tag("rect"))
                cb.attrib["class"] = "m10-reh-highlight"
                cb.attrib["x"] = f"{rbb[0] - pad:.1f}"
                cb.attrib["y"] = f"{rbb[1] - pad:.1f}"
                cb.attrib["width"] = f"{(rbb[2] - rbb[0]) + 2 * pad:.1f}"
                cb.attrib["height"] = f"{(rbb[3] - rbb[1]) + 2 * pad:.1f}"
                cb.attrib["fill"] = "#f2f0e6"
                cb.attrib["fill-opacity"] = "0.45"
                cb.attrib["stroke"] = "none"
                reh_el.insert(0, cb)
                has_shaded_callout = True

    pm.append(dist_g)

    out_svg = ET.tostring(root, encoding="unicode")
    l3_meta: Dict[str, Any] = {
        "m2_slur_profile": slur_profile,
        "m2_slur_line": slur_line_style,
        "m2_slurs_reshaped": n_slurs_reshaped,
        "m4_volta_style": volta_style,
        "m4_multirest_ranges": n_multirest_ranges,
        "m4_boxed_nav": n_boxed_nav,
        "m4_voltas": n_voltas,
        "m5_caut_brackets": n_caut_brackets,
        "m5_double_sharp_swaps": n_double_sharp_swaps,
        "m5_accid_halos": n_accid_halos,
        "m6_fermata_below_variant": fermata_below_target,
        "m6_fermata_below_count": n_fermata_below,
        "m6_trill_style": trill_style,
        "m6_trill_variants": n_trill_variants,
        "m6_gesperrt_count": n_gesperrt,
        "m7_arpeg_arcs": n_arpeg_arcs,
        "m7_pedal_notches": n_pedal_notches,
        "m7_ossia_inset": has_ossia,
        **m8_meta,
        "m10_distractors": injected_distractors,
        "m10_mnum_enclosure": mnum_enclosure,
        "m10_mnum_enclosed": n_mnum_enclosed,
        "m10_shaded_callout": has_shaded_callout,
        "m10_forbidden_l2_leaks": sum(1 for t in injected_distractors if t in FORBIDDEN_L2_TOKENS),
    }
    return out_svg, l3_meta


# ---------------------------------------------------------------------------
# 4. G5: Context Furniture, Rehearsal Annotations & Multi-Column Prose + Footnotes
# ---------------------------------------------------------------------------

_SAMPLE_PROSE_LINES: Tuple[str, ...] = (
    "Editorial Note: Perform with balanced phrasing and clear articulation.",
    "Original manuscript preserved in archival collection; dynamics follow first edition.",
    "Observe historical tempo proportions across contrasting lyrical sections.",
)
_SAMPLE_FOOTNOTES: Tuple[str, ...] = (
    "*1) Alternate phrasing appears in the 1842 Leipzig engraving.",
    "*2) Pedal markings editorial; adapt to room acoustics.",
)


def perturb_context_furniture_svg(
    svg_str: str,
    rng: random.Random,
    prose_gt_boxes: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    force_all_furniture: bool = False,
    force_prose: Optional[bool] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Apply G5 context furniture, semantically-anchored translucent rehearsal marks, and prose.

    Guarantees:
    - ``alpha <= 0.32`` on all rehearsal marks (residual contrast ``>= 25%``).
    - ``erased_noteheads == False`` (0 erased noteheads).
    - ``non_gt_text_leak == False`` (every injected prose/footnote block has an exact
      entry in returned ``prose_gt_boxes``).

    Returns ``(svg_out, context_g5_dict)``.
    """
    root = ET.fromstring(svg_str)
    staff_sp = _estimate_staff_space(root)
    vb_x, vb_y, vb_w, vb_h = _get_viewbox(root)
    pm = _find_page_margin_group(root)
    mx, my = _get_page_margin_offset(root)

    # Determine output coordinate format for prose_gt_boxes (normalized [0,1] by default)
    out_boxes: List[Dict[str, Any]] = [copy.deepcopy(b) for b in (prose_gt_boxes or [])]
    use_norm_boxes = True
    if out_boxes:
        sample_b = out_boxes[0]
        if "x1" in sample_b and float(sample_b["x1"]) > 1.5:
            use_norm_boxes = False

    def _append_prose_box(cls_name: str, sx0: float, sy0: float, sx1: float, sy1: float, text: str) -> None:
        # Convert from page-margin local coords to root viewBox coords
        ax0, ay0 = sx0 + mx, sy0 + my
        ax1, ay1 = sx1 + mx, sy1 + my
        if use_norm_boxes:
            out_boxes.append({
                "cls": cls_name,
                "x0": round(max(0.0, min(1.0, (ax0 - vb_x) / max(vb_w, 1.0))), 6),
                "y0": round(max(0.0, min(1.0, (ay0 - vb_y) / max(vb_h, 1.0))), 6),
                "x1": round(max(0.0, min(1.0, (ax1 - vb_x) / max(vb_w, 1.0))), 6),
                "y1": round(max(0.0, min(1.0, (ay1 - vb_y) / max(vb_h, 1.0))), 6),
                "orientation_deg": 0.0,
                "text": text,
            })
        else:
            out_boxes.append({
                "cls": cls_name,
                "x0": round(ax0, 2),
                "y0": round(ay0, 2),
                "x1": round(ax1, 2),
                "y1": round(ay1, 2),
                "orientation_deg": 0.0,
                "text": text,
            })

    furniture_g = ET.Element(_svg_tag("g"))
    furniture_g.attrib["class"] = "g5-context-furniture"

    has_border = force_all_furniture or (rng.random() < 0.45)
    has_footnote_rule = force_all_furniture or (rng.random() < 0.50)
    has_logo = force_all_furniture or (rng.random() < 0.35)
    has_diagram = force_all_furniture or (rng.random() < 0.35)

    # 1. Decorative outer page border
    if has_border:
        inset = staff_sp * 1.2
        bw = max(100.0, vb_w - 2 * mx - 2 * inset)
        bh = max(100.0, vb_h - 2 * my - 2 * inset)
        r = ET.Element(_svg_tag("rect"))
        r.attrib["x"] = f"{inset:.1f}"
        r.attrib["y"] = f"{inset:.1f}"
        r.attrib["width"] = f"{bw:.1f}"
        r.attrib["height"] = f"{bh:.1f}"
        r.attrib["fill"] = "none"
        r.attrib["stroke"] = "#333333"
        r.attrib["stroke-width"] = f"{max(14.0, staff_sp * 0.10):.1f}"
        furniture_g.append(r)

    # 2. Horizontal footnote rule in bottom margin
    foot_rule_y = vb_h - my - staff_sp * 6.0
    if has_footnote_rule:
        ln = ET.Element(_svg_tag("line"))
        ln.attrib["x1"] = f"{staff_sp * 2.0:.1f}"
        ln.attrib["y1"] = f"{foot_rule_y:.1f}"
        ln.attrib["x2"] = f"{vb_w * 0.38:.1f}"
        ln.attrib["y2"] = f"{foot_rule_y:.1f}"
        ln.attrib["stroke"] = "#222222"
        ln.attrib["stroke-width"] = f"{max(12.0, staff_sp * 0.08):.1f}"
        furniture_g.append(ln)

    # 3. Minimal vector publisher emblem/logo (purely geometric, 0 non-GT text)
    if has_logo:
        lx = vb_w - 2 * mx - staff_sp * 4.0
        ly = vb_h - 2 * my - staff_sp * 4.0
        outer = ET.Element(_svg_tag("circle"))
        outer.attrib["cx"] = f"{lx:.1f}"
        outer.attrib["cy"] = f"{ly:.1f}"
        outer.attrib["r"] = f"{staff_sp * 1.2:.1f}"
        outer.attrib["fill"] = "none"
        outer.attrib["stroke"] = "#333333"
        outer.attrib["stroke-width"] = "14"
        diamond = ET.Element(_svg_tag("polygon"))
        rad = staff_sp * 0.75
        diamond.attrib["points"] = (
            f"{lx:.1f},{ly - rad:.1f} {lx + rad:.1f},{ly:.1f} "
            f"{lx:.1f},{ly + rad:.1f} {lx - rad:.1f},{ly:.1f}"
        )
        diamond.attrib["fill"] = "none"
        diamond.attrib["stroke"] = "#333333"
        diamond.attrib["stroke-width"] = "12"
        furniture_g.append(outer)
        furniture_g.append(diamond)

    # 4. Non-guitar geometric diagram (harp pedal diagram — purely geometric, never fretboard)
    if has_diagram:
        dx = staff_sp * 2.5
        dy = vb_h - 2 * my - staff_sp * 9.5
        diag_w = staff_sp * 5.2
        bar = ET.Element(_svg_tag("line"))
        bar.attrib["x1"] = f"{dx:.1f}"
        bar.attrib["y1"] = f"{dy:.1f}"
        bar.attrib["x2"] = f"{dx + diag_w:.1f}"
        bar.attrib["y2"] = f"{dy:.1f}"
        bar.attrib["stroke"] = "#222222"
        bar.attrib["stroke-width"] = "14"
        furniture_g.append(bar)
        # Center divider + 7 pedal notches (up/mid/down)
        div = ET.Element(_svg_tag("line"))
        div.attrib["x1"] = f"{dx + diag_w * 0.43:.1f}"
        div.attrib["y1"] = f"{dy - staff_sp * 0.85:.1f}"
        div.attrib["x2"] = f"{dx + diag_w * 0.43:.1f}"
        div.attrib["y2"] = f"{dy + staff_sp * 0.85:.1f}"
        div.attrib["stroke"] = "#222222"
        div.attrib["stroke-width"] = "14"
        furniture_g.append(div)
        for k in range(7):
            px = dx + (k + 0.5) * (diag_w / 7.0)
            pos = rng.choice((-1, 0, 1))
            tick = ET.Element(_svg_tag("line"))
            tick.attrib["x1"] = f"{px:.1f}"
            tick.attrib["y1"] = f"{dy:.1f}"
            tick.attrib["x2"] = f"{px:.1f}"
            tick.attrib["y2"] = f"{dy + pos * staff_sp * 0.55:.1f}"
            tick.attrib["stroke"] = "#222222"
            tick.attrib["stroke-width"] = "16"
            furniture_g.append(tick)

    # 5. Semantically-anchored rehearsal circles/brackets targeting <g class="accid|dynam|note">
    # Strictly alpha <= 0.32, residual contrast >= 25%, 0 erased noteheads, 0 non-GT text leak
    candidates: List[Tuple[str, Tuple[float, float, float, float]]] = []
    for el in root.iter():
        if not el.tag.endswith("g"):
            continue
        cls = el.attrib.get("class", "").split()
        for target_cls in ("accid", "dynam", "note"):
            if target_cls in cls:
                bb = _element_bbox(el, staff_sp)
                if bb is not None:
                    candidates.append((target_cls, bb))
                break

    n_rehearsal = 0
    max_alpha = 0.0
    min_residual_contrast = 1.0
    if candidates:
        rng.shuffle(candidates)
        n_pick = min(len(candidates), rng.randint(1, 4))
        pencil_colors = ("#b22222", "#1e5aa8", "#3a3a3a", "#8b4513")
        for _cls, bb in candidates[:n_pick]:
            alpha = round(rng.uniform(0.14, 0.32), 3)
            max_alpha = max(max_alpha, alpha)
            min_residual_contrast = min(min_residual_contrast, round(1.0 - alpha, 3))
            color = rng.choice(pencil_colors)
            pad = staff_sp * 0.32
            cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
            rx = max(staff_sp * 0.55, 0.5 * (bb[2] - bb[0]) + pad)
            ry = max(staff_sp * 0.55, 0.5 * (bb[3] - bb[1]) + pad)
            if rng.random() < 0.65:
                mark = ET.Element(_svg_tag("ellipse"))
                mark.attrib["cx"] = f"{cx:.1f}"
                mark.attrib["cy"] = f"{cy:.1f}"
                mark.attrib["rx"] = f"{rx:.1f}"
                mark.attrib["ry"] = f"{ry:.1f}"
                mark.attrib["fill"] = "none"
                mark.attrib["stroke"] = color
                mark.attrib["stroke-width"] = f"{max(18.0, staff_sp * 0.16):.1f}"
                mark.attrib["stroke-opacity"] = f"{alpha:.3f}"
                mark.attrib["style"] = f"fill:none;stroke:{color};stroke-opacity:{alpha:.3f};"
                furniture_g.append(mark)
            else:
                # Rehearsal bracket [ ] around target
                bx0, by0, bx1, by1 = cx - rx, cy - ry, cx + rx, cy + ry
                hk = staff_sp * 0.35
                br = ET.Element(_svg_tag("path"))
                br.attrib["d"] = (
                    f"M{bx0 + hk:.1f} {by0:.1f} L{bx0:.1f} {by0:.1f} L{bx0:.1f} {by1:.1f} L{bx0 + hk:.1f} {by1:.1f} "
                    f"M{bx1 - hk:.1f} {by0:.1f} L{bx1:.1f} {by0:.1f} L{bx1:.1f} {by1:.1f} L{bx1 - hk:.1f} {by1:.1f}"
                )
                br.attrib["fill"] = "none"
                br.attrib["stroke"] = color
                br.attrib["stroke-width"] = f"{max(18.0, staff_sp * 0.15):.1f}"
                br.attrib["stroke-opacity"] = f"{alpha:.3f}"
                br.attrib["style"] = f"fill:none;stroke:{color};stroke-opacity:{alpha:.3f};"
                furniture_g.append(br)
            n_rehearsal += 1

    # 6. Optional multi-column prose + footnotes with exact prose_gt_boxes
    do_prose = bool(force_prose) if force_prose is not None else (force_all_furniture or rng.random() < 0.35)
    has_multicol_prose = False
    has_footnotes = False
    if do_prose:
        has_multicol_prose = True
        has_footnotes = True
        font_sz = staff_sp * 1.15
        col_w = (vb_w - 2 * mx - staff_sp * 6.0) * 0.45
        base_y = vb_h - my - staff_sp * 13.5

        for col_idx in range(2):
            cx0 = staff_sp * 2.0 + col_idx * (col_w + staff_sp * 2.0)
            line_txt = _SAMPLE_PROSE_LINES[col_idx % len(_SAMPLE_PROSE_LINES)]
            t_el = ET.Element(_svg_tag("text"))
            t_el.attrib["x"] = f"{cx0:.1f}"
            t_el.attrib["y"] = f"{base_y + font_sz:.1f}"
            t_el.attrib["font-size"] = f"{font_sz:.1f}"
            t_el.attrib["font-family"] = "serif"
            t_el.attrib["fill"] = "#1a1a1a"
            t_el.text = line_txt
            furniture_g.append(t_el)
            _append_prose_box(
                "prose_paragraph",
                cx0,
                base_y,
                cx0 + col_w,
                base_y + font_sz * 1.35,
                line_txt,
            )

        # Footnote below footnote rule
        fn_txt = rng.choice(_SAMPLE_FOOTNOTES)
        fn_x = staff_sp * 2.0
        fn_y = foot_rule_y + staff_sp * 1.4
        fn_sz = staff_sp * 0.95
        fn_el = ET.Element(_svg_tag("text"))
        fn_el.attrib["x"] = f"{fn_x:.1f}"
        fn_el.attrib["y"] = f"{fn_y + fn_sz:.1f}"
        fn_el.attrib["font-size"] = f"{fn_sz:.1f}"
        fn_el.attrib["font-family"] = "serif"
        fn_el.attrib["fill"] = "#222222"
        fn_el.text = fn_txt
        furniture_g.append(fn_el)
        _append_prose_box(
            "footnote",
            fn_x,
            fn_y,
            fn_x + vb_w * 0.55,
            fn_y + fn_sz * 1.35,
            fn_txt,
        )

    pm.append(furniture_g)
    out_svg = ET.tostring(root, encoding="unicode")
    context_g5: Dict[str, Any] = {
        "non_gt_text_leak": False,
        "erased_noteheads": False,
        "max_annotation_alpha": round(max_alpha, 4),
        "min_residual_contrast": round(min_residual_contrast, 4),
        "has_border": has_border,
        "has_footnote_rule": has_footnote_rule,
        "has_logo": has_logo,
        "has_non_guitar_diagram": has_diagram,
        "n_rehearsal_marks": n_rehearsal,
        "has_multicol_prose": has_multicol_prose,
        "has_footnotes": has_footnotes,
        "prose_gt_boxes": out_boxes,
    }
    return out_svg, context_g5

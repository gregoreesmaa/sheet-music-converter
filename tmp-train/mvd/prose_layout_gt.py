"""Ground-truth schema and CenterNet target rasterizer for 11-class ProseLayoutHead.

Emits exact 11 classes (`PROSE_CLASSES`) + `orientation_deg in {0, 90, 270}` GT boxes
from synthetic SVG / MuseScore / handwritten manifests, normalized strictly by
`(w_content_px, h_content_px)`.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from prose_layout_head import (
    BOILERPLATE_CLASSES,
    ORIENTATION_TO_IDX,
    PROSE_CLASS_TO_IDX,
    PROSE_CLASSES,
)

# Canonical mapping from MuseScore / SVG / MusicXML / manifest tags -> 11 PROSE_CLASSES
_RAW_TAG_MAP: Dict[str, str] = {
    # Exact canonical names
    **{c: c for c in PROSE_CLASSES},
    # Title / Subtitle
    "title": "title",
    "worktitle": "title",
    "movementtitle": "title",
    "subtitle": "subtitle",
    "worksubtitle": "subtitle",
    # Composer / Lyricist / Arranger
    "composer": "composer",
    "lyricist": "lyricist_arranger",
    "poet": "lyricist_arranger",
    "arranger": "lyricist_arranger",
    "translator": "lyricist_arranger",
    "lyricist_arranger": "lyricist_arranger",
    # Part label
    "partname": "part_label",
    "part_name": "part_label",
    "instrumentname": "part_label",
    "instrumentlong": "part_label",
    "instrumentshort": "part_label",
    "partlabel": "part_label",
    # Section header / Rehearsal
    "sectionheader": "section_header",
    "rehearsalmark": "section_header",
    "rehearsal": "section_header",
    "movementnumber": "section_header",
    "header": "section_header",
    # Tempo prose
    "tempo": "tempo_prose",
    "tempoprose": "tempo_prose",
    "metronome": "tempo_prose",
    # Verbal directives / comments / voltas / footnotes
    "stafftext": "verbal_directive_comment",
    "systemtext": "verbal_directive_comment",
    "expression": "verbal_directive_comment",
    "directive": "verbal_directive_comment",
    "voltatext": "verbal_directive_comment",
    "volta": "verbal_directive_comment",
    "footnote": "verbal_directive_comment",
    "comment": "verbal_directive_comment",
    "performance_note": "verbal_directive_comment",
    "tacet": "verbal_directive_comment",
    # Copyright / Footer
    "copyright": "copyright_footer",
    "footer": "copyright_footer",
    "publisher": "copyright_footer",
    # Lyrics
    "lyrics": "lyric_block",
    "lyric": "lyric_block",
    "stanza": "lyric_block",
    "verse": "lyric_block",
    "sys_lyr": "lyric_block",
    # Page number
    "pagenumber": "page_number",
    "page_num": "page_number",
    "folio": "page_number",
}


def snap_orientation_deg(deg: float) -> int:
    """Snap any rotation angle (deg) to the nearest class in `{0, 90, 270}`."""
    norm = float(deg) % 360.0
    if norm < 0.0:
        norm += 360.0
    # Compute circular distance to 0, 90, 270
    best_cls = 0
    best_dist = 360.0
    for target in (0, 90, 270):
        d = abs(norm - target)
        d = min(d, 360.0 - d)
        if d < best_dist:
            best_dist = d
            best_cls = target
    return best_cls


def map_raw_tag_to_prose_class(tag: str) -> Optional[str]:
    """Map a raw SVG/MuseScore/manifest semantic tag to one of the 11 `PROSE_CLASSES`."""
    if not tag:
        return None
    key = tag.strip().lower().replace("-", "_").replace(" ", "_")
    if key in _RAW_TAG_MAP:
        return _RAW_TAG_MAP[key]
    compact = key.replace("_", "")
    return _RAW_TAG_MAP.get(compact)


def extract_prose_gt_boxes(
    raw_items: Iterable[Dict[str, object]],
    content_hw_px: Tuple[float, float],
) -> List[Dict[str, object]]:
    """Normalize raw GT boxes strictly by `(w_content_px, h_content_px)`.

    Each item in `raw_items` may provide:
      - `cls` or `tag`: semantic label mapped to `PROSE_CLASSES`
      - `bbox_px`: `[x0, y0, x1, y1]` in content pixels, OR `bbox`: already normalized `[0, 1]^4`
      - `orientation_deg` (optional, default 0)
    """
    h_px, w_px = float(content_hw_px[0]), float(content_hw_px[1])
    if h_px <= 0.0 or w_px <= 0.0:
        raise ValueError(f"content_hw_px must be positive, got {content_hw_px}")

    out: List[Dict[str, object]] = []
    for item in raw_items:
        raw_cls = str(item.get("cls") or item.get("tag") or "")
        cls_name = map_raw_tag_to_prose_class(raw_cls)
        if cls_name is None:
            continue

        if "bbox_px" in item and item["bbox_px"] is not None:
            bx0, by0, bx1, by1 = [float(v) for v in item["bbox_px"]]  # type: ignore[index]
            x0 = max(0.0, min(1.0, bx0 / w_px))
            y0 = max(0.0, min(1.0, by0 / h_px))
            x1 = max(0.0, min(1.0, bx1 / w_px))
            y1 = max(0.0, min(1.0, by1 / h_px))
        elif "bbox" in item and item["bbox"] is not None:
            x0, y0, x1, y1 = [max(0.0, min(1.0, float(v))) for v in item["bbox"]]  # type: ignore[index]
        else:
            continue

        if x1 <= x0 + 1e-6 or y1 <= y0 + 1e-6:
            continue

        orient = snap_orientation_deg(float(item.get("orientation_deg", 0.0)))
        out.append(
            {
                "cls": cls_name,
                "cls_idx": PROSE_CLASS_TO_IDX[cls_name],
                "orientation_deg": orient,
                "orient_idx": ORIENTATION_TO_IDX[orient],
                "bbox": [x0, y0, x1, y1],
                "is_boilerplate": cls_name in BOILERPLATE_CLASSES,
            }
        )
    return out


def _draw_gaussian(
    heatmap_slice: torch.Tensor,
    cx: int,
    cy: int,
    radius_x: int,
    radius_y: Optional[int] = None,
) -> None:
    """In-place anisotropic 2D Gaussian splat onto a single `[H3, W3]` heatmap channel."""
    h3, w3 = heatmap_slice.shape
    rx = max(1, int(radius_x))
    ry = rx if radius_y is None else max(1, int(radius_y))
    sigma_x = max(0.8, rx / 2.0)
    sigma_y = max(0.8, ry / 2.0)
    y0 = max(0, cy - ry)
    y1 = min(h3, cy + ry + 1)
    x0 = max(0, cx - rx)
    x1 = min(w3, cx + rx + 1)
    if y0 >= y1 or x0 >= x1:
        return
    ys = torch.arange(y0, y1, dtype=torch.float32) - float(cy)
    xs = torch.arange(x0, x1, dtype=torch.float32) - float(cx)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    g = torch.exp(-(xx * xx) / (2.0 * sigma_x * sigma_x) - (yy * yy) / (2.0 * sigma_y * sigma_y))
    heatmap_slice[y0:y1, x0:x1] = torch.maximum(heatmap_slice[y0:y1, x0:x1], g)


def build_centernet_targets(
    batch_gt_boxes: Sequence[Sequence[Dict[str, object]]],
    h3: int,
    w3: int,
    content_hw_px: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Rasterize GT boxes into `/8` CenterNet heatmaps, box targets, and orientation indices.

    Aligns cell index ``floor(center_px / 8.0)`` with ``ProseLayoutHead`` cell center
    ``(idx + 0.5) * 8.0``, draws anisotropic elliptical Gaussians matching each box's
    aspect ratio, and populates ``reg_mask`` / ``reg_weights`` across the interior 3x3
    neighborhood around each box center so box regression stays accurate under +/-1 cell
    peak jitter.
    """
    bsz = len(batch_gt_boxes)
    num_cls = len(PROSE_CLASSES)
    heatmap = torch.zeros((bsz, num_cls, h3, w3), dtype=torch.float32)
    boxes_norm = torch.zeros((bsz, h3, w3, 4), dtype=torch.float32)
    orient_idx = torch.zeros((bsz, h3, w3), dtype=torch.long)
    pos_mask = torch.zeros((bsz, h3, w3), dtype=torch.bool)
    reg_mask = torch.zeros((bsz, h3, w3), dtype=torch.bool)
    reg_weights = torch.zeros((bsz, h3, w3), dtype=torch.float32)
    valid_mask = torch.zeros((bsz, 1, h3, w3), dtype=torch.bool)

    for b in range(bsz):
        h_px = float(content_hw_px[b, 0].item())
        w_px = float(content_hw_px[b, 1].item())
        h_valid = min(h3, max(1, int(math.ceil(h_px / 8.0))))
        w_valid = min(w3, max(1, int(math.ceil(w_px / 8.0))))
        valid_mask[b, 0, :h_valid, :w_valid] = True

        # Sort largest-area first so smaller boxes (e.g. page_number) take priority on shared cells
        parsed_boxes: List[Tuple[float, int, float, float, float, float, int, int, int]] = []
        for box in batch_gt_boxes[b]:
            cls_idx = int(box["cls_idx"])
            x0, y0, x1, y1 = [float(v) for v in box["bbox"]]  # type: ignore[index]
            cx = int(math.floor(((x0 + x1) * 0.5 * w_px) / 8.0))
            cy = int(math.floor(((y0 + y1) * 0.5 * h_px) / 8.0))
            cx = max(0, min(w_valid - 1, cx))
            cy = max(0, min(h_valid - 1, cy))
            o_idx = int(
                box.get(
                    "orient_idx",
                    ORIENTATION_TO_IDX[snap_orientation_deg(float(box.get("orientation_deg", 0)))],
                )
            )
            area = max(0.0, (x1 - x0) * (y1 - y0))
            parsed_boxes.append((area, cls_idx, x0, y0, x1, y1, cx, cy, o_idx))

        parsed_boxes.sort(key=lambda t: t[0], reverse=True)

        # Pass 1: heatmaps + interior 3x3 neighborhood regression supervision
        for _area, cls_idx, x0, y0, x1, y1, cx, cy, o_idx in parsed_boxes:
            bw_cells = max(1.0, (x1 - x0) * w_px / 8.0)
            bh_cells = max(1.0, (y1 - y0) * h_px / 8.0)
            rx = max(1, min(8, int(round(0.30 * bw_cells))))
            ry = max(1, min(6, int(round(0.30 * bh_cells))))
            _draw_gaussian(heatmap[b, cls_idx], cx, cy, rx, ry)
            heatmap[b, cls_idx, cy, cx] = 1.0

            box_t = torch.tensor([x0, y0, x1, y1], dtype=torch.float32)
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= h_valid:
                    continue
                ny_norm = ((ny + 0.5) * 8.0) / max(1.0, h_px)
                for dx in (-1, 0, 1):
                    nx = cx + dx
                    if nx < 0 or nx >= w_valid:
                        continue
                    if dx == 0 and dy == 0:
                        continue
                    nx_norm = ((nx + 0.5) * 8.0) / max(1.0, w_px)
                    if x0 < nx_norm < x1 and y0 < ny_norm < y1:
                        boxes_norm[b, ny, nx] = box_t
                        orient_idx[b, ny, nx] = o_idx
                        reg_mask[b, ny, nx] = True
                        reg_weights[b, ny, nx] = 0.5

        # Pass 2: exact box centers always take highest priority (weight = 1.0)
        for _area, _cls_idx, x0, y0, x1, y1, cx, cy, o_idx in parsed_boxes:
            boxes_norm[b, cy, cx] = torch.tensor([x0, y0, x1, y1], dtype=torch.float32)
            orient_idx[b, cy, cx] = o_idx
            pos_mask[b, cy, cx] = True
            reg_mask[b, cy, cx] = True
            reg_weights[b, cy, cx] = 1.0

    return {
        "heatmap": heatmap,
        "boxes_norm": boxes_norm,
        "orient_idx": orient_idx,
        "pos_mask": pos_mask,
        "reg_mask": reg_mask,
        "reg_weights": reg_weights,
        "valid_mask": valid_mask,
    }

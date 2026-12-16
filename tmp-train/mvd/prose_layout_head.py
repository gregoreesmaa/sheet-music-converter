"""Detached 11-class oriented ProseLayoutHead (<0.4M params) for UniOMR-v2/v3.

Consumes the `/8` backbone feature map `p3` (`p3.detach()`) and exact
`content_hw_px: Tensor[B, 2]` `(h_content_px, w_content_px)`.
Outputs CenterNet-style anchor-free heatmaps (`[B, 11, H3, W3]`, masked to
`-1e4` outside `(ceil(h_content_px/8), ceil(w_content_px/8))`), content-normalized
boxes (`[B, H3, W3, 4]` in `(x0, y0, x1, y1)` over `(w_content_px, h_content_px)`),
and orientation logits (`[B, H3, W3, 3]` over `{0, 90, 270}`).

All operations are strictly rank <= 4 for clean ONNX opset-17 / opset-19 export.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

PROSE_CLASSES: Tuple[str, ...] = (
    "title",
    "subtitle",
    "composer",
    "lyricist_arranger",
    "part_label",
    "section_header",
    "tempo_prose",
    "verbal_directive_comment",
    "copyright_footer",
    "lyric_block",
    "page_number",
)
PROSE_CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(PROSE_CLASSES)}
ORIENTATION_CLASSES: Tuple[int, ...] = (0, 90, 270)
ORIENTATION_TO_IDX: Dict[int, int] = {deg: i for i, deg in enumerate(ORIENTATION_CLASSES)}
BOILERPLATE_CLASSES = frozenset({"page_number"})
# Inverse-sqrt class balance weights (N_max / N_c)^0.5 clamped to [1.0, 2.5] across PROSE_CLASSES:
# (title, subtitle, composer, lyricist_arranger, part_label, section_header,
#  tempo_prose, verbal_directive_comment, copyright_footer, lyric_block, page_number)
DEFAULT_PROSE_CLASS_WEIGHTS: Tuple[float, ...] = (
    1.0,
    1.62,
    1.30,
    1.54,
    1.20,
    1.89,
    2.26,
    1.69,
    1.16,
    2.42,
    1.31,
)


class _ChannelLayerNorm2d(nn.Module):
    """Per-pixel channel LayerNorm (rank-4 ONNX-safe, invariant to spatial padding)."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class _DWResBlock(nn.Module):
    """Lightweight depthwise-separable residual block (rank <= 4 ONNX-safe)."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.dw = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.norm = _ChannelLayerNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.act(self.norm(self.pw(self.dw(x))))


class _AnisoStripResBlock(nn.Module):
    """Anisotropic horizontal + vertical strip residual block (rank <= 4 ONNX-safe).

    Captures wide horizontal text banners (title, subtitle, copyright_footer, tempo_prose)
    and tall 90/270-deg rotated vertical text regions (part_label, rotated pages) in a
    single lightweight depthwise-separable block.
    """

    def __init__(self, channels: int, kernel_size: int = 9, dilation: int = 2) -> None:
        super().__init__()
        pad = ((kernel_size - 1) // 2) * dilation
        self.dw_h = nn.Conv2d(
            channels,
            channels,
            kernel_size=(1, kernel_size),
            padding=(0, pad),
            dilation=(1, dilation),
            groups=channels,
            bias=False,
        )
        self.dw_v = nn.Conv2d(
            channels,
            channels,
            kernel_size=(kernel_size, 1),
            padding=(pad, 0),
            dilation=(dilation, 1),
            groups=channels,
            bias=False,
        )
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.norm = _ChannelLayerNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.act(self.norm(self.pw(self.dw_h(x) + self.dw_v(x))))


class ProseLayoutHead(nn.Module):
    """Detached 11-class oriented CenterNet-style layout head (<0.4M params).

    Parameter budget (default `in_channels=320, hidden_channels=160`):
      ~221k parameters (< 0.4M cap, < 0.9 MB FP32 / < 0.45 MB FP16 ONNX).
    """

    def __init__(
        self,
        in_channels: int = 320,
        hidden_channels: int = 160,
        num_classes: int = len(PROSE_CLASSES),
        num_orientations: int = len(ORIENTATION_CLASSES),
        detach_input: bool = True,
    ) -> None:
        super().__init__()
        if num_classes != len(PROSE_CLASSES):
            raise ValueError(f"Expected {len(PROSE_CLASSES)} prose classes, got {num_classes}")
        if num_orientations != len(ORIENTATION_CLASSES):
            raise ValueError(f"Expected {len(ORIENTATION_CLASSES)} orientation classes, got {num_orientations}")

        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.num_classes = int(num_classes)
        self.num_orientations = int(num_orientations)
        self.detach_input = bool(detach_input)

        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, self.hidden_channels, kernel_size=1, bias=False),
            _ChannelLayerNorm2d(self.hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.block1 = _DWResBlock(self.hidden_channels, kernel_size=3, dilation=1)
        self.block2 = _DWResBlock(self.hidden_channels, kernel_size=5, dilation=1)
        self.block3 = _AnisoStripResBlock(self.hidden_channels, kernel_size=9, dilation=2)
        self.block4 = _DWResBlock(self.hidden_channels, kernel_size=3, dilation=4)

        # Decoupled classification vs regression towers (prevents cls/box gradient conflict)
        self.hm_tower = _DWResBlock(self.hidden_channels, kernel_size=3, dilation=1)
        self.reg_tower = _DWResBlock(self.hidden_channels, kernel_size=3, dilation=1)

        self.heatmap_head = nn.Conv2d(self.hidden_channels, self.num_classes, kernel_size=1)
        self.box_head = nn.Conv2d(self.hidden_channels, 4, kernel_size=1)
        self.orient_head = nn.Conv2d(self.hidden_channels, self.num_orientations, kernel_size=1)

        # Focal-loss prior bias (~0.018 foreground probability at init; avoids step-1 neg_loss shock)
        nn.init.constant_(self.heatmap_head.bias, -4.0)
        nn.init.zeros_(self.box_head.bias)
        nn.init.zeros_(self.orient_head.bias)

    def _compute_outputs(
        self,
        p3: torch.Tensor,
        content_hw_px: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = p3.detach() if self.detach_input else p3
        bsz, _, h3, w3 = x.shape
        device = x.device
        dtype = x.dtype

        if content_hw_px is None:
            content_hw = torch.tensor([[h3 * 8.0, w3 * 8.0]], device=device, dtype=torch.float32).expand(bsz, 2)
        else:
            content_hw = content_hw_px.to(device=device, dtype=torch.float32)
            if content_hw.ndim == 1:
                content_hw = content_hw.unsqueeze(0).expand(bsz, 2)

        h_content_px = content_hw[:, 0].clamp(min=1.0)
        w_content_px = content_hw[:, 1].clamp(min=1.0)

        # Valid /8 grid bounds: (ceil(h_content_px / 8), ceil(w_content_px / 8))
        h_valid = torch.ceil(h_content_px / 8.0).clamp(min=1.0, max=float(h3)).to(torch.int64).view(bsz, 1, 1, 1)
        w_valid = torch.ceil(w_content_px / 8.0).clamp(min=1.0, max=float(w3)).to(torch.int64).view(bsz, 1, 1, 1)

        y_idx = torch.arange(h3, device=device, dtype=torch.int64).view(1, 1, h3, 1)
        x_idx = torch.arange(w3, device=device, dtype=torch.int64).view(1, 1, 1, w3)
        valid_mask = (y_idx < h_valid) & (x_idx < w_valid)  # [B, 1, H3, W3]

        feat = self.stem(x)
        feat = self.block1(feat)
        feat = self.block2(feat)
        feat = self.block3(feat)
        feat = self.block4(feat)

        hm_feat = self.hm_tower(feat)
        reg_feat = self.reg_tower(feat)

        raw_heatmap = self.heatmap_head(hm_feat)  # [B, 11, H3, W3]
        neg_fill = torch.full_like(raw_heatmap, -1e4)
        heatmap = torch.where(valid_mask, raw_heatmap, neg_fill)

        # Log-space anchor-free (dl, dt, dr, db) in /8 cells -> pixel coords -> normalize strictly by (w_content_px, h_content_px)
        # exp(clamp(z, -4.0, 4.5)) * 8.0 spans ~0.15 px to ~720 px per side with scale-invariant relative gradients.
        raw_ltrb = torch.exp(self.box_head(reg_feat).float().clamp(-4.0, 4.5)) * 8.0  # [B, 4, H3, W3] in px
        cx_px = (torch.arange(w3, device=device, dtype=torch.float32).view(1, 1, w3) + 0.5) * 8.0
        cy_px = (torch.arange(h3, device=device, dtype=torch.float32).view(1, h3, 1) + 0.5) * 8.0

        w_denom = w_content_px.view(bsz, 1, 1)
        h_denom = h_content_px.view(bsz, 1, 1)

        x0 = ((cx_px - raw_ltrb[:, 0, :, :]) / w_denom).clamp(0.0, 1.0)
        y0 = ((cy_px - raw_ltrb[:, 1, :, :]) / h_denom).clamp(0.0, 1.0)
        x1 = ((cx_px + raw_ltrb[:, 2, :, :]) / w_denom).clamp(0.0, 1.0)
        y1 = ((cy_px + raw_ltrb[:, 3, :, :]) / h_denom).clamp(0.0, 1.0)

        boxes_norm = torch.stack((x0, y0, x1, y1), dim=-1).to(dtype=dtype)  # [B, H3, W3, 4]
        valid_hw1 = valid_mask.squeeze(1).unsqueeze(-1)  # [B, H3, W3, 1]
        boxes_norm = torch.where(valid_hw1, boxes_norm, torch.zeros_like(boxes_norm))

        orient_logits = self.orient_head(reg_feat).permute(0, 2, 3, 1).contiguous()  # [B, H3, W3, 3]
        return heatmap, boxes_norm, orient_logits, valid_mask

    def forward(
        self,
        p3: torch.Tensor,
        content_hw_px: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        heatmap, boxes_norm, orient_logits, valid_mask = self._compute_outputs(p3, content_hw_px)
        return {
            "heatmap": heatmap,
            "boxes_norm": boxes_norm,
            "orient_logits": orient_logits,
            "valid_mask": valid_mask,
        }

    def forward_onnx_tuple(
        self,
        p3: torch.Tensor,
        content_hw_px: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tuple-output forward for static/dynamic ONNX export (`prose_layout_out`)."""
        heatmap, boxes_norm, orient_logits, _ = self._compute_outputs(p3, content_hw_px)
        return heatmap, boxes_norm, orient_logits


def decode_prose_boxes(
    heatmap: torch.Tensor,
    boxes_norm: torch.Tensor,
    orient_logits: torch.Tensor,
    score_thresh: Union[float, Sequence[float]] = 0.35,
    topk: int = 64,
    nms_iou: float = 0.45,
) -> List[List[Dict[str, object]]]:
    """Extract peak detections from `ProseLayoutHead` outputs via 3x3 max-pool peak picking + class-wise IoU NMS."""
    bsz, num_cls, h3, w3 = heatmap.shape
    if isinstance(score_thresh, (int, float)):
        per_cls_thresh = [float(score_thresh)] * num_cls
    else:
        per_cls_thresh = [float(v) for v in score_thresh]
        if len(per_cls_thresh) != num_cls:
            raise ValueError(
                f"Expected score_thresh sequence of length {num_cls}, got {len(per_cls_thresh)}"
            )
    min_thresh = min(per_cls_thresh) if per_cls_thresh else 0.0
    nms_iou_f = float(nms_iou)

    probs = torch.sigmoid(heatmap.float())
    # Mask out padded -1e4 cells explicitly (sigmoid(-1e4) == 0.0, kept exact)
    pooled = F.max_pool2d(probs, kernel_size=3, stride=1, padding=1)
    peaks = torch.where(probs == pooled, probs, torch.zeros_like(probs))

    results: List[List[Dict[str, object]]] = []
    max_dets = max(0, int(topk))
    k_cand = (
        min(max(max_dets * 4, max_dets), num_cls * h3 * w3)
        if nms_iou_f > 0.0
        else min(max_dets, num_cls * h3 * w3)
    )
    hw = h3 * w3
    for b in range(bsz):
        if max_dets == 0 or k_cand == 0:
            results.append([])
            continue
        flat = peaks[b].reshape(-1)
        scores, indices = torch.topk(flat, k=k_cand)
        rem_t = indices % hw
        cy_t = torch.div(rem_t, w3, rounding_mode="floor")
        cx_t = rem_t % w3
        cand_boxes = boxes_norm[b, cy_t, cx_t].float().detach().cpu().tolist()
        cand_orients = torch.argmax(orient_logits[b, cy_t, cx_t], dim=-1).detach().cpu().tolist()
        scores_list = scores.detach().cpu().tolist()
        indices_list = indices.detach().cpu().tolist()
        dets: List[Dict[str, object]] = []
        kept_by_cls: Dict[int, List[List[float]]] = {}
        for pos, (sc, idx) in enumerate(zip(scores_list, indices_list)):
            if sc < min_thresh:
                break
            cls_idx = idx // hw
            if sc < per_cls_thresh[cls_idx]:
                continue
            box = [float(v) for v in cand_boxes[pos]]
            if nms_iou_f > 0.0:
                kept = kept_by_cls.get(cls_idx)
                if kept and any(_box_iou_py(box, kb) >= nms_iou_f for kb in kept):
                    continue
                kept_by_cls.setdefault(cls_idx, []).append(box)
            cls_name = PROSE_CLASSES[cls_idx]
            orient_idx = int(cand_orients[pos])
            dets.append(
                {
                    "cls": cls_name,
                    "cls_idx": cls_idx,
                    "orientation_deg": ORIENTATION_CLASSES[orient_idx],
                    "bbox": box,
                    "conf": float(sc),
                    "is_boilerplate": cls_name in BOILERPLATE_CLASSES,
                }
            )
            if len(dets) >= max_dets:
                break
        results.append(dets)
    return results


def _generalized_box_iou_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Elementwise Generalized IoU loss ``1 - GIoU`` for `[N, 4]` `(x0, y0, x1, y1)` boxes."""
    px0, py0, px1, py1 = pred.unbind(dim=-1)
    tx0, ty0, tx1, ty1 = target.unbind(dim=-1)

    p_area = (px1 - px0).clamp(min=0.0) * (py1 - py0).clamp(min=0.0)
    t_area = (tx1 - tx0).clamp(min=0.0) * (ty1 - ty0).clamp(min=0.0)

    ix0 = torch.maximum(px0, tx0)
    iy0 = torch.maximum(py0, ty0)
    ix1 = torch.minimum(px1, tx1)
    iy1 = torch.minimum(py1, ty1)
    inter = (ix1 - ix0).clamp(min=0.0) * (iy1 - iy0).clamp(min=0.0)
    union = (p_area + t_area - inter).clamp(min=1e-7)
    iou = inter / union

    cx0 = torch.minimum(px0, tx0)
    cy0 = torch.minimum(py0, ty0)
    cx1 = torch.maximum(px1, tx1)
    cy1 = torch.maximum(py1, ty1)
    c_area = ((cx1 - cx0).clamp(min=0.0) * (cy1 - cy0).clamp(min=0.0)).clamp(min=1e-7)
    giou = iou - (c_area - union) / c_area
    return (1.0 - giou).clamp(min=0.0, max=2.0)


def compute_prose_layout_loss(
    out: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    box_weight: float = 2.0,
    orient_weight: float = 0.5,
    giou_weight: float = 1.0,
    l1_weight: float = 2.0,
    class_weights: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """CenterNet penalty-reduced focal loss + scale-invariant GIoU/L1 box loss + orientation CE loss."""
    heatmap = out["heatmap"].float()
    boxes_norm = out["boxes_norm"].float()
    orient_logits = out["orient_logits"].float()
    valid_mask = out["valid_mask"].float()  # [B, 1, H3, W3]

    gt_hm = targets["heatmap"].to(device=heatmap.device, dtype=torch.float32)
    gt_boxes = targets["boxes_norm"].to(device=heatmap.device, dtype=torch.float32)
    gt_orient = targets["orient_idx"].to(device=heatmap.device, dtype=torch.long)
    pos_mask = targets["pos_mask"].to(device=heatmap.device, dtype=torch.bool)  # [B, H3, W3]
    reg_mask = targets.get("reg_mask", pos_mask).to(device=heatmap.device, dtype=torch.bool)
    reg_weights_raw = targets.get("reg_weights")

    probs = torch.sigmoid(heatmap).clamp(1e-6, 1.0 - 1e-6)
    pos_inds = gt_hm.eq(1.0).float() * valid_mask
    neg_inds = gt_hm.lt(1.0).float() * valid_mask
    neg_weights = torch.pow(1.0 - gt_hm, 4.0)

    pos_loss = -torch.log(probs) * torch.pow(1.0 - probs, 2.0) * pos_inds
    if class_weights is not None:
        cw = class_weights.to(device=heatmap.device, dtype=torch.float32)
        num_cls = int(heatmap.shape[1])
        if cw.ndim == 1 and cw.numel() == num_cls:
            cw = cw.view(1, num_cls, 1, 1)
        elif not (cw.ndim == 4 and tuple(cw.shape) == (1, num_cls, 1, 1)):
            raise ValueError(
                f"Expected class_weights shape [{num_cls}] or [1, {num_cls}, 1, 1], got {tuple(cw.shape)}"
            )
        pos_loss = pos_loss * cw
    neg_loss = -torch.log(1.0 - probs) * torch.pow(probs, 2.0) * neg_weights * neg_inds
    num_pos = pos_inds.sum().clamp(min=1.0)
    hm_loss = (pos_loss.sum() + neg_loss.sum()) / num_pos

    if reg_mask.any():
        pred_b = boxes_norm[reg_mask]
        targ_b = gt_boxes[reg_mask]
        per_box_l1 = F.l1_loss(pred_b, targ_b, reduction="none").mean(dim=-1)
        per_box_giou = _generalized_box_iou_loss(pred_b, targ_b)
        per_box_orient = F.cross_entropy(orient_logits[reg_mask], gt_orient[reg_mask], reduction="none")
        if reg_weights_raw is not None:
            w = reg_weights_raw.to(device=heatmap.device, dtype=torch.float32)[reg_mask].clamp(min=1e-4)
            w_sum = w.sum().clamp(min=1e-4)
            l1_loss = (per_box_l1 * w).sum() / w_sum
            giou_loss = (per_box_giou * w).sum() / w_sum
            orient_loss = (per_box_orient * w).sum() / w_sum
        else:
            l1_loss = per_box_l1.mean()
            giou_loss = per_box_giou.mean()
            orient_loss = per_box_orient.mean()
        box_loss = float(giou_weight) * giou_loss + float(l1_weight) * l1_loss
    else:
        giou_loss = boxes_norm.sum() * 0.0
        l1_loss = boxes_norm.sum() * 0.0
        box_loss = boxes_norm.sum() * 0.0
        orient_loss = orient_logits.sum() * 0.0

    total_loss = hm_loss + float(box_weight) * box_loss + float(orient_weight) * orient_loss
    return {
        "total_loss": total_loss,
        "heatmap_loss": hm_loss,
        "box_loss": box_loss,
        "giou_loss": giou_loss,
        "l1_loss": l1_loss,
        "orient_loss": orient_loss,
    }


def _box_iou_py(a: List[float], b: List[float]) -> float:
    x0 = max(float(a[0]), float(b[0]))
    y0 = max(float(a[1]), float(b[1]))
    x1 = min(float(a[2]), float(b[2]))
    y1 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return inter / max(area_a + area_b - inter, 1e-9)


def compute_prose_recall_metrics(
    preds_batch: List[List[Dict[str, object]]],
    gt_batch: List[List[Dict[str, object]]],
    iou_thresh: float = 0.5,
) -> Dict[str, object]:
    """Compute overall and per-class Recall@IoU, Precision@IoU, orientation accuracy, and pn->comp confusions."""
    per_cls_gt: Dict[str, int] = {c: 0 for c in PROSE_CLASSES}
    per_cls_hit: Dict[str, int] = {c: 0 for c in PROSE_CLASSES}
    per_cls_agn_hit: Dict[str, int] = {c: 0 for c in PROSE_CLASSES}

    tot_gt = 0
    tot_pred = 0
    tot_cls_hit = 0
    tot_agn_hit = 0
    tot_pred_matched = 0
    orient_tot = 0
    orient_ok = 0
    pn_gt = 0
    pn_to_comp = 0
    nc_pages = 0
    nc_fp_pages = 0
    nc_fp_boxes = 0

    for preds, gts in zip(preds_batch, gt_batch):
        tot_pred += len(preds)
        if len(gts) == 0:
            nc_pages += 1
            if len(preds) > 0:
                nc_fp_pages += 1
                nc_fp_boxes += len(preds)
        sorted_preds = sorted(
            preds,
            key=lambda p: float(p.get("conf", 0.0)),
            reverse=True,
        )
        used_pred_agn: set[int] = set()
        used_pred_cls: set[int] = set()
        for gt in gts:
            cls_name = str(gt["cls"])
            gb = [float(v) for v in gt["bbox"]]  # type: ignore[index]
            gt_orient = int(gt.get("orientation_deg", 0))
            tot_gt += 1
            if cls_name in per_cls_gt:
                per_cls_gt[cls_name] += 1
            if cls_name == "page_number":
                pn_gt += 1

            best_same_iou = 0.0
            best_same_idx = -1
            best_agn_iou = 0.0
            best_agn_idx = -1
            for pi, p in enumerate(sorted_preds):
                pb = [float(v) for v in p["bbox"]]  # type: ignore[index]
                iv = _box_iou_py(gb, pb)
                if pi not in used_pred_cls and str(p["cls"]) == cls_name and iv > best_same_iou:
                    best_same_iou = iv
                    best_same_idx = pi
                if pi not in used_pred_agn and iv > best_agn_iou:
                    best_agn_iou = iv
                    best_agn_idx = pi

            if best_same_iou >= iou_thresh and best_same_idx >= 0:
                tot_cls_hit += 1
                used_pred_cls.add(best_same_idx)
                if cls_name in per_cls_hit:
                    per_cls_hit[cls_name] += 1
            if best_agn_iou >= iou_thresh and best_agn_idx >= 0:
                tot_agn_hit += 1
                if cls_name in per_cls_agn_hit:
                    per_cls_agn_hit[cls_name] += 1
                used_pred_agn.add(best_agn_idx)
                mp = sorted_preds[best_agn_idx]
                orient_tot += 1
                if int(mp.get("orientation_deg", 0)) == gt_orient:
                    orient_ok += 1
                if cls_name == "page_number" and str(mp["cls"]) == "composer":
                    pn_to_comp += 1
        tot_pred_matched += len(used_pred_agn)

    per_class_recall: Dict[str, float] = {}
    per_class_agn_recall: Dict[str, float] = {}
    for c in PROSE_CLASSES:
        if per_cls_gt[c] > 0:
            per_class_recall[c] = round(per_cls_hit[c] / per_cls_gt[c], 4)
            per_class_agn_recall[c] = round(per_cls_agn_hit[c] / per_cls_gt[c], 4)

    return {
        "n_gt": tot_gt,
        "n_pred": tot_pred,
        "class_aware_recall": round(tot_cls_hit / max(1, tot_gt), 4),
        "class_agnostic_recall": round(tot_agn_hit / max(1, tot_gt), 4),
        "precision": round(tot_pred_matched / max(1, tot_pred), 4),
        "orient_acc": round(orient_ok / max(1, orient_tot), 4) if orient_tot > 0 else 1.0,
        "pn_gt": pn_gt,
        "pn_to_comp": pn_to_comp,
        "nc_pages": nc_pages,
        "nc_fp_pages": nc_fp_pages,
        "nc_fp_boxes": nc_fp_boxes,
        "per_class_gt": {c: per_cls_gt[c] for c in PROSE_CLASSES if per_cls_gt[c] > 0},
        "per_class_recall": per_class_recall,
        "per_class_agn_recall": per_class_agn_recall,
    }

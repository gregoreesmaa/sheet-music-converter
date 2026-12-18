"""Decode NorthStar dev-v1 pages (117) with a UniOMR v2 checkpoint -> per-page MusicXML.

Mirrors the milestone-watch recipe: max-dim 1536, max-len 4096, grammar +
MTP-spec decoding, suppress-early-eos, oemer dewarp, bf16, cuDNN off; bekern -> MusicXML via
``dual_verifier.bekern_to_musicxml`` (Rust binary when present, else the
python fallback — per-page status tag records which).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import contextlib
import gc
import inspect
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from PIL import Image

import amp_utils
import band_tiler
import bar_kv_rewind
import bar_zoom_repair
import bekern_canon
import bekern_full
import decode_flags
import eval_northstar_runner as ns_runner
import eval_uni_suite31 as E
import ocr_bridge
import ocr_regions
import preprocess_dewarp
import prose_layout_head
import staff_space_norm
import struct_mbr
import uni_omr
from dual_verifier import (
    bekern_to_musicxml,
    bekern_to_musicxml_fallback,
    find_assembly_serialize_bin,
)

EMPTY_VALID_MUSICXML = ns_runner.EMPTY_VALID_MUSICXML
DEFAULT_LANDSCAPE_MIN_SHORT_EDGE = 1152
DEFAULT_LANDSCAPE_MAX_SCALE = 1.45
DEFAULT_EOS_RETRY_SCALE_FACTOR = 1.06
DEFAULT_EOS_RETRY_BEAM_SIZE = 2
EOS_RETRY_HARD_PENALTY = 1e9
DEFAULT_PROSE_SCORE_THRESH = 0.35
DEFAULT_PROSE_NMS_IOU = 0.45
AUTO_SAVE_BEKERN_SENTINEL = "__AUTO__"

_ABSTENTION_SPECIAL_TOKENS = frozenset(
    {
        "<bos>",
        "<eos>",
        "<pad>",
        "<sys>",
        "<schema:v1>",
        "<schema:v2>",
        "<schema:v2a>",
        "<schema:full>",
    }
)


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically via a sibling ``.tmp`` file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def shard_pages(
    pages: Sequence[Any],
    shard_idx: int = 0,
    num_shards: int = 1,
) -> list[Any]:
    """Deterministically partition ``pages`` across ``num_shards`` interleaved shards.

    Interleaved (strided) partitioning balances domain/complexity mix across shards
    (e.g. ``2x T4`` on Kaggle) while guaranteeing zero overlap and zero drops:
    the disjoint union over ``shard_idx in range(num_shards)`` equals ``pages``.
    """
    n_shards = int(num_shards)
    s_idx = int(shard_idx)
    if n_shards < 1:
        raise ValueError(f"--num-shards must be >= 1, got {num_shards}")
    if s_idx < 0 or s_idx >= n_shards:
        raise ValueError(f"--shard-idx must satisfy 0 <= shard_idx < num_shards ({n_shards}), got {shard_idx}")
    if n_shards == 1:
        return list(pages)
    return [p for idx, p in enumerate(pages) if (idx % n_shards) == s_idx]


def parse_page_ids_arg(raw: Optional[str]) -> Optional[set[str]]:
    """Parse ``--page-ids`` (comma-separated IDs or path to a file of page IDs)."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return set()
    p = Path(text)
    if p.is_file():
        ids: set[str] = set()
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for part in line.split(","):
                tok = part.strip()
                if tok:
                    ids.add(tok)
        return ids
    return {tok.strip() for tok in text.split(",") if tok.strip()}


def filter_pages_by_ids(
    pages: Sequence[Any],
    *,
    page_ids_arg: Optional[str],
    debug_subset: bool,
) -> list[Any]:
    """Filter manifest ``pages`` by ``--page-ids`` (requiring ``--debug-subset``)."""
    out = list(pages)
    if page_ids_arg is None:
        return out
    if not debug_subset:
        raise ValueError(
            "--page-ids requires --debug-subset to prevent partial runs from "
            "masquerading as full OMR-NorthStar evaluations."
        )
    wanted = parse_page_ids_arg(page_ids_arg)
    if not wanted:
        raise ValueError("--page-ids produced an empty page-id set.")
    filtered = [rec for rec in out if str(rec["page_id"]) in wanted]
    if not filtered:
        raise ValueError(
            f"--page-ids matched 0 pages in manifest (requested {len(wanted)} IDs)."
        )
    return filtered


def flags_json_path(pred_dir: Path, shard_idx: int = 0, num_shards: int = 1) -> Path:
    """Return the per-run or per-shard ``ns_infer_flags`` JSON path inside ``pred_dir``."""
    if int(num_shards) <= 1:
        return pred_dir / "ns_infer_flags.json"
    return pred_dir / f"ns_infer_flags.shard{int(shard_idx)}_of_{int(num_shards)}.json"


def ocr_summary_json_path(pred_dir: Path, shard_idx: int = 0, num_shards: int = 1) -> Path:
    """Return the per-run or per-shard ``ocr_regions_summary`` JSON path inside ``pred_dir``."""
    if int(num_shards) <= 1:
        return pred_dir / "ocr_regions_summary.json"
    return pred_dir / f"ocr_regions_summary.shard{int(shard_idx)}_of_{int(num_shards)}.json"


def ocr_page_json_path(pred_dir: Path, page_id: str) -> Path:
    """Return the per-page OCR regions JSON sidecar path inside ``pred_dir/ocr_regions/``."""
    return pred_dir / "ocr_regions" / f"{page_id}.ocr.json"


def resolve_save_bekern_path(
    pred_dir: Path,
    save_bekern_arg: Optional[str],
    shard_idx: int = 0,
    num_shards: int = 1,
) -> Optional[Path]:
    """Resolve ``--save-bekern`` to an output JSONL path (or ``None`` when disabled)."""
    if save_bekern_arg is None:
        return None
    if str(save_bekern_arg) == AUTO_SAVE_BEKERN_SENTINEL:
        if int(num_shards) <= 1:
            return pred_dir / "decoded_bekern.jsonl"
        return pred_dir / f"decoded_bekern.shard{int(shard_idx)}_of_{int(num_shards)}.jsonl"
    return Path(save_bekern_arg)


def load_bekern_jsonl(jsonl_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load pre-OCR ``decoded_bekern.jsonl`` rows keyed by ``page_id`` (last row wins)."""
    rows: Dict[str, Dict[str, Any]] = {}
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, 1):
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict) or "page_id" not in obj:
                raise ValueError(f"Invalid bekern JSONL row at {jsonl_path}:{line_no}: missing 'page_id'")
            rows[str(obj["page_id"])] = obj
    return rows


def _build_preprocess_cfg_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    """Snapshot image-preprocessing parameters into a JSON-serializable dict for OCR replay."""
    raw_decode_flag = bool(getattr(args, "raw_decode", False))
    land_min_h_cfg = (
        0
        if raw_decode_flag
        else int(getattr(args, "landscape_min_short_edge", DEFAULT_LANDSCAPE_MIN_SHORT_EDGE) or 0)
    )
    return {
        "max_dim": int(getattr(args, "max_dim", 1536)),
        "min_max_dim": int(getattr(args, "min_max_dim", 1280)),
        "landscape_min_short_edge": int(land_min_h_cfg),
        "area_budget": bool(getattr(args, "area_budget", False)),
        "area_budget_max_edge": int(getattr(args, "area_budget_max_edge", 2048) or 2048),
        "raw_decode": raw_decode_flag,
        "dewarp": bool(not raw_decode_flag),
        "use_dewarp_2d_3band": bool(getattr(args, "dewarp_2d_3band", False)),
        "use_crop_dark_borders": bool(getattr(args, "crop_dark_borders", False)),
        "use_router_pbt": bool(getattr(args, "router_percentile_border_thr", False)),
        "use_auto_bg_flat": bool(getattr(args, "auto_bg_flat", False)),
        "two_gear": bool(getattr(args, "two_gear", False)),
    }


def _pre_kwargs_from_preprocess_cfg(
    pre_cfg: Mapping[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Reconstruct ``_preprocess_page_image`` kwargs from a saved ``preprocess_cfg`` dict."""
    raw_decode_val = (
        bool(pre_cfg["raw_decode"])
        if "raw_decode" in pre_cfg
        else (not bool(pre_cfg.get("dewarp", True)))
    )
    max_dim_val = int(pre_cfg.get("max_dim", getattr(args, "max_dim", 1536)))
    min_max_dim_val = int(pre_cfg.get("min_max_dim", getattr(args, "min_max_dim", 1280)))
    area_budget_val = bool(pre_cfg.get("area_budget", getattr(args, "area_budget", False)))
    area_budget_max_edge_val = int(
        pre_cfg.get("area_budget_max_edge", getattr(args, "area_budget_max_edge", 2048)) or 2048
    )
    land_min_h_val = (
        0
        if raw_decode_val
        else int(
            pre_cfg.get(
                "landscape_min_short_edge",
                getattr(args, "landscape_min_short_edge", DEFAULT_LANDSCAPE_MIN_SHORT_EDGE),
            )
            or 0
        )
    )
    two_gear_val = bool(pre_cfg.get("two_gear", getattr(args, "two_gear", False)))
    replay_dec_args = SimpleNamespace(
        max_dim=max_dim_val,
        min_max_dim=min_max_dim_val,
        area_budget=area_budget_val,
        area_budget_max_edge=area_budget_max_edge_val,
        raw_decode=raw_decode_val,
    )
    return {
        "raw_decode": raw_decode_val,
        "use_crop_dark_borders": bool(pre_cfg.get("use_crop_dark_borders", False)),
        "use_router_pbt": bool(pre_cfg.get("use_router_pbt", False)),
        "use_auto_bg_flat": bool(pre_cfg.get("use_auto_bg_flat", False)),
        "use_gated_no_dewarp": False,
        "use_dewarp_2d_3band": bool(pre_cfg.get("use_dewarp_2d_3band", False)),
        "landscape_min_short_edge": land_min_h_val,
        "max_dim": max_dim_val,
        "min_max_dim": min_max_dim_val,
        "area_budget": area_budget_val,
        "area_budget_max_edge": area_budget_max_edge_val,
        "two_gear": two_gear_val,
        "dec_args": replay_dec_args,
        "pre_tensor": False,
    }


def has_prose_layout_head(model: Any) -> bool:
    """Return True when ``model.encoder.prose_layout_head`` is instantiated."""
    return getattr(getattr(model, "encoder", None), "prose_layout_head", None) is not None


def resolve_prose_layout_trained(
    model: Any,
    cfg: Any = None,
    meta: Optional[Mapping[str, Any]] = None,
) -> Optional[bool]:
    """Return explicit ``prose_layout_trained`` state when known, ``False`` if head absent, else ``None``."""
    if not has_prose_layout_head(model):
        return False
    if isinstance(meta, Mapping) and meta.get("prose_layout_trained") is not None:
        return bool(meta["prose_layout_trained"])
    m_flag = getattr(model, "prose_layout_trained", None)
    if m_flag is not None:
        return bool(m_flag)
    c_flag = getattr(cfg, "prose_layout_trained", None)
    if c_flag is not None:
        return bool(c_flag)
    return None


def _coerce_sys_y_norms(raw: Any) -> Optional[list[Any]]:
    """Normalize ``sys_y_norms`` / ``sys_y`` (Tensor, ndarray, or sequence) into a plain list."""
    if raw is None:
        return None
    if isinstance(raw, torch.Tensor):
        arr = raw.detach().float().cpu()
        if arr.ndim == 2 and arr.shape[0] == 1 and arr.shape[1] != 2:
            arr = arr.squeeze(0)
        elif arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr.squeeze(0)
        vals = arr.tolist()
    elif isinstance(raw, np.ndarray):
        arr_np = raw
        if arr_np.ndim == 2 and arr_np.shape[0] == 1 and arr_np.shape[1] != 2:
            arr_np = arr_np[0]
        elif arr_np.ndim == 3 and arr_np.shape[0] == 1:
            arr_np = arr_np[0]
        vals = arr_np.tolist()
    elif isinstance(raw, (list, tuple)):
        vals = list(raw)
    else:
        return None
    if not isinstance(vals, list) or not vals:
        return None
    return vals


def _estimate_sys_y_norms_from_image(
    img: Image.Image,
    n_systems: int = 0,
) -> Optional[list[Tuple[float, float]]]:
    """Fast (<1 ms) CPU horizontal ink-projection estimator for normalized system ``(y0, y1)`` bands.

    Used as a zero-extra-forward-pass fallback when the model/decoder does not expose
    explicit ``sys_y_norms`` in ``aux_out``.
    """
    if img is None:
        return None
    w_orig, h_orig = img.size
    if w_orig <= 0 or h_orig <= 0:
        return None
    target_w = min(w_orig, 256)
    target_h = max(16, int(round(h_orig * (float(target_w) / float(w_orig)))))
    gray_im = img.convert("L")
    if (target_w, target_h) != (w_orig, h_orig):
        gray_im = gray_im.resize((target_w, target_h), Image.Resampling.BILINEAR)
    arr = np.asarray(gray_im, dtype=np.float32) / 255.0
    h, w = arr.shape
    x_margin = max(int(round(w * 0.06)), int(math.ceil(w * 0.03)))
    x0 = min(x_margin, max(0, w // 4))
    x1 = max(x0 + 1, w - x0)
    y_margin = max(1, int(math.ceil(h * 0.03))) if h >= 20 else 0
    y_lo_mask = y_margin
    y_hi_mask = max(y_lo_mask + 1, h - y_margin)
    row_luma = arr[:, x0:x1].mean(axis=1)
    bg_luma = float(np.quantile(row_luma[y_lo_mask:y_hi_mask], 0.90))
    row_ink = np.clip(bg_luma - row_luma, 0.0, 1.0)
    if y_lo_mask > 0:
        row_ink[:y_lo_mask] = 0.0
    if y_hi_mask < h:
        row_ink[y_hi_mask:] = 0.0
    # 1D vertical box smoothing bridges white spaces between the 5 lines of a staff
    k_win = max(3, int(round(h * 0.025)))
    if k_win % 2 == 0:
        k_win += 1
    if h >= k_win:
        kernel = np.ones(k_win, dtype=np.float32) / float(k_win)
        row_ink = np.convolve(row_ink, kernel, mode="same")
        if y_lo_mask > 0:
            row_ink[:y_lo_mask] = 0.0
        if y_hi_mask < h:
            row_ink[y_hi_mask:] = 0.0
    peak = float(row_ink.max()) if h > 0 else 0.0

    bands: list[Tuple[float, float]] = []
    if peak >= 0.01:
        thr = max(0.01, 0.25 * peak)
        min_band_h = max(3, int(round(h * 0.015)))
        min_gap_h = max(2, int(round(h * 0.010)))
        active = row_ink >= thr
        in_band = False
        b_start = 0
        gap = min_gap_h
        for y in range(h):
            if active[y]:
                if not in_band:
                    if bands and gap < min_gap_h:
                        # Merge across tiny gap with previous band
                        b_start = int(round(bands.pop()[0] * h))
                    else:
                        b_start = y
                    in_band = True
                gap = 0
            else:
                if in_band:
                    if (y - b_start) >= min_band_h:
                        bands.append((float(b_start) / float(h), float(y) / float(h)))
                    in_band = False
                gap += 1
        if in_band and (h - b_start) >= min_band_h:
            bands.append((float(b_start) / float(h), 1.0))

    n_sys = int(n_systems or 0)
    if n_sys >= 1:
        while len(bands) > n_sys:
            # Merge the two adjacent bands with the smallest vertical gap (e.g. staves in one system)
            best_k = min(range(len(bands) - 1), key=lambda k: bands[k + 1][0] - bands[k][1])
            merged = (bands[best_k][0], bands[best_k + 1][1])
            bands[best_k : best_k + 2] = [merged]
        if not bands:
            # Uniform safe interior bands when page ink is very faint
            y_lo, y_hi = 0.10, 0.90
            step = (y_hi - y_lo) / float(n_sys)
            bands = [
                (round(y_lo + k * step + 0.1 * step, 4), round(y_lo + (k + 1) * step - 0.1 * step, 4))
                for k in range(n_sys)
            ]
        elif len(bands) < n_sys:
            y_lo = bands[0][0]
            y_hi = max(y_lo + 0.04 * n_sys, bands[-1][1])
            y_hi = min(0.98, y_hi)
            step = (y_hi - y_lo) / float(n_sys)
            bands = [
                (
                    max(0.0, round(y_lo + k * step, 4)),
                    min(1.0, round(y_lo + (k + 1) * step, 4)),
                )
                for k in range(n_sys)
            ]
    return bands if bands else None


def parse_prose_score_thresh(raw: Any) -> Union[float, list[float]]:
    """Parse ``--prose-score-thresh`` as a scalar float, 11-float CSV, or 11-float JSON list."""
    n_cls = len(prose_layout_head.PROSE_CLASSES)
    if raw is None:
        return float(DEFAULT_PROSE_SCORE_THRESH)
    if isinstance(raw, bool):
        raise ValueError(f"Invalid --prose-score-thresh boolean value: {raw!r}")
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite --prose-score-thresh: {raw!r}")
        return val
    if isinstance(raw, (list, tuple)):
        vals = [float(v) for v in raw]
        if len(vals) != n_cls:
            raise ValueError(
                f"--prose-score-thresh sequence must have length {n_cls} (PROSE_CLASSES), got {len(vals)}"
            )
        if any(not math.isfinite(v) for v in vals):
            raise ValueError(f"Non-finite value in --prose-score-thresh: {vals!r}")
        return vals
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return float(DEFAULT_PROSE_SCORE_THRESH)
        if s.startswith("["):
            parsed = json.loads(s)
            if not isinstance(parsed, list):
                raise ValueError(f"Expected JSON list for --prose-score-thresh, got {type(parsed).__name__}")
            return parse_prose_score_thresh(parsed)
        if "," in s:
            parts = [p.strip() for p in s.split(",") if p.strip()]
            return parse_prose_score_thresh([float(p) for p in parts])
        val = float(s)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite --prose-score-thresh: {raw!r}")
        return val
    raise ValueError(f"Unsupported --prose-score-thresh type {type(raw).__name__}: {raw!r}")


def extract_prose_peaks_raw(
    cand: Mapping[str, Any],
    *,
    score_thresh: float = 0.05,
    topk: int = 128,
) -> Optional[list[Dict[str, Any]]]:
    """Extract top-``topk`` raw ``ProseLayoutHead`` peaks (pre-NMS, ``score_thresh=0.05``) for CPU HPO replay.

    Returns ``None`` when neither ``prose_layout_out`` nor ``prose_bands`` is present in ``cand``.
    Does NOT suppress peaks on empty-abstention / NC pages so Stage-1 threshold calibration can
    enforce ``nc_fp_boxes == 0``.
    """
    prose_bands = cand.get("prose_bands")
    if isinstance(prose_bands, list) and prose_bands:
        all_peaks: list[Dict[str, Any]] = []
        for entry in prose_bands:
            p_out = entry.get("prose_layout_out")
            y_rng = entry.get("y_range_norm")
            if not isinstance(p_out, Mapping) or y_rng is None:
                continue
            by0, by1 = float(y_rng[0]), float(y_rng[1])
            span_y = by1 - by0
            dets = prose_layout_head.decode_prose_boxes(
                p_out["heatmap"],
                p_out["boxes_norm"],
                p_out["orient_logits"],
                score_thresh=float(score_thresh),
                topk=int(topk),
                nms_iou=0.0,
            )[0]
            for d in dets:
                bx0, ly0, bx1, ly1 = [float(v) for v in d["bbox"]]
                py0 = max(0.0, min(1.0, by0 + ly0 * span_y))
                py1 = max(0.0, min(1.0, by0 + ly1 * span_y))
                item = dict(d)
                item["bbox"] = [max(0.0, min(1.0, bx0)), py0, max(0.0, min(1.0, bx1)), py1]
                all_peaks.append(item)
        all_peaks.sort(key=lambda x: -float(x.get("conf", 0.0)))
        return all_peaks[: int(topk)]

    prose_out = cand.get("prose_layout_out")
    if isinstance(prose_out, Mapping):
        dets = prose_layout_head.decode_prose_boxes(
            prose_out["heatmap"],
            prose_out["boxes_norm"],
            prose_out["orient_logits"],
            score_thresh=float(score_thresh),
            topk=int(topk),
            nms_iou=0.0,
        )[0]
        return [dict(d) for d in dets]
    return None


def extract_page_ocr_regions(
    cand: Mapping[str, Any],
    *,
    tokens: Sequence[str],
    score_thresh: Union[float, Sequence[float]] = DEFAULT_PROSE_SCORE_THRESH,
    topk: int = 64,
    nms_iou: float = DEFAULT_PROSE_NMS_IOU,
    suppress_on_empty_abstain: bool = True,
    sys_y_norms: Optional[Sequence[Any]] = None,
) -> list[Dict[str, Any]]:
    """Decode ``ProseLayoutHead`` outputs captured during encoding into ``ocr_regions[]``.

    Supports both Gear-1 single-pass (``cand["prose_layout_out"]``) and Gear-2
    multi-band (``cand["prose_bands"]``) outputs with zero extra backbone passes,
    and forwards ``sys_y_norms`` into ``ocr_regions.emit_ocr_regions`` so Layer-3
    text spans receive real pixel bboxes (``is_dummy_bbox=False``).

    When ``suppress_on_empty_abstain`` is True (default) and ``is_empty_abstention(tokens)``
    holds (no musical content / NC-abstained page), suppresses unanchored
    ``ProseLayoutHead`` boxes and returns ``[]``.
    """
    if suppress_on_empty_abstain and is_empty_abstention(tokens):
        return []
    eff_sys_y = _coerce_sys_y_norms(sys_y_norms)
    if eff_sys_y is None:
        eff_sys_y = _coerce_sys_y_norms(cand.get("sys_y_norms"))
    if eff_sys_y is None:
        eff_sys_y = _coerce_sys_y_norms(cand.get("sys_y"))

    prose_bands = cand.get("prose_bands")
    if isinstance(prose_bands, list) and prose_bands:
        band_entries: list[Dict[str, Any]] = []
        for entry in prose_bands:
            p_out = entry.get("prose_layout_out")
            y_rng = entry.get("y_range_norm")
            if not isinstance(p_out, Mapping) or y_rng is None:
                continue
            dets = prose_layout_head.decode_prose_boxes(
                p_out["heatmap"],
                p_out["boxes_norm"],
                p_out["orient_logits"],
                score_thresh=score_thresh,
                topk=int(topk),
                nms_iou=float(nms_iou),
            )[0]
            band_entries.append({"y_range_norm": list(y_rng), "boxes": dets})
        return ocr_regions.emit_ocr_regions(
            band_entries,
            tokens=tokens,
            sys_y_norms=eff_sys_y,
        )

    prose_out = cand.get("prose_layout_out")
    if isinstance(prose_out, Mapping):
        dets = prose_layout_head.decode_prose_boxes(
            prose_out["heatmap"],
            prose_out["boxes_norm"],
            prose_out["orient_logits"],
            score_thresh=score_thresh,
            topk=int(topk),
            nms_iou=float(nms_iou),
        )[0]
        return ocr_regions.emit_ocr_regions(
            dets,
            tokens=tokens,
            content_hw_px=prose_out.get("content_hw_px"),
            sys_y_norms=eff_sys_y,
        )
    if eff_sys_y is not None:
        return ocr_regions.emit_ocr_regions([], tokens=tokens, sys_y_norms=eff_sys_y)
    return []


def summarize_ocr_regions(
    page_ocr_regions: Mapping[str, Sequence[Mapping[str, Any]]],
) -> Dict[str, Any]:
    """Compute aggregate ``ocr_regions`` telemetry across evaluated pages."""
    n_pages = len(page_ocr_regions)
    n_pages_with_regions = 0
    total_regions = 0
    rotated_count = 0
    boilerplate_count = 0
    anchored_count = 0
    per_class_counts: Dict[str, int] = {}
    for regions in page_ocr_regions.values():
        if regions:
            n_pages_with_regions += 1
        total_regions += len(regions)
        for r in regions:
            cls_name = str(r.get("cls", "unknown"))
            per_class_counts[cls_name] = per_class_counts.get(cls_name, 0) + 1
            if int(r.get("orientation_deg", 0) or 0) in (90, 270):
                rotated_count += 1
            if bool(r.get("is_boilerplate", False)):
                boilerplate_count += 1
            if r.get("musical_anchor") is not None:
                anchored_count += 1
    return {
        "n_pages": int(n_pages),
        "n_pages_with_regions": int(n_pages_with_regions),
        "total_regions": int(total_regions),
        "mean_regions_per_page": round(float(total_regions) / float(max(1, n_pages)), 4),
        "rotated_region_count": int(rotated_count),
        "boilerplate_region_count": int(boilerplate_count),
        "anchored_region_count": int(anchored_count),
        "per_class_counts": {k: per_class_counts[k] for k in sorted(per_class_counts)},
    }


def write_page_ocr_regions(
    pred_dir: Path,
    page_id: str,
    regions: Sequence[Mapping[str, Any]],
) -> Path:
    """Atomically write a per-page ``<pred_dir>/ocr_regions/<page_id>.ocr.json`` sidecar."""
    out_path = ocr_page_json_path(pred_dir, page_id)
    payload = {
        "page_id": str(page_id),
        "n_regions": len(regions),
        "ocr_regions": [dict(r) for r in regions],
    }
    _atomic_write_text(out_path, json.dumps(payload, indent=2))
    return out_path


def _count_export_tags(
    page_flags: Mapping[str, Mapping[str, Any]],
    page_ids: Optional[Sequence[str]] = None,
) -> Tuple[int, int, int, int]:
    """Reconstruct ``(n_ok_rust, n_ok_empty, n_ok_py, n_fail)`` from ``page_flags``."""
    n_rust = n_empty = n_py = n_fail = 0
    items = (
        (page_flags[pid] for pid in page_ids if pid in page_flags)
        if page_ids is not None
        else page_flags.values()
    )
    for pf in items:
        et = pf.get("export_tag")
        if et == "ok-rust":
            n_rust += 1
        elif et == "ok-empty-abstain":
            n_empty += 1
        elif et == "ok-py-fallback":
            n_py += 1
        elif et is not None:
            n_fail += 1
    return n_rust, n_empty, n_py, n_fail


def is_empty_abstention(tokens: Sequence[str]) -> bool:
    """Return True when decoded tokens contain no musical content (clean abstention).

    Strips special/structural tags (``<bos>``, ``<eos>``, ``<pad>``, ``<sys>``,
    ``<schema:*>``) and whitespace. Any note, rest, bar-rest, barline, header,
    or Layer 0/1/2/3 tag (e.g. ``<multirest>``, ``<part>``, ``<harm>``) counts
    as non-empty so rest-only or structural hallucinations are NOT masked as
    abstention.
    """
    for tok in tokens:
        t = str(tok).strip()
        if not t:
            continue
        if t in _ABSTENTION_SPECIAL_TOKENS:
            continue
        return False
    return True


def count_note_tokens(tokens: Sequence[str]) -> int:
    """Count pitched/unpitched notehead tokens (excludes rests, bar-rests, and structural tags)."""
    return sum(1 for t in tokens if t in decode_flags.NOTEHEAD_TOKENS)


def upscale_landscape_short_edge(
    img: Image.Image,
    *,
    min_short_edge: int = DEFAULT_LANDSCAPE_MIN_SHORT_EDGE,
    max_long_edge: int = 2048,
    max_scale: float = DEFAULT_LANDSCAPE_MAX_SCALE,
) -> Tuple[Image.Image, bool]:
    """Proportionally upscale low-resolution landscape pages (``W > H`` and ``H < min_short_edge``).

    Portrait/square pages (``W <= H``), landscape pages already meeting ``min_short_edge``,
    and disabled calls (``min_short_edge <= 0``) are returned untouched with ``False``.
    Scale ratio is capped at ``max_scale`` (default ``1.45x``) so tiny phone photos are not
    over-blurred, and dimensions are rounded to multiples of 16 and capped at ``max_long_edge``
    so extreme panoramic strips cannot blow up VRAM.
    """
    floor_h = int(min_short_edge or 0)
    if floor_h <= 0:
        return img, False
    orig_w, orig_h = img.size
    if orig_w <= orig_h or orig_h <= 0 or orig_h >= floor_h:
        return img, False
    ceiling = max(floor_h, int(max_long_edge or 2048))
    scale = float(floor_h) / float(orig_h)
    scale_cap = float(max_scale) if (max_scale is not None and float(max_scale) > 0.0) else None
    if scale_cap is not None:
        if scale_cap <= 1.0:
            return img, False
        scale = min(scale, scale_cap)
    raw_w = float(orig_w) * scale
    raw_h = float(orig_h) * scale
    if raw_w > float(ceiling):
        scale = float(ceiling) / float(orig_w)
        raw_w = float(ceiling)
        raw_h = float(orig_h) * scale
    target_w = uni_omr._round_mult16(raw_w, min_val=16, max_val=ceiling)
    target_h = uni_omr._round_mult16(raw_h, min_val=16, max_val=ceiling)
    if scale_cap is not None:
        max_w_cap = max(16, (int(math.floor(float(orig_w) * scale_cap)) // 16) * 16)
        max_h_cap = max(16, (int(math.floor(float(orig_h) * scale_cap)) // 16) * 16)
        target_w = min(target_w, max_w_cap)
        target_h = min(target_h, max_h_cap)
    if target_h <= orig_h and target_w <= orig_w:
        return img, False
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    return rgb.resize((target_w, target_h), Image.Resampling.LANCZOS), True


def prepare_eval_pil(
    work_rgb: Image.Image,
    *,
    max_dim: int,
    min_max_dim: int = 0,
    area_budget: bool = False,
    max_edge: int = 2048,
    landscape_min_short_edge: int = DEFAULT_LANDSCAPE_MIN_SHORT_EDGE,
    landscape_max_scale: float = DEFAULT_LANDSCAPE_MAX_SCALE,
    raw_decode: bool = False,
) -> Tuple[Image.Image, bool]:
    """Resize a page image for evaluation, applying landscape short-edge upscaling when active."""
    if not raw_decode and int(landscape_min_short_edge or 0) > 0:
        up_im, did_up = upscale_landscape_short_edge(
            work_rgb,
            min_short_edge=int(landscape_min_short_edge),
            max_long_edge=max(int(max_dim), int(max_edge)),
            max_scale=float(landscape_max_scale),
        )
        if did_up:
            return up_im, True
    pil_im = uni_omr._resize_fullpage_pil(
        work_rgb,
        int(max_dim),
        min_max_dim=int(min_max_dim),
        area_budget=bool(area_budget),
        max_edge=int(max_edge),
    )
    return pil_im, False


# TEMPORARY-BAND-AID(root-cause: pre-v6_r2/iter35 early-EOS collapse on multi-system pages, sunset: iter35)
def prepare_eos_retry_pil(
    pil_im: Image.Image,
    *,
    scale_factor: float = DEFAULT_EOS_RETRY_SCALE_FACTOR,
    max_edge: int = 2048,
) -> Image.Image:
    """Produce a scale-jittered RGB view for ``eos_retry`` so it escapes greedy mode-collapse.

    Resizes ``pil_im`` by ``scale_factor`` (default ``1.06``; falls back to ``0.94`` if
    upscaling would clamp to identical dimensions under ``max_edge``), rounded to
    multiples of 16 while preserving aspect ratio.
    """
    orig_w, orig_h = pil_im.size
    if orig_w <= 0 or orig_h <= 0:
        return pil_im
    ceiling = max(orig_w, orig_h, int(max_edge or 2048))
    sf_primary = float(scale_factor)
    sf_fallback = 0.94 if sf_primary >= 1.0 else 1.06
    factors = [sf_primary]
    if abs(sf_fallback - sf_primary) > 1e-6:
        factors.append(sf_fallback)
    rgb = pil_im if pil_im.mode == "RGB" else pil_im.convert("RGB")
    for sf in factors:
        if not math.isfinite(sf) or sf <= 0.0:
            continue
        raw_w = float(orig_w) * sf
        raw_h = float(orig_h) * sf
        long_raw = max(raw_w, raw_h)
        if long_raw > float(ceiling):
            shrink = float(ceiling) / long_raw
            raw_w *= shrink
            raw_h *= shrink
        target_w = uni_omr._round_mult16(raw_w, min_val=16, max_val=ceiling)
        target_h = uni_omr._round_mult16(raw_h, min_val=16, max_val=ceiling)
        if (target_w, target_h) != (orig_w, orig_h):
            return rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)
    return rgb


def is_valid_two_gear_cand(cand: Mapping[str, Any]) -> bool:
    """Return True when a multi-band Gear-2 decode produced valid musical output."""
    used_tg = bool(cand.get("used_two_gear", False))
    if not used_tg:
        tg_meta = cand.get("two_gear_meta")
        if isinstance(tg_meta, Mapping):
            used_tg = bool(int(tg_meta.get("n_bands", 1) or 1) > 1)
    if not used_tg:
        return False
    toks = cand.get("toks") or ()
    if not toks or is_empty_abstention(toks):
        return False
    if int(cand.get("emitted_sys", 0) or 0) <= 0:
        return False
    return True


# TEMPORARY-BAND-AID(root-cause: pre-v6_r2/iter35 early-EOS collapse on multi-system pages, sunset: iter35)
def should_trigger_eos_retry(
    cand: Mapping[str, Any],
    *,
    min_frac: float = 0.15,
) -> bool:
    """Return True when a clean-EOS musical decode dropped >=1 final system vs ``sys_count_pred``.

    Strict NC safety invariants (24/24 NC MUST stay 0.0% NMHR):
      - Never overwrites a valid multi-band Gear-2 decode (``used_two_gear`` /
        ``n_bands > 1``) with a single-pass ``1536px`` retry.
      - Requires ``hit_eos is True`` (never retry max_len-truncated runs).
      - Requires ``emitted_sys >= 1``, ``not is_empty_abstention(toks)``, and
        ``count_note_tokens(toks) > 0`` (clean NC abstentions or rest-only pages
        NEVER trigger retry).
      - Requires ``sys_count_pred >= 2.0``.
      - Fires iff:
          (a) ``emitted_sys < round(sys_count_pred) - 1`` (severe drop, e.g.
              ``percussion-03`` 2 vs 5.0), OR
          (b) ``emitted_sys == floor(sys_count_pred) - 1`` with high
              ``sys_count_pred`` confidence ``(sys_count_pred - floor(sys_count_pred)) >= min_frac``
              and ``floor(sys_count_pred) >= 2`` (dropped final system, e.g.
              ``joplin-maple-leaf`` 2 vs 3.26).
    """
    if is_valid_two_gear_cand(cand):
        return False
    if not bool(cand.get("hit_eos", False)):
        return False
    toks = cand.get("toks") or ()
    if is_empty_abstention(toks):
        return False
    if count_note_tokens(toks) <= 0:
        return False
    p_raw = cand.get("sys_count_pred")
    if p_raw is None:
        pf = cand.get("pf")
        if isinstance(pf, Mapping):
            p_raw = pf.get("sys_count_pred")
    if p_raw is None:
        return False
    p_sys = float(p_raw)
    if not math.isfinite(p_sys) or p_sys < 2.0:
        return False
    e_sys = int(cand.get("emitted_sys", 0) or 0)
    if e_sys < 1:
        return False
    if e_sys < int(round(p_sys)) - 1:
        return True
    fl = int(math.floor(p_sys))
    if fl >= 2 and e_sys == fl - 1 and (p_sys - float(fl)) >= float(min_frac):
        return True
    return False


# TEMPORARY-BAND-AID(root-cause: pre-v6_r2/iter35 early-EOS collapse on multi-system pages, sunset: iter35)
def build_eos_retry_dec_args(
    dec_args: Any,
    *,
    retry_eos_penalty: float = 20.0,
    hard_suppress_eos: bool = False,
    beam_size: int = DEFAULT_EOS_RETRY_BEAM_SIZE,
    scale_factor: float = DEFAULT_EOS_RETRY_SCALE_FACTOR,
) -> SimpleNamespace:
    """Clone ``dec_args`` with stronger early-EOS penalty and trajectory diversity for sys-recovery retry.

    Combines stronger ``<eos>`` penalty (``1e9`` when ``hard_suppress_eos=True``) with
    ``beam_size`` (default 2) and ``eos_retry_scale_factor`` (default 1.06 resize jitter)
    so the retry explores a genuinely distinct decode trajectory instead of repeating the
    identical greedy mode-collapse.
    """
    cloned = SimpleNamespace(**vars(dec_args))
    cloned.suppress_early_eos = True
    eff_penalty = max(
        float(getattr(dec_args, "eos_penalty", 8.0)) * 2.5,
        float(retry_eos_penalty),
    )
    if hard_suppress_eos:
        eff_penalty = max(eff_penalty, float(EOS_RETRY_HARD_PENALTY))
    cloned.eos_penalty = eff_penalty
    cloned.eos_min_sys_gap = 1
    cloned.eos_min_tokens_per_sys = 0
    cloned.beam_size = max(1, int(beam_size))
    cloned.eos_retry_scale_factor = float(scale_factor)
    return cloned


# TEMPORARY-BAND-AID(root-cause: pre-v6_r2/iter35 early-EOS collapse on multi-system pages, sunset: iter35)
def should_adopt_eos_retry(
    orig_cand: Mapping[str, Any],
    retry_cand: Mapping[str, Any],
) -> bool:
    """Adopt an ``<eos>``-penalized retry only when it cleanly recovers musical system(s).

    Rejects retries that:
      - fail to hit ``<eos>`` (max_len truncation),
      - abstain or fail to increase ``emitted_sys``,
      - overshoot ``ceil(sys_count_pred) + 1`` systems, or
      - fail to add strictly more pitched/unpitched notes (blocks rest-only hallucinations).
    """
    if not bool(retry_cand.get("hit_eos", False)):
        return False
    retry_toks = retry_cand.get("toks") or ()
    if is_empty_abstention(retry_toks):
        return False
    orig_sys = int(orig_cand.get("emitted_sys", 0) or 0)
    retry_sys = int(retry_cand.get("emitted_sys", 0) or 0)
    if retry_sys <= orig_sys:
        return False
    p_raw = orig_cand.get("sys_count_pred")
    if p_raw is not None:
        p_sys = float(p_raw)
        if math.isfinite(p_sys) and p_sys > 0.0:
            if retry_sys > int(math.ceil(p_sys)) + 1:
                return False
    orig_toks = orig_cand.get("toks") or ()
    if count_note_tokens(retry_toks) <= count_note_tokens(orig_toks):
        return False
    return True


def export_page_musicxml(
    hyp_toks: Sequence[str],
    out_xml: Path,
    *,
    rust_avail: bool,
    exporter: Optional[Callable[[Sequence[str]], Optional[str]]] = None,
    export_info: Optional[Dict[str, Any]] = None,
    skip_dup_sys_trunc: bool = False,
    allow_py_fallback: bool = True,
) -> str:
    """Export one page's decoded beKern tokens to MusicXML on disk.

    Clean empty-beKern abstentions write ``EMPTY_VALID_MUSICXML`` (valid
    MusicXML 3.1 with 0 notes and 0 measures) and return ``"ok-empty-abstain"``
    so negative-control pages are scored conclusively rather than marked
    ``missing`` / ``INCONCLUSIVE``.

    When using the default exporter with ``rust_avail=True``, calls Rust
    strictly (``use_fallback=False``) first and only falls back to Python
    (returning ``"ok-py-fallback"``) if Rust fails — never mislabeling a
    Python fallback as ``"ok-rust"``.

    When ``export_info`` is provided, populates ``decode_warnings`` and
    ``rust_empty_after_lenient`` from ``assembly-serialize --lenient`` stderr.
    """
    if export_info is not None:
        export_info["decode_warnings"] = {
            "malformed_headers": 0,
            "unclosed_spans": 0,
            "orphan_closers": 0,
            "skipped_tokens": 0,
        }
        export_info["rust_empty_after_lenient"] = False
    if is_empty_abstention(hyp_toks):
        _atomic_write_text(out_xml, EMPTY_VALID_MUSICXML)
        return "ok-empty-abstain"
    if exporter is not None:
        xml_text = exporter(hyp_toks)
        if xml_text and xml_text.strip():
            _atomic_write_text(out_xml, xml_text)
            return "ok-rust" if rust_avail else "ok-py-fallback"
        out_xml.unlink(missing_ok=True)
        return "fail"
    if rust_avail:
        w_info: Dict[str, Any] = {}
        xml_text = bekern_to_musicxml(
            hyp_toks,
            use_fallback=False,
            warnings_out=w_info,
            skip_dup_sys_trunc=skip_dup_sys_trunc,
        )
        if export_info is not None:
            export_info["decode_warnings"] = dict(w_info.get("decode_warnings") or export_info["decode_warnings"])
            export_info["rust_empty_after_lenient"] = bool(w_info.get("rust_empty_after_lenient", False))
        if xml_text and xml_text.strip():
            _atomic_write_text(out_xml, xml_text)
            return "ok-rust"
    if not allow_py_fallback:
        out_xml.unlink(missing_ok=True)
        return "fail"
    xml_text = bekern_to_musicxml_fallback(hyp_toks)
    if xml_text and xml_text.strip():
        _atomic_write_text(out_xml, xml_text)
        return "ok-py-fallback"
    out_xml.unlink(missing_ok=True)
    return "fail"


def resolve_max_sys_overrun(raw: Optional[int]) -> Optional[int]:
    """Normalize ``--max-sys-overrun``: ``None`` or ``< 0`` disables the guard."""
    if raw is None:
        return None
    val = int(raw)
    return None if val < 0 else val


def resolve_header_staff_cap_margin(raw: Optional[int]) -> Optional[int]:
    """Normalize ``--header-staff-cap-margin``: ``None`` or ``< 0`` disables the cap."""
    if raw is None:
        return None
    val = int(raw)
    return None if val < 0 else val


@contextlib.contextmanager
def override_eval_max_mem_tokens(
    model: Any,
    cfg: Any,
    max_mem_tokens: Optional[int],
) -> Iterator[None]:
    """Temporarily override ``cfg.max_mem_tokens``, ``model.cfg.max_mem_tokens``,
    and the model router's ``max_mem_tokens`` budget during eval.

    When ``max_mem_tokens`` is ``None`` or ``<= 0``, cleanly no-ops and keeps
    the checkpoint's original values.
    """
    if max_mem_tokens is None or int(max_mem_tokens) <= 0:
        yield
        return
    val = int(max_mem_tokens)
    saved: list[Tuple[Any, int]] = []
    seen_ids: set[int] = set()
    for obj in (cfg, getattr(model, "cfg", None)):
        if obj is not None and id(obj) not in seen_ids and hasattr(obj, "max_mem_tokens"):
            seen_ids.add(id(obj))
            saved.append((obj, int(getattr(obj, "max_mem_tokens"))))
    with E.override_max_mem_tokens(model, val):
        for obj, _ in saved:
            setattr(obj, "max_mem_tokens", val)
        try:
            yield
        finally:
            for obj, orig in saved:
                setattr(obj, "max_mem_tokens", orig)


@contextlib.contextmanager
def override_eval_mode_gate_thresh(
    model: Any,
    cfg: Any,
    mode_gate_thresh: Optional[float],
) -> Iterator[None]:
    """Temporarily override ``cfg.mode_gate_conf_thresh`` and ``model.cfg.mode_gate_conf_thresh`` during eval.

    When ``mode_gate_thresh`` is ``None``, cleanly no-ops and keeps the
    checkpoint's original value. Values like ``0.0`` are valid overrides
    (disabling ``text_mode_gate`` masking).
    """
    if mode_gate_thresh is None:
        yield
        return
    val = float(mode_gate_thresh)
    saved: list[Tuple[Any, bool, Any]] = []
    seen_ids: set[int] = set()
    for obj in (cfg, getattr(model, "cfg", None)):
        if obj is not None and id(obj) not in seen_ids:
            seen_ids.add(id(obj))
            had_attr = hasattr(obj, "mode_gate_conf_thresh")
            saved.append((obj, had_attr, getattr(obj, "mode_gate_conf_thresh", None)))
    for obj, _, _ in saved:
        setattr(obj, "mode_gate_conf_thresh", val)
    try:
        yield
    finally:
        for obj, had_attr, orig in saved:
            if had_attr:
                setattr(obj, "mode_gate_conf_thresh", orig)
            else:
                delattr(obj, "mode_gate_conf_thresh")


def build_ns_flags_summary(
    page_flags: Mapping[str, Mapping[str, Any]],
    *,
    n_pages: int,
    n_ok_rust: int,
    n_ok_empty: int,
    n_ok_py: int,
    n_fail: int,
    max_len: int,
    mbr_enabled: bool = False,
    mbr_triggered_count: Optional[int] = None,
    mbr_swapped_count: Optional[int] = None,
    max_sys_overrun: Optional[int] = None,
    header_staff_cap_margin: Optional[int] = None,
    max_mem_tokens: Optional[int] = None,
    mode_gate_thresh: Optional[float] = None,
    ocr_regions_enabled: bool = False,
    ocr_regions_telemetry: Optional[Mapping[str, Any]] = None,
    ocr_bridge_backend: str = "none",
    bar_zoom_repair_enabled: bool = False,
    replay_source: Optional[str] = None,
) -> Dict[str, Any]:
    """Build ``ns_infer_flags.json`` payload with explicit unreferenced rest-bar note."""
    summ = decode_flags.summarize_flags(
        [{"p_" + k: v for k, v in f.items()} for f in page_flags.values()], "p_"
    )
    rest_bar_hyp_total = sum(int(f.get("rest_bar_hyp", 0) or 0) for f in page_flags.values())
    if mbr_triggered_count is None:
        mbr_triggered_count = sum(1 for f in page_flags.values() if f.get("mbr_triggered"))
    if mbr_swapped_count is None:
        mbr_swapped_count = sum(1 for f in page_flags.values() if f.get("mbr_swapped"))
    flat_legacy_header_count = sum(1 for f in page_flags.values() if f.get("flat_legacy_header"))
    schema_v1_count = sum(1 for f in page_flags.values() if f.get("schema_v1"))
    schema_v2a_count = sum(1 for f in page_flags.values() if f.get("schema_v2a"))
    rust_empty_after_lenient_count = sum(
        1 for f in page_flags.values() if f.get("rust_empty_after_lenient")
    )
    dw_keys = ("malformed_headers", "unclosed_spans", "orphan_closers", "skipped_tokens")
    decode_warnings_totals = {k: 0 for k in dw_keys}
    decode_warnings_pages_count = 0
    for f in page_flags.values():
        dw = f.get("decode_warnings")
        if isinstance(dw, Mapping):
            any_w = False
            for k in dw_keys:
                v = int(dw.get(k, 0) or 0)
                decode_warnings_totals[k] += v
                if v > 0:
                    any_w = True
            if any_w:
                decode_warnings_pages_count += 1
    ocr_bridge_spans_replaced = 0
    ocr_bridge_spans_kept_omr = 0
    ocr_bridge_dummy_bbox_skipped = 0
    ocr_bridge_total_ms = 0.0
    bar_zoom_repaired_bars = 0
    bar_zoom_decode_calls = 0
    for f in page_flags.values():
        ob = f.get("ocr_bridge")
        if isinstance(ob, Mapping):
            ocr_bridge_spans_replaced += int(ob.get("ocr_spans_replaced", 0) or 0)
            ocr_bridge_spans_kept_omr += int(ob.get("ocr_spans_kept_omr", 0) or 0)
            ocr_bridge_dummy_bbox_skipped += int(ob.get("ocr_dummy_bbox_skipped", 0) or 0)
            ocr_bridge_total_ms += float(ob.get("ocr_ms", 0.0) or 0.0)
        bz = f.get("bar_zoom_repair")
        if isinstance(bz, Mapping):
            bar_zoom_repaired_bars += int(bz.get("n_repaired", 0) or 0)
            bar_zoom_decode_calls += int(bz.get("n_decode_calls", 0) or 0)
    summ.update(
        {
            "n_pages": int(n_pages),
            "rust": int(n_ok_rust),
            "empty_abstain": int(n_ok_empty),
            "py_fallback": int(n_ok_py),
            "fail": int(n_fail),
            "max_len": int(max_len),
            "max_sys_overrun": max_sys_overrun,
            "header_staff_cap_margin": header_staff_cap_margin,
            "max_mem_tokens": max_mem_tokens,
            "mode_gate_thresh": mode_gate_thresh,
            "flat_legacy_header_count": int(flat_legacy_header_count),
            "schema_v1_count": int(schema_v1_count),
            "schema_v2a_count": int(schema_v2a_count),
            "rust_empty_after_lenient_count": int(rust_empty_after_lenient_count),
            "decode_warnings_totals": decode_warnings_totals,
            "decode_warnings_pages_count": int(decode_warnings_pages_count),
            "struct_mbr_enabled": bool(mbr_enabled),
            "mbr_triggered_count": int(mbr_triggered_count),
            "mbr_swapped_count": int(mbr_swapped_count),
            "ocr_regions_enabled": bool(ocr_regions_enabled),
            **(
                {"ocr_regions_telemetry": dict(ocr_regions_telemetry)}
                if ocr_regions_telemetry is not None
                else {}
            ),
            "ocr_bridge_backend": str(ocr_bridge_backend or "none"),
            "ocr_bridge_spans_replaced": int(ocr_bridge_spans_replaced),
            "ocr_bridge_spans_kept_omr": int(ocr_bridge_spans_kept_omr),
            "ocr_bridge_dummy_bbox_skipped": int(ocr_bridge_dummy_bbox_skipped),
            "ocr_bridge_total_ms": round(float(ocr_bridge_total_ms), 3),
            "bar_zoom_repair_enabled": bool(bar_zoom_repair_enabled),
            "bar_zoom_repaired_bars": int(bar_zoom_repaired_bars),
            "bar_zoom_decode_calls": int(bar_zoom_decode_calls),
            **(
                {"replay_source": str(replay_source)}
                if replay_source is not None
                else {}
            ),
            # NorthStar has no beKern GT reference; rest_bar_excess == raw rest_bar_hyp.
            "rest_bar_hyp_unreferenced": rest_bar_hyp_total,
            "rest_bar_hyp_total": rest_bar_hyp_total,
            "rest_bar_excess_unreferenced": True,
            "pages": dict(page_flags),
        }
    )
    return summ


def build_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="UniOMR NorthStar inference to MusicXML")
    ap.add_argument(
        "--ckpt",
        required=False,
        default=None,
        help="UniOMR checkpoint path (required unless --replay-ocr-from is supplied).",
    )
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument(
        "--save-bekern",
        nargs="?",
        const=AUTO_SAVE_BEKERN_SENTINEL,
        default=None,
        help=(
            "Save 1 pre-OCR JSONL row per decoded page (default: <pred_dir>/decoded_bekern.jsonl "
            "when passed with no argument) for fast CPU OCR replay via --replay-ocr-from."
        ),
    )
    ap.add_argument(
        "--replay-ocr-from",
        type=str,
        default=None,
        help=(
            "Path to a pre-OCR JSONL created by --save-bekern. Skips model loading and GPU decode, "
            "replays OCR refinement on CPU with --ocr-backend/--ocr-conf-thresh, and exports MusicXML + OCR sidecars."
        ),
    )
    ap.add_argument("--max-dim", type=int, default=1536)
    ap.add_argument(
        "--min-max-dim",
        type=int,
        default=1280,
        help="Upscale floor for low-res pages (max(W, H) < min_max_dim upscaled via LANCZOS, capped at --max-dim; default: 1280; pass 0 to disable).",
    )
    ap.add_argument(
        "--landscape-min-short-edge",
        type=int,
        default=DEFAULT_LANDSCAPE_MIN_SHORT_EDGE,
        help=(
            "Upscale floor for landscape pages (W > H and H < N upscaled proportionally via LANCZOS, "
            "capped by max(--max-dim, --area-budget-max-edge); default: 1152; pass 0 to disable; "
            "disabled automatically under --raw-decode)."
        ),
    )
    ap.add_argument(
        "--area-budget",
        action="store_true",
        default=False,
        help="Opt-in aspect-preserving pixel-area scaling (area <= max_dim^2, long edge <= --area-budget-max-edge). Default OFF for bit-identical legacy baselines.",
    )
    ap.add_argument(
        "--area-budget-max-edge",
        type=int,
        default=2048,
        help="Long-edge ceiling when --area-budget is enabled (default: 2048).",
    )
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument(
        "--max-mem-tokens",
        type=int,
        default=E.DEFAULT_EVAL_MAX_MEM_TOKENS,
        help=(
            "Temporarily override model.cfg.max_mem_tokens and router.max_mem_tokens at eval time "
            f"(default: {E.DEFAULT_EVAL_MAX_MEM_TOKENS} for dense high-ink HWM headroom; pass 0 to keep checkpoint value)."
        ),
    )
    ap.add_argument(
        "--mode-gate-thresh",
        type=float,
        default=None,
        help="Temporarily override cfg.mode_gate_conf_thresh at eval time (default: None = keep checkpoint value; e.g. 0.0 disables text_mode_gate masking).",
    )
    ap.add_argument("--limit-pages", type=int, default=0)
    ap.add_argument(
        "--page-ids",
        type=str,
        default=None,
        help="Ad-hoc forensic subset filter: comma-separated page IDs or path to a file of page IDs (requires --debug-subset).",
    )
    ap.add_argument(
        "--debug-subset",
        action="store_true",
        default=False,
        help="Acknowledge partial forensic subset inference (required when --page-ids is passed).",
    )
    ap.add_argument(
        "--shard-idx",
        type=int,
        default=0,
        help="0-based shard index for multi-GPU / multi-worker NorthStar inference (default: 0).",
    )
    ap.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of interleaved shards to partition manifest pages across (default: 1 = no sharding).",
    )
    ap.add_argument(
        "--suppress-early-eos",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    ap.add_argument("--eos-penalty", type=float, default=8.0)
    ap.add_argument("--eos-min-sys-gap", type=int, default=2)
    ap.add_argument("--eos-min-tokens-per-sys", type=int, default=180)
    ap.add_argument("--all-rest-gate", action="store_true", default=False)
    ap.add_argument("--all-rest-max-bars", type=int, default=3)
    ap.add_argument(
        "--max-consec-rest-bars",
        type=int,
        default=8,
        help="Max consecutive pure-rest / bar-rest measures before breaking into <sys>/<eos> (default: 8; 0 = disabled).",
    )
    ap.add_argument("--all-rest-penalty", type=float, default=10.0)
    ap.add_argument(
        "--max-sys-overrun",
        type=int,
        default=None,
        help="Opt-in cap on emitted systems at round(sys_pred) + N (default: None = disabled; pass >=0 to enable or -1 to disable).",
    )
    ap.add_argument(
        "--soft-sys-overrun-penalty",
        type=float,
        default=0.0,
        help="Opt-in Learn23-01 soft <sys> penalty once emitted_systems >= round(sys_count_pred) + 1 when sys_count_pred >= 1.5 (default: 0.0 = off).",
    )
    ap.add_argument("--max-staves-per-measure", type=int, default=None)
    ap.add_argument(
        "--header-staff-cap-margin",
        type=int,
        default=1,
        help=(
            "Header-derived per-measure <staff> cap margin: suppress <staff> once "
            "cur_measure_staves >= max(declared_header_staves, sys1_staves) + margin "
            "(default: 1; pass -1 to disable; disabled automatically under --raw-decode)."
        ),
    )
    ap.add_argument(
        "--max-in-sys-measure-repeat",
        type=int,
        default=3,
        help="In-system 1-bar/2-bar identical measure-loop breaker threshold (default: 3; 0 = disabled).",
    )
    ap.add_argument(
        "--struct-mbr",
        action="store_true",
        default=False,
        help="Enable confidence-gated multi-contrast x multi-scale structural-MBR reranking.",
    )
    ap.add_argument(
        "--mbr-views",
        type=str,
        default=None,
        help="Comma-separated extra MBR view names (default: hires; also supports bg_flat, clahe).",
    )
    ap.add_argument(
        "--router-eval-thr",
        type=float,
        default=None,
        help=(
            "Explicit eval saliency threshold override for InkTokenRouterV2 "
            "(default: None = respect checkpoint cfg.saliency_thr with no silent 0.15 clamp)."
        ),
    )
    ap.add_argument(
        "--crop-dark-borders",
        "--auto-crop-dark-borders",
        dest="crop_dark_borders",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-10 Phase A edge-connected dark-border cropper (auto-skips clean pages).",
    )
    ap.add_argument(
        "--auto-bg-flat",
        dest="auto_bg_flat",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-10 Phase A auto-triggered illumination flattening (bgR > 0.25 or dyn < 0.55; NO-OP on clean pages).",
    )
    ap.add_argument(
        "--dewarp-2d-3band",
        "--dewarp-2d",
        dest="dewarp_2d_3band",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-10 Phase A 3-band 2D bilinear staff-grid dewarp (replaces 1D dewarp; auto-skips flat pages).",
    )
    ap.add_argument(
        "--gated-no-dewarp",
        dest="gated_no_dewarp",
        action="store_true",
        default=False,
        help="Layer-4 1-retry rescue without dewarp when emitted_sys < predicted_sys_count (default: False).",
    )
    ap.add_argument(
        "--eos-retry",
        dest="eos_retry",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "sys_count_pred-guided <eos>-penalized 1-retry rescue when a clean-EOS musical decode "
            "drops >=1 final system (default: True; disabled automatically under --raw-decode)."
        ),
    )
    ap.add_argument(
        "--eos-retry-penalty",
        dest="eos_retry_penalty",
        type=float,
        default=20.0,
        help="Early-EOS logit penalty used during --eos-retry (default: 20.0).",
    )
    ap.add_argument(
        "--eos-retry-min-frac",
        dest="eos_retry_min_frac",
        type=float,
        default=0.15,
        help="Minimum fractional confidence above floor(sys_count_pred) for 1-system-drop --eos-retry (default: 0.15).",
    )
    ap.add_argument(
        "--no-cudnn",
        dest="no_cudnn",
        action="store_true",
        default=(sys.platform == "win32"),
        help="Disable cuDNN (default: True on Windows to avoid cuDNN 9.10 shape recompilation stalls).",
    )
    ap.add_argument(
        "--use-cudnn",
        dest="use_cudnn",
        action="store_true",
        default=False,
        help="Explicitly re-enable cuDNN even on Windows.",
    )
    ap.add_argument(
        "--router-percentile-border-thr",
        "--percentile-border-gate",
        dest="router_percentile_border_thr",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-10 Phase A percentile-relative InkTokenRouter border threshold (0.35 * p75_interior).",
    )
    ap.add_argument(
        "--bar-kv-rewind",
        dest="bar_kv_rewind",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-06 bar-level verifier-triggered past_kvs rewind + local beam (default: False).",
    )
    ap.add_argument(
        "--bar-kv-rewind-max-per-page",
        "--rewind-max-per-page",
        dest="bar_kv_rewind_max_per_page",
        type=int,
        default=3,
        help="Max bar-level KV rewinds allowed per page (EXP-V3-06 default: 3).",
    )
    ap.add_argument(
        "--bar-kv-rewind-beam",
        "--rewind-beam-k",
        dest="bar_kv_rewind_beam",
        type=int,
        default=4,
        help="Local bar beam width for EXP-V3-06 KV rewind (default: 4).",
    )
    ap.add_argument(
        "--bar-kv-rewind-max-bar-toks",
        "--rewind-max-bar-toks",
        dest="bar_kv_rewind_max_bar_toks",
        type=int,
        default=64,
        help="Max tokens per rewound bar beam (EXP-V3-06 default: 64).",
    )
    ap.add_argument(
        "--bar-kv-rewind-visual-kl",
        dest="bar_kv_rewind_visual_kl",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-06 Trigger B per-measure Visual-KL silent-hallucination rewind (default: False).",
    )
    ap.add_argument(
        "--rewind-visual-kl-thr",
        dest="rewind_visual_kl_thr",
        type=float,
        default=None,
        help="Explicit Visual-KL threshold in nats for EXP-V3-06 (0.0 disables Trigger B; >0 enables Trigger B).",
    )
    ap.add_argument(
        "--bar-kv-rewind-loop-dice-thr",
        dest="bar_kv_rewind_loop_dice_thr",
        type=float,
        default=0.90,
        help="Token-sequence Dice threshold for 2-bar / cross-system loop triggers in Bar-KV-Rewind (default: 0.90).",
    )
    ap.add_argument(
        "--bar-kv-rewind-max-lp-drop",
        dest="bar_kv_rewind_max_lp_drop",
        type=float,
        default=1.8,
        help="Max log-prob drop allowed when accepting a rewound bar candidate in Bar-KV-Rewind (default: 1.8).",
    )
    ap.add_argument(
        "--vcd-alpha",
        dest="vcd_alpha",
        type=float,
        default=0.0,
        help="Selective Visual Contrastive Decoding alpha for header/repeat-flagged Bar-KV-Rewind re-decode steps (default: 0.0 = off).",
    )
    ap.add_argument(
        "--decode-cfg",
        dest="decode_cfg",
        type=str,
        default=None,
        help="Optional path to calibrated decode_cfg JSON (e.g. best_decode_cfg.json) loading calibrated thresholds and decode knobs.",
    )
    ap.add_argument(
        "--raw-decode",
        action="store_true",
        default=False,
        help=(
            "Zero-heuristic eval mode: disables ALL DecodeGuardConfig logit overrides, "
            "oemer dewarp, min_max_dim upscaling, "
            "struct_mbr, mode_gate_thresh (sets 0.0), and UTF-8 text cycle breakers, leaving pure model + syntactic FSA only."
        ),
    )
    ap.add_argument(
        "--two-gear",
        action="store_true",
        default=False,
        help=(
            "Opt-in Two-Gear gutter-partitioned Mode-A/Mode-B band tiling & stitching "
            "(default: False so Gear-1 single-pass eval is unchanged)."
        ),
    )
    ap.add_argument(
        "--bar-zoom-repair",
        dest="bar_zoom_repair",
        action="store_true",
        default=False,
        help=(
            "Opt-in Step 1 zero-retrain high-res broken-bar repair: crops broken-meter "
            "system bands from native RGB at ~16 px/sp, re-decodes with scale_id=1, "
            "and splices strictly verified repaired bars (default: False)."
        ),
    )
    ap.add_argument(
        "--allow-py-fallback",
        action="store_true",
        default=False,
        help="Allow Python MusicXML fallback exporter (default: False; fails fast if Rust binary is missing and exits 3 if py_fallback > 0).",
    )
    ap.add_argument(
        "--emit-ocr-regions",
        dest="emit_ocr_regions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Emit per-page ProseLayoutHead ocr_regions[] JSON sidecars and aggregate telemetry "
            "when model.encoder.prose_layout_head is present (default: True; gracefully skipped if head is absent)."
        ),
    )
    ap.add_argument(
        "--prose-score-thresh",
        type=parse_prose_score_thresh,
        default=DEFAULT_PROSE_SCORE_THRESH,
        help=(
            "Heatmap peak score threshold for decode_prose_boxes: scalar float, 11-float CSV, "
            f"or 11-float JSON list (default: {DEFAULT_PROSE_SCORE_THRESH})."
        ),
    )
    ap.add_argument(
        "--prose-nms-iou",
        type=float,
        default=DEFAULT_PROSE_NMS_IOU,
        help=f"Class-wise NMS IoU threshold for decode_prose_boxes (default: {DEFAULT_PROSE_NMS_IOU}).",
    )
    ap.add_argument(
        "--prose-topk",
        type=int,
        default=64,
        help="Maximum top-k peaks per page for decode_prose_boxes (default: 64).",
    )
    ap.add_argument(
        "--ocr-backend",
        choices=("none", "rapidocr", "trocr", "paddleocr_vl", "hybrid"),
        default="none",
        help=(
            "Optional external OCR/HTR refinement backend for Layer-3 bekern text spans "
            "(default: none = 100%% backward-compatible bit-exact OMR-only decode)."
        ),
    )
    ap.add_argument(
        "--ocr-tier2",
        choices=("trocr", "paddleocr_vl", "none"),
        default="trocr",
        help=(
            "Tier-2 HTR/VLM escalation backend when --ocr-backend=hybrid "
            "(default: trocr; paddleocr_vl runs in a decoupled post-decode pass after unloading UniOMR)."
        ),
    )
    ap.add_argument(
        "--ocr-rec-version",
        choices=("v5", "v6"),
        default="v5",
        help=(
            "RapidOCR recognition/detection model version for --ocr-backend rapidocr/hybrid: "
            "'v5' (PP-OCRv5 Latin mobile 7.5 MB + PP-OCRv4 Det, default) or "
            "'v6' (PP-OCRv6_small 21.2 MB 52-lang unified Rec + PP-OCRv6_small Det)."
        ),
    )
    ap.add_argument(
        "--ocr-conf-thresh",
        type=float,
        default=0.65,
        help="Minimum OCR confidence in [0, 1] required to replace a Layer-3 text span payload (default: 0.65).",
    )
    ap.add_argument(
        "--ocr-escalate-thresh",
        dest="escalate_thresh",
        type=float,
        default=None,
        help="Optional Tier-1 -> Tier-2 escalation confidence threshold for --ocr-backend=hybrid (default: None = backend default 0.70).",
    )
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=("cuda", "cpu"),
        help="Inference device (cuda or cpu; default: cuda if available else cpu).",
    )
    ap.add_argument(
        "--prefetch-workers",
        type=int,
        default=2,
        help="Background CPU threads overlapping image load/dewarp/resize with GPU inference (default: 2; 0 = synchronous inline).",
    )
    ap.add_argument(
        "--export-workers",
        type=int,
        default=4,
        help="Background CPU threads overlapping Rust assembly-serialize MusicXML & OCR sidecar export with GPU inference (default: 4; 0 = synchronous inline).",
    )
    ap.add_argument(
        "--flags-flush-interval",
        type=int,
        default=10,
        help="Flush ns_infer_flags.json & ocr_regions_summary.json every N newly exported pages and at completion (default: 10; 1 = every page).",
    )
    parsed = ap.parse_args(argv)
    if getattr(parsed, "page_ids", None) is not None and not bool(getattr(parsed, "debug_subset", False)):
        ap.error("--page-ids requires --debug-subset.")
    if getattr(parsed, "decode_cfg", None):
        raw_argv = list(argv) if argv is not None else list(sys.argv[1:])
        apply_decode_cfg(parsed, parsed.decode_cfg, explicit_cli_argv=raw_argv)
    return parsed


_DECODE_CFG_KEY_TO_FLAG: Dict[str, Tuple[str, ...]] = {
    "prose_score_thresh": ("--prose-score-thresh",),
    "prose_nms_iou": ("--prose-nms-iou",),
    "prose_topk": ("--prose-topk",),
    "ocr_conf_thresh": ("--ocr-conf-thresh",),
    "escalate_thresh": ("--ocr-escalate-thresh",),
    "bar_kv_rewind_loop_dice_thr": ("--bar-kv-rewind-loop-dice-thr",),
    "loop_dice_thr": ("--bar-kv-rewind-loop-dice-thr",),
    "bar_kv_rewind_max_lp_drop": ("--bar-kv-rewind-max-lp-drop",),
    "max_lp_drop": ("--bar-kv-rewind-max-lp-drop",),
    "vcd_alpha": ("--vcd-alpha",),
    "eos_penalty": ("--eos-penalty",),
    "eos_retry_penalty": ("--eos-retry-penalty",),
    "eos_retry_min_frac": ("--eos-retry-min-frac",),
    "max_consec_rest_bars": ("--max-consec-rest-bars",),
    "header_staff_cap_margin": ("--header-staff-cap-margin",),
    "mode_gate_thresh": ("--mode-gate-thresh",),
    "router_eval_thr": ("--router-eval-thr",),
}

_DECODE_CFG_KEY_ALIASES: Dict[str, str] = {
    "loop_dice_thr": "bar_kv_rewind_loop_dice_thr",
    "max_lp_drop": "bar_kv_rewind_max_lp_drop",
    "mode_gate_conf_thresh": "mode_gate_thresh",
}


def apply_decode_cfg(
    args: argparse.Namespace,
    decode_cfg_path: Optional[str | Path] = None,
    *,
    explicit_cli_argv: Optional[Sequence[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Load calibrated thresholds/decode knobs from ``--decode-cfg <json>`` onto ``args``.

    Explicit CLI flags in ``explicit_cli_argv`` take precedence over values from the JSON file.
    """
    cfg_path_raw = decode_cfg_path if decode_cfg_path is not None else getattr(args, "decode_cfg", None)
    if not cfg_path_raw:
        return None
    cfg_path = Path(str(cfg_path_raw))
    payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"--decode-cfg JSON must be an object, got {type(payload).__name__}")

    explicit_flags: set[str] = set()
    for tok in explicit_cli_argv or ():
        s = str(tok)
        if s.startswith("--"):
            explicit_flags.add(s.split("=", 1)[0])

    # Flatten optional nested dicts ("decode_knobs", "ocr") while keeping top-level precedence.
    merged: Dict[str, Any] = {}
    for subkey in ("decode_knobs", "ocr"):
        sub = payload.get(subkey)
        if isinstance(sub, Mapping):
            merged.update(sub)
    for k, v in payload.items():
        if k not in ("decode_knobs", "ocr"):
            merged[k] = v

    for raw_k, val in merged.items():
        if val is None:
            continue
        dest = _DECODE_CFG_KEY_ALIASES.get(raw_k, raw_k)
        cli_flags = _DECODE_CFG_KEY_TO_FLAG.get(raw_k) or _DECODE_CFG_KEY_TO_FLAG.get(dest) or ()
        if any(f in explicit_flags for f in cli_flags):
            continue
        if dest == "prose_score_thresh":
            setattr(args, dest, parse_prose_score_thresh(val))
        elif dest in (
            "prose_nms_iou",
            "ocr_conf_thresh",
            "escalate_thresh",
            "bar_kv_rewind_loop_dice_thr",
            "bar_kv_rewind_max_lp_drop",
            "vcd_alpha",
            "eos_penalty",
            "eos_retry_penalty",
            "eos_retry_min_frac",
            "mode_gate_thresh",
            "router_eval_thr",
        ):
            setattr(args, dest, float(val))
        elif dest in ("prose_topk", "max_consec_rest_bars", "header_staff_cap_margin"):
            setattr(args, dest, int(val))
    return payload


def _preprocess_page_image(
    image_path: str | Path,
    *,
    raw_decode: bool,
    use_crop_dark_borders: bool,
    use_router_pbt: bool,
    use_auto_bg_flat: bool,
    use_gated_no_dewarp: bool,
    use_dewarp_2d_3band: bool,
    landscape_min_short_edge: int,
    max_dim: int,
    min_max_dim: int,
    area_budget: bool,
    area_budget_max_edge: int,
    two_gear: bool,
    dec_args: Any,
    pre_tensor: bool = True,
) -> Dict[str, Any]:
    """Load, dewarp, resize, and optionally tensorize one page image on CPU.

    Pure & thread-safe so it can run inside a bounded ``ThreadPoolExecutor``
    overlapped with GPU decoding while producing bit-identical PIL/tensor inputs.
    """
    with Image.open(image_path) as raw_im:
        work_rgb = raw_im.convert("RGB")
    pre_meta: Dict[str, Any] = {}
    pre_dewarp_rgb = None
    if not raw_decode:
        if use_crop_dark_borders:
            work_rgb, cb_meta = preprocess_dewarp.crop_dark_borders(
                work_rgb, percentile_thr=use_router_pbt
            )
            pre_meta["crop_dark_borders"] = cb_meta
        if use_auto_bg_flat:
            work_rgb, bgf_meta = struct_mbr.auto_bg_flat_rgb(work_rgb)
            pre_meta["auto_bg_flat"] = bgf_meta
        if use_gated_no_dewarp:
            pre_dewarp_rgb = work_rgb.copy()
        if use_dewarp_2d_3band:
            work_rgb, dw2_meta = preprocess_dewarp.oemer_staffline_2d_bilinear_dewarp(
                work_rgb, deskew_min_angle_deg=1.0
            )
            pre_meta["dewarp_2d_3band"] = dw2_meta
        else:
            work_rgb, _ = preprocess_dewarp.oemer_staffline_vertical_dewarp(
                work_rgb, deskew_min_angle_deg=1.0
            )
    page_work_rgb = work_rgb
    page_dec_args = dec_args
    _land_min_h = 0 if raw_decode else int(landscape_min_short_edge or 0)
    if _land_min_h > 0:
        _up_rgb, _did_up = upscale_landscape_short_edge(
            work_rgb,
            min_short_edge=_land_min_h,
            max_long_edge=max(int(max_dim), int(area_budget_max_edge or 2048)),
        )
        if _did_up:
            page_work_rgb = _up_rgb
            pre_meta["landscape_upscaled"] = {
                "orig_wh": [work_rgb.width, work_rgb.height],
                "upscaled_wh": [_up_rgb.width, _up_rgb.height],
            }
            if _up_rgb.width > int(dec_args.max_dim):
                page_dec_args = SimpleNamespace(**vars(dec_args))
                page_dec_args.max_dim = int(_up_rgb.width)
    pil_im: Optional[Image.Image] = None
    img_t_cpu: Optional[torch.Tensor] = None
    if not two_gear and pre_tensor:
        pil_im = uni_omr._resize_fullpage_pil(
            page_work_rgb,
            int(page_dec_args.max_dim),
            min_max_dim=int(min_max_dim),
            area_budget=bool(area_budget),
            max_edge=int(area_budget_max_edge or 2048),
        )
        img_t_cpu = uni_omr._pil_to_chw_tensor(pil_im).unsqueeze(0)
    return {
        "work_rgb": work_rgb,
        "page_work_rgb": page_work_rgb,
        "pre_dewarp_rgb": pre_dewarp_rgb,
        "pil_im": pil_im,
        "img_t_cpu": img_t_cpu,
        "pre_meta": pre_meta,
        "page_dec_args": page_dec_args,
    }


def _export_page_artifacts(
    *,
    pid: str,
    toks_clean: Sequence[str],
    out_xml: Path,
    pred_dir: Path,
    rust_avail: bool,
    allow_py_fallback: bool,
    pf: Dict[str, Any],
    emit_ocr_active: bool,
    page_regions: Optional[list[Dict[str, Any]]] = None,
    exporter: Optional[Callable[[Sequence[str]], Optional[str]]] = None,
) -> Tuple[str, str, Dict[str, Any], Optional[list[Dict[str, Any]]]]:
    """Export one page's MusicXML + optional OCR sidecar (thread-safe for background pool)."""
    exp_info: Dict[str, Any] = {}
    tag = export_page_musicxml(
        toks_clean,
        out_xml,
        rust_avail=rust_avail,
        exporter=exporter,
        export_info=exp_info,
        skip_dup_sys_trunc=True,
        allow_py_fallback=allow_py_fallback,
    )
    pf_out = dict(pf)
    pf_out["export_tag"] = tag
    pf_out["decode_warnings"] = exp_info.get(
        "decode_warnings",
        {
            "malformed_headers": 0,
            "unclosed_spans": 0,
            "orphan_closers": 0,
            "skipped_tokens": 0,
        },
    )
    pf_out["rust_empty_after_lenient"] = bool(
        exp_info.get("rust_empty_after_lenient", False)
    )
    if emit_ocr_active and page_regions is not None:
        effective_regions = [] if tag == "ok-empty-abstain" else page_regions
        write_page_ocr_regions(pred_dir, pid, effective_regions)
        pf_out["ocr_region_count"] = len(effective_regions)
        pf_out["ocr_rotated_count"] = sum(
            1 for r in effective_regions if int(r.get("orientation_deg", 0) or 0) in (90, 270)
        )
        page_regions = effective_regions
    return pid, tag, pf_out, page_regions


def _decode_view_candidate(
    *,
    view_name: str,
    pil_im: Image.Image,
    model: Any,
    cfg: Any,
    dec_args: Any,
    device: torch.device,
    eos_id: int,
    all_rest_gate: bool = False,
    compute_logprob: bool = False,
    mem_blank: Optional[Any] = None,
    amp_dtype: Optional[torch.dtype] = None,
    beam_size: int = 1,
    img_t_cpu: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Decode one prepared PIL view and return a structured candidate record."""
    if img_t_cpu is None:
        img_t_cpu = uni_omr._pil_to_chw_tensor(pil_im).unsqueeze(0)
    if device.type == "cuda":
        img_t = img_t_cpu.pin_memory().to(device, non_blocking=True)
    else:
        img_t = img_t_cpu.to(device)
    aux_out: Dict[str, Any] = {}
    resolved_amp = (
        amp_dtype
        if amp_dtype is not None
        else (amp_utils.resolve_cuda_amp_dtype(device) if device.type == "cuda" else None)
    )
    use_bf16 = resolved_amp == torch.bfloat16
    ext_amp_ctx = (
        torch.autocast(device_type="cuda", dtype=resolved_amp)
        if (device.type == "cuda" and resolved_amp is not None and not use_bf16)
        else contextlib.nullcontext()
    )
    _rw_override_ctx = (
        bar_kv_rewind.override_rewind_knobs(
            loop_dice_thr=getattr(dec_args, "bar_kv_rewind_loop_dice_thr", None),
            max_lp_drop=getattr(dec_args, "bar_kv_rewind_max_lp_drop", None),
            vcd_alpha=getattr(dec_args, "vcd_alpha", None),
        )
        if bool(getattr(dec_args, "bar_kv_rewind", False))
        else contextlib.nullcontext()
    )
    with torch.inference_mode(), ext_amp_ctx, _rw_override_ctx:
        seq, mtp_stats, _, mean_lp = E._decode_single_view(
            model=model,
            cfg=cfg,
            img_t=img_t,
            args=dec_args,
            device=device,
            use_bf16=use_bf16,
            beam_size=max(1, int(beam_size)),
            beam_length_penalty=0.6,
            measure_beam_size=1,
            measure_beam_cap=4,
            measure_beam_lp=2.0,
            measure_beam_max_window=64,
            compute_logprob=bool(compute_logprob),
            ilms_alpha=0.0,
            ilms_conf_thr=0.85,
            mem_blank=mem_blank,
            aux_out=aux_out,
        )
    seq_ids = seq[0].detach().cpu().tolist()
    del img_t, seq
    toks = E.decode_uni_compat(
        seq_ids,
        vocab_size=int(cfg.vocab_size),
        skip_special=True,
        text_spans=aux_out.get("text_spans"),
    )
    hit_eos = eos_id in seq_ids[1:]
    if not hit_eos:
        toks = E.trim_truncated_tokens(toks, vocab_size=int(cfg.vocab_size))
    del all_rest_gate
    toks_clean = list(toks)
    hyp_toks, _ = E.stitch_uni_tokens(toks_clean, skip_dup_sys_trunc=True)
    # No reference bekern on NorthStar: only no_eos/rest-bar are measurable.
    pf = decode_flags.decode_flags(hit_eos=hit_eos, hyp_toks=hyp_toks)
    pf["rest_bar_hyp_unreferenced"] = int(pf.get("rest_bar_hyp", 0) or 0)
    pf["rest_bar_excess_unreferenced"] = True
    mtp_acc = (
        float(mtp_stats["acceptance_rate"])
        if isinstance(mtp_stats, dict) and mtp_stats.get("acceptance_rate") is not None
        else None
    )
    _emitted_sys = struct_mbr.count_emitted_systems(toks_clean)
    _raw_sys_y = aux_out.get("sys_y_norms")
    if _raw_sys_y is None:
        _raw_sys_y = aux_out.get("sys_y")
    _cand_sys_y = (
        decode_flags.validate_sys_y_norms(_raw_sys_y, expected_n_systems=_emitted_sys)
        if _emitted_sys > 0
        else None
    )
    return {
        "view": view_name,
        "toks": toks_clean,
        "hyp_toks": hyp_toks,
        "hit_eos": hit_eos,
        "mean_logprob": mean_lp,
        "mtp_acc": mtp_acc,
        "sys_count_pred": aux_out.get("sys_count_pred"),
        "sys_y_norms": _cand_sys_y,
        "rewind_telemetry": aux_out.get("rewind_telemetry"),
        "prose_layout_out": aux_out.get("prose_layout_out"),
        "emitted_sys": _emitted_sys,
        "rest_bar_excess": int(pf.get("rest_bar_excess", 0) or 0),
        "rest_bar_excess_unreferenced": True,
        "pf": pf,
    }


def _is_decoupled_ocr_backend(ocr_backend_name: str, ocr_tier2_name: str) -> bool:
    """Return True when OCR uses a GPU VLM (PaddleOCR-VL) that must run after unloading UniOMR."""
    b_norm = str(ocr_backend_name or "none").strip().lower()
    t2_norm = str(ocr_tier2_name or "trocr").strip().lower()
    return b_norm == "paddleocr_vl" or (b_norm == "hybrid" and t2_norm == "paddleocr_vl")


def _build_ocr_backend_from_args(
    args: argparse.Namespace,
    *,
    device_str: Optional[str] = None,
) -> Optional[ocr_bridge.OCRBackend]:
    """Build an ``ocr_bridge.OCRBackend`` from CLI args (forwarding ``--ocr-tier2``, ``--ocr-rec-version`` & device)."""
    ocr_backend_name = str(getattr(args, "ocr_backend", "none") or "none").strip().lower()
    if ocr_backend_name == "none":
        return None
    ocr_tier2_name = str(getattr(args, "ocr_tier2", "trocr") or "trocr").strip().lower()
    ocr_rec_version = str(getattr(args, "ocr_rec_version", "v5") or "v5").strip().lower()
    ocr_dev = str(device_str if device_str is not None else getattr(args, "device", "cpu") or "cpu")
    rapid_kw = {"rec_version": ocr_rec_version}
    if ocr_backend_name == "hybrid":
        escalate_thresh = getattr(args, "escalate_thresh", None)
        hybrid_extra: Dict[str, Any] = (
            {"escalate_thresh": float(escalate_thresh)} if escalate_thresh is not None else {}
        )
        if ocr_tier2_name == "none":
            return ocr_bridge.build_ocr_backend(
                "hybrid",
                enable_tier2=False,
                rapidocr_kwargs=rapid_kw,
                **hybrid_extra,
            )
        if ocr_tier2_name == "paddleocr_vl":
            return ocr_bridge.build_ocr_backend(
                "hybrid",
                enable_tier2=True,
                tier2_backend="paddleocr_vl",
                rapidocr_kwargs=rapid_kw,
                paddleocr_vl_kwargs={"device": ocr_dev},
                **hybrid_extra,
            )
        return ocr_bridge.build_ocr_backend(
            "hybrid",
            enable_tier2=True,
            tier2_backend="trocr",
            rapidocr_kwargs=rapid_kw,
            trocr_kwargs={"device": ocr_dev},
            **hybrid_extra,
        )
    if ocr_backend_name == "rapidocr":
        if ocr_rec_version == "v5":
            return ocr_bridge.build_ocr_backend("rapidocr")
        return ocr_bridge.build_ocr_backend("rapidocr", rec_version=ocr_rec_version)
    if ocr_backend_name in ("paddleocr_vl", "trocr"):
        return ocr_bridge.build_ocr_backend(ocr_backend_name, device=ocr_dev)
    return ocr_bridge.build_ocr_backend(ocr_backend_name)


def _unload_ocr_backend(backend: Any) -> None:
    """Best-effort unload of cached Tier-2 VLM weights after a decoupled OCR pass."""
    if backend is None:
        return
    unload_fn = getattr(backend, "unload", None)
    if callable(unload_fn):
        unload_fn()
        return
    tier2 = getattr(backend, "tier2", None)
    t2_unload = getattr(tier2, "unload", None) if tier2 is not None else None
    if callable(t2_unload):
        t2_unload()


def _run_replay_ocr_from(
    args: argparse.Namespace,
    *,
    rust_avail: bool,
    rust_bin: Optional[Path],
    allow_py_fallback: bool,
    shard_idx: int,
    num_shards: int,
) -> int:
    """Replay saved pre-OCR ``decoded_bekern.jsonl`` on CPU with any ``--ocr-backend``."""
    replay_path = Path(str(args.replay_ocr_from))
    if not replay_path.is_file():
        print(
            f"[ns-infer] ERROR: --replay-ocr-from file not found: {replay_path}",
            flush=True,
        )
        return 1
    bekern_rows = load_bekern_jsonl(replay_path)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    manifest_pages = list(manifest["pages"])
    pages = [rec for rec in manifest_pages if rec["page_id"] in bekern_rows]
    pages = filter_pages_by_ids(
        pages,
        page_ids_arg=getattr(args, "page_ids", None),
        debug_subset=bool(getattr(args, "debug_subset", False)),
    )
    if int(args.limit_pages) > 0:
        pages = pages[: int(args.limit_pages)]
    pages = shard_pages(pages, shard_idx, num_shards)

    pred_dir = Path(args.pred_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)
    page_ids = [rec["page_id"] for rec in pages]

    ocr_backend_name = str(getattr(args, "ocr_backend", "none") or "none").strip().lower()
    ocr_rec_version = str(getattr(args, "ocr_rec_version", "v5") or "v5").strip().lower()
    ocr_conf_thresh = float(getattr(args, "ocr_conf_thresh", 0.65))
    ocr_backend = _build_ocr_backend_from_args(args)

    has_any_ocr_regions = any(
        bekern_rows[pid].get("ocr_regions") is not None for pid in page_ids
    )
    emit_ocr_active = bool(getattr(args, "emit_ocr_regions", True)) and has_any_ocr_regions

    page_flags: dict = {}
    _flags_path = flags_json_path(pred_dir, shard_idx, num_shards)
    if _flags_path.is_file():
        page_flags.update(json.loads(_flags_path.read_text(encoding="utf-8")).get("pages", {}))
    page_ocr_regions: Dict[str, list[Dict[str, Any]]] = {}
    _ocr_summary_path = ocr_summary_json_path(pred_dir, shard_idx, num_shards)
    if emit_ocr_active:
        for pid in page_ids:
            p_ocr = ocr_page_json_path(pred_dir, pid)
            if p_ocr.is_file():
                try:
                    page_ocr_regions[pid] = list(
                        json.loads(p_ocr.read_text(encoding="utf-8")).get("ocr_regions", [])
                    )
                except Exception:
                    pass

    print(
        f"[ns-infer] REPLAY mode (CPU-only, zero GPU/model load): source={replay_path} "
        f"pages={len(pages)}/{len(bekern_rows)} ocr_backend={ocr_backend_name} "
        f"ocr_rec_version={ocr_rec_version} "
        f"ocr_conf_thresh={ocr_conf_thresh} emit_ocr_regions={emit_ocr_active} "
        f"rust_bin={rust_bin if rust_avail else 'absent (python fallback)'} "
        f"shard={shard_idx}/{num_shards}",
        flush=True,
    )

    _valid_tags = {"ok-rust", "ok-empty-abstain"} | ({"ok-py-fallback"} if allow_py_fallback else set())
    prefetch_workers = max(0, int(getattr(args, "prefetch_workers", 2) or 0))
    export_workers = max(0, int(getattr(args, "export_workers", 4) or 0))
    flags_flush_interval = max(1, int(getattr(args, "flags_flush_interval", 10) or 10))

    pending_pages: list[Tuple[int, Mapping[str, Any]]] = []
    for i, rec in enumerate(pages, 1):
        pid = rec["page_id"]
        out_xml = pred_dir / f"{pid}.musicxml"
        _existing_pf = page_flags.get(pid)
        if (
            out_xml.is_file()
            and _existing_pf is not None
            and _existing_pf.get("export_tag") in _valid_tags
        ):
            continue
        pending_pages.append((i, rec))

    def _flush_progress_files() -> None:
        _ocr_telem: Optional[Dict[str, Any]] = None
        if emit_ocr_active:
            _scoped_ocr = {k: page_ocr_regions[k] for k in page_ids if k in page_ocr_regions}
            _ocr_telem = summarize_ocr_regions(_scoped_ocr)
            _atomic_write_text(_ocr_summary_path, json.dumps(_ocr_telem, indent=2))
        _n_rust, _n_empty, _n_py, _n_fail = _count_export_tags(page_flags, page_ids)
        _scoped_flags = {k: page_flags[k] for k in page_ids if k in page_flags}
        _flush_summ = build_ns_flags_summary(
            _scoped_flags,
            n_pages=len(pages),
            n_ok_rust=_n_rust,
            n_ok_empty=_n_empty,
            n_ok_py=_n_py,
            n_fail=_n_fail,
            max_len=int(args.max_len),
            ocr_regions_enabled=emit_ocr_active,
            ocr_regions_telemetry=_ocr_telem,
            ocr_bridge_backend=ocr_backend_name,
            replay_source=str(replay_path),
        )
        _atomic_write_text(_flags_path, json.dumps(_flush_summ, indent=2))

    completed_since_flush = 0
    export_futures: collections.deque[concurrent.futures.Future[Any]] = collections.deque()

    def _consume_export_result(
        res: Tuple[str, str, Dict[str, Any], Optional[list[Dict[str, Any]]]]
    ) -> str:
        nonlocal completed_since_flush
        done_pid, done_tag, done_pf, done_regions = res
        page_flags[done_pid] = done_pf
        if emit_ocr_active and done_regions is not None:
            page_ocr_regions[done_pid] = done_regions
        completed_since_flush += 1
        if completed_since_flush >= flags_flush_interval:
            _flush_progress_files()
            completed_since_flush = 0
        return done_tag

    def _drain_completed_exports(block: bool = False) -> None:
        if block:
            while export_futures:
                _consume_export_result(export_futures.popleft().result())
            return
        remaining: collections.deque[concurrent.futures.Future[Any]] = collections.deque()
        while export_futures:
            fut = export_futures.popleft()
            if fut.done():
                _consume_export_result(fut.result())
            else:
                remaining.append(fut)
        export_futures.extend(remaining)

    t0 = time.perf_counter()
    need_image_preprocess = ocr_backend is not None
    _prefetch_pool_ctx = (
        concurrent.futures.ThreadPoolExecutor(max_workers=prefetch_workers)
        if need_image_preprocess and prefetch_workers > 0 and len(pending_pages) > 1
        else contextlib.nullcontext(None)
    )
    _export_pool_ctx = (
        concurrent.futures.ThreadPoolExecutor(max_workers=export_workers)
        if export_workers > 0 and len(pending_pages) > 1
        else contextlib.nullcontext(None)
    )

    with _prefetch_pool_ctx as prefetch_pool, _export_pool_ctx as export_pool:
        prefetch_window = max(2, prefetch_workers * 2) if prefetch_pool is not None else 0
        prefetch_queue: collections.deque[
            Tuple[int, Mapping[str, Any], Optional[concurrent.futures.Future[Dict[str, Any]]]]
        ] = collections.deque()
        next_submit_idx = 0

        def _refill_prefetch() -> None:
            nonlocal next_submit_idx
            if prefetch_pool is None:
                return
            while len(prefetch_queue) < prefetch_window and next_submit_idx < len(pending_pages):
                p_i, p_rec = pending_pages[next_submit_idx]
                next_submit_idx += 1
                p_row = bekern_rows[p_rec["page_id"]]
                p_toks = p_row.get("toks_clean") or []
                if is_empty_abstention(p_toks):
                    prefetch_queue.append((p_i, p_rec, None))
                else:
                    p_pre_kwargs = _pre_kwargs_from_preprocess_cfg(
                        p_row.get("preprocess_cfg") or {}, args
                    )
                    fut = prefetch_pool.submit(
                        _preprocess_page_image, p_rec["image_path"], **p_pre_kwargs
                    )
                    prefetch_queue.append((p_i, p_rec, fut))

        _refill_prefetch()
        try:
            for idx_pos in range(len(pending_pages)):
                pre_bundle: Optional[Dict[str, Any]] = None
                if prefetch_pool is not None:
                    i, rec, pre_fut = prefetch_queue.popleft()
                    _refill_prefetch()
                    if pre_fut is not None:
                        pre_bundle = pre_fut.result()
                else:
                    i, rec = pending_pages[idx_pos]

                pid = rec["page_id"]
                row = bekern_rows[pid]
                out_xml = pred_dir / f"{pid}.musicxml"
                toks_clean = list(row.get("toks_clean") or [])
                toks_clean = bekern_canon.strip_sys_lyr_text_tokens(toks_clean)
                pf = dict(row.get("pf") or {})
                row_regions = row.get("ocr_regions")
                _page_regions: Optional[list[Dict[str, Any]]] = (
                    list(row_regions) if (emit_ocr_active and row_regions is not None) else None
                )

                if ocr_backend is not None and not is_empty_abstention(toks_clean):
                    if pre_bundle is None:
                        p_pre_kwargs = _pre_kwargs_from_preprocess_cfg(
                            row.get("preprocess_cfg") or {}, args
                        )
                        pre_bundle = _preprocess_page_image(rec["image_path"], **p_pre_kwargs)
                    page_work_rgb = pre_bundle["page_work_rgb"]
                    _n_sys_hint = int(struct_mbr.count_emitted_systems(toks_clean) or 0)
                    _row_sys_y = decode_flags.validate_sys_y_norms(
                        row.get("sys_y_norms"), expected_n_systems=_n_sys_hint
                    )
                    if row_regions is not None:
                        _bridge_regions = (
                            ocr_regions.refresh_synthetic_l3_regions(
                                row_regions, toks_clean, _row_sys_y
                            )
                            if _row_sys_y is not None
                            else list(row_regions)
                        )
                    else:
                        if _row_sys_y is None:
                            _row_sys_y = _estimate_sys_y_norms_from_image(
                                page_work_rgb, n_systems=_n_sys_hint
                            )
                        _bridge_regions = extract_page_ocr_regions(
                            {},
                            tokens=toks_clean,
                            score_thresh=getattr(args, "prose_score_thresh", DEFAULT_PROSE_SCORE_THRESH),
                            topk=int(getattr(args, "prose_topk", 64)),
                            nms_iou=float(getattr(args, "prose_nms_iou", DEFAULT_PROSE_NMS_IOU)),
                            sys_y_norms=_row_sys_y,
                        )
                    # Inference must NEVER peek at benchmark manifest GT domain labels;
                    # HybridOCRBackend escalates strictly on Tier-1 confidence/image signals.
                    _row_prose_regions = row.get("prose_regions")
                    _row_prose_trained = row.get("prose_layout_trained")
                    toks_clean, _ocr_bridge_stats = ocr_bridge.refine_bekern_with_ocr(
                        toks_clean,
                        np.asarray(page_work_rgb.convert("RGB")),
                        _bridge_regions or [],
                        ocr_backend,
                        conf_thresh=ocr_conf_thresh,
                        is_handwritten=False,
                        sys_y_norms=_row_sys_y,
                        prose_regions=_row_prose_regions if _row_prose_regions is not None else _bridge_regions,
                        prose_layout_trained=_row_prose_trained,
                    )
                    pf["ocr_bridge"] = _ocr_bridge_stats
                elif ocr_backend is None:
                    pf.pop("ocr_bridge", None)

                if export_pool is not None:
                    export_futures.append(
                        export_pool.submit(
                            _export_page_artifacts,
                            pid=pid,
                            toks_clean=toks_clean,
                            out_xml=out_xml,
                            pred_dir=pred_dir,
                            rust_avail=rust_avail,
                            allow_py_fallback=allow_py_fallback,
                            pf=pf,
                            emit_ocr_active=emit_ocr_active,
                            page_regions=_page_regions,
                        )
                    )
                    _drain_completed_exports(block=False)
                    tag_disp = "queued-export"
                else:
                    tag_disp = _consume_export_result(
                        _export_page_artifacts(
                            pid=pid,
                            toks_clean=toks_clean,
                            out_xml=out_xml,
                            pred_dir=pred_dir,
                            rust_avail=rust_avail,
                            allow_py_fallback=allow_py_fallback,
                            pf=pf,
                            emit_ocr_active=emit_ocr_active,
                            page_regions=_page_regions,
                        )
                    )
                if i % 20 == 0 or i == len(pages):
                    print(f"[ns-infer] replay {i}/{len(pages)} pages ({pid}, {tag_disp})", flush=True)
        finally:
            _drain_completed_exports(block=True)
            if completed_since_flush > 0:
                _flush_progress_files()
                completed_since_flush = 0

    dt = time.perf_counter() - t0
    n_ok_rust, n_ok_empty, n_ok_py, n_fail = _count_export_tags(page_flags, page_ids)
    _scoped_flags = {k: page_flags[k] for k in page_ids if k in page_flags}
    _final_ocr_telem: Optional[Dict[str, Any]] = None
    if emit_ocr_active:
        _scoped_ocr = {k: page_ocr_regions[k] for k in page_ids if k in page_ocr_regions}
        _final_ocr_telem = summarize_ocr_regions(_scoped_ocr)
        _atomic_write_text(_ocr_summary_path, json.dumps(_final_ocr_telem, indent=2))
    summ = build_ns_flags_summary(
        _scoped_flags,
        n_pages=len(pages),
        n_ok_rust=n_ok_rust,
        n_ok_empty=n_ok_empty,
        n_ok_py=n_ok_py,
        n_fail=n_fail,
        max_len=int(args.max_len),
        ocr_regions_enabled=emit_ocr_active,
        ocr_regions_telemetry=_final_ocr_telem,
        ocr_bridge_backend=ocr_backend_name,
        replay_source=str(replay_path),
    )
    _atomic_write_text(_flags_path, json.dumps(summ, indent=2))
    ocr_bridge_msg = (
        f" ocr_bridge[{ocr_backend_name}]: replaced={summ['ocr_bridge_spans_replaced']} "
        f"kept_omr={summ['ocr_bridge_spans_kept_omr']} "
        f"dummy_skip={summ['ocr_bridge_dummy_bbox_skipped']} "
        f"ms={summ['ocr_bridge_total_ms']}"
        if ocr_backend_name != "none"
        else ""
    )
    print(
        f"[ns-infer] REPLAY DONE {len(pages)} pages in {dt:.1f}s "
        f"(rust={n_ok_rust}, empty-abstain={n_ok_empty}, py-fallback={n_ok_py}, fail={n_fail})"
        f"{ocr_bridge_msg} -> {pred_dir}",
        flush=True,
    )
    if n_fail > 0:
        return 2
    if n_ok_py > 0 and not allow_py_fallback:
        print(
            f"[ns-infer] ERROR: {n_ok_py} page(s) fell back to Python exporter with --allow-py-fallback=False.",
            flush=True,
        )
        return 3
    return 0


def main() -> int:
    _tmp_base = os.environ.get("UNIOMR_TMPDIR") or (
        r"D:\tmp" if Path(r"D:\tmp").is_dir() else None
    )
    if _tmp_base:
        Path(_tmp_base).mkdir(parents=True, exist_ok=True)
        os.environ["TMP"] = _tmp_base
        os.environ["TEMP"] = _tmp_base
        tempfile.tempdir = _tmp_base
    args = build_args()
    if not getattr(args, "ckpt", None) and not getattr(args, "replay_ocr_from", None):
        print(
            "[ns-infer] ERROR: Either --ckpt or --replay-ocr-from must be supplied.",
            flush=True,
        )
        return 1
    E.apply_raw_decode_overrides(args)
    if bool(getattr(args, "raw_decode", False)):
        args.landscape_min_short_edge = 0
    shard_idx = int(getattr(args, "shard_idx", 0))
    num_shards = int(getattr(args, "num_shards", 1))
    # Fail fast on invalid shard arguments before loading model weights.
    shard_pages((), shard_idx, num_shards)
    allow_py_fallback = bool(getattr(args, "allow_py_fallback", False))
    rust_bin = find_assembly_serialize_bin()
    rust_avail = rust_bin is not None and rust_bin.exists()
    if not rust_avail and not allow_py_fallback:
        print(
            "[ns-infer] ERROR: Rust assembly-serialize binary not found and --allow-py-fallback is False.",
            flush=True,
        )
        return 3
    if getattr(args, "replay_ocr_from", None):
        return _run_replay_ocr_from(
            args,
            rust_avail=rust_avail,
            rust_bin=rust_bin,
            allow_py_fallback=allow_py_fallback,
            shard_idx=shard_idx,
            num_shards=num_shards,
        )
    if bool(getattr(args, "no_cudnn", sys.platform == "win32")) and not bool(getattr(args, "use_cudnn", False)):
        torch.backends.cudnn.enabled = False
    device = torch.device(args.device)
    amp_dtype = amp_utils.resolve_cuda_amp_dtype(device)
    model, cfg, meta = E.load_uni_checkpoint(args.ckpt, device)
    E.apply_raw_decode_overrides(args, model=model)
    is_bekern_full = bool(getattr(cfg, "bekern_full", False)) or bekern_full.is_bekern_full_vocab_size(int(cfg.vocab_size))
    max_sys_overrun = resolve_max_sys_overrun(args.max_sys_overrun)
    header_staff_cap_margin = resolve_header_staff_cap_margin(args.header_staff_cap_margin)
    max_mem_tokens_override = (
        int(args.max_mem_tokens)
        if args.max_mem_tokens is not None and int(args.max_mem_tokens) > 0
        else None
    )
    mode_gate_thresh_override = (
        float(args.mode_gate_thresh)
        if args.mode_gate_thresh is not None
        else None
    )
    router_eval_thr_override = (
        float(args.router_eval_thr)
        if getattr(args, "router_eval_thr", None) is not None
        else None
    )
    _router_obj = E._get_model_router(model)
    _active_rthr = (
        router_eval_thr_override
        if router_eval_thr_override is not None
        else (
            float(getattr(_router_obj, "active_eval_saliency_thr", getattr(_router_obj, "saliency_thr", 0.05)))
            if _router_obj is not None
            else None
        )
    )
    mbr_view_names: Tuple[str, ...] = (
        tuple(v.strip() for v in str(args.mbr_views).split(",") if v.strip())
        if args.mbr_views
        else struct_mbr.DEFAULT_MBR_VIEWS
    )
    emit_ocr_active = bool(getattr(args, "emit_ocr_regions", True)) and has_prose_layout_head(model)
    prose_layout_trained_flag = resolve_prose_layout_trained(model, cfg, meta)
    ocr_backend_name = str(getattr(args, "ocr_backend", "none") or "none").strip().lower()
    ocr_tier2_name = str(getattr(args, "ocr_tier2", "trocr") or "trocr").strip().lower()
    ocr_rec_version = str(getattr(args, "ocr_rec_version", "v5") or "v5").strip().lower()
    ocr_conf_thresh = float(getattr(args, "ocr_conf_thresh", 0.65))
    ocr_requested = ocr_backend_name != "none"
    decoupled_ocr_pass = _is_decoupled_ocr_backend(ocr_backend_name, ocr_tier2_name)
    ocr_backend = (
        None
        if (not ocr_requested or decoupled_ocr_pass)
        else _build_ocr_backend_from_args(args, device_str=str(device))
    )
    print(
        f"[ns-infer] arch={meta['arch']} step={meta.get('step')} "
        f"vocab_size={int(cfg.vocab_size)} bekern_full={is_bekern_full} "
        f"missing={len(meta['missing_keys'])} max_sys_overrun={max_sys_overrun} "
        f"header_staff_cap_margin={header_staff_cap_margin} "
        f"max_mem_tokens={max_mem_tokens_override if max_mem_tokens_override is not None else getattr(cfg, 'max_mem_tokens', None)} "
        f"mode_gate_thresh={mode_gate_thresh_override if mode_gate_thresh_override is not None else getattr(cfg, 'mode_gate_conf_thresh', None)} "
        f"router_eval_thr={_active_rthr} raw_decode={bool(getattr(args, 'raw_decode', False))} "
        f"prose_head={has_prose_layout_head(model)} emit_ocr_regions={emit_ocr_active} "
        f"ocr_backend={ocr_backend_name} ocr_tier2={ocr_tier2_name} "
        f"ocr_rec_version={ocr_rec_version} "
        f"decoupled_ocr={decoupled_ocr_pass} ocr_conf_thresh={ocr_conf_thresh} "
        f"amp_dtype={amp_dtype} shard={shard_idx}/{num_shards}",
        flush=True,
    )
    dec_args = SimpleNamespace(
        max_dim=int(args.max_dim),
        min_max_dim=int(args.min_max_dim),
        area_budget=bool(getattr(args, "area_budget", False)),
        area_budget_max_edge=int(getattr(args, "area_budget_max_edge", 2048) or 2048),
        max_len=int(args.max_len),
        use_grammar=True,
        strict_grammar=False,
        use_mtp_spec=True,
        suppress_early_eos=bool(args.suppress_early_eos),
        eos_penalty=float(args.eos_penalty),
        eos_min_sys_gap=int(args.eos_min_sys_gap),
        eos_min_tokens_per_sys=int(args.eos_min_tokens_per_sys),
        all_rest_gate=bool(args.all_rest_gate),
        all_rest_max_bars=int(args.all_rest_max_bars),
        max_consec_rest_bars=int(args.max_consec_rest_bars),
        all_rest_penalty=float(args.all_rest_penalty),
        max_sys_overrun=max_sys_overrun,
        soft_sys_overrun_penalty=float(args.soft_sys_overrun_penalty),
        max_staves_per_measure=args.max_staves_per_measure,
        header_staff_cap_margin=header_staff_cap_margin,
        max_in_sys_measure_repeat=int(args.max_in_sys_measure_repeat),
        raw_decode=bool(getattr(args, "raw_decode", False)),
        bar_kv_rewind=bool(getattr(args, "bar_kv_rewind", False)),
        bar_kv_rewind_max_per_page=int(getattr(args, "bar_kv_rewind_max_per_page", 3) or 3),
        bar_kv_rewind_beam=int(getattr(args, "bar_kv_rewind_beam", 4) or 4),
        bar_kv_rewind_max_bar_toks=int(getattr(args, "bar_kv_rewind_max_bar_toks", 64) or 64),
        bar_kv_rewind_visual_kl=bool(getattr(args, "bar_kv_rewind_visual_kl", False)),
        rewind_visual_kl_thr=getattr(args, "rewind_visual_kl_thr", None),
        bar_kv_rewind_loop_dice_thr=float(getattr(args, "bar_kv_rewind_loop_dice_thr", 0.90)),
        bar_kv_rewind_max_lp_drop=float(getattr(args, "bar_kv_rewind_max_lp_drop", 1.8)),
        vcd_alpha=float(getattr(args, "vcd_alpha", 0.0)),
    )
    _, _, eos_id, _, _, _ = E._vocab_spec(int(cfg.vocab_size))
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    pages = manifest["pages"]
    pages = filter_pages_by_ids(
        pages,
        page_ids_arg=getattr(args, "page_ids", None),
        debug_subset=bool(getattr(args, "debug_subset", False)),
    )
    if int(args.limit_pages) > 0:
        pages = pages[: int(args.limit_pages)]
    pages = shard_pages(pages, shard_idx, num_shards)
    pred_dir = Path(args.pred_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)
    page_ids = [rec["page_id"] for rec in pages]
    page_flags: dict = {}
    _flags_path = flags_json_path(pred_dir, shard_idx, num_shards)
    if _flags_path.is_file():  # resumed run: keep flags of already-decoded pages
        page_flags.update(json.loads(_flags_path.read_text(encoding="utf-8")).get("pages", {}))
    page_ocr_regions: Dict[str, list[Dict[str, Any]]] = {}
    _ocr_summary_path = ocr_summary_json_path(pred_dir, shard_idx, num_shards)
    if emit_ocr_active:
        for pid in page_ids:
            p_ocr = ocr_page_json_path(pred_dir, pid)
            if p_ocr.is_file():
                try:
                    page_ocr_regions[pid] = list(
                        json.loads(p_ocr.read_text(encoding="utf-8")).get("ocr_regions", [])
                    )
                except Exception:
                    pass
    n_ok_rust, n_ok_empty, n_ok_py, n_fail = _count_export_tags(page_flags, page_ids)
    print(f"[ns-infer] rust bin: {rust_bin if rust_avail else 'absent (python fallback)'}", flush=True)
    use_struct_mbr = bool(args.struct_mbr)
    use_bar_zoom_repair = bool(getattr(args, "bar_zoom_repair", False))
    use_crop_dark_borders = bool(getattr(args, "crop_dark_borders", False))
    use_auto_bg_flat = bool(getattr(args, "auto_bg_flat", False))
    use_dewarp_2d_3band = bool(getattr(args, "dewarp_2d_3band", False))
    use_gated_no_dewarp = bool(getattr(args, "gated_no_dewarp", False))
    use_eos_retry = bool(getattr(args, "eos_retry", True)) and not bool(getattr(args, "raw_decode", False))
    use_router_pbt = bool(getattr(args, "router_percentile_border_thr", False))
    t0 = time.perf_counter()
    newly_decoded = 0
    _mbr_params = inspect.signature(struct_mbr.generate_mbr_views).parameters
    _rw_vkl_thr_arg = getattr(args, "rewind_visual_kl_thr", None)
    _rw_vkl_active = bool(getattr(args, "bar_kv_rewind", False)) and (
        float(_rw_vkl_thr_arg) > 0.0
        if _rw_vkl_thr_arg is not None
        else bool(getattr(args, "bar_kv_rewind_visual_kl", False))
    )
    _rw_vcd_active = bool(getattr(args, "bar_kv_rewind", False)) and (
        float(getattr(args, "vcd_alpha", 0.0) or 0.0) > 0.0
    )
    with (
        override_eval_max_mem_tokens(model, cfg, max_mem_tokens_override),
        override_eval_mode_gate_thresh(model, cfg, mode_gate_thresh_override),
        E.override_router_eval_thr(model, router_eval_thr_override),
        E.override_router_percentile_border_thr(model, use_router_pbt),
    ):
        mem_blank_cached: Optional[Any] = None
        if _rw_vkl_active or _rw_vcd_active:
            blank_pil = E.build_canonical_blank_pil(int(args.max_dim))
            blank_t = uni_omr._pil_to_chw_tensor(blank_pil).unsqueeze(0).to(device)
            with torch.inference_mode():
                with amp_utils.cuda_autocast(device, amp_dtype):
                    mem_blank_val, _, blank_rinfo = model.encode_image(blank_t, return_aux=False)
                    mem_blank_cached = (mem_blank_val, blank_rinfo.get("coord_feat"))
            del blank_t
        _valid_tags = {"ok-rust", "ok-empty-abstain"} | ({"ok-py-fallback"} if allow_py_fallback else set())
        prefetch_workers = max(0, int(getattr(args, "prefetch_workers", 2) or 0))
        export_workers = max(0, int(getattr(args, "export_workers", 4) or 0))
        flags_flush_interval = max(1, int(getattr(args, "flags_flush_interval", 10) or 10))
        raw_decode_flag = bool(getattr(args, "raw_decode", False))
        two_gear_flag = bool(getattr(args, "two_gear", False))
        land_min_h_cfg = (
            0
            if raw_decode_flag
            else int(getattr(args, "landscape_min_short_edge", DEFAULT_LANDSCAPE_MIN_SHORT_EDGE) or 0)
        )
        area_budget_flag = bool(getattr(args, "area_budget", False))
        area_budget_max_edge_cfg = int(getattr(args, "area_budget_max_edge", 2048) or 2048)

        pending_pages: list[Tuple[int, Mapping[str, Any]]] = []
        for i, rec in enumerate(pages, 1):
            pid = rec["page_id"]
            out_xml = pred_dir / f"{pid}.musicxml"
            _existing_pf = page_flags.get(pid)
            if (
                out_xml.is_file()
                and _existing_pf is not None
                and _existing_pf.get("export_tag") in _valid_tags
            ):
                continue
            pending_pages.append((i, rec))

        _pre_kwargs: Dict[str, Any] = {
            "raw_decode": raw_decode_flag,
            "use_crop_dark_borders": use_crop_dark_borders,
            "use_router_pbt": use_router_pbt,
            "use_auto_bg_flat": use_auto_bg_flat,
            "use_gated_no_dewarp": use_gated_no_dewarp,
            "use_dewarp_2d_3band": use_dewarp_2d_3band,
            "landscape_min_short_edge": land_min_h_cfg,
            "max_dim": int(args.max_dim),
            "min_max_dim": int(args.min_max_dim),
            "area_budget": area_budget_flag,
            "area_budget_max_edge": area_budget_max_edge_cfg,
            "two_gear": two_gear_flag,
            "dec_args": dec_args,
            "pre_tensor": True,
        }

        def _flush_progress_files() -> None:
            _ocr_telem: Optional[Dict[str, Any]] = None
            if emit_ocr_active:
                _scoped_ocr = {k: page_ocr_regions[k] for k in page_ids if k in page_ocr_regions}
                _ocr_telem = summarize_ocr_regions(_scoped_ocr)
                _atomic_write_text(_ocr_summary_path, json.dumps(_ocr_telem, indent=2))
            _n_rust, _n_empty, _n_py, _n_fail = _count_export_tags(page_flags, page_ids)
            _scoped_flags = {k: page_flags[k] for k in page_ids if k in page_flags}
            _flush_summ = build_ns_flags_summary(
                _scoped_flags,
                n_pages=len(pages),
                n_ok_rust=_n_rust,
                n_ok_empty=_n_empty,
                n_ok_py=_n_py,
                n_fail=_n_fail,
                max_len=int(args.max_len),
                mbr_enabled=use_struct_mbr,
                max_sys_overrun=max_sys_overrun,
                header_staff_cap_margin=header_staff_cap_margin,
                max_mem_tokens=max_mem_tokens_override,
                mode_gate_thresh=mode_gate_thresh_override,
                ocr_regions_enabled=emit_ocr_active,
                ocr_regions_telemetry=_ocr_telem,
                ocr_bridge_backend=ocr_backend_name,
                bar_zoom_repair_enabled=use_bar_zoom_repair,
            )
            _atomic_write_text(_flags_path, json.dumps(_flush_summ, indent=2))

        completed_since_flush = 0
        export_futures: collections.deque[concurrent.futures.Future[Any]] = collections.deque()
        deferred_ocr_pages: list[Dict[str, Any]] = []

        def _consume_export_result(
            res: Tuple[str, str, Dict[str, Any], Optional[list[Dict[str, Any]]]]
        ) -> str:
            nonlocal completed_since_flush
            done_pid, done_tag, done_pf, done_regions = res
            page_flags[done_pid] = done_pf
            if emit_ocr_active and done_regions is not None:
                page_ocr_regions[done_pid] = done_regions
            completed_since_flush += 1
            if completed_since_flush >= flags_flush_interval:
                _flush_progress_files()
                completed_since_flush = 0
            return done_tag

        def _drain_completed_exports(block: bool = False) -> None:
            if block:
                while export_futures:
                    _consume_export_result(export_futures.popleft().result())
                return
            remaining: collections.deque[concurrent.futures.Future[Any]] = collections.deque()
            while export_futures:
                fut = export_futures.popleft()
                if fut.done():
                    _consume_export_result(fut.result())
                else:
                    remaining.append(fut)
            export_futures.extend(remaining)

        _prefetch_pool_ctx = (
            concurrent.futures.ThreadPoolExecutor(max_workers=prefetch_workers)
            if prefetch_workers > 0 and len(pending_pages) > 1
            else contextlib.nullcontext(None)
        )
        _export_pool_ctx = (
            concurrent.futures.ThreadPoolExecutor(max_workers=export_workers)
            if export_workers > 0 and len(pending_pages) > 1
            else contextlib.nullcontext(None)
        )
        save_bekern_path = resolve_save_bekern_path(
            pred_dir, getattr(args, "save_bekern", None), shard_idx, num_shards
        )
        _preprocess_cfg_snapshot = _build_preprocess_cfg_from_args(args)
        _save_bekern_ctx: Any = contextlib.nullcontext(None)
        if save_bekern_path is not None:
            save_bekern_path.parent.mkdir(parents=True, exist_ok=True)
            _bekern_mode = (
                "a"
                if (save_bekern_path.is_file() and len(pending_pages) < len(pages))
                else "w"
            )
            _save_bekern_ctx = save_bekern_path.open(_bekern_mode, encoding="utf-8")

        with _prefetch_pool_ctx as prefetch_pool, _export_pool_ctx as export_pool, _save_bekern_ctx as save_bekern_fh:
            prefetch_window = max(2, prefetch_workers * 2) if prefetch_pool is not None else 0
            prefetch_queue: collections.deque[
                Tuple[int, Mapping[str, Any], concurrent.futures.Future[Dict[str, Any]]]
            ] = collections.deque()
            next_submit_idx = 0

            def _refill_prefetch() -> None:
                nonlocal next_submit_idx
                if prefetch_pool is None:
                    return
                while len(prefetch_queue) < prefetch_window and next_submit_idx < len(pending_pages):
                    p_i, p_rec = pending_pages[next_submit_idx]
                    next_submit_idx += 1
                    fut = prefetch_pool.submit(_preprocess_page_image, p_rec["image_path"], **_pre_kwargs)
                    prefetch_queue.append((p_i, p_rec, fut))

            _refill_prefetch()
            try:
                for idx_pos in range(len(pending_pages)):
                    if prefetch_pool is not None:
                        i, rec, pre_fut = prefetch_queue.popleft()
                        _refill_prefetch()
                        pre_bundle = pre_fut.result()
                    else:
                        i, rec = pending_pages[idx_pos]
                        pre_bundle = _preprocess_page_image(rec["image_path"], **_pre_kwargs)

                    pid = rec["page_id"]
                    out_xml = pred_dir / f"{pid}.musicxml"
                    work_rgb = pre_bundle["work_rgb"]
                    page_work_rgb = pre_bundle["page_work_rgb"]
                    pre_dewarp_rgb = pre_bundle["pre_dewarp_rgb"]
                    pil_im = pre_bundle["pil_im"]
                    img_t_cpu = pre_bundle["img_t_cpu"]
                    pre_meta = pre_bundle["pre_meta"]
                    page_dec_args = pre_bundle["page_dec_args"]

                    if two_gear_flag:
                        _tg_use_bf16 = amp_dtype == torch.bfloat16
                        _tg_amp_ctx = (
                            torch.autocast(device_type="cuda", dtype=amp_dtype)
                            if (device.type == "cuda" and amp_dtype is not None and not _tg_use_bf16)
                            else contextlib.nullcontext()
                        )
                        with torch.inference_mode(), _tg_amp_ctx:
                            tg_res = E.decode_two_gear_page(
                                work_rgb=page_work_rgb,
                                model=model,
                                cfg=cfg,
                                args=page_dec_args,
                                device=device,
                                use_bf16=_tg_use_bf16,
                                eos_id=eos_id,
                                compute_logprob=use_struct_mbr,
                                mem_blank=mem_blank_cached,
                            )
                        pre_meta["two_gear"] = tg_res.get("two_gear_meta")
                        tg_toks = list(tg_res["tokens"])
                        tg_aux = tg_res.get("aux_out") or {}
                        tg_toks_clean = tg_toks
                        tg_hyp_toks, _ = E.stitch_uni_tokens(tg_toks_clean, skip_dup_sys_trunc=True)
                        tg_pf = decode_flags.decode_flags(hit_eos=bool(tg_res["hit_eos"]), hyp_toks=tg_hyp_toks)
                        tg_pf["rest_bar_hyp_unreferenced"] = int(tg_pf.get("rest_bar_hyp", 0) or 0)
                        tg_pf["rest_bar_excess_unreferenced"] = True
                        tg_mtp = tg_res.get("mtp_stats")
                        _tg_emitted_sys = struct_mbr.count_emitted_systems(tg_toks_clean)
                        _tg_raw_sy = tg_aux.get("sys_y_norms")
                        if _tg_raw_sy is None:
                            _tg_raw_sy = tg_aux.get("sys_y")
                        _tg_valid_sy = (
                            decode_flags.validate_sys_y_norms(_tg_raw_sy, expected_n_systems=_tg_emitted_sys)
                            if _tg_emitted_sys > 0
                            else None
                        )
                        _tg_meta = tg_res.get("two_gear_meta")
                        _tg_n_bands = int(_tg_meta.get("n_bands", 1) or 1) if isinstance(_tg_meta, Mapping) else 1
                        _used_two_gear = bool(_tg_n_bands > 1)
                        pass1_cand = {
                            "view": "two_gear",
                            "used_two_gear": _used_two_gear,
                            "two_gear_meta": _tg_meta,
                            "toks": tg_toks_clean,
                            "hyp_toks": tg_hyp_toks,
                            "hit_eos": bool(tg_res["hit_eos"]),
                            "mean_logprob": tg_res.get("mean_logprob"),
                            "mtp_acc": (
                                float(tg_mtp["acceptance_rate"])
                                if isinstance(tg_mtp, dict) and tg_mtp.get("acceptance_rate") is not None
                                else None
                            ),
                            "sys_count_pred": tg_aux.get("sys_count_pred"),
                            "sys_y_norms": _tg_valid_sy,
                            "rewind_telemetry": tg_aux.get("rewind_telemetry"),
                            "prose_layout_out": tg_aux.get("prose_layout_out"),
                            "prose_bands": tg_aux.get("prose_bands"),
                            "emitted_sys": _tg_emitted_sys,
                            "rest_bar_excess": int(tg_pf.get("rest_bar_excess", 0) or 0),
                            "rest_bar_excess_unreferenced": True,
                            "pf": tg_pf,
                        }
                    else:
                        assert pil_im is not None
                        pass1_cand = _decode_view_candidate(
                            view_name="orig",
                            pil_im=pil_im,
                            model=model,
                            cfg=cfg,
                            dec_args=page_dec_args,
                            device=device,
                            eos_id=eos_id,
                            all_rest_gate=bool(args.all_rest_gate),
                            compute_logprob=use_struct_mbr,
                            mem_blank=mem_blank_cached,
                            amp_dtype=amp_dtype,
                            img_t_cpu=img_t_cpu,
                        )
                    selected_cand = pass1_cand
                    toks_clean = pass1_cand["toks"]
                    pf = dict(pass1_cand["pf"])
                    active_pil = None if two_gear_flag else pil_im
                    selected_work_rgb = page_work_rgb
                    selected_use_pre_dewarp = False
                    if pre_dewarp_rgb is not None and not is_valid_two_gear_cand(selected_cand):
                        _p_sys = pass1_cand.get("sys_count_pred")
                        if _p_sys is None:
                            _p_sys = pf.get("sys_count_pred")
                        _e_sys = int(pass1_cand.get("emitted_sys", pf.get("n_sys", 0)) or 0)
                        if _p_sys is not None and float(_p_sys) >= 1.5 and _e_sys < int(round(float(_p_sys))):
                            _retry_pil = uni_omr._resize_fullpage_pil(
                                pre_dewarp_rgb,
                                int(args.max_dim),
                                min_max_dim=int(args.min_max_dim),
                                area_budget=area_budget_flag,
                                max_edge=area_budget_max_edge_cfg,
                            )
                            _retry_cand = _decode_view_candidate(
                                view_name="no_dewarp_retry",
                                pil_im=_retry_pil,
                                model=model,
                                cfg=cfg,
                                dec_args=dec_args,
                                device=device,
                                eos_id=eos_id,
                                all_rest_gate=bool(args.all_rest_gate),
                                compute_logprob=use_struct_mbr,
                                mem_blank=mem_blank_cached,
                                amp_dtype=amp_dtype,
                            )
                            _r_sys = int(_retry_cand.get("emitted_sys", _retry_cand["pf"].get("n_sys", 0)) or 0)
                            pre_meta["gated_no_dewarp_retry"] = {
                                "triggered": True,
                                "orig_sys": _e_sys,
                                "retry_sys": _r_sys,
                                "pred_sys": round(float(_p_sys), 2),
                                "adopted": bool(_r_sys > _e_sys),
                            }
                            if _r_sys > _e_sys:
                                selected_cand = _retry_cand
                                toks_clean = _retry_cand["toks"]
                                pf = dict(_retry_cand["pf"])
                                active_pil = _retry_pil
                                selected_work_rgb = pre_dewarp_rgb
                                selected_use_pre_dewarp = True
                    if use_eos_retry:
                        if should_trigger_eos_retry(
                            selected_cand,
                            min_frac=float(getattr(args, "eos_retry_min_frac", 0.15)),
                        ):
                            _eos_retry_base_pil = (
                                active_pil
                                if active_pil is not None
                                else uni_omr._resize_fullpage_pil(
                                    page_work_rgb,
                                    int(page_dec_args.max_dim),
                                    min_max_dim=int(args.min_max_dim),
                                    area_budget=area_budget_flag,
                                    max_edge=area_budget_max_edge_cfg,
                                )
                            )
                            _eos_retry_args = build_eos_retry_dec_args(
                                page_dec_args,
                                retry_eos_penalty=float(getattr(args, "eos_retry_penalty", 20.0)),
                                hard_suppress_eos=True,
                            )
                            _eos_retry_pil = prepare_eos_retry_pil(
                                _eos_retry_base_pil,
                                scale_factor=float(
                                    getattr(_eos_retry_args, "eos_retry_scale_factor", DEFAULT_EOS_RETRY_SCALE_FACTOR)
                                ),
                                max_edge=max(
                                    int(page_dec_args.max_dim),
                                    area_budget_max_edge_cfg,
                                ),
                            )
                            _eos_retry_beam = int(getattr(_eos_retry_args, "beam_size", DEFAULT_EOS_RETRY_BEAM_SIZE))
                            _eos_retry_cand = _decode_view_candidate(
                                view_name="eos_retry",
                                pil_im=_eos_retry_pil,
                                model=model,
                                cfg=cfg,
                                dec_args=_eos_retry_args,
                                device=device,
                                eos_id=eos_id,
                                all_rest_gate=bool(args.all_rest_gate),
                                compute_logprob=use_struct_mbr,
                                mem_blank=mem_blank_cached,
                                amp_dtype=amp_dtype,
                                beam_size=_eos_retry_beam,
                            )
                            _eos_adopted = should_adopt_eos_retry(selected_cand, _eos_retry_cand)
                            pre_meta["eos_retry"] = {
                                "triggered": True,
                                "orig_sys": int(selected_cand.get("emitted_sys", 0) or 0),
                                "retry_sys": int(_eos_retry_cand.get("emitted_sys", 0) or 0),
                                "pred_sys": round(float(selected_cand["sys_count_pred"]), 2),
                                "orig_notes": count_note_tokens(selected_cand.get("toks") or ()),
                                "retry_notes": count_note_tokens(_eos_retry_cand.get("toks") or ()),
                                "retry_hit_eos": bool(_eos_retry_cand.get("hit_eos", False)),
                                "retry_wh": [_eos_retry_pil.width, _eos_retry_pil.height],
                                "retry_beam_size": _eos_retry_beam,
                                "adopted": bool(_eos_adopted),
                            }
                            if _eos_adopted:
                                selected_cand = _eos_retry_cand
                                toks_clean = _eos_retry_cand["toks"]
                                pf = dict(_eos_retry_cand["pf"])
                    _mbr_did_trigger = False
                    if use_struct_mbr:
                        if (
                            not is_valid_two_gear_cand(selected_cand)
                            and struct_mbr.should_trigger_struct_mbr(
                                pass1_cand, rest_bar_excess_unreferenced=True
                            )
                        ):
                            _mbr_did_trigger = True
                            _mbr_kwargs: Dict[str, Any] = {
                                "base_max_dim": int(args.max_dim),
                                "view_names": mbr_view_names,
                            }
                            if "min_max_dim" in _mbr_params:
                                _mbr_kwargs["min_max_dim"] = int(args.min_max_dim)
                            if "area_budget" in _mbr_params:
                                _mbr_kwargs["area_budget"] = area_budget_flag
                            if "area_budget_max_edge" in _mbr_params:
                                _mbr_kwargs["area_budget_max_edge"] = area_budget_max_edge_cfg
                            extra_views = struct_mbr.generate_mbr_views(work_rgb, **_mbr_kwargs)
                            mbr_view_images = {str(view["name"]): view["image"] for view in extra_views}
                            candidates = [pass1_cand]
                            for view in extra_views:
                                candidates.append(
                                    _decode_view_candidate(
                                        view_name=str(view["name"]),
                                        pil_im=view["image"],
                                        model=model,
                                        cfg=cfg,
                                        dec_args=dec_args,
                                        device=device,
                                        eos_id=eos_id,
                                        all_rest_gate=bool(args.all_rest_gate),
                                        compute_logprob=True,
                                        mem_blank=mem_blank_cached,
                                        amp_dtype=amp_dtype,
                                    )
                                )
                            winner = struct_mbr.select_best_mbr_candidate(candidates)
                            selected_cand = winner
                            toks_clean = winner["toks"]
                            pf = dict(winner["pf"])
                            _winner_view = str(winner.get("view", "orig"))
                            if _winner_view in mbr_view_images:
                                selected_work_rgb = mbr_view_images[_winner_view]
                                selected_use_pre_dewarp = False
                            elif winner is pass1_cand:
                                selected_work_rgb = page_work_rgb
                                selected_use_pre_dewarp = False
                            pf["mbr_triggered"] = True
                            pf["mbr_swapped"] = bool(winner["mbr_swapped"])
                            pf["mbr_selected_view"] = str(winner.get("view", "orig"))
                            pf["mbr_score"] = round(float(winner["mbr_score"]), 4)
                        else:
                            pf["mbr_triggered"] = False
                            pf["mbr_swapped"] = False
                            pf["mbr_selected_view"] = (
                                "two_gear" if is_valid_two_gear_cand(selected_cand) else "orig"
                            )
                    if pre_meta:
                        pf["pre_meta"] = pre_meta
                    if selected_cand.get("rewind_telemetry") is not None:
                        pf["rewind_telemetry"] = selected_cand["rewind_telemetry"]
                    if pass1_cand.get("sys_count_pred") is not None:
                        pf["sys_count_pred"] = round(float(pass1_cand["sys_count_pred"]), 4)
                    pf["flat_legacy_header"] = bool(
                        "<schema:full>" in toks_clean and "<staff-def>" not in toks_clean
                    )
                    pf["schema_v1"] = bool("<schema:v1>" in toks_clean)
                    pf["schema_v2a"] = bool("<schema:v2a>" in toks_clean or "<schema:v2>" in toks_clean)

                    _page_regions: Optional[list[Dict[str, Any]]] = None
                    _bridge_regions: Optional[list[Dict[str, Any]]] = None
                    _page_sys_y: Optional[list[Any]] = None
                    _extracted_regions: Optional[list[Dict[str, Any]]] = None

                    def _resolve_page_sys_y() -> Optional[list[Any]]:
                        _n_sys_hint = int(
                            selected_cand.get("emitted_sys")
                            or struct_mbr.count_emitted_systems(toks_clean)
                            or 0
                        )
                        _raw_page_sy = selected_cand.get("sys_y_norms")
                        if _raw_page_sy is None:
                            _raw_page_sy = selected_cand.get("sys_y")
                        _sy_valid = (
                            decode_flags.validate_sys_y_norms(
                                _raw_page_sy, expected_n_systems=_n_sys_hint
                            )
                            if _n_sys_hint > 0
                            else None
                        )
                        if _sy_valid is None and not is_empty_abstention(toks_clean):
                            _sy_valid = _estimate_sys_y_norms_from_image(
                                selected_work_rgb, n_systems=_n_sys_hint
                            )
                        return _sy_valid

                    if use_bar_zoom_repair and not is_empty_abstention(toks_clean):
                        if bar_zoom_repair.find_broken_meter_bars(toks_clean):
                            _page_sys_y = _resolve_page_sys_y()
                            _bz_sp, _bz_sp_conf = staff_space_norm.estimate_staff_space_px(
                                selected_work_rgb
                            )
                            _bz_est_sp = (
                                float(_bz_sp)
                                if (_bz_sp_conf >= 0.25 and math.isfinite(float(_bz_sp)) and float(_bz_sp) > 0.0)
                                else bar_zoom_repair.DEFAULT_EST_SP_PX
                            )

                            def _decode_zoom_band(
                                band_rgb: np.ndarray,
                                *,
                                y_range_norm: Sequence[float],
                                scale_id: int = 1,
                            ) -> list[str]:
                                band_pil = (
                                    Image.fromarray(band_rgb)
                                    if isinstance(band_rgb, np.ndarray)
                                    else band_rgb
                                )
                                band_t = uni_omr._pil_to_chw_tensor(band_pil).unsqueeze(0).to(device)
                                band_aux: Dict[str, Any] = {}
                                band_dec_args = SimpleNamespace(**vars(page_dec_args))
                                band_dec_args.max_len = min(
                                    int(getattr(page_dec_args, "max_len", 4096) or 4096),
                                    2048,
                                )
                                _bz_use_bf16 = amp_dtype == torch.bfloat16
                                _bz_amp_ctx = (
                                    torch.autocast(device_type="cuda", dtype=amp_dtype)
                                    if (device.type == "cuda" and amp_dtype is not None and not _bz_use_bf16)
                                    else contextlib.nullcontext()
                                )
                                with torch.inference_mode(), _bz_amp_ctx:
                                    b_seq, _, _, _ = E._decode_single_view(
                                        model=model,
                                        cfg=cfg,
                                        img_t=band_t,
                                        args=band_dec_args,
                                        device=device,
                                        use_bf16=_bz_use_bf16,
                                        beam_size=1,
                                        beam_length_penalty=0.6,
                                        measure_beam_size=1,
                                        compute_logprob=False,
                                        ilms_alpha=0.0,
                                        ilms_conf_thr=0.85,
                                        mem_blank=mem_blank_cached,
                                        aux_out=band_aux,
                                        scale_id=int(scale_id),
                                        y_range_norm=list(y_range_norm),
                                    )
                                b_ids = b_seq[0].detach().cpu().tolist()
                                del band_t, b_seq
                                b_toks = E.decode_uni_compat(
                                    b_ids,
                                    vocab_size=int(cfg.vocab_size),
                                    skip_special=True,
                                    text_spans=band_aux.get("text_spans"),
                                )
                                if eos_id not in b_ids[1:]:
                                    b_toks = E.trim_truncated_tokens(
                                        b_toks, vocab_size=int(cfg.vocab_size)
                                    )
                                return list(b_toks)

                            toks_clean, _bz_stats = bar_zoom_repair.repair_broken_bars_highres(
                                toks_clean,
                                selected_work_rgb,
                                _page_sys_y,
                                _decode_zoom_band,
                                est_sp_px=_bz_est_sp,
                            )
                        else:
                            _bz_stats = {
                                "n_broken_found": 0,
                                "n_targeted": 0,
                                "n_systems_cropped": 0,
                                "n_decode_calls": 0,
                                "n_repaired": 0,
                                "n_rejected": 0,
                                "repaired_bars": [],
                                "rejected_bars": [],
                                "elapsed_ms": 0.0,
                            }
                        pf["bar_zoom_repair"] = _bz_stats

                    if emit_ocr_active or ocr_requested or save_bekern_fh is not None:
                        if _page_sys_y is None:
                            _page_sys_y = _resolve_page_sys_y()
                        _extracted_regions = extract_page_ocr_regions(
                            selected_cand,
                            tokens=toks_clean,
                            score_thresh=getattr(args, "prose_score_thresh", DEFAULT_PROSE_SCORE_THRESH),
                            topk=int(getattr(args, "prose_topk", 64)),
                            nms_iou=float(getattr(args, "prose_nms_iou", DEFAULT_PROSE_NMS_IOU)),
                            sys_y_norms=_page_sys_y,
                        )
                        if emit_ocr_active:
                            _page_regions = _extracted_regions
                        _bridge_regions = _extracted_regions

                    if save_bekern_fh is not None:
                        _prose_peaks_raw = (
                            extract_prose_peaks_raw(selected_cand, score_thresh=0.05, topk=128)
                            if has_prose_layout_head(model)
                            else None
                        )
                        _bekern_row = {
                            "page_id": str(pid),
                            "domain": str(rec.get("domain", "")),
                            "toks_clean": list(toks_clean),
                            "ocr_regions": list(_extracted_regions or []) if emit_ocr_active else None,
                            "prose_peaks_raw": _prose_peaks_raw,
                            "prose_layout_trained": prose_layout_trained_flag,
                            "sys_y_norms": _page_sys_y,
                            "preprocess_cfg": dict(_preprocess_cfg_snapshot),
                            "pf": dict(pf),
                        }
                        save_bekern_fh.write(json.dumps(_bekern_row, ensure_ascii=False) + "\n")
                        save_bekern_fh.flush()

                    if decoupled_ocr_pass:
                        deferred_ocr_pages.append(
                            {
                                "i": i,
                                "pid": pid,
                                "image_path": rec["image_path"],
                                "out_xml": out_xml,
                                "toks_clean": list(toks_clean),
                                "pf": dict(pf),
                                "page_regions": _page_regions,
                                "bridge_regions": list(_bridge_regions or []),
                                "prose_regions": selected_cand.get("prose_regions"),
                                "prose_layout_trained": prose_layout_trained_flag,
                                "sys_y_norms": _page_sys_y,
                                "use_pre_dewarp": bool(selected_use_pre_dewarp),
                            }
                        )
                        tag_disp = "deferred-ocr"
                    else:
                        if ocr_backend is not None and not is_empty_abstention(toks_clean):
                            # Inference must NEVER peek at benchmark manifest GT domain labels;
                            # HybridOCRBackend escalates strictly on Tier-1 confidence/image signals.
                            toks_clean, _ocr_bridge_stats = ocr_bridge.refine_bekern_with_ocr(
                                toks_clean,
                                np.asarray(selected_work_rgb.convert("RGB")),
                                _bridge_regions or [],
                                ocr_backend,
                                conf_thresh=ocr_conf_thresh,
                                is_handwritten=False,
                                sys_y_norms=_page_sys_y,
                                prose_regions=selected_cand.get("prose_regions") or _bridge_regions,
                                prose_layout_trained=prose_layout_trained_flag,
                            )
                            pf["ocr_bridge"] = _ocr_bridge_stats

                        # Pass pre-stitched toks_clean (with <sys> intact) so _prepare_bekern_and_breaks
                        # accurately injects <print new-system="yes"/> and preserves bekern-full <sys> anchors.
                        if export_pool is not None:
                            export_futures.append(
                                export_pool.submit(
                                    _export_page_artifacts,
                                    pid=pid,
                                    toks_clean=toks_clean,
                                    out_xml=out_xml,
                                    pred_dir=pred_dir,
                                    rust_avail=rust_avail,
                                    allow_py_fallback=allow_py_fallback,
                                    pf=pf,
                                    emit_ocr_active=emit_ocr_active,
                                    page_regions=_page_regions,
                                )
                            )
                            _drain_completed_exports(block=False)
                            tag_disp = "queued-export"
                        else:
                            tag_disp = _consume_export_result(
                                _export_page_artifacts(
                                    pid=pid,
                                    toks_clean=toks_clean,
                                    out_xml=out_xml,
                                    pred_dir=pred_dir,
                                    rust_avail=rust_avail,
                                    allow_py_fallback=allow_py_fallback,
                                    pf=pf,
                                    emit_ocr_active=emit_ocr_active,
                                    page_regions=_page_regions,
                                )
                            )

                    newly_decoded += 1
                    if device.type == "cuda" and (
                        _mbr_did_trigger or torch.cuda.memory_reserved(device) > 10 * 1024**3
                    ):
                        torch.cuda.empty_cache()
                    if i % 20 == 0 or i == len(pages):
                        print(f"[ns-infer] {i}/{len(pages)} pages decoded ({pid}, {tag_disp})", flush=True)
            finally:
                _drain_completed_exports(block=True)
                if completed_since_flush > 0:
                    _flush_progress_files()
                    completed_since_flush = 0

    # Release UniOMR model weights & VRAM before any decoupled post-decode OCR pass
    # (e.g. --ocr-backend hybrid --ocr-tier2 paddleocr_vl) so models never co-reside in VRAM.
    del model
    mem_blank_cached = None
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if decoupled_ocr_pass and deferred_ocr_pages:
        print(
            f"[ns-infer] decoupled post-decode OCR pass ({ocr_backend_name}/{ocr_tier2_name}): "
            f"{len(deferred_ocr_pages)} pages after unloading UniOMR",
            flush=True,
        )
        ocr_backend = _build_ocr_backend_from_args(args, device_str=str(device))
        _pre_kwargs_ocr = dict(_pre_kwargs)
        _pre_kwargs_ocr["pre_tensor"] = False
        _ocr_export_pool_ctx = (
            concurrent.futures.ThreadPoolExecutor(max_workers=export_workers)
            if export_workers > 0 and len(deferred_ocr_pages) > 1
            else contextlib.nullcontext(None)
        )
        try:
            with _ocr_export_pool_ctx as ocr_export_pool:
                for item in deferred_ocr_pages:
                    d_i = item["i"]
                    d_pid = item["pid"]
                    d_toks = item["toks_clean"]
                    d_pf = item["pf"]
                    if ocr_backend is not None and not is_empty_abstention(d_toks):
                        d_pre = _preprocess_page_image(item["image_path"], **_pre_kwargs_ocr)
                        d_work_rgb = (
                            d_pre["pre_dewarp_rgb"]
                            if item.get("use_pre_dewarp") and d_pre.get("pre_dewarp_rgb") is not None
                            else d_pre["page_work_rgb"]
                        )
                        d_toks, _ocr_bridge_stats = ocr_bridge.refine_bekern_with_ocr(
                            d_toks,
                            np.asarray(d_work_rgb.convert("RGB")),
                            item["bridge_regions"],
                            ocr_backend,
                            conf_thresh=ocr_conf_thresh,
                            is_handwritten=False,
                            sys_y_norms=item.get("sys_y_norms"),
                            prose_regions=item.get("prose_regions") or item["bridge_regions"],
                            prose_layout_trained=item.get("prose_layout_trained"),
                        )
                        d_pf["ocr_bridge"] = _ocr_bridge_stats
                    if ocr_export_pool is not None:
                        export_futures.append(
                            ocr_export_pool.submit(
                                _export_page_artifacts,
                                pid=d_pid,
                                toks_clean=d_toks,
                                out_xml=item["out_xml"],
                                pred_dir=pred_dir,
                                rust_avail=rust_avail,
                                allow_py_fallback=allow_py_fallback,
                                pf=d_pf,
                                emit_ocr_active=emit_ocr_active,
                                page_regions=item["page_regions"],
                            )
                        )
                        _drain_completed_exports(block=False)
                        d_tag_disp = "queued-export"
                    else:
                        d_tag_disp = _consume_export_result(
                            _export_page_artifacts(
                                pid=d_pid,
                                toks_clean=d_toks,
                                out_xml=item["out_xml"],
                                pred_dir=pred_dir,
                                rust_avail=rust_avail,
                                allow_py_fallback=allow_py_fallback,
                                pf=d_pf,
                                emit_ocr_active=emit_ocr_active,
                                page_regions=item["page_regions"],
                            )
                        )
                    if d_i % 20 == 0 or d_i == len(pages):
                        print(
                            f"[ns-infer] post-decode OCR {d_i}/{len(pages)} ({d_pid}, {d_tag_disp})",
                            flush=True,
                        )
        finally:
            _drain_completed_exports(block=True)
            if completed_since_flush > 0:
                _flush_progress_files()
                completed_since_flush = 0
            _unload_ocr_backend(ocr_backend)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    dt = time.perf_counter() - t0
    n_ok_rust, n_ok_empty, n_ok_py, n_fail = _count_export_tags(page_flags, page_ids)
    _scoped_flags = {k: page_flags[k] for k in page_ids if k in page_flags}
    _final_ocr_telem: Optional[Dict[str, Any]] = None
    if emit_ocr_active:
        _scoped_ocr = {k: page_ocr_regions[k] for k in page_ids if k in page_ocr_regions}
        _final_ocr_telem = summarize_ocr_regions(_scoped_ocr)
        _atomic_write_text(_ocr_summary_path, json.dumps(_final_ocr_telem, indent=2))
    summ = build_ns_flags_summary(
        _scoped_flags,
        n_pages=len(pages),
        n_ok_rust=n_ok_rust,
        n_ok_empty=n_ok_empty,
        n_ok_py=n_ok_py,
        n_fail=n_fail,
        max_len=int(args.max_len),
        mbr_enabled=use_struct_mbr,
        max_sys_overrun=max_sys_overrun,
        header_staff_cap_margin=header_staff_cap_margin,
        max_mem_tokens=max_mem_tokens_override,
        mode_gate_thresh=mode_gate_thresh_override,
        ocr_regions_enabled=emit_ocr_active,
        ocr_regions_telemetry=_final_ocr_telem,
        ocr_bridge_backend=ocr_backend_name,
        bar_zoom_repair_enabled=use_bar_zoom_repair,
    )
    _atomic_write_text(_flags_path, json.dumps(summ, indent=2))
    mbr_msg = (
        f" mbr_triggered={summ['mbr_triggered_count']} mbr_swapped={summ['mbr_swapped_count']}"
        if use_struct_mbr
        else ""
    )
    ocr_msg = (
        f" ocr_regions={_final_ocr_telem['total_regions']} "
        f"(mean={_final_ocr_telem['mean_regions_per_page']}/p, rot={_final_ocr_telem['rotated_region_count']})"
        if _final_ocr_telem is not None
        else ""
    )
    ocr_bridge_msg = (
        f" ocr_bridge[{ocr_backend_name}]: replaced={summ['ocr_bridge_spans_replaced']} "
        f"kept_omr={summ['ocr_bridge_spans_kept_omr']} "
        f"dummy_skip={summ['ocr_bridge_dummy_bbox_skipped']} "
        f"ms={summ['ocr_bridge_total_ms']}"
        if ocr_backend_name != "none"
        else ""
    )
    print(
        f"[ns-infer] decode flags: truncated={summ['truncated_count']} no_eos={summ['no_eos_count']} "
        f"rest_bar_hyp_unreferenced={summ['rest_bar_hyp_unreferenced']}{mbr_msg}{ocr_msg}{ocr_bridge_msg}",
        flush=True,
    )
    if n_ok_py:
        print(f"[ns-infer] WARNING: {n_ok_py} pages used the python fallback exporter", flush=True)
    print(
        f"[ns-infer] DONE {len(pages)} pages in {dt:.1f}s "
        f"(rust={n_ok_rust}, empty-abstain={n_ok_empty}, py-fallback={n_ok_py}, fail={n_fail}) -> {pred_dir}",
        flush=True,
    )
    if n_fail > 0:
        return 2
    if n_ok_py > 0 and not allow_py_fallback:
        print(
            f"[ns-infer] ERROR: {n_ok_py} page(s) fell back to Python exporter with --allow-py-fallback=False.",
            flush=True,
        )
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

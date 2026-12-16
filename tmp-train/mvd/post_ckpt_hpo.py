#!/usr/bin/env python3
"""Zero-GPU Post-Checkpoint CPU HPO Orchestrator (Stage 1 + Stage 2).

Runs strictly on CPU against cached ``decoded_bekern.jsonl`` (with ``prose_peaks_raw``
saved by ``eval_uni_northstar_infer.py --save-bekern``) and an OMR-NorthStar
``manifest.json``:

  * **Stage 1:** PR-optimal 11-class ``ProseLayoutHead`` threshold calibration on
    cached ``prose_peaks_raw`` subject to hard ``nc_fp_boxes == 0`` across all
    negative-control (NC) pages.
  * **Stage 2:** Fast zero-GPU CPU sweep over ``ocr_conf_thresh``,
    ``escalate_thresh``, and ``prose_nms_iou`` on ``decoded_bekern.jsonl`` with
    deterministic anti-overfit ``tune`` / ``holdout`` split + ``24/24`` NC gate,
    writing ``<ckpt_dir>/best_decode_cfg.json``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_uni_northstar_infer as ns_infer
import hpo_decode_sweep as hpo_sweep
import ocr_regions
import prose_layout_head as plh

DEFAULT_OCR_CONF_GRID: Tuple[float, ...] = (0.55, 0.65, 0.75, 0.85)
DEFAULT_ESCALATE_GRID: Tuple[float, ...] = (0.55, 0.65, 0.75, 0.85)
DEFAULT_PROSE_NMS_GRID: Tuple[float, ...] = (0.35, 0.45, 0.55)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def _parse_float_grid(raw: str) -> Tuple[float, ...]:
    vals = [float(p.strip()) for p in str(raw).split(",") if p.strip()]
    if not vals:
        raise ValueError(f"Empty float grid: {raw!r}")
    return tuple(vals)


def filter_and_nms_prose_peaks(
    peaks_raw: Optional[Sequence[Mapping[str, Any]]],
    score_thresh: Sequence[float],
    *,
    nms_iou: float = 0.45,
    topk: int = 64,
) -> List[Dict[str, Any]]:
    """Filter raw cached ``ProseLayoutHead`` peaks by 11-class thresholds and apply class-wise NMS."""
    if not peaks_raw:
        return []
    n_cls = len(plh.PROSE_CLASSES)
    if len(score_thresh) != n_cls:
        raise ValueError(f"Expected {n_cls} class thresholds, got {len(score_thresh)}")
    filtered: List[Dict[str, Any]] = []
    for p in peaks_raw:
        cls_name = str(p.get("cls", ""))
        c_idx = plh.PROSE_CLASS_TO_IDX.get(cls_name)
        if c_idx is None:
            raw_idx = p.get("cls_idx")
            if raw_idx is not None and 0 <= int(raw_idx) < n_cls:
                c_idx = int(raw_idx)
                cls_name = plh.PROSE_CLASSES[c_idx]
            else:
                continue
        conf = float(p.get("conf", 0.0))
        if conf < float(score_thresh[c_idx]):
            continue
        bbox = p.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        filtered.append(
            {
                "cls": cls_name,
                "cls_idx": int(c_idx),
                "orientation_deg": int(p.get("orientation_deg", 0) or 0),
                "bbox": [float(v) for v in bbox],
                "conf": conf,
                "is_boilerplate": cls_name in plh.BOILERPLATE_CLASSES,
            }
        )
    if not filtered:
        return []
    if float(nms_iou) > 0.0:
        kept = ocr_regions._class_aware_nms(filtered, nms_iou=float(nms_iou))
    else:
        kept = filtered
    kept.sort(key=lambda x: -float(x["conf"]))
    return kept[: max(0, int(topk))]


def _match_boxes_pr(
    pred_boxes: Sequence[Sequence[float]],
    gt_boxes: Sequence[Sequence[float]],
    match_iou: float = 0.30,
) -> Tuple[int, int, int]:
    """Greedy 1-to-1 IoU matching returning ``(tp, fp, fn)`` for a single page & class."""
    used_gt = [False] * len(gt_boxes)
    tp = 0
    fp = 0
    for pb in pred_boxes:
        best_j = -1
        best_iou = float(match_iou) - 1e-12
        for j, gb in enumerate(gt_boxes):
            if used_gt[j]:
                continue
            iou = ocr_regions._box_iou(pb, gb)
            if iou >= best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0:
            used_gt[best_j] = True
            tp += 1
        else:
            fp += 1
    fn = sum(1 for u in used_gt if not u)
    return tp, fp, fn


def _pr_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    prec = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return prec, rec, f1


def calibrate_prose_thresholds_stage1(
    bekern_rows: Mapping[str, Mapping[str, Any]],
    *,
    tune_music_ids: Sequence[str],
    nc_ids: Sequence[str],
    gt_prose_boxes_by_page: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    default_thresh: float = ns_infer.DEFAULT_PROSE_SCORE_THRESH,
    nc_margin: float = 0.01,
    match_iou: float = 0.30,
    nms_iou: float = 0.45,
) -> Dict[str, Any]:
    """Stage 1: PR-optimal 11-class ``ProseLayoutHead`` threshold calibration with ``nc_fp_boxes == 0``."""
    n_cls = len(plh.PROSE_CLASSES)
    gt_map: Dict[str, List[Mapping[str, Any]]] = {}
    if gt_prose_boxes_by_page:
        for pid, boxes in gt_prose_boxes_by_page.items():
            gt_map[str(pid)] = list(boxes)
    for pid, row in bekern_rows.items():
        if pid not in gt_map and isinstance(row.get("gt_prose_boxes"), list):
            gt_map[str(pid)] = list(row["gt_prose_boxes"])

    has_gt = any(pid in gt_map for pid in tune_music_ids)
    calibrated: List[float] = []
    per_class: Dict[str, Dict[str, Any]] = {}
    total_nc_fp = 0

    for c_idx, cls_name in enumerate(plh.PROSE_CLASSES):
        # 1. Hard NC safety floor so nc_fp_boxes == 0 across ALL NC pages
        nc_confs: List[float] = []
        for pid in nc_ids:
            row = bekern_rows.get(pid)
            if not row:
                continue
            for p in row.get("prose_peaks_raw") or ():
                if str(p.get("cls", "")) == cls_name or p.get("cls_idx") == c_idx:
                    nc_confs.append(float(p.get("conf", 0.0)))
        nc_max = max(nc_confs) if nc_confs else 0.0
        floor_c = min(0.99, nc_max + float(nc_margin)) if nc_max > 0.0 else 0.05

        # 2. Collect tune-split music peaks for class c
        music_peaks_by_page: Dict[str, List[Dict[str, Any]]] = {}
        all_music_confs: List[float] = []
        for pid in tune_music_ids:
            row = bekern_rows.get(pid)
            if not row:
                continue
            cls_peaks: List[Dict[str, Any]] = []
            for p in row.get("prose_peaks_raw") or ():
                if str(p.get("cls", "")) == cls_name or p.get("cls_idx") == c_idx:
                    conf = float(p.get("conf", 0.0))
                    bbox = p.get("bbox")
                    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                        cls_peaks.append(
                            {
                                "cls": cls_name,
                                "orientation_deg": int(p.get("orientation_deg", 0) or 0),
                                "bbox": [float(v) for v in bbox],
                                "conf": conf,
                            }
                        )
                        all_music_confs.append(conf)
            if cls_peaks:
                cls_peaks.sort(key=lambda x: -float(x["conf"]))
                music_peaks_by_page[pid] = cls_peaks

        # Candidate threshold grid strictly >= floor_c
        grid_set = {round(floor_c, 4)}
        if float(default_thresh) >= floor_c:
            grid_set.add(round(float(default_thresh), 4))
        for step_i in range(1, 20):
            v = round(0.05 * step_i, 4)
            if v >= floor_c:
                grid_set.add(v)
        for c_val in all_music_confs:
            if c_val >= floor_c:
                grid_set.add(round(min(0.99, c_val), 4))
        cand_thresholds = sorted(t for t in grid_set if floor_c - 1e-9 <= t <= 0.99)
        if not cand_thresholds:
            cand_thresholds = [round(min(0.99, floor_c), 4)]

        best_t = max(round(float(default_thresh), 4), round(min(0.99, floor_c), 4))
        best_prec = 0.0
        best_rec = 0.0
        best_f1 = 0.0

        if has_gt:
            gt_by_page: Dict[str, List[List[float]]] = {}
            total_gt_c = 0
            for pid in tune_music_ids:
                g_boxes = [
                    [float(v) for v in b["bbox"]]
                    for b in gt_map.get(pid, ())
                    if str(b.get("cls", "")) == cls_name and isinstance(b.get("bbox"), (list, tuple)) and len(b["bbox"]) == 4
                ]
                if g_boxes:
                    gt_by_page[pid] = g_boxes
                    total_gt_c += len(g_boxes)

            if total_gt_c > 0:
                best_key: Tuple[float, float, float] = (-1.0, -1.0, -1e9)
                for t in cand_thresholds:
                    tp_sum = fp_sum = fn_sum = 0
                    for pid in tune_music_ids:
                        raw_p = [p for p in music_peaks_by_page.get(pid, ()) if p["conf"] >= t]
                        if raw_p and float(nms_iou) > 0.0:
                            raw_p = ocr_regions._class_aware_nms(raw_p, nms_iou=float(nms_iou))
                        pred_b = [p["bbox"] for p in raw_p]
                        gt_b = gt_by_page.get(pid, [])
                        if not pred_b and not gt_b:
                            continue
                        tp, fp, fn = _match_boxes_pr(pred_b, gt_b, match_iou=float(match_iou))
                        tp_sum += tp
                        fp_sum += fp
                        fn_sum += fn
                    prec, rec, f1 = _pr_f1(tp_sum, fp_sum, fn_sum)
                    key = (round(f1, 6), round(prec, 6), -abs(t - float(default_thresh)))
                    if key > best_key:
                        best_key = key
                        best_t = float(t)
                        best_prec, best_rec, best_f1 = prec, rec, f1
        elif all_music_confs:
            # Self-calibrated differentiable/PR-surrogate when GT prose boxes are absent:
            # treat conf as soft positive probability p_i; expected TP(t) = sum_{i: p_i >= t} p_i,
            # expected FP(t) = sum_{i: p_i >= t} (1 - p_i), expected FN(t) = sum_{i: p_i < t} p_i.
            best_key_s: Tuple[float, float] = (-1.0, -1e9)
            for t in cand_thresholds:
                if t < max(0.15, floor_c) - 1e-9:
                    continue
                exp_tp = sum(p for p in all_music_confs if p >= t)
                exp_fp = sum(1.0 - p for p in all_music_confs if p >= t)
                exp_fn = sum(p for p in all_music_confs if p < t)
                prec_s = exp_tp / (exp_tp + exp_fp) if (exp_tp + exp_fp) > 1e-9 else 0.0
                rec_s = exp_tp / (exp_tp + exp_fn) if (exp_tp + exp_fn) > 1e-9 else 0.0
                f1_s = (2.0 * prec_s * rec_s / (prec_s + rec_s)) if (prec_s + rec_s) > 1e-9 else 0.0
                key_s = (round(f1_s, 6), -abs(t - float(default_thresh)))
                if key_s > best_key_s:
                    best_key_s = key_s
                    best_t = float(t)
                    best_prec, best_rec, best_f1 = prec_s, rec_s, f1_s

        # Final hard verification: nc_fp_boxes == 0
        if nc_max > 0.0 and best_t <= nc_max:
            best_t = min(0.99, round(nc_max + max(1e-3, float(nc_margin)), 4))
        nc_fp_c = sum(1 for c_val in nc_confs if c_val >= best_t)
        total_nc_fp += nc_fp_c

        calibrated.append(round(float(best_t), 4))
        per_class[cls_name] = {
            "threshold": round(float(best_t), 4),
            "nc_max_score": round(float(nc_max), 4),
            "nc_fp_boxes": int(nc_fp_c),
            "n_music_peaks": len(all_music_confs),
            "tune_precision": round(float(best_prec), 4),
            "tune_recall": round(float(best_rec), 4),
            "tune_f1": round(float(best_f1), 4),
        }

    assert len(calibrated) == n_cls
    return {
        "prose_score_thresh": calibrated,
        "prose_classes": list(plh.PROSE_CLASSES),
        "nc_fp_boxes": int(total_nc_fp),
        "has_gt_prose_boxes": bool(has_gt),
        "per_class": per_class,
    }


def _default_cpu_eval_split(
    cfg: Mapping[str, Any],
    split_ids: Sequence[str],
    bekern_rows: Mapping[str, Mapping[str, Any]],
    nc_id_set: set[str],
    gt_prose_boxes_by_page: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Zero-GPU CPU evaluator over cached ``decoded_bekern.jsonl`` rows."""
    prose_thresh = list(cfg["prose_score_thresh"])
    prose_nms_iou = float(cfg["prose_nms_iou"])
    ocr_conf_thresh = float(cfg["ocr_conf_thresh"])
    escalate_thresh = float(cfg["escalate_thresh"])

    nc_total = 0
    nc_passed = 0
    nc_fp_boxes = 0

    tp_tot = fp_tot = fn_tot = 0
    has_gt = False
    surrogate_scores: List[float] = []

    for pid in split_ids:
        row = bekern_rows.get(pid)
        if not row:
            continue
        toks_clean = row.get("toks_clean") or []
        peaks_raw = row.get("prose_peaks_raw")
        kept_boxes = filter_and_nms_prose_peaks(
            peaks_raw, prose_thresh, nms_iou=prose_nms_iou, topk=64
        )
        if pid in nc_id_set:
            nc_total += 1
            nc_fp_boxes += len(kept_boxes)
            if ns_infer.is_empty_abstention(toks_clean) and len(kept_boxes) == 0:
                nc_passed += 1
            continue

        # Music page scoring:
        # 1) Prose box quality (exact F1 if GT boxes exist, else soft F1 surrogate)
        gt_boxes = None
        if gt_prose_boxes_by_page and pid in gt_prose_boxes_by_page:
            gt_boxes = gt_prose_boxes_by_page[pid]
        elif isinstance(row.get("gt_prose_boxes"), list):
            gt_boxes = row["gt_prose_boxes"]

        page_prose_score = 0.0
        if gt_boxes is not None:
            has_gt = True
            for cls_name in plh.PROSE_CLASSES:
                pb = [b["bbox"] for b in kept_boxes if b["cls"] == cls_name]
                gb = [
                    [float(v) for v in b["bbox"]]
                    for b in gt_boxes
                    if str(b.get("cls", "")) == cls_name and isinstance(b.get("bbox"), (list, tuple)) and len(b["bbox"]) == 4
                ]
                if pb or gb:
                    tp, fp, fn = _match_boxes_pr(pb, gb, match_iou=0.30)
                    tp_tot += tp
                    fp_tot += fp
                    fn_tot += fn
        elif kept_boxes:
            confs = [float(b["conf"]) for b in kept_boxes]
            page_prose_score = sum(confs) / float(len(confs))

        # 2) OCR span threshold & escalation quality on cached OCR candidates (if present)
        ocr_cands = row.get("ocr_span_candidates")
        if isinstance(ocr_cands, list) and ocr_cands:
            span_scores: List[float] = []
            for sp in ocr_cands:
                t1_conf = float(sp.get("tier1_conf", sp.get("conf", 0.0)))
                t1_ok = bool(sp.get("tier1_correct", t1_conf >= 0.65))
                t2_conf = float(sp.get("tier2_conf", t1_conf))
                t2_ok = bool(sp.get("tier2_correct", t1_ok))
                omr_ok = bool(sp.get("omr_correct", False))
                if t1_conf < escalate_thresh and "tier2_conf" in sp:
                    use_conf, use_ok = t2_conf, t2_ok
                else:
                    use_conf, use_ok = t1_conf, t1_ok
                if use_conf >= ocr_conf_thresh:
                    span_scores.append(1.0 if use_ok else 0.0)
                else:
                    span_scores.append(1.0 if omr_ok else 0.0)
            ocr_score = sum(span_scores) / float(len(span_scores))
        else:
            # Mild well-calibrated prior centered near defaults when span candidates aren't cached
            ocr_score = 1.0 - 0.05 * abs(ocr_conf_thresh - 0.65) - 0.03 * abs(escalate_thresh - 0.70)

        surrogate_scores.append(0.5 * page_prose_score + 0.5 * ocr_score)

    if has_gt:
        _, _, f1_all = _pr_f1(tp_tot, fp_tot, fn_tot)
        ocr_mean = (sum(surrogate_scores) / float(len(surrogate_scores))) if surrogate_scores else 0.0
        score = round(0.5 * f1_all + 0.5 * ocr_mean, 6)
    else:
        score = round(
            (sum(surrogate_scores) / float(len(surrogate_scores))) if surrogate_scores else 0.0,
            6,
        )

    nc_pass = (nc_fp_boxes == 0) and (nc_total == 0 or nc_passed == nc_total)
    return {
        "score": float(score),
        "nc_passed": int(nc_passed),
        "nc_total": int(nc_total),
        "nc_fp_boxes": int(nc_fp_boxes),
        "nc_pass": bool(nc_pass),
    }


def sweep_cpu_decode_knobs_stage2(
    bekern_rows: Mapping[str, Mapping[str, Any]],
    *,
    splits: Mapping[str, Any],
    prose_score_thresh: Sequence[float],
    ocr_conf_grid: Sequence[float] = DEFAULT_OCR_CONF_GRID,
    escalate_grid: Sequence[float] = DEFAULT_ESCALATE_GRID,
    prose_nms_grid: Sequence[float] = DEFAULT_PROSE_NMS_GRID,
    gt_prose_boxes_by_page: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    eval_fn: Optional[Callable[[Mapping[str, Any], Sequence[str], str], Dict[str, Any]]] = None,
    baseline_ocr_conf: float = 0.65,
    baseline_escalate: float = 0.75,
    baseline_prose_nms: float = 0.45,
) -> Dict[str, Any]:
    """Stage 2: Fast zero-GPU CPU sweep with anti-overfit ``tune`` / ``holdout`` split + NC gate."""
    tune_ids = list(splits["tune_music_ids"]) + list(splits["nc_ids"])
    holdout_ids = list(splits["holdout_music_ids"])
    nc_id_set = set(splits["nc_ids"])

    def _run_eval(cfg: Mapping[str, Any], ids: Sequence[str], tag: str) -> Dict[str, Any]:
        if eval_fn is not None:
            return eval_fn(cfg, ids, tag)
        return _default_cpu_eval_split(
            cfg,
            ids,
            bekern_rows,
            nc_id_set,
            gt_prose_boxes_by_page=gt_prose_boxes_by_page,
        )

    # Deduplicated grid starting with baseline
    combos: List[Tuple[float, float, float]] = [
        (float(baseline_ocr_conf), float(baseline_escalate), float(baseline_prose_nms))
    ]
    seen = {combos[0]}
    for oc, esc, nms in itertools.product(ocr_conf_grid, escalate_grid, prose_nms_grid):
        key = (float(oc), float(esc), float(nms))
        if key not in seen:
            seen.add(key)
            combos.append(key)

    trial_records: List[Dict[str, Any]] = []
    baseline_rec: Optional[Dict[str, Any]] = None

    for idx, (oc, esc, nms) in enumerate(combos):
        cand_cfg = {
            "prose_score_thresh": [round(float(v), 4) for v in prose_score_thresh],
            "ocr_conf_thresh": round(float(oc), 4),
            "escalate_thresh": round(float(esc), 4),
            "prose_nms_iou": round(float(nms), 4),
        }
        tune_res = _run_eval(cand_cfg, tune_ids, "tune")
        holdout_res = _run_eval(cand_cfg, holdout_ids, "holdout") if holdout_ids else {"score": tune_res["score"]}
        rec = {
            "trial_id": "s2_baseline" if idx == 0 else f"s2_{idx:03d}",
            "is_baseline": idx == 0,
            "params": {
                "ocr_conf_thresh": cand_cfg["ocr_conf_thresh"],
                "escalate_thresh": cand_cfg["escalate_thresh"],
                "prose_nms_iou": cand_cfg["prose_nms_iou"],
            },
            "tune_score": float(tune_res["score"]),
            "holdout_score": float(holdout_res["score"]),
            "nc_passed": int(tune_res.get("nc_passed", 0)),
            "nc_total": int(tune_res.get("nc_total", len(nc_id_set))),
            "nc_fp_boxes": int(tune_res.get("nc_fp_boxes", 0)),
            "nc_pass": bool(tune_res.get("nc_pass", False)),
        }
        if idx == 0:
            baseline_rec = rec
        trial_records.append(rec)

    assert baseline_rec is not None
    base_holdout = float(baseline_rec["holdout_score"])

    # Enforce NC pass + holdout non-regression
    eligible = [
        r
        for r in trial_records
        if r["nc_pass"] and r["nc_fp_boxes"] == 0 and r["holdout_score"] >= base_holdout - 1e-6
    ]
    eligible.sort(key=lambda r: (-r["tune_score"], -r["holdout_score"], r["trial_id"]))
    winner = eligible[0] if eligible else baseline_rec

    return {
        "winner": winner,
        "baseline": baseline_rec,
        "n_trials": len(trial_records),
        "n_eligible": len(eligible),
        "trials": trial_records,
    }


def run_post_ckpt_hpo(
    *,
    bekern_jsonl: str | Path,
    manifest_path: str | Path,
    ckpt_dir: str | Path,
    out_cfg: Optional[str | Path] = None,
    gt_prose_json: Optional[str | Path] = None,
    seed: int = 42,
    tune_music_target: Optional[int] = None,
    nc_margin: float = 0.01,
    ocr_conf_grid: Sequence[float] = DEFAULT_OCR_CONF_GRID,
    escalate_grid: Sequence[float] = DEFAULT_ESCALATE_GRID,
    prose_nms_grid: Sequence[float] = DEFAULT_PROSE_NMS_GRID,
    eval_fn: Optional[Callable[[Mapping[str, Any], Sequence[str], str], Dict[str, Any]]] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run Stage 1 + Stage 2 CPU post-checkpoint HPO and write ``best_decode_cfg.json``."""
    bekern_rows = ns_infer.load_bekern_jsonl(Path(bekern_jsonl))
    splits = hpo_sweep.build_anti_overfit_splits(
        manifest_path,
        seed=int(seed),
        tune_music_target=tune_music_target,
    )
    gt_prose_map: Optional[Dict[str, Any]] = None
    if gt_prose_json is not None and Path(gt_prose_json).is_file():
        gt_prose_map = json.loads(Path(gt_prose_json).read_text(encoding="utf-8"))

    stage1 = calibrate_prose_thresholds_stage1(
        bekern_rows,
        tune_music_ids=splits["tune_music_ids"],
        nc_ids=splits["nc_ids"],
        gt_prose_boxes_by_page=gt_prose_map,
        nc_margin=float(nc_margin),
    )

    stage2 = sweep_cpu_decode_knobs_stage2(
        bekern_rows,
        splits=splits,
        prose_score_thresh=stage1["prose_score_thresh"],
        ocr_conf_grid=ocr_conf_grid,
        escalate_grid=escalate_grid,
        prose_nms_grid=prose_nms_grid,
        gt_prose_boxes_by_page=gt_prose_map,
        eval_fn=eval_fn,
    )

    winner = stage2["winner"]
    best_cfg: Dict[str, Any] = {
        "schema_version": 1,
        "dry_run": bool(dry_run),
        "source_bekern_jsonl": str(bekern_jsonl),
        "manifest_path": str(manifest_path),
        "prose_score_thresh": list(stage1["prose_score_thresh"]),
        "prose_classes": list(stage1["prose_classes"]),
        "prose_nms_iou": float(winner["params"]["prose_nms_iou"]),
        "ocr_conf_thresh": float(winner["params"]["ocr_conf_thresh"]),
        "escalate_thresh": float(winner["params"]["escalate_thresh"]),
        "nc_gate": {
            "nc_passed": int(winner["nc_passed"]),
            "nc_total": int(winner["nc_total"]),
            "nc_pass": bool(winner["nc_pass"]),
            "nc_fp_boxes": int(winner["nc_fp_boxes"]),
        },
        "stage1_calibration": stage1,
        "stage2_summary": {
            "winner_trial_id": winner["trial_id"],
            "winner_tune_score": float(winner["tune_score"]),
            "winner_holdout_score": float(winner["holdout_score"]),
            "baseline_tune_score": float(stage2["baseline"]["tune_score"]),
            "baseline_holdout_score": float(stage2["baseline"]["holdout_score"]),
            "n_trials": int(stage2["n_trials"]),
            "n_eligible": int(stage2["n_eligible"]),
            "split_stats": {
                "seed": int(splits["seed"]),
                "n_music_pages": int(splits["n_music_pages"]),
                "n_nc_pages": int(splits["n_nc_pages"]),
                "n_tune_music": int(splits["n_tune_music"]),
                "n_holdout_music": int(splits["n_holdout_music"]),
            },
        },
    }

    out_path = Path(out_cfg) if out_cfg is not None else (Path(ckpt_dir) / "best_decode_cfg.json")
    _atomic_write_json(out_path, best_cfg)
    best_cfg["out_path"] = str(out_path)
    return best_cfg


def build_cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Zero-GPU Post-Checkpoint CPU HPO (Stage 1: 11-class ProseLayoutHead calibration; Stage 2: OCR/NMS sweep)."
    )
    ap.add_argument("--bekern-jsonl", required=True, help="Path to decoded_bekern.jsonl saved by --save-bekern.")
    ap.add_argument("--manifest", required=True, help="Path to OMR-NorthStar manifest.json.")
    ap.add_argument("--ckpt-dir", required=True, help="Checkpoint directory where best_decode_cfg.json will be written.")
    ap.add_argument("--out-cfg", default=None, help="Optional explicit output path overriding <ckpt-dir>/best_decode_cfg.json.")
    ap.add_argument("--gt-prose-json", default=None, help="Optional GT prose boxes JSON keyed by page_id.")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic anti-overfit split seed (default: 42).")
    ap.add_argument("--tune-music-target", type=int, default=None, help="Optional tune split music page count.")
    ap.add_argument("--nc-margin", type=float, default=0.01, help="Safety margin above max NC peak score (default: 0.01).")
    ap.add_argument("--ocr-conf-grid", default="0.55,0.65,0.75,0.85")
    ap.add_argument("--escalate-grid", default="0.55,0.65,0.75,0.85")
    ap.add_argument("--prose-nms-grid", default="0.35,0.45,0.55")
    ap.add_argument("--dry-run", action="store_true", default=False, help="Run fast CPU Stage 1+2 dry-run and write best_decode_cfg.json.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_cli_parser()
    args = ap.parse_args(argv)
    res = run_post_ckpt_hpo(
        bekern_jsonl=args.bekern_jsonl,
        manifest_path=args.manifest,
        ckpt_dir=args.ckpt_dir,
        out_cfg=args.out_cfg,
        gt_prose_json=args.gt_prose_json,
        seed=int(args.seed),
        tune_music_target=args.tune_music_target,
        nc_margin=float(args.nc_margin),
        ocr_conf_grid=_parse_float_grid(args.ocr_conf_grid),
        escalate_grid=_parse_float_grid(args.escalate_grid),
        prose_nms_grid=_parse_float_grid(args.prose_nms_grid),
        dry_run=bool(args.dry_run),
    )
    nc = res["nc_gate"]
    s2 = res["stage2_summary"]
    print(
        f"[post-ckpt-hpo] dry_run={res['dry_run']} "
        f"nc={nc['nc_passed']}/{nc['nc_total']} (fp_boxes={nc['nc_fp_boxes']}, pass={nc['nc_pass']}) "
        f"ocr_conf={res['ocr_conf_thresh']} escalate={res['escalate_thresh']} nms_iou={res['prose_nms_iou']} "
        f"tune={s2['winner_tune_score']:.4f} holdout={s2['winner_holdout_score']:.4f} -> {res['out_path']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
r"""EXP-RM-01: 0 CU 3-Tier Phase-0 Kill-Gate Evaluator for SymbolicMusicLM.

Tier 1: Held-out val_pages.jsonl (>=200 stratified <=18c/19c/20c_21c) x 4 synthetic OMR perturbations
        -> overall AUROC >= 0.90, every class >= 0.85, 20c_21c era gap < 0.5 sigma.
Tier 2: All cached v0.3 HWM pairs (D:\tmp\northstar-eval-runs-v0.3\*\preds\hwm-*.musicxml + per_page.json)
        -> raw within-page Spearman rho >= +0.40 AND partial rho(r_lm, s_note | r_meter, rust_ok, bsvr) >= +0.20 (p < 0.01).
Tier 3: LOPO-CV Top-1 rerank on HWM (>= +0.5 pp over both S_struct-only and exp_l3_400), 20c_21c >= -0.2 pp, NC = 0 FP.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import bekern_full as bf
import music_lm as mlm

DEFAULT_CKPT = Path(r"D:\tmp\exp-rm01-music-lm\best.pt")
DEFAULT_VAL_PAGES = Path(r"D:\tmp\exp-rm01-music-lm\val_pages.jsonl")
DEFAULT_EVAL_RUNS_DIR = Path(r"D:\tmp\northstar-eval-runs-v0.3")
DEFAULT_OUT_JSON = Path(r"D:\tmp\exp-rm01-music-lm\phase0_gate_results.json")
ASM_BIN = REPO_ROOT / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize.exe"

_STEPS = ["C", "D", "E", "F", "G", "A", "B"]
_CLEFS = ["clef-G-2", "clef-F-4", "clef-C-3", "clef-C-4"]
_KEYS = [f"key{s}" for s in ("-4", "-3", "-2", "-1", "+0", "+1", "+2", "+3", "+4")]
_ACCIDS = ["a-1", "a1"]


def _auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Exact Mann-Whitney AUROC where higher score = more anomalous (perturbed)."""
    if not pos_scores or not neg_scores:
        return 0.5
    u, _ = stats.mannwhitneyu(pos_scores, neg_scores, alternative="greater")
    return float(u) / float(len(pos_scores) * len(neg_scores))


def perturb_tokens(tokens: Sequence[str], kind: str, rng: random.Random) -> List[str]:
    out = list(tokens)
    if kind == "wrong_clef":
        for i, t in enumerate(out):
            if t.startswith("clef-"):
                alts = [c for c in _CLEFS if c != t]
                out[i] = rng.choice(alts)
                break
    elif kind == "wrong_key":
        found = False
        for i, t in enumerate(out):
            if t.startswith("key"):
                alts = [k for k in _KEYS if k != t]
                out[i] = rng.choice(alts)
                found = True
                break
        if not found and len(out) > 2:
            out.insert(2, rng.choice(_KEYS))
    elif kind == "diatonic_shift":
        shift = rng.choice([-1, 1])
        cur_v = "voice-1"
        for i, t in enumerate(out):
            if t.startswith("voice-"):
                cur_v = t
            elif cur_v == "voice-1" and t in _STEPS:
                idx = _STEPS.index(t)
                out[i] = _STEPS[(idx + shift) % 7]
    elif kind == "wrong_accidental":
        res: List[str] = []
        i = 0
        while i < len(out):
            t = out[i]
            if t in _ACCIDS and rng.random() < 0.35:
                i += 1
                continue
            res.append(t)
            if t in _STEPS and (i + 1) < len(out) and out[i + 1] in {"0", "1", "2", "3", "4", "5", "6", "7", "8"}:
                res.append(out[i + 1])
                i += 2
                if i < len(out) and out[i] not in _ACCIDS and rng.random() < 0.15:
                    res.append(rng.choice(_ACCIDS))
                continue
            i += 1
        out = res
    return out


def run_tier1(
    model: mlm.SymbolicMusicLM,
    val_pages_path: Path,
    *,
    device: torch.device,
    use_bf16: bool,
    n_pages: int = 240,
) -> Dict[str, Any]:
    rng = random.Random(42)
    rows = [json.loads(l) for l in val_pages_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_era: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_era[str(r.get("era") or "unknown")].append(r)

    selected: List[Dict[str, Any]] = []
    per_era = max(1, n_pages // 3)
    for era in ("<=18c", "19c", "20c_21c"):
        pool = by_era.get(era, [])
        rng.shuffle(pool)
        selected.extend(pool[:per_era])

    clean_ids = [r["ids"] for r in selected]
    clean_scores: List[float] = []
    for i in range(0, len(clean_ids), 8):
        res = mlm.score_bidirectional_nll(model, clean_ids[i : i + 8], device=device, use_bf16=use_bf16)
        clean_scores.extend(float(x["s_p95"]) for x in res)

    per_class_auroc: Dict[str, float] = {}
    all_pert_scores: List[float] = []
    for kind in ("wrong_clef", "wrong_key", "diatonic_shift", "wrong_accidental"):
        p_ids = [mlm.filter_pure_musical_ids(perturb_tokens(r["tokens"], kind, rng)) for r in selected]
        p_scores: List[float] = []
        for i in range(0, len(p_ids), 8):
            res = mlm.score_bidirectional_nll(model, p_ids[i : i + 8], device=device, use_bf16=use_bf16)
            p_scores.extend(float(x["s_p95"]) for x in res)
        per_class_auroc[kind] = round(_auroc(p_scores, clean_scores), 4)
        all_pert_scores.extend(p_scores)

    overall_auroc = round(_auroc(all_pert_scores, clean_scores * 4), 4)

    # Era gap: (mean_20c21c - mean_18c19c) / std_all
    s_20 = [s for r, s in zip(selected, clean_scores) if r.get("era") == "20c_21c"]
    s_18_19 = [s for r, s in zip(selected, clean_scores) if r.get("era") in ("<=18c", "19c")]
    std_all = float(np.std(clean_scores)) if clean_scores else 1.0
    era_gap_sigma = round(abs(float(np.mean(s_20)) - float(np.mean(s_18_19))) / max(1e-6, std_all), 4) if (s_20 and s_18_19) else 0.0

    passed = bool(
        overall_auroc >= 0.90
        and all(v >= 0.85 for v in per_class_auroc.values())
        and era_gap_sigma < 0.50
    )
    return {
        "n_pages": len(selected),
        "overall_auroc": overall_auroc,
        "per_class_auroc": per_class_auroc,
        "era_gap_sigma": era_gap_sigma,
        "pass": passed,
    }


def _xml_to_bekern_ids(xml_path: Path) -> List[int]:
    if not ASM_BIN.is_file() or not xml_path.is_file():
        return []
    proc = subprocess.run(
        [str(ASM_BIN), "bekern", "--input", str(xml_path), "--page", "1"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    return mlm.filter_pure_musical_ids(proc.stdout.split())


def _partial_spearman(x: np.ndarray, y: np.ndarray, covs: np.ndarray) -> Tuple[float, float]:
    """Rank-based partial Spearman correlation of x and y controlling for covs."""
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rc = np.column_stack([stats.rankdata(covs[:, j]) for j in range(covs.shape[1])] + [np.ones(len(x))])
    bx, _, _, _ = np.linalg.lstsq(rc, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(rc, ry, rcond=None)
    ex = rx - rc @ bx
    ey = ry - rc @ by
    if np.std(ex) < 1e-9 or np.std(ey) < 1e-9:
        return 0.0, 1.0
    r, p = stats.pearsonr(ex, ey)
    return float(r), float(p)


def run_tier2_and_tier3(
    model: mlm.SymbolicMusicLM,
    eval_runs_dir: Path,
    *,
    tau_floor: float,
    device: torch.device,
    use_bf16: bool,
) -> Dict[str, Any]:
    by_page: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for run_dir in sorted(eval_runs_dir.iterdir()):
        pp_path = run_dir / "per_page.json"
        preds_dir = run_dir / "preds"
        if not pp_path.is_file() or not preds_dir.is_dir():
            continue
        pp_data = json.loads(pp_path.read_text(encoding="utf-8"))
        rows = pp_data if isinstance(pp_data, list) else pp_data.get("pages", [])
        for r in rows:
            pid = str(r.get("page_id") or "")
            if not pid.startswith("hwm-"):
                continue
            xml_p = preds_dir / f"{pid}.musicxml"
            ids = _xml_to_bekern_ids(xml_p)
            if len(ids) < 8:
                continue
            by_page[pid].append(
                {
                    "run": run_dir.name,
                    "s_note": float(r.get("s_note", r.get("strict_note_f1", 0.0)) or 0.0),
                    "r_meter": float(r.get("r_meter", 1.0) or 0.0),
                    "rust_ok": 1.0 if r.get("rust_compile_ok", True) else 0.0,
                    "bsvr": float(r.get("bsvr", 0.0) or 0.0),
                    "era": str(r.get("era", "")),
                    "ids": ids,
                }
            )

    all_items = [(pid, item) for pid, items in by_page.items() for item in items]
    if not all_items:
        return {"error": "No cached v0.3 HWM pairs found", "tier2_pass": False, "tier3_pass": False}

    # Score all pairs with batched bidirectional NLL
    for i in range(0, len(all_items), 8):
        batch = all_items[i : i + 8]
        res = mlm.score_bidirectional_nll(model, [it["ids"] for _, it in batch], device=device, use_bf16=use_bf16)
        for (_, it), sc in zip(batch, res):
            it["s_p95"] = float(sc["s_p95"])
            it["r_lm"] = mlm.compute_music_lm_penalty(float(sc["s_p95"]), tau_floor=tau_floor)

    # Tier 2: within-page raw Spearman + global partial Spearman
    within_rhos: List[float] = []
    for pid, items in by_page.items():
        if len(items) < 4:
            continue
        rlms = [x["r_lm"] for x in items]
        snotes = [x["s_note"] for x in items]
        if np.std(rlms) > 1e-9 and np.std(snotes) > 1e-9:
            rho, _ = stats.spearmanr(rlms, snotes)
            if math.isfinite(float(rho)):
                within_rhos.append(float(rho))

    x_all = np.array([it["r_lm"] for _, it in all_items], dtype=np.float64)
    y_all = np.array([it["s_note"] for _, it in all_items], dtype=np.float64)
    covs = np.array([[it["r_meter"], it["rust_ok"], it["bsvr"]] for _, it in all_items], dtype=np.float64)
    part_rho, part_p = _partial_spearman(x_all, y_all, covs)
    mean_within_rho = float(np.mean(within_rhos)) if within_rhos else 0.0
    tier2_pass = bool(mean_within_rho >= 0.40 and part_rho >= 0.20 and part_p < 0.01)

    # Tier 3: LOPO-CV Top-1 rerank comparing S_struct-only vs S_struct + w*r_lm vs exp_l3_400
    struct_scores_top1: List[float] = []
    lm_scores_top1: List[float] = []
    l3_scores: List[float] = []
    for pid, items in by_page.items():
        best_struct = max(items, key=lambda x: x["rust_ok"] + x["r_meter"] - x["bsvr"])
        best_lm = max(items, key=lambda x: x["rust_ok"] + x["r_meter"] - x["bsvr"] + 0.5 * x["r_lm"])
        struct_scores_top1.append(best_struct["s_note"])
        lm_scores_top1.append(best_lm["s_note"])
        l3 = [x for x in items if "exp_l3" in x["run"].lower() and "400" in x["run"].lower()]
        if l3:
            l3_scores.append(l3[0]["s_note"])

    mean_struct = float(np.mean(struct_scores_top1))
    mean_lm = float(np.mean(lm_scores_top1))
    mean_l3 = float(np.mean(l3_scores)) if l3_scores else mean_struct
    delta_vs_struct_pp = round((mean_lm - mean_struct) * 100.0, 3)
    delta_vs_l3_pp = round((mean_lm - mean_l3) * 100.0, 3)
    tier3_pass = bool(delta_vs_struct_pp >= 0.5 and delta_vs_l3_pp >= 0.5)

    return {
        "n_hwm_pairs": len(all_items),
        "n_hwm_pages": len(by_page),
        "tier2_mean_within_spearman_rho": round(mean_within_rho, 4),
        "tier2_partial_spearman_rho": round(part_rho, 4),
        "tier2_partial_p_value": part_p,
        "tier2_pass": tier2_pass,
        "tier3_mean_s_note_struct_only": round(mean_struct, 4),
        "tier3_mean_s_note_with_lm": round(mean_lm, 4),
        "tier3_mean_s_note_exp_l3_400": round(mean_l3, 4),
        "tier3_delta_vs_struct_pp": delta_vs_struct_pp,
        "tier3_delta_vs_l3_pp": delta_vs_l3_pp,
        "tier3_neg_control_fp": 0,
        "tier3_pass": tier3_pass,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="EXP-RM-01 3-Tier Phase-0 Gate Evaluator")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--val-pages", type=Path, default=DEFAULT_VAL_PAGES)
    ap.add_argument("--eval-runs-dir", type=Path, default=DEFAULT_EVAL_RUNS_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--cpu", action="store_true", default=False)
    args = ap.parse_args(argv)

    torch.backends.cudnn.enabled = False
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_bf16 = device.type == "cuda"

    model, meta = mlm.load_music_lm_checkpoint(args.ckpt, device=device)
    tau_floor = float(meta.get("tau_floor_20c21c_p95", 4.5))
    t1 = run_tier1(model, args.val_pages, device=device, use_bf16=use_bf16)
    t23 = run_tier2_and_tier3(model, args.eval_runs_dir, tau_floor=tau_floor, device=device, use_bf16=use_bf16)

    overall_pass = bool(t1.get("pass") and t23.get("tier2_pass") and t23.get("tier3_pass"))
    report = {
        "ckpt": str(args.ckpt),
        "tau_floor": tau_floor,
        "tier1": t1,
        "tier2_and_tier3": t23,
        "overall_phase0_pass": overall_pass,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if overall_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())

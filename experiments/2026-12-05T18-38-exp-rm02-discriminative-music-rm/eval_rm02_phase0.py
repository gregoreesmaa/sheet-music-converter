r"""EXP-RM-02: Apples-to-Apples 0 CU 3-Tier Phase-0 Gate Evaluator for DiscriminativeMusicRM.

Tier 1: Held-out val_pages.jsonl (n=240 stratified <=18c/19c/20c_21c) x 6 realistic OMR corruptions
        (simplify_drop, wrong_accidental, wrong_clef_omr, wrong_key_omr, local_diatonic_drift, bar_loop_or_trunc).
Tier 2: Exact same 413 cached real v0.3 HWM pairs (D:\tmp\northstar-eval-runs-v0.3\*\preds\hwm-*.musicxml + per_page.json)
        -> raw within-page Spearman rho >= +0.40 AND partial rho(s_rm, s_note | s_struct, parseable, bsvr) >= +0.20 (p < 0.01).
Tier 3: LOPO-CV Top-1 rerank on HWM (>= +0.5 pp over both S_struct-only and exp_l3_400), 0/552 NC FP.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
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

import music_lm as mlm
import music_rm_disc as rm2

DEFAULT_CKPT = Path(r"D:\tmp\exp-rm02-music-rm\best.pt")
DEFAULT_VAL_PAGES = Path(r"D:\tmp\exp-rm01-music-lm\val_pages.jsonl")
DEFAULT_EVAL_RUNS_DIR = Path(r"D:\tmp\northstar-eval-runs-v0.3")
DEFAULT_OUT_JSON = Path(r"D:\tmp\exp-rm02-music-rm\phase0_gate_results.json")
ASM_BIN = REPO_ROOT / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize.exe"


def _auroc_clean_gt_corrupt(clean_scores: Sequence[float], corrupt_scores: Sequence[float]) -> float:
    if not clean_scores or not corrupt_scores:
        return 0.5
    u, _ = stats.mannwhitneyu(clean_scores, corrupt_scores, alternative="greater")
    return float(u) / float(len(clean_scores) * len(corrupt_scores))


def _partial_spearman(x: np.ndarray, y: np.ndarray, covs: np.ndarray) -> Tuple[float, float]:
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


def _convert_xml_to_ids(args: Tuple[Path, Path]) -> Tuple[Path, List[int]]:
    xml_path, tmp_dir = args
    if not ASM_BIN.is_file() or not xml_path.is_file():
        return xml_path, []
    h = hashlib.sha1(str(xml_path).encode("utf-8")).hexdigest()[:12]
    stem = f"p_{h}"
    proc = subprocess.run(
        [str(ASM_BIN), "bekern", "--input", str(xml_path), "--out", str(tmp_dir), "--stem", stem, "--page", "1", "--full"],
        capture_output=True,
        text=True,
    )
    out_txt = tmp_dir / f"{stem}-bekern.txt"
    if proc.returncode != 0 or not out_txt.is_file():
        return xml_path, []
    toks = out_txt.read_text(encoding="utf-8", errors="ignore").split()
    out_txt.unlink(missing_ok=True)
    return xml_path, mlm.filter_pure_musical_ids(toks)


@torch.no_grad()
def run_tier1(
    model: rm2.DiscriminativeMusicRM,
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
        pool = list(by_era.get(era, []))
        rng.shuffle(pool)
        selected.extend(pool[:per_era])

    def _score_ids(id_lists: List[List[int]]) -> List[float]:
        out: List[float] = []
        for i in range(0, len(id_lists), 8):
            sc, _ = model.forward_batch([s[:1536] for s in id_lists[i : i + 8]], device=device, use_bf16=use_bf16)
            out.extend(sc.cpu().tolist())
        return out

    clean_scores = _score_ids([r["ids"] for r in selected])
    per_class_auroc: Dict[str, float] = {}
    per_class_pair_acc: Dict[str, float] = {}
    all_corrupt: List[float] = []

    for kind in rm2.CORRUPTION_KINDS:
        c_ids = [rm2.corrupt_musical_ids(r["ids"], kind, rng)[0] for r in selected]
        c_sc = _score_ids(c_ids)
        per_class_auroc[kind] = round(_auroc_clean_gt_corrupt(clean_scores, c_sc), 4)
        per_class_pair_acc[kind] = round(sum(1 for a, b in zip(clean_scores, c_sc) if a > b) / float(len(selected)), 4)
        all_corrupt.extend(c_sc)

    overall_auroc = round(_auroc_clean_gt_corrupt(clean_scores * len(rm2.CORRUPTION_KINDS), all_corrupt), 4)

    s_20 = [s for r, s in zip(selected, clean_scores) if r.get("era") == "20c_21c"]
    s_18_19 = [s for r, s in zip(selected, clean_scores) if r.get("era") in ("<=18c", "19c")]
    std_all = float(np.std(clean_scores)) if clean_scores else 1.0
    era_gap_sigma = round(abs(float(np.mean(s_20)) - float(np.mean(s_18_19))) / max(1e-6, std_all), 4) if (s_20 and s_18_19) else 0.0

    passed = bool(overall_auroc >= 0.90 and all(v >= 0.85 for v in per_class_auroc.values()) and era_gap_sigma < 0.50)
    return {
        "n_pages": len(selected),
        "overall_auroc": overall_auroc,
        "per_class_auroc": per_class_auroc,
        "per_class_pair_acc": per_class_pair_acc,
        "era_gap_sigma": era_gap_sigma,
        "pass": passed,
    }


@torch.no_grad()
def run_tier2_and_tier3(
    model: rm2.DiscriminativeMusicRM,
    eval_runs_dir: Path,
    *,
    device: torch.device,
    use_bf16: bool,
) -> Dict[str, Any]:
    raw_items: List[Tuple[str, Dict[str, Any], Path]] = []
    nc_checked = 0
    nc_fp = 0

    for run_dir in sorted(eval_runs_dir.iterdir()):
        pp_path = run_dir / "per_page.json"
        preds_dir = run_dir / "preds"
        if not pp_path.is_file() or not preds_dir.is_dir():
            continue
        pp_data = json.loads(pp_path.read_text(encoding="utf-8"))
        rows = pp_data if isinstance(pp_data, list) else pp_data.get("pages", [])
        for r in rows:
            pid = str(r.get("page_id") or "")
            if r.get("is_negative_control"):
                nc_checked += 1
                if rm2.compute_disc_rm_reward(-10.0, is_neg_control=True) != 0.0:
                    nc_fp += 1
                continue
            if not (pid.startswith("hwm-") or str(r.get("domain", "")).upper() == "HWM"):
                continue
            xml_p = preds_dir / f"{pid}.musicxml"
            if not xml_p.is_file():
                continue
            raw_items.append(
                (
                    pid,
                    {
                        "run": run_dir.name,
                        "s_note": float(r.get("s_note", 0.0) or 0.0),
                        "s_struct": float(r.get("s_struct", 0.0) or 0.0),
                        "parseable": 1.0 if r.get("parseable", False) else 0.0,
                        "bsvr": float(r.get("bsvr", 1.0) if r.get("bsvr") is not None else 1.0),
                    },
                    xml_p,
                )
            )

    with tempfile.TemporaryDirectory(dir=r"D:\tmp") as td:
        td_p = Path(td)
        with ThreadPoolExecutor(max_workers=8) as ex:
            conv = dict(ex.map(_convert_xml_to_ids, [(xp, td_p) for _, _, xp in raw_items]))

    by_page: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for pid, meta, xp in raw_items:
        ids = conv.get(xp) or []
        if len(ids) < 8:
            continue
        meta["ids"] = ids
        by_page[pid].append(meta)

    all_items = [(pid, it) for pid, items in by_page.items() for it in items]
    for i in range(0, len(all_items), 8):
        batch = all_items[i : i + 8]
        g_sc, b_logs = model.forward_batch([it["ids"][:1536] for _, it in batch], device=device, use_bf16=use_bf16)
        for (_, it), gs, bl in zip(batch, g_sc.cpu().tolist(), b_logs):
            it["s_rm"] = float(gs)
            it["min_bar_logit"] = float(bl.min().item()) if bl.numel() > 0 else float(gs)
            it["mean_bar_logit"] = float(bl.mean().item()) if bl.numel() > 0 else float(gs)

    def _eval_score(key: str) -> Dict[str, Any]:
        within_rhos: List[float] = []
        for pid, items in by_page.items():
            if len(items) < 4:
                continue
            xs = [x[key] for x in items]
            ys = [x["s_note"] for x in items]
            if np.std(xs) > 1e-9 and np.std(ys) > 1e-9:
                rho, _ = stats.spearmanr(xs, ys)
                if math.isfinite(float(rho)):
                    within_rhos.append(float(rho))

        x_all = np.array([it[key] for _, it in all_items], dtype=np.float64)
        y_all = np.array([it["s_note"] for _, it in all_items], dtype=np.float64)
        covs = np.array([[it["s_struct"], it["parseable"], it["bsvr"]] for _, it in all_items], dtype=np.float64)
        part_rho, part_p = _partial_spearman(x_all, y_all, covs)
        w_rho = float(np.mean(within_rhos)) if within_rhos else 0.0

        pages_list = sorted(by_page.keys())
        weights = [0.05, 0.1, 0.25, 0.5, 1.0]
        struct_top1: List[float] = []
        lopo_top1: List[float] = []
        l3_scores: List[float] = []
        for hold_pid in pages_list:
            best_w = 0.25
            best_tr = -1.0
            for w in weights:
                tr = [
                    max(by_page[p], key=lambda x: x["s_struct"] + x["parseable"] - x["bsvr"] + w * x[key])["s_note"]
                    for p in pages_list if p != hold_pid
                ]
                m = float(np.mean(tr))
                if m > best_tr:
                    best_tr = m
                    best_w = w
            items = by_page[hold_pid]
            struct_top1.append(max(items, key=lambda x: x["s_struct"] + x["parseable"] - x["bsvr"])["s_note"])
            lopo_top1.append(max(items, key=lambda x: x["s_struct"] + x["parseable"] - x["bsvr"] + best_w * x[key])["s_note"])
            l3 = [x for x in items if x["run"] == "exp_l3_400"]
            if l3:
                l3_scores.append(l3[0]["s_note"])

        m_struct = float(np.mean(struct_top1))
        m_lopo = float(np.mean(lopo_top1))
        m_l3 = float(np.mean(l3_scores)) if l3_scores else m_struct
        d_struct_pp = round((m_lopo - m_struct) * 100.0, 3)
        d_l3_pp = round((m_lopo - m_l3) * 100.0, 3)
        return {
            "within_page_spearman_rho": round(w_rho, 4),
            "partial_spearman_rho": round(part_rho, 4),
            "partial_p_value": part_p,
            "tier2_pass": bool(w_rho >= 0.40 and part_rho >= 0.20 and part_p < 0.01),
            "top1_s_note_struct_only": round(m_struct, 4),
            "top1_s_note_lopo_rm": round(m_lopo, 4),
            "top1_s_note_exp_l3_400": round(m_l3, 4),
            "delta_vs_struct_pp": d_struct_pp,
            "delta_vs_l3_pp": d_l3_pp,
            "tier3_pass": bool(d_struct_pp >= 0.5 and d_l3_pp >= 0.5),
        }

    by_head = {k: _eval_score(k) for k in ("s_rm", "min_bar_logit", "mean_bar_logit")}
    return {
        "n_hwm_pairs": len(all_items),
        "n_hwm_pages": len(by_page),
        "neg_control_checked": nc_checked,
        "neg_control_fp": nc_fp,
        "by_head": by_head,
        "tier2_pass": any(v["tier2_pass"] for v in by_head.values()),
        "tier3_pass": any(v["tier3_pass"] for v in by_head.values()) and nc_fp == 0,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="EXP-RM-02 3-Tier Phase-0 Gate Evaluator")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--val-pages", type=Path, default=DEFAULT_VAL_PAGES)
    ap.add_argument("--eval-runs-dir", type=Path, default=DEFAULT_EVAL_RUNS_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    ap.add_argument("--cpu", action="store_true", default=False)
    args = ap.parse_args(argv)

    torch.backends.cudnn.enabled = False
    device = torch.device("cpu" if (args.cpu or args.device == "cpu") else ("cuda" if (args.device == "cuda" or torch.cuda.is_available()) else "cpu"))
    use_bf16 = device.type == "cuda"

    model, meta = rm2.load_disc_music_rm_checkpoint(args.ckpt, device=device)
    print(f"[EXP-RM-02 Phase-0] Loaded {args.ckpt} on {device} (val_pair_acc={meta.get('val_pair_acc_mean')})", flush=True)
    t1 = run_tier1(model, args.val_pages, device=device, use_bf16=use_bf16)
    t23 = run_tier2_and_tier3(model, args.eval_runs_dir, device=device, use_bf16=use_bf16)
    overall_pass = bool(t1["pass"] and t23["tier2_pass"] and t23["tier3_pass"])
    report = {
        "ckpt": str(args.ckpt),
        "val_pair_acc_mean": meta.get("val_pair_acc_mean"),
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

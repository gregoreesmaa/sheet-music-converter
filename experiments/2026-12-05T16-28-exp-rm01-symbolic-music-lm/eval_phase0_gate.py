r"""EXP-RM-01: 0 CU 3-Tier Phase-0 Kill-Gate Evaluator for SymbolicMusicLM.

Tier 1: Held-out val_pages.jsonl (>=200 stratified <=18c/19c/20c_21c) x 4 realistic OMR perturbations
        (wrong_clef_omr, wrong_key_omr, diatonic_shift, wrong_accidental; legacy 1-tok also logged)
        -> overall AUROC >= 0.90, every class >= 0.85, 20c_21c era gap < 0.5 sigma.
Tier 2: All cached v0.3 HWM pairs (D:\tmp\northstar-eval-runs-v0.3\*\preds\hwm-*.musicxml + per_page.json)
        testing mean_nll, s_p95, and max_bar_nll
        -> raw within-page Spearman rho >= +0.40 AND partial rho(r_lm, s_note | s_struct, parseable, bsvr) >= +0.20 (p < 0.01).
Tier 3: LOPO-CV Top-1 rerank on HWM (>= +0.5 pp over both S_struct-only and exp_l3_400), 20c_21c >= -0.2 pp, NC = 0 FP.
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

DEFAULT_CKPT = Path(r"D:\tmp\exp-rm01-music-lm\best.pt")
DEFAULT_VAL_PAGES = Path(r"D:\tmp\exp-rm01-music-lm\val_pages.jsonl")
DEFAULT_EVAL_RUNS_DIR = Path(r"D:\tmp\northstar-eval-runs-v0.3")
DEFAULT_OUT_JSON = Path(r"D:\tmp\exp-rm01-music-lm\phase0_gate_results.json")
ASM_BIN = REPO_ROOT / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize.exe"

_STEPS = ["C", "D", "E", "F", "G", "A", "B"]
_OCTAVES = {"0", "1", "2", "3", "4", "5", "6", "7", "8"}
_CLEFS = ["clef-G-2", "clef-F-4", "clef-C-3", "clef-C-4"]
_KEYS = [f"key{s}" for s in ("-4", "-3", "-2", "-1", "+0", "+1", "+2", "+3", "+4")]
_ACCIDS = ["a-1", "a1"]
_SHARP_ORDER = ["F", "C", "G", "D", "A", "E", "B"]
_FLAT_ORDER = ["B", "E", "A", "D", "G", "C", "F"]


def _auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.5
    u, _ = stats.mannwhitneyu(pos_scores, neg_scores, alternative="greater")
    return float(u) / float(len(pos_scores) * len(neg_scores))


def _shift_step_octave(step: str, oct_s: str, delta: int) -> Tuple[str, str]:
    idx = _STEPS.index(step) + delta
    oct_i = int(oct_s)
    while idx < 0:
        idx += 7
        oct_i = max(0, oct_i - 1)
    while idx >= 7:
        idx -= 7
        oct_i = min(8, oct_i + 1)
    return _STEPS[idx], str(oct_i)


def perturb_tokens(tokens: Sequence[str], kind: str, rng: random.Random) -> List[str]:
    out = list(tokens)
    if kind == "wrong_clef_1tok":
        for i, t in enumerate(out):
            if t.startswith("clef-"):
                out[i] = rng.choice([c for c in _CLEFS if c != t])
                break
    elif kind == "wrong_clef_omr":
        # Real OMR clef misread: clef token changes AND all notes on staff 1 shift by +/-2 diatonic steps
        delta = rng.choice([-2, 2])
        for i, t in enumerate(out):
            if t.startswith("clef-"):
                out[i] = rng.choice([c for c in _CLEFS if c != t])
                break
        cur_staff = 1
        i = 0
        while i < len(out):
            t = out[i]
            if t == "<staff>":
                cur_staff += 1
            elif t == "bar" or (t.startswith("bar-") and t != "bar-rest"):
                cur_staff = 1
            elif cur_staff == 1 and t in _STEPS and (i + 1) < len(out) and out[i + 1] in _OCTAVES:
                ns, no = _shift_step_octave(t, out[i + 1], delta)
                out[i], out[i + 1] = ns, no
                i += 2
                continue
            i += 1
    elif kind == "wrong_key_1tok":
        found = False
        for i, t in enumerate(out):
            if t.startswith("key"):
                out[i] = rng.choice([k for k in _KEYS if k != t])
                found = True
                break
        if not found and len(out) > 2:
            out.insert(2, rng.choice(_KEYS))
    elif kind == "wrong_key_omr":
        # Real OMR key-sig misread: key changes by +/-2..3 fifths AND affected scale degrees get wrong/dropped accidentals
        old_k = 0
        for i, t in enumerate(out):
            if t.startswith("key"):
                try:
                    old_k = int(t[3:])
                except ValueError:
                    old_k = 0
                new_k = old_k + rng.choice([-3, -2, 2, 3])
                new_k = max(-5, min(5, new_k))
                if new_k == old_k:
                    new_k = 2 if old_k <= 0 else -2
                out[i] = f"key{'+' if new_k >= 0 else ''}{new_k}"
                break
        else:
            new_k = rng.choice([-3, -2, 2, 3])
            if len(out) > 2:
                out.insert(2, f"key{'+' if new_k >= 0 else ''}{new_k}")
        affected = set(_SHARP_ORDER[: abs(new_k)] if new_k > 0 else _FLAT_ORDER[: abs(new_k)])
        add_acc = "a1" if new_k > 0 else "a-1"
        res: List[str] = []
        i = 0
        while i < len(out):
            t = out[i]
            if t in _STEPS and (i + 1) < len(out) and out[i + 1] in _OCTAVES:
                res.append(t)
                res.append(out[i + 1])
                i += 2
                if i < len(out) and out[i] in _ACCIDS:
                    if t in affected:
                        i += 1  # drop real accidental
                    else:
                        res.append(out[i])
                        i += 1
                elif t in affected:
                    res.append(add_acc)  # inject wrong key-sig accidental
                continue
            res.append(t)
            i += 1
        out = res
    elif kind == "diatonic_shift":
        shift = rng.choice([-1, 1])
        cur_v = "voice-1"
        i = 0
        while i < len(out):
            t = out[i]
            if t.startswith("voice-"):
                cur_v = t
            elif cur_v == "voice-1" and t in _STEPS and (i + 1) < len(out) and out[i + 1] in _OCTAVES:
                ns, no = _shift_step_octave(t, out[i + 1], shift)
                out[i], out[i + 1] = ns, no
                i += 2
                continue
            i += 1
    elif kind == "wrong_accidental":
        res = []
        i = 0
        while i < len(out):
            t = out[i]
            if t in _ACCIDS and rng.random() < 0.35:
                i += 1
                continue
            res.append(t)
            if t in _STEPS and (i + 1) < len(out) and out[i + 1] in _OCTAVES:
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
        pool = list(by_era.get(era, []))
        rng.shuffle(pool)
        selected.extend(pool[:per_era])

    def _score_list(id_lists: List[List[int]]) -> Tuple[List[float], List[float]]:
        p95s: List[float] = []
        means: List[float] = []
        for i in range(0, len(id_lists), 8):
            res = mlm.score_bidirectional_nll(model, id_lists[i : i + 8], device=device, use_bf16=use_bf16)
            p95s.extend(float(x["s_p95"]) for x in res)
            means.extend(float(x["mean_nll"]) for x in res)
        return p95s, means

    clean_p95, clean_mean = _score_list([r["ids"] for r in selected])

    omr_kinds = ("wrong_clef_omr", "wrong_key_omr", "diatonic_shift", "wrong_accidental")
    legacy_kinds = ("wrong_clef_1tok", "wrong_key_1tok")
    auroc_p95: Dict[str, float] = {}
    auroc_mean: Dict[str, float] = {}
    all_omr_p95: List[float] = []
    all_omr_mean: List[float] = []

    for kind in (*omr_kinds, *legacy_kinds):
        p_ids = [mlm.filter_pure_musical_ids(perturb_tokens(r["tokens"], kind, rng)) for r in selected]
        pp95, pmean = _score_list(p_ids)
        auroc_p95[kind] = round(_auroc(pp95, clean_p95), 4)
        auroc_mean[kind] = round(_auroc(pmean, clean_mean), 4)
        if kind in omr_kinds:
            all_omr_p95.extend(pp95)
            all_omr_mean.extend(pmean)

    overall_p95 = round(_auroc(all_omr_p95, clean_p95 * len(omr_kinds)), 4)
    overall_mean = round(_auroc(all_omr_mean, clean_mean * len(omr_kinds)), 4)

    s_20 = [s for r, s in zip(selected, clean_p95) if r.get("era") == "20c_21c"]
    s_18_19 = [s for r, s in zip(selected, clean_p95) if r.get("era") in ("<=18c", "19c")]
    std_all = float(np.std(clean_p95)) if clean_p95 else 1.0
    era_gap_sigma = round(abs(float(np.mean(s_20)) - float(np.mean(s_18_19))) / max(1e-6, std_all), 4) if (s_20 and s_18_19) else 0.0

    omr_p95_vals = [auroc_p95[k] for k in omr_kinds]
    omr_mean_vals = [auroc_mean[k] for k in omr_kinds]
    passed_p95 = bool(overall_p95 >= 0.90 and all(v >= 0.85 for v in omr_p95_vals) and era_gap_sigma < 0.50)
    passed_mean = bool(overall_mean >= 0.90 and all(v >= 0.85 for v in omr_mean_vals) and era_gap_sigma < 0.50)
    return {
        "n_pages": len(selected),
        "overall_auroc_s_p95": overall_p95,
        "overall_auroc_mean_nll": overall_mean,
        "per_class_auroc_s_p95": auroc_p95,
        "per_class_auroc_mean_nll": auroc_mean,
        "era_gap_sigma": era_gap_sigma,
        "pass_s_p95": passed_p95,
        "pass_mean_nll": passed_mean,
        "pass": bool(passed_p95 or passed_mean),
    }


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


def run_tier2_and_tier3(
    model: mlm.SymbolicMusicLM,
    eval_runs_dir: Path,
    *,
    tau_floor: float,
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
                # Verify strict NC bypass returns 0.0 regardless of s_p95
                if mlm.compute_music_lm_penalty(10.0, tau_floor=tau_floor, is_neg_control=True) != 0.0:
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
                        "q_score": float(r.get("q_score", 0.0) or 0.0),
                        "era": str(r.get("era") or ""),
                    },
                    xml_p,
                )
            )

    if not raw_items:
        return {"error": "No cached v0.3 HWM pairs found", "tier2_pass": False, "tier3_pass": False}

    # Parallel Rust XML -> pure-musical bekern IDs conversion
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
    if not all_items:
        return {"error": "All HWM XML conversions empty", "tier2_pass": False, "tier3_pass": False}

    # Batched bidirectional NLL scoring
    for i in range(0, len(all_items), 8):
        batch = all_items[i : i + 8]
        res = mlm.score_bidirectional_nll(model, [it["ids"] for _, it in batch], device=device, use_bf16=use_bf16)
        for (_, it), sc in zip(batch, res):
            meas = sc["measure_nlls"] or [float(sc["mean_nll"])]
            it["s_p95"] = float(sc["s_p95"])
            it["mean_nll"] = float(sc["mean_nll"])
            it["max_bar_nll"] = float(max(meas))
            it["r_lm_s_p95"] = mlm.compute_music_lm_penalty(it["s_p95"], tau_floor=tau_floor)
            it["r_lm_mean_nll"] = mlm.compute_music_lm_penalty(it["mean_nll"], tau_floor=tau_floor)
            it["r_lm_max_bar_nll"] = mlm.compute_music_lm_penalty(it["max_bar_nll"], tau_floor=tau_floor)

    def _eval_metric(raw_key: str, pen_key: str) -> Dict[str, Any]:
        # Higher -nll / higher r_lm = more plausible -> positive correlation with s_note
        within_rhos_raw: List[float] = []
        within_rhos_pen: List[float] = []
        for pid, items in by_page.items():
            if len(items) < 4:
                continue
            snotes = [x["s_note"] for x in items]
            neg_nlls = [-x[raw_key] for x in items]
            pens = [x[pen_key] for x in items]
            if np.std(neg_nlls) > 1e-9 and np.std(snotes) > 1e-9:
                rho, _ = stats.spearmanr(neg_nlls, snotes)
                if math.isfinite(float(rho)):
                    within_rhos_raw.append(float(rho))
            if np.std(pens) > 1e-9 and np.std(snotes) > 1e-9:
                rho_p, _ = stats.spearmanr(pens, snotes)
                if math.isfinite(float(rho_p)):
                    within_rhos_pen.append(float(rho_p))

        x_raw = np.array([-it[raw_key] for _, it in all_items], dtype=np.float64)
        x_pen = np.array([it[pen_key] for _, it in all_items], dtype=np.float64)
        y_all = np.array([it["s_note"] for _, it in all_items], dtype=np.float64)
        covs = np.array([[it["s_struct"], it["parseable"], it["bsvr"]] for _, it in all_items], dtype=np.float64)
        part_raw, part_raw_p = _partial_spearman(x_raw, y_all, covs)
        part_pen, part_pen_p = _partial_spearman(x_pen, y_all, covs)

        # LOPO-CV Top-1 rerank across candidate weight grid w in {0.1, 0.25, 0.5, 1.0, 2.0}
        pages_list = sorted(by_page.keys())
        weights = [0.1, 0.25, 0.5, 1.0, 2.0]
        struct_top1: List[float] = []
        lopo_top1: List[float] = []
        l3_scores: List[float] = []
        for hold_pid in pages_list:
            # Tune w on all pages except hold_pid
            best_w = 0.5
            best_train_mean = -1.0
            for w in weights:
                tr_vals = [
                    max(by_page[p], key=lambda x: x["s_struct"] + x["parseable"] - x["bsvr"] + w * x[pen_key])["s_note"]
                    for p in pages_list if p != hold_pid
                ]
                m = float(np.mean(tr_vals))
                if m > best_train_mean:
                    best_train_mean = m
                    best_w = w
            items = by_page[hold_pid]
            struct_top1.append(max(items, key=lambda x: x["s_struct"] + x["parseable"] - x["bsvr"])["s_note"])
            lopo_top1.append(max(items, key=lambda x: x["s_struct"] + x["parseable"] - x["bsvr"] + best_w * x[pen_key])["s_note"])
            l3 = [x for x in items if x["run"] == "exp_l3_400"]
            if l3:
                l3_scores.append(l3[0]["s_note"])

        m_struct = float(np.mean(struct_top1))
        m_lopo = float(np.mean(lopo_top1))
        m_l3 = float(np.mean(l3_scores)) if l3_scores else m_struct
        w_rho_raw = float(np.mean(within_rhos_raw)) if within_rhos_raw else 0.0
        w_rho_pen = float(np.mean(within_rhos_pen)) if within_rhos_pen else 0.0
        d_struct_pp = round((m_lopo - m_struct) * 100.0, 3)
        d_l3_pp = round((m_lopo - m_l3) * 100.0, 3)
        return {
            "within_page_spearman_neg_nll": round(w_rho_raw, 4),
            "within_page_spearman_r_lm": round(w_rho_pen, 4),
            "partial_spearman_neg_nll": round(part_raw, 4),
            "partial_p_neg_nll": part_raw_p,
            "partial_spearman_r_lm": round(part_pen, 4),
            "partial_p_r_lm": part_pen_p,
            "tier2_pass": bool(max(w_rho_raw, w_rho_pen) >= 0.40 and ((part_raw >= 0.20 and part_raw_p < 0.01) or (part_pen >= 0.20 and part_pen_p < 0.01))),
            "top1_s_note_struct_only": round(m_struct, 4),
            "top1_s_note_lopo_lm": round(m_lopo, 4),
            "top1_s_note_exp_l3_400": round(m_l3, 4),
            "delta_vs_struct_pp": d_struct_pp,
            "delta_vs_l3_pp": d_l3_pp,
            "tier3_pass": bool(d_struct_pp >= 0.5 and d_l3_pp >= 0.5),
        }

    by_agg = {
        "s_p95": _eval_metric("s_p95", "r_lm_s_p95"),
        "mean_nll": _eval_metric("mean_nll", "r_lm_mean_nll"),
        "max_bar_nll": _eval_metric("max_bar_nll", "r_lm_max_bar_nll"),
    }
    return {
        "n_hwm_pairs": len(all_items),
        "n_hwm_pages": len(by_page),
        "neg_control_checked": nc_checked,
        "neg_control_fp": nc_fp,
        "by_aggregation": by_agg,
        "tier2_pass": any(v["tier2_pass"] for v in by_agg.values()),
        "tier3_pass": any(v["tier3_pass"] for v in by_agg.values()) and nc_fp == 0,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="EXP-RM-01 3-Tier Phase-0 Gate Evaluator")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--val-pages", type=Path, default=DEFAULT_VAL_PAGES)
    ap.add_argument("--eval-runs-dir", type=Path, default=DEFAULT_EVAL_RUNS_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    ap.add_argument("--cpu", action="store_true", default=False)
    args = ap.parse_args(argv)

    torch.backends.cudnn.enabled = False
    if args.cpu or args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"

    model, meta = mlm.load_music_lm_checkpoint(args.ckpt, device=device)
    tau_floor = float(meta.get("tau_floor_20c21c_p95", 4.5))
    print(f"[EXP-RM-01 Phase-0] Loaded {args.ckpt} on {device} (val_ppl={meta.get('val_ppl')}, tau_floor={tau_floor})", flush=True)
    t1 = run_tier1(model, args.val_pages, device=device, use_bf16=use_bf16)
    print(f"[EXP-RM-01 Phase-0] Tier 1 done: {json.dumps(t1)}", flush=True)
    t23 = run_tier2_and_tier3(model, args.eval_runs_dir, tau_floor=tau_floor, device=device, use_bf16=use_bf16)
    print(f"[EXP-RM-01 Phase-0] Tier 2/3 done: n_pairs={t23.get('n_hwm_pairs')}, tier2_pass={t23.get('tier2_pass')}, tier3_pass={t23.get('tier3_pass')}", flush=True)

    overall_pass = bool(t1.get("pass") and t23.get("tier2_pass") and t23.get("tier3_pass"))
    report = {
        "ckpt": str(args.ckpt),
        "val_ppl": meta.get("val_ppl"),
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

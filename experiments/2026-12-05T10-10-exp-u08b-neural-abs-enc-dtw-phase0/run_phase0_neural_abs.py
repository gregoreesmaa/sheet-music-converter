#!/usr/bin/env python3
"""EXP-U08b Phase-0 Gate: Frozen UniOMR Encoder Column-Wise Banded 1D-DTW Cosine (CPU-first, 0 CU).

Replaces EXP-U08's raw Sauvola pixel-projection DTW with column-wise spatial feature
embeddings from a frozen UniOMR encoder on the exact 200 cached EXP-U08 HWM pairs
(20 NorthStar v0.2 HWM pages x 10 cached model predictions).

Hard Kill-Gate:
  - Within-page Spearman rho(enc_dtw_sim, s_note) >= +0.60
  - Global Spearman rho(enc_dtw_sim, s_note)      >= +0.45
  - 10-Candidate Top-1 rerank s_note delta        >= +1.0 pp vs exp_l2b_600 (0.3679)
If any gate fails, permanently close all render-and-compare RLVR tracks.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Spearman rank correlation with tie handling (pure NumPy/SciPy)."""
    if len(xs) < 2 or len(xs) != len(ys):
        return float("nan")
    a = np.asarray(xs, dtype=np.float64)
    b = np.asarray(ys, dtype=np.float64)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    try:
        from scipy.stats import spearmanr  # type: ignore[import-untyped]

        res = spearmanr(a, b)
        val = float(res.statistic) if hasattr(res, "statistic") else float(res[0])
        return 0.0 if math.isnan(val) else val
    except Exception:
        ra = np.argsort(np.argsort(a)).astype(np.float64)
        rb = np.argsort(np.argsort(b)).astype(np.float64)
        ra -= ra.mean()
        rb -= rb.mean()
        denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
        return float(np.dot(ra, rb) / denom) if denom > 1e-12 else 0.0


def load_config(config_path: Path) -> Dict[str, Any]:
    return json.loads(config_path.read_text(encoding="utf-8"))


def discover_hwm_pairs(
    cfg: Dict[str, Any],
    limit_pages: int = 0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Discover the exact 20 HWM pages x 10 cached model predictions (200 pairs)."""
    inp = cfg["inputs"]
    manifest_path = Path(inp["northstar_v02_hwm_manifest"])
    images_dir = Path(inp["northstar_v02_images_dir"])
    eval_runs_dir = Path(inp["northstar_v02_eval_runs_dir"])
    models: List[str] = list(inp["cached_models"])

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_pages = manifest.get("pages") or manifest.get("items") or []
    hwm_pages: List[Dict[str, Any]] = []
    for row in raw_pages:
        if str(row.get("domain", "")).upper() != "HWM":
            continue
        if row.get("is_negative_control"):
            continue
        page_id = str(row["page_id"])
        img_rel = row.get("image_path") or row.get("image") or f"{page_id}.png"
        img_path = Path(img_rel)
        if not img_path.is_absolute():
            cand1 = manifest_path.parent / img_rel
            cand2 = images_dir / Path(img_rel).name
            img_path = cand1 if cand1.is_file() else cand2
        hwm_pages.append({"page_id": page_id, "image_path": str(img_path)})

    if limit_pages > 0:
        hwm_pages = hwm_pages[:limit_pages]

    # Index per-page scores from each cached model's per_page.json
    model_scores: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for m in models:
        pp_path = eval_runs_dir / m / "per_page.json"
        if not pp_path.is_file():
            model_scores[m] = {}
            continue
        pp_data = json.loads(pp_path.read_text(encoding="utf-8"))
        by_pid: Dict[str, Dict[str, Any]] = {}
        for row in pp_data.get("pages", []):
            pid = str(row.get("page_id", ""))
            if pid:
                by_pid[pid] = row
        model_scores[m] = by_pid

    pairs: List[Dict[str, Any]] = []
    for page in hwm_pages:
        pid = page["page_id"]
        for m in models:
            row = model_scores.get(m, {}).get(pid, {})
            pred_src = row.get("pred_source")
            pred_path = Path(pred_src) if pred_src else (eval_runs_dir / m / "preds" / f"{pid}.musicxml")
            pairs.append(
                {
                    "page_id": pid,
                    "image_path": page["image_path"],
                    "model": m,
                    "pred_musicxml": str(pred_path),
                    "pred_exists": pred_path.is_file(),
                    "s_note": float(row.get("s_note", 0.0) or 0.0),
                    "q_score": float(row.get("q_score", 0.0) or 0.0),
                    "parseable": bool(row.get("parseable", False)),
                }
            )
    return hwm_pages, pairs


def render_musicxml_to_png_bytes(
    musicxml_path: Path,
    page_width: int = 2100,
    page_height: int = 2970,
    scale: int = 40,
    png_width: int = 1024,
) -> Optional[bytes]:
    """Render first page of a MusicXML file to PNG bytes via Verovio + resvg_py."""
    if not musicxml_path.is_file():
        return None
    try:
        import resvg_py  # type: ignore[import-untyped]
        import verovio  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "Both 'verovio' and 'resvg_py' are required for candidate rendering."
        ) from exc

    try:
        xml_text = musicxml_path.read_text(encoding="utf-8", errors="replace")
        if not xml_text.strip():
            return None
        tk = verovio.toolkit()
        tk.setOptions(
            {
                "pageWidth": int(page_width),
                "pageHeight": int(page_height),
                "scale": int(scale),
                "adjustPageHeight": True,
                "footer": "none",
                "header": "none",
            }
        )
        if not tk.loadData(xml_text):
            return None
        if tk.getPageCount() < 1:
            return None
        svg_str = tk.renderToSVG(1)
        if not svg_str:
            return None
        png_bytes = resvg_py.svg_to_bytes(
            svg_string=svg_str,
            width=int(png_width),
            background="white",
        )
        return bytes(png_bytes) if png_bytes else None
    except Exception:
        return None


def extract_encoder_band_columns(
    model: Any,
    pil_rgb: Any,
    max_dim: int = 1024,
    keep_ratio_override: float = 1.0,
    n_vertical_bands: int = 4,
) -> List[np.ndarray]:
    """Run frozen UniOMR encoder on CPU and return `n_vertical_bands` arrays of shape (W_p, D)."""
    import torch
    import uni_omr  # type: ignore[import-not-found]

    pil_resized = uni_omr._resize_fullpage_pil(pil_rgb, int(max_dim))
    img_t = uni_omr._pil_to_chw_tensor(pil_resized).unsqueeze(0).to(torch.device("cpu"))

    with torch.inference_mode():
        mem_out, _, router_info = model.encode_image(
            img_t,
            keep_ratio_override=float(keep_ratio_override),
            return_aux=False,
        )

    mem = mem_out[-1] if isinstance(mem_out, (list, tuple)) else mem_out
    # mem: (1, K + n_bg, D)
    h_p, w_p = int(router_info["grid_hw"][0]), int(router_info["grid_hw"][1])
    kept_idx = router_info["kept_idx"][0].detach().cpu().numpy().astype(np.int64)
    k_kept = int(kept_idx.shape[0])
    tok_feats = mem[0, :k_kept, :].detach().float().cpu().numpy()  # (K, D)
    dim = int(tok_feats.shape[1])

    grid = np.zeros((h_p * w_p, dim), dtype=np.float32)
    counts = np.zeros((h_p * w_p,), dtype=np.float32)
    valid = (kept_idx >= 0) & (kept_idx < h_p * w_p)
    grid[kept_idx[valid]] = tok_feats[valid]
    counts[kept_idx[valid]] = 1.0

    grid_2d = grid.reshape(h_p, w_p, dim)
    cnt_2d = counts.reshape(h_p, w_p, 1)

    edges = np.linspace(0, h_p, int(n_vertical_bands) + 1, dtype=np.int32)
    bands: List[np.ndarray] = []
    for b in range(int(n_vertical_bands)):
        y0 = int(edges[b])
        y1 = max(y0 + 1, int(edges[b + 1]))
        band_sum = grid_2d[y0:y1, :, :].sum(axis=0)  # (W_p, D)
        band_cnt = np.maximum(cnt_2d[y0:y1, :, :].sum(axis=0), 1.0)  # (W_p, 1)
        bands.append((band_sum / band_cnt).astype(np.float32))
    return bands


def score_encoder_dtw_bands(
    page_bands: Sequence[np.ndarray],
    cand_bands: Sequence[np.ndarray],
    band_frac: float = 0.15,
) -> float:
    """Mean column-wise Sakoe-Chiba banded 1D-DTW cosine similarity across vertical bands."""
    from sa_abs_verifier import sakoe_chiba_dtw_cosine  # type: ignore[import-not-found]

    if not page_bands or len(page_bands) != len(cand_bands):
        return 0.0
    sims = [
        float(sakoe_chiba_dtw_cosine(pb, cb, band_frac=float(band_frac)))
        for pb, cb in zip(page_bands, cand_bands)
    ]
    return float(np.mean(sims)) if sims else 0.0


def evaluate_results(
    records: Sequence[Dict[str, Any]],
    cfg: Dict[str, Any],
    baseline_json: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute Spearman correlations, Top-1 rerank delta, and hard kill-gate verdict."""
    gates = cfg["kill_gates"]
    by_page: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        by_page.setdefault(rec["page_id"], []).append(rec)

    all_sim = [float(r["enc_dtw_sim"]) for r in records]
    all_snote = [float(r["s_note"]) for r in records]
    all_qscore = [float(r["q_score"]) for r in records]

    global_rho_snote = _spearman_rho(all_sim, all_snote)
    global_rho_qscore = _spearman_rho(all_sim, all_qscore)

    within_snote: List[float] = []
    within_qscore: List[float] = []
    rerank_snotes: List[float] = []
    oracle_snotes: List[float] = []
    greedy_snotes: List[float] = []
    greedy_model = str(gates["greedy_baseline_model"])

    for pid, rows in sorted(by_page.items()):
        sims = [float(r["enc_dtw_sim"]) for r in rows]
        snotes = [float(r["s_note"]) for r in rows]
        qscores = [float(r["q_score"]) for r in rows]
        within_snote.append(_spearman_rho(sims, snotes))
        within_qscore.append(_spearman_rho(sims, qscores))

        best_idx = int(np.argmax(sims))
        rerank_snotes.append(snotes[best_idx])
        oracle_snotes.append(float(max(snotes)))
        g_rows = [r for r in rows if r["model"] == greedy_model]
        if g_rows:
            greedy_snotes.append(float(g_rows[0]["s_note"]))

    mean_within_rho = float(np.mean(within_snote)) if within_snote else 0.0
    median_within_rho = float(np.median(within_snote)) if within_snote else 0.0
    mean_within_q = float(np.mean(within_qscore)) if within_qscore else 0.0

    top1_rerank = float(np.mean(rerank_snotes)) if rerank_snotes else 0.0
    oracle_top1 = float(np.mean(oracle_snotes)) if oracle_snotes else 0.0
    greedy_base = (
        float(np.mean(greedy_snotes))
        if greedy_snotes
        else float(gates["greedy_baseline_s_note"])
    )
    rerank_delta_pp = (top1_rerank - greedy_base) * 100.0

    pass_within = mean_within_rho >= float(gates["within_page_spearman_rho_min"])
    pass_global = global_rho_snote >= float(gates["enc_dtw_sim_spearman_min"])
    pass_rerank = rerank_delta_pp >= float(gates["top1_rerank_delta_pp_min"])
    verdict = "GO_PROMOTE" if (pass_within and pass_global and pass_rerank) else "NO_GO_DISCARD"

    return {
        "experiment": cfg["experiment_id"],
        "slug": cfg["slug"],
        "verdict": verdict,
        "kill_gates": {
            "within_page_spearman_rho_min": float(gates["within_page_spearman_rho_min"]),
            "enc_dtw_sim_spearman_min": float(gates["enc_dtw_sim_spearman_min"]),
            "top1_rerank_delta_pp_min": float(gates["top1_rerank_delta_pp_min"]),
            "pass_within_page_rho": pass_within,
            "pass_enc_dtw_sim_rho": pass_global,
            "pass_top1_rerank": pass_rerank,
        },
        "n_pages": len(by_page),
        "n_pairs": len(records),
        "global_spearman": {
            "enc_dtw_sim_vs_s_note": round(global_rho_snote, 4),
            "enc_dtw_sim_vs_q_score": round(global_rho_qscore, 4),
        },
        "within_page_spearman": {
            "mean_vs_s_note": round(mean_within_rho, 4),
            "median_vs_s_note": round(median_within_rho, 4),
            "mean_vs_q_score": round(mean_within_q, 4),
        },
        "rerank_s_note": {
            "greedy_baseline_model": greedy_model,
            "greedy_baseline": round(greedy_base, 4),
            "neural_abs_top1_rerank": round(top1_rerank, 4),
            "top1_rerank_delta_pp": round(rerank_delta_pp, 2),
            "oracle_top1": round(oracle_top1, 4),
        },
        "exp_u08_baseline_reference": baseline_json or {},
    }


def run_dry_run(cfg: Dict[str, Any], limit_pages: int = 0) -> int:
    inp = cfg["inputs"]
    baseline_path = Path(inp["baseline_phase0_spearman_json"])
    ckpt_path = Path(inp["encoder_checkpoint"])
    hwm_pages, pairs = discover_hwm_pairs(cfg, limit_pages=limit_pages)

    missing_imgs = [p["image_path"] for p in hwm_pages if not Path(p["image_path"]).is_file()]
    missing_preds = [p["pred_musicxml"] for p in pairs if not p["pred_exists"]]

    deps = {
        mod: (importlib.util.find_spec(mod) is not None)
        for mod in ("torch", "PIL", "scipy", "verovio", "resvg_py")
    }
    summary = {
        "mode": "dry_run",
        "experiment_id": cfg["experiment_id"],
        "device": cfg.get("device", "cpu"),
        "budget_cu": cfg.get("budget_cu", 0),
        "baseline_json_exists": baseline_path.is_file(),
        "encoder_checkpoint_exists": ckpt_path.is_file(),
        "encoder_checkpoint": str(ckpt_path),
        "n_pages_discovered": len(hwm_pages),
        "n_pairs_discovered": len(pairs),
        "missing_images_count": len(missing_imgs),
        "missing_preds_count": len(missing_preds),
        "dependencies": deps,
        "kill_gates": cfg["kill_gates"],
    }
    print(json.dumps(summary, indent=2))
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_cfg = Path(__file__).resolve().parent / "config.json"
    p = argparse.ArgumentParser(description="EXP-U08b Phase-0 CPU Gate (Frozen UniOMR Encoder DTW).")
    p.add_argument("--config", type=Path, default=default_cfg, help="Path to config.json")
    p.add_argument("--dry-run", action="store_true", help="Validate inputs/deps/pairs without running inference")
    p.add_argument("--ckpt", type=Path, default=None, help="Override frozen UniOMR encoder checkpoint path")
    p.add_argument("--max-dim", type=int, default=None, help="Override encoder input max_dim")
    p.add_argument("--n-bands", type=int, default=None, help="Override vertical pooling bands")
    p.add_argument("--dtw-band-frac", type=float, default=None, help="Override Sakoe-Chiba band fraction")
    p.add_argument("--out-dir", type=Path, default=None, help="Override output/cache directory")
    p.add_argument("--limit-pages", type=int, default=0, help="Optional cap on HWM pages for quick smoke test")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.ckpt is not None:
        cfg["inputs"]["encoder_checkpoint"] = str(args.ckpt)
    if args.max_dim is not None:
        cfg["hyperparameters"]["max_dim"] = int(args.max_dim)
    if args.n_bands is not None:
        cfg["hyperparameters"]["n_vertical_bands"] = int(args.n_bands)
    if args.dtw_band_frac is not None:
        cfg["hyperparameters"]["dtw_band_frac"] = float(args.dtw_band_frac)
    if args.out_dir is not None:
        cfg["out_dir"] = str(args.out_dir)

    if args.dry_run:
        return run_dry_run(cfg, limit_pages=int(args.limit_pages))

    import torch
    from PIL import Image
    import eval_uni_suite31  # type: ignore[import-not-found]

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    png_cache_dir = out_dir / "rendered_pngs"
    png_cache_dir.mkdir(parents=True, exist_ok=True)
    pair_cache_path = out_dir / "pair_cache.jsonl"

    baseline_path = Path(cfg["inputs"]["baseline_phase0_spearman_json"])
    baseline_json = (
        json.loads(baseline_path.read_text(encoding="utf-8"))
        if baseline_path.is_file()
        else None
    )

    hwm_pages, pairs = discover_hwm_pairs(cfg, limit_pages=int(args.limit_pages))
    hp = cfg["hyperparameters"]
    max_dim = int(hp["max_dim"])
    keep_ratio = float(hp["keep_ratio_override"])
    n_bands = int(hp["n_vertical_bands"])
    band_frac = float(hp["dtw_band_frac"])

    # Resume from any previously completed pairs
    cached_records: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if pair_cache_path.is_file():
        for line in pair_cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            cached_records[(rec["page_id"], rec["model"])] = rec

    ckpt_path = Path(cfg["inputs"]["encoder_checkpoint"])
    print(f"[EXP-U08b] Loading frozen UniOMR encoder on CPU from {ckpt_path} ...", flush=True)
    t0 = time.perf_counter()
    model, _, meta = eval_uni_suite31.load_uni_checkpoint(ckpt_path, device=torch.device("cpu"))
    print(
        f"[EXP-U08b] Loaded arch={meta.get('arch')} step={meta.get('step')} in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )

    page_band_cache: Dict[str, List[np.ndarray]] = {}
    records: List[Dict[str, Any]] = []

    with pair_cache_path.open("a", encoding="utf-8") as cache_f:
        for idx, pair in enumerate(pairs, start=1):
            key = (pair["page_id"], pair["model"])
            if key in cached_records:
                records.append(cached_records[key])
                continue

            pid = pair["page_id"]
            if pid not in page_band_cache:
                with Image.open(pair["image_path"]) as im:
                    page_rgb = im.convert("RGB")
                page_band_cache[pid] = extract_encoder_band_columns(
                    model,
                    page_rgb,
                    max_dim=max_dim,
                    keep_ratio_override=keep_ratio,
                    n_vertical_bands=n_bands,
                )

            t_pair = time.perf_counter()
            png_path = png_cache_dir / f"{pair['model']}__{pid}.png"
            png_bytes: Optional[bytes] = None
            if png_path.is_file():
                png_bytes = png_path.read_bytes()
            elif pair["pred_exists"]:
                png_bytes = render_musicxml_to_png_bytes(
                    Path(pair["pred_musicxml"]),
                    page_width=int(hp["verovio_page_width"]),
                    page_height=int(hp["verovio_page_height"]),
                    scale=int(hp["verovio_scale"]),
                    png_width=int(hp["render_png_width"]),
                )
                if png_bytes:
                    png_path.write_bytes(png_bytes)

            if png_bytes:
                with Image.open(io.BytesIO(png_bytes)) as cand_im:
                    cand_rgb = cand_im.convert("RGB")
                cand_bands = extract_encoder_band_columns(
                    model,
                    cand_rgb,
                    max_dim=max_dim,
                    keep_ratio_override=keep_ratio,
                    n_vertical_bands=n_bands,
                )
                sim = score_encoder_dtw_bands(page_band_cache[pid], cand_bands, band_frac=band_frac)
                render_ok = True
            else:
                sim = 0.0
                render_ok = False

            rec = {
                "page_id": pid,
                "model": pair["model"],
                "s_note": pair["s_note"],
                "q_score": pair["q_score"],
                "render_ok": render_ok,
                "enc_dtw_sim": round(float(sim), 6),
                "elapsed_ms": round((time.perf_counter() - t_pair) * 1000.0, 2),
            }
            cache_f.write(json.dumps(rec) + "\n")
            cache_f.flush()
            records.append(rec)

            if idx % 10 == 0 or idx == len(pairs):
                print(
                    f"[EXP-U08b] [{idx}/{len(pairs)}] {pid} x {pair['model']} "
                    f"enc_dtw_sim={sim:.4f} s_note={pair['s_note']:.4f} ({rec['elapsed_ms']:.0f} ms)",
                    flush=True,
                )

    results = evaluate_results(records, cfg, baseline_json)
    out_json = out_dir / "phase0_neural_abs_results.json"
    _atomic_write_json(out_json, results)
    print(f"[EXP-U08b] Verdict={results['verdict']} -> {out_json}", flush=True)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

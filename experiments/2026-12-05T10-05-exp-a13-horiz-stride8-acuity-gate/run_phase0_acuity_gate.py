#!/usr/bin/env python3
"""EXP-A13 Phase-0 Zero-Train Horizontal Acuity Gate (1.0x vs 1.5x scale).

Runs frozen `iter25_s2 step_004000_ema.pt` on a deterministic NorthStar v0.3
diagnostic slice (all 20 HWM pages + stratified GT-text-bearing CDR/RWP/ALS
pages) at 1.0x (max_dim=1536, min_max_dim=1280, max_mem_tokens=3072) vs 1.5x
(max_dim=2304, min_max_dim=1920, max_mem_tokens=6912) on local RTX 4080 SUPER
(0 CU, ~8-10 min).

Hard kill-gate:
    delta_s_expr_text < +0.05 AND delta_hwm_q < +3.0  ->  TRUE DEAD END

Supports `--dry-run` (CPU-only, touches zero GPU resources).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


def _has_gt_text_tags(gt_musicxml: str | None, tags: Sequence[str]) -> bool:
    if not gt_musicxml:
        return False
    p = Path(gt_musicxml)
    if not p.is_file():
        return False
    text = p.read_text(encoding="utf-8", errors="replace")
    return any(tag in text for tag in tags)


def build_slice_manifest(
    full_manifest: Mapping[str, Any],
    slice_cfg: Mapping[str, Any],
    *,
    full_text_slice: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select all HWM music pages + GT-text-bearing non-HWM pages."""
    pages = list(full_manifest.get("pages", []))
    tags = tuple(slice_cfg.get("text_gt_tags", ("<lyric", "<words", "<harmony", "<rehearsal", "<metronome")))
    quotas: Mapping[str, int] = slice_cfg.get("non_hwm_text_quotas", {"CDR": 15, "RWP": 15, "ALS": 10})
    seed = int(slice_cfg.get("sample_seed", 42))
    include_all_hwm = bool(slice_cfg.get("include_all_hwm", True))

    hwm_pages: list[dict[str, Any]] = []
    non_hwm_text_by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in pages:
        if rec.get("is_negative_control"):
            continue
        domain = str(rec.get("domain", ""))
        if include_all_hwm and domain == "HWM":
            hwm_pages.append(rec)
            continue
        if _has_gt_text_tags(rec.get("gt_musicxml"), tags):
            non_hwm_text_by_domain[domain].append(rec)

    selected: list[dict[str, Any]] = list(hwm_pages)
    rng = random.Random(seed)
    sampled_counts: dict[str, int] = {"HWM": len(hwm_pages)}

    for domain in sorted(non_hwm_text_by_domain.keys()):
        pool = sorted(non_hwm_text_by_domain[domain], key=lambda r: str(r.get("page_id", "")))
        if full_text_slice:
            chosen = pool
        else:
            q = int(quotas.get(domain, 0))
            if q <= 0:
                chosen = []
            elif q >= len(pool):
                chosen = pool
            else:
                chosen = sorted(rng.sample(pool, q), key=lambda r: str(r.get("page_id", "")))
        selected.extend(chosen)
        sampled_counts[domain] = len(chosen)

    sub_manifest = dict(full_manifest)
    sub_manifest["pages"] = selected
    sub_manifest["exp_a13_slice_meta"] = {
        "full_text_slice": bool(full_text_slice),
        "sample_seed": seed,
        "counts_by_domain": sampled_counts,
        "total_pages": len(selected),
    }
    stats = {
        "total_pages": len(selected),
        "counts_by_domain": sampled_counts,
        "available_non_hwm_text_by_domain": {k: len(v) for k, v in sorted(non_hwm_text_by_domain.items())},
        "page_ids": [str(r["page_id"]) for r in selected],
    }
    return sub_manifest, stats


def build_infer_cmd(
    *,
    infer_script: Path,
    ckpt: Path,
    manifest: Path,
    pred_dir: Path,
    arm_cfg: Mapping[str, Any],
    keep_router_cap: bool = False,
) -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        str(infer_script),
        "--ckpt",
        str(ckpt),
        "--manifest",
        str(manifest),
        "--pred-dir",
        str(pred_dir),
        "--max-dim",
        str(int(arm_cfg["max_dim"])),
        "--min-max-dim",
        str(int(arm_cfg["min_max_dim"])),
        "--max-len",
        str(int(arm_cfg.get("max_len", 4096))),
    ]
    max_mem = arm_cfg.get("max_mem_tokens")
    if not keep_router_cap and max_mem is not None and int(max_mem) > 0:
        cmd.extend(["--max-mem-tokens", str(int(max_mem))])
    return cmd


def build_score_cmd(
    *,
    runner_script: Path,
    manifest: Path,
    pred_dir: Path,
    system_name: str,
    report_out: Path,
    per_page_out: Path,
    northstar_root: Path,
    scorer_cfg: Mapping[str, Any],
) -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        str(runner_script),
        "--manifest",
        str(manifest),
        "--pred-dir",
        str(pred_dir),
        "--system-name",
        system_name,
        "--out",
        str(report_out),
        "--per-page-out",
        str(per_page_out),
        "--northstar-root",
        str(northstar_root),
        "--n-boot",
        str(int(scorer_cfg.get("n_boot", 200))),
        "--bootstrap-seed",
        str(int(scorer_cfg.get("bootstrap_seed", 42))),
    ]
    if not bool(scorer_cfg.get("strict_validate", False)):
        cmd.append("--no-strict-validate")
    return cmd


def _stage_reused_preds(src_dir: Path, dst_dir: Path, page_ids: Sequence[str]) -> int:
    """Copy existing 1.0x MusicXML predictions for the selected slice into dst_dir."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for pid in page_ids:
        src = src_dir / f"{pid}.musicxml"
        dst = dst_dir / f"{pid}.musicxml"
        if src.is_file() and not dst.is_file():
            shutil.copy2(src, dst)
            copied += 1
    src_flags = src_dir / "ns_infer_flags.json"
    dst_flags = dst_dir / "ns_infer_flags.json"
    if src_flags.is_file() and not dst_flags.is_file():
        shutil.copy2(src_flags, dst_flags)
    return copied


def _extract_arm_metrics(report_path: Path, flags_path: Path | None) -> dict[str, Any]:
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    hl = rep.get("layer1_headline", {})
    axes = hl.get("axes_macro", {})
    strata = hl.get("stratum_scores", {})
    cfr = hl.get("stratum_cfr", {})
    out: dict[str, Any] = {
        "ns_score": float(hl.get("ns_score", 0.0)),
        "hwm_q": float(strata.get("HWM", 0.0)),
        "cfr_hwm": float(cfr.get("HWM", 0.0)),
        "s_expr": float(axes.get("s_expr", 0.0)),
        "s_expr_music": float(axes.get("s_expr_music", 0.0)),
        "s_expr_text": float(axes.get("s_expr_text", 0.0)),
        "s_expr_text_nonempty": (
            float(axes["s_expr_text_nonempty"])
            if axes.get("s_expr_text_nonempty") is not None
            else None
        ),
        "s_note": float(axes.get("s_note", 0.0)),
        "s_struct": float(axes.get("s_struct", 0.0)),
        "stratum_scores": dict(strata),
    }
    if flags_path is not None and flags_path.is_file():
        fl = json.loads(flags_path.read_text(encoding="utf-8"))
        out["export_integrity"] = {
            "n_pages": int(fl.get("n_pages", 0)),
            "rust": int(fl.get("rust", 0)),
            "empty_abstain": int(fl.get("empty_abstain", 0)),
            "py_fallback": int(fl.get("py_fallback", 0)),
            "fail": int(fl.get("fail", 0)),
            "truncated_count": int(fl.get("truncated_count", 0)),
            "no_eos_count": int(fl.get("no_eos_count", 0)),
        }
    return out


def evaluate_kill_gate(
    m_1x: Mapping[str, Any],
    m_15x: Mapping[str, Any],
    gate_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    d_expr_text = round(float(m_15x["s_expr_text"]) - float(m_1x["s_expr_text"]), 6)
    d_hwm_q = round(float(m_15x["hwm_q"]) - float(m_1x["hwm_q"]), 4)
    d_cfr_hwm = round(float(m_15x["cfr_hwm"]) - float(m_1x["cfr_hwm"]), 4)
    d_expr_text_ne = (
        round(float(m_15x["s_expr_text_nonempty"]) - float(m_1x["s_expr_text_nonempty"]), 6)
        if m_1x.get("s_expr_text_nonempty") is not None and m_15x.get("s_expr_text_nonempty") is not None
        else None
    )

    min_d_expr = float(gate_cfg.get("min_delta_s_expr_text", 0.05))
    min_d_hwm = float(gate_cfg.get("min_delta_hwm_q", 3.0))
    max_cfr_reg = float(gate_cfg.get("max_cfr_hwm_regression", 0.05))
    req_zero_py = bool(gate_cfg.get("require_zero_py_fallback", True))

    integrity_issues: list[str] = []
    if req_zero_py:
        for label, m in (("scale_1.0x", m_1x), ("scale_1.5x", m_15x)):
            ei = m.get("export_integrity")
            if isinstance(ei, Mapping):
                if int(ei.get("py_fallback", 0)) > 0:
                    integrity_issues.append(f"{label}: py_fallback={ei['py_fallback']}")
                if int(ei.get("fail", 0)) > 0:
                    integrity_issues.append(f"{label}: fail={ei['fail']}")

    expr_pass = d_expr_text >= min_d_expr
    hwm_pass = d_hwm_q >= min_d_hwm
    cfr_ok = d_cfr_hwm <= max_cfr_reg

    if integrity_issues:
        verdict = "INCONCLUSIVE_INTEGRITY_ERROR"
        recommendation = "Fix Rust export fallback/failures before applying kill-gate."
    elif not expr_pass and not hwm_pass:
        verdict = "KILL_TRUE_DEAD_END"
        recommendation = (
            "Hard kill-gate triggered (delta_s_expr_text < +0.05 AND delta_hwm_q < +3.0). "
            "Declare (8,8) horizontal stride a TRUE DEAD END at 0 CU and close EXP-A13."
        )
    elif not cfr_ok:
        verdict = "HOLD_CFR_REGRESSION"
        recommendation = (
            f"Acuity signal observed, but CFR_HWM regressed by {d_cfr_hwm:+.4f} (> +{max_cfr_reg:.2f}). "
            "Inspect HWM per-page failures before unlocking Phase-1."
        )
    else:
        verdict = "PASS_UNLOCK_PHASE1"
        recommendation = (
            "Acuity gate PASSED. Proceed to Phase-1 (8,8) stride controlled A/B spec "
            "(or verify on --full-text-slice if near threshold)."
        )

    return {
        "verdict": verdict,
        "recommendation": recommendation,
        "deltas": {
            "delta_s_expr_text": d_expr_text,
            "delta_s_expr_text_nonempty": d_expr_text_ne,
            "delta_hwm_q": d_hwm_q,
            "delta_cfr_hwm": d_cfr_hwm,
            "delta_ns_score": round(float(m_15x["ns_score"]) - float(m_1x["ns_score"]), 4),
        },
        "checks": {
            "expr_text_pass": expr_pass,
            "hwm_pass": hwm_pass,
            "cfr_ok": cfr_ok,
            "integrity_issues": integrity_issues,
        },
        "thresholds": {
            "min_delta_s_expr_text": min_d_expr,
            "min_delta_hwm_q": min_d_hwm,
            "max_cfr_hwm_regression": max_cfr_reg,
        },
    }


def _run_cmd(cmd: Sequence[str], *, cwd: Path, dry_run: bool) -> float:
    pretty = " ".join(f'"{c}"' if " " in c else c for c in cmd)
    print(f"[exp-a13] CMD: {pretty}", flush=True)
    if dry_run:
        return 0.0
    t0 = time.perf_counter()
    proc = subprocess.run(list(cmd), cwd=str(cwd), check=False)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {pretty}")
    return dt


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="EXP-A13 Phase-0 1.0x vs 1.5x Horizontal Acuity Gate")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.json")
    ap.add_argument("--out-dir", type=Path, default=None, help="Override output directory from config.json")
    ap.add_argument(
        "--full-text-slice",
        action="store_true",
        default=False,
        help="Evaluate all 182 GT-text-bearing + HWM pages instead of the 60-page 10-min stratified slice.",
    )
    ap.add_argument(
        "--reuse-1x-dir",
        type=Path,
        default=None,
        help="Optional existing 1.0x preds dir (e.g. D:\\tmp\\northstar-eval-runs-v0.3\\iter25_s2_4k\\preds) to reuse 1.0x MusicXMLs.",
    )
    ap.add_argument(
        "--keep-router-cap",
        action="store_true",
        default=False,
        help="Do not override --max-mem-tokens on 1.5x arm (ablation to test router cap sensitivity).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate paths, build slice summary, and print exact commands without touching the GPU.",
    )
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    paths = cfg["paths"]

    ckpt = _resolve_path(paths["checkpoint"])
    manifest_path = _resolve_path(paths["northstar_manifest"])
    northstar_root = _resolve_path(paths["northstar_root"])
    infer_script = _resolve_path(paths["infer_script"])
    runner_script = _resolve_path(paths["runner_script"])
    out_dir = args.out_dir.resolve() if args.out_dir is not None else _resolve_path(paths["out_dir"])

    missing = [
        str(p)
        for p in (ckpt, manifest_path, northstar_root, infer_script, runner_script)
        if not p.exists()
    ]
    if missing:
        print(f"[exp-a13] ERROR: missing required paths: {missing}", file=sys.stderr)
        return 2

    full_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sub_manifest, slice_stats = build_slice_manifest(
        full_manifest,
        cfg["slice"],
        full_text_slice=bool(args.full_text_slice),
    )

    print(
        f"[exp-a13] Slice ready: total={slice_stats['total_pages']} pages "
        f"by_domain={slice_stats['counts_by_domain']} (full_text_slice={bool(args.full_text_slice)})",
        flush=True,
    )

    slice_manifest_path = out_dir / "phase0_slice_manifest.json"
    if not args.dry_run:
        _atomic_write_json(slice_manifest_path, sub_manifest)
    else:
        print(f"[exp-a13] DRY-RUN: would write slice manifest -> {slice_manifest_path}", flush=True)

    arm_reports: dict[str, dict[str, Any]] = {}
    timings_s: dict[str, dict[str, float]] = {}

    for arm_name in ("scale_1.0x", "scale_1.5x"):
        arm_cfg = cfg["arms"][arm_name]
        arm_dir = out_dir / arm_name
        pred_dir = arm_dir / "preds"
        report_out = arm_dir / "report.json"
        per_page_out = arm_dir / "per_page.json"

        reused = 0
        if arm_name == "scale_1.0x" and args.reuse_1x_dir is not None:
            if not args.dry_run:
                reused = _stage_reused_preds(args.reuse_1x_dir, pred_dir, slice_stats["page_ids"])
                print(
                    f"[exp-a13] Reused {reused}/{slice_stats['total_pages']} 1.0x preds from {args.reuse_1x_dir}",
                    flush=True,
                )
            else:
                print(
                    f"[exp-a13] DRY-RUN: would stage 1.0x preds from {args.reuse_1x_dir} -> {pred_dir}",
                    flush=True,
                )

        infer_cmd = build_infer_cmd(
            infer_script=infer_script,
            ckpt=ckpt,
            manifest=slice_manifest_path,
            pred_dir=pred_dir,
            arm_cfg=arm_cfg,
            keep_router_cap=bool(args.keep_router_cap) and arm_name == "scale_1.5x",
        )
        score_cmd = build_score_cmd(
            runner_script=runner_script,
            manifest=slice_manifest_path,
            pred_dir=pred_dir,
            system_name=f"exp_a13_{arm_name.replace('.', 'p')}",
            report_out=report_out,
            per_page_out=per_page_out,
            northstar_root=northstar_root,
            scorer_cfg=cfg["scorer"],
        )

        t_infer = _run_cmd(infer_cmd, cwd=REPO_ROOT, dry_run=bool(args.dry_run))
        t_score = _run_cmd(score_cmd, cwd=REPO_ROOT, dry_run=bool(args.dry_run))
        timings_s[arm_name] = {"infer_s": round(t_infer, 2), "score_s": round(t_score, 2)}

        if not args.dry_run:
            arm_reports[arm_name] = _extract_arm_metrics(report_out, pred_dir / "ns_infer_flags.json")

    if args.dry_run:
        print("[exp-a13] DRY-RUN COMPLETE (0 GPU calls made).", flush=True)
        return 0

    gate = evaluate_kill_gate(arm_reports["scale_1.0x"], arm_reports["scale_1.5x"], cfg["kill_gate"])
    verdict_payload = {
        "experiment_id": cfg["experiment_id"],
        "baseline_commit": cfg["baseline_commit"],
        "checkpoint": str(ckpt),
        "slice": {
            "total_pages": slice_stats["total_pages"],
            "counts_by_domain": slice_stats["counts_by_domain"],
            "full_text_slice": bool(args.full_text_slice),
        },
        "arms": arm_reports,
        "timings_s": timings_s,
        "kill_gate": gate,
    }
    verdict_path = out_dir / "phase0_verdict.json"
    _atomic_write_json(verdict_path, verdict_payload)

    print("\n=== EXP-A13 PHASE-0 ACUITY GATE SUMMARY ===", flush=True)
    for arm_name in ("scale_1.0x", "scale_1.5x"):
        m = arm_reports[arm_name]
        print(
            f"  {arm_name:<10s}: NS={m['ns_score']:6.2f}  HWM={m['hwm_q']:6.2f} "
            f"(CFR={m['cfr_hwm'] * 100:4.1f}%)  S_expr_text={m['s_expr_text']:.4f}  "
            f"S_expr_text_ne={m['s_expr_text_nonempty']}",
            flush=True,
        )
    d = gate["deltas"]
    print(
        f"  DELTAS (1.5x - 1.0x): dS_expr_text={d['delta_s_expr_text']:+.4f}  "
        f"dHWM={d['delta_hwm_q']:+.2f}  dCFR_HWM={d['delta_cfr_hwm'] * 100:+.1f} pp",
        flush=True,
    )
    print(f"  VERDICT: {gate['verdict']}", flush=True)
    print(f"  ACTION:  {gate['recommendation']}", flush=True)
    print(f"  SAVED:   {verdict_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Aggregate-only sealed evaluator for NorthStar-Vault-60.

STANDING GOVERNANCE RULE:
  In default sealed mode, this script prints and writes ONLY aggregate scalars:
    - NS_vault
    - HWM_vault
    - CFR_HWM_vault
    - NC_pass_rate
    - ALS_vault
    - CDR_RWP_vault
    - NS_raw & delta_heur (NS_guarded - NS_raw) when raw-decode results are supplied

  It REFUSES to dump per-page IDs, per-page scores, per-page JSONs, or PNG paths
  unless `--break-glass-audit` is explicitly passed together with
  `--break-glass-reason "<reason>"`, in which case an append-only audit record
  is written to `<audit-log>` before any per-page output is emitted.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import socket
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

DEFAULT_VAULT_MANIFEST = Path(r"D:\tmp\northstar-vault-60\manifest.json")
DEFAULT_AUDIT_LOG = Path(r"D:\tmp\northstar-vault-60\break_glass_audit.jsonl")
DEFAULT_RUNNER = Path(__file__).resolve().parent / "eval_northstar_runner.py"

FORBIDDEN_SEALED_KEYS = frozenset({
    "pages",
    "per_page",
    "page_results",
    "page_id",
    "image_path",
    "gt_musicxml",
    "pred_path",
    "failures",
    "negative_control_details",
})


def _git_head_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[2]),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _mean(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return round(sum(vals) / float(len(vals)), 4)


def _extract_domain_metrics(report: Mapping[str, Any]) -> Dict[str, Any]:
    """Compute Vault-60 aggregate scalars from a canonical NorthStar report dict."""
    # Support both canonical omr_northstar report layout and per-page list fallback.
    comp = report.get("composite") or report.get("headline") or {}
    domains = report.get("domains") or report.get("by_domain") or {}
    neg = report.get("negative_controls") or {}
    pages = report.get("pages") or report.get("per_page") or []

    ns_score = comp.get("ns_score")
    if ns_score is None:
        ns_score = comp.get("NS_nc", comp.get("NS"))

    def _dom_q(name: str) -> Optional[float]:
        d = domains.get(name)
        if isinstance(d, Mapping):
            for k in ("mean_q", "Q", "q_score", "score"):
                if d.get(k) is not None:
                    return round(float(d[k]), 4)
        vals = [
            float(p["q_score"])
            for p in pages
            if isinstance(p, Mapping)
            and not p.get("is_negative_control")
            and str(p.get("domain") or "").upper() == name
            and p.get("q_score") is not None
        ]
        return _mean(vals)

    def _dom_cfr(name: str) -> Optional[float]:
        d = domains.get(name)
        if isinstance(d, Mapping):
            for k in ("cfr", "CFR", "cfr_rate"):
                if d.get(k) is not None:
                    return round(float(d[k]), 4)
        rows = [
            p
            for p in pages
            if isinstance(p, Mapping)
            and not p.get("is_negative_control")
            and str(p.get("domain") or "").upper() == name
        ]
        if not rows:
            return None
        cfr_hits = sum(
            1
            for p in rows
            if bool(p.get("is_cfr")) or (p.get("q_score") is not None and float(p["q_score"]) < 0.25)
        )
        return round(cfr_hits / float(len(rows)), 4)

    hwm_q = _dom_q("HWM")
    cfr_hwm = _dom_cfr("HWM")
    als_q = _dom_q("ALS")

    # CDR + RWP combined aggregate
    cdr_rwp_vals: List[float] = []
    for p in pages:
        if (
            isinstance(p, Mapping)
            and not p.get("is_negative_control")
            and str(p.get("domain") or "").upper() in ("CDR", "RWP")
            and p.get("q_score") is not None
        ):
            cdr_rwp_vals.append(float(p["q_score"]))
    if cdr_rwp_vals:
        cdr_rwp_q: Optional[float] = _mean(cdr_rwp_vals)
    else:
        c_q = _dom_q("CDR")
        r_q = _dom_q("RWP")
        present = [x for x in (c_q, r_q) if x is not None]
        cdr_rwp_q = _mean(present)

    # NC pass rate (1.0 - NMHR)
    nc_pass_rate: Optional[float] = None
    if isinstance(neg, Mapping):
        if neg.get("pass_rate") is not None:
            nc_pass_rate = round(float(neg["pass_rate"]), 4)
        elif neg.get("nmhr") is not None:
            nc_pass_rate = round(1.0 - float(neg["nmhr"]), 4)
        elif neg.get("n_total"):
            n_tot = int(neg["n_total"])
            n_pass = int(neg.get("n_passed", n_tot - int(neg.get("n_failed", 0))))
            nc_pass_rate = round(n_pass / float(max(1, n_tot)), 4)
    if nc_pass_rate is None:
        nc_rows = [
            p
            for p in pages
            if isinstance(p, Mapping) and (p.get("is_negative_control") or str(p.get("domain") or "").upper() == "NC")
        ]
        if nc_rows:
            n_pass = sum(
                1
                for p in nc_rows
                if bool(p.get("nc_passed", p.get("passed", int(p.get("n_pred_notes", 0)) == 0)))
            )
            nc_pass_rate = round(n_pass / float(len(nc_rows)), 4)

    # Fallback NS_vault if composite was not pre-populated
    if ns_score is None:
        parts = [x for x in (hwm_q, als_q, cdr_rwp_q) if x is not None]
        if parts:
            base = sum(parts) / float(len(parts))
            # Scale to 0..100 if components are in 0..1
            ns_score = round(base * (100.0 if max(parts) <= 1.0 else 1.0), 4)
    else:
        ns_score = round(float(ns_score), 4)

    return {
        "NS_vault": ns_score,
        "HWM_vault": hwm_q,
        "CFR_HWM_vault": cfr_hwm,
        "NC_pass_rate": nc_pass_rate,
        "ALS_vault": als_q,
        "CDR_RWP_vault": cdr_rwp_q,
    }


def extract_aggregate_only(
    guarded_report: Mapping[str, Any],
    raw_report: Optional[Mapping[str, Any]] = None,
    system_name: str = "uni-omr",
) -> Dict[str, Any]:
    """Build strictly aggregate-only Vault-60 summary with zero per-page fields."""
    g = _extract_domain_metrics(guarded_report)
    out: Dict[str, Any] = {
        "benchmark": "NorthStar-Vault-60",
        "mode": "sealed_aggregate_only",
        "system_name": system_name,
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "NS_vault": g["NS_vault"],
        "HWM_vault": g["HWM_vault"],
        "CFR_HWM_vault": g["CFR_HWM_vault"],
        "NC_pass_rate": g["NC_pass_rate"],
        "ALS_vault": g["ALS_vault"],
        "CDR_RWP_vault": g["CDR_RWP_vault"],
    }

    if raw_report is not None:
        r = _extract_domain_metrics(raw_report)
        out["NS_raw"] = r["NS_vault"]
        out["HWM_raw"] = r["HWM_vault"]
        if g["NS_vault"] is not None and r["NS_vault"] is not None:
            out["delta_heur"] = round(float(g["NS_vault"]) - float(r["NS_vault"]), 4)
        else:
            out["delta_heur"] = None
        if g["HWM_vault"] is not None and r["HWM_vault"] is not None:
            out["delta_heur_HWM"] = round(float(g["HWM_vault"]) - float(r["HWM_vault"]), 4)
        else:
            out["delta_heur_HWM"] = None

    # Defensive assertion: never emit any forbidden per-page key in sealed mode.
    for bad in FORBIDDEN_SEALED_KEYS:
        assert bad not in out, f"Forbidden sealed key leaked: {bad}"
    return out


def append_break_glass_audit(
    audit_log_path: Path,
    *,
    manifest: str,
    system_name: str,
    reason: str,
) -> Dict[str, Any]:
    """Append an immutable JSONL audit record whenever `--break-glass-audit` is used."""
    record = {
        "event": "VAULT60_BREAK_GLASS_AUDIT",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "user": getpass.getuser(),
        "hostname": socket.gethostname(),
        "git_commit": _git_head_short(),
        "manifest": str(manifest),
        "system_name": str(system_name),
        "reason": str(reason).strip(),
    }
    audit_log_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def _run_northstar_runner_to_dict(
    manifest_path: Path,
    pred_dir: Path,
    system_name: str,
) -> Dict[str, Any]:
    """Invoke eval_northstar_runner.py into an ephemeral temp file and load its JSON."""
    with tempfile.TemporaryDirectory(prefix="vault60_eval_") as td:
        tmp_out = Path(td) / "report.json"
        cmd = [
            sys.executable,
            str(DEFAULT_RUNNER),
            "--manifest",
            str(manifest_path),
            "--pred-dir",
            str(pred_dir),
            "--system-name",
            system_name,
            "--out",
            str(tmp_out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"eval_northstar_runner.py failed (rc={proc.returncode}): {proc.stderr[-500:]}"
            )
        return json.loads(tmp_out.read_text(encoding="utf-8"))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Aggregate-only blind evaluator for sealed NorthStar-Vault-60."
    )
    ap.add_argument("--manifest", type=Path, default=DEFAULT_VAULT_MANIFEST)
    ap.add_argument("--system-name", type=str, default="uni-omr")
    ap.add_argument("--report-json", type=Path, default=None, help="Pre-computed guarded NorthStar report JSON.")
    ap.add_argument("--raw-report-json", type=Path, default=None, help="Optional pre-computed --raw-decode report JSON.")
    ap.add_argument("--pred-dir", type=Path, default=None, help="Guarded prediction MusicXML directory.")
    ap.add_argument("--raw-pred-dir", type=Path, default=None, help="Optional --raw-decode prediction MusicXML directory.")
    ap.add_argument("--out", type=Path, default=None, help="Optional aggregate-only JSON output path.")
    ap.add_argument(
        "--dump-per-page",
        type=Path,
        default=None,
        help="REFUSED unless --break-glass-audit + --break-glass-reason are both provided.",
    )
    ap.add_argument(
        "--break-glass-audit",
        action="store_true",
        default=False,
        help="Break-glass override to allow per-page dump (logged to append-only audit JSONL).",
    )
    ap.add_argument(
        "--break-glass-reason",
        type=str,
        default="",
        help="Mandatory justification string when --break-glass-audit is passed.",
    )
    ap.add_argument(
        "--audit-log",
        type=Path,
        default=DEFAULT_AUDIT_LOG,
        help="Append-only JSONL audit log for --break-glass-audit invocations.",
    )
    args = ap.parse_args(argv)

    # Enforce sealed governance BEFORE doing any work.
    if args.dump_per_page is not None and not args.break_glass_audit:
        print(
            "[REFUSED] NorthStar-Vault-60 is SEALED: per-page IDs/JSON/PNG dumps are forbidden. "
            "Pass --break-glass-audit --break-glass-reason '<justification>' only for an authorized audit.",
            file=sys.stderr,
        )
        return 2

    if args.break_glass_audit and len(args.break_glass_reason.strip()) < 8:
        print(
            "[REFUSED] --break-glass-audit requires --break-glass-reason with at least 8 characters.",
            file=sys.stderr,
        )
        return 2

    if args.report_json is not None:
        guarded_report = json.loads(args.report_json.read_text(encoding="utf-8"))
    elif args.pred_dir is not None:
        guarded_report = _run_northstar_runner_to_dict(args.manifest, args.pred_dir, args.system_name)
    else:
        print("[ERROR] Provide either --report-json or --pred-dir.", file=sys.stderr)
        return 1

    raw_report: Optional[Dict[str, Any]] = None
    if args.raw_report_json is not None:
        raw_report = json.loads(args.raw_report_json.read_text(encoding="utf-8"))
    elif args.raw_pred_dir is not None:
        raw_report = _run_northstar_runner_to_dict(
            args.manifest, args.raw_pred_dir, f"{args.system_name}-raw"
        )

    agg = extract_aggregate_only(guarded_report, raw_report=raw_report, system_name=args.system_name)

    if args.break_glass_audit:
        audit_rec = append_break_glass_audit(
            args.audit_log,
            manifest=str(args.manifest),
            system_name=args.system_name,
            reason=args.break_glass_reason,
        )
        agg["break_glass_audit_logged"] = audit_rec["timestamp_utc"]
        if args.dump_per_page is not None:
            args.dump_per_page.parent.mkdir(parents=True, exist_ok=True)
            args.dump_per_page.write_text(
                json.dumps(
                    {
                        "audit_record": audit_rec,
                        "aggregate": agg,
                        "guarded_report": guarded_report,
                        "raw_report": raw_report,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(json.dumps(agg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, args.out)

    # Print ONLY aggregate scalars to stdout (never per-page details).
    print(json.dumps(agg, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

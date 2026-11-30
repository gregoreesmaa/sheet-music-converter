#!/usr/bin/env python3
"""Explicit stop/iterate tripwires for Iter 16 runs (pure logic; no GPU, no network).

Two evidence sources:
  * ``eval_uni_suite31.py`` report JSON (``summary[bucket][metric]``, strict Note F1 on suite31_hw);
  * trainer ``train_log.json`` eval records (``strip_val`` / ``hw_strip_val`` / ``fullpage_val`` /
    ``fullpage_hw_val`` each ``{ser, token_f1}``) + loss rows (divergence signature).

Verdicts: ``PASS`` (continue) / ``WARN`` (continue, log) / ``STOP`` (halt the run, iterate).
Rationale (Iter 15 lesson): 64k steps bought ~+0.02 HW over 16k-44k, so we decide at 8k/16k.

CLI: python iter_gates.py --step 8000 --report <suite31.json> [--train-log <train_log.json>] [--gates iter16a]
Exit codes: 0 PASS/WARN, 3 STOP.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

# Iter 15 64k baseline on suite31_hw (EMA, Strict Note F1): printed 0.9398, HW clean 0.2092,
# HW LCS 0.290, TokF1-LCS gap 0.468, all45 0.7125.  Iter 14 @16k: HW 0.265.


@dataclass(frozen=True)
class Check:
    metric: str  # "bucket.key" | "bucket.a-bucket.b" derived | "train.<name>"
    op: str  # ">=" | "<=" | "between"
    value: Any
    severity: str  # "STOP" | "WARN"
    note: str = ""


def _gates_iter16a() -> Dict[int, List[Check]]:
    return {
        8000: [
            Check("printed_clean.decode_ok_rate", ">=", 0.99, "STOP", "decode health"),
            Check("printed_clean.note_f1_mean", ">=", 0.92, "STOP", "printed must not regress (Iter15 0.940)"),
            Check("hw_clean.note_f1_mean", ">=", 0.20, "STOP", "HW must not fall below Iter15 64k (0.209)"),
            Check("hw_clean.tok_lcs_mean", ">=", 0.30, "WARN", "ordering signal should start moving (0.290)"),
            Check("hw_clean.note_hr_ratio_mean", "between", (0.70, 1.30), "WARN", "truncation / hallucination"),
            Check("train.no_divergence", ">=", 1.0, "STOP", "loss sign / NaN tripwire"),
            Check("train.fullpage_hw_val_ser_improving", ">=", 1.0, "WARN", "val SER not worse than first eval"),
        ],
        16000: [
            Check("printed_clean.note_f1_mean", ">=", 0.935, "STOP", "printed ceiling held"),
            Check("hw_clean.note_f1_mean", ">=", 0.26, "STOP", "must reach Iter14@16k HW level (0.265)"),
            Check("hw_clean.tok_lcs_mean", ">=", 0.38, "STOP", "ordering collapse must close (0.29 -> >=0.38)"),
            Check("hw_clean.tok_f1_mean-hw_clean.tok_lcs_mean", "<=", 0.40, "WARN", "TokF1-LCS gap (Iter15 0.468)"),
            Check("all45_clean.note_f1_mean", ">=", 0.74, "WARN", "all45 vs Iter15 64k 0.7125"),
            Check("hw_photo.note_f1_mean", ">=", 0.24, "WARN", "photo HW (Iter15 0.224)"),
            Check("train.no_divergence", ">=", 1.0, "STOP", "loss sign / NaN tripwire"),
        ],
        24000: [
            Check("printed_clean.note_f1_mean", ">=", 0.94, "WARN", "printed"),
            Check("hw_clean.note_f1_mean", ">=", 0.32, "STOP", "HW below 0.32 at end => recipe, not steps, is the limit"),
            Check("all45_clean.note_f1_mean", ">=", 0.78, "WARN", "all45"),
            Check("train.no_divergence", ">=", 1.0, "STOP", "loss sign / NaN tripwire"),
        ],
    }


GATES: Dict[str, Dict[int, List[Check]]] = {"iter16a": _gates_iter16a(), "iter16b": _gates_iter16a()}


# --------------------------------------------------------------------------------------
# Metric extraction
# --------------------------------------------------------------------------------------
def _bucket_metric(summary: Mapping[str, Any], expr: str) -> Optional[float]:
    parts = _split_derived(expr)
    vals: List[float] = []
    for p in parts:
        b, _, k = p.partition(".")
        v = (summary.get(b) or {}).get(k)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        vals.append(float(v))
    return vals[0] - vals[1] if len(vals) == 2 else vals[0]


def _split_derived(expr: str) -> List[str]:
    # "hw_clean.tok_f1_mean-hw_clean.tok_lcs_mean" -> two terms (bucket names never contain '-').
    if expr.count(".") == 2 and "-" in expr:
        a, b = expr.split("-", 1)
        return [a, b]
    return [expr]


def extract_val_records(train_log: Any) -> List[Dict[str, Any]]:
    """Collect trainer eval records (dicts with a ``*_val`` sub-dict) from an arbitrary train_log tree."""
    out: List[Dict[str, Any]] = []

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            if any(k in x for k in ("strip_val", "hw_strip_val", "fullpage_val", "fullpage_hw_val")):
                out.append(x)
            else:
                for v in x.values():
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(train_log)
    return out


def loss_rows(train_log: Any) -> List[float]:
    """Best-effort per-step training losses from a train_log tree (``loss`` / ``total_loss`` keys)."""
    vals: List[float] = []

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            for key in ("loss", "total_loss"):
                v = x.get(key)
                if isinstance(v, (int, float)):
                    vals.append(float(v))
                    break
            for k, v in x.items():
                if isinstance(v, (dict, list)):
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(train_log)
    return vals


def train_tripwires(train_log: Any) -> Dict[str, Optional[float]]:
    """Return 1.0/0.0 flags (None when no data): divergence + val-SER-improving."""
    res: Dict[str, Optional[float]] = {"no_divergence": None, "fullpage_hw_val_ser_improving": None}
    if train_log is None:
        return res
    losses = loss_rows(train_log)
    if losses:
        # Iter 15 cold run diverged to loss -3.8..-9.4 (negative total loss is impossible for CE) / NaN.
        bad = any((not math.isfinite(v)) or v < -1.0 for v in losses)
        res["no_divergence"] = 0.0 if bad else 1.0
    recs = [r for r in extract_val_records(train_log) if r.get("fullpage_hw_val_ser") is not None]
    if len(recs) >= 2:
        first, last = float(recs[0]["fullpage_hw_val_ser"]), float(recs[-1]["fullpage_hw_val_ser"])
        res["fullpage_hw_val_ser_improving"] = 1.0 if last <= first + 1e-9 else 0.0
    return res


def _cmp(op: str, got: float, want: Any) -> bool:
    if op == ">=":
        return got >= float(want)
    if op == "<=":
        return got <= float(want)
    if op == "between":
        return float(want[0]) <= got <= float(want[1])
    raise ValueError(op)


def evaluate(
    step: int,
    report: Optional[Mapping[str, Any]],
    train_log: Any = None,
    gates: str = "iter16a",
) -> Dict[str, Any]:
    """Evaluate the gate set for ``step`` (nearest defined gate step <= step). Missing data => skipped."""
    table = GATES[gates]
    eligible = [s for s in sorted(table) if s <= int(step)]
    if not eligible:
        return {"step": int(step), "gate_step": None, "verdict": "PASS", "checks": [], "note": "no gate yet"}
    gate_step = eligible[-1]
    summary = (report or {}).get("summary", report or {})
    tw = train_tripwires(train_log)
    checks: List[Dict[str, Any]] = []
    verdict = "PASS"
    for c in table[gate_step]:
        if c.metric.startswith("train."):
            got = tw.get(c.metric.split(".", 1)[1])
        else:
            got = _bucket_metric(summary, c.metric)
        if got is None:
            checks.append({"metric": c.metric, "status": "SKIP", "want": f"{c.op} {c.value}", "note": c.note})
            continue
        ok = _cmp(c.op, got, c.value)
        status = "OK" if ok else c.severity
        checks.append({"metric": c.metric, "got": round(got, 4), "want": f"{c.op} {c.value}",
                       "status": status, "note": c.note})
        if not ok:
            if c.severity == "STOP":
                verdict = "STOP"
            elif verdict != "STOP":
                verdict = "WARN"
    return {"step": int(step), "gate_step": gate_step, "verdict": verdict, "checks": checks}


def format_result(res: Mapping[str, Any]) -> str:
    lines = [f"[gates] step={res['step']} gate@{res.get('gate_step')} => {res['verdict']}"]
    for c in res["checks"]:
        got = c.get("got", "-")
        lines.append(f"  {c['status']:<4} {c['metric']:<48} got={got} want {c['want']}  {c.get('note', '')}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--report", type=Path, help="suite31 eval JSON")
    ap.add_argument("--train-log", type=Path)
    ap.add_argument("--gates", default="iter16a", choices=sorted(GATES))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rep = json.loads(a.report.read_text(encoding="utf-8")) if a.report else None
    tl = json.loads(a.train_log.read_text(encoding="utf-8")) if a.train_log else None
    res = evaluate(a.step, rep, tl, a.gates)
    print(json.dumps(res, indent=2) if a.json else format_result(res))
    return 3 if res["verdict"] == "STOP" else 0


if __name__ == "__main__":
    raise SystemExit(main())

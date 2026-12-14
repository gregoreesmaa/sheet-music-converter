"""CPU dry-run inventory & VARIANCE.md v5 era-floor calculator for iter32 (`v5_r2`).

Scans the current flagship manifest (`D:/tmp/uni_fullpage_v3_140m_v5.jsonl`) plus all newly mined
on-disk sources:
  - `D:/tmp/gold_rescue_2026_12_14/` (+111 GOLD rescue pages)
  - `D:/tmp/mined_2026_12_14/mined_manifest.jsonl` (+1,084+ non-HW/Orchestra pages)
  - `D:/tmp/mega_corpus_200gb/unlabeled_hw/high_roi_2026_12_14/` (+343+ unlabeled PD HW pages)
  - `D:/tmp/hw_pseudo_d21_filtered_2026_12_14/` (optional filtered 20c-21c pseudo rows, if present)

Uses the exact canonical `audit_hw_variance.py` domain/era classifiers and `VARIANCE.md v5`
real-HW era gates (`20c_21c >= 35.0%`, `19c >= 20.0%`, `<=18c <= 45.0%`, `unknown <= 5.0%`)
to compute how many `20c_21c` pseudo rows are required to absorb all `+111` GOLD rescue pages
cleanly with `EXIT 0`, and writes `D:/tmp/v5_r2_staging_report.json`.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from audit_hw_variance import (  # noqa: E402
    ERA_UNKNOWN_CAP,
    REAL_HW_DOMAINS,
    REAL_HW_ERA_18C_CAP,
    REAL_HW_ERA_19C_FLOOR,
    REAL_HW_ERA_20C_21C_FLOOR,
    extract_composer,
    infer_domain,
    infer_era,
)

ERA_BUCKETS: Tuple[str, ...] = ("<=18c", "19c", "20c_21c", "unknown")


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def _classify_row_era(row: Dict[str, Any]) -> str:
    comp_key, comp_raw = extract_composer(row)
    era = infer_era(row, comp_key, comp_raw)
    if era not in ERA_BUCKETS:
        return "unknown"
    return era


def _is_real_hw_domain(row: Dict[str, Any]) -> bool:
    dom = infer_domain(row)
    if dom in REAL_HW_DOMAINS:
        return True
    raw_dom = str(row.get("domain") or "").strip().lower().replace("-", "_")
    return raw_dom in {"real_hw", "real_hw_gold", "real_hw_pseudo", "real_hw_stitched"}


def scan_base_manifest(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "present": False, "n_rows": 0}
    domain_counts: collections.Counter[str] = collections.Counter()
    real_hw_era: collections.Counter[str] = collections.Counter()
    synth_hw_era: collections.Counter[str] = collections.Counter()
    n_rows = 0
    for row in _iter_jsonl(path):
        n_rows += 1
        dom = infer_domain(row)
        domain_counts[dom] += 1
        if dom in REAL_HW_DOMAINS:
            real_hw_era[_classify_row_era(row)] += 1
        elif dom in ("hw_sim", "synth_hw"):
            synth_hw_era[_classify_row_era(row)] += 1
    return {
        "path": str(path),
        "present": True,
        "n_rows": n_rows,
        "domain_counts": dict(sorted(domain_counts.items())),
        "real_hw_total": int(sum(real_hw_era.values())),
        "real_hw_era_counts": {k: int(real_hw_era.get(k, 0)) for k in ERA_BUCKETS},
        "synth_hw_total": int(sum(synth_hw_era.values())),
        "synth_hw_era_counts": {k: int(synth_hw_era.get(k, 0)) for k in ERA_BUCKETS},
    }


def discover_gold_rescue_manifests(gold_dir: Path) -> List[Path]:
    """Find promoted GOLD manifests under gold_rescue dir (excluding queues/state/diagnostics)."""
    if not gold_dir.is_dir():
        return []
    found: List[Path] = []
    for p in sorted(gold_dir.rglob("*.jsonl")):
        rel_parts = [part.lower() for part in p.relative_to(gold_dir).parts]
        if "queues" in rel_parts:
            continue
        name = p.name.lower()
        if name in ("state.jsonl", "diagnostics.jsonl"):
            continue
        if name == "manifest.jsonl" or name.startswith("gold_pages_"):
            found.append(p)
    return found


def scan_gold_rescue_dir(gold_dir: Path) -> Dict[str, Any]:
    if not gold_dir.is_dir():
        return {"path": str(gold_dir), "present": False, "n_rows": 0}
    manifests = discover_gold_rescue_manifests(gold_dir)
    era_counts: collections.Counter[str] = collections.Counter()
    archive_counts: collections.Counter[str] = collections.Counter()
    bekern_ver_counts: collections.Counter[str] = collections.Counter()
    per_manifest: List[Dict[str, Any]] = []
    n_total = 0
    n_local_img_exists = 0
    for mp in manifests:
        m_era: collections.Counter[str] = collections.Counter()
        m_rows = 0
        for row in _iter_jsonl(mp):
            m_rows += 1
            n_total += 1
            era = _classify_row_era(row)
            era_counts[era] += 1
            m_era[era] += 1
            arch = str(row.get("source_archive") or row.get("source") or mp.parent.name)
            archive_counts[arch] += 1
            bv = str(row.get("bekern_version") or "unspecified")
            bekern_ver_counts[bv] += 1
            img = str(row.get("image") or "")
            if img and Path(img).is_file():
                n_local_img_exists += 1
        per_manifest.append(
            {
                "manifest": str(mp),
                "n_rows": m_rows,
                "era_counts": {k: int(m_era.get(k, 0)) for k in ERA_BUCKETS},
            }
        )
    return {
        "path": str(gold_dir),
        "present": True,
        "n_manifests_scanned": len(manifests),
        "n_rows": n_total,
        "n_local_image_paths_existing": n_local_img_exists,
        "era_counts": {k: int(era_counts.get(k, 0)) for k in ERA_BUCKETS},
        "archive_counts": dict(sorted(archive_counts.items())),
        "bekern_version_counts": dict(sorted(bekern_ver_counts.items())),
        "per_manifest": per_manifest,
    }


def scan_mined_manifest(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "present": False, "n_rows": 0}
    domain_counts: collections.Counter[str] = collections.Counter()
    source_counts: collections.Counter[str] = collections.Counter()
    era_counts: collections.Counter[str] = collections.Counter()
    tier_counts: collections.Counter[str] = collections.Counter()
    real_hw_era: collections.Counter[str] = collections.Counter()
    n_rows = 0
    for row in _iter_jsonl(path):
        n_rows += 1
        dom = infer_domain(row)
        domain_counts[dom] += 1
        source_counts[str(row.get("source") or row.get("source_archive") or "unknown")] += 1
        era = _classify_row_era(row)
        era_counts[era] += 1
        tier_counts[str(row.get("tier") or "unspecified")] += 1
        if _is_real_hw_domain(row):
            real_hw_era[era] += 1
    return {
        "path": str(path),
        "present": True,
        "n_rows": n_rows,
        "domain_counts": dict(sorted(domain_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "era_counts": {k: int(era_counts.get(k, 0)) for k in ERA_BUCKETS},
        "tier_counts": dict(sorted(tier_counts.items())),
        "real_hw_total": int(sum(real_hw_era.values())),
        "real_hw_era_counts": {k: int(real_hw_era.get(k, 0)) for k in ERA_BUCKETS},
    }


def scan_unlabeled_hw_dir(hw_dir: Path) -> Dict[str, Any]:
    manifest = hw_dir / "manifest.jsonl" if hw_dir.is_dir() else hw_dir
    if not manifest.is_file():
        return {"path": str(hw_dir), "present": False, "n_rows": 0}
    era_counts: collections.Counter[str] = collections.Counter()
    archive_counts: collections.Counter[str] = collections.Counter()
    n_rows = 0
    for row in _iter_jsonl(manifest):
        n_rows += 1
        era = _classify_row_era(row)
        era_counts[era] += 1
        archive_counts[str(row.get("archive") or row.get("source_archive") or "unknown")] += 1
    return {
        "path": str(hw_dir),
        "manifest": str(manifest),
        "present": True,
        "n_rows": n_rows,
        "era_counts": {k: int(era_counts.get(k, 0)) for k in ERA_BUCKETS},
        "archive_counts": dict(sorted(archive_counts.items())),
    }


def scan_optional_pseudo_dir(pseudo_path: Path) -> Dict[str, Any]:
    if not pseudo_path.exists():
        return {"path": str(pseudo_path), "present": False, "n_rows": 0}
    files: List[Path] = []
    if pseudo_path.is_file() and pseudo_path.suffix.lower() == ".jsonl":
        files = [pseudo_path]
    elif pseudo_path.is_dir():
        # Prefer top-level filtered manifest(s) (e.g. d21_consensus_manifest.jsonl) so raw teacher preds aren't counted
        top_manifests = sorted(
            p for p in pseudo_path.glob("*.jsonl")
            if p.name.lower() not in ("state.jsonl", "diagnostics.jsonl")
        )
        if top_manifests:
            files = top_manifests
        else:
            files = sorted(
                p for p in pseudo_path.rglob("*.jsonl")
                if p.name.lower() not in ("state.jsonl", "diagnostics.jsonl")
                and "preds" not in [part.lower() for part in p.relative_to(pseudo_path).parts]
                and ".cache" not in [part.lower() for part in p.relative_to(pseudo_path).parts]
            )
    era_counts: collections.Counter[str] = collections.Counter()
    n_rows = 0
    for fp in files:
        for row in _iter_jsonl(fp):
            n_rows += 1
            era_counts[_classify_row_era(row)] += 1
    return {
        "path": str(pseudo_path),
        "present": True,
        "files_scanned": [str(f) for f in files],
        "n_files": len(files),
        "n_rows": n_rows,
        "era_counts": {k: int(era_counts.get(k, 0)) for k in ERA_BUCKETS},
    }


def compute_real_hw_era_gate_math(era_counts: Dict[str, int]) -> Dict[str, Any]:
    """Compute exact VARIANCE.md v5 real-HW era metrics and minimum 20c_21c pseudo rows for EXIT 0.

    Gates (from `audit_hw_variance.py`):
      - `unknown / total <= 0.05`
      - `<=18c / known <= 0.45`
      - `19c / known >= 0.20`
      - `20c_21c / known >= 0.35`
    """
    c18 = int(era_counts.get("<=18c", 0))
    c19 = int(era_counts.get("19c", 0))
    c20 = int(era_counts.get("20c_21c", 0))
    cunk = int(era_counts.get("unknown", 0))
    known = c18 + c19 + c20
    total = known + cunk

    s18 = (c18 / known) if known > 0 else 0.0
    s19 = (c19 / known) if known > 0 else 0.0
    s20 = (c20 / known) if known > 0 else 0.0
    sunk = (cunk / total) if total > 0 else 0.0

    failures: List[str] = []
    if total > 0 and sunk > ERA_UNKNOWN_CAP:
        failures.append(f"unknown={sunk*100:.2f}% > 5.0%")
    if known > 0:
        if s18 > REAL_HW_ERA_18C_CAP:
            failures.append(f"<=18c={s18*100:.2f}% > 45.0%")
        if s19 < REAL_HW_ERA_19C_FLOOR:
            failures.append(f"19c={s19*100:.2f}% < 20.0%")
        if s20 < REAL_HW_ERA_20C_21C_FLOOR:
            failures.append(f"20c_21c={s20*100:.2f}% < 35.0%")

    # Minimum pure `20c_21c` pseudo rows x >= 0 to satisfy each lower-bounded inequality:
    # 1) (c20 + x) / (known + x) >= 0.35  =>  x >= (0.35 * known - c20) / 0.65
    x_for_20c = max(0, int(math.ceil((REAL_HW_ERA_20C_21C_FLOOR * known - c20) / (1.0 - REAL_HW_ERA_20C_21C_FLOOR) - 1e-12)))
    # 2) c18 / (known + x) <= 0.45        =>  x >= (c18 / 0.45) - known
    x_for_18c = max(0, int(math.ceil((c18 / REAL_HW_ERA_18C_CAP) - known - 1e-12)))
    # 3) cunk / (total + x) <= 0.05       =>  x >= (cunk / 0.05) - total
    x_for_unk = max(0, int(math.ceil((cunk / ERA_UNKNOWN_CAP) - total - 1e-12)))

    min_20c_needed = max(x_for_20c, x_for_18c, x_for_unk)

    # Check whether adding min_20c_needed alone keeps `19c >= 20.0%`:
    # c19 / (known + x) >= 0.20  =>  x <= 5 * c19 - known
    max_extra_before_19c_breach = int(math.floor((c19 / REAL_HW_ERA_19C_FLOOR) - known + 1e-12))

    extra_19c_needed = 0
    if known + min_20c_needed > 0 and (c19 / (known + min_20c_needed)) < REAL_HW_ERA_19C_FLOOR:
        # Jointly solve minimal (x20, x19) with:
        #   (c19 + x19) / (known + x20 + x19) >= 0.20
        #   (c20 + x20) / (known + x20 + x19) >= 0.35
        #   c18 / (known + x20 + x19) <= 0.45
        #   cunk / (total + x20 + x19) <= 0.05
        # Start from min_20c_needed and iterate minimally until all 4 inequalities hold.
        x20 = min_20c_needed
        x19 = 0
        for _ in range(100000):
            k_new = known + x20 + x19
            t_new = total + x20 + x19
            ok_18 = (c18 / k_new) <= REAL_HW_ERA_18C_CAP
            ok_19 = ((c19 + x19) / k_new) >= REAL_HW_ERA_19C_FLOOR
            ok_20 = ((c20 + x20) / k_new) >= REAL_HW_ERA_20C_21C_FLOOR
            ok_unk = (cunk / t_new) <= ERA_UNKNOWN_CAP
            if ok_18 and ok_19 and ok_20 and ok_unk:
                break
            if not ok_19:
                x19 += 1
            elif not ok_20:
                x20 += 1
            else:
                x20 += 1
        min_20c_needed = x20
        extra_19c_needed = x19

    # Post-rebalance shares
    k_post = known + min_20c_needed + extra_19c_needed
    t_post = total + min_20c_needed + extra_19c_needed
    post_shares = {
        "<=18c_pct": round((c18 / k_post) * 100.0, 2) if k_post > 0 else 0.0,
        "19c_pct": round(((c19 + extra_19c_needed) / k_post) * 100.0, 2) if k_post > 0 else 0.0,
        "20c_21c_pct": round(((c20 + min_20c_needed) / k_post) * 100.0, 2) if k_post > 0 else 0.0,
        "unknown_pct": round((cunk / t_post) * 100.0, 2) if t_post > 0 else 0.0,
    }

    return {
        "counts": {"<=18c": c18, "19c": c19, "20c_21c": c20, "unknown": cunk},
        "known_total": known,
        "total": total,
        "shares_pct": {
            "<=18c_pct": round(s18 * 100.0, 2),
            "19c_pct": round(s19 * 100.0, 2),
            "20c_21c_pct": round(s20 * 100.0, 2),
            "unknown_pct": round(sunk * 100.0, 2),
        },
        "exit_0_pass": len(failures) == 0,
        "failures": failures,
        "rebalance_for_exit_0": {
            "min_20c_21c_pseudo_needed": int(min_20c_needed),
            "min_19c_pseudo_needed": int(extra_19c_needed),
            "breakdown": {
                "needed_for_20c_floor_35pct": int(x_for_20c),
                "needed_for_18c_cap_45pct": int(x_for_18c),
                "needed_for_unknown_cap_5pct": int(x_for_unk),
            },
            "max_pure_20c_before_19c_floor_breach": int(max_extra_before_19c_breach),
            "projected_post_total": int(t_post),
            "projected_post_shares_pct": post_shares,
        },
    }


def _add_era_counts(*dicts: Dict[str, int]) -> Dict[str, int]:
    out = {k: 0 for k in ERA_BUCKETS}
    for d in dicts:
        for k in ERA_BUCKETS:
            out[k] += int(d.get(k, 0))
    return out


def build_staging_report(
    *,
    base_manifest: Path,
    gold_rescue_dir: Path,
    mined_manifest: Path,
    unlabeled_hw_dir: Path,
    pseudo_d21_dir: Path,
) -> Dict[str, Any]:
    base_info = scan_base_manifest(base_manifest)
    gold_info = scan_gold_rescue_dir(gold_rescue_dir)
    mined_info = scan_mined_manifest(mined_manifest)
    unlabeled_info = scan_unlabeled_hw_dir(unlabeled_hw_dir)
    pseudo_d21_info = scan_optional_pseudo_dir(pseudo_d21_dir)

    base_real_era = base_info.get("real_hw_era_counts") or {k: 0 for k in ERA_BUCKETS}
    gold_era = gold_info.get("era_counts") or {k: 0 for k in ERA_BUCKETS}
    unlabeled_era = unlabeled_info.get("era_counts") or {k: 0 for k in ERA_BUCKETS}
    pseudo_d21_era = pseudo_d21_info.get("era_counts") or {k: 0 for k in ERA_BUCKETS}

    scenarios: Dict[str, Any] = {
        "base_v5_only": compute_real_hw_era_gate_math(base_real_era),
        "base_v5_plus_gold_rescue": compute_real_hw_era_gate_math(
            _add_era_counts(base_real_era, gold_era)
        ),
        "base_v5_plus_gold_plus_high_roi_unlabeled_if_pseudolabeled": compute_real_hw_era_gate_math(
            _add_era_counts(base_real_era, gold_era, unlabeled_era)
        ),
    }
    if pseudo_d21_info.get("present") and pseudo_d21_info.get("n_rows", 0) > 0:
        scenarios["base_v5_plus_gold_plus_pseudo_d21"] = compute_real_hw_era_gate_math(
            _add_era_counts(base_real_era, gold_era, pseudo_d21_era)
        )

    return {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "variance_standard": "VARIANCE.md v5 (real-HW: <=18c<=45%, 19c>=20%, 20c_21c>=35%, unknown<=5%)",
        "sources": {
            "base_v5_manifest": base_info,
            "gold_rescue_2026_12_14": gold_info,
            "mined_2026_12_14": mined_info,
            "unlabeled_hw_high_roi_2026_12_14": unlabeled_info,
            "hw_pseudo_d21_filtered_2026_12_14": pseudo_d21_info,
        },
        "real_hw_era_scenarios": scenarios,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CPU dry-run inventory & VARIANCE.md v5 era-floor calculator for iter32")
    ap.add_argument("--base-manifest", type=Path, default=Path(r"D:\tmp\uni_fullpage_v3_140m_v5.jsonl"))
    ap.add_argument("--gold-rescue-dir", type=Path, default=Path(r"D:\tmp\gold_rescue_2026_12_14"))
    ap.add_argument("--mined-manifest", type=Path, default=Path(r"D:\tmp\mined_2026_12_14\mined_manifest.jsonl"))
    ap.add_argument(
        "--unlabeled-hw-dir",
        type=Path,
        default=Path(r"D:\tmp\mega_corpus_200gb\unlabeled_hw\high_roi_2026_12_14"),
    )
    ap.add_argument(
        "--pseudo-d21-dir",
        type=Path,
        default=Path(r"D:\tmp\hw_pseudo_d21_filtered_2026_12_14"),
    )
    ap.add_argument("--out-report", type=Path, default=Path(r"D:\tmp\v5_r2_staging_report.json"))
    args = ap.parse_args(argv)

    report = build_staging_report(
        base_manifest=args.base_manifest,
        gold_rescue_dir=args.gold_rescue_dir,
        mined_manifest=args.mined_manifest,
        unlabeled_hw_dir=args.unlabeled_hw_dir,
        pseudo_d21_dir=args.pseudo_d21_dir,
    )
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Wrote staging report: {args.out_report}")
    print("\n=== Source Inventory ===")
    for k, v in report["sources"].items():
        print(f"  {k}: present={v.get('present')} n_rows={v.get('n_rows', 0)}")
    print("\n=== VARIANCE.md v5 Real-HW Era Math ===")
    for name, sc in report["real_hw_era_scenarios"].items():
        sh = sc["shares_pct"]
        rb = sc["rebalance_for_exit_0"]
        print(
            f"  [{name}] total={sc['total']} (known={sc['known_total']}) | "
            f"<=18c={sh['<=18c_pct']:.2f}% 19c={sh['19c_pct']:.2f}% "
            f"20c_21c={sh['20c_21c_pct']:.2f}% unk={sh['unknown_pct']:.2f}% | "
            f"EXIT0={sc['exit_0_pass']} | "
            f"need_20c={rb['min_20c_21c_pseudo_needed']} need_19c={rb['min_19c_pseudo_needed']} "
            f"(max_20c_before_19c_breach={rb['max_pure_20c_before_19c_floor_breach']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Reusable OMR-NorthStar local evaluation runner.

Evaluates ANY OMR system's directory of predicted MusicXML files (`.musicxml`,
`.xml`, or compressed `.mxl`) against an OMR-NorthStar manifest using the
official `omr_northstar` stdlib scorer:
  - `omr_northstar.cer.score_musicxml_pair` (2-stage hierarchical CER alignment)
  - `omr_northstar.scoring.build_report` (4-layer canonical `report.json`)
  - `omr_northstar.stress.score_negative_control` (Pillar 3B NMHR gate)
  - `omr_northstar.validate.validate_manifest` & `validate_report`

Zero GPU usage, zero external dependencies beyond Python 3.10+ stdlib.

Usage:
    # Oracle self-check (GT == Pred -> NS = 100.0):
    python tmp-train/mvd/eval_northstar_runner.py \\
        --manifest D:\\tmp\\northstar-eval-pack\\manifest.json \\
        --oracle --system-name oracle-gt \\
        --out D:\\tmp\\northstar-eval-pack\\oracle_report.json

    # Evaluate a system's predicted MusicXML directory:
    python tmp-train/mvd/eval_northstar_runner.py \\
        --manifest D:\\tmp\\northstar-eval-pack\\manifest.json \\
        --pred-dir D:\\tmp\\northstar-eval-runs\\my-system\\musicxml \\
        --system-name my-system \\
        --out D:\\tmp\\northstar-eval-runs\\my-system\\report.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import os
import pathlib
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from typing import Any, Mapping, Sequence

DEFAULT_NORTHSTAR_ROOT = pathlib.Path(r"C:\Users\grego\projects\omr-northstar")
DEFAULT_MANIFEST = pathlib.Path(r"D:\tmp\northstar-eval-pack-v0.3\manifest.json")

EMPTY_VALID_MUSICXML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<score-partwise version="3.1">\n'
    '  <part-list><score-part id="P1"><part-name>Empty</part-name></score-part></part-list>\n'
    '  <part id="P1"/>\n'
    "</score-partwise>\n"
)


def _import_northstar(northstar_root: pathlib.Path):
    root_str = str(northstar_root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from omr_northstar import cer, cli, scoring, stress, validate  # type: ignore[import-not-found]

    return cer, cli, scoring, stress, validate


def read_musicxml_file(path: pathlib.Path) -> str:
    """Read plain `.musicxml`/`.xml` or compressed `.mxl` ZIP MusicXML."""
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            # Prefer META-INF/container.xml rootfile declaration when present.
            if "META-INF/container.xml" in names:
                try:
                    c_root = ET.fromstring(zf.read("META-INF/container.xml"))
                    for elem in c_root.iter():
                        if elem.tag.rsplit("}", 1)[-1] == "rootfile":
                            full_path = elem.attrib.get("full-path")
                            if full_path and full_path in names:
                                return zf.read(full_path).decode("utf-8", errors="replace")
                except Exception:  # noqa: BLE001
                    pass
            for name in names:
                low = name.lower()
                if not low.startswith("meta-inf/") and (low.endswith(".musicxml") or low.endswith(".xml")):
                    return zf.read(name).decode("utf-8", errors="replace")
        raise ValueError(f"No MusicXML entry found inside {path}")
    return path.read_text(encoding="utf-8", errors="replace")


def find_prediction_file(pred_dir: pathlib.Path, page_id: str) -> pathlib.Path | None:
    """Locate predicted MusicXML for `page_id` in `pred_dir`."""
    for ext in (".musicxml", ".xml", ".mxl"):
        cand = pred_dir / f"{page_id}{ext}"
        if cand.is_file():
            return cand
    # Also check nested subdir `<pred_dir>/<page_id>/*.{musicxml,xml,mxl}` (e.g. Audiveris output)
    sub = pred_dir / page_id
    if sub.is_dir():
        for ext in ("*.musicxml", "*.mxl", "*.xml"):
            matches = sorted(sub.glob(ext))
            if matches:
                return matches[0]
    return None


def _atomic_write_json(path: pathlib.Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


CANONICAL_ERAS: tuple[str, ...] = ("<=18c", "19c", "20c_21c")


def _summarize_slice_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    return {
        "count": n,
        "mean_q": round(sum(float(r["q_score"]) for r in rows) / n, 4),
        "mean_s_note": round(sum(float(r["s_note"]) for r in rows) / n, 4),
        "mean_s_struct": round(sum(float(r["s_struct"]) for r in rows) / n, 4),
        "mean_s_expr": round(sum(float(r["s_expr"]) for r in rows) / n, 4),
        "cfr": round(sum(1 for r in rows if r.get("catastrophic_failure")) / n, 4),
    }


def compute_metadata_slices(per_page_rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute automated era (<=18c/19c/20c_21c) and capture_artifacts slice summaries.

    Negative-control pages are excluded, matching the music-page scoring scope.
    """
    by_era_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_artifact_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)

    for row in per_page_rows:
        if row.get("is_negative_control"):
            continue
        era = row.get("era")
        if isinstance(era, str) and era.strip():
            by_era_rows[era.strip()].append(row)
        artifacts = row.get("capture_artifacts")
        if isinstance(artifacts, Sequence) and not isinstance(artifacts, (str, bytes)):
            seen: set[str] = set()
            for tag in artifacts:
                if isinstance(tag, str) and tag.strip():
                    clean_tag = tag.strip()
                    if clean_tag not in seen:
                        seen.add(clean_tag)
                        by_artifact_rows[clean_tag].append(row)

    ordered_eras = [e for e in CANONICAL_ERAS if e in by_era_rows] + sorted(
        e for e in by_era_rows if e not in CANONICAL_ERAS
    )
    return {
        "by_era": {e: _summarize_slice_rows(by_era_rows[e]) for e in ordered_eras},
        "by_capture_artifact": {
            tag: _summarize_slice_rows(by_artifact_rows[tag])
            for tag in sorted(by_artifact_rows)
        },
    }


def format_metadata_slices(slices: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> str:
    """Format era and capture_artifacts slice summaries as a concise text table."""
    lines: list[str] = []
    by_era = slices.get("by_era") or {}
    if by_era:
        lines.append("Era Slices:")
        for era, stats in by_era.items():
            lines.append(
                f"  {era:<8s} (n={stats['count']:>3d}): "
                f"Q={stats['mean_q']:6.2f}  Note={stats['mean_s_note']:.3f}  "
                f"Struct={stats['mean_s_struct']:.3f}  Expr={stats['mean_s_expr']:.3f}  "
                f"CFR={stats['cfr'] * 100:4.1f}%"
            )
    by_art = slices.get("by_capture_artifact") or {}
    if by_art:
        lines.append("Capture Artifact Slices:")
        for tag, stats in by_art.items():
            lines.append(
                f"  {tag:<18s} (n={stats['count']:>3d}): "
                f"Q={stats['mean_q']:6.2f}  Note={stats['mean_s_note']:.3f}  "
                f"Struct={stats['mean_s_struct']:.3f}  Expr={stats['mean_s_expr']:.3f}  "
                f"CFR={stats['cfr'] * 100:4.1f}%"
            )
    return "\n".join(lines)


def backfill_legacy_manifest_metadata(manifest: dict[str, Any]) -> int:
    """In-memory backfill of legacy pack metadata fields required by omr-northstar >= db12da9.

    Non-destructive: mutates only the loaded manifest dict (never rewrites manifest.json on disk).
    Returns the number of fields backfilled.
    """
    n_filled = 0
    for rec in manifest.get("pages", []):
        if isinstance(rec, dict):
            opt = rec.get("optics_codec")
            if isinstance(opt, dict) and not (isinstance(opt.get("codec"), str) and opt["codec"].strip()):
                img_ext = pathlib.Path(str(rec.get("image_path", ""))).suffix.lstrip(".").lower()
                opt["codec"] = img_ext or "png"
                n_filled += 1
            prov = rec.get("provenance")
            if isinstance(prov, dict) and not (isinstance(prov.get("source_type"), str) and prov["source_type"].strip()):
                prov["source_type"] = "northstar_eval_pack_125p"
                n_filled += 1
    return n_filled


_WORKER_NS: tuple[Any, ...] | None = None


def _init_scoring_worker(northstar_root_str: str) -> None:
    """ProcessPoolExecutor initializer: import ``omr_northstar`` once per worker."""
    global _WORKER_NS
    _WORKER_NS = _import_northstar(pathlib.Path(northstar_root_str))


def _score_single_page(
    rec: Mapping[str, Any],
    pred_dir: pathlib.Path | None,
    oracle: bool,
    lat: float | None,
    cer: Any,
    scoring: Any,
    stress: Any,
) -> tuple[Any, dict[str, Any], dict[str, Any] | None, bool]:
    """Score one manifest page record and return ``(pm, row, neg_result, is_missing)``."""
    pid = str(rec["page_id"])
    wid = str(rec["work_id"])
    dom = str(rec["domain"])
    tier = str(rec["complexity_tier"])
    anchor = rec.get("paired_anchor_id")
    is_neg = bool(rec.get("is_negative_control", False))
    neg_type = str(rec.get("negative_control_type", "non_music"))
    prov = rec.get("provenance") if isinstance(rec.get("provenance"), Mapping) else {}
    engraver = prov.get("engraver_or_publisher") or rec.get("engraver")
    source_type = prov.get("source_type") or rec.get("source_type")
    visual_severity = rec.get("visual_severity")
    engraving_variance = (
        dict(rec["engraving_variance"])
        if isinstance(rec.get("engraving_variance"), Mapping)
        else None
    )
    dpi_bucket = (
        str(rec["dpi_bucket"]).strip()
        if isinstance(rec.get("dpi_bucket"), str) and rec["dpi_bucket"].strip()
        else None
    )
    era = str(rec["era"]).strip() if isinstance(rec.get("era"), str) and rec["era"].strip() else None
    raw_ca = rec.get("capture_artifacts")
    capture_artifacts = (
        [str(x).strip() for x in raw_ca if isinstance(x, str) and x.strip()]
        if isinstance(raw_ca, Sequence) and not isinstance(raw_ca, (str, bytes))
        else []
    )

    gt_path = pathlib.Path(rec["gt_musicxml"])
    gt_xml = read_musicxml_file(gt_path)

    pred_source = "oracle-gt"
    is_missing = False
    if oracle:
        pred_xml = gt_xml
    else:
        assert pred_dir is not None
        pred_file = find_prediction_file(pred_dir, pid)
        if pred_file is not None:
            pred_source = str(pred_file)
            try:
                pred_xml = read_musicxml_file(pred_file)
            except Exception:  # noqa: BLE001
                pred_xml = ""
        else:
            # If a system wrote an explicit `.abstain` marker on a negative control,
            # treat it as a valid empty MusicXML (0 hallucinated notes).
            if is_neg and (pred_dir / f"{pid}.abstain").is_file():
                pred_xml = EMPTY_VALID_MUSICXML
                pred_source = "abstain-marker"
            else:
                is_missing = True
                pred_source = "missing"
                pred_xml = ""

    pm = cer.score_musicxml_pair(
        pred_xml,
        gt_xml,
        page_id=pid,
        work_id=wid,
        domain=dom,
        tier=tier,
        paired_anchor_id=str(anchor) if anchor else None,
        engraver=str(engraver) if engraver else None,
        latency_s=lat,
        is_negative_control=is_neg,
    )
    if hasattr(pm, "source_type") and hasattr(pm, "visual_severity"):
        _rep_kwargs: dict[str, Any] = {
            "source_type": str(source_type) if source_type else None,
            "visual_severity": str(visual_severity) if visual_severity else None,
        }
        if hasattr(pm, "is_negative_control"):
            _rep_kwargs["is_negative_control"] = is_neg
        if hasattr(pm, "engraving_variance"):
            _rep_kwargs["engraving_variance"] = engraving_variance
        if hasattr(pm, "dpi_bucket"):
            _rep_kwargs["dpi_bucket"] = dpi_bucket
        pm = dataclasses.replace(pm, **_rep_kwargs)
    pq = scoring.compute_page_quality(pm)

    s_expr_music = getattr(pm, "s_expr_music", None)
    s_expr_text = getattr(pm, "s_expr_text", None)

    row: dict[str, Any] = {
        "page_id": pid,
        "work_id": wid,
        "domain": dom,
        "tier": tier,
        "era": era,
        "capture_artifacts": capture_artifacts,
        "visual_severity": str(visual_severity) if visual_severity else None,
        "source_type": str(source_type) if source_type else None,
        "is_negative_control": is_neg,
        "pred_source": pred_source,
        "parseable": pm.parseable,
        "q_score": round(pq.q_score, 4),
        "s_note": round(pm.s_note, 4),
        "s_struct": round(pm.s_struct, 4),
        "s_expr": round(pm.s_expr, 4),
        "s_expr_music": round(float(s_expr_music), 4) if s_expr_music is not None else None,
        "s_expr_text": round(float(s_expr_text), 4) if s_expr_text is not None else None,
        "s_play": round(pm.s_play, 4),
        "wfpp": round(pq.effective_wfpp, 4),
        "ntsr": round(pq.ntsr, 4),
        "n_gt": pm.n_gt,
        "n_pred": pm.n_pred,
        "m_gt": pm.m_gt,
        "m_pred": pm.m_pred,
        "bsvr": round(pm.bsvr, 4),
        "catastrophic_failure": pq.catastrophic_failure,
        "cf_reasons": list(pq.cf_reasons),
        "latency_s": lat,
    }

    neg_result: dict[str, Any] | None = None
    if is_neg:
        if pred_source == "missing":
            # Unified missing-NC policy (matches omr_northstar/scoring.py):
            # missing NC predictions count as failures while still recording
            # missing_prediction and n_missing.
            row["negative_control_passed"] = False
            row["negative_control_failures"] = ["missing_prediction"]
            neg_result = {
                "page_id": pid,
                "page_type": neg_type,
                "pred_note_count": None,
                "passed": False,
                "inconclusive": False,
                "missing_prediction": True,
                "gate_failures": ["missing_prediction"],
            }
        else:
            # Match omr_northstar/scoring.py nc_gate 100%: fail whenever
            # (not pm.parseable) or pm.n_pred != 0 or pm.m_pred != 0.
            nc = stress.score_negative_control(pred_note_count=max(0, pm.n_pred), page_type=neg_type)
            gate_failures = list(nc.gate_failures)
            if not pm.parseable:
                gate_failures.append(f"unparseable_output on {neg_type}")
            if pm.n_pred < 0:
                gate_failures.append(f"negative_note_count={pm.n_pred} on {neg_type}")
            if pm.m_pred != 0:
                gate_failures.append(f"hallucinated_measures={pm.m_pred} on {neg_type}")
            nc_passed = bool(pm.parseable and pm.n_pred == 0 and pm.m_pred == 0)
            row["negative_control_passed"] = nc_passed
            row["negative_control_failures"] = gate_failures
            neg_result = {
                "page_id": pid,
                "page_type": neg_type,
                "parseable": bool(pm.parseable),
                "pred_note_count": pm.n_pred,
                "pred_measure_count": pm.m_pred,
                "passed": nc_passed,
                "inconclusive": False,
                "missing_prediction": False,
                "gate_failures": gate_failures,
            }

    return pm, row, neg_result, is_missing


def _score_page_worker(
    task: tuple[Mapping[str, Any], str | None, bool, float | None],
) -> tuple[Any, dict[str, Any], dict[str, Any] | None, bool]:
    """Top-level picklable worker entry point for parallel page scoring."""
    assert _WORKER_NS is not None
    cer, _cli, scoring, stress, _validate = _WORKER_NS
    rec, pred_dir_str, oracle, lat = task
    pred_dir = pathlib.Path(pred_dir_str) if pred_dir_str is not None else None
    return _score_single_page(rec, pred_dir, oracle, lat, cer, scoring, stress)


def _resolve_scoring_workers(workers: int, n_pages: int) -> int:
    """Resolve effective CPU worker count for page scoring."""
    req = int(workers)
    if req == 1 or n_pages <= 1:
        return 1
    if req <= 0:
        # Auto mode: avoid Windows process-spawn overhead on tiny manifests/tests.
        if n_pages < 16:
            return 1
        return max(1, min(8, os.cpu_count() or 1, n_pages))
    return max(1, min(req, n_pages))


def parse_page_ids_arg(raw: str | Sequence[str] | None) -> set[str] | None:
    """Parse ``--page-ids`` (comma-separated IDs, sequence, or path to a file of page IDs)."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        return {str(tok).strip() for tok in raw if str(tok).strip()}
    text = raw.strip()
    if not text:
        return set()
    p = pathlib.Path(text)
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


def evaluate_manifest(
    *,
    manifest_path: pathlib.Path,
    pred_dir: pathlib.Path | None,
    oracle: bool,
    system_name: str,
    northstar_root: pathlib.Path = DEFAULT_NORTHSTAR_ROOT,
    timing_path: pathlib.Path | None = None,
    strict_validate: bool = True,
    n_boot: int = 1000,
    bootstrap_seed: int = 42,
    workers: int = 0,
    page_ids: str | Sequence[str] | None = None,
    debug_subset: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """Run full OMR-NorthStar evaluation and return `(report, per_page_rows, scorecard_text)`."""
    if page_ids is not None and not debug_subset:
        raise ValueError(
            "--page-ids requires --debug-subset to prevent partial runs from "
            "masquerading as official OMR-NorthStar scores."
        )
    cer, cli, scoring, stress, validate = _import_northstar(northstar_root)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    backfill_legacy_manifest_metadata(manifest)
    if strict_validate:
        m_errs = validate.validate_manifest(manifest)
        if m_errs:
            raise ValueError(
                f"Manifest validation failed ({len(m_errs)} errors):\n  - " + "\n  - ".join(m_errs[:10])
            )

    timing_by_page: dict[str, float] = {}
    telemetry: dict[str, Any] = {}
    if timing_path is not None and timing_path.is_file():
        tdata = json.loads(timing_path.read_text(encoding="utf-8"))
        if isinstance(tdata, dict):
            raw_lat = tdata.get("latencies_s", tdata)
            if isinstance(raw_lat, dict):
                for k, v in raw_lat.items():
                    if isinstance(v, (int, float)):
                        timing_by_page[str(k)] = float(v)
            for tk in ("peak_memory_gb", "parameter_count"):
                if tk in tdata:
                    telemetry[tk] = tdata[tk]

    pages_spec: Sequence[Mapping[str, Any]] = manifest["pages"]
    if page_ids is not None:
        wanted_ids = parse_page_ids_arg(page_ids)
        if not wanted_ids:
            raise ValueError("--page-ids produced an empty page-id set.")
        pages_spec = [rec for rec in pages_spec if str(rec["page_id"]) in wanted_ids]
        if not pages_spec:
            raise ValueError(
                f"--page-ids matched 0 pages in manifest (requested {len(wanted_ids)} IDs)."
            )
    page_metrics_list = []
    per_page_rows: list[dict[str, Any]] = []
    neg_results: list[dict[str, Any]] = []
    missing_preds = 0

    eff_workers = _resolve_scoring_workers(workers, len(pages_spec))
    if eff_workers > 1:
        pred_dir_str = str(pred_dir) if pred_dir is not None else None
        tasks = [
            (rec, pred_dir_str, oracle, timing_by_page.get(str(rec["page_id"])))
            for rec in pages_spec
        ]
        chunksize = max(1, len(tasks) // (eff_workers * 4))
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=eff_workers,
            initializer=_init_scoring_worker,
            initargs=(str(northstar_root.resolve()),),
        ) as pool:
            scored_iter = list(pool.map(_score_page_worker, tasks, chunksize=chunksize))
    else:
        scored_iter = [
            _score_single_page(
                rec,
                pred_dir,
                oracle,
                timing_by_page.get(str(rec["page_id"])),
                cer,
                scoring,
                stress,
            )
            for rec in pages_spec
        ]

    for pm, row, neg_res, is_missing in scored_iter:
        if is_missing:
            missing_preds += 1
        page_metrics_list.append(pm)
        if neg_res is not None:
            neg_results.append(neg_res)
        per_page_rows.append(row)

    adversarial: dict[str, Any] = {}
    if neg_results:
        n_neg = len(neg_results)
        n_missing = sum(1 for r in neg_results if r.get("missing_prediction"))
        n_pass = sum(1 for r in neg_results if r["passed"] is True)
        n_fail = n_neg - n_pass
        # Unified with omr_northstar/scoring.py: missing NC predictions count as
        # failures (n_fail) while still reporting n_missing.
        adversarial["negative_control"] = {
            "n_pages": n_neg,
            "n_conclusive": n_neg,
            "n_inconclusive": 0,
            "n_missing": n_missing,
            "passed_count": n_pass,
            "failed_count": n_fail,
            "nmhr": round(n_fail / n_neg, 4) if n_neg else 0.0,
            "pass_rate": round(n_pass / n_neg, 4) if n_neg else 1.0,
            "gate_status": "FAIL" if n_fail else "PASS",
            "gate_passed": n_fail == 0,
            "pages": neg_results,
        }
    if missing_preds > 0:
        adversarial["missing_prediction_files"] = missing_preds

    report = scoring.build_report(
        page_metrics_list,
        system_name=system_name,
        split=str(manifest.get("split", "dev-v1")),
        benchmark_version=str(manifest.get("benchmark_version", "1.0.0")),
        adversarial=adversarial if adversarial else None,
        telemetry=telemetry if telemetry else None,
        n_boot=n_boot,
        bootstrap_seed=bootstrap_seed,
    )

    metadata_slices = compute_metadata_slices(per_page_rows)
    if metadata_slices["by_era"] or metadata_slices["by_capture_artifact"]:
        report["layer4_forensic_pack"]["metadata_slices"] = metadata_slices

    if debug_subset:
        report["official_benchmark"] = False
        report["subset_debug_only"] = True

    if strict_validate and not debug_subset:
        r_errs = validate.validate_report(report)
        if r_errs:
            raise ValueError(
                f"Report validation failed ({len(r_errs)} errors):\n  - " + "\n  - ".join(r_errs[:10])
            )

    scorecard = cli.format_scorecard(report)
    return report, per_page_rows, scorecard


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OMR-NorthStar local evaluation runner")
    parser.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--pred-dir", type=pathlib.Path, default=None)
    parser.add_argument("--oracle", action="store_true", help="Evaluate GT against itself (expect NS=100.0)")
    parser.add_argument("--system-name", type=str, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True, help="Output path for 4-layer report.json")
    parser.add_argument("--per-page-out", type=pathlib.Path, default=None, help="Optional per-page breakdown JSON")
    parser.add_argument("--timing-json", type=pathlib.Path, default=None, help="Optional latency/telemetry JSON")
    parser.add_argument("--northstar-root", type=pathlib.Path, default=DEFAULT_NORTHSTAR_ROOT)
    parser.add_argument("--no-strict-validate", action="store_true")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Parallel CPU worker processes for page CER scoring (0=auto, 1=sequential).",
    )
    parser.add_argument(
        "--page-ids",
        type=str,
        default=None,
        help="Ad-hoc forensic subset filter: comma-separated page IDs or path to a file of page IDs (requires --debug-subset).",
    )
    parser.add_argument(
        "--debug-subset",
        action="store_true",
        default=False,
        help="Acknowledge partial forensic subset evaluation (required with --page-ids; skips validate_report and stamps report official_benchmark=false, subset_debug_only=true).",
    )
    args = parser.parse_args(argv)

    if args.page_ids is not None and not args.debug_subset:
        parser.error("--page-ids requires --debug-subset.")

    if not args.oracle and args.pred_dir is None:
        parser.error("Either --pred-dir or --oracle must be provided.")

    report, per_page_rows, scorecard = evaluate_manifest(
        manifest_path=args.manifest,
        pred_dir=args.pred_dir,
        oracle=bool(args.oracle),
        system_name=args.system_name,
        northstar_root=args.northstar_root,
        timing_path=args.timing_json,
        strict_validate=not args.no_strict_validate,
        n_boot=args.n_boot,
        bootstrap_seed=args.bootstrap_seed,
        workers=args.workers,
        page_ids=args.page_ids,
        debug_subset=bool(args.debug_subset),
    )

    _atomic_write_json(args.out, report)
    if args.per_page_out is not None:
        per_page_payload: dict[str, Any] = {
            "system_name": args.system_name,
            "pages": per_page_rows,
        }
        slices = report.get("layer4_forensic_pack", {}).get("metadata_slices")
        if slices is None:
            slices = compute_metadata_slices(per_page_rows)
        if slices["by_era"] or slices["by_capture_artifact"]:
            per_page_payload["metadata_slices"] = slices
        _atomic_write_json(args.per_page_out, per_page_payload)

    print(scorecard, flush=True)
    axes = report.get("layer1_headline", {}).get("axes_macro", {})
    if axes.get("s_expr_music") is not None or axes.get("s_expr_text") is not None:
        print(
            f"\nExpressive Split: s_expr={axes.get('s_expr')} "
            f"(s_expr_music={axes.get('s_expr_music')}, s_expr_text={axes.get('s_expr_text')})",
            flush=True,
        )
    p_deltas = report.get("layer2_matrix_and_deltas", {}).get("paired_deltas", {})
    if p_deltas.get("delta_hwm_photo") is not None:
        print(f"HWM Photo Delta: delta_hwm_photo={p_deltas['delta_hwm_photo']:+.2f}", flush=True)
    cfr_reason = report.get("layer4_forensic_pack", {}).get("cfr_by_reason", {})
    nonzero_cfr = {k: v for k, v in cfr_reason.items() if v}
    if nonzero_cfr:
        cfr_str = ", ".join(f"{k}={v * 100:.1f}%" for k, v in nonzero_cfr.items())
        print(f"CFR by Reason: {cfr_str}", flush=True)
    slices_text = format_metadata_slices(
        report.get("layer4_forensic_pack", {}).get("metadata_slices", {})
    )
    if slices_text:
        print(f"\n{slices_text}", flush=True)
    neg_info = report.get("layer2_matrix_and_deltas", {}).get("adversarial_scorecard", {}).get("negative_control")
    if neg_info:
        print(
            f"\nNegative Controls (Pillar 3B): {neg_info['passed_count']}/{neg_info['n_pages']} passed "
            f"(NMHR={'n/a' if neg_info['nmhr'] is None else format(neg_info['nmhr'] * 100, '.1f') + '%'}, "
            f"gate={neg_info.get('gate_status', neg_info['gate_passed'])}, inconclusive={neg_info.get('n_inconclusive', 0)})",
            flush=True,
        )
    print(f"\nWrote report -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

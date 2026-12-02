#!/usr/bin/env python3
"""Consolidate all 10 Real-HW Swarm unlabeled manifests into:
  1. D:\\tmp\\hw_scale_100x\\unified_real_hw_new_11k.jsonl
     (6 new Swarm unlabeled real-HW manifests, deduplicated by path/sha256/dhash,
      100% commercial-clean license-verified, 0 eval overlap, full VARIANCE.md provenance)
  2. D:\\tmp\\hw_scale_100x\\pae_gold_matches_v2\\unlabelled_priority_queue_v2.jsonl
     (VARIANCE.md §7-capped priority queue: per-composer <= 15%, per-work <= 5%,
      prioritizing T4/T5/T3 and 19c/20c_21c eras, skipping already-decoded pages)

100% CPU-only (CUDA_VISIBLE_DEVICES="", zero torch imports), zero bytes on C:.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import audit_hw_variance as ahv  # noqa: E402
import match_cross_archive_gold as mcag  # noqa: E402
import modelfree_slicer as mfs  # noqa: E402

DEFAULT_NEW_HW_MANIFESTS: List[Tuple[str, Path]] = [
    ("archive_slub", Path(r"D:\tmp\hw_scale_100x\archive_slub\manifest.jsonl")),
    ("archive_bsb_sbb", Path(r"D:\tmp\hw_scale_100x\archive_bsb_sbb\manifest.jsonl")),
    ("archive_onb_loc_bach", Path(r"D:\tmp\hw_scale_100x\archive_onb_loc_bach\manifest.jsonl")),
    ("archive_intl_pdm", Path(r"D:\tmp\hw_scale_100x\archive_intl_pdm\manifest.jsonl")),
    ("archive_modern_20c21c", Path(r"D:\tmp\hw_scale_100x\archive_modern_20c21c\manifest.jsonl")),
    ("real_hw_expanded", Path(r"D:\tmp\hw_scale_100x\real_hw_expanded\manifest_real_hw_expanded.jsonl")),
]

DEFAULT_VERIFIED_20C21C = Path(r"D:\tmp\hw-corpus-20c21c\verified_20c21c_index.jsonl")
DEFAULT_UNIFIED_OUT = Path(r"D:\tmp\hw_scale_100x\unified_real_hw_new_11k.jsonl")
DEFAULT_QUEUE_OUT = Path(r"D:\tmp\hw_scale_100x\pae_gold_matches_v2\unlabelled_priority_queue_v2.jsonl")
DEFAULT_SUMMARY_OUT = Path(r"D:\tmp\hw_scale_100x\pae_gold_matches_v2\consolidation_v2_summary.json")


def _norm_path(p: str) -> str:
    return p.strip().replace("/", "\\").lower()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_already_decoded_paths(tmp_root: Path = Path(r"D:\tmp")) -> Tuple[Set[str], Set[str]]:
    """Collect normalized paths and basenames of all already-decoded real-HW pages."""
    decoded_paths: Set[str] = set()
    decoded_names: Set[str] = set()
    for d in sorted(tmp_root.glob("*pseudolabels*")):
        if not d.is_dir():
            continue
        for jl in d.rglob("*.jsonl"):
            try:
                with jl.open("r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        try:
                            r = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        for k in ("image", "image_path", "manuscript_page_path", "path"):
                            v = r.get(k)
                            if isinstance(v, str) and v.strip():
                                decoded_paths.add(_norm_path(v))
                                decoded_names.add(Path(v).name.lower())
                                break
            except OSError:
                continue
    return decoded_paths, decoded_names


def normalize_hw_row(raw: Dict[str, Any], source_tag: str) -> Optional[Dict[str, Any]]:
    """Standardize a raw Swarm real-HW row with clean VARIANCE.md provenance."""
    if raw.get("synthetic"):
        return None
    img = str(raw.get("image_path") or raw.get("image") or raw.get("path") or "").strip()
    if not img or mcag.is_excluded_path(img):
        return None
    p = Path(img)
    if not p.is_file():
        return None

    lic = mcag.normalize_output_license(str(raw.get("license") or ""))
    if not mcag.is_commercial_clean_license(lic):
        return None

    comp_raw = str(raw.get("composer") or "").strip()
    if ahv._is_garbage_composer(comp_raw):
        comp_raw = ""
    title = str(raw.get("title") or "").strip()
    rid = str(raw.get("rism_id") or "").strip()
    wid = str(
        raw.get("archive_work_id")
        or raw.get("work_id")
        or (f"rism:{rid}" if rid else "")
        or raw.get("catalog_id")
        or raw.get("slub_id")
        or raw.get("source_id")
        or p.stem
    ).strip()

    width = int(raw.get("width") or 0)
    height = int(raw.get("height") or 0)
    orientation = str(raw.get("orientation") or "").strip().lower()
    if orientation not in ("portrait", "landscape", "square"):
        if width > 0 and height > 0:
            ratio = width / max(height, 1)
            if ratio > 1.05:
                orientation = "landscape"
            elif ratio < 0.95:
                orientation = "portrait"
            else:
                orientation = "square"
        else:
            orientation = ""

    n_staves = int(raw.get("n_staves") or raw.get("n_staves_est") or raw.get("staves") or 0)
    dhash = str(raw.get("dhash") or raw.get("dhash_hex") or "").strip().lower()
    sha256 = str(raw.get("sha256") or "").strip().lower()
    if not sha256:
        sha256 = _sha256_file(p)

    archive = str(raw.get("archive") or raw.get("source") or source_tag).strip()
    row: Dict[str, Any] = {
        "image": str(p),
        "image_path": str(p),
        "archive": archive,
        "archive_source": source_tag,
        "rism_id": rid,
        "archive_work_id": wid,
        "canvas_idx": int(raw.get("canvas_idx") or raw.get("canvas_index") or 0),
        "composer": comp_raw,
        "title": title,
        "license": lic,
        "width": width,
        "height": height,
        "n_staves": n_staves,
        "sha256": sha256,
        "dhash": dhash,
        "domain": "real_hw_unlabeled",
        "photo_or_clean": "clean",
    }
    if raw.get("pae"):
        row["pae"] = str(raw["pae"])
    if raw.get("era_bucket") or raw.get("era"):
        row["era_bucket"] = str(raw.get("era_bucket") or raw.get("era"))
    if raw.get("instrumentation_tier"):
        row["instrumentation_tier"] = str(raw["instrumentation_tier"])
    if raw.get("style_bucket"):
        row["style_bucket"] = str(raw["style_bucket"])
    if raw.get("purpose_bucket"):
        row["purpose_bucket"] = str(raw["purpose_bucket"])
    if orientation:
        row["orientation"] = orientation

    # Fill missing provenance fields using audit_hw_variance canonical inference
    comp_key, comp_raw_eff = ahv.extract_composer(row)
    era = ahv.infer_era(row, comp_key, comp_raw_eff)
    tier = ahv.infer_instrumentation_tier(row)
    style = ahv.infer_style_bucket(row, era)
    purpose = ahv.infer_purpose_bucket(row, tier)
    row["era_bucket"] = era
    row["instrumentation_tier"] = tier
    row["style_bucket"] = style
    row["purpose_bucket"] = purpose
    if not row.get("orientation"):
        row["orientation"] = ahv.infer_orientation(row, read_image_dims=False)

    # Final strict license compliance check via audit_hw_variance
    ok_lic, _ = ahv.check_license_compliance(row)
    if not ok_lic:
        return None
    return row


def _tier_priority_label(tier: str) -> Tuple[str, int]:
    t = (tier or "").strip()
    if t == "T4":
        return "T4_string_quartet", 0
    if t == "T5":
        return "T5_vocal_piano_lieder", 1
    if t == "T3":
        return "T3_keyboard_piano", 2
    if t == "other_multistaff":
        return "T_other_multistaff", 3
    return "T_single_or_unknown", 4


def _era_priority_rank(era: str) -> int:
    if era == "20c_21c":
        return 0
    if era == "19c":
        return 1
    if era == "<=18c":
        return 2
    return 3


def build_capped_priority_queue(
    candidates: Sequence[Dict[str, Any]],
    *,
    composer_cap: float = 0.145,
    work_cap: float = 0.045,
) -> List[Dict[str, Any]]:
    """Sort candidates by (Tier + Era) priority and strictly enforce VARIANCE.md §7 caps.

    Uses iterative cap enforcement against final queue size so `audit_hw_variance.py`
    sees top_composer_share <= 15.0% and top_work_share <= 5.0%.
    """
    enriched: List[Tuple[Tuple[int, int, int, str], Dict[str, Any], str, str]] = []
    for row in candidates:
        comp_key, comp_raw = ahv.extract_composer(row)
        work_id = ahv.extract_work_id(row)
        era = ahv.infer_era(row, comp_key, comp_raw)
        tier = ahv.infer_instrumentation_tier(row)
        tier_label, tier_rank = _tier_priority_label(tier)
        era_rank = _era_priority_rank(era)

        # Priority buckets:
        # 0: T4/T5/T3 in 19c or 20c_21c
        # 1: other_multistaff in 19c or 20c_21c
        # 2: T4/T5/T3 in <=18c or unknown
        # 3: remaining 19c / 20c_21c
        # 4: remaining <=18c / unknown
        is_modern = era in ("19c", "20c_21c")
        is_target_tier = tier_rank <= 2
        if is_target_tier and is_modern:
            bucket = 0
        elif tier_rank == 3 and is_modern:
            bucket = 1
        elif is_target_tier:
            bucket = 2
        elif is_modern:
            bucket = 3
        else:
            bucket = 4

        out_row = dict(row)
        out_row["priority_tier"] = tier_label
        out_row["priority_bucket"] = bucket
        out_row["priority_rank"] = tier_rank + 1
        sort_key = (bucket, tier_rank, era_rank, out_row["image"].lower())
        enriched.append((sort_key, out_row, comp_key, work_id))

    enriched.sort(key=lambda x: x[0])

    # Fixed-point iterative cap enforcement so final counts strictly satisfy caps
    selected = list(enriched)
    for _ in range(10):
        n = len(selected)
        if n == 0:
            break
        max_comp = max(1, int(n * composer_cap))
        max_work = max(1, int(n * work_cap))
        comp_cnt: Counter[str] = Counter()
        work_cnt: Counter[str] = Counter()
        next_sel = []
        for item in selected:
            _, _, comp_key, work_id = item
            if work_cnt[work_id] >= max_work:
                continue
            if comp_key != "unknown" and comp_cnt[comp_key] >= max_comp:
                continue
            work_cnt[work_id] += 1
            if comp_key != "unknown":
                comp_cnt[comp_key] += 1
            next_sel.append(item)
        if len(next_sel) == n:
            break
        selected = next_sel

    return [item[1] for item in selected]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Consolidate Swarm 1-10 unlabeled real-HW + priority queue v2.")
    ap.add_argument("--unified-out", type=Path, default=DEFAULT_UNIFIED_OUT)
    ap.add_argument("--queue-out", type=Path, default=DEFAULT_QUEUE_OUT)
    ap.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY_OUT)
    ap.add_argument("--include-20c21c-in-queue", action="store_true", default=True)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    print("[Consolidate-v2] Building Global EvalBlocklist...", flush=True)
    guards = mfs.build_combined_leakage_guards()

    print("[Consolidate-v2] Collecting already-decoded pseudo-label paths...", flush=True)
    decoded_paths, decoded_names = collect_already_decoded_paths()
    print(f"  Already-decoded paths={len(decoded_paths):,}, basenames={len(decoded_names):,}", flush=True)

    seen_paths: Set[str] = set()
    seen_sha256: Set[str] = set()
    seen_dhash: Set[str] = set()
    unified_rows: List[Dict[str, Any]] = []
    source_raw_counts: Counter[str] = Counter()
    source_kept_counts: Counter[str] = Counter()
    drop_reasons: Counter[str] = Counter()

    def _ingest_manifest(tag: str, mp: Path, target_list: List[Dict[str, Any]]) -> None:
        if not mp.is_file():
            print(f"  [WARN] Missing manifest: {mp}", flush=True)
            return
        with mp.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                source_raw_counts[tag] += 1
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    drop_reasons["json_error"] += 1
                    continue
                row = normalize_hw_row(raw, tag)
                if row is None:
                    drop_reasons["missing_or_license_or_synth"] += 1
                    continue

                p_norm = _norm_path(row["image"])
                if p_norm in seen_paths:
                    drop_reasons["dup_path"] += 1
                    continue
                if row["sha256"] and row["sha256"] in seen_sha256:
                    drop_reasons["dup_sha256"] += 1
                    continue
                if row["dhash"] and row["dhash"] in seen_dhash:
                    drop_reasons["dup_dhash"] += 1
                    continue

                leaked, _ = mfs.check_eval_overlap(
                    {
                        "rism_id": row.get("rism_id") or row.get("archive_work_id") or "",
                        "composer": row.get("composer", ""),
                        "title": row.get("title", ""),
                        "image_path": row["image"],
                    },
                    guards,
                )
                if leaked:
                    drop_reasons["eval_overlap"] += 1
                    continue

                seen_paths.add(p_norm)
                if row["sha256"]:
                    seen_sha256.add(row["sha256"])
                if row["dhash"]:
                    seen_dhash.add(row["dhash"])
                target_list.append(row)
                source_kept_counts[tag] += 1

    print("[Consolidate-v2] Merging 6 NEW Swarm unlabeled real-HW manifests...", flush=True)
    for tag, mp in DEFAULT_NEW_HW_MANIFESTS:
        _ingest_manifest(tag, mp, unified_rows)
        print(f"  {tag}: raw={source_raw_counts[tag]:,} -> kept={source_kept_counts[tag]:,}", flush=True)

    # Write unified_real_hw_new_11k.jsonl
    args.unified_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_u = args.unified_out.with_suffix(".jsonl.tmp")
    with tmp_u.open("w", encoding="utf-8") as f:
        for row in unified_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_u.replace(args.unified_out)
    print(f"[Consolidate-v2] Wrote {len(unified_rows):,} rows to {args.unified_out}", flush=True)

    # Build priority queue pool = unified_rows (+ verified_20c21c_index if enabled), skipping already-decoded
    queue_pool: List[Dict[str, Any]] = []
    skipped_already_decoded = 0
    for row in unified_rows:
        p_norm = _norm_path(row["image"])
        if p_norm in decoded_paths or Path(row["image"]).name.lower() in decoded_names:
            skipped_already_decoded += 1
            continue
        queue_pool.append(row)

    extra_20c_rows: List[Dict[str, Any]] = []
    if args.include_20c21c_in_queue and DEFAULT_VERIFIED_20C21C.is_file():
        _ingest_manifest("verified_20c21c", DEFAULT_VERIFIED_20C21C, extra_20c_rows)
        for row in extra_20c_rows:
            p_norm = _norm_path(row["image"])
            if p_norm in decoded_paths or Path(row["image"]).name.lower() in decoded_names:
                skipped_already_decoded += 1
                continue
            queue_pool.append(row)
        print(
            f"  Added verified_20c21c to queue pool: raw={source_raw_counts['verified_20c21c']:,} "
            f"-> deduped={len(extra_20c_rows):,}",
            flush=True,
        )

    queue_rows = build_capped_priority_queue(queue_pool)
    args.queue_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_q = args.queue_out.with_suffix(".jsonl.tmp")
    with tmp_q.open("w", encoding="utf-8") as f:
        for row in queue_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_q.replace(args.queue_out)
    print(
        f"[Consolidate-v2] Wrote {len(queue_rows):,} VARIANCE-capped priority queue rows to {args.queue_out} "
        f"(skipped_already_decoded={skipped_already_decoded:,})",
        flush=True,
    )

    summary = {
        "unified_real_hw_new_11k_rows": len(unified_rows),
        "queue_pool_pre_cap_rows": len(queue_pool),
        "unlabelled_priority_queue_v2_rows": len(queue_rows),
        "skipped_already_decoded": skipped_already_decoded,
        "source_raw_counts": dict(source_raw_counts),
        "source_kept_counts": dict(source_kept_counts),
        "drop_reasons": dict(drop_reasons),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

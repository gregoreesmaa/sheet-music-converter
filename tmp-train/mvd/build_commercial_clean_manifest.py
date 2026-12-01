#!/usr/bin/env python3
"""Build a Commercial-Clean Full-Page OMR Training Manifest.

Reads a source full-page JSONL manifest (read-only — never overwrites its input)
and filters out any rows from non-commercial, copyright-risky, or quarantined
sources:
  - BnF Gallica non-commercial ToS (`debussy`, `gallica`, `btv1b`)
  - OpenEWLD EU life+70 territorial copyright risk (`openewld`)
  - CVC-MUSCIMA / NC corpora (`cvc-muscima`, `corpus10x-NC`)
  - Any explicit CC-BY-NC / NC / ND / InC / Non-Commercial license markers

Writes the filtered manifest atomically alongside a summary JSON reporting
exact counts kept vs removed by category, and asserts 0 banned rows remain.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_INPUT = Path(r"D:\tmp\uni_fullpage_iter16c_ready.jsonl")
DEFAULT_OUTPUT = Path(r"D:\tmp\uni_fullpage_commercial_clean.jsonl")
DEFAULT_SUMMARY = Path(r"D:\tmp\uni_fullpage_commercial_clean_summary.json")

# Metadata & path fields inspected for source/path/license provenance.
INSPECT_FIELDS: Tuple[str, ...] = (
    "image",
    "source",
    "domain",
    "group",
    "license",
    "archive",
    "id",
    "page_stem",
    "stem",
    "slug",
    "rism_id",
    "path",
    "url",
)

# Ordered ban rules: (category, compiled regex) checked against all inspected fields.
GENERAL_BAN_RULES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("bnf_gallica_nc", re.compile(r"debussy|gallica|btv1b", re.I)),
    ("openewld_eu_life70", re.compile(r"openewld", re.I)),
    ("cvc_muscima_nc", re.compile(r"cvc[-_]?muscima|corpus10x[-_]?nc", re.I)),
    (
        "nc_nd_inc_license",
        re.compile(
            r"cc[-_ ]?by[-_ ]?nc|noc[-_ ]?nc|\bnc[-_ ]?(?:nd|sa)\b|non[-_ ]?commercial|"
            r"cc[-_ ]?by[-_ ]?nd|\bby[-_ ]?nd\b|rightsstatements\.org/vocab/inc/|"
            r"\bin[-_ ]?copyright\b|all\s+rights\s+reserved",
            re.I,
        ),
    ),
)

# Stricter token-level check applied specifically to the `license` field (if present).
LICENSE_FIELD_BAN_RE = re.compile(r"\b(?:nc|nd|inc)\b", re.I)


def _row_text_blob(row: Dict[str, Any]) -> str:
    parts: List[str] = []
    for k in INSPECT_FIELDS:
        v = row.get(k)
        if v:
            parts.append(str(v))
    bekerns = row.get("bekerns")
    if isinstance(bekerns, list):
        for b in bekerns:
            if b:
                parts.append(str(b))
    elif isinstance(bekerns, str) and bekerns:
        parts.append(bekerns)
    return " ".join(parts)


def classify_banned_row(row: Dict[str, Any]) -> Optional[str]:
    """Return the ban category name if `row` must be excluded, else None."""
    blob = _row_text_blob(row)
    for category, pat in GENERAL_BAN_RULES:
        if pat.search(blob):
            return category
    lic = str(row.get("license") or "").strip()
    if lic and LICENSE_FIELD_BAN_RE.search(lic):
        return "nc_nd_inc_license"
    return None


def filter_manifest(
    input_path: Path,
    output_path: Path,
    summary_path: Path,
) -> Dict[str, Any]:
    """Stream-filter `input_path` into `output_path` + `summary_path` (read-only on input)."""
    if input_path.resolve() == output_path.resolve():
        raise ValueError(f"Refusing to overwrite input manifest in place: {input_path}")

    total_in = 0
    kept_lines: List[str] = []
    removed_by_category: Counter[str] = Counter()
    kept_by_source: Counter[str] = Counter()
    removed_samples: Dict[str, List[Dict[str, Any]]] = {}

    with input_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            s = raw.strip()
            if not s:
                continue
            total_in += 1
            row = json.loads(s)
            ban_cat = classify_banned_row(row)
            if ban_cat is not None:
                removed_by_category[ban_cat] += 1
                samples = removed_samples.setdefault(ban_cat, [])
                if len(samples) < 5:
                    samples.append(
                        {
                            "source": row.get("source"),
                            "domain": row.get("domain"),
                            "image": row.get("image"),
                            "license": row.get("license"),
                        }
                    )
                continue
            kept_lines.append(s)
            kept_by_source[str(row.get("source", "unknown"))] += 1

    # Write output atomically via .tmp + os.replace
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_name(output_path.name + ".tmp")
    tmp_out.write_text(
        "\n".join(kept_lines) + ("\n" if kept_lines else ""),
        encoding="utf-8",
    )
    os.replace(tmp_out, output_path)

    # Re-read output to assert 0 banned rows remain
    banned_in_output = 0
    with output_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            s = raw.strip()
            if not s:
                continue
            if classify_banned_row(json.loads(s)) is not None:
                banned_in_output += 1
    assert banned_in_output == 0, f"Assertion failed: {banned_in_output} banned rows found in output!"

    summary: Dict[str, Any] = {
        "input_manifest": str(input_path),
        "output_manifest": str(output_path),
        "total_input_rows": total_in,
        "total_kept_rows": len(kept_lines),
        "total_removed_rows": sum(removed_by_category.values()),
        "removed_by_category": dict(removed_by_category),
        "kept_by_source": dict(kept_by_source.most_common()),
        "removed_samples": removed_samples,
        "banned_rows_in_output": banned_in_output,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_sum = summary_path.with_name(summary_path.name + ".tmp")
    tmp_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_sum, summary_path)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build commercial-clean full-page OMR manifest.")
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = ap.parse_args()

    summary = filter_manifest(args.input, args.output, args.summary)
    print(
        f"[DONE] Commercial-clean manifest: kept={summary['total_kept_rows']} / "
        f"{summary['total_input_rows']} (removed={summary['total_removed_rows']}, "
        f"banned_in_output={summary['banned_rows_in_output']})",
        flush=True,
    )
    print("  Removed by category:", summary["removed_by_category"], flush=True)
    print("  Summary written to:", args.summary, flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Reproducible P0 static-manifest hygiene cleaner for iter34 (`v5_r2_jit` -> `v6_r1_jit`).

Cleans the exact static-manifest P0 hygiene blockers flagged by `audit_hw_variance.py`:
1. Benign hex-hash `_d<digit>` filename false positives on `clean` rows (which trigger
   both `clean_false_pre_degraded_match` and `double_degraded`, and cause `uni_omr.py`
   to falsely skip online photo augmentation): creates zero-copy NTFS hardlinks under
   `--alias-dir` with `_d<digit>` -> `_h<digit>` sanitized basenames while keeping all
   original files and the input manifest 100% untouched.
2. `v5_nh_slash_pitched_leak` rows (pitched `nh-slash` without `unpitched`): dropped.
3. `degenerate_multirest_eq1` rows (degenerate `<multirest> 1` / `multirest-1` token): dropped.
4. `staff_space_1024_floor` rows (`sp@1024 < 4.5` px): dropped.

Never overwrites the input manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import audit_hw_variance as ahv
import variance_v5_10d as v5

_HEX_D_DIGIT_RE = re.compile(r"_d(?=\d[0-9a-f]{5,})", re.IGNORECASE)
_ANY_D_DIGIT_RE = re.compile(r"_d(?=\d)", re.IGNORECASE)
_LITERAL_PHOTO_OR_DEG_RE = re.compile(r"(?:degraded|photo)", re.IGNORECASE)
_DEGENERATE_MULTIREST_EQ1_RE = re.compile(r"<multirest>\s+1(?:\s|$)")


def detect_explicit_capture(row: Dict[str, Any]) -> Optional[str]:
    """Match `audit_hw_variance.py` explicit capture detection."""
    for ck in ("capture", "photo_or_clean", "variation"):
        cv = row.get(ck)
        if isinstance(cv, str) and cv.strip():
            low_c = cv.strip().lower()
            if "photo" in low_c:
                return "photo"
            if "clean" in low_c or "scan" in low_c:
                return "clean"
    return None


def compute_sp_at_1024(row: Dict[str, Any]) -> Optional[float]:
    """Match `audit_hw_variance.py` `sp@1024` check (explicit or estimated)."""
    sp_1024 = ahv._get_field(row, "sp_at_1024", "staff_space_at_1024", "sp1024")
    if isinstance(sp_1024, (int, float)):
        return float(sp_1024)
    sp_raw = ahv._get_field(row, "min_staff_space_px", "staff_space_px")
    w = row.get("width")
    h = row.get("height")
    if (
        isinstance(sp_raw, (int, float))
        and isinstance(w, (int, float))
        and isinstance(h, (int, float))
        and max(w, h) > 1024
    ):
        return float(sp_raw) * (1024.0 / float(max(w, h)))
    return None


def sanitize_clean_filename(name: str) -> str:
    """Replace `_d<digit>` hex-hash patterns with `_h<digit>` so neither
    `_PRE_DEGRADED_RE` nor `_DOUBLE_DEG_NAME_RE` matches.
    """
    out = _HEX_D_DIGIT_RE.sub("_h", name)
    if ahv._PRE_DEGRADED_RE.search(out) or ahv._DOUBLE_DEG_NAME_RE.search(out):
        out = _ANY_D_DIGIT_RE.sub("_h", out)
    return out


def is_benign_hex_d_false_positive(name: str) -> bool:
    """Return True iff `name` triggers `_PRE_DEGRADED_RE` purely via hex `_d<digit>`
    (no literal `degraded` or `photo` substring).
    """
    if _LITERAL_PHOTO_OR_DEG_RE.search(name):
        return False
    return bool(ahv._PRE_DEGRADED_RE.search(name) or ahv._DOUBLE_DEG_NAME_RE.search(name))


def has_row_nh_slash_pitched_leak(
    row: Dict[str, Any], bekern_cache: Optional[Dict[str, str]] = None
) -> bool:
    """Return True iff any bekern system in `row` has a pitched `nh-slash` leak."""
    bks = row.get("bekerns")
    if not isinstance(bks, list) or not bks:
        return False
    parts: List[str] = []
    for entry in bks:
        if not isinstance(entry, str):
            continue
        if "nh-slash" in entry:
            parts.append(entry)
        elif (
            len(entry) < 260
            and (entry.endswith(".txt") or entry.endswith(".bekern") or "/" in entry or "\\" in entry)
        ):
            resolved = ahv.resolve_bekern_entry(entry, cache=bekern_cache)
            if isinstance(resolved, str) and "nh-slash" in resolved:
                parts.append(resolved)
    if not parts:
        return False
    return v5.has_pitched_nh_slash_leak(" ".join(parts))


def has_row_degenerate_multirest_eq1(
    row: Dict[str, Any], bekern_cache: Optional[Dict[str, str]] = None
) -> bool:
    """Return True iff any bekern system in `row` contains degenerate `<multirest> 1`
    (exact `<multirest> 1` or `multirest-1`, never `<multirest> 10..19` or `>= 2`).
    """
    bks = row.get("bekerns")
    if not isinstance(bks, list) or not bks:
        return False
    for entry in bks:
        if not isinstance(entry, str):
            continue
        text: Optional[str] = None
        if "multirest" in entry:
            text = entry
        elif (
            len(entry) < 260
            and (entry.endswith(".txt") or entry.endswith(".bekern") or "/" in entry or "\\" in entry)
        ):
            resolved = ahv.resolve_bekern_entry(entry, cache=bekern_cache)
            if isinstance(resolved, str) and "multirest" in resolved:
                text = resolved
        if not text:
            continue
        if _DEGENERATE_MULTIREST_EQ1_RE.search(text):
            return True
        for m_mr in ahv._V4_MULTIREST_RE.finditer(text):
            raw_n = m_mr.group(1) or m_mr.group(2)
            if raw_n and int(raw_n) == 1:
                return True
    return False


def make_clean_alias(src_path: Path, alias_dir: Path, dry_run: bool = False) -> Path:
    """Create a zero-copy NTFS hardlink (fallback: copy2) with a sanitized filename."""
    parent_tag = hashlib.sha1(str(src_path.parent).lower().encode("utf-8")).hexdigest()[:8]
    sanitized_name = sanitize_clean_filename(src_path.name)
    if ahv._PRE_DEGRADED_RE.search(sanitized_name) or ahv._DOUBLE_DEG_NAME_RE.search(sanitized_name):
        raise ValueError(f"Failed to sanitize clean filename: {src_path.name!r} -> {sanitized_name!r}")
    dst_dir = alias_dir / parent_tag
    dst_path = dst_dir / sanitized_name
    if dry_run:
        return dst_path
    dst_dir.mkdir(parents=True, exist_ok=True)
    if dst_path.exists():
        # Verify same file (inode or size) before reusing
        s_st = src_path.stat()
        d_st = dst_path.stat()
        if s_st.st_ino == d_st.st_ino and s_st.st_dev == d_st.st_dev:
            return dst_path
        if s_st.st_size == d_st.st_size:
            return dst_path
        dst_path.unlink()
    try:
        os.link(src_path, dst_path)
    except OSError:
        shutil.copy2(src_path, dst_path)
    return dst_path


def clean_manifest(
    in_path: Path,
    out_path: Path,
    alias_dir: Path,
    dry_run: bool = False,
) -> Dict[str, Any]:
    if in_path.resolve() == out_path.resolve():
        raise ValueError(f"Refusing to overwrite input manifest: {in_path}")

    stats: Dict[str, int] = {
        "total_in": 0,
        "total_out": 0,
        "dropped_nh_slash_pitched_leak": 0,
        "dropped_degenerate_multirest_eq1": 0,
        "dropped_sp1024_below_floor": 0,
        "dropped_clean_literal_pre_degraded": 0,
        "dropped_double_degraded_true": 0,
        "aliased_clean_hex_false_positive": 0,
        "resolved_double_degraded_hex_false_positive": 0,
        "missing_alias_source": 0,
    }
    bekern_cache: Dict[str, str] = {}

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    if not dry_run:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    fout = None if dry_run else tmp_path.open("w", encoding="utf-8", newline="\n")
    try:
        with in_path.open("r", encoding="utf-8") as fin:
            for line in fin:
                s = line.strip()
                if not s:
                    continue
                stats["total_in"] += 1
                row = json.loads(s)

                # 1. Drop v5_nh_slash_pitched_leak
                if has_row_nh_slash_pitched_leak(row, bekern_cache=bekern_cache):
                    stats["dropped_nh_slash_pitched_leak"] += 1
                    continue

                # 1b. Drop degenerate_multirest_eq1 (<multirest> 1 / multirest-1)
                if has_row_degenerate_multirest_eq1(row, bekern_cache=bekern_cache):
                    stats["dropped_degenerate_multirest_eq1"] += 1
                    continue

                # 2. Drop sp@1024 < 4.5
                sp_1024 = compute_sp_at_1024(row)
                if sp_1024 is not None and sp_1024 < ahv.MIN_STAFF_SPACE_1024_PX:
                    stats["dropped_sp1024_below_floor"] += 1
                    continue

                # 3. Clean false _PRE_DEGRADED_RE / _DOUBLE_DEG_NAME_RE matches
                img_path_str = ahv.get_image_path(row)
                img_name = Path(img_path_str).name if img_path_str else ""
                explicit_cap = detect_explicit_capture(row)
                is_dbl_flag = bool(ahv._get_field(row, "double_degraded"))
                is_dbl_name = bool(img_name and ahv._DOUBLE_DEG_NAME_RE.search(img_name))
                is_pre_name = bool(img_name and ahv._PRE_DEGRADED_RE.search(img_name))

                if is_dbl_flag:
                    stats["dropped_double_degraded_true"] += 1
                    continue

                if explicit_cap == "clean" and (is_pre_name or is_dbl_name):
                    if is_benign_hex_d_false_positive(img_name):
                        src_p = Path(img_path_str)
                        if not dry_run and not src_p.exists():
                            stats["missing_alias_source"] += 1
                            raise FileNotFoundError(f"Clean image to alias does not exist: {src_p}")
                        dst_p = make_clean_alias(src_p, alias_dir=alias_dir, dry_run=dry_run)
                        row["orig_pre_alias_image"] = img_path_str
                        row["image"] = str(dst_p)
                        stats["aliased_clean_hex_false_positive"] += 1
                        if is_dbl_name:
                            stats["resolved_double_degraded_hex_false_positive"] += 1
                    else:
                        # Genuinely mislabeled photo/degraded file marked clean -> drop
                        stats["dropped_clean_literal_pre_degraded"] += 1
                        continue
                elif is_dbl_name:
                    stats["dropped_double_degraded_true"] += 1
                    continue

                stats["total_out"] += 1
                if fout is not None:
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    finally:
        if fout is not None:
            fout.close()

    if not dry_run:
        os.replace(tmp_path, out_path)

    return stats


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Clean P0 static-manifest hygiene blockers for iter34.")
    ap.add_argument(
        "--in",
        dest="in_path",
        type=Path,
        default=Path(r"D:\tmp\uni_fullpage_v3_140m_v5_r2_jit.jsonl"),
        help="Input JSONL manifest (never overwritten).",
    )
    ap.add_argument(
        "--out",
        dest="out_path",
        type=Path,
        default=Path(r"D:\tmp\uni_fullpage_v3_140m_v6_r1_jit.jsonl"),
        help="Output cleaned JSONL manifest.",
    )
    ap.add_argument(
        "--alias-dir",
        type=Path,
        default=Path(r"D:\tmp\v6_r1_clean_alias"),
        help="Directory for zero-copy NTFS hardlinks of sanitized clean filenames.",
    )
    ap.add_argument("--dry-run", action="store_true", help="Compute stats without writing files.")
    ap.add_argument("--summary-out", type=Path, default=None, help="Optional JSON summary output path.")
    args = ap.parse_args(argv)

    stats = clean_manifest(
        in_path=args.in_path,
        out_path=args.out_path,
        alias_dir=args.alias_dir,
        dry_run=args.dry_run,
    )
    print(json.dumps(stats, indent=2))
    if args.summary_out is not None and not args.dry_run:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

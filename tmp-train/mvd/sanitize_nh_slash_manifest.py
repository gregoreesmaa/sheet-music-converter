#!/usr/bin/env python3
"""Surgical sanitizer for P0 `nh_slash_pitched_leak` rows in bekern-full manifests (RW-15 / RW-20).

Converts any pure-pitched `nh-slash` note (missing `unpitched`, e.g.
`quarter G 4 nh-slash` or `quarter dot F 4 a1 nh-slash`) into canonical
`unpitched <dur> [dot*] B 4 nh-slash`, while leaving already-canonical
`unpitched <dur> [dot*] B 4 nh-slash` notes and all other rows bit-identical.

Writes sanitized `.bekern` files into `--sanitized-bekern-dir` (never mutates
source files in place) and emits a clean JSONL manifest (e.g.
`D:\\tmp\\uni_fullpage_iter26_clean_nhslash.jsonl`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import variance_v5_10d as v5  # noqa: E402

_DUR_SET = frozenset({"breve", "whole", "half", "quarter", "eighth", "16th", "32nd", "64th", "128th"})
_STEP_SET = frozenset({"A", "B", "C", "D", "E", "F", "G"})
_ACC_SET = frozenset({"#", "##", "b", "bb", "n", "a1", "a2", "a-1", "a-2", "a0"})
_BAR_OR_SEP = frozenset({"bar", "bar-double", "bar-light-heavy", "bar-repeat-right", "bar-repeat-left", "<staff>", "<sys>"})


def sanitize_nh_slash_bekern(bk: str) -> Tuple[str, int]:
    """Rewrite pure-pitched `nh-slash` notes into canonical `unpitched <dur> [dot*] B 4 nh-slash`.

    Returns ``(sanitized_text, n_rewrites)``.
    """
    if "nh-slash" not in bk or not v5.has_pitched_nh_slash_leak(bk):
        return bk, 0

    lines_out: List[str] = []
    total_rewrites = 0
    for line in bk.splitlines():
        if "nh-slash" not in line:
            lines_out.append(line)
            continue
        toks = line.split()
        out: List[str] = []
        i = 0
        n = len(toks)
        while i < n:
            if toks[i] != "nh-slash":
                out.append(toks[i])
                i += 1
                continue

            # Inspect backwards in `out` for the start of this note (duration or unpitched)
            saw_unpitched = False
            dur_idx: Optional[int] = None
            for j in range(len(out) - 1, max(-1, len(out) - 9), -1):
                t = out[j]
                if t == "unpitched":
                    saw_unpitched = True
                    break
                if t in _BAR_OR_SEP:
                    break
                if t in _DUR_SET:
                    dur_idx = j
                    if j > 0 and out[j - 1] == "unpitched":
                        saw_unpitched = True
                    break

            if saw_unpitched:
                out.append("nh-slash")
                i += 1
                continue

            # Case 1: `<dur> [dot*] <step> <oct> [acc] nh-slash`
            if dur_idx is not None:
                note_slice = out[dur_idx:]
                dots = [t for t in note_slice[1:] if t == "dot"]
                other_mods = [
                    t
                    for k, t in enumerate(note_slice[1:], start=1)
                    if t != "dot"
                    and t not in _STEP_SET
                    and t not in _ACC_SET
                    and not (t.lstrip("-").isdigit() and k > 0 and note_slice[k - 1] in _STEP_SET)
                ]
                out = out[:dur_idx] + ["unpitched", note_slice[0]] + dots + ["B", "4", "nh-slash"] + other_mods
                total_rewrites += 1
                i += 1
                continue

            # Case 2: `nh-slash [dot*] <step> <oct> [acc]` (prefix style)
            j_fwd = i + 1
            dots_fwd: List[str] = []
            while j_fwd < n and toks[j_fwd] == "dot":
                dots_fwd.append("dot")
                j_fwd += 1
            if j_fwd + 1 < n and toks[j_fwd] in _STEP_SET and toks[j_fwd + 1].lstrip("-").isdigit():
                j_fwd += 2
                if j_fwd < n and toks[j_fwd] in _ACC_SET:
                    j_fwd += 1
                out.extend(["unpitched", "quarter"] + dots_fwd + ["B", "4", "nh-slash"])
                total_rewrites += 1
                i = j_fwd
                continue

            out.append("nh-slash")
            i += 1
        lines_out.append(" ".join(out))
    return "\n".join(lines_out) + ("\n" if bk.endswith("\n") else ""), total_rewrites


def sanitize_manifest(
    in_path: pathlib.Path,
    out_path: Optional[pathlib.Path],
    sanitized_bekern_dir: pathlib.Path,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    file_cache: Dict[str, Tuple[str, bool, Optional[str]]] = {}
    total_rows = 0
    rows_with_nh_slash = 0
    rows_sanitized = 0
    total_note_rewrites = 0
    residual_leaks = 0

    if not dry_run and out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sanitized_bekern_dir.mkdir(parents=True, exist_ok=True)
        tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
        fh_out = tmp_out.open("w", encoding="utf-8")
    else:
        tmp_out = None
        fh_out = None

    try:
        with in_path.open("r", encoding="utf-8") as fh_in:
            for line in fh_in:
                line_s = line.strip()
                if not line_s:
                    continue
                total_rows += 1
                row = json.loads(line_s)
                bks = row.get("bekerns") or []
                row_changed = False
                row_has_slash = False
                new_bks: List[str] = []
                for bp in bks:
                    if not isinstance(bp, str):
                        new_bks.append(bp)
                        continue
                    is_path = (
                        "\n" not in bp
                        and len(bp) < 512
                        and (bp.lower().endswith(".bekern") or bp.lower().endswith(".txt"))
                        and ("<schema:" not in bp and "clef-" not in bp)
                    )
                    if is_path:
                        cached = file_cache.get(bp)
                        if cached is None:
                            p = pathlib.Path(bp)
                            raw_txt = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
                            san_txt, n_rw = sanitize_nh_slash_bekern(raw_txt)
                            if n_rw > 0:
                                assert not v5.has_pitched_nh_slash_leak(san_txt), f"Residual leak in {bp}"
                                h = hashlib.sha1(bp.encode("utf-8")).hexdigest()[:10]
                                dst = sanitized_bekern_dir / f"{p.stem}_{h}{p.suffix}"
                                if not dry_run:
                                    dst.write_text(san_txt, encoding="utf-8")
                                cached = (san_txt, True, str(dst))
                                total_note_rewrites += n_rw
                            else:
                                cached = (raw_txt, False, None)
                            file_cache[bp] = cached
                        txt_after, changed, dst_path = cached
                        if "nh-slash" in txt_after:
                            row_has_slash = True
                        if v5.has_pitched_nh_slash_leak(txt_after):
                            residual_leaks += 1
                        if changed and dst_path is not None:
                            row_changed = True
                            new_bks.append(dst_path)
                        else:
                            new_bks.append(bp)
                    else:
                        san_txt, n_rw = sanitize_nh_slash_bekern(bp)
                        if "nh-slash" in san_txt:
                            row_has_slash = True
                        if v5.has_pitched_nh_slash_leak(san_txt):
                            residual_leaks += 1
                        if n_rw > 0:
                            row_changed = True
                            total_note_rewrites += n_rw
                        new_bks.append(san_txt)

                if row_has_slash:
                    rows_with_nh_slash += 1
                if row_changed:
                    rows_sanitized += 1
                    row = dict(row)
                    row["bekerns"] = new_bks
                if fh_out is not None:
                    fh_out.write(json.dumps(row, ensure_ascii=False) + "\n")
    finally:
        if fh_out is not None:
            fh_out.close()

    if tmp_out is not None and out_path is not None:
        tmp_out.replace(out_path)

    return {
        "input": str(in_path),
        "output": str(out_path) if (out_path and not dry_run) else None,
        "dry_run": bool(dry_run),
        "total_rows": total_rows,
        "rows_with_nh_slash": rows_with_nh_slash,
        "rows_sanitized": rows_sanitized,
        "total_note_rewrites": total_note_rewrites,
        "residual_nh_slash_pitched_leaks": residual_leaks,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Surgical sanitizer for P0 nh_slash_pitched_leak rows.")
    ap.add_argument("--input", required=True, help="Input JSONL manifest")
    ap.add_argument("--out", default="", help="Output sanitized JSONL manifest")
    ap.add_argument(
        "--sanitized-bekern-dir",
        default=r"D:\tmp\iter26_clean_nhslash_bekerns",
        help="Directory for sanitized .bekern files",
    )
    ap.add_argument("--dry-run", action="store_true", help="Report counts without writing files")
    args = ap.parse_args(argv)

    summary = sanitize_manifest(
        pathlib.Path(args.input),
        pathlib.Path(args.out) if args.out else None,
        pathlib.Path(args.sanitized_bekern_dir),
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["residual_nh_slash_pitched_leaks"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

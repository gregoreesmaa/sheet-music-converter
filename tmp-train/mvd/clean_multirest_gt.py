#!/usr/bin/env python3
"""Clean poisoned `<multirest>` GT sidecars into a new sidecar directory and JSONL manifest.

NEVER mutates the input manifest or any existing sidecar files on disk.
Identifies every row whose `bekerns` (or `bekern`) sidecars contain uncollapsed
multirest tails, inline `bar-rest`/pure-rest tokens, or degenerate `multirest-1`,
canonicalizes them via `bekern_canon.canonicalize_bekern_text`, writes the cleaned
sidecars into `--sidecar-dir`, and writes a new JSONL manifest at `--output`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

from bekern_canon import (  # noqa: E402
    canonicalize_bekern_text,
    detect_multirest_hygiene_violations,
)


def _is_file_path_str(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip()
    if not s or "\n" in s or "\r" in s or len(s) > 512:
        return False
    low = s.lower()
    return low.endswith(".txt") or low.endswith(".bekern")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def clean_manifest_multirest_gt(
    input_jsonl: Path,
    output_jsonl: Path,
    sidecar_dir: Path,
    *,
    verify: bool = True,
) -> dict[str, Any]:
    """Clean all multirest-poisoned sidecars referenced by `input_jsonl`.

    Returns a summary dictionary with exact counts of rows, sidecars, violations,
    and post-clean verification results.
    """
    in_resolved = input_jsonl.resolve()
    out_resolved = output_jsonl.resolve()
    if in_resolved == out_resolved:
        raise ValueError(f"Refusing to overwrite input manifest in place: {in_resolved}")

    sidecar_dir.mkdir(parents=True, exist_ok=True)
    sidecar_dir_resolved = sidecar_dir.resolve()

    # Cache: orig_path_str -> (was_poisoned, new_path_str, cleaned_text, violations_before)
    file_cache: dict[str, tuple[bool, str, str, dict[str, int]]] = {}

    def process_sidecar_path(orig_path_str: str) -> tuple[bool, str, str, dict[str, int]]:
        cached = file_cache.get(orig_path_str)
        if cached is not None:
            return cached

        p = Path(orig_path_str)
        if not p.is_file():
            res = (False, orig_path_str, "", {"multirest_eq1": 0, "multirest_inline_bar_rest": 0, "multirest_uncollapsed_tail": 0})
            file_cache[orig_path_str] = res
            return res

        raw_text = p.read_text(encoding="utf-8", errors="replace")
        if "multirest" not in raw_text:
            res = (False, orig_path_str, raw_text, {"multirest_eq1": 0, "multirest_inline_bar_rest": 0, "multirest_uncollapsed_tail": 0})
            file_cache[orig_path_str] = res
            return res

        viols = detect_multirest_hygiene_violations(raw_text)
        total_v = viols["multirest_eq1"] + viols["multirest_inline_bar_rest"] + viols["multirest_uncollapsed_tail"]
        if total_v == 0:
            res = (False, orig_path_str, raw_text, viols)
            file_cache[orig_path_str] = res
            return res

        cleaned = canonicalize_bekern_text(raw_text)
        # Verify cleaned text is idempotent and has 0 multirest violations
        post_viols = detect_multirest_hygiene_violations(cleaned)
        if sum(post_viols.values()) != 0:
            raise RuntimeError(
                f"Post-clean multirest violation persisted for {orig_path_str}: {post_viols}"
            )
        if canonicalize_bekern_text(cleaned) != cleaned:
            raise RuntimeError(f"Post-clean bekern_canon non-idempotent for {orig_path_str}")

        h = hashlib.sha1(f"{orig_path_str}\n{cleaned}".encode("utf-8")).hexdigest()
        dest = sidecar_dir_resolved / h[:2] / f"{h}.txt"
        if dest.resolve() == p.resolve():
            raise ValueError(f"Refusing to overwrite original sidecar in place: {p}")
        if not dest.exists():
            _atomic_write_text(dest, cleaned)

        res = (True, str(dest), cleaned, viols)
        file_cache[orig_path_str] = res
        return res

    total_rows = 0
    rows_with_multirest = 0
    rows_cleaned = 0
    rows_with_inline_violation = 0
    rows_with_tail_violation = 0
    rows_with_eq1_violation = 0
    sidecar_files_written: set[str] = set()
    poisoned_unique_sidecars: set[str] = set()
    cleaned_rows_sample: list[str] = []

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_jsonl.with_suffix(output_jsonl.suffix + f".{os.getpid()}.tmp")

    try:
        with input_jsonl.open("r", encoding="utf-8") as fin, tmp_out.open("w", encoding="utf-8") as fout:
            for raw_line in fin:
                line = raw_line.strip()
                if not line:
                    continue
                total_rows += 1
                row = json.loads(line)
                row_changed = False
                row_has_mr = False
                row_inline = 0
                row_tail = 0
                row_eq1 = 0

                bks = row.get("bekerns")
                if isinstance(bks, list):
                    new_bks: list[Any] = []
                    resolved_texts: list[str] = []
                    for entry in bks:
                        if _is_file_path_str(entry):
                            was_poisoned, new_path, txt, viols = process_sidecar_path(entry)
                            if "multirest" in txt:
                                row_has_mr = True
                            if was_poisoned:
                                row_changed = True
                                poisoned_unique_sidecars.add(entry)
                                sidecar_files_written.add(new_path)
                                row_inline += viols["multirest_inline_bar_rest"]
                                row_tail += viols["multirest_uncollapsed_tail"]
                                row_eq1 += viols["multirest_eq1"]
                            new_bks.append(new_path)
                            resolved_texts.append(txt)
                        elif isinstance(entry, str) and "multirest" in entry:
                            row_has_mr = True
                            viols = detect_multirest_hygiene_violations(entry)
                            if sum(viols.values()) > 0:
                                cleaned = canonicalize_bekern_text(entry)
                                post_viols = detect_multirest_hygiene_violations(cleaned)
                                if sum(post_viols.values()) != 0:
                                    raise RuntimeError(
                                        f"Post-clean multirest violation persisted for inline bekerns on row {total_rows}: {post_viols}"
                                    )
                                row_changed = True
                                row_inline += viols["multirest_inline_bar_rest"]
                                row_tail += viols["multirest_uncollapsed_tail"]
                                row_eq1 += viols["multirest_eq1"]
                                new_bks.append(cleaned)
                                resolved_texts.append(cleaned)
                            else:
                                new_bks.append(entry)
                                resolved_texts.append(entry)
                        else:
                            new_bks.append(entry)
                            resolved_texts.append(str(entry) if isinstance(entry, str) else "")

                    if row_changed:
                        row["bekerns"] = new_bks
                        if "n_tokens" in row:
                            row["n_tokens"] = sum(len(t.split()) for t in resolved_texts if t)
                        if "bekern_sha256" in row:
                            joined = "\n".join(resolved_texts)
                            row["bekern_sha256"] = hashlib.sha256(joined.encode("utf-8")).hexdigest()

                # Also check optional single `bekern` field (file path OR inline text)
                bk_single = row.get("bekern")
                single_changed = False
                single_text = ""
                if _is_file_path_str(bk_single):
                    was_poisoned, new_path, txt, viols = process_sidecar_path(bk_single)
                    single_text = txt
                    if "multirest" in txt:
                        row_has_mr = True
                    if was_poisoned:
                        row_changed = True
                        single_changed = True
                        row["bekern"] = new_path
                        poisoned_unique_sidecars.add(bk_single)
                        sidecar_files_written.add(new_path)
                        row_inline += viols["multirest_inline_bar_rest"]
                        row_tail += viols["multirest_uncollapsed_tail"]
                        row_eq1 += viols["multirest_eq1"]
                elif isinstance(bk_single, str) and "multirest" in bk_single:
                    row_has_mr = True
                    viols = detect_multirest_hygiene_violations(bk_single)
                    if sum(viols.values()) > 0:
                        cleaned = canonicalize_bekern_text(bk_single)
                        post_viols = detect_multirest_hygiene_violations(cleaned)
                        if sum(post_viols.values()) != 0:
                            raise RuntimeError(
                                f"Post-clean multirest violation persisted for inline bekern on row {total_rows}: {post_viols}"
                            )
                        row_changed = True
                        single_changed = True
                        row["bekern"] = cleaned
                        single_text = cleaned
                        row_inline += viols["multirest_inline_bar_rest"]
                        row_tail += viols["multirest_uncollapsed_tail"]
                        row_eq1 += viols["multirest_eq1"]
                    else:
                        single_text = bk_single

                if single_changed and not isinstance(bks, list):
                    if "n_tokens" in row:
                        row["n_tokens"] = len(single_text.split()) if single_text else 0
                    if "bekern_sha256" in row:
                        row["bekern_sha256"] = hashlib.sha256(single_text.encode("utf-8")).hexdigest()

                if row_has_mr:
                    rows_with_multirest += 1
                if row_changed:
                    rows_cleaned += 1
                    if row_inline > 0:
                        rows_with_inline_violation += 1
                    if row_tail > 0:
                        rows_with_tail_violation += 1
                    if row_eq1 > 0:
                        rows_with_eq1_violation += 1
                    if len(cleaned_rows_sample) < 10:
                        cleaned_rows_sample.append(str(row.get("work_id") or row.get("image") or f"row_{total_rows}"))
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                else:
                    fout.write(line + "\n")

        tmp_out.replace(output_jsonl)
    except BaseException:
        try:
            if tmp_out.exists():
                tmp_out.unlink()
        except OSError:
            pass
        raise

    post_verify: dict[str, int] = {
        "verified_rows": 0,
        "remaining_poisoned_rows": 0,
        "remaining_inline_bar_rest": 0,
        "remaining_uncollapsed_tail": 0,
        "remaining_eq1": 0,
    }
    if verify:
        verify_cache: dict[str, dict[str, int]] = {}
        with output_jsonl.open("r", encoding="utf-8") as fin:
            for raw_line in fin:
                line = raw_line.strip()
                if not line:
                    continue
                post_verify["verified_rows"] += 1
                row = json.loads(line)
                row_bad = False
                verify_entries: list[Any] = list(row.get("bekerns") or [])
                if row.get("bekern") is not None:
                    verify_entries.append(row.get("bekern"))
                for entry in verify_entries:
                    if _is_file_path_str(entry):
                        v = verify_cache.get(entry)
                        if v is None:
                            p = Path(entry)
                            txt = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
                            v = detect_multirest_hygiene_violations(txt)
                            verify_cache[entry] = v
                    elif isinstance(entry, str):
                        v = detect_multirest_hygiene_violations(entry)
                    else:
                        continue
                    if sum(v.values()) > 0:
                        row_bad = True
                        post_verify["remaining_inline_bar_rest"] += v["multirest_inline_bar_rest"]
                        post_verify["remaining_uncollapsed_tail"] += v["multirest_uncollapsed_tail"]
                        post_verify["remaining_eq1"] += v["multirest_eq1"]
                if row_bad:
                    post_verify["remaining_poisoned_rows"] += 1

    return {
        "input_jsonl": str(input_jsonl),
        "output_jsonl": str(output_jsonl),
        "sidecar_dir": str(sidecar_dir),
        "total_rows": total_rows,
        "rows_with_multirest": rows_with_multirest,
        "rows_cleaned": rows_cleaned,
        "rows_with_inline_violation": rows_with_inline_violation,
        "rows_with_tail_violation": rows_with_tail_violation,
        "rows_with_eq1_violation": rows_with_eq1_violation,
        "unique_poisoned_sidecars": len(poisoned_unique_sidecars),
        "unique_cleaned_sidecars_written": len(sidecar_files_written),
        "cleaned_rows_sample": cleaned_rows_sample,
        "post_verify": post_verify,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Clean poisoned multirest GT sidecars without mutating originals.")
    ap.add_argument("--input", required=True, type=Path, help="Input JSONL manifest path (read-only)")
    ap.add_argument("--output", required=True, type=Path, help="Output JSONL manifest path (must differ from --input)")
    ap.add_argument("--sidecar-dir", required=True, type=Path, help="New directory for cleaned canonical sidecars")
    ap.add_argument("--report", type=Path, default=None, help="Optional path to write JSON summary report")
    ap.add_argument("--no-verify", action="store_true", help="Skip post-write verification pass")
    args = ap.parse_args(argv)

    summary = clean_manifest_multirest_gt(
        args.input,
        args.output,
        args.sidecar_dir,
        verify=not args.no_verify,
    )
    print(json.dumps(summary, indent=2))
    if args.report is not None:
        _atomic_write_text(args.report, json.dumps(summary, indent=2) + "\n")
    if summary["post_verify"]["remaining_poisoned_rows"] > 0:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

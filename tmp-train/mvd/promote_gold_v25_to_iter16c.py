#!/usr/bin/env python3
"""Strict 0-FP / 0-OOV / 0-Eval-Overlap Promotion & Auto-Merge into iter16c_ready.jsonl.

Takes newly sliced GOLD manifest(s) from D:\\tmp\\hw-gold-v25-promoted\\ (from
modelfree_slicer.py v2.4+), runs:
  1. bekern_canon canonicalization on every system file (atomic rewrite),
  2. Strict 0-OOV check against web/models/iter15/vocab.json,
  3. Strict 0-eval-overlap check:
     - EvalLeakageGuard (slug/title/composer/RISM-ID against suite31_hw + NorthStar v0.1/v0.2)
     - 64-token content window exact-match check against ALL eval GT files on disk
       (suite31_hw + NorthStar v0.1/v0.2 + any cached GT bekern/musicxml files)
  4. Deduplication against existing rows in D:\\tmp\\uni_fullpage_iter16c_ready.jsonl
     (by page_stem, orig_image_path, and full-page bekern SHA-256),
  5. Atomic merge into D:\\tmp\\uni_fullpage_iter16c_ready.jsonl + update of
     D:\\tmp\\uni_fullpage_iter16c_ready_stats.json (leaving iter16b_ready untouched!).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Sequence, Set, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import bekern_canon  # noqa: E402
import modelfree_slicer as mfs  # noqa: E402

VOCAB_JSON = REPO_ROOT / "web" / "models" / "iter15" / "vocab.json"
ASER_BIN = (
    REPO_ROOT
    / "converter"
    / "assembly-serialize"
    / "target"
    / "release"
    / "assembly-serialize.exe"
)
ITER16C_MANIFEST = Path(r"D:\tmp\uni_fullpage_iter16c_ready.jsonl")
ITER16C_STATS = Path(r"D:\tmp\uni_fullpage_iter16c_ready_stats.json")

EVAL_GT_DIRS = [
    REPO_ROOT / "data-gen" / "score-corpus" / "suite31",
    Path(r"D:\tmp\northstar-eval-pack"),
    Path(r"D:\tmp\northstar-eval-pack-v0.2"),
    Path(r"D:\tmp\omr-northstar-hf-v0.1"),
]


def load_iter15_vocab(vocab_path: Path = VOCAB_JSON) -> Set[str]:
    d = json.loads(vocab_path.read_text(encoding="utf-8"))
    v = d.get("vocab", d)
    if isinstance(v, dict):
        return set(v.keys())
    if isinstance(v, list):
        return set(v)
    raise ValueError(f"Unrecognized vocab format in {vocab_path}")


def _content_tokens(toks: Sequence[str]) -> List[str]:
    skip = {"<sys>", "<staff>", "<bos>", "<eos>", "<pad>"}
    return [t for t in toks if t not in skip]


def _extract_64tok_windows(toks: Sequence[str], win: int = 64, step: int = 8) -> Set[str]:
    ct = _content_tokens(toks)
    if len(ct) < win:
        return set()
    out: Set[str] = set()
    for i in range(0, len(ct) - win + 1, step):
        out.add(" ".join(ct[i : i + win]))
    return out


def build_eval_64tok_index(
    eval_dirs: Sequence[Path] = EVAL_GT_DIRS,
    aser_bin: Path = ASER_BIN,
) -> Tuple[Set[str], int]:
    """Index 64-token content windows from all eval GT files (.txt bekern & .musicxml/.xml)."""
    windows: Set[str] = set()
    gt_files: List[Path] = []
    for d in eval_dirs:
        if not d.is_dir():
            continue
        gt_files.extend(sorted(d.rglob("*-bekern.txt")))
        gt_files.extend(sorted(d.rglob("*.musicxml")))
        gt_files.extend(sorted(d.rglob("*.xml")))

    # Deduplicate by resolved path and skip non-GT XMLs (like container.xml)
    seen: Set[Path] = set()
    clean_files: List[Path] = []
    for p in gt_files:
        rp = p.resolve()
        if rp in seen:
            continue
        if p.name.lower() in ("container.xml", "pom.xml"):
            continue
        seen.add(rp)
        clean_files.append(p)

    with tempfile.TemporaryDirectory(prefix="eval_gt_idx_") as td:
        td_p = Path(td)
        for idx, p in enumerate(clean_files):
            if p.suffix.lower() == ".txt":
                toks = bekern_canon.canonicalize_bekern_tokens(
                    p.read_text(encoding="utf-8", errors="replace").split()
                )
                windows.update(_extract_64tok_windows(toks, win=64, step=4))
            else:
                # Convert MusicXML to bekern v2a
                if not aser_bin.is_file():
                    continue
                stem = f"ev_{idx}"
                r = subprocess.run(
                    [str(aser_bin), "bekern", "--v2", "--input", str(p), "--out", str(td_p), "--stem", stem],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if r.returncode == 0:
                    all_toks: List[str] = []
                    for bf in sorted(td_p.glob(f"{stem}*-bekern.txt")):
                        all_toks.extend(bf.read_text(encoding="utf-8", errors="replace").split())
                        bf.unlink(missing_ok=True)
                    if all_toks:
                        toks = bekern_canon.canonicalize_bekern_tokens(all_toks)
                        windows.update(_extract_64tok_windows(toks, win=64, step=4))
    return windows, len(clean_files)


def promote_and_merge(
    promoted_manifest: Path,
    *,
    source_tag: str = "rism_gold_modelfree_v2.5",
    iter16c_manifest: Path = ITER16C_MANIFEST,
    iter16c_stats: Path = ITER16C_STATS,
    dry_run: bool = False,
) -> Dict[str, Any]:
    vocab = load_iter15_vocab()
    guards = mfs.build_combined_leakage_guards()
    eval_windows, n_eval_gt = build_eval_64tok_index()

    raw_entries = [
        json.loads(l)
        for l in promoted_manifest.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    # Load existing iter16c_ready rows for dedup
    existing_rows = [
        json.loads(l)
        for l in iter16c_manifest.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    existing_stems: Set[str] = set()
    existing_imgs: Set[str] = set()
    existing_bk_hashes: Set[str] = set()
    for r in existing_rows:
        if r.get("page_stem"):
            existing_stems.add(str(r["page_stem"]))
        if r.get("image"):
            existing_imgs.add(str(r["image"]).replace("\\", "/").lower())
        if r.get("domain") == "real_hw_archival" and r.get("bekerns"):
            toks_all: List[str] = []
            for bp in r["bekerns"]:
                p = Path(bp)
                if p.is_file():
                    toks_all.extend(p.read_text(encoding="utf-8", errors="replace").split())
            if toks_all:
                existing_bk_hashes.add(hashlib.sha256(" ".join(toks_all).encode("utf-8")).hexdigest())

    accepted_new: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    oov_total = 0
    overlap_total = 0

    for e in raw_entries:
        stem = str(e.get("page_stem", ""))
        img_str = str(e.get("image", "")).replace("\\", "/")
        if not Path(img_str).is_file():
            rejected.append({"page_stem": stem, "reason": "missing_image"})
            continue

        # 1. Slug / metadata EvalLeakageGuard
        leaked, lreason = mfs.check_eval_overlap(e, guards)
        if leaked:
            overlap_total += 1
            rejected.append({"page_stem": stem, "reason": f"eval_leak_meta:{lreason}"})
            continue

        # 2. Canonicalize every system bekern file & check 0 OOV
        bk_paths = [str(bp).replace("\\", "/") for bp in e.get("bekerns", [])]
        if not bk_paths or not all(Path(bp).is_file() for bp in bk_paths):
            rejected.append({"page_stem": stem, "reason": "missing_bekerns"})
            continue

        page_toks: List[str] = []
        oov_toks: List[str] = []
        for bp in bk_paths:
            p = Path(bp)
            raw_toks = p.read_text(encoding="utf-8", errors="replace").split()
            canon_toks = bekern_canon.canonicalize_bekern_tokens(raw_toks)
            if not dry_run and canon_toks != raw_toks:
                mfs.atomic_write_text(p, " ".join(canon_toks) + "\n")
            for t in canon_toks:
                if t not in vocab:
                    oov_toks.append(t)
            page_toks.extend(canon_toks)

        if oov_toks:
            oov_total += len(oov_toks)
            rejected.append({"page_stem": stem, "reason": f"oov:{sorted(set(oov_toks))[:5]}"})
            continue

        # 3. 64-token content window eval overlap check
        cand_wins = _extract_64tok_windows(page_toks, win=64, step=1)
        if cand_wins & eval_windows:
            overlap_total += 1
            rejected.append({"page_stem": stem, "reason": "eval_leak_64tok_window"})
            continue

        # 4. Dedup against existing iter16c_ready.jsonl
        bk_hash = hashlib.sha256(" ".join(page_toks).encode("utf-8")).hexdigest()
        if stem in existing_stems or img_str.lower() in existing_imgs or bk_hash in existing_bk_hashes:
            rejected.append({"page_stem": stem, "reason": "duplicate_in_iter16c"})
            continue

        existing_stems.add(stem)
        existing_imgs.add(img_str.lower())
        existing_bk_hashes.add(bk_hash)

        grp = hashlib.md5(f"{source_tag}|{e.get('rism_id', stem)}".encode("utf-8")).hexdigest()
        row_out = {
            "image": img_str,
            "bekerns": bk_paths,
            "domain": "real_hw_archival",
            "bekern_version": str(e.get("bekern_version", "v2a")),
            "source": source_tag,
            "width": int(e.get("width", 0)),
            "height": int(e.get("height", 0)),
            "group": grp,
            "bekern_canon": True,
            "rism_id": str(e.get("rism_id", "")),
            "page_stem": stem,
        }
        accepted_new.append(row_out)

    merged_rows = existing_rows + accepted_new
    if not dry_run and accepted_new:
        payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in merged_rows) + "\n"
        mfs.atomic_write_text(iter16c_manifest, payload)

        # Update stats JSON
        stats = json.loads(iter16c_stats.read_text(encoding="utf-8")) if iter16c_stats.is_file() else {}
        stats[f"added_{source_tag}"] = stats.get(f"added_{source_tag}", 0) + len(accepted_new)
        stats["final_rows"] = len(merged_rows)
        stats["oov_new_rows"] = 0
        stats["eval_overlap_new_rows"] = 0
        stats["domain_counts"] = dict(sorted(Counter(r.get("domain", "") for r in merged_rows).items()))
        stats["domain_source_counts"] = dict(
            sorted(Counter(f"{r.get('domain', '')}|{r.get('source', '')}" for r in merged_rows).items())
        )
        mfs.atomic_write_text(iter16c_stats, json.dumps(stats, indent=2, ensure_ascii=False))

    report = {
        "promoted_manifest": str(promoted_manifest),
        "source_tag": source_tag,
        "eval_gt_files_indexed": n_eval_gt,
        "eval_64tok_windows": len(eval_windows),
        "input_rows": len(raw_entries),
        "merged_new_rows": len(accepted_new),
        "rejected_rows": len(rejected),
        "oov_total": oov_total,
        "overlap_total": overlap_total,
        "iter16c_final_rows": len(merged_rows),
        "dry_run": dry_run,
        "rejected": rejected,
    }
    print(json.dumps({k: v for k, v in report.items() if k != "rejected"}, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate & merge v2.5 GOLD pages into iter16c_ready.jsonl.")
    ap.add_argument("--promoted-manifest", type=Path, required=True)
    ap.add_argument("--source-tag", default="rism_gold_modelfree_v2.5")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    promote_and_merge(args.promoted_manifest, source_tag=args.source_tag, dry_run=args.dry_run)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Promote verified 18th-century SLUB Dresden handwritten Bach GOLD pages.

CPU-only utility:
  - Crops digital-library SLUB watermark footers cleanly without touching notation.
  - Converts MusicXML staff-1 Treble (G2) clefs to authentic 18th-century Soprano
    (C1) clefs while preserving exact sounding pitches.
  - Verifies every accepted modelfree_slicer GOLD page for:
      * 0 OOV tokens against web/models/iter15/vocab.json
      * Idempotent bekern_canon canonicalization
      * 0 eval overlap via EvalLeakageGuard + 64-token eval GT sliding-window check
  - Idempotently promotes verified entries into D:\\tmp\\uni_fullpage_commercial_clean.jsonl
    tagged domain="real_hw_archival", source="slub_bach_wtc_gold_v2.4", license="PDM-1.0".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import xml.etree.ElementTree as ET

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import bekern_canon  # noqa: E402
import modelfree_slicer as mfs  # noqa: E402

DEFAULT_VOCAB_PATH = REPO_ROOT / "web" / "models" / "iter15" / "vocab.json"
DEFAULT_COMMERCIAL_MANIFEST = Path(r"D:\tmp\uni_fullpage_commercial_clean.jsonl")
DEFAULT_EVAL_GT_DIRS = [
    REPO_ROOT / "data-gen" / "score-corpus" / "suite31",
    Path(r"D:\tmp\northstar-eval-pack"),
    Path(r"D:\tmp\northstar-eval-pack-v0.2"),
    Path(r"D:\tmp\omr-northstar-hf-v0.1"),
]


def crop_slub_footer(im: Image.Image) -> Image.Image:
    """Remove the uniform grey SLUB Dresden digital-library watermark footer bar."""
    arr = np.asarray(im.convert("L"))
    h, w = arr.shape
    y_cut = h
    for y in range(h - 1, int(h * 0.90), -1):
        row = arr[y, int(w * 0.2) : int(w * 0.8)]
        if row.size == 0:
            continue
        med = float(np.median(row))
        spread = float(np.percentile(row, 90) - np.percentile(row, 10))
        if 125.0 < med < 195.0 and spread < 25.0:
            y_cut = y
        elif y_cut < h and med < 60.0:
            y_cut = y
            break
    if y_cut < h - 15:
        return im.crop((0, 0, w, y_cut))
    return im


def convert_staff1_to_soprano_c1(src_xml: Path, dst_xml: Path) -> Path:
    """Convert staff-1 Treble (G2) clefs to Soprano (C1) clefs, keeping sounding pitches identical."""
    tree = ET.parse(src_xml)
    root = tree.getroot()
    for clef in root.iter("clef"):
        num = clef.attrib.get("number", "1")
        sign_el = clef.find("sign")
        line_el = clef.find("line")
        if num == "1" and sign_el is not None and sign_el.text == "G":
            sign_el.text = "C"
            if line_el is not None:
                line_el.text = "1"
            else:
                le = ET.SubElement(clef, "line")
                le.text = "1"
    dst_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst_xml, encoding="utf-8", xml_declaration=True)
    return dst_xml


def load_vocab_set(vocab_path: Path = DEFAULT_VOCAB_PATH) -> Set[str]:
    data = json.loads(vocab_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "vocab" in data:
        return set(str(t) for t in data["vocab"])
    if isinstance(data, list):
        return set(str(t) for t in data)
    raise ValueError(f"Unsupported vocab.json structure in {vocab_path}")


def collect_eval_64tok_windows(eval_dirs: Sequence[Path], window_size: int = 64) -> Set[Tuple[str, ...]]:
    """Collect 64-token sliding windows from all eval GT bekern files for leakage checking."""
    windows: Set[Tuple[str, ...]] = set()
    for d in eval_dirs:
        if not d.exists():
            continue
        for p in d.rglob("*.txt"):
            low = p.name.lower()
            if "pred" in low or "log" in low or "summary" in low:
                continue
            try:
                toks = p.read_text(encoding="utf-8", errors="replace").split()
            except Exception:
                continue
            if len(toks) < window_size:
                continue
            for i in range(0, len(toks) - window_size + 1, 8):
                windows.add(tuple(toks[i : i + window_size]))
    return windows


def check_64tok_overlap(tokens: Sequence[str], eval_windows: Set[Tuple[str, ...]], window_size: int = 64) -> bool:
    """Return True if any contiguous `window_size`-token slice appears in `eval_windows`."""
    if not eval_windows or len(tokens) < window_size:
        return False
    toks = tuple(tokens)
    for i in range(0, len(toks) - window_size + 1):
        if toks[i : i + window_size] in eval_windows:
            return True
    return False


def verify_and_promote_gold_manifest(
    gold_manifest_path: Path,
    target_manifest_path: Path = DEFAULT_COMMERCIAL_MANIFEST,
    *,
    vocab_path: Path = DEFAULT_VOCAB_PATH,
    eval_gt_dirs: Sequence[Path] = DEFAULT_EVAL_GT_DIRS,
    source_tag: str = "slub_bach_wtc_gold_v2.4",
    license_tag: str = "PDM-1.0",
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Canonicalize, verify (0 OOV, 0 leakage, 0 64-tok overlap), and promote GOLD entries."""
    vocab = load_vocab_set(vocab_path)
    guards = mfs.build_combined_leakage_guards()
    eval_windows = collect_eval_64tok_windows(eval_gt_dirs, window_size=64)

    raw_entries = [
        json.loads(line)
        for line in gold_manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    verified: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for entry in raw_entries:
        stem = str(entry.get("page_stem", ""))
        # 1. EvalLeakageGuard metadata check
        is_leak, leak_reason = mfs.check_eval_overlap(entry, guards)
        if is_leak:
            rejected.append({"page_stem": stem, "reason": f"eval_leak:{leak_reason}"})
            continue

        # 2. Canonicalize every system bekern, check 0 OOV, and check 64-token GT overlap
        bekern_paths = [Path(p) for p in entry.get("bekerns", [])]
        if not bekern_paths or not all(p.is_file() for p in bekern_paths):
            rejected.append({"page_stem": stem, "reason": "missing_bekern_file"})
            continue

        img_path = Path(str(entry.get("image", "")))
        if not img_path.is_file():
            rejected.append({"page_stem": stem, "reason": "missing_image_file"})
            continue

        oov_tokens: Set[str] = set()
        page_tokens: List[str] = []
        canon_texts: List[Tuple[Path, str]] = []
        canon_err = False
        for bp in bekern_paths:
            raw_txt = bp.read_text(encoding="utf-8")
            canon_txt = bekern_canon.canonicalize_bekern_text(raw_txt)
            # Verify idempotence
            if bekern_canon.canonicalize_bekern_text(canon_txt) != canon_txt:
                canon_err = True
                break
            toks = canon_txt.split()
            for t in toks:
                if t not in vocab:
                    oov_tokens.add(t)
            page_tokens.extend(toks)
            canon_texts.append((bp, canon_txt))

        if canon_err:
            rejected.append({"page_stem": stem, "reason": "bekern_canon_not_idempotent"})
            continue
        if oov_tokens:
            rejected.append({"page_stem": stem, "reason": f"oov:{sorted(oov_tokens)[:10]}"})
            continue
        if check_64tok_overlap(page_tokens, eval_windows, window_size=64):
            rejected.append({"page_stem": stem, "reason": "eval_64tok_gt_overlap"})
            continue

        # Persist canonicalized bekern files atomically
        if not dry_run:
            for bp, canon_txt in canon_texts:
                mfs.atomic_write_text(bp, canon_txt + ("\n" if not canon_txt.endswith("\n") else ""))

        work_id = str(entry.get("work_id") or stem)
        group_hash = hashlib.md5(work_id.encode("utf-8")).hexdigest()
        promoted_row = {
            "image": str(img_path).replace("\\", "/"),
            "bekerns": [str(bp).replace("\\", "/") for bp in bekern_paths],
            "domain": "real_hw_archival",
            "bekern_version": str(entry.get("bekern_version", "v2a")),
            "source": source_tag,
            "license": license_tag,
            "width": int(entry["width"]),
            "height": int(entry["height"]),
            "group": group_hash,
            "bekern_canon": True,
            "page_stem": stem,
            "rism_id": str(entry.get("rism_id", "")),
            "work_id": work_id,
            "title": str(entry.get("title", "")),
            "n_staves": int(entry.get("n_staves", 2)),
            "n_systems": int(entry.get("n_systems", len(bekern_paths))),
            "m_start": int(entry.get("m_start", 0)),
            "m_end": int(entry.get("m_end", 0)),
            "system_breaks": entry.get("system_breaks", []),
            "mean_score": float(entry.get("mean_score", 0.0)),
        }
        verified.append(promoted_row)

    # Idempotent merge into target_manifest_path (dedup by image path / page_stem)
    existing_rows: List[Dict[str, Any]] = []
    existing_keys: Set[str] = set()
    if target_manifest_path.is_file():
        for line in target_manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            existing_rows.append(r)
            existing_keys.add(str(r.get("image", "")).replace("\\", "/").lower())
            if r.get("page_stem"):
                existing_keys.add(f"{r.get('source', '')}::{r['page_stem']}".lower())

    added = 0
    skipped_dup = 0
    for row in verified:
        k_img = row["image"].lower()
        k_stem = f"{row['source']}::{row['page_stem']}".lower()
        if k_img in existing_keys or k_stem in existing_keys:
            skipped_dup += 1
            continue
        existing_rows.append(row)
        existing_keys.add(k_img)
        existing_keys.add(k_stem)
        added += 1

    if not dry_run and added > 0:
        out_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in existing_rows) + "\n"
        mfs.atomic_write_text(target_manifest_path, out_text)

    return {
        "input_count": len(raw_entries),
        "verified_count": len(verified),
        "rejected_count": len(rejected),
        "rejected": rejected,
        "added_to_manifest": added,
        "skipped_duplicate": skipped_dup,
        "target_manifest_total": len(existing_rows),
        "eval_windows_checked": len(eval_windows),
        "vocab_size": len(vocab),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Verify & promote SLUB Bach GOLD pages.")
    ap.add_argument(
        "--gold-manifest",
        type=Path,
        default=Path(r"D:\tmp\bach-slub-gold-v24\run_all_c1_v25\manifest.jsonl"),
    )
    ap.add_argument("--target-manifest", type=Path, default=DEFAULT_COMMERCIAL_MANIFEST)
    ap.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB_PATH)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    res = verify_and_promote_gold_manifest(
        args.gold_manifest,
        args.target_manifest,
        vocab_path=args.vocab,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

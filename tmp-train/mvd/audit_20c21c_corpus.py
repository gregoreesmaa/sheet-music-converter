#!/usr/bin/env python3
"""Unified 20c-21c Handwritten Corpus Provenance, Dedup & Style-Split Auditor (CPU-only).

Scans all 4 subdirectories of ``D:\\tmp\\hw-corpus-20c21c\\``:
  - ``early20c_modernist``
  - ``folk_choral_jazz``
  - ``contemporary_21c``
  - ``stage_salon_pedagogy``

Performs:
  1. Strict commercial provenance verification: rejects any record containing
     ``CC-BY-NC``, ``BY-ND``/``ND``, ``InC``/``In-Copyright``, ``Gallica``/BnF,
     ``CVC-MUSCIMA``, ``All Rights Reserved``, or ``hw-mozart-k458``.
  2. Exact SHA-256 and perceptual 64-bit dHash deduplication (Hamming distance
     <= ``--dhash-max-dist``) against ``D:\\tmp\\hw-corpus-50k\\``, all eval suites
     (``suite31_hw``, ``suite31``, ``gate20``, ``NorthStar``, ``hw-mozart-k458``),
     and within ``hw-corpus-20c21c`` itself.
  3. Writes unified ``D:\\tmp\\hw-corpus-20c21c\\verified_20c21c_index.jsonl`` and
     a style-diversity + provenance summary JSON
     (``D:\\tmp\\hw-corpus-20c21c\\audit_20c21c_summary.json``).
  4. Optional ``--gen-modern-synth N`` mode to generate ``N`` clean commercial-safe
     modern 20c/21c labeled synthetic pages via ``hw_score_sim.modern_presets``.

Strictly CPU-only: ``CUDA_VISIBLE_DEVICES=""`` is enforced at import time.
"""

from __future__ import annotations

import os

# Hard-disable CUDA/GPU before any library can inspect devices (CPU-only).
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
HW_SCORE_SIM_SRC = Path(r"C:\Users\grego\projects\hw-score-sim\src")

DEFAULT_CORPUS_ROOT = Path(r"D:\tmp\hw-corpus-20c21c")
DEFAULT_CORPUS_50K = Path(r"D:\tmp\hw-corpus-50k")
DEFAULT_SCORE_DIR = REPO_ROOT / "data-gen" / "score-corpus" / "renders"

CORPUS_SUBDIRS: Tuple[str, ...] = (
    "early20c_modernist",
    "folk_choral_jazz",
    "contemporary_21c",
    "stage_salon_pedagogy",
)

IMG_EXTS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp")

DEFAULT_EVAL_MANIFESTS: Tuple[Path, ...] = (
    REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json",
    REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_manifest.json",
    REPO_ROOT / "data-gen" / "score-corpus" / "gate20" / "gate_manifest.json",
    Path(r"D:\tmp\omr-northstar-hf-v0.1\manifest.json"),
    Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json"),
    Path(r"D:\tmp\northstar-eval-pack\manifest.json"),
)

# ---------------------------------------------------------------------------
# Strict commercial provenance & quarantine rules
# ---------------------------------------------------------------------------

FORBIDDEN_LICENSE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("cc_by_nc", re.compile(r"\bcc[-_ ]?by[-_ ]?nc\b|\bby[-_ ]?nc\b|\bnoc[-_ ]?nc\b", re.I)),
    ("non_commercial", re.compile(r"non[-_ ]?commercial|\bnc[-_ ]?(?:sa|nd|4\.0|3\.0|2\.0|1\.0)\b", re.I)),
    ("no_derivatives", re.compile(r"\bcc[-_ ]?by[-_ ]?nd\b|\bby[-_ ]?nd\b|\bno[-_ ]?derivatives\b|\bnc[-_ ]?nd\b", re.I)),
    ("in_copyright", re.compile(r"rightsstatements\.org/vocab/inc/|\bin[-_ ]?copyright\b|\binc\b", re.I)),
    ("gallica_bnf", re.compile(r"\bgallica\b|gallica\.bnf\.fr", re.I)),
    ("cvc_muscima", re.compile(r"cvc[-_ ]?muscima|\bmuscima\b", re.I)),
    ("all_rights_reserved", re.compile(r"all\s+rights\s+reserved|urheberrecht|\brestricted\b", re.I)),
)

FORBIDDEN_EVAL_STEM_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"hw[-_ ]?mozart[-_ ]?k458", re.I),
    re.compile(r"mozart[-_ ]?k458", re.I),
)


def check_commercial_provenance(record: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """Return ``(ok, violation_reason)`` for commercial-safe provenance.

    Scans license, rights, source, archive, URL, and path fields for any
    forbidden NC/ND/InC/Gallica/CVC-MUSCIMA marker.
    """
    fields_to_check = (
        "license",
        "rights",
        "rights_uri",
        "source",
        "archive",
        "url",
        "image_url",
        "manifest_url",
        "image_path",
        "path",
        "corpus",
        "notes",
    )
    haystack_parts: List[str] = []
    for k in fields_to_check:
        v = record.get(k)
        if v is not None:
            haystack_parts.append(str(v))
    meta = record.get("metadata")
    if isinstance(meta, dict):
        for k in fields_to_check:
            v = meta.get(k)
            if v is not None:
                haystack_parts.append(str(v))
    haystack = " | ".join(haystack_parts)

    for tag, pat in FORBIDDEN_LICENSE_PATTERNS:
        if pat.search(haystack):
            return False, tag
    return True, None


def is_forbidden_eval_stem(text: str) -> bool:
    """Return True if ``text`` matches a quarantined eval work like hw-mozart-k458."""
    return any(pat.search(text) for pat in FORBIDDEN_EVAL_STEM_PATTERNS)


# ---------------------------------------------------------------------------
# Fast SHA-256 & 64-bit dHash (CPU-only)
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_dhash_64(img: Image.Image) -> int:
    """Compute a 64-bit horizontal difference hash (9x8 grayscale)."""
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return bits


def hamming_distance_64(a: int, b: int) -> int:
    """Bitwise Hamming distance between two 64-bit integers."""
    return (int(a) ^ int(b)).bit_count()


def inspect_image(path: Path) -> Optional[Tuple[str, int, int, int]]:
    """Return ``(sha256_hex, dhash_int, width, height)`` or ``None`` if unreadable."""
    if not path.is_file():
        return None
    try:
        digest = sha256_file(path)
        with Image.open(path) as im:
            im.load()
            w, h = im.size
            if w < 16 or h < 16:
                return None
            dh = compute_dhash_64(im)
        return digest, dh, int(w), int(h)
    except Exception:
        return None


class DHashIndex:
    """Fast 64-bit dHash index using 4x16-bit pigeonhole buckets for <=3..6 bit lookup."""

    def __init__(self, max_dist: int = 4) -> None:
        self.max_dist = max(0, int(max_dist))
        self._all_hashes: List[int] = []
        self._meta: List[str] = []
        self._buckets: Tuple[Dict[int, List[int]], ...] = ({}, {}, {}, {})

    def __len__(self) -> int:
        return len(self._all_hashes)

    def add(self, dhash: int, label: str) -> None:
        idx = len(self._all_hashes)
        dh = int(dhash)
        self._all_hashes.append(dh)
        self._meta.append(label)
        for shift, bmap in zip((0, 16, 32, 48), self._buckets):
            key = (dh >> shift) & 0xFFFF
            bmap.setdefault(key, []).append(idx)

    def find_match(self, dhash: int) -> Optional[Tuple[str, int]]:
        """Return ``(matched_label, hamming_dist)`` if any indexed hash is within ``max_dist``."""
        dh = int(dhash)
        if not self._all_hashes:
            return None
        # Pigeonhole principle guarantees exact match on >=1 of 4 16-bit bands when max_dist <= 3.
        # For max_dist >= 4, check bucket candidates first, then fall back to vectorized scan if needed.
        checked: Set[int] = set()
        best: Optional[Tuple[str, int]] = None
        for shift, bmap in zip((0, 16, 32, 48), self._buckets):
            key = (dh >> shift) & 0xFFFF
            for idx in bmap.get(key, ()):
                if idx in checked:
                    continue
                checked.add(idx)
                dist = hamming_distance_64(dh, self._all_hashes[idx])
                if dist <= self.max_dist:
                    if best is None or dist < best[1]:
                        best = (self._meta[idx], dist)
                        if dist == 0:
                            return best
        if best is not None or self.max_dist <= 3:
            return best
        # Exact fallback scan for max_dist >= 4 when all 4 bands differ by >=1 bit
        for idx, h_val in enumerate(self._all_hashes):
            if idx in checked:
                continue
            dist = hamming_distance_64(dh, h_val)
            if dist <= self.max_dist:
                if best is None or dist < best[1]:
                    best = (self._meta[idx], dist)
        return best


# ---------------------------------------------------------------------------
# Reference index builders (50k corpus + eval suites)
# ---------------------------------------------------------------------------


def _extract_paths_and_stems_from_json(obj: Any, base_dir: Path) -> Tuple[List[Path], Set[str]]:
    """Recursively collect image paths and normalized stems from an eval manifest JSON."""
    paths: List[Path] = []
    stems: Set[str] = set()

    def _visit(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(v, str):
                    kl = k.lower()
                    if any(tok in kl for tok in ("image", "img", "png", "jpg", "photo", "clean", "path", "file")):
                        p = Path(v)
                        cand = p if p.is_absolute() else (base_dir / p)
                        if cand.suffix.lower() in IMG_EXTS:
                            if cand.is_file():
                                paths.append(cand)
                            stems.add(cand.stem.lower())
                    elif kl in ("stem", "id", "piece", "piece_id", "name", "work_id"):
                        if len(v.strip()) >= 4:
                            stems.add(v.strip().lower())
                else:
                    _visit(v)
        elif isinstance(node, list):
            for item in node:
                _visit(item)

    _visit(obj)
    return paths, stems


def load_eval_reference(
    eval_manifests: Sequence[Path],
    dhash_max_dist: int = 4,
) -> Tuple[Set[str], DHashIndex, Set[str]]:
    """Build ``(sha256_set, dhash_index, stem_set)`` across all configured eval suites."""
    sha_set: Set[str] = set()
    dhash_idx = DHashIndex(max_dist=dhash_max_dist)
    stems: Set[str] = {"hw-mozart-k458", "mozart-k458"}
    seen_files: Set[Path] = set()

    for mf in eval_manifests:
        if not mf.is_file():
            continue
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        paths, mf_stems = _extract_paths_and_stems_from_json(data, mf.parent)
        stems.update(mf_stems)
        for p in paths:
            rp = p.resolve()
            if rp in seen_files:
                continue
            seen_files.add(rp)
            info = inspect_image(rp)
            if info is not None:
                sha_set.add(info[0])
                dhash_idx.add(info[1], f"eval:{mf.stem}:{rp.name}")

    return sha_set, dhash_idx, stems


def load_corpus_50k_reference(
    corpus_50k_root: Path,
    dhash_max_dist: int = 4,
) -> Tuple[Set[str], DHashIndex]:
    """Load SHA-256 and dHash references from ``D:\\tmp\\hw-corpus-50k\\``."""
    sha_set: Set[str] = set()
    dhash_idx = DHashIndex(max_dist=dhash_max_dist)
    if not corpus_50k_root.exists():
        return sha_set, dhash_idx

    # Fast path: read precomputed sha256/dhash from any manifest*.jsonl inside 50k root
    indexed_paths: Set[Path] = set()
    for mf in sorted(corpus_50k_root.rglob("*.jsonl")):
        try:
            with mf.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(row, dict):
                        continue
                    sha_v = row.get("sha256")
                    dh_v = row.get("dhash") or row.get("dhash_hex")
                    raw_p = row.get("image_path") or row.get("path") or row.get("local_path")
                    if raw_p:
                        p = Path(raw_p)
                        if not p.is_absolute():
                            p = mf.parent / p
                        indexed_paths.add(p)
                    if isinstance(sha_v, str) and len(sha_v) == 64:
                        sha_set.add(sha_v.lower())
                    if dh_v is not None:
                        try:
                            dh_int = int(dh_v, 16) if isinstance(dh_v, str) else int(dh_v)
                            dhash_idx.add(dh_int, f"50k:{raw_p or mf.name}")
                        except Exception:
                            pass
        except Exception:
            continue

    # If a 50k manifest had image paths without precomputed hashes, hash them on CPU
    for p in sorted(indexed_paths):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            info = inspect_image(p)
            if info is not None:
                sha_set.add(info[0])
                dhash_idx.add(info[1], f"50k:{p.name}")

    return sha_set, dhash_idx


# ---------------------------------------------------------------------------
# Discovery of records in D:\tmp\hw-corpus-20c21c\<subdir>
# ---------------------------------------------------------------------------


def _resolve_record_image(row: Dict[str, Any], base_dir: Path) -> Optional[Path]:
    for key in ("image_path", "local_path", "path", "file", "filename"):
        v = row.get(key)
        if not v:
            continue
        p = Path(str(v))
        if p.is_file():
            return p
        cand = base_dir / p
        if cand.is_file():
            return cand
    return None


def discover_subdir_records(subdir_path: Path, subdir_name: str) -> List[Tuple[Path, Dict[str, Any]]]:
    """Discover all ``(image_path, metadata_dict)`` pairs in one 20c-21c corpus subdir."""
    if not subdir_path.exists():
        return []

    records: List[Tuple[Path, Dict[str, Any]]] = []
    seen_paths: Set[Path] = set()

    # 1. Parse all *.jsonl manifests in subdir
    for mf in sorted(subdir_path.rglob("*.jsonl")):
        if mf.name.startswith("verified_"):
            continue
        try:
            with mf.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(row, dict):
                        continue
                    img_p = _resolve_record_image(row, mf.parent)
                    if img_p is None:
                        img_p = _resolve_record_image(row, subdir_path)
                    if img_p is None:
                        # Keep missing-file record so license/missing stats are accurately audited
                        placeholder = subdir_path / str(row.get("image_path") or row.get("path") or "__missing__")
                        records.append((placeholder, {**row, "_subdir": subdir_name}))
                        continue
                    rp = img_p.resolve()
                    if rp not in seen_paths:
                        seen_paths.add(rp)
                        records.append((rp, {**row, "_subdir": subdir_name}))
        except Exception:
            continue

    # 2. Pick up any standalone images not listed in a JSONL manifest
    for p in sorted(subdir_path.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
            continue
        rp = p.resolve()
        if rp in seen_paths:
            continue
        seen_paths.add(rp)
        sidecar_meta: Dict[str, Any] = {"_subdir": subdir_name}
        sidecar = p.with_suffix(".json")
        if sidecar.is_file():
            try:
                sc = json.loads(sidecar.read_text(encoding="utf-8"))
                if isinstance(sc, dict):
                    sidecar_meta.update(sc)
            except Exception:
                pass
        records.append((rp, sidecar_meta))

    return records


# ---------------------------------------------------------------------------
# Main audit pipeline
# ---------------------------------------------------------------------------


def audit_20c21c_corpus(
    corpus_root: Path = DEFAULT_CORPUS_ROOT,
    corpus_50k_root: Path = DEFAULT_CORPUS_50K,
    eval_manifests: Sequence[Path] = DEFAULT_EVAL_MANIFESTS,
    subdirs: Sequence[str] = CORPUS_SUBDIRS,
    include_modern_synth_subdir: bool = True,
    dhash_max_dist: int = 4,
    index_out: Optional[Path] = None,
    summary_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run the full provenance, dedup, and style-split audit and write outputs atomically."""
    corpus_root = Path(corpus_root)
    index_path = Path(index_out) if index_out is not None else (corpus_root / "verified_20c21c_index.jsonl")
    summary_path = Path(summary_out) if summary_out is not None else (corpus_root / "audit_20c21c_summary.json")

    eval_shas, eval_dhashes, eval_stems = load_eval_reference(eval_manifests, dhash_max_dist=dhash_max_dist)
    ref50k_shas, ref50k_dhashes = load_corpus_50k_reference(corpus_50k_root, dhash_max_dist=dhash_max_dist)

    seen_internal_shas: Set[str] = set()
    seen_internal_dhashes = DHashIndex(max_dist=dhash_max_dist)

    scan_dirs = list(subdirs)
    if include_modern_synth_subdir and (corpus_root / "modern_synth_20c21c").is_dir():
        if "modern_synth_20c21c" not in scan_dirs:
            scan_dirs.append("modern_synth_20c21c")

    verified_rows: List[Dict[str, Any]] = []
    drop_counts: Counter[str] = Counter()
    license_violation_details: List[Dict[str, Any]] = []
    eval_overlap_details: List[Dict[str, Any]] = []
    subdir_counts: Counter[str] = Counter()
    subdir_scanned: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    style_counts: Counter[str] = Counter()
    era_counts: Counter[str] = Counter()
    widths: List[int] = []
    heights: List[int] = []

    total_scanned = 0
    for sub in scan_dirs:
        sub_path = corpus_root / sub
        items = discover_subdir_records(sub_path, sub)
        subdir_scanned[sub] = len(items)
        for img_p, meta in items:
            total_scanned += 1
            meta_with_path = {**meta, "image_path": str(img_p)}

            # 1. Strict commercial provenance gate (checked BEFORE image IO so violations are never missed)
            prov_ok, viol_reason = check_commercial_provenance(meta_with_path)
            if not prov_ok:
                drop_counts["license_forbidden"] += 1
                drop_counts[f"license_forbidden:{viol_reason}"] += 1
                license_violation_details.append(
                    {"path": str(img_p), "subdir": sub, "reason": viol_reason}
                )
                continue

            # 2. Eval stem quarantine (hw-mozart-k458 + eval manifest stems)
            stem_low = img_p.stem.lower()
            meta_id_blob = f"{img_p} {meta.get('work_id', '')} {meta.get('piece_id', '')} {meta.get('title', '')}"
            if is_forbidden_eval_stem(meta_id_blob) or stem_low in eval_stems:
                drop_counts["eval_overlap_stem"] += 1
                eval_overlap_details.append({"path": str(img_p), "subdir": sub, "reason": "stem_match"})
                continue

            # 3. Inspect image bytes + compute SHA-256 & 64-bit dHash
            info = inspect_image(img_p)
            if info is None:
                drop_counts["missing_or_corrupt_image"] += 1
                continue
            sha_hex, dh_int, w, h = info

            # 4. Eval suite SHA-256 / dHash overlap check
            if sha_hex in eval_shas:
                drop_counts["eval_overlap_sha256"] += 1
                eval_overlap_details.append({"path": str(img_p), "subdir": sub, "reason": "sha256"})
                continue
            ev_dh = eval_dhashes.find_match(dh_int)
            if ev_dh is not None:
                drop_counts["eval_overlap_dhash"] += 1
                eval_overlap_details.append(
                    {"path": str(img_p), "subdir": sub, "reason": f"dhash:{ev_dh[0]}:d={ev_dh[1]}"}
                )
                continue

            # 5. Cross-corpus dedup vs hw-corpus-50k
            if sha_hex in ref50k_shas:
                drop_counts["dup_50k_sha256"] += 1
                continue
            if ref50k_dhashes.find_match(dh_int) is not None:
                drop_counts["dup_50k_dhash"] += 1
                continue

            # 6. Internal dedup within hw-corpus-20c21c
            if sha_hex in seen_internal_shas:
                drop_counts["dup_internal_sha256"] += 1
                continue
            if seen_internal_dhashes.find_match(dh_int) is not None:
                drop_counts["dup_internal_dhash"] += 1
                continue

            seen_internal_shas.add(sha_hex)
            seen_internal_dhashes.add(dh_int, str(img_p))

            lic = str(meta.get("license") or meta.get("rights") or "unspecified_pd").strip()
            style_tag = str(
                meta.get("modern_preset")
                or meta.get("preset")
                or meta.get("style_bucket")
                or meta.get("style")
                or sub
            ).strip()
            era_tag = str(meta.get("era") or sub).strip()
            is_synth = bool(meta.get("synthetic", sub == "modern_synth_20c21c"))

            out_row: Dict[str, Any] = {
                "image_path": str(img_p),
                "subdir": sub,
                "style_bucket": style_tag,
                "era": era_tag,
                "synthetic": is_synth,
                "license": lic,
                "source": str(meta.get("source") or meta.get("archive") or sub),
                "composer": str(meta.get("composer") or ""),
                "title": str(meta.get("title") or meta.get("score_title") or ""),
                "sha256": sha_hex,
                "dhash_hex": f"{dh_int:016x}",
                "width": w,
                "height": h,
            }
            if meta.get("modern_preset") or meta.get("preset"):
                out_row["preset"] = str(meta.get("modern_preset") or meta.get("preset"))
            verified_rows.append(out_row)

            subdir_counts[sub] += 1
            license_counts[lic] += 1
            style_counts[style_tag] += 1
            era_counts[era_tag] += 1
            widths.append(w)
            heights.append(h)

    # Atomic write of unified index JSONL
    index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_index = index_path.with_suffix(".jsonl.tmp")
    with tmp_index.open("w", encoding="utf-8") as f:
        for row in verified_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_index.replace(index_path)

    summary: Dict[str, Any] = {
        "corpus_root": str(corpus_root),
        "index_path": str(index_path),
        "subdirs_checked": list(scan_dirs),
        "total_scanned": total_scanned,
        "verified_unique": len(verified_rows),
        "verified_real": sum(1 for r in verified_rows if not r["synthetic"]),
        "verified_synthetic": sum(1 for r in verified_rows if r["synthetic"]),
        "strict_license_violations": int(drop_counts.get("license_forbidden", 0)),
        "strict_license_violations_zero": int(drop_counts.get("license_forbidden", 0)) == 0,
        "eval_overlaps": int(
            drop_counts.get("eval_overlap_stem", 0)
            + drop_counts.get("eval_overlap_sha256", 0)
            + drop_counts.get("eval_overlap_dhash", 0)
        ),
        "eval_overlaps_zero": (
            int(
                drop_counts.get("eval_overlap_stem", 0)
                + drop_counts.get("eval_overlap_sha256", 0)
                + drop_counts.get("eval_overlap_dhash", 0)
            )
            == 0
        ),
        "drop_counts": dict(sorted(drop_counts.items())),
        "subdir_scanned": dict(subdir_scanned),
        "subdir_verified": dict(subdir_counts),
        "license_distribution": dict(license_counts.most_common()),
        "style_distribution": dict(style_counts.most_common()),
        "era_distribution": dict(era_counts.most_common()),
        "reference_sizes": {
            "eval_sha256": len(eval_shas),
            "eval_dhash": len(eval_dhashes),
            "eval_stems": len(eval_stems),
            "corpus_50k_sha256": len(ref50k_shas),
            "corpus_50k_dhash": len(ref50k_dhashes),
        },
        "resolution_stats": {
            "median_width": int(np.median(widths)) if widths else 0,
            "median_height": int(np.median(heights)) if heights else 0,
            "min_width": min(widths) if widths else 0,
            "max_width": max(widths) if widths else 0,
        },
        "license_violation_samples": license_violation_details[:20],
        "eval_overlap_samples": eval_overlap_details[:20],
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_summary = summary_path.with_suffix(".json.tmp")
    tmp_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_summary.replace(summary_path)
    return summary


# ---------------------------------------------------------------------------
# Optional Modern 20c/21c Labeled Synthetic Pack Generator
# ---------------------------------------------------------------------------


def generate_modern_synth_pack(
    n_pages: int,
    out_dir: Path,
    score_dir: Path = DEFAULT_SCORE_DIR,
    seed: int = 2026,
    page_w: int = 1650,
    page_h: int = 2200,
) -> Dict[str, Any]:
    """Generate ``n_pages`` clean commercial-safe modern 20c/21c labeled synthetic pages.

    Uses ``hw_score_sim.modern_presets`` across all 5 presets with deterministic
    per-page jitter and writes an append-safe ``manifest.jsonl``.
    """
    if HW_SCORE_SIM_SRC.is_dir() and str(HW_SCORE_SIM_SRC) not in sys.path:
        sys.path.insert(0, str(HW_SCORE_SIM_SRC))
    from hw_score_sim.modern_presets import MODERN_PRESET_NAMES, render_modern_score  # type: ignore

    score_files = sorted(
        p
        for p in Path(score_dir).rglob("*")
        if p.is_file()
        and p.suffix.lower() in (".musicxml", ".xml", ".mscx")
        and not is_forbidden_eval_stem(p.stem)
    )
    if not score_files:
        raise FileNotFoundError(f"No source MusicXML/MSCX scores found in {score_dir}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    tmp_manifest = out_dir / "manifest.jsonl.tmp"

    preset_counts: Counter[str] = Counter()
    rows: List[Dict[str, Any]] = []
    for i in range(int(n_pages)):
        preset = MODERN_PRESET_NAMES[i % len(MODERN_PRESET_NAMES)]
        score_p = score_files[i % len(score_files)]
        page_seed = int(seed) + i
        out_png = out_dir / f"modern20c21c_{i:05d}_{preset}.png"
        gt = render_modern_score(
            score_path=score_p,
            preset_name=preset,
            out_png=out_png,
            seed=page_seed,
            page_w=page_w,
            page_h=page_h,
            jitter=True,
        )
        info = inspect_image(out_png)
        assert info is not None
        sha_hex, dh_int, w, h = info
        row = {
            "image_path": str(out_png),
            "gt_json_path": str(out_png.with_suffix(".json")),
            "source_score": str(score_p),
            "score_title": str(gt.get("score_title", score_p.stem)),
            "modern_preset": preset,
            "style_bucket": preset,
            "era": "modern_20c_21c",
            "synthetic": True,
            "license": "CC0-1.0 (Synthetic Modern 20c/21c)",
            "source": "hw_score_sim.modern_presets",
            "seed": page_seed,
            "sha256": sha_hex,
            "dhash_hex": f"{dh_int:016x}",
            "width": w,
            "height": h,
        }
        rows.append(row)
        preset_counts[preset] += 1

    with tmp_manifest.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_manifest.replace(manifest_path)
    return {
        "generated": len(rows),
        "out_dir": str(out_dir),
        "manifest_path": str(manifest_path),
        "preset_counts": dict(preset_counts),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Unified 20c-21c HW corpus provenance, dedup & style-split auditor (CPU-only)."
    )
    p.add_argument("--corpus-root", type=Path, default=DEFAULT_CORPUS_ROOT)
    p.add_argument("--corpus-50k", type=Path, default=DEFAULT_CORPUS_50K)
    p.add_argument("--dhash-max-dist", type=int, default=4)
    p.add_argument("--index-out", type=Path, default=None)
    p.add_argument("--summary-out", type=Path, default=None)
    p.add_argument(
        "--gen-modern-synth",
        type=int,
        default=0,
        help="Optional: generate N clean commercial-safe modern 20c/21c synthetic pages before auditing.",
    )
    p.add_argument("--synth-out-dir", type=Path, default=None)
    p.add_argument("--synth-score-dir", type=Path, default=DEFAULT_SCORE_DIR)
    p.add_argument("--synth-seed", type=int, default=2026)
    p.add_argument("--synth-page-w", type=int, default=1650)
    p.add_argument("--synth-page-h", type=int, default=2200)
    p.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any forbidden license violation or eval overlap is detected.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.gen_modern_synth > 0:
        synth_dir = args.synth_out_dir or (args.corpus_root / "modern_synth_20c21c")
        synth_rep = generate_modern_synth_pack(
            n_pages=args.gen_modern_synth,
            out_dir=synth_dir,
            score_dir=args.synth_score_dir,
            seed=args.synth_seed,
            page_w=args.synth_page_w,
            page_h=args.synth_page_h,
        )
        print(f"[modern-synth] {json.dumps(synth_rep)}")

    summary = audit_20c21c_corpus(
        corpus_root=args.corpus_root,
        corpus_50k_root=args.corpus_50k,
        dhash_max_dist=args.dhash_max_dist,
        index_out=args.index_out,
        summary_out=args.summary_out,
    )
    print(json.dumps(summary, indent=2))
    if args.strict and (not summary["strict_license_violations_zero"] or not summary["eval_overlaps_zero"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

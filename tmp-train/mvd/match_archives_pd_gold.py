#!/usr/bin/env python3
"""Metadata cross-matcher for archives_pd (SLUB/Polona/e-manuscripta) -> digital scores.

CPU-ONLY (zero torch imports, CUDA_VISIBLE_DEVICES="").

Reads ``D:\\tmp\\hw-corpus-50k\\archives_pd\\manifest.jsonl``, extracts normalized
composer + catalog numbers (BWV, KV, HWV, RV, Hob, Op./No.), cross-matches
against local digital corpora (NIFC Chopin, NIFC Polish, OpenScore Lieder/SQ),
excludes ALL eval works via ``modelfree_slicer.build_combined_leakage_guards()``,
and writes a candidate JSONL for strict 3-tier ``modelfree_slicer.py`` v2.4.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import modelfree_slicer as mfs  # noqa: E402

DEFAULT_ARCHIVES_MANIFEST = Path(r"D:\tmp\hw-corpus-50k\archives_pd\manifest.jsonl")
DEFAULT_OUT_CANDIDATES = Path(r"D:\tmp\hw-corpus-50k\archives_pd_gold_candidates.jsonl")

COMPOSER_PATS: List[Tuple[str, re.Pattern[str]]] = [
    ("bach", re.compile(r"\bbach\b", re.I)),
    ("mozart", re.compile(r"\bmozart\b", re.I)),
    ("beethoven", re.compile(r"\bbeethoven\b", re.I)),
    ("haydn", re.compile(r"\bhaydn\b", re.I)),
    ("handel", re.compile(r"\b(?:handel|händel|haendel|hÃ¤ndel)\b", re.I)),
    ("chopin", re.compile(r"\bchopin\b", re.I)),
    ("schubert", re.compile(r"\bschubert\b", re.I)),
    ("schumann", re.compile(r"\bschumann\b", re.I)),
    ("brahms", re.compile(r"\bbrahms\b", re.I)),
    ("vivaldi", re.compile(r"\bvivaldi\b", re.I)),
    ("moniuszko", re.compile(r"\bmoniuszko\b", re.I)),
    ("paderewski", re.compile(r"\bpaderewski\b", re.I)),
    ("szymanowski", re.compile(r"\bszymanowski\b", re.I)),
    ("wieniawski", re.compile(r"\bwieniawski\b", re.I)),
    ("oginski", re.compile(r"\bogi[nń]ski\b", re.I)),
    ("kurpinski", re.compile(r"\bkurpi[nń]ski\b", re.I)),
    ("elsner", re.compile(r"\belsner\b", re.I)),
    ("lipinski", re.compile(r"\blipi[nń]ski\b", re.I)),
    ("noskowski", re.compile(r"\bnoskowski\b", re.I)),
    ("zarzycki", re.compile(r"\bzarzycki\b", re.I)),
]

CAT_PATS: List[Tuple[str, re.Pattern[str]]] = [
    ("bwv", re.compile(r"\bbwv\.?\s*(\d{1,4})\b", re.I)),
    ("kv", re.compile(r"\bk\.?v?\.?\s*(\d{2,3}[a-z]?)\b", re.I)),
    ("hwv", re.compile(r"\bhwv\.?\s*(\d{1,3}[a-z]?)\b", re.I)),
    ("rv", re.compile(r"\brv\.?\s*(\d{1,3})\b", re.I)),
    ("hob", re.compile(r"\bhob\.?\s*([ivx]+[:\s-]*\d+)\b", re.I)),
    (
        "op",
        re.compile(
            r"\b(?:op\.?|oeuv\.?|oeuvre|opus)\s*(\d{1,3})"
            r"(?:[\s,.]*(?:no?\.?|nr\.?|n\.)\s*(\d{1,2}))?",
            re.I,
        ),
    ),
]


def extract_composer(text: str) -> str:
    for name, pat in COMPOSER_PATS:
        if pat.search(text):
            return name
    return ""


def extract_catalog_keys(text: str) -> Set[str]:
    cats: Set[str] = set()
    for tag, pat in CAT_PATS:
        for m in pat.finditer(text):
            if tag == "op":
                op_num = m.group(1).lstrip("0") or "0"
                no_num = (m.group(2) or "").lstrip("0")
                cats.add(f"op:{op_num}")
                if no_num:
                    cats.add(f"op:{op_num}:{no_num}")
            else:
                val = re.sub(r"\s+", "", m.group(1).lower()).lstrip("0") or "0"
                cats.add(f"{tag}:{val}")
    return cats


def detect_digital_n_staves(path: Path) -> int:
    """Fast CPU detection of staff count from a ``.krn`` or ``.mxl``/``.musicxml`` file."""
    ext = path.suffix.lower()
    if ext == ".krn":
        try:
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("**"):
                        cols = line.strip().split("\t")
                        n = sum(1 for c in cols if c == "**kern")
                        if n > 0:
                            return n
        except Exception:
            return 0
    return 0


def index_local_digital_scores(
    *,
    nifc_chopin_dir: Path = Path(r"D:\tmp\nifc-chopin-repo\kern"),
    nifc_polish_dir: Path = Path(r"D:\tmp\nifc-polish-scores-repo"),
    openscore_lieder_dir: Path = Path(r"D:\tmp\openscore-lieder"),
    openscore_sq_dir: Path = Path(r"D:\tmp\openscore-sq-repo"),
) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    """Index local digital scores by ``(composer, catalog_key)``."""
    by_comp_cat: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

    # 1. NIFC Chopin (.krn): filenames like 028-1-BH-024.krn (op 28, no 24) or 066-1-Sam.krn (op 66)
    if nifc_chopin_dir.is_dir():
        for fp in sorted(nifc_chopin_dir.glob("*.krn")):
            stem = fp.stem
            cats: Set[str] = set()
            m_full = re.match(r"^(\d{3})-(\d{1,2})[a-z]?-[A-Za-z]+-(\d{3})(?:-.*)?$", stem)
            m_short = re.match(r"^(\d{3})-(\d{1,2})[a-z]?-[A-Za-z]+$", stem)
            if m_full:
                op_n = str(int(m_full.group(1)))
                no_n = str(int(m_full.group(3)))
                cats.add(f"op:{op_n}")
                cats.add(f"op:{op_n}:{no_n}")
            elif m_short:
                op_n = str(int(m_short.group(1)))
                cats.add(f"op:{op_n}")
            else:
                m_any = re.match(r"^(\d{3})-", stem)
                if m_any:
                    cats.add(f"op:{int(m_any.group(1))}")
            rec = {
                "source": "nifc_chopin",
                "work_id": f"nifc_chopin:{stem}",
                "path": str(fp),
                "composer": "chopin",
                "title": stem,
                "cats": sorted(cats),
            }
            for c in cats:
                by_comp_cat[("chopin", c)].append(rec)

    # 2. NIFC Polish scores (.krn)
    if nifc_polish_dir.is_dir():
        for fp in sorted(nifc_polish_dir.rglob("*.krn")):
            stem_clean = fp.stem.replace("-", " ").replace("_", " ")
            comp = extract_composer(stem_clean)
            if not comp:
                continue
            cats = extract_catalog_keys(stem_clean)
            if not cats:
                continue
            rec = {
                "source": "nifc_polish",
                "work_id": f"nifc_polish:{fp.stem}",
                "path": str(fp),
                "composer": comp,
                "title": fp.stem,
                "cats": sorted(cats),
            }
            for c in cats:
                by_comp_cat[(comp, c)].append(rec)

    # 3. OpenScore Lieder & String Quartets (.mxl)
    for src_name, root in (
        ("openscore_lieder", openscore_lieder_dir),
        ("openscore_sq", openscore_sq_dir),
    ):
        if not root.is_dir():
            continue
        for fp in sorted(root.rglob("*.mxl")):
            rel = str(fp.relative_to(root)).replace("_", " ")
            comp = extract_composer(rel)
            if not comp:
                continue
            cats = extract_catalog_keys(rel)
            if not cats:
                continue
            rec = {
                "source": src_name,
                "work_id": f"{src_name}:{fp.stem}",
                "path": str(fp),
                "composer": comp,
                "title": rel,
                "cats": sorted(cats),
            }
            for c in cats:
                by_comp_cat[(comp, c)].append(rec)

    return by_comp_cat


def build_candidates(
    archives_manifest: Path = DEFAULT_ARCHIVES_MANIFEST,
    *,
    max_pages_per_work: int = 2,
    max_digital_per_work: int = 3,
    max_work_pages: int = 12,
    include_archives: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build candidate ``(archival_page, digital_score)`` rows for modelfree_slicer."""
    by_comp_cat = index_local_digital_scores()
    guards = mfs.build_combined_leakage_guards()

    works: Dict[str, Dict[str, Any]] = {}
    for line in archives_manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        wid = str(r["work_id"])
        if wid not in works:
            works[wid] = {
                "work_id": wid,
                "archive": str(r.get("archive", "")),
                "composer": str(r.get("composer", "")),
                "title": str(r.get("title", "")),
                "pages": [],
            }
        works[wid]["pages"].append(
            {
                "path": str(r["path"]),
                "canvas_idx": int(r.get("canvas_idx", 0)),
                "n_staves": int(r.get("n_staves", 0)),
                "n_bars": int(r.get("n_bars", 0)),
            }
        )

    candidates: List[Dict[str, Any]] = []
    stats = {
        "total_works_scanned": len(works),
        "matched_works": 0,
        "skipped_anthology": 0,
        "skipped_eval_overlap": 0,
        "total_candidate_rows": 0,
    }

    for wid, w in sorted(works.items()):
        if include_archives and w["archive"] not in include_archives:
            continue
        # Skip huge multi-piece anthology volumes (> max_work_pages) for opening-only matching
        if len(w["pages"]) > max_work_pages:
            stats["skipped_anthology"] += 1
            continue

        blob = f"{w['composer']} {w['title']}"
        comp = extract_composer(blob)
        if not comp:
            continue
        cats = extract_catalog_keys(blob)
        if not cats:
            continue

        # Prefer specific op:X:Y over generic op:X
        spec_cats = sorted([c for c in cats if c.count(":") == 2])
        lookup_cats = spec_cats if spec_cats else sorted(cats)

        dig_cands: List[Dict[str, Any]] = []
        seen_paths: Set[str] = set()
        for c in lookup_cats:
            for d in by_comp_cat.get((comp, c), []):
                if d["path"] not in seen_paths:
                    seen_paths.add(d["path"])
                    dig_cands.append(d)

        if not dig_cands:
            continue

        # Filter out multi-edition duplicates (prefer 1 canonical edition per piece: BH > Sm > ME > first)
        # Keep up to max_digital_per_work distinct digital pieces
        def _edition_rank(d: Dict[str, Any]) -> Tuple[int, str]:
            t = d["title"]
            if "-BH" in t:
                return (0, t)
            if "-Sm" in t:
                return (1, t)
            if "-ME" in t:
                return (2, t)
            return (3, t)

        dig_cands.sort(key=_edition_rank)
        dig_cands = dig_cands[:max_digital_per_work]

        # Strict EvalLeakageGuard check
        leaked, _ = mfs.check_eval_overlap(
            {"rism_id": wid, "composer": w["composer"], "title": w["title"]}, guards
        )
        if leaked:
            stats["skipped_eval_overlap"] += 1
            continue

        pages = [p for p in sorted(w["pages"], key=lambda x: x["canvas_idx"]) if p["n_staves"] >= 2]
        if not pages:
            continue

        stats["matched_works"] += 1
        for pg in pages[:max_pages_per_work]:
            if not Path(pg["path"]).is_file():
                continue
            for d_idx, dig in enumerate(dig_cands):
                # Check digital work too for eval overlap
                d_leaked, _ = mfs.check_eval_overlap(
                    {
                        "rism_id": wid,
                        "work_id": dig["work_id"],
                        "work_source_path": dig["path"],
                        "composer": w["composer"],
                        "title": w["title"],
                    },
                    guards,
                )
                if d_leaked:
                    continue
                candidates.append(
                    {
                        "rism_id": f"{wid}_c{pg['canvas_idx']:04d}_d{d_idx}",
                        "archive_work_id": wid,
                        "archive": w["archive"],
                        "canvas_idx": pg["canvas_idx"],
                        "image_path": pg["path"],
                        "work_id": dig["work_id"],
                        "work_source_path": dig["path"],
                        "work_n_staves": detect_digital_n_staves(Path(dig["path"])),
                        "composer": w["composer"],
                        "title": w["title"],
                        "matched_cats": lookup_cats,
                        "m_start_candidates": [0, 1],
                    }
                )

    stats["total_candidate_rows"] = len(candidates)
    return candidates, stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Match archives_pd works to local digital scores for GOLD slicing.")
    ap.add_argument("--archives-manifest", type=Path, default=DEFAULT_ARCHIVES_MANIFEST)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_CANDIDATES)
    ap.add_argument("--max-pages-per-work", type=int, default=2)
    ap.add_argument("--max-digital-per-work", type=int, default=3)
    ap.add_argument("--max-work-pages", type=int, default=12)
    args = ap.parse_args(argv)

    cands, stats = build_candidates(
        archives_manifest=args.archives_manifest,
        max_pages_per_work=args.max_pages_per_work,
        max_digital_per_work=args.max_digital_per_work,
        max_work_pages=args.max_work_pages,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in cands:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

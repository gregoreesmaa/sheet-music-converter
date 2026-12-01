#!/usr/bin/env python3
"""Commercial-safe metadata cross-matcher for RISM-20k IIIF manuscripts -> digital scores.

CPU-ONLY (zero torch imports, CUDA_VISIBLE_DEVICES="").

Reads ``D:\\tmp\\hw-corpus-50k\\rism_iiif\\manifest.jsonl``, extracts normalized
classical composer + catalog keys (BWV, KV, HWV, RV, Hob, Op./No., WoO, D.),
cross-matches against commercial-safe local digital corpora:
  - OpenScore Lieder (``D:\\tmp\\openscore-lieder``)
  - OpenScore String Quartets (``D:\\tmp\\openscore-sq-repo``)
  - NIFC Chopin (``D:\\tmp\\nifc-chopin-repo\\kern``)
  - NIFC Polish Scores (``D:\\tmp\\nifc-polish-scores-repo``)
  - CC0 / publicdomain PDMX (``PDMX.csv`` + on-demand ``mxl.tar.gz`` extraction)

Strictly excludes ALL eval works (``suite31_hw``, ``suite31``, ``gate20``,
``NorthStar v0.1/v0.2``, ``hw-mozart-k458``) and non-commercial sources
(``debussy-omr``/Gallica, ``openewld``, ``corpus10x-NC``), requires multi-staff
scores (``staves >= 2``), and writes ``candidates.jsonl`` for strict 3-tier
``modelfree_slicer.py`` v2.5.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import re
import sys
import tarfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import xml.etree.ElementTree as ET
import zipfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import modelfree_slicer as mfs  # noqa: E402

DEFAULT_RISM_MANIFEST = Path(r"D:\tmp\hw-corpus-50k\rism_iiif\manifest.jsonl")
DEFAULT_OUT_DIR = Path(r"D:\tmp\rism-20k-gold-v25")
DEFAULT_PDMX_CSV = DEFAULT_OUT_DIR / "PDMX.csv"
DEFAULT_PDMX_MXL_TAR = Path(r"D:\tmp\corpus10x\pdmx\mxl.tar.gz")
DEFAULT_PDMX_TAR = Path(r"D:\tmp\corpus10x\pdmx\PDMX.tar.gz")

ALLOWED_PDMX_LICENSES: Set[str] = {"publicdomain", "cc-zero"}

EXCLUDED_PATH_SUBSTRINGS: Tuple[str, ...] = (
    "debussy-omr",
    "gallica",
    "openewld",
    "corpus10x-nc",
    "cvc-muscima",
    "suite31",
    "gate20",
    "northstar",
    "mozart-k458",
    "mozart_k458",
)

COMPOSER_PATS: List[Tuple[str, re.Pattern[str]]] = [
    ("bach", re.compile(r"\bbach\b", re.I)),
    ("mozart", re.compile(r"\bmozart\b", re.I)),
    ("beethoven", re.compile(r"\bbeethoven\b", re.I)),
    ("haydn", re.compile(r"\bhaydn\b", re.I)),
    ("handel", re.compile(r"\b(?:handel|händel|haendel)\b", re.I)),
    ("chopin", re.compile(r"\bchopin\b", re.I)),
    ("schubert", re.compile(r"\bschubert\b", re.I)),
    ("schumann", re.compile(r"\bschumann\b", re.I)),
    ("brahms", re.compile(r"\bbrahms\b", re.I)),
    ("mendelssohn", re.compile(r"\bmendelssohn\b", re.I)),
    ("vivaldi", re.compile(r"\bvivaldi\b", re.I)),
    ("telemann", re.compile(r"\btelemann\b", re.I)),
    ("boccherini", re.compile(r"\bboccherini\b", re.I)),
    ("weber", re.compile(r"\bweber\b", re.I)),
    ("rossini", re.compile(r"\brossini\b", re.I)),
    ("gluck", re.compile(r"\bgluck\b", re.I)),
    ("liszt", re.compile(r"\bliszt\b", re.I)),
    ("pachelbel", re.compile(r"\bpachelbel\b", re.I)),
]


def extract_composer(text: str) -> str:
    """Normalize classical composer surname, distinguishing J.S. Bach / Michael Haydn / Clara Schumann."""
    if re.search(r"\bbach,\s*(?:august|johann\s+christian|carl\s+philipp|wilhelm\s+friedemann)\b", text, re.I):
        return ""
    if re.search(r"\b(?:c\.?\s*p\.?\s*e\.?|j\.?\s*c\.?|w\.?\s*f\.?)\s*bach\b", text, re.I):
        return ""
    if re.search(r"\bhaydn,\s*michael\b|\bmichael\s+haydn\b", text, re.I):
        return "mhaydn"
    if re.search(r"\bschumann,\s*clara\b|\bclara\s+schumann\b", text, re.I):
        return "cschumann"
    for name, pat in COMPOSER_PATS:
        if pat.search(text):
            return name
    # Fallback when composer field is blank in RISM metadata but catalog prefix is unambiguous
    if re.search(r"\bbwv\.?\s*\d+", text, re.I):
        return "bach"
    if re.search(r"\bhwv\.?\s*\d+", text, re.I):
        return "handel"
    if re.search(r"\bkv\.?\s*\d+", text, re.I):
        return "mozart"
    return ""


def extract_catalog_keys(text: str) -> Set[str]:
    """Extract normalized catalog keys (bwv, kv, hwv, rv, hob, op, woo, d)."""
    cats: Set[str] = set()

    # BWV ranges (e.g. BWV 846-869 -> opening bwv:846; BWV 870-893 -> bwv:870; BWV 1014-1019 -> bwv:1014)
    for m in re.finditer(r"\bbwv\.?\s*(\d{1,4})\s*[-–]\s*(\d{1,4})\b", text, re.I):
        lo = int(m.group(1))
        cats.add(f"bwv:{lo}")

    # Single BWV (explicitly exclude "BWV Anh. N" collisions)
    for m in re.finditer(r"\bbwv\.?\s*(?:(anh\.?)\s*)?(\d{1,4})\b", text, re.I):
        if m.group(1):
            continue
        # Skip if immediately followed by range dash (already handled above)
        end = m.end()
        if end < len(text) and text[end : end + 2].lstrip().startswith(("-", "–")):
            continue
        cats.add(f"bwv:{int(m.group(2))}")

    # Special well-known unnumbered Bach title in RISM-20k
    if re.search(r"chromatische\s+fantasie\s+und\s+fuge", text, re.I):
        cats.add("bwv:903")

    # KV / K.V. / K. (Mozart)
    for m in re.finditer(r"\b(?:kv|k\.?\s*v\.?|k\.)\s*(\d{2,3}[a-z]?)\b", text, re.I):
        val = m.group(1).lower().lstrip("0") or "0"
        cats.add(f"kv:{val}")

    # HWV (Handel, excluding Anh.)
    for m in re.finditer(r"\bhwv\.?\s*(?:(anh\.?)\s*)?(\d{1,3}[a-z]?)\b", text, re.I):
        if m.group(1):
            continue
        val = m.group(2).lower().lstrip("0") or "0"
        cats.add(f"hwv:{val}")

    # RV (Vivaldi, excluding Anh.)
    for m in re.finditer(r"\brv\.?\s*(?:(anh\.?)\s*)?(\d{1,3})\b", text, re.I):
        if m.group(1):
            continue
        cats.add(f"rv:{int(m.group(2))}")

    # Hob (Haydn)
    for m in re.finditer(r"\bhob\.?\s*([ivx]+)\s*[:\s-]\s*(\d+)\b", text, re.I):
        cats.add(f"hob:{m.group(1).lower()}:{int(m.group(2))}")

    # Op. / Opus / KinB / McCB / McCS
    for m in re.finditer(
        r"\b(?:op\.?|oeuv\.?|oeuvre|opus)\s*(\d{1,3})(?:[\s,./]*(?:no?\.?|nr\.?)\s*(\d{1,2}))?",
        text,
        re.I,
    ):
        o = int(m.group(1))
        cats.add(f"op:{o}")
        if m.group(2):
            cats.add(f"op:{o}:{int(m.group(2))}")

    for m in re.finditer(r"\b(?:kinb|mccb|mccs)\s*(\d{1,3})(?:[.,](\d{1,2}))?\b", text, re.I):
        o = int(m.group(1))
        cats.add(f"op:{o}")
        if m.group(2):
            cats.add(f"op:{o}:{int(m.group(2))}")

    # WoO (Beethoven)
    for m in re.finditer(r"\bwoo\.?\s*(\d{1,3})\b", text, re.I):
        cats.add(f"woo:{int(m.group(1))}")

    # Schubert Deutsch numbers (D-2 NNN or D. NNN)
    for m in re.finditer(r"\b(?:d-2|d\.)\s*(\d{1,3})\b", text, re.I):
        cats.add(f"d:{int(m.group(1))}")

    return cats


def is_excluded_source_path(path_str: str) -> bool:
    low = path_str.replace("\\", "/").lower()
    return any(sub in low for sub in EXCLUDED_PATH_SUBSTRINGS)


def detect_digital_n_staves(path: Path) -> int:
    """Fast CPU detection of staff count from a ``.krn``, ``.mxl``, or ``.musicxml`` file."""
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

    xml_bytes: Optional[bytes] = None
    try:
        if ext == ".mxl":
            with zipfile.ZipFile(path, "r") as zf:
                names = [n for n in zf.namelist() if n.lower().endswith((".xml", ".musicxml")) and "meta-inf" not in n.lower()]
                if not names:
                    return 0
                xml_bytes = zf.read(names[0])
        elif ext in (".xml", ".musicxml"):
            xml_bytes = path.read_bytes()
    except Exception:
        return 0

    if not xml_bytes:
        return 0

    try:
        root = ET.fromstring(xml_bytes)
        total_staves = 0
        for part in root.findall(".//part"):
            staves_el = part.find(".//attributes/staves")
            if staves_el is not None and staves_el.text and staves_el.text.strip().isdigit():
                total_staves += int(staves_el.text.strip())
            else:
                total_staves += 1
        return total_staves
    except Exception:
        return 0


def ensure_pdmx_csv(pdmx_csv: Path = DEFAULT_PDMX_CSV, pdmx_tar: Path = DEFAULT_PDMX_TAR) -> Optional[Path]:
    if pdmx_csv.is_file():
        return pdmx_csv
    if not pdmx_tar.is_file():
        return None
    pdmx_csv.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(pdmx_tar, "r:gz") as tf:
        for m in tf:
            if m.name == "PDMX/PDMX.csv":
                src = tf.extractfile(m)
                if src is None:
                    return None
                tmp = pdmx_csv.with_suffix(".csv.tmp")
                with src, tmp.open("wb") as dst:
                    while True:
                        buf = src.read(4 * 1024 * 1024)
                        if not buf:
                            break
                        dst.write(buf)
                tmp.replace(pdmx_csv)
                return pdmx_csv
    return None


def index_local_non_pdmx_scores(
    *,
    nifc_chopin_dir: Path = Path(r"D:\tmp\nifc-chopin-repo\kern"),
    nifc_polish_dir: Path = Path(r"D:\tmp\nifc-polish-scores-repo"),
    openscore_lieder_dir: Path = Path(r"D:\tmp\openscore-lieder"),
    openscore_sq_dir: Path = Path(r"D:\tmp\openscore-sq-repo"),
) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    """Index local commercial-safe digital scores (OpenScore + NIFC) by ``(composer, cat_key)``."""
    by_comp_cat: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

    if nifc_chopin_dir.is_dir():
        for fp in sorted(nifc_chopin_dir.glob("*.krn")):
            stem = fp.stem
            cats: Set[str] = set()
            m_full = re.match(r"^(\d{3})-(\d{1,2})[a-z]?-[A-Za-z]+-(\d{3})(?:-.*)?$", stem)
            m_short = re.match(r"^(\d{3})-(\d{1,2})[a-z]?-[A-Za-z]+$", stem)
            if m_full:
                op_n, no_n = str(int(m_full.group(1))), str(int(m_full.group(3)))
                cats.update({f"op:{op_n}", f"op:{op_n}:{no_n}"})
            elif m_short:
                cats.add(f"op:{int(m_short.group(1))}")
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
                "rank": (0, stem),
            }
            for c in cats:
                by_comp_cat[("chopin", c)].append(rec)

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
                "rank": (0, fp.stem),
            }
            for c in cats:
                by_comp_cat[(comp, c)].append(rec)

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
                "rank": (0, rel),
            }
            for c in cats:
                by_comp_cat[(comp, c)].append(rec)

    return by_comp_cat


def query_pdmx_for_keys(
    needed_keys: Set[Tuple[str, str]],
    *,
    pdmx_csv: Path = DEFAULT_PDMX_CSV,
    max_per_key: int = 4,
) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    """Scan PDMX.csv for CC0/publicdomain scores matching any ``(composer, cat_key)`` in ``needed_keys``."""
    hits: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    if not needed_keys or not pdmx_csv.is_file():
        return hits

    with pdmx_csv.open("r", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            if r.get("license", "").strip().lower() not in ALLOWED_PDMX_LICENSES:
                continue
            blob = " ".join(
                r.get(k, "") for k in ("composer_name", "artist_name", "title", "song_name", "subtitle")
            )
            comp = extract_composer(blob)
            if not comp:
                continue
            cats = extract_catalog_keys(blob)
            if not cats:
                continue
            matched = [(comp, c) for c in cats if (comp, c) in needed_keys]
            if not matched:
                continue

            try:
                n_notes = int(float(r.get("n_notes") or 0))
            except ValueError:
                n_notes = 0
            if n_notes < 40:
                continue

            try:
                rating = float(r.get("rating") or 0.0)
            except ValueError:
                rating = 0.0
            is_best = 0 if str(r.get("is_best_unique_arrangement", "")).lower() == "true" else 1
            is_rated = 0 if str(r.get("is_rated", "")).lower() == "true" else 1
            qm_stem = Path(r["path"]).stem

            rec = {
                "source": "pdmx_cc0",
                "work_id": f"pdmx:{qm_stem}",
                "qm_stem": qm_stem,
                "composer": comp,
                "title": r.get("title") or r.get("song_name") or qm_stem,
                "license": r.get("license", ""),
                "n_notes": n_notes,
                "rank": (1, is_best, is_rated, -rating, -n_notes, qm_stem),
            }
            for key in matched:
                hits[key].append(rec)

    # Deduplicate and keep top max_per_key per (composer, cat)
    trimmed: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for key, rows in hits.items():
        rows.sort(key=lambda x: x["rank"])
        seen: Set[str] = set()
        kept: List[Dict[str, Any]] = []
        for r in rows:
            if r["qm_stem"] in seen:
                continue
            seen.add(r["qm_stem"])
            kept.append(r)
            if len(kept) >= max_per_key:
                break
        trimmed[key] = kept
    return trimmed


def extract_pdmx_mxls(
    qm_stems: Set[str],
    out_dir: Path,
    *,
    mxl_tar: Path = DEFAULT_PDMX_MXL_TAR,
) -> Dict[str, Path]:
    """Extract only the requested ``Qm*.mxl`` files from ``mxl.tar.gz`` in a single pass."""
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted: Dict[str, Path] = {}
    missing: Set[str] = set()
    for qm in qm_stems:
        dst = out_dir / f"{qm}.mxl"
        if dst.is_file() and dst.stat().st_size > 0:
            extracted[qm] = dst
        else:
            missing.add(qm)

    if not missing or not mxl_tar.is_file():
        return extracted

    wanted_names = {f"{qm}.mxl": qm for qm in missing}
    print(f"[PDMX] Extracting {len(missing)} matched .mxl files from {mxl_tar} ...", flush=True)
    with tarfile.open(mxl_tar, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            bn = os.path.basename(m.name)
            qm = wanted_names.get(bn)
            if qm is None:
                continue
            src = tf.extractfile(m)
            if src is None:
                continue
            dst = out_dir / bn
            tmp = dst.with_suffix(".mxl.tmp")
            with src, tmp.open("wb") as f_out:
                f_out.write(src.read())
            tmp.replace(dst)
            extracted[qm] = dst
            if len(extracted) == len(qm_stems):
                break
    print(f"[PDMX] Extracted {len(extracted)} / {len(qm_stems)} .mxl files.", flush=True)
    return extracted


def build_candidates(
    rism_manifest: Path = DEFAULT_RISM_MANIFEST,
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    pdmx_csv: Path = DEFAULT_PDMX_CSV,
    mxl_tar: Path = DEFAULT_PDMX_MXL_TAR,
    max_seed_pages_per_work: int = 2,
    max_digital_per_work: int = 4,
    min_staves: int = 2,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Cross-match RISM-20k works against commercial-safe digital corpora and return candidate rows."""
    guards = mfs.build_combined_leakage_guards()

    works: Dict[str, Dict[str, Any]] = {}
    for line in rism_manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rid = str(r.get("rism_id") or "")
        if not rid:
            continue
        if rid not in works:
            works[rid] = {
                "rism_id": rid,
                "source": str(r.get("source", "")),
                "composer": str(r.get("composer", "")),
                "title": str(r.get("title", "")),
                "license": str(r.get("license", "")),
                "pages": [],
            }
        works[rid]["pages"].append(
            {
                "path": str(r["path"]),
                "canvas_idx": int(r.get("canvas_idx", 0)),
                "n_staves": int(r.get("n_staves", 0)),
                "n_bars": int(r.get("n_bars", 0)),
            }
        )

    # Extract needed (composer, cat_key) across all RISM works
    work_meta: Dict[str, Tuple[str, List[str]]] = {}
    needed_keys: Set[Tuple[str, str]] = set()
    for rid, w in works.items():
        blob = f"{w['composer']} {w['title']}"
        comp = extract_composer(blob)
        if not comp:
            continue
        cats = extract_catalog_keys(blob)
        if not cats:
            continue
        spec_cats = sorted([c for c in cats if c.count(":") == 2])
        lookup_cats = spec_cats if spec_cats else sorted(cats)
        work_meta[rid] = (comp, lookup_cats)
        for c in lookup_cats:
            needed_keys.add((comp, c))

    local_idx = index_local_non_pdmx_scores()
    ensure_pdmx_csv(pdmx_csv=pdmx_csv)
    pdmx_idx = query_pdmx_for_keys(needed_keys, pdmx_csv=pdmx_csv, max_per_key=max_digital_per_work)

    # Collect all PDMX Qm stems we actually need to extract
    needed_qms: Set[str] = set()
    for rows in pdmx_idx.values():
        for r in rows:
            needed_qms.add(r["qm_stem"])
    pdmx_paths = extract_pdmx_mxls(needed_qms, out_dir / "pdmx_mxl", mxl_tar=mxl_tar)

    # Cache digital staff counts
    staves_cache: Dict[str, int] = {}

    def _get_staves(p_str: str) -> int:
        if p_str not in staves_cache:
            staves_cache[p_str] = detect_digital_n_staves(Path(p_str))
        return staves_cache[p_str]

    candidates: List[Dict[str, Any]] = []
    stats = {
        "total_rism_works": len(works),
        "rism_works_with_comp_and_cat": len(work_meta),
        "matched_works": 0,
        "skipped_eval_overlap": 0,
        "skipped_single_staff_digital": 0,
        "pdmx_mxls_extracted": len(pdmx_paths),
        "total_candidate_rows": 0,
    }

    for rid, (comp, lookup_cats) in sorted(work_meta.items()):
        w = works[rid]
        leaked, _ = mfs.check_eval_overlap(
            {"rism_id": rid, "composer": w["composer"], "title": w["title"]}, guards
        )
        if leaked:
            stats["skipped_eval_overlap"] += 1
            continue

        dig_cands: List[Dict[str, Any]] = []
        seen_paths: Set[str] = set()
        for c in lookup_cats:
            for d in local_idx.get((comp, c), []):
                if d["path"] not in seen_paths and not is_excluded_source_path(d["path"]):
                    seen_paths.add(d["path"])
                    dig_cands.append(d)
            for d in pdmx_idx.get((comp, c), []):
                p = pdmx_paths.get(d["qm_stem"])
                if p is None:
                    continue
                p_str = str(p)
                if p_str not in seen_paths and not is_excluded_source_path(p_str):
                    seen_paths.add(p_str)
                    d_copy = dict(d)
                    d_copy["path"] = p_str
                    dig_cands.append(d_copy)

        if not dig_cands:
            continue

        # Filter to multi-staff digital scores (staves >= min_staves)
        multi_staff_cands: List[Dict[str, Any]] = []
        for d in dig_cands:
            nst = _get_staves(d["path"])
            if nst < min_staves:
                stats["skipped_single_staff_digital"] += 1
                continue
            d_with_st = dict(d)
            d_with_st["n_staves"] = nst
            multi_staff_cands.append(d_with_st)

        if not multi_staff_cands:
            continue

        multi_staff_cands.sort(key=lambda x: x["rank"])
        multi_staff_cands = multi_staff_cands[:max_digital_per_work]

        pages = [p for p in sorted(w["pages"], key=lambda x: x["canvas_idx"]) if p["n_staves"] >= min_staves]
        if not pages:
            continue

        stats["matched_works"] += 1
        for pg in pages[:max_seed_pages_per_work]:
            if not Path(pg["path"]).is_file():
                continue
            for d_idx, dig in enumerate(multi_staff_cands):
                d_leaked, _ = mfs.check_eval_overlap(
                    {
                        "rism_id": rid,
                        "work_id": dig["work_id"],
                        "work_source_path": dig["path"],
                        "composer": w["composer"],
                        "title": f"{w['title']} {dig['title']}",
                    },
                    guards,
                )
                if d_leaked:
                    stats["skipped_eval_overlap"] += 1
                    continue
                candidates.append(
                    {
                        "rism_id": f"{rid}_d{d_idx}",
                        "orig_rism_id": rid,
                        "source_institution": w["source"],
                        "canvas_idx": pg["canvas_idx"],
                        "image_path": pg["path"],
                        "work_id": dig["work_id"],
                        "work_source_path": dig["path"],
                        "work_n_staves": int(dig["n_staves"]),
                        "digital_source": dig["source"],
                        "digital_title": dig["title"],
                        "composer": w["composer"],
                        "title": w["title"],
                        "matched_cats": lookup_cats,
                        "m_start_candidates": [0, 1],
                    }
                )

    stats["total_candidate_rows"] = len(candidates)
    return candidates, stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Match RISM-20k IIIF manuscripts to commercial-safe digital scores.")
    ap.add_argument("--rism-manifest", type=Path, default=DEFAULT_RISM_MANIFEST)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--pdmx-csv", type=Path, default=DEFAULT_PDMX_CSV)
    ap.add_argument("--mxl-tar", type=Path, default=DEFAULT_PDMX_MXL_TAR)
    ap.add_argument("--max-seed-pages", type=int, default=2)
    ap.add_argument("--max-digital-per-work", type=int, default=4)
    ap.add_argument("--min-staves", type=int, default=2)
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cands, stats = build_candidates(
        rism_manifest=args.rism_manifest,
        out_dir=args.out_dir,
        pdmx_csv=args.pdmx_csv,
        mxl_tar=args.mxl_tar,
        max_seed_pages_per_work=args.max_seed_pages,
        max_digital_per_work=args.max_digital_per_work,
        min_staves=args.min_staves,
    )
    cand_path = args.out_dir / "candidates.jsonl"
    with cand_path.open("w", encoding="utf-8") as f:
        for row in cands:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.out_dir / "match_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

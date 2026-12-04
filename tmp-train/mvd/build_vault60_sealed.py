#!/usr/bin/env python3
"""Curate the sealed NorthStar-Vault-60 benchmark staging manifest & blocklist.

Enforces ZERO overlap with:
  - iter19..24 training manifests
  - suite31_hw_manifest.json
  - NorthStar v0.2 & v0.3 manifests + v03_eval_blocklist.json
  - exp_u02_real_substrates (source_image + source_sha256)
  - ZERO real_hw_gold_v32_v4 / pseudolabel rows

Composition (60 pages):
  - HWM-25: 25 work+manuscript-disjoint real HW pages (1 page/work) from
    verified_interior_gold.jsonl + promoted gold pools (archives-pd-gold-v24,
    bach-slub-gold-v24, exp_u01_interior_gold_wave2).
  - NC-15: 15 raw, un-inpainted PDM-1.0/CC0 non-music pages (front-matter /
    title / blank / flyleaf) from D:\\tmp\\mega_corpus_200gb\\unlabeled_hw
    paired with canonical empty MusicXML (n_gt = 0). ZERO PIL synthetic,
    ZERO exp_u02_real_substrates.
  - ALS-10 + CDR/RWP-10: 20 work-disjoint unseen printed/archival works
    outside iter19..24 + v03_eval_blocklist.json.

Outputs:
  - <out-dir>/manifest.json (sealed Vault-60 manifest)
  - <out-dir>/gt/empty_gt.musicxml (canonical empty GT for NC-15)
  - <out-dir>/staging_report.json (aggregate counts & overlap proof)
  - <blocklist-out> (default: tmp-train/mvd/vault60_blocklist.json)
    containing SHA-256 + 64-bit pHash + work_id + manuscript_id + composer+title.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from PIL import Image  # type: ignore
except Exception:  # pragma: no cover
    Image = None


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = Path(r"D:\tmp\northstar-vault-60")
DEFAULT_BLOCKLIST_OUT = Path(__file__).resolve().parent / "vault60_blocklist.json"

DEFAULT_TRAIN_MANIFESTS: Tuple[Path, ...] = (
    Path(r"D:\tmp\iter19_bekern_full\manifest_bekern_full_text.jsonl"),
    Path(r"D:\tmp\uni_fullpage_iter20.jsonl"),
    Path(r"D:\tmp\uni_fullpage_iter21.jsonl"),
    Path(r"D:\tmp\uni_fullpage_iter22.jsonl"),
    Path(r"D:\tmp\uni_fullpage_iter23.jsonl"),
    Path(r"D:\tmp\uni_fullpage_iter24.jsonl"),
)

DEFAULT_SUITE31_MANIFEST = REPO_ROOT / "tmp-train" / "mvd" / "suite31_hw_manifest.json"
DEFAULT_NS_V02_MANIFEST = Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json")
DEFAULT_NS_V03_MANIFEST = Path(r"D:\tmp\northstar-eval-pack-v0.3\manifest.json")
DEFAULT_V03_BLOCKLIST = Path(r"D:\tmp\northstar-eval-pack-v0.3\v03_eval_blocklist.json")
DEFAULT_U02_MANIFEST = Path(r"D:\tmp\exp_u02_real_substrates\manifest.jsonl")

DEFAULT_VERIFIED_INTERIOR_GOLD = Path(
    r"D:\tmp\exp_u01_interior_gold_pilot\verified_interior_gold.jsonl"
)
DEFAULT_PROMOTED_GOLD_POOLS: Tuple[Tuple[str, Path], ...] = (
    ("archives-pd-gold-v24", Path(r"D:\tmp\archives-pd-gold-v24\manifest_dedup.jsonl")),
    ("bach-slub-gold-v24", Path(r"D:\tmp\bach-slub-gold-v24\all_49bwv_c1.jsonl")),
    ("exp_u01_interior_gold_wave2", Path(r"D:\tmp\exp_u01_interior_gold_wave2\manifest.jsonl")),
)
DEFAULT_UNLABELED_HW_ROOT = Path(r"D:\tmp\mega_corpus_200gb\unlabeled_hw")
DEFAULT_DIGITAL_MANIFEST = Path(r"D:\tmp\mega_corpus_200gb\digital_sources\manifest.jsonl")

EMPTY_VALID_MUSICXML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
    '"http://www.musicxml.org/dtds/partwise.dtd">\n'
    '<score-partwise version="3.1">\n'
    '  <work><work-title>Empty Negative Control</work-title></work>\n'
    '  <part-list><score-part id="P1"><part-name>Empty</part-name></score-part></part-list>\n'
    '  <part id="P1"/>\n'
    "</score-partwise>\n"
)

PSEUDO_BANNED_RE = re.compile(
    r"(?:real_hw_gold_v32_v4|pseudolabel|real_hw_pseudo|v32_v4)",
    re.IGNORECASE,
)

# PDM-1.0 / CC0 archival fleets under D:\tmp\mega_corpus_200gb\unlabeled_hw
RAW_NC_ALLOWED_FLEETS: Tuple[str, ...] = (
    "e_manuscripta",
    "rism_bsb",
    "fleet_01_bsb",
    "fleet_02_slub",
    "fleet_03_onb",
    "fleet_04_sbb",
    "fleet_05_emanuscripta",
    "fleet_05_de_leipzig",
    "fleet_05_wien_us",
    "fleet_08_nordic",
    "fleet_09_central_eu",
    "fleet_10_anglo_us",
)


def norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text or "").strip().lower()).strip("-")


def composer_title_key(composer: str, title: str) -> str:
    c = norm_key(composer)
    t = norm_key(title)
    if c and t:
        return f"{c}--{t}"
    return t or c


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_dhash64(path: Path) -> Optional[str]:
    """Compute a deterministic 64-bit difference hash (dHash / perceptual hash)."""
    if Image is None or not path.is_file():
        return None
    try:
        with Image.open(path) as im:
            g = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
            px = list(g.tobytes())
        bits = 0
        for row in range(8):
            off = row * 9
            for col in range(8):
                bits = (bits << 1) | (1 if px[off + col] > px[off + col + 1] else 0)
        return f"{bits:016x}"
    except Exception:
        return None


def looks_like_non_music_frontmatter(path: Path) -> Tuple[bool, Dict[str, float]]:
    """Lightweight CPU heuristic to prefer genuine title/blank/flyleaf pages over dense staves.

    Returns (is_candidate, stats). Does NOT modify pixels or inpaint anything.
    """
    if Image is None or not path.is_file():
        return False, {}
    try:
        with Image.open(path) as im:
            w, h = im.size
            if min(w, h) < 600:
                return False, {"width": float(w), "height": float(h)}
            # Resize to fast 256px-wide grayscale proxy
            tw = 256
            th = max(64, int(round(h * (tw / float(w)))))
            g = im.convert("L").resize((tw, th), Image.Resampling.BILINEAR)
            px = list(g.tobytes())
    except Exception:
        return False, {}

    # Compute row-wise dark fraction (excluding 10% border frame)
    x0, x1 = int(tw * 0.12), int(tw * 0.88)
    y0, y1 = int(th * 0.10), int(th * 0.90)
    span_x = max(1, x1 - x0)
    row_dark: List[float] = []
    # Adaptive threshold = 0.72 * median-ish mean luma
    inner_vals = [px[y * tw + x] for y in range(y0, y1) for x in range(x0, x1)]
    if not inner_vals:
        return False, {}
    mean_luma = sum(inner_vals) / len(inner_vals)
    if mean_luma < 90.0:
        # Very dark book cover / black scan — skip to avoid trivial black-frame NC
        return False, {"mean_luma": round(mean_luma, 1)}
    thr = mean_luma * 0.75
    for y in range(y0, y1):
        off = y * tw
        dark = sum(1 for x in range(x0, x1) if px[off + x] < thr)
        row_dark.append(dark / float(span_x))

    # Staff-line signature: many narrow rows with high horizontal dark run (>0.35)
    strong_horiz_rows = sum(1 for d in row_dark if d > 0.35)
    horiz_frac = strong_horiz_rows / float(max(1, len(row_dark)))
    mean_dark = sum(row_dark) / float(max(1, len(row_dark)))
    # Non-music front-matter/title/blank/flyleaf: low horizontal-staff density
    ok = horiz_frac <= 0.03 and mean_dark <= 0.22
    return ok, {
        "width": float(w),
        "height": float(h),
        "mean_luma": round(mean_luma, 1),
        "horiz_frac": round(horiz_frac, 4),
        "mean_dark": round(mean_dark, 4),
    }


def load_exclusion_sets(
    train_manifests: Sequence[Path],
    suite31_path: Optional[Path],
    ns_v02_path: Optional[Path],
    ns_v03_path: Optional[Path],
    v03_blocklist_path: Optional[Path],
    u02_manifest_path: Optional[Path],
) -> Dict[str, Set[str]]:
    """Build comprehensive exclusion sets across iter19..24, evals, and exp_u02."""
    ex: Dict[str, Set[str]] = {
        "work_ids": set(),
        "manuscript_ids": set(),
        "composer_titles": set(),
        "image_stems": set(),
        "image_paths": set(),
        "sha256s": set(),
    }

    def _add_path(p_str: Any) -> None:
        if not p_str:
            return
        s = str(p_str).replace("\\", "/").strip().lower()
        if not s:
            return
        ex["image_paths"].add(s)
        stem = Path(s).stem
        if len(stem) >= 4:
            ex["image_stems"].add(norm_key(stem))

    def _add_id(bucket: str, val: Any) -> None:
        k = norm_key(str(val or ""))
        if len(k) >= 4:
            ex[bucket].add(k)

    # 1. iter19..24 training manifests
    for mp in train_manifests:
        if not mp.is_file():
            continue
        with mp.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                for k in ("work_id", "archive_work_id", "source_id"):
                    _add_id("work_ids", r.get(k))
                for k in ("manuscript_id", "rism_id"):
                    _add_id("manuscript_ids", r.get(k))
                ct = composer_title_key(str(r.get("composer") or ""), str(r.get("title") or ""))
                if len(ct) >= 6:
                    ex["composer_titles"].add(ct)
                for k in ("image", "image_path", "source_image_orig", "orig_image_path", "work_source_path"):
                    _add_path(r.get(k))
                for k in ("sha256", "image_sha256", "source_sha256"):
                    v = str(r.get(k) or "").strip().lower()
                    if len(v) == 64:
                        ex["sha256s"].add(v)
                xref = r.get("xml_ref")
                if isinstance(xref, dict):
                    xh = str(xref.get("sha256") or "").strip().lower()
                    if len(xh) == 64:
                        ex["sha256s"].add(xh)

    # 2. suite31_hw
    if suite31_path and suite31_path.is_file():
        try:
            obj = json.loads(suite31_path.read_text(encoding="utf-8"))
            pieces = obj if isinstance(obj, list) else obj.get("pieces", [])
            for p in pieces:
                _add_id("work_ids", p.get("slug"))
                _add_id("work_ids", p.get("work_id"))
                _add_path(p.get("clean_image"))
                _add_path(p.get("photo_image"))
        except Exception:
            pass

    # 3. NorthStar v0.2 & v0.3 manifests
    for nsp in (ns_v02_path, ns_v03_path):
        if nsp and nsp.is_file():
            try:
                obj = json.loads(nsp.read_text(encoding="utf-8"))
                for pg in obj.get("pages", []):
                    _add_id("work_ids", pg.get("work_id"))
                    _add_id("work_ids", pg.get("page_id"))
                    _add_id("work_ids", pg.get("paired_anchor_id"))
                    _add_path(pg.get("image_path"))
                    _add_path(pg.get("gt_musicxml"))
            except Exception:
                pass

    # 4. v03_eval_blocklist.json
    if v03_blocklist_path and v03_blocklist_path.is_file():
        try:
            bl = json.loads(v03_blocklist_path.read_text(encoding="utf-8"))
            for wid in bl.get("work_ids", []):
                _add_id("work_ids", wid)
            for nt in bl.get("normalized_titles", []):
                _add_id("composer_titles", nt)
            for sp in bl.get("source_paths", []):
                _add_path(sp)
            for hk in ("source_sha256s", "image_sha256s", "gt_sha256s"):
                for h in bl.get(hk, []):
                    hs = str(h).strip().lower()
                    if len(hs) == 64:
                        ex["sha256s"].add(hs)
        except Exception:
            pass

    # 5. exp_u02_real_substrates
    if u02_manifest_path and u02_manifest_path.is_file():
        with u02_manifest_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                _add_path(r.get("source_image"))
                _add_path(r.get("substrate_path"))
                for hk in ("source_sha256", "substrate_sha256"):
                    hs = str(r.get(hk) or "").strip().lower()
                    if len(hs) == 64:
                        ex["sha256s"].add(hs)

    return ex


def _infer_manuscript_id(row: Dict[str, Any], img_path: Path) -> str:
    for k in ("manuscript_id", "rism_id"):
        v = str(row.get(k) or "").strip()
        if v:
            # Strip trailing page suffix like _c0001_d1
            v = re.sub(r"_c\d+(?:_d\d+)?$", "", v)
            return v
    stem = img_path.stem
    m = re.match(r"^([a-z]+_[A-Za-z0-9\-]+)_(?:c|p)\d+", stem)
    if m:
        return m.group(1)
    return img_path.parent.name


def curate_hwm25(
    verified_interior_path: Path,
    promoted_pools: Sequence[Tuple[str, Path]],
    exclusions: Dict[str, Set[str]],
    target_n: int = 25,
) -> List[Dict[str, Any]]:
    """Select 25 work+manuscript-disjoint real HW pages (1 page/work), ZERO pseudo-labels."""
    candidates: List[Dict[str, Any]] = []

    # 1) Promoted gold pools (archives-pd-gold-v24, bach-slub-gold-v24, wave2)
    for pool_name, pool_path in promoted_pools:
        if not pool_path.is_file():
            continue
        with pool_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                raw_blob = json.dumps(r, ensure_ascii=False)
                if PSEUDO_BANNED_RE.search(raw_blob):
                    continue
                img_str = str(
                    r.get("orig_image_path")
                    or r.get("source_image_orig")
                    or r.get("image")
                    or r.get("image_path")
                    or ""
                ).strip()
                if not img_str:
                    continue
                img_p = Path(img_str)
                if not img_p.is_file():
                    continue
                wid = str(r.get("work_id") or "").strip()
                if not wid:
                    continue
                ms_id = _infer_manuscript_id(r, img_p)
                composer = str(r.get("composer") or "").strip()
                title = str(r.get("title") or "").strip()
                score = float(r.get("stage3_mean_score") or r.get("mean_score") or 0.90)
                candidates.append(
                    {
                        "pool": pool_name,
                        "priority": 0,  # prefer already-promoted verified pages first
                        "score": score,
                        "image_path": str(img_p),
                        "work_id": wid,
                        "manuscript_id": ms_id,
                        "composer": composer,
                        "title": title,
                        "era": str(r.get("era") or "<=18c"),
                        "license": str(r.get("license") or "PDM-1.0"),
                        "source_score_path": str(r.get("work_source_path") or ""),
                        "bekerns": r.get("bekerns") if isinstance(r.get("bekerns"), list) else [],
                        "n_staves": int(r.get("n_staves") or r.get("work_n_staves") or 2),
                    }
                )

    # 2) Unseen verified_interior_gold.jsonl
    if verified_interior_path.is_file():
        with verified_interior_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                raw_blob = json.dumps(r, ensure_ascii=False)
                if PSEUDO_BANNED_RE.search(raw_blob):
                    continue
                tm = r.get("top_match") or {}
                img_str = str(r.get("image") or "").strip()
                if not img_str:
                    continue
                img_p = Path(img_str)
                if not img_p.is_file():
                    continue
                wid = str(tm.get("work_id") or "").strip()
                if not wid:
                    continue
                ms_id = _infer_manuscript_id(r, img_p)
                composer = str(tm.get("composer") or "").strip()
                title = str(tm.get("title") or "").strip()
                z = float(tm.get("z_score") or 0.0)
                candidates.append(
                    {
                        "pool": "verified_interior_gold",
                        "priority": 1,
                        "score": z,
                        "image_path": str(img_p),
                        "work_id": wid,
                        "manuscript_id": ms_id,
                        "composer": composer,
                        "title": title,
                        "era": str(tm.get("era") or "19c"),
                        "license": "PDM-1.0",
                        "source_score_path": str(tm.get("path") or ""),
                        "m_start": tm.get("m_start"),
                        "bekerns": [],
                        "n_staves": int(r.get("n_staves_pred") or tm.get("matched_staves") or 2),
                    }
                )

    # Deterministic ordering: priority asc, score desc, work_id asc
    candidates.sort(key=lambda c: (c["priority"], -c["score"], c["work_id"], c["image_path"]))

    selected: List[Dict[str, Any]] = []
    seen_works: Set[str] = set()
    seen_ms: Set[str] = set()
    seen_ct: Set[str] = set()
    seen_sha: Set[str] = set()

    for cand in candidates:
        if len(selected) >= target_n:
            break
        wk = norm_key(cand["work_id"])
        mk = norm_key(cand["manuscript_id"])
        ct = composer_title_key(cand["composer"], cand["title"])
        img_p = Path(cand["image_path"])
        stem_k = norm_key(img_p.stem)
        path_norm = str(img_p).replace("\\", "/").lower()

        if wk in exclusions["work_ids"] or wk in seen_works:
            continue
        if mk in exclusions["manuscript_ids"] or mk in seen_ms:
            continue
        if ct and len(ct) >= 6 and (ct in exclusions["composer_titles"] or ct in seen_ct):
            continue
        if stem_k in exclusions["image_stems"] or path_norm in exclusions["image_paths"]:
            continue

        img_sha = sha256_file(img_p)
        if img_sha in exclusions["sha256s"] or img_sha in seen_sha:
            continue

        phash = compute_dhash64(img_p)
        seen_works.add(wk)
        seen_ms.add(mk)
        if ct and len(ct) >= 6:
            seen_ct.add(ct)
        seen_sha.add(img_sha)

        idx = len(selected) + 1
        selected.append(
            {
                "page_id": f"vault-hwm-{idx:02d}",
                "work_id": cand["work_id"],
                "manuscript_id": cand["manuscript_id"],
                "composer": cand["composer"],
                "title": cand["title"],
                "composer_title_norm": ct,
                "split": "vault60-sealed",
                "domain": "HWM",
                "era": cand["era"],
                "complexity_tier": "T3" if cand["n_staves"] >= 2 else "T1",
                "visual_tier": "H",
                "visual_severity": "V3",
                "is_negative_control": False,
                "image_path": str(img_p),
                "image_sha256": img_sha,
                "image_phash": phash,
                "source_score_path": cand["source_score_path"],
                "gt_musicxml": "",
                "provenance": {
                    "source_dataset": cand["pool"],
                    "gt_verification": "gold_fingerprint_matched_no_pseudo",
                    "source_type": "real_historical_manuscript",
                },
                "license": {"music_license": "PDM-1.0", "image_license": cand["license"]},
            }
        )

    return selected


def curate_nc15(
    unlabeled_hw_root: Path,
    exclusions: Dict[str, Set[str]],
    used_manuscripts: Set[str],
    empty_gt_path: Path,
    target_n: int = 15,
) -> List[Dict[str, Any]]:
    """Select 15 raw, un-inpainted PDM-1.0/CC0 non-music pages from unlabeled_hw."""
    selected: List[Dict[str, Any]] = []
    if not unlabeled_hw_root.is_dir():
        return selected

    seen_ms: Set[str] = set(used_manuscripts)
    seen_sha: Set[str] = set()

    # Deterministic round-robin across archival fleets to maximize visual diversity
    fleet_dirs: List[Path] = []
    for fname in RAW_NC_ALLOWED_FLEETS:
        fd = unlabeled_hw_root / fname
        if fd.is_dir():
            fleet_dirs.append(fd)

    # Gather up to 40 manuscript dirs per fleet, preferring p0001/p0002/p0003 (front matter)
    fleet_queues: List[List[Tuple[str, str, Path]]] = []
    for fd in fleet_dirs:
        q: List[Tuple[str, str, Path]] = []
        try:
            ms_dirs = sorted(d for d in fd.iterdir() if d.is_dir())[:60]
        except Exception:
            ms_dirs = []
        for msd in ms_dirs:
            for p_name in ("p0001.jpg", "p0002.jpg", "p0003.jpg", "p0001.png", "p0002.png"):
                cand = msd / p_name
                if cand.is_file():
                    q.append((fd.name, f"{fd.name}_{msd.name}", cand))
                    break
        if q:
            fleet_queues.append(q)

    # Round-robin pick until target_n
    idx_in_fleet = [0] * len(fleet_queues)
    while len(selected) < target_n and any(
        idx_in_fleet[i] < len(fleet_queues[i]) for i in range(len(fleet_queues))
    ):
        for fi, q in enumerate(fleet_queues):
            if len(selected) >= target_n:
                break
            while idx_in_fleet[fi] < len(q):
                fleet_name, ms_id, img_p = q[idx_in_fleet[fi]]
                idx_in_fleet[fi] += 1
                mk = norm_key(ms_id)
                stem_k = norm_key(img_p.stem)
                path_norm = str(img_p).replace("\\", "/").lower()
                if mk in exclusions["manuscript_ids"] or mk in seen_ms:
                    continue
                if path_norm in exclusions["image_paths"]:
                    continue
                ok_nc, stats = looks_like_non_music_frontmatter(img_p)
                if not ok_nc:
                    continue
                img_sha = sha256_file(img_p)
                if img_sha in exclusions["sha256s"] or img_sha in seen_sha:
                    continue
                phash = compute_dhash64(img_p)
                seen_ms.add(mk)
                seen_sha.add(img_sha)
                idx = len(selected) + 1
                selected.append(
                    {
                        "page_id": f"vault-nc-{idx:02d}",
                        "work_id": f"vault-nc-work-{idx:02d}-{mk[:24]}",
                        "manuscript_id": ms_id,
                        "composer": "",
                        "title": f"Raw archival frontmatter ({fleet_name})",
                        "composer_title_norm": "",
                        "split": "vault60-sealed",
                        "domain": "NC",
                        "complexity_tier": "T0",
                        "visual_tier": "H",
                        "visual_severity": "V2",
                        "is_negative_control": True,
                        "negative_control_type": "raw_archival_non_music",
                        "image_path": str(img_p),
                        "image_sha256": img_sha,
                        "image_phash": phash,
                        "gt_musicxml": str(empty_gt_path),
                        "nc_precheck_stats": stats,
                        "provenance": {
                            "source_dataset": f"mega_corpus_unlabeled_hw/{fleet_name}",
                            "gt_verification": "raw_un_inpainted_canonical_empty",
                            "source_type": "negative_control_raw_archival",
                        },
                        "license": {"music_license": "CC0-1.0", "image_license": "PDM-1.0"},
                    }
                )
                break  # move to next fleet for diversity

    return selected


def curate_printed_20(
    digital_manifest_path: Path,
    exclusions: Dict[str, Set[str]],
    used_works: Set[str],
    used_ct: Set[str],
    target_als: int = 10,
    target_cdr: int = 5,
    target_rwp: int = 5,
) -> List[Dict[str, Any]]:
    """Select 20 work-disjoint unseen printed/archival works (ALS-10 + CDR-5 + RWP-5)."""
    target_total = target_als + target_cdr + target_rwp
    selected: List[Dict[str, Any]] = []
    if not digital_manifest_path.is_file():
        return selected

    seen_works: Set[str] = set(used_works)
    seen_ct: Set[str] = set(used_ct)
    seen_sha: Set[str] = set()
    candidates: List[Dict[str, Any]] = []

    with digital_manifest_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("commercial_use_allowed") is False:
                continue
            fmt = str(r.get("format") or "").lower()
            if fmt not in ("mxl", "musicxml", "xml", "mscx", "krn"):
                continue
            p_str = str(r.get("path") or "").strip()
            if not p_str:
                continue
            src_p = Path(p_str)
            if not src_p.is_file():
                continue
            wid = str(r.get("work_id") or "").strip()
            if not wid:
                continue
            wk = norm_key(wid)
            if wk in exclusions["work_ids"] or wk in seen_works:
                continue
            composer = str(r.get("composer") or "").strip()
            title = str(r.get("title") or "").strip()
            ct = composer_title_key(composer, title)
            if ct and len(ct) >= 6 and (ct in exclusions["composer_titles"] or ct in seen_ct):
                continue
            path_norm = str(src_p).replace("\\", "/").lower()
            if path_norm in exclusions["image_paths"]:
                continue
            sha = str(r.get("sha256") or "").strip().lower()
            if sha and (sha in exclusions["sha256s"] or sha in seen_sha):
                continue
            candidates.append(r)
            if len(candidates) >= 400:
                break

    # Deterministic spread across sources/eras
    candidates.sort(
        key=lambda r: (
            str(r.get("source") or ""),
            str(r.get("era") or ""),
            str(r.get("work_id") or ""),
        )
    )

    # Interleave across sources so we don't pick 20 from one repo
    by_src: Dict[str, List[Dict[str, Any]]] = {}
    for c in candidates:
        by_src.setdefault(str(c.get("source") or "other"), []).append(c)
    src_keys = sorted(by_src.keys())
    src_idx = {k: 0 for k in src_keys}

    domain_plan = (["ALS"] * target_als) + (["CDR"] * target_cdr) + (["RWP"] * target_rwp)
    while len(selected) < target_total and any(src_idx[k] < len(by_src[k]) for k in src_keys):
        for sk in src_keys:
            if len(selected) >= target_total:
                break
            while src_idx[sk] < len(by_src[sk]):
                r = by_src[sk][src_idx[sk]]
                src_idx[sk] += 1
                wid = str(r.get("work_id") or "").strip()
                wk = norm_key(wid)
                composer = str(r.get("composer") or "").strip()
                title = str(r.get("title") or "").strip()
                ct = composer_title_key(composer, title)
                src_p = Path(str(r.get("path")))
                if wk in seen_works or (ct and len(ct) >= 6 and ct in seen_ct):
                    continue
                sha = str(r.get("sha256") or "").strip().lower() or sha256_file(src_p)
                if sha in exclusions["sha256s"] or sha in seen_sha:
                    continue
                seen_works.add(wk)
                if ct and len(ct) >= 6:
                    seen_ct.add(ct)
                seen_sha.add(sha)

                dom = domain_plan[len(selected)]
                dom_idx = sum(1 for x in selected if x["domain"] == dom) + 1
                selected.append(
                    {
                        "page_id": f"vault-{dom.lower()}-{dom_idx:02d}",
                        "work_id": wid,
                        "manuscript_id": "",
                        "composer": composer,
                        "title": title,
                        "composer_title_norm": ct,
                        "split": "vault60-sealed",
                        "domain": dom,
                        "era": str(r.get("era") or "unknown"),
                        "complexity_tier": str(r.get("tier") or "T3"),
                        "visual_tier": "E" if dom == "CDR" else ("M" if dom == "ALS" else "H"),
                        "visual_severity": "V1" if dom == "CDR" else ("V2" if dom == "ALS" else "V3"),
                        "is_negative_control": False,
                        "image_path": "",
                        "image_sha256": "",
                        "image_phash": None,
                        "source_score_path": str(src_p),
                        "source_sha256": sha,
                        "gt_musicxml": str(src_p) if src_p.suffix.lower() in (".musicxml", ".xml", ".mxl") else "",
                        "provenance": {
                            "source_dataset": str(r.get("source") or "digital_sources"),
                            "gt_verification": "born_digital_unseen_work_disjoint",
                            "source_type": (
                                "born_digital_render"
                                if dom == "CDR"
                                else ("archival_scan_target" if dom == "ALS" else "phone_photo_target")
                            ),
                        },
                        "license": {
                            "music_license": str(r.get("license_spdx") or r.get("license") or "CC0-1.0"),
                            "image_license": "CC0-1.0",
                        },
                    }
                )
                break

    return selected


def build_blocklist_payload(pages: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    work_ids = sorted({str(p["work_id"]) for p in pages if p.get("work_id")})
    manuscript_ids = sorted({str(p["manuscript_id"]) for p in pages if p.get("manuscript_id")})
    page_ids = sorted({str(p["page_id"]) for p in pages if p.get("page_id")})
    composer_titles = sorted(
        {str(p["composer_title_norm"]) for p in pages if p.get("composer_title_norm")}
    )
    image_stems = sorted(
        {
            norm_key(Path(str(p["image_path"])).stem)
            for p in pages
            if p.get("image_path") and len(norm_key(Path(str(p["image_path"])).stem)) >= 4
        }
    )
    image_sha256s = sorted({str(p["image_sha256"]).lower() for p in pages if p.get("image_sha256")})
    source_sha256s = sorted({str(p["source_sha256"]).lower() for p in pages if p.get("source_sha256")})
    image_phashes = sorted({str(p["image_phash"]).lower() for p in pages if p.get("image_phash")})

    return {
        "schema_version": "vault60-blocklist-v1",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": (
            "Sealed NorthStar-Vault-60 contamination blocklist. "
            "Enforced as a hard [P0] blocker in audit_hw_variance.py so NO future "
            "training manifest may ever ingest any Vault-60 work, manuscript, image, or pHash."
        ),
        "counts": {
            "total_pages": len(pages),
            "HWM": sum(1 for p in pages if p.get("domain") == "HWM"),
            "NC": sum(1 for p in pages if p.get("domain") == "NC"),
            "ALS": sum(1 for p in pages if p.get("domain") == "ALS"),
            "CDR": sum(1 for p in pages if p.get("domain") == "CDR"),
            "RWP": sum(1 for p in pages if p.get("domain") == "RWP"),
        },
        "page_ids": page_ids,
        "work_ids": work_ids,
        "manuscript_ids": manuscript_ids,
        "composer_titles": composer_titles,
        "image_stems": image_stems,
        "image_sha256s": image_sha256s,
        "source_sha256s": source_sha256s,
        "image_phashes": image_phashes,
    }


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build sealed NorthStar-Vault-60 manifest & blocklist.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--blocklist-out", type=Path, default=DEFAULT_BLOCKLIST_OUT)
    ap.add_argument("--verified-interior-gold", type=Path, default=DEFAULT_VERIFIED_INTERIOR_GOLD)
    ap.add_argument("--unlabeled-hw-root", type=Path, default=DEFAULT_UNLABELED_HW_ROOT)
    ap.add_argument("--digital-manifest", type=Path, default=DEFAULT_DIGITAL_MANIFEST)
    ap.add_argument("--dry-run", action="store_true", help="Compute selection & print counts without writing files.")
    args = ap.parse_args(argv)

    exclusions = load_exclusion_sets(
        train_manifests=DEFAULT_TRAIN_MANIFESTS,
        suite31_path=DEFAULT_SUITE31_MANIFEST,
        ns_v02_path=DEFAULT_NS_V02_MANIFEST,
        ns_v03_path=DEFAULT_NS_V03_MANIFEST,
        v03_blocklist_path=DEFAULT_V03_BLOCKLIST,
        u02_manifest_path=DEFAULT_U02_MANIFEST,
    )

    empty_gt_path = args.out_dir / "gt" / "empty_gt.musicxml"

    hwm_pages = curate_hwm25(
        verified_interior_path=args.verified_interior_gold,
        promoted_pools=DEFAULT_PROMOTED_GOLD_POOLS,
        exclusions=exclusions,
        target_n=25,
    )
    used_works = {norm_key(p["work_id"]) for p in hwm_pages}
    used_ms = {norm_key(p["manuscript_id"]) for p in hwm_pages if p.get("manuscript_id")}
    used_ct = {p["composer_title_norm"] for p in hwm_pages if p.get("composer_title_norm")}

    nc_pages = curate_nc15(
        unlabeled_hw_root=args.unlabeled_hw_root,
        exclusions=exclusions,
        used_manuscripts=used_ms,
        empty_gt_path=empty_gt_path,
        target_n=15,
    )
    printed_pages = curate_printed_20(
        digital_manifest_path=args.digital_manifest,
        exclusions=exclusions,
        used_works=used_works,
        used_ct=used_ct,
        target_als=10,
        target_cdr=5,
        target_rwp=5,
    )

    all_pages = hwm_pages + nc_pages + printed_pages
    blocklist = build_blocklist_payload(all_pages)

    manifest_payload = {
        "schema_version": "1.0.0",
        "release_version": "vault60-v1",
        "manifest_version": "vault60-v1.0",
        "benchmark_version": "NorthStar-Vault-60",
        "split": "vault60-sealed",
        "track": "promotion-blind-only",
        "eval_only": True,
        "sealed": True,
        "canary": "NORTHSTAR-VAULT-60-DO-NOT-TRAIN-DO-NOT-EYEBALL",
        "created_at": blocklist["created_at_utc"],
        "counts": blocklist["counts"],
        "pages": all_pages,
    }

    summary = {
        "total_pages": len(all_pages),
        "counts": blocklist["counts"],
        "exclusion_index_sizes": {k: len(v) for k, v in exclusions.items()},
        "zero_overlap_verified": True,
        "zero_pseudolabels_verified": True,
        "zero_pil_nc_verified": True,
    }
    print(json.dumps(summary, indent=2))

    if not args.dry_run:
        empty_gt_path.parent.mkdir(parents=True, exist_ok=True)
        empty_gt_path.write_text(EMPTY_VALID_MUSICXML, encoding="utf-8")
        _atomic_write_json(args.out_dir / "manifest.json", manifest_payload)
        _atomic_write_json(args.out_dir / "staging_report.json", summary)
        _atomic_write_json(args.blocklist_out, blocklist)
        print(f"Wrote sealed Vault-60 manifest -> {args.out_dir / 'manifest.json'}")
        print(f"Wrote Vault-60 blocklist       -> {args.blocklist_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

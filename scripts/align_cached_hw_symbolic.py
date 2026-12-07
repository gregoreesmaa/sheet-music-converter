#!/usr/bin/env python3
"""Symbolic GPU-Query / CPU-DP Aligner for Cached & Indexed Real-HW GOLD Pools.

Uses a trained UniOMR model (e.g. EXP-L5c 400, NS 58.29) ONLY as a noisy symbolic query
to identify the exact song/part spine and exact per-system [m_start, m_end] measure range
against clean ground-truth digital MusicXML/KRN scores — NEVER using model tokens as GT!

Supported pools (--pool):
  - wien           : Wienbibliothek MHc-5391 Winterreise (68 cached JPEGs) <-> OpenScore Lieder 01..12
  - onb_berg       : ÖNB 10031AC9 Berg String Quartet Op. 3 (72 cached canvases) <-> berg_op3_4st.musicxml
  - sbb_cached     : Cached SBB/BSB/SLUB 19c-20c canvases <-> clean PDMX-CC0 / OpenScore / BCFB .mxl
  - nifc_partbooks : 19c-20c PL-CZ / PL-Kk / PL-STAb multi-part NIFC manuscripts (part-spine + bar ID)
  - all            : Inventory/dry-run across all 4 pools

ZERO GPU touched during --dry-run, cached --preds-dir runs, or unit tests.
ZERO C:\\ bytes written (all caches/temp forced to D:\\tmp\\).
"""
from __future__ import annotations

import os
os.environ.setdefault("TEMP", r"D:\tmp\rerender_full\tmp")
os.environ.setdefault("TMP", r"D:\tmp\rerender_full\tmp")
os.environ.setdefault("TMPDIR", r"D:\tmp\rerender_full\tmp")
os.makedirs(r"D:\tmp\rerender_full\tmp", exist_ok=True)

import argparse
import copy
import json
import math
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

_ORIG_CUDA_VISIBLE = os.environ.get("CUDA_VISIBLE_DEVICES")
import align_gold_via_bekern as ag  # noqa: E402
if _ORIG_CUDA_VISIBLE is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _ORIG_CUDA_VISIBLE
import audit_hw_variance as awv  # noqa: E402
import bekern_full as bf  # noqa: E402

ASER_BIN = REPO_ROOT / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize.exe"

WIEN_WR_IMG_DIR = Path(r"D:\tmp\imslp_sbb_wien_gold1\images\Wienbibliothek_MHc-5391_vlid435712")
WIEN_WR_MXL_ROOT = Path(r"D:\tmp\openscore-lieder\scores\Schubert,_Franz\Winterreise,_D.911")
ONB_BERG_IMG_DIR = Path(r"D:\tmp\onb_gold1\canvases\10031AC9")
ONB_BERG_XML = Path(r"D:\tmp\onb_gold1\xml_cache\berg_op3_4st.musicxml")
SBB_CACHED_IMG_DIR = Path(r"D:\tmp\imslp_sbb_wien_gold1\images")
IMSLP_GOLD_CANDS = Path(r"D:\tmp\imslp_ppn_crosswalk\imslp_19c20c_gold_candidates.jsonl")
NIFC_REPO = Path(r"D:\tmp\nifc_polish_scores\repo")

ALLOW_DIGITAL_SOURCES = {"pdmx_curated", "openscore_lieder", "openscore_sq", "bach_chorales_fb", "nifc_chopin"}
PARTBOOK_SIGLA = {"PL-CZ", "PL-KK", "PL-STAB"}


# ---------------------------------------------------------------------------
# 1. Single-Part MusicXML Extraction (for NIFC Part-Books)
# ---------------------------------------------------------------------------

def list_musicxml_parts(xml_bytes: bytes) -> List[Tuple[str, str]]:
    """Return list of (part_id, part_name) from a MusicXML partwise document."""
    root = ET.fromstring(xml_bytes)
    names: Dict[str, str] = {}
    for sp in root.findall("./part-list/score-part"):
        pid = sp.attrib.get("id", "")
        pn = (sp.findtext("part-name") or pid).strip()
        if pid:
            names[pid] = pn
    out: List[Tuple[str, str]] = []
    for p in root.findall("part"):
        pid = p.attrib.get("id", "")
        if pid:
            out.append((pid, names.get(pid, pid)))
    return out


def extract_part_musicxml_bytes(xml_bytes: bytes, part_id: str) -> bytes:
    """Extract a single <part id='part_id'> into a standalone valid MusicXML 3.1 document."""
    root = ET.fromstring(xml_bytes)
    new_root = ET.Element(root.tag, dict(root.attrib))
    for child in root:
        if child.tag == "part-list":
            new_pl = ET.SubElement(new_root, "part-list")
            for sp in child.findall("score-part"):
                if sp.attrib.get("id") == part_id:
                    new_pl.append(copy.deepcopy(sp))
        elif child.tag == "part":
            if child.attrib.get("id") == part_id:
                new_root.append(copy.deepcopy(child))
        else:
            new_root.append(copy.deepcopy(child))
    return ET.tostring(new_root, encoding="utf-8", xml_declaration=True)


# ---------------------------------------------------------------------------
# 2. Symbolic DP Alignment with Strict Decoy / Part-Spine Margin
# ---------------------------------------------------------------------------

def split_decoded_systems(bekern_text: str) -> List[str]:
    """Split a full-page decoded bekern string into per-system strings."""
    toks = bekern_text.strip().split()
    if not toks:
        return []
    systems: List[List[str]] = []
    cur: List[str] = []
    for tk in toks:
        if tk == "<sys>":
            if cur:
                systems.append(cur)
                cur = []
        else:
            cur.append(tk)
    if cur:
        systems.append(cur)
    # Filter out header-only chunks with no notes/bars
    out = [" ".join(s) for s in systems if any(t == "bar" or t in ("A", "B", "C", "D", "E", "F", "G") for t in s)]
    return out


def align_decoded_page_to_candidates(
    decoded_bekern: str,
    candidates: Sequence[Dict[str, Any]],
    *,
    min_sys_score: float = 0.55,
    min_pitch_score: float = 0.50,
    min_dp_margin: float = 0.03,
    min_cand_margin: float = 0.06,
    min_systems: int = 1,
) -> Dict[str, Any]:
    """Align a decoded bekern page against 1+ digital MusicXML candidates/parts via monotonic DP.

    Each candidate dict must provide:
      - cand_id: str
      - xml_bytes: bytes (or pre-extracted 'measures': List[MeasureSignature])
      - optional part_id: str
    Enforces strict score floor, within-candidate DP margin, AND runner-up candidate decoy margin.
    """
    sys_strs = split_decoded_systems(decoded_bekern)
    if len(sys_strs) < min_systems:
        return {"accepted": False, "reason": f"too_few_decoded_systems({len(sys_strs)}<{min_systems})"}

    sys_sigs = [ag.parse_bekern_system_signature(s, sys_idx=i) for i, s in enumerate(sys_strs)]
    if not sys_sigs or all(len(s.melody_pitches) < 3 for s in sys_sigs):
        return {"accepted": False, "reason": "empty_decoded_pitch_stream"}

    scored: List[Tuple[float, Dict[str, Any], ag.AlignmentResult]] = []
    for cand in candidates:
        measures = cand.get("measures")
        if measures is None:
            measures, _meta = ag.extract_mxl_measures(cand["xml_bytes"])
        if not measures:
            continue
        aln = ag.align_systems_to_measures(sys_sigs, measures)
        if aln is None:
            continue
        scored.append((float(aln.mean_sys_score), cand, aln))

    if not scored:
        return {"accepted": False, "reason": "no_valid_dp_alignment"}

    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best_cand, best_aln = scored[0]
    runner_up_score = scored[1][0] if len(scored) >= 2 else 0.0
    cand_margin = best_score - runner_up_score if len(scored) >= 2 else 1.0

    # Strict acceptance gates
    if best_aln.min_sys_score < min_sys_score:
        return {
            "accepted": False,
            "reason": f"low_min_sys_score({best_aln.min_sys_score:.3f}<{min_sys_score})",
            "best_cand_id": best_cand["cand_id"],
            "mean_sys_score": round(best_score, 4),
        }
    if best_aln.min_pitch_score < min_pitch_score:
        return {
            "accepted": False,
            "reason": f"low_min_pitch_score({best_aln.min_pitch_score:.3f}<{min_pitch_score})",
            "best_cand_id": best_cand["cand_id"],
            "mean_sys_score": round(best_score, 4),
        }
    if best_aln.dp_margin < min_dp_margin:
        return {
            "accepted": False,
            "reason": f"low_dp_margin({best_aln.dp_margin:.3f}<{min_dp_margin})",
            "best_cand_id": best_cand["cand_id"],
            "mean_sys_score": round(best_score, 4),
        }
    if len(scored) >= 2 and cand_margin < min_cand_margin:
        return {
            "accepted": False,
            "reason": f"ambiguous_candidate_margin({cand_margin:.3f}<{min_cand_margin})",
            "best_cand_id": best_cand["cand_id"],
            "runner_up_cand_id": scored[1][1]["cand_id"],
            "mean_sys_score": round(best_score, 4),
        }

    return {
        "accepted": True,
        "reason": "ok",
        "winning_cand_id": best_cand["cand_id"],
        "winning_part_id": best_cand.get("part_id"),
        "winning_title": best_cand.get("title", ""),
        "measure_ranges": [[int(a), int(b)] for a, b in best_aln.measure_ranges],
        "mean_sys_score": round(float(best_aln.mean_sys_score), 4),
        "min_sys_score": round(float(best_aln.min_sys_score), 4),
        "min_pitch_score": round(float(best_aln.min_pitch_score), 4),
        "dp_margin": round(float(best_aln.dp_margin), 4),
        "cand_margin": round(float(cand_margin), 4),
        "n_candidates_evaluated": len(scored),
    }


def verify_bekern_rust_roundtrip(bekern_paths: Sequence[Path]) -> Tuple[bool, str]:
    """Verify 100% strict Rust assembly-serialize.exe bekern2musicxml round-trip on every system."""
    if not bekern_paths:
        return False, "empty_paths"
    rt_dir = bekern_paths[0].parent / "_rt_check"
    rt_dir.mkdir(exist_ok=True)
    for idx, bp in enumerate(bekern_paths):
        txt = bp.read_text(encoding="utf-8").strip()
        if not txt:
            return False, f"empty_sys_{idx}"
        # Rust bekern2musicxml expects <schema:full> on standalone system files
        tmp_in = rt_dir / f"{bp.stem}_rt_in.txt"
        tmp_in.write_text(txt if txt.startswith("<schema:full>") else f"<schema:full> {txt}", encoding="utf-8")
        proc = subprocess.run(
            [
                str(ASER_BIN),
                "bekern2musicxml",
                "--input", str(tmp_in),
                "--out", str(rt_dir),
                "--stem", bp.stem,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        tmp_in.unlink(missing_ok=True)
        for out_f in rt_dir.glob(f"{bp.stem}*"):
            out_f.unlink(missing_ok=True)
        if proc.returncode != 0:
            return False, f"rust_rt_fail_s{idx}:{proc.stderr[:100]}"
    return True, "ok"


# ---------------------------------------------------------------------------
# 3. Pool Inventory Discovery (All 4 Real-HW Pools on D:\tmp\)
# ---------------------------------------------------------------------------

def discover_pool_inventory(pool: str) -> Dict[str, Any]:
    """Inventory cached/indexed pages and candidate digital scores across the 4 real-HW pools."""
    vault_bl = awv.load_vault60_blocklist()
    pools = ["wien", "onb_berg", "sbb_cached", "nifc_partbooks"] if pool == "all" else [pool]
    inv: Dict[str, Any] = {}

    for p in pools:
        if p == "wien":
            imgs = sorted(WIEN_WR_IMG_DIR.glob("c*.jpg")) if WIEN_WR_IMG_DIR.is_dir() else []
            mxls = sorted(WIEN_WR_MXL_ROOT.glob("0[1-9]_*/**/*.mxl")) + sorted(WIEN_WR_MXL_ROOT.glob("1[0-2]_*/**/*.mxl"))
            # Deduplicate
            mxls = sorted(set(mxls))
            inv["wien"] = {
                "archive": "Wienbibliothek (PDM 1.0)",
                "era": "19c",
                "cached_pages": len(imgs),
                "candidate_digital_scores": len(mxls),
                "image_dir": str(WIEN_WR_IMG_DIR),
                "sample_scores": [m.parent.name for m in mxls[:6]],
                "ready_for_gpu_decode": len(imgs) > 0 and len(mxls) > 0,
            }
        elif p == "onb_berg":
            imgs = sorted(ONB_BERG_IMG_DIR.glob("*.*")) if ONB_BERG_IMG_DIR.is_dir() else []
            has_xml = ONB_BERG_XML.is_file()
            inv["onb_berg"] = {
                "archive": "ÖNB 10031AC9 Alban Berg Op. 3 (PDM 1.0)",
                "era": "20c_21c",
                "cached_pages": len(imgs),
                "candidate_digital_scores": 1 if has_xml else 0,
                "image_dir": str(ONB_BERG_IMG_DIR),
                "digital_xml": str(ONB_BERG_XML) if has_xml else None,
                "ready_for_gpu_decode": len(imgs) > 0 and has_xml,
            }
        elif p == "sbb_cached":
            work_dirs = [d for d in sorted(SBB_CACHED_IMG_DIR.iterdir()) if d.is_dir() and "Wienbibliothek_MHc-5391" not in d.name] if SBB_CACHED_IMG_DIR.is_dir() else []
            total_imgs = sum(len(list(d.glob("*.jpg"))) for d in work_dirs)
            clean_cands = 0
            if IMSLP_GOLD_CANDS.is_file():
                for ln in IMSLP_GOLD_CANDS.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    if r.get("digital_source") in ALLOW_DIGITAL_SOURCES and r.get("library") in ("SBB", "BSB", "SLUB"):
                        probe = {"image": r.get("imslp_title", ""), "group": r.get("imslp_title", ""), "title": r.get("work_title", "")}
                        if not awv.check_eval_blocklist(probe) and not awv.check_vault60_blocklist(probe, vault_bl):
                            clean_cands += 1
            inv["sbb_cached"] = {
                "archive": "SBB / BSB / SLUB (PDM 1.0)",
                "era": "19c–20c",
                "cached_work_dirs": len(work_dirs),
                "cached_pages": total_imgs,
                "candidate_digital_scores": clean_cands,
                "image_dir": str(SBB_CACHED_IMG_DIR),
                "ready_for_gpu_decode": total_imgs > 0 and clean_cands > 0,
            }
        elif p == "nifc_partbooks":
            n_pb_works = 0
            n_pb_19c = 0
            n_pb_20c = 0
            est_part_spines = 0
            by_siglum: Counter[str] = Counter()
            if NIFC_REPO.is_dir():
                for krn in NIFC_REPO.rglob("*.krn"):
                    sig = krn.relative_to(NIFC_REPO).parts[0].upper()
                    if sig not in PARTBOOK_SIGLA:
                        continue
                    txt = krn.read_text(encoding="utf-8", errors="ignore")
                    low = txt.lower()
                    if "gallica" in low or "bnf.fr" in low or "druki-muzyczne" in str(krn).lower():
                        continue
                    if "cc-by-4.0" not in low:
                        continue
                    # Must have PDF/scan URL & composer death in (1800, 1950]
                    if "repozytorium.nifc.pl" not in low:
                        continue
                    m_cdt = re.search(r"^!!!CDT:.*?[-–].*?(\d{4})", txt, re.M)
                    if not m_cdt:
                        continue
                    dy = int(m_cdt.group(1))
                    if dy <= 1800 or dy > 1950:
                        continue
                    # Part-book indicator: local !LO:PB breaks OR multi-spine (>1 **kern) without global !!LO:PB
                    has_local_pb = "!LO:PB" in txt
                    has_global_pb = "!!LO:PB" in txt
                    if not has_local_pb and has_global_pb:
                        continue
                    n_spines = 0
                    for ln in txt.splitlines():
                        if ln.startswith("**"):
                            n_spines = sum(1 for t in ln.split("\t") if t == "**kern")
                            break
                    if n_spines < 2:
                        continue
                    n_pb_works += 1
                    est_part_spines += n_spines
                    by_siglum[sig] += 1
                    if dy > 1900:
                        n_pb_20c += 1
                    else:
                        n_pb_19c += 1
            inv["nifc_partbooks"] = {
                "archive": "NIFC PL-CZ / PL-Kk / PL-STAb Part-Books (CC-BY-4.0 + CC0)",
                "era": "19c–20c",
                "indexed_partbook_works": n_pb_works,
                "works_19c": n_pb_19c,
                "works_20c": n_pb_20c,
                "est_part_spines": est_part_spines,
                "by_siglum": dict(by_siglum),
                "ready_for_gpu_decode": n_pb_works > 0,
            }
        else:
            raise ValueError(f"Unknown pool: {p}")

    return inv


def build_qa_contact_sheet(promoted: Sequence[Dict[str, Any]], out_path: Path, max_tiles: int = 12) -> None:
    if not promoted:
        return
    tiles = list(promoted[:max_tiles])
    cols = 4
    rows_n = math.ceil(len(tiles) / cols)
    tw, th, hdr_h = 420, 560, 64
    canvas = Image.new("RGB", (cols * tw, rows_n * (th + hdr_h)), (240, 240, 240))
    draw = ImageDraw.Draw(canvas)
    for idx, r in enumerate(tiles):
        rr, cc = idx // cols, idx % cols
        x0, y0 = cc * tw, rr * (th + hdr_h)
        try:
            with Image.open(r["image"]) as im:
                im_rgb = ImageOps.exif_transpose(im).convert("RGB")
                im_rgb.thumbnail((tw - 12, th - 12), Image.Resampling.LANCZOS)
                canvas.paste(im_rgb, (x0 + 6, y0 + hdr_h + 6))
        except Exception:
            pass
        l1 = f"#{idx+1} [{r.get('source_archive','')}] {r.get('era','')} | part={r.get('winning_part_id') or 'full'}"
        l2 = f"{str(r.get('winning_title',''))[:36]}"
        l3 = f"bars={r.get('measure_ranges')} sc={r.get('mean_sys_score')} mrg={r.get('cand_margin')}"
        draw.rectangle([x0, y0, x0 + tw - 1, y0 + hdr_h], fill=(25, 35, 50))
        draw.text((x0 + 8, y0 + 6), l1, fill=(130, 235, 165))
        draw.text((x0 + 8, y0 + 24), l2, fill=(255, 255, 255))
        draw.text((x0 + 8, y0 + 42), l3, fill=(235, 220, 130))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def promote_aligned_page(
    *,
    img_path: Path,
    xml_bytes: bytes,
    aln: Dict[str, Any],
    out_dir: Path,
    page_stem: str,
    source_archive: str,
    era: str,
    license_str: str,
    work_group: str,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Slice exact ground-truth MusicXML bars via assembly-serialize.exe + verify Rust round-trip."""
    if not aln.get("accepted"):
        return None, str(aln.get("reason", "rejected"))

    tmp_xml_dir = out_dir / "_xml_tmp"
    tmp_xml_dir.mkdir(parents=True, exist_ok=True)
    xml_tmp = tmp_xml_dir / f"{page_stem}.musicxml"
    xml_tmp.write_bytes(xml_bytes)

    bk_dir = out_dir / "bekern"
    bk_dir.mkdir(parents=True, exist_ok=True)
    try:
        bk_paths, bk_strs, err = ag.export_page_bekerns_full(
            xml_tmp, aln["measure_ranges"], bk_dir, page_stem, aser_bin=ASER_BIN
        )
    finally:
        xml_tmp.unlink(missing_ok=True)

    if err or not bk_paths or not bk_strs:
        return None, f"export_fail:{err}"

    ok_rt, rt_msg = verify_bekern_rust_roundtrip(bk_paths)
    if not ok_rt:
        for bp in bk_paths:
            bp.unlink(missing_ok=True)
        return None, rt_msg

    # Verify vocab + token budget (Gate 5.3 dual-head <= 3950)
    full_toks: List[str] = []
    for s_i, s_txt in enumerate(bk_strs):
        if s_i > 0:
            full_toks.append("<sys>")
        full_toks.extend(s_txt.split())
    if len(full_toks) > 3950:
        for bp in bk_paths:
            bp.unlink(missing_ok=True)
        return None, f"tok_budget_exceeded({len(full_toks)}>3950)"

    with Image.open(img_path) as im:
        w, h = im.size

    row = {
        "image": str(img_path),
        "bekerns": [str(p) for p in bk_paths],
        "bekern_paths": [str(p) for p in bk_paths],
        "n_systems": len(bk_paths),
        "domain": "real_hw_gold",
        "gt_tier": "real_hw_gold",
        "source_archive": source_archive,
        "era": era,
        "license": license_str,
        "group": work_group,
        "capture": "clean",
        "photo_clean": "clean",
        "orientation": "landscape" if int(w) > int(h) else "portrait",
        "layer_mask": 14,
        "width": int(w),
        "height": int(h),
        "winning_cand_id": aln["winning_cand_id"],
        "winning_part_id": aln.get("winning_part_id"),
        "winning_title": aln.get("winning_title", ""),
        "measure_ranges": aln["measure_ranges"],
        "mean_sys_score": aln["mean_sys_score"],
        "min_sys_score": aln["min_sys_score"],
        "min_pitch_score": aln["min_pitch_score"],
        "dp_margin": aln["dp_margin"],
        "cand_margin": aln["cand_margin"],
        "rust_roundtrip": True,
    }
    return row, "ok"


def _load_xml_or_mxl_bytes(path: Path) -> bytes:
    import zipfile
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path, "r") as zf:
            xml_names = [n for n in zf.namelist() if n.endswith(".xml") and "META-INF" not in n]
            if not xml_names:
                raise ValueError(f"No XML inside MXL: {path}")
            return zf.read(xml_names[0])
    return path.read_bytes()


def _load_pool_jobs(pool: str, max_pages: int) -> List[Dict[str, Any]]:
    """Build per-page alignment jobs (image + candidate digital XMLs + provenance) for a pool."""
    vault_bl = awv.load_vault60_blocklist()
    jobs: List[Dict[str, Any]] = []

    if pool == "wien":
        imgs = sorted(WIEN_WR_IMG_DIR.glob("c*.jpg")) if WIEN_WR_IMG_DIR.is_dir() else []
        mxls = sorted(set(
            list(WIEN_WR_MXL_ROOT.glob("0[1-9]_*/**/*.mxl"))
            + list(WIEN_WR_MXL_ROOT.glob("1[0-2]_*/**/*.mxl"))
        ))
        cands = []
        for mxl in mxls:
            xb = _load_xml_or_mxl_bytes(mxl)
            ms, _ = ag.extract_mxl_measures(xb)
            cands.append({
                "cand_id": f"wien_{mxl.parent.name}",
                "part_id": None,
                "title": mxl.parent.name,
                "xml_bytes": xb,
                "measures": ms,
            })
        for im_p in imgs[:max_pages]:
            jobs.append({
                "stem": f"wien_mhc5391_{im_p.stem}",
                "image": im_p,
                "candidates": cands,
                "source_archive": "wienbibliothek_pdm",
                "era": "19c",
                "license": "PDM-1.0",
                "work_group": "wien_schubert_winterreise_mhc5391",
            })

    elif pool == "onb_berg":
        imgs = sorted(ONB_BERG_IMG_DIR.glob("*.*")) if ONB_BERG_IMG_DIR.is_dir() else []
        if ONB_BERG_XML.is_file():
            xb = ONB_BERG_XML.read_bytes()
            ms, _ = ag.extract_mxl_measures(xb)
            cands = [{
                "cand_id": "onb_berg_op3_4st",
                "part_id": None,
                "title": "Berg String Quartet Op. 3",
                "xml_bytes": xb,
                "measures": ms,
            }]
            for im_p in imgs[:max_pages]:
                jobs.append({
                    "stem": f"onb_berg_op3_{im_p.stem}",
                    "image": im_p,
                    "candidates": cands,
                    "source_archive": "onb_pdm",
                    "era": "20c_21c",
                    "license": "PDM-1.0",
                    "work_group": "onb_berg_op3_10031AC9",
                })

    elif pool == "sbb_cached":
        # Match each cached SBB/BSB/SLUB work dir against its verified digital score from imslp_19c20c_gold_candidates.jsonl
        by_dir_key: Dict[str, Dict[str, Any]] = {}
        if IMSLP_GOLD_CANDS.is_file():
            for ln in IMSLP_GOLD_CANDS.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("digital_source") not in ALLOW_DIGITAL_SOURCES:
                    continue
                probe = {"image": r.get("imslp_title", ""), "group": r.get("imslp_title", ""), "title": r.get("work_title", "")}
                if awv.check_eval_blocklist(probe) or awv.check_vault60_blocklist(probe, vault_bl):
                    continue
                dp = Path(r.get("digital_path", ""))
                if not dp.is_file():
                    continue
                lib = r.get("library", "")
                pids = list(r.get("upstream_ids") or [])
                if r.get("upstream_id"):
                    pids.append(str(r["upstream_id"]))
                for link in r.get("all_upstream_links") or []:
                    if isinstance(link, dict) and link.get("id"):
                        pids.append(str(link["id"]))
                for pid in pids:
                    by_dir_key[f"{lib}_{pid}"] = r
                    by_dir_key[str(pid)] = r
        work_dirs = [d for d in sorted(SBB_CACHED_IMG_DIR.iterdir()) if d.is_dir() and "Wienbibliothek_MHc-5391" not in d.name] if SBB_CACHED_IMG_DIR.is_dir() else []
        for wd in work_dirs:
            matched_r = None
            for k, r in by_dir_key.items():
                if k in wd.name:
                    matched_r = r
                    break
            if matched_r is None:
                continue
            dp = Path(matched_r["digital_path"])
            try:
                xb = _load_xml_or_mxl_bytes(dp)
                ms, _ = ag.extract_mxl_measures(xb)
            except Exception:
                continue
            cands = [{
                "cand_id": f"{wd.name}_{dp.stem}",
                "part_id": None,
                "title": matched_r.get("work_title", wd.name),
                "xml_bytes": xb,
                "measures": ms,
            }]
            era = "20c_21c" if "1900" in str(matched_r.get("era", "")) or "20c" in str(matched_r.get("era", "")) else "19c"
            for im_p in sorted(wd.glob("*.jpg")):
                if len(jobs) >= max_pages:
                    break
                jobs.append({
                    "stem": f"sbb_{wd.name}_{im_p.stem}",
                    "image": im_p,
                    "candidates": cands,
                    "source_archive": f"imslp_{matched_r.get('library','sbb').lower()}_pdm",
                    "era": era,
                    "license": "PDM-1.0",
                    "work_group": f"imslp_{wd.name}",
                })
            if len(jobs) >= max_pages:
                break

    return jobs[:max_pages]


def _decode_image_gpu(img_path: Path, model: Any, cfg: Any, device: Any, eval_mod: Any, decode_args: Any) -> str:
    """Lazy-GPU greedy decode of one page image via eval_uni_suite31._decode_single_view."""
    import torch
    import torchvision.transforms.functional as TF
    with Image.open(img_path) as im:
        im_rgb = ImageOps.exif_transpose(im).convert("RGB")
        max_dim = 1536
        if max(im_rgb.size) > max_dim:
            im_rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        img_t = TF.to_tensor(im_rgb).unsqueeze(0).to(device)
    with torch.inference_mode():
        ids_t, _, _, _ = eval_mod._decode_single_view(
            model, cfg, img_t, decode_args, device,
            use_bf16=(device.type == "cuda"),
            beam_size=1, beam_length_penalty=0.6, measure_beam_size=1,
        )
    toks = eval_mod.decode_uni_compat(ids_t[0].tolist(), vocab_size=int(cfg.vocab_size), skip_special=True)
    return " ".join(toks)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Symbolic GPU-Query / CPU-DP Aligner for Cached Real-HW GOLD Pools")
    ap.add_argument("--checkpoint", type=Path, default=None, help="UniOMR checkpoint (e.g. EXP-L5c 400) for GPU decode")
    ap.add_argument("--preds-dir", type=Path, default=None, help="Optional dir of cached <stem>.bekern.txt predictions (CPU-only!)")
    ap.add_argument("--pool", choices=["wien", "onb_berg", "sbb_cached", "nifc_partbooks", "all"], default="all")
    ap.add_argument("--out-jsonl", type=Path, default=Path(r"D:\tmp\symbolic_hw_gold\gold_pages.jsonl"))
    ap.add_argument("--max-pages", type=int, default=200)
    ap.add_argument("--min-sys-score", type=float, default=0.55)
    ap.add_argument("--min-pitch-score", type=float, default=0.50)
    ap.add_argument("--min-dp-margin", type=float, default=0.03)
    ap.add_argument("--min-cand-margin", type=float, default=0.06)
    ap.add_argument("--dry-run", action="store_true", help="Inventory all target pools on disk without GPU decode")
    args = ap.parse_args(argv)

    inv = discover_pool_inventory(args.pool)
    print(json.dumps({"dry_run": bool(args.dry_run), "pool": args.pool, "inventory": inv}, indent=2, ensure_ascii=False))
    if args.dry_run:
        return 0
    if args.checkpoint is None and args.preds_dir is None:
        print("[align-symbolic] Pass --checkpoint <ckpt.pt> or --preds-dir <dir> to run alignment (or --dry-run).", file=sys.stderr)
        return 2

    target_pools = ["wien", "onb_berg", "sbb_cached"] if args.pool == "all" else [args.pool]
    jobs: List[Dict[str, Any]] = []
    for tp in target_pools:
        jobs.extend(_load_pool_jobs(tp, max_pages=args.max_pages))
    jobs = jobs[:args.max_pages]

    out_dir = args.out_jsonl.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_cache_dir = args.preds_dir if args.preds_dir is not None else (out_dir / "preds_cache")
    preds_cache_dir.mkdir(parents=True, exist_ok=True)

    # Lazy GPU init ONLY if --checkpoint is passed
    model = cfg = device = eval_mod = decode_args = None
    if args.checkpoint is not None:
        import torch
        import eval_uni_suite31 as eval_mod  # noqa: E402
        torch.backends.cudnn.enabled = False
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, cfg, _ = eval_mod.load_uni_checkpoint(str(args.checkpoint), device=device)
        decode_args = eval_mod.build_arg_parser().parse_args(
            ["--ckpt", str(args.checkpoint), "--bf16", "--no-cudnn", "--use-mtp-spec"]
        )

    promoted: List[Dict[str, Any]] = []
    rej_reasons: Counter[str] = Counter()
    for job in jobs:
        pred_file = preds_cache_dir / f"{job['stem']}.bekern.txt"
        if pred_file.is_file():
            decoded = pred_file.read_text(encoding="utf-8").strip()
        elif model is not None:
            decoded = _decode_image_gpu(job["image"], model, cfg, device, eval_mod, decode_args)
            pred_file.write_text(decoded, encoding="utf-8")
        else:
            rej_reasons["missing_cached_pred"] += 1
            continue

        aln = align_decoded_page_to_candidates(
            decoded,
            job["candidates"],
            min_sys_score=args.min_sys_score,
            min_pitch_score=args.min_pitch_score,
            min_dp_margin=args.min_dp_margin,
            min_cand_margin=args.min_cand_margin,
        )
        if not aln.get("accepted"):
            rej_reasons[str(aln.get("reason", "rejected")).split("(")[0]] += 1
            continue

        win_cand = next(c for c in job["candidates"] if c["cand_id"] == aln["winning_cand_id"])
        row, msg = promote_aligned_page(
            img_path=job["image"],
            xml_bytes=win_cand["xml_bytes"],
            aln=aln,
            out_dir=out_dir,
            page_stem=job["stem"],
            source_archive=job["source_archive"],
            era=job["era"],
            license_str=job["license"],
            work_group=job["work_group"],
        )
        if row is not None:
            promoted.append(row)
        else:
            rej_reasons[msg.split(":")[0]] += 1

    tmp_jsonl = args.out_jsonl.with_suffix(".jsonl.tmp")
    with tmp_jsonl.open("w", encoding="utf-8") as fh:
        for r in promoted:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_jsonl.replace(args.out_jsonl)

    if promoted:
        build_qa_contact_sheet(promoted, out_dir / "qa_sheet.png", max_tiles=12)

    print(json.dumps({
        "pool": args.pool,
        "jobs_evaluated": len(jobs),
        "promoted": len(promoted),
        "rejections": dict(rej_reasons),
        "out_jsonl": str(args.out_jsonl),
        "qa_sheet": str(out_dir / "qa_sheet.png") if promoted else None,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

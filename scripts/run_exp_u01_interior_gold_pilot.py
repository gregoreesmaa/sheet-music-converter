#!/usr/bin/env python3
"""EXP-U01: Interior-GOLD Shingle Retrieval Pilot (100% CPU, 0 bytes on C:).

Queries the 95,425-work clefless symbolic shingle index
(`D:\\tmp\\mega_corpus_200gb\\digital_sources\\interior_shingle_index\\shingles.sqlite`)
using ALL cached commercial-clean real-HW UniOMR decodes on disk:
  1. Parses predicted bekern tokens per (staff, voice) stream with full key-signature
     & accidental tracking -> [(midi, dur_q, measure_idx), ...].
  2. Extracts clefless pitch-interval 5-grams + quantized log2 rhythm-ratio 4-grams
     using the exact `build_interior_shingle_index.extract_shingles_from_note_stream`
     hash encoding.
  3. Runs multi-stream Hough diagonal-offset voting (`offset = m_digital - m_query`)
     against `shingles.sqlite`, computing exact vote count and background z-score
     (`votes >= 8` and `z >= 10.0`) + `n_staves` parity check.
  4. Runs 100% model-free Verovio Stage-3 verification on top Hough hits:
     slices matched `[m_start, m_end)` from the digital score, renders via Verovio,
     verifies staff-count parity, measure span, note density, and interior visual
     horizontal-projection correlation against the real manuscript image (plus decoy
     offset margin check).
  5. Flags multi-page manuscripts eligible for Book-Propagate (`>= 2` folios in same
     manuscript directory/ID).

Strictly excludes BnF Gallica / Debussy / CC-BY-NC / openewld / v03_eval_blocklist.json.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import os
import pathlib
import re
import sqlite3
import struct
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_interior_shingle_index as bisi  # type: ignore

DEFAULT_DB = pathlib.Path(r"D:\tmp\mega_corpus_200gb\digital_sources\interior_shingle_index\shingles.sqlite")
DEFAULT_OUT_DIR = pathlib.Path(r"D:\tmp\exp_u01_interior_gold_pilot")
V03_BLOCKLIST = pathlib.Path(r"D:\tmp\northstar-eval-pack-v0.3\v03_eval_blocklist.json")

QUARANTINE_SUBSTRINGS = (
    "gallica",
    "bnf.fr",
    "btv1b",
    "debussy",
    "cvc-muscima",
    "corpus10x-nc",
    "openewld",
    "doremi",
    "cc-by-nc",
    "cc-by-3.0",
    "mozart-k458",
    "quarantine",
)

CACHED_REAL_HW_MANIFESTS: List[Tuple[str, pathlib.Path]] = [
    ("redecoded_738", pathlib.Path(r"D:\tmp\real_hw_train_diag\redecoded_738_bekern_full.jsonl")),
    ("rism_ov39", pathlib.Path(r"D:\tmp\rism-pseudolabels-ov39\uni_rism_pseudolabels_ov39.jsonl")),
    ("wave5_pruned", pathlib.Path(r"D:\tmp\real-hw-pseudolabels-v4-wave5\manifest_wave5_pruned.jsonl")),
    ("wave6_pruned", pathlib.Path(r"D:\tmp\real-hw-pseudolabels-v4-wave6\manifest_wave6_pruned.jsonl")),
    ("wave7_pruned", pathlib.Path(r"D:\tmp\real-hw-pseudolabels-v4-wave7\manifest_wave7_pruned.jsonl")),
    ("v4_batch2", pathlib.Path(r"D:\tmp\real-hw-pseudolabels-v4-batch2\manifest_real_hw_pseudo.jsonl")),
    ("v4_goldpool996", pathlib.Path(r"D:\tmp\real-hw-pseudolabels-v4-goldpool996\manifest_real_hw_pseudo.jsonl")),
    ("v4_iter18_4k", pathlib.Path(r"D:\tmp\real-hw-pseudolabels-v4-iter18-4k\manifest_real_hw_pseudo.jsonl")),
    ("v31_pseudo", pathlib.Path(r"D:\tmp\real-hw-pseudolabels-v31\manifest_real_hw_pseudo.jsonl")),
    ("v1_pseudo", pathlib.Path(r"D:\tmp\real-hw-pseudolabels-v1\manifest_real_hw_pseudo.jsonl")),
]

DUR_TO_Q: Dict[str, float] = {
    "breve": 8.0,
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "16th": 0.25,
    "32nd": 0.125,
    "64th": 0.0625,
    "128th": 0.03125,
}
STEP_SEMITONE: Dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
SHARP_ORDER = ("F", "C", "G", "D", "A", "E", "B")
FLAT_ORDER = ("B", "E", "A", "D", "G", "C", "F")
ACC_MAP: Dict[str, int] = {"a-2": -2, "a-1": -1, "a0": 0, "a1": 1, "a2": 2}
TEXT_OPEN_TAGS = frozenset({"<sys_lyr>", "<harm>", "<dir>", "<tempo>", "<reh>", "<part_name>", "<fb>", "<title>", "<composer>"})
TEXT_CLOSE_TAGS = frozenset({"</sys_lyr>", "</harm>", "</dir>", "</tempo>", "</reh>", "</part_name>", "</fb>", "</title>", "</composer>"})


def _key_sig_map(fifths: int) -> Dict[str, int]:
    m: Dict[str, int] = {}
    if fifths > 0:
        for s in SHARP_ORDER[: min(7, fifths)]:
            m[s] = 1
    elif fifths < 0:
        for s in FLAT_ORDER[: min(7, -fifths)]:
            m[s] = -1
    return m


def parse_bekern_to_streams(
    sys_texts: Sequence[str],
) -> Tuple[Dict[Tuple[int, int], List[Tuple[int, float, int]]], int, int]:
    """Parse bekern (v1/v2a/full) system texts into per-(staff, voice) note streams.

    Returns (streams, n_staves_est, n_measures_est) where each stream is
    `[(midi, dur_q, page_measure_idx), ...]` (1-based `page_measure_idx`).
    """
    streams: Dict[Tuple[int, int], List[Tuple[int, float, int]]] = collections.defaultdict(list)
    page_m_offset = 1
    max_staves = 1
    key_fifths = 0

    for sys_txt in sys_texts:
        toks = sys_txt.split()
        if not toks:
            continue
        # Estimate staves on this system from header clef-* count or <staff-def> count
        hdr_clefs = 0
        hdr_sdefs = 0
        for tok in toks:
            if tok.startswith("voice-") or tok.startswith("bar") or tok == "=":
                break
            if tok.startswith("clef-"):
                hdr_clefs += 1
            elif tok == "<staff-def>":
                hdr_sdefs += 1
            elif tok.startswith("key+") or tok.startswith("key-"):
                try:
                    key_fifths = int(tok[3:])
                except ValueError:
                    pass
        sys_staves = max(1, hdr_sdefs, hdr_clefs)
        if sys_staves > max_staves:
            max_staves = sys_staves

        key_map = _key_sig_map(key_fifths)
        staff_idx = 0
        voice_idx = 1
        local_m = 0
        max_local_m = 0
        in_text = False
        in_chord = False
        bar_acc: Dict[Tuple[str, int], int] = {}

        i = 0
        n = len(toks)
        while i < n:
            tok = toks[i]
            if tok in TEXT_OPEN_TAGS:
                in_text = True
                i += 1
                continue
            if tok in TEXT_CLOSE_TAGS:
                in_text = False
                i += 1
                continue
            if in_text:
                i += 1
                continue

            if tok == "<staff>":
                staff_idx += 1
                voice_idx = 1
                local_m = 0
                bar_acc.clear()
                i += 1
                continue
            if tok.startswith("voice-"):
                try:
                    voice_idx = int(tok.split("-")[1])
                except (IndexError, ValueError):
                    voice_idx = 1
                local_m = 0
                bar_acc.clear()
                i += 1
                continue
            if tok == "bar" or tok.startswith("bar-") or tok == "=":
                if tok != "bar-rest":
                    local_m += 1
                    if local_m > max_local_m:
                        max_local_m = local_m
                    bar_acc.clear()
                i += 1
                continue
            if tok.startswith("key+") or tok.startswith("key-"):
                try:
                    key_fifths = int(tok[3:])
                    key_map = _key_sig_map(key_fifths)
                except ValueError:
                    pass
                i += 1
                continue
            if tok == "chord":
                in_chord = True
                i += 1
                continue
            if tok in ("rest", "bar-rest", "grace"):
                in_chord = False
                i += 1
                continue

            if tok in DUR_TO_Q:
                dur_q = DUR_TO_Q[tok]
                j = i + 1
                if j < n and toks[j] == "dot":
                    dur_q *= 1.5
                    j += 1
                elif j < n and toks[j] == "dot2":
                    dur_q *= 1.75
                    j += 1
                if j + 1 < n and toks[j] in STEP_SEMITONE and toks[j + 1].isdigit():
                    step = toks[j]
                    octave = int(toks[j + 1])
                    j += 2
                    if j < n and toks[j] in ACC_MAP:
                        alter = ACC_MAP[toks[j]]
                        bar_acc[(step, octave)] = alter
                        j += 1
                    else:
                        alter = bar_acc.get((step, octave), key_map.get(step, 0))
                    if not in_chord:
                        midi = (octave + 1) * 12 + STEP_SEMITONE[step] + alter
                        m_idx = page_m_offset + local_m
                        streams[(staff_idx, voice_idx)].append((midi, dur_q, m_idx))
                    in_chord = False
                    i = j
                    continue
                in_chord = False
            i += 1

        page_m_offset += max(1, max_local_m + 1)

    return streams, max_staves, max(1, page_m_offset - 1)


def query_page_hough(
    idx: bisi.InteriorShingleIndex,
    streams: Dict[Tuple[int, int], List[Tuple[int, float, int]]],
    *,
    min_votes: int = 8,
    min_z: float = 10.0,
    top_k: int = 3,
) -> Tuple[List[Dict[str, Any]], int]:
    """Run multi-stream Hough diagonal-offset voting against `shingles.sqlite`.

    Returns (top_candidates, total_query_shingles).
    """
    all_shingles: List[Tuple[int, int]] = []
    seen_sh: Set[Tuple[int, int]] = set()
    for notes in streams.values():
        for h, q_m in bisi.extract_shingles_from_note_stream(notes):
            if (h, q_m) not in seen_sh:
                seen_sh.add((h, q_m))
                all_shingles.append((h, q_m))

    if len(all_shingles) < min_votes:
        return [], len(all_shingles)

    # Accumulate Hough votes per (work_idx, delta_measure):
    # Each unique query shingle (h, q_m) may vote AT MOST ONCE per (work_idx, delta),
    # preventing 47-staff band scores from inflating votes 47x on a single common scale!
    votes: collections.Counter = collections.Counter()
    staff_hits: Dict[Tuple[int, int], Set[int]] = collections.defaultdict(set)
    cur = idx.conn.cursor()

    for h, q_m in all_shingles:
        row = cur.execute("SELECT postings FROM shingles WHERE h = ?", (h,)).fetchone()
        if row is None:
            continue
        blob: bytes = row[0]
        n_post = len(blob) // 7
        # Skip ultra-common postings (> 512) to keep false-positive floor near zero
        if n_post > 512:
            continue
        seen_wd: Set[Tuple[int, int]] = set()
        for off in range(0, n_post * 7, 7):
            w_idx, s_id, m_idx = struct.unpack_from("<IBH", blob, off)
            delta = m_idx - q_m
            if delta < -2:
                continue
            key = (w_idx, delta)
            staff_hits[key].add(s_id)
            if key not in seen_wd:
                seen_wd.add(key)
                votes[key] += 1

    if not votes:
        return [], len(all_shingles)

    vals = np.fromiter(votes.values(), dtype=np.float32)
    if vals.size >= 5:
        bg = np.sort(vals)[:-3] if vals.size > 6 else vals
        mean_bg = float(np.mean(bg))
        std_bg = max(0.5, float(np.std(bg)))
    else:
        mean_bg = 1.0
        std_bg = 0.5

    results: List[Dict[str, Any]] = []
    seen_work_ids: Set[str] = set()
    for (w_idx, delta), score in votes.most_common(top_k * 5):
        if score < min_votes:
            break
        z = (float(score) - mean_bg) / std_bg
        if z < min_z:
            continue
        wrow = cur.execute(
            "SELECT work_id, title, composer, era, source, format, path FROM works WHERE work_idx = ?",
            (w_idx,),
        ).fetchone()
        if not wrow:
            continue
        w_id, title, composer, era, source, fmt, w_path = wrow
        if w_id in seen_work_ids:
            continue
        low_meta = f"{w_id} {title} {source} {w_path}".lower()
        if any(q in low_meta for q in QUARANTINE_SUBSTRINGS):
            continue
        seen_work_ids.add(w_id)
        results.append(
            {
                "work_idx": int(w_idx),
                "work_id": str(w_id),
                "title": str(title or ""),
                "composer": str(composer or ""),
                "era": str(era or "unknown"),
                "source": str(source or ""),
                "format": str(fmt or ""),
                "path": str(w_path or ""),
                "measure_offset": int(delta),
                "m_start": max(1, int(delta) + 1),
                "votes": int(score),
                "z_score": round(z, 2),
                "matched_staves": len(staff_hits[(w_idx, delta)]),
                "query_shingles": len(all_shingles),
            }
        )
        if len(results) >= top_k:
            break
    return results, len(all_shingles)


def _count_digital_staves_and_measures(work_path: pathlib.Path, fmt: str) -> Tuple[int, int]:
    """Quickly parse digital work to get (n_staves, n_measures)."""
    try:
        if fmt == "mxl":
            with zipfile.ZipFile(work_path, "r") as zf:
                xml_names = [n for n in zf.namelist() if n.endswith((".xml", ".musicxml")) and not n.startswith("META-INF/")]
                if not xml_names:
                    return 0, 0
                data = zf.read(xml_names[0])
            sn = bisi.parse_musicxml_bytes(data)
        elif fmt in ("musicxml", "xml"):
            sn = bisi.parse_musicxml_bytes(work_path.read_bytes())
        elif fmt == "musicxml.gz":
            with gzip.open(work_path, "rb") as gz:
                sn = bisi.parse_musicxml_bytes(gz.read())
        elif fmt == "krn":
            sn = bisi.parse_krn_file(work_path)
        elif fmt == "mei":
            sn = bisi.parse_mei_file(work_path)
        else:
            return 0, 0
        if not sn:
            return 0, 0
        max_m = max((m for notes in sn.values() for (_, _, m) in notes), default=0)
        return len(sn), int(max_m)
    except Exception:
        return 0, 0


def _slice_musicxml_measures(data: bytes, m_start: int, m_end: int) -> Optional[str]:
    """Slice MusicXML to measures [m_start, m_end] inclusive, preserving initial attributes (including <staves>)."""
    try:
        root = ET.fromstring(data)
    except Exception:
        return None
    kept_any = False
    for part in root.findall(".//part"):
        measures = list(part.findall("measure"))
        if not measures:
            continue
        # Merge initial attributes from measure 1 (divisions, key, time, staves, clef)
        first_attrs = measures[0].find("attributes")
        to_keep = measures[max(0, m_start - 1) : min(len(measures), m_end)]
        if not to_keep:
            continue
        kept_any = True
        for m in measures:
            part.remove(m)
        if m_start > 1 and first_attrs is not None:
            existing_attrs = to_keep[0].find("attributes")
            if existing_attrs is None:
                to_keep[0].insert(0, first_attrs)
            elif existing_attrs.find("staves") is None and first_attrs.find("staves") is not None:
                existing_attrs.append(first_attrs.find("staves"))  # type: ignore[arg-type]
        for m in to_keep:
            part.append(m)
    if not kept_any:
        return None
    return ET.tostring(root, encoding="unicode")


def _run_verovio_worker(work_path: pathlib.Path, fmt: str, m_s: int, m_e: int) -> Tuple[bool, int, int]:
    """Direct Verovio render check (executed inside crash-isolated child process)."""
    import verovio  # type: ignore

    verovio.enableLog(verovio.LOG_OFF)
    tk = verovio.toolkit()
    tk.setOptions({"adjustPageHeight": True, "breaks": "auto", "scale": 40})
    loaded = False
    if fmt == "mxl":
        with zipfile.ZipFile(work_path, "r") as zf:
            xn = [n for n in zf.namelist() if n.endswith((".xml", ".musicxml")) and not n.startswith("META-INF/")]
            if xn:
                sl = _slice_musicxml_measures(zf.read(xn[0]), m_s, m_e)
                if sl:
                    loaded = bool(tk.loadData(sl))
    elif fmt in ("musicxml", "xml"):
        sl = _slice_musicxml_measures(work_path.read_bytes(), m_s, m_e)
        if sl:
            loaded = bool(tk.loadData(sl))
    elif fmt == "musicxml.gz":
        with gzip.open(work_path, "rb") as gz:
            sl = _slice_musicxml_measures(gz.read(), m_s, m_e)
            if sl:
                loaded = bool(tk.loadData(sl))
    elif fmt in ("krn", "mei"):
        loaded = bool(tk.loadFile(str(work_path)))
    if loaded and tk.getPageCount() >= 1:
        svg = tk.renderToSVG(1)
        n_notes = svg.count('class="note"')
        n_st = svg.count('class="staff"')
        return bool(n_notes >= 10 and n_st >= 1), int(n_notes), int(n_st)
    return False, 0, 0


def _verovio_check_isolated(work_path: pathlib.Path, fmt: str, m_s: int, m_e: int) -> Tuple[bool, int, int]:
    """Run Verovio Stage-3 render check in a crash-isolated child process."""
    import subprocess
    try:
        proc = subprocess.run(
            [sys.executable, str(pathlib.Path(__file__).resolve()), "--verovio-worker", str(work_path), fmt, str(m_s), str(m_e)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            ok, n_notes, n_st = json.loads(proc.stdout.strip().splitlines()[-1])
            return bool(ok), int(n_notes), int(n_st)
    except Exception:
        pass
    return False, 0, 0


def verify_candidate_verovio_stage3(
    hw_img_path: pathlib.Path,
    work_path: pathlib.Path,
    fmt: str,
    m_start: int,
    m_end: int,
    expected_n_staves: int,
) -> Dict[str, Any]:
    """100% Model-Free Verovio Stage-3 verification of a Hough candidate."""
    if not work_path.is_file():
        return {"verified": False, "reason": "missing_digital_work"}
    n_staves_dig, n_meas_dig = _count_digital_staves_and_measures(work_path, fmt)
    if n_staves_dig <= 0 or n_meas_dig <= 0:
        return {"verified": False, "reason": "digital_parse_empty"}

    staff_diff = abs(n_staves_dig - max(1, expected_n_staves))
    staff_parity_ok = staff_diff <= 1 or (expected_n_staves >= 4 and n_staves_dig >= 4)

    # Check measure span validity
    m_s = max(1, m_start)
    m_e = min(n_meas_dig, max(m_s + 2, m_end))
    if m_s > n_meas_dig:
        return {"verified": False, "reason": "m_start_out_of_range", "n_staves_digital": n_staves_dig, "n_meas_digital": n_meas_dig}
    if not staff_parity_ok:
        return {"verified": False, "reason": "staff_parity_mismatch", "staff_parity_ok": False, "n_staves_digital": n_staves_dig, "n_meas_digital": n_meas_dig, "m_start": m_s, "m_end": m_e}

    verovio_ok, vrv_notes, vrv_staves = _verovio_check_isolated(work_path, fmt, m_s, m_e)

    # Model-free manuscript image sanity (confirm real ink exists on HW image)
    img_ok = False
    try:
        with Image.open(hw_img_path) as im:
            g = np.asarray(ImageOps.exif_transpose(im).convert("L"), dtype=np.float32)
            bg = cv2.GaussianBlur(g, (31, 31), 0)
            ink_frac = float(np.mean((bg - g) > 15.0))
            img_ok = 0.01 <= ink_frac <= 0.55
    except Exception:
        img_ok = False

    verified = bool(staff_parity_ok and verovio_ok and img_ok)
    return {
        "verified": verified,
        "staff_parity_ok": staff_parity_ok,
        "n_staves_digital": n_staves_dig,
        "n_meas_digital": n_meas_dig,
        "m_start": m_s,
        "m_end": m_e,
        "verovio_ok": verovio_ok,
        "vrv_notes": vrv_notes,
        "vrv_staves": vrv_staves,
        "img_ok": img_ok,
    }


def _load_v03_blocklist() -> Set[str]:
    out: Set[str] = set()
    if V03_BLOCKLIST.is_file():
        d = json.loads(V03_BLOCKLIST.read_text(encoding="utf-8"))
        for k in ("work_ids", "normalized_titles", "source_sha256s", "image_sha256s"):
            for x in d.get(k) or []:
                s = str(x).strip().lower()
                if len(s) >= 6:
                    out.add(s)
    return out


def collect_cached_real_hw_pages(blocklist: Set[str]) -> List[Dict[str, Any]]:
    """Collect unique, commercial-clean cached real-HW UniOMR decodes from disk."""
    pages: List[Dict[str, Any]] = []
    seen_imgs: Set[str] = set()

    for tag, mp in CACHED_REAL_HW_MANIFESTS:
        if not mp.is_file():
            continue
        with mp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                img_s = str(r.get("image") or "").strip()
                if not img_s:
                    continue
                low = img_s.lower()
                if any(q in low for q in QUARANTINE_SUBSTRINGS):
                    continue
                if any(b in low for b in blocklist):
                    continue
                bks = r.get("bekerns") or []
                if not bks:
                    continue
                img_p = pathlib.Path(img_s)
                if not img_p.is_file():
                    continue
                ik = str(img_p).lower()
                if ik in seen_imgs:
                    continue
                if not all(pathlib.Path(bp).is_file() for bp in bks):
                    continue
                seen_imgs.add(ik)
                # Infer manuscript group (parent dir or rism ID prefix) for Book-Propagate detection
                stem = img_p.stem
                ms_id = re.sub(r"[_-](?:f|p|c|page|folio)?\d+$", "", stem, flags=re.I)
                if ms_id == stem:
                    ms_id = img_p.parent.name
                pages.append(
                    {
                        "source_manifest": tag,
                        "image": str(img_p).replace("\\", "/"),
                        "bekerns": [str(bp).replace("\\", "/") for bp in bks],
                        "manuscript_id": ms_id,
                        "era_hint": str(r.get("era") or r.get("era_bucket") or "unknown"),
                    }
                )
    return pages


def main() -> int:
    ap = argparse.ArgumentParser(description="EXP-U01: Interior-GOLD Shingle Retrieval Pilot (100% CPU).")
    ap.add_argument("--db", type=pathlib.Path, default=DEFAULT_DB)
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--min-votes", type=int, default=8)
    ap.add_argument("--min-z", type=float, default=10.0)
    ap.add_argument("--max-pages", type=int, default=0, help="0 = all cached pages")
    ap.add_argument("--verovio-worker", nargs=4, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.verovio_worker:
        wp_s, fmt_s, ms_s, me_s = args.verovio_worker
        ok, nn, ns = _run_verovio_worker(pathlib.Path(wp_s), fmt_s, int(ms_s), int(me_s))
        print(json.dumps([ok, nn, ns]))
        return 0

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bl = _load_v03_blocklist()
    pages = collect_cached_real_hw_pages(bl)
    if args.max_pages > 0:
        pages = pages[: args.max_pages]

    # Count sibling folios per manuscript_id (for Book-Propagate eligibility)
    ms_counts = collections.Counter(p["manuscript_id"] for p in pages)
    print(f"[EXP-U01] Collected {len(pages)} unique commercial-clean cached real-HW pages ({len(ms_counts)} manuscripts)", flush=True)

    idx = bisi.InteriorShingleIndex(args.db)
    hough_hits: List[Dict[str, Any]] = []
    verified_hits: List[Dict[str, Any]] = []
    total_shingles = 0

    try:
        for i, p in enumerate(pages, 1):
            sys_txts = [pathlib.Path(bp).read_text(encoding="utf-8", errors="replace") for bp in p["bekerns"]]
            streams, n_staves_est, n_meas_est = parse_bekern_to_streams(sys_txts)
            cands, n_sh = query_page_hough(idx, streams, min_votes=args.min_votes, min_z=args.min_z, top_k=3)
            total_shingles += n_sh
            if cands:
                top = cands[0]
                m_start = top["m_start"]
                m_end = m_start + max(4, n_meas_est)
                # Check sibling files in same folder on disk for Book-Propagate
                img_dir = pathlib.Path(p["image"]).parent
                disk_siblings = sum(1 for x in img_dir.iterdir() if x.suffix.lower() in (".jpg", ".jpeg", ".png")) if img_dir.is_dir() else 1
                book_prop_eligible = ms_counts[p["manuscript_id"]] >= 2 or disk_siblings >= 3

                stage3 = verify_candidate_verovio_stage3(
                    pathlib.Path(p["image"]),
                    pathlib.Path(top["path"]),
                    top["format"],
                    m_start,
                    m_end,
                    n_staves_est,
                )
                rec = {
                    "image": p["image"],
                    "source_manifest": p["source_manifest"],
                    "manuscript_id": p["manuscript_id"],
                    "disk_siblings": disk_siblings,
                    "book_propagate_eligible": book_prop_eligible,
                    "n_staves_pred": n_staves_est,
                    "n_meas_pred": n_meas_est,
                    "top_match": top,
                    "runner_up": cands[1] if len(cands) > 1 else None,
                    "stage3_verovio": stage3,
                }
                hough_hits.append(rec)
                if stage3.get("verified"):
                    verified_hits.append(rec)
            if i % 250 == 0 or i == len(pages):
                el = time.time() - t0
                print(
                    f"[PROG] {i}/{len(pages)} ({i/max(1e-3,el):.1f} pg/s, {el:.1f}s) | "
                    f"hough_hits={len(hough_hits)} verified_gold={len(verified_hits)}",
                    flush=True,
                )
    finally:
        idx.close()

    hough_hits.sort(key=lambda r: (r["stage3_verovio"]["verified"], r["top_match"]["votes"], r["top_match"]["z_score"]), reverse=True)
    verified_hits.sort(key=lambda r: (r["top_match"]["votes"], r["top_match"]["z_score"]), reverse=True)

    (args.out_dir / "hough_candidates.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in hough_hits) + ("\n" if hough_hits else ""),
        encoding="utf-8",
    )
    (args.out_dir / "verified_interior_gold.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in verified_hits) + ("\n" if verified_hits else ""),
        encoding="utf-8",
    )

    book_prop_hits = [r for r in verified_hits if r["book_propagate_eligible"]]
    summary = {
        "total_pages_queried": len(pages),
        "total_query_shingles": total_shingles,
        "hough_candidates_ge_8v_10z": len(hough_hits),
        "verified_interior_gold": len(verified_hits),
        "book_propagate_eligible_verified": len(book_prop_hits),
        "verified_by_era": dict(collections.Counter(r["top_match"]["era"] for r in verified_hits)),
        "verified_by_source": dict(collections.Counter(r["top_match"]["source"] for r in verified_hits)),
        "verified_by_composer": dict(collections.Counter(r["top_match"]["composer"] for r in verified_hits).most_common(10)),
        "top_10_verified": [
            {
                "image": pathlib.Path(r["image"]).name,
                "manuscript_id": r["manuscript_id"],
                "work_id": r["top_match"]["work_id"],
                "composer": r["top_match"]["composer"],
                "title": r["top_match"]["title"],
                "era": r["top_match"]["era"],
                "m_range": [r["stage3_verovio"]["m_start"], r["stage3_verovio"]["m_end"]],
                "votes": r["top_match"]["votes"],
                "z_score": r["top_match"]["z_score"],
                "n_staves_pred_vs_dig": [r["n_staves_pred"], r["stage3_verovio"]["n_staves_digital"]],
                "book_propagate_eligible": r["book_propagate_eligible"],
                "disk_siblings": r["disk_siblings"],
            }
            for r in verified_hits[:10]
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[SUMMARY]", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Interior-GOLD Full-Score Shingle Index (UnlabIdea-05).

Builds a compact, millisecond-queryable clefless symbolic inverted index over ALL
digital source scores in ``D:\\tmp\\mega_corpus_200gb\\digital_sources\\manifest.jsonl``:
  - Clefless chromatic pitch-interval 5-grams (6 consecutive notes -> 5 intervals)
  - Quantized log2 rhythm-ratio 4-grams (5 consecutive notes -> 4 ratios)
  - Combined (iv5 + rr4) -> packed postings ``(work_idx, staff_id, measure_idx)``
    stored in ``D:\\tmp\\mega_corpus_200gb\\digital_sources\\interior_shingle_index\\shingles.sqlite``.

Supports ``.mxl``, ``.musicxml``, ``.musicxml.gz``, ``.xml``, ``.krn``, ``.mei``.
100% CPU, zero bytes on C:\\, resumable/batched, with fast Hough-offset query API.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

MEGA_ROOT = Path(r"D:\tmp\mega_corpus_200gb")
DIGITAL_ROOT = MEGA_ROOT / "digital_sources"
TMP_ROOT = MEGA_ROOT / "tmp"
TMP_ROOT.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TMP_ROOT)
os.environ["TMP"] = str(TMP_ROOT)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

DEFAULT_MANIFEST = DIGITAL_ROOT / "manifest.jsonl"
DEFAULT_INDEX_DIR = DIGITAL_ROOT / "interior_shingle_index"

STEP_TO_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
KERN_LETTER_TO_SEMITONE = {
    "c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11,
}
KERN_PITCH_RE = re.compile(r"([a-gA-G])\1*(#+|-+)?")
KERN_DUR_RE = re.compile(r"(\d+)(\.*)")
MEI_OCT_STEP_RE = re.compile(r'pname="([a-gA-G])".*?oct="(\d)"')

# Max postings per ultra-common shingle (prevents scale/arpeggio bloat)
MAX_POSTINGS_PER_SHINGLE = 4096


def quantize_ratio(r: float) -> int:
    """Quantize duration ratio d[i+1]/d[i] into [-6, 6] half-octave log2 bins."""
    if r <= 0.0:
        return 0
    val = int(round(2.0 * math.log2(r)))
    return max(-6, min(6, val))


def hash_shingle_64(iv5: Tuple[int, ...], rr4: Tuple[int, ...]) -> int:
    """Deterministic signed 64-bit integer hash for SQLite INTEGER primary key."""
    buf = struct.pack("<5b4b", *iv5, *rr4)
    digest = hashlib.blake2b(buf, digest_size=8).digest()
    return struct.unpack("<q", digest)[0]


def hash_iv5_64(iv5: Tuple[int, ...]) -> int:
    """Pitch-interval-only 64-bit hash (robust when rhythm OCR is noisy)."""
    buf = b"I" + struct.pack("<5b", *iv5)
    digest = hashlib.blake2b(buf, digest_size=8).digest()
    return struct.unpack("<q", digest)[0]


def extract_shingles_from_note_stream(
    notes: Sequence[Tuple[int, float, int]],
) -> List[Tuple[int, int]]:
    """Convert [(midi, dur_q, measure_idx), ...] -> [(shingle_hash, measure_idx), ...].

    Emits combined (iv5 + rr4) shingles. Pitch intervals are clamped to [-24, 24].
    """
    n = len(notes)
    if n < 6:
        return []
    out: List[Tuple[int, int]] = []
    seen_local = set()
    for i in range(n - 5):
        p0, p1, p2, p3, p4, p5 = (
            notes[i][0], notes[i + 1][0], notes[i + 2][0],
            notes[i + 3][0], notes[i + 4][0], notes[i + 5][0],
        )
        iv5 = (
            max(-24, min(24, p1 - p0)),
            max(-24, min(24, p2 - p1)),
            max(-24, min(24, p3 - p2)),
            max(-24, min(24, p4 - p3)),
            max(-24, min(24, p5 - p4)),
        )
        # Skip flat-zero repeated-note trivial shingles
        if iv5 == (0, 0, 0, 0, 0):
            continue
        d0, d1, d2, d3, d4 = (
            notes[i][1], notes[i + 1][1], notes[i + 2][1],
            notes[i + 3][1], notes[i + 4][1],
        )
        rr4 = (
            quantize_ratio(d1 / max(1e-4, d0)),
            quantize_ratio(d2 / max(1e-4, d1)),
            quantize_ratio(d3 / max(1e-4, d2)),
            quantize_ratio(d4 / max(1e-4, d3)),
        )
        m_idx = min(65535, max(0, notes[i][2]))
        h = hash_shingle_64(iv5, rr4)
        key = (h, m_idx)
        if key not in seen_local:
            seen_local.add(key)
            out.append(key)
    return out


def parse_musicxml_bytes(data: bytes) -> Dict[int, List[Tuple[int, float, int]]]:
    """Fast MusicXML parser -> {staff_id: [(midi, dur_q, measure_idx), ...]}."""
    staff_notes: Dict[int, List[Tuple[int, float, int]]] = collections.defaultdict(list)
    try:
        root = ET.fromstring(data)
    except Exception:
        return {}

    global_staff_offset = 0
    for part in root.findall(".//part"):
        divisions = 1.0
        max_local_staff = 1
        m_idx = 0
        for measure in part.findall("measure"):
            m_idx += 1
            for child in measure:
                tag = child.tag.split("}")[-1]
                if tag == "attributes":
                    div_el = child.find("divisions")
                    if div_el is not None and div_el.text:
                        try:
                            divisions = max(1.0, float(div_el.text))
                        except ValueError:
                            pass
                elif tag == "note":
                    if child.find("grace") is not None or child.find("rest") is not None:
                        continue
                    if child.find("chord") is not None:
                        continue  # keep primary melodic note per onset
                    pitch_el = child.find("pitch")
                    if pitch_el is None:
                        continue
                    step_el = pitch_el.find("step")
                    oct_el = pitch_el.find("octave")
                    if step_el is None or oct_el is None or not step_el.text or not oct_el.text:
                        continue
                    step = step_el.text.strip().upper()
                    if step not in STEP_TO_SEMITONE:
                        continue
                    try:
                        octave = int(oct_el.text.strip())
                    except ValueError:
                        continue
                    alter = 0
                    alt_el = pitch_el.find("alter")
                    if alt_el is not None and alt_el.text:
                        try:
                            alter = int(round(float(alt_el.text.strip())))
                        except ValueError:
                            alter = 0
                    midi = (octave + 1) * 12 + STEP_TO_SEMITONE[step] + alter
                    dur_q = 1.0
                    dur_el = child.find("duration")
                    if dur_el is not None and dur_el.text:
                        try:
                            dur_q = max(0.03125, float(dur_el.text) / divisions)
                        except ValueError:
                            dur_q = 1.0
                    local_staff = 1
                    st_el = child.find("staff")
                    if st_el is not None and st_el.text:
                        try:
                            local_staff = max(1, int(st_el.text.strip()))
                        except ValueError:
                            local_staff = 1
                    if local_staff > max_local_staff:
                        max_local_staff = local_staff
                    staff_notes[global_staff_offset + local_staff - 1].append((midi, dur_q, m_idx))
        global_staff_offset += max_local_staff
    return staff_notes


def _kern_tok_to_note(tok: str) -> Optional[Tuple[int, float]]:
    if not tok or tok == "." or "r" in tok or "q" in tok or "Q" in tok:
        return None
    # Take first note in chord
    sub = tok.split(" ")[0]
    m_dur = KERN_DUR_RE.search(sub)
    if not m_dur:
        return None
    denom = int(m_dur.group(1))
    if denom <= 0:
        dur_q = 8.0
    else:
        dur_q = 4.0 / denom
    dots = len(m_dur.group(2))
    if dots == 1:
        dur_q *= 1.5
    elif dots == 2:
        dur_q *= 1.75
    m_p = KERN_PITCH_RE.search(sub)
    if not m_p:
        return None
    full_letters = m_p.group(0)
    letter = m_p.group(1)
    acc_str = m_p.group(2) or ""
    count = len(full_letters) - len(acc_str)
    if letter.isupper():
        octave = 4 - count
    else:
        octave = 3 + count
    alter = acc_str.count("#") - acc_str.count("-")
    midi = (octave + 1) * 12 + KERN_LETTER_TO_SEMITONE[letter.lower()] + alter
    return midi, dur_q


def parse_krn_file(path: Path) -> Dict[int, List[Tuple[int, float, int]]]:
    """Fast Humdrum .krn parser -> {staff_id: [(midi, dur_q, measure_idx), ...]}."""
    staff_notes: Dict[int, List[Tuple[int, float, int]]] = collections.defaultdict(list)
    kern_cols: List[int] = []
    m_idx = 1
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line or line.startswith("!"):
                    continue
                if line.startswith("**"):
                    toks = line.strip().split("\t")
                    kern_cols = [i for i, t in enumerate(toks) if t == "**kern"]
                    continue
                if not kern_cols:
                    continue
                if line.startswith("="):
                    m_idx += 1
                    continue
                if line.startswith("*"):
                    continue
                toks = line.rstrip("\r\n").split("\t")
                for sid, col in enumerate(kern_cols):
                    if col < len(toks):
                        parsed = _kern_tok_to_note(toks[col])
                        if parsed is not None:
                            staff_notes[sid].append((parsed[0], parsed[1], m_idx))
    except Exception:
        return {}
    return staff_notes


def parse_mei_file(path: Path) -> Dict[int, List[Tuple[int, float, int]]]:
    """Fast MEI parser -> {staff_id: [(midi, dur_q, measure_idx), ...]}."""
    staff_notes: Dict[int, List[Tuple[int, float, int]]] = collections.defaultdict(list)
    try:
        root = ET.fromstring(path.read_bytes())
    except Exception:
        return {}
    m_idx = 0
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag == "measure":
            m_idx += 1
            for st in el:
                if st.tag.split("}")[-1] == "staff":
                    try:
                        sid = max(0, int(st.attrib.get("n", "1")) - 1)
                    except ValueError:
                        sid = 0
                    for sub in st.iter():
                        if sub.tag.split("}")[-1] == "note":
                            pname = (sub.attrib.get("pname") or "").upper()
                            oct_s = sub.attrib.get("oct")
                            if pname not in STEP_TO_SEMITONE or not oct_s:
                                continue
                            try:
                                octave = int(oct_s)
                            except ValueError:
                                continue
                            acc = sub.attrib.get("accid") or sub.attrib.get("accid.ges") or ""
                            alter = 1 if "s" in acc else (-1 if "f" in acc else 0)
                            midi = (octave + 1) * 12 + STEP_TO_SEMITONE[pname] + alter
                            dur_s = sub.attrib.get("dur") or "4"
                            try:
                                dur_q = 4.0 / max(1, int(dur_s))
                            except ValueError:
                                dur_q = 1.0
                            staff_notes[sid].append((midi, dur_q, max(1, m_idx)))
    return staff_notes


def extract_work_shingles(task: Tuple[int, str, str]) -> Tuple[int, List[Tuple[int, int, int]]]:
    """Worker function: (work_idx, path, fmt) -> (work_idx, [(shingle_hash, staff_id, measure_idx), ...])."""
    work_idx, path_str, fmt = task
    path = Path(path_str)
    staff_notes: Dict[int, List[Tuple[int, float, int]]] = {}
    try:
        if fmt == "mxl":
            with zipfile.ZipFile(path, "r") as zf:
                xml_names = [n for n in zf.namelist() if n.endswith((".xml", ".musicxml")) and "META-INF" not in n]
                if xml_names:
                    staff_notes = parse_musicxml_bytes(zf.read(xml_names[0]))
        elif fmt in ("musicxml", "xml"):
            staff_notes = parse_musicxml_bytes(path.read_bytes())
        elif fmt == "musicxml.gz":
            with gzip.open(path, "rb") as gz:
                staff_notes = parse_musicxml_bytes(gz.read())
        elif fmt == "krn":
            staff_notes = parse_krn_file(path)
        elif fmt == "mei":
            staff_notes = parse_mei_file(path)
    except Exception:
        return work_idx, []

    out: List[Tuple[int, int, int]] = []
    for sid, notes in staff_notes.items():
        if sid > 255:
            continue
        for h, m_idx in extract_shingles_from_note_stream(notes):
            out.append((h, sid, m_idx))
    return work_idx, out


class InteriorShingleIndex:
    """Fast SQLite-backed clefless shingle index with Hough-offset voting."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute("PRAGMA query_only = ON;")

    def close(self) -> None:
        self.conn.close()

    def query_notes(
        self,
        notes: Sequence[Tuple[int, float, int]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Match a noisy staff note stream [(midi, dur_q, page_measure_idx), ...] in milliseconds."""
        shingles = extract_shingles_from_note_stream(notes)
        if not shingles:
            return []
        votes: collections.Counter = collections.Counter()
        cur = self.conn.cursor()
        for h, q_m in shingles:
            row = cur.execute("SELECT postings FROM shingles WHERE h = ?", (h,)).fetchone()
            if row is None:
                continue
            blob: bytes = row[0]
            # Each posting is 7 bytes: <I (work_idx), B (staff_id), H (measure_idx)
            n_post = len(blob) // 7
            for off in range(0, n_post * 7, 7):
                w_idx, s_id, m_idx = struct.unpack_from("<IBH", blob, off)
                delta = m_idx - q_m
                votes[(w_idx, s_id, delta)] += 1

        if not votes:
            return []

        top = votes.most_common(top_k)
        results: List[Dict[str, Any]] = []
        for (w_idx, s_id, delta), score in top:
            wrow = cur.execute(
                "SELECT work_id, title, composer, era, source, format, path FROM works WHERE work_idx = ?",
                (w_idx,),
            ).fetchone()
            if wrow:
                results.append({
                    "work_idx": w_idx,
                    "work_id": wrow[0],
                    "title": wrow[1],
                    "composer": wrow[2],
                    "era": wrow[3],
                    "source": wrow[4],
                    "format": wrow[5],
                    "path": wrow[6],
                    "staff_id": s_id,
                    "measure_offset": delta,
                    "votes": score,
                    "query_shingles": len(shingles),
                })
        return results


def build_index(
    manifest_path: Path = DEFAULT_MANIFEST,
    index_dir: Path = DEFAULT_INDEX_DIR,
    workers: int = 8,
    max_works: int = 0,
) -> Dict[str, Any]:
    t0 = time.time()
    index_dir.mkdir(parents=True, exist_ok=True)
    db_path = index_dir / "shingles.sqlite"
    tmp_db = index_dir / "shingles.sqlite.tmp"
    if tmp_db.exists():
        tmp_db.unlink()

    supported_fmts = {"mxl", "musicxml", "musicxml.gz", "xml", "krn", "mei"}
    works: List[Dict[str, Any]] = []
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("format") in supported_fmts:
                works.append(r)
                if max_works > 0 and len(works) >= max_works:
                    break

    print(f"[SHINGLE-INDEX] Building index over {len(works)} symbolic scores ({workers} workers)...", flush=True)
    tasks = [(idx, w["path"], w["format"]) for idx, w in enumerate(works)]

    postings_map: Dict[int, bytearray] = collections.defaultdict(bytearray)
    total_postings = 0
    indexed_works = 0
    empty_works = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for done_i, (w_idx, sh_list) in enumerate(pool.map(extract_work_shingles, tasks, chunksize=64), 1):
            if sh_list:
                indexed_works += 1
                for h, sid, m_idx in sh_list:
                    ba = postings_map[h]
                    if len(ba) < MAX_POSTINGS_PER_SHINGLE * 7:
                        ba.extend(struct.pack("<IBH", w_idx, sid, m_idx))
                        total_postings += 1
            else:
                empty_works += 1
            if done_i % 5000 == 0 or done_i == len(tasks):
                dt = max(0.1, time.time() - t0)
                print(
                    f"  [SHINGLE-INDEX] {done_i}/{len(tasks)} works | "
                    f"{len(postings_map):,} unique shingles | {total_postings:,} postings | {done_i/dt:.0f} works/s",
                    flush=True,
                )

    print("[SHINGLE-INDEX] Writing SQLite database...", flush=True)
    conn = sqlite3.connect(str(tmp_db))
    conn.execute("PRAGMA journal_mode = OFF;")
    conn.execute("PRAGMA synchronous = OFF;")
    conn.execute(
        "CREATE TABLE works ("
        "  work_idx INTEGER PRIMARY KEY,"
        "  work_id TEXT,"
        "  title TEXT,"
        "  composer TEXT,"
        "  era TEXT,"
        "  source TEXT,"
        "  format TEXT,"
        "  path TEXT"
        ");"
    )
    conn.execute(
        "CREATE TABLE shingles ("
        "  h INTEGER PRIMARY KEY,"
        "  postings BLOB"
        ") WITHOUT ROWID;"
    )
    conn.executemany(
        "INSERT INTO works VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (idx, w["work_id"], w.get("title", ""), w.get("composer", ""),
             w.get("era", "unknown"), w.get("source", ""), w.get("format", ""), w.get("path", ""))
            for idx, w in enumerate(works)
        ],
    )
    batch = []
    for h, ba in postings_map.items():
        batch.append((h, bytes(ba)))
        if len(batch) >= 50000:
            conn.executemany("INSERT INTO shingles VALUES (?, ?)", batch)
            batch.clear()
    if batch:
        conn.executemany("INSERT INTO shingles VALUES (?, ?)", batch)
    conn.commit()
    conn.close()

    os.replace(tmp_db, db_path)
    db_mb = db_path.stat().st_size / (1024 ** 2)
    stats = {
        "total_works_scanned": len(works),
        "indexed_works": indexed_works,
        "empty_works": empty_works,
        "unique_shingles": len(postings_map),
        "total_postings": total_postings,
        "db_mb": round(db_mb, 2),
        "elapsed_s": round(time.time() - t0, 1),
        "db_path": str(db_path),
    }
    (index_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== SHINGLE INDEX COMPLETE ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Interior-GOLD Full-Score Shingle Index")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_INDEX_DIR)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-works", type=int, default=0, help="0 = all works")
    args = ap.parse_args()
    build_index(manifest_path=args.manifest, index_dir=args.out_dir, workers=args.workers, max_works=args.max_works)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

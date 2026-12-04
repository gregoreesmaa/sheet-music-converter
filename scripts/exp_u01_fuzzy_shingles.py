#!/usr/bin/env python3
"""Error-Tolerant Pitch-Contour 4-Gram & Skip-1-Note Fuzzy Shingle Helper (Wave 10).

Designed as a fast, high-recall fallback to exact (iv5 + rr4) `shingles.sqlite` retrieval
when real-HW OMR decodes have noisy rhythms or single-note insertions/deletions/substitutions:

  1. Pitch-contour 4-grams (`iv4`): 5 consecutive notes -> 4 chromatic intervals clamped to
     [-24, 24], 100% rhythm-agnostic (survives beam/flag/dot/tuplet OCR errors).
  2. Skip-1-note 4-grams (`skip1`): 6 consecutive notes with 1 interior note omitted ->
     4 chromatic intervals in the SAME `iv4` hash space:
       - contiguous digital <-> skip-1 query   => tolerates 1 INSERTED note in OCR
       - skip-1 digital     <-> contiguous query => tolerates 1 DELETED note in OCR
       - skip-1 digital     <-> skip-1 query   => tolerates 1 SUBSTITUTED note in OCR
  3. Anti-ostinato entropy guard: skips flat/low-entropy contours (< 2 nonzero intervals
     or < 3 unique relative pitches) to prevent repeated-note attractor collisions.
  4. Weighted Hough diagonal-offset voting (`delta = m_digital - m_query`) with +/-1
     measure-offset tolerance (survives occasional missed/extra barlines in HW decodes).

100% CPU, zero GPU usage. Compatible with `build_interior_shingle_index.py` parsers and
`run_exp_u01_interior_gold_pilot.parse_bekern_to_streams`.
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import math
import pathlib
import sqlite3
import struct
import zipfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

# Import sibling parsers cleanly whether invoked as module or script
try:
    from scripts import build_interior_shingle_index as bisi
except ImportError:
    import build_interior_shingle_index as bisi  # type: ignore


DEFAULT_MAX_POSTINGS = 2048
POSTING_STRUCT = struct.Struct("<IHB")  # (work_idx: uint32, measure_idx: uint16, flags: uint8)
FLAG_CONTIGUOUS = 1
FLAG_SKIP1 = 2


def hash_iv4_64(iv4: Tuple[int, int, int, int]) -> int:
    """Deterministic signed 64-bit blake2b hash for a 4-interval pitch contour."""
    buf = b"PC4" + struct.pack("<4b", *iv4)
    digest = hashlib.blake2b(buf, digest_size=8).digest()
    return struct.unpack("<q", digest)[0]


def _is_low_entropy_iv4(iv4: Tuple[int, int, int, int]) -> bool:
    """Reject trivial repeated-note or 2-pitch trill/ostinato contours."""
    nonzero = sum(1 for d in iv4 if d != 0)
    if nonzero < 2:
        return True
    p = 0
    seen = {0}
    for d in iv4:
        p += d
        seen.add(p)
    return len(seen) < 3


def extract_pitch_contour_4grams(
    notes: Sequence[Tuple[int, float, int]],
) -> List[Tuple[int, int]]:
    """Extract rhythm-agnostic contiguous pitch-interval 4-grams from [(midi, dur_q, m_idx), ...].

    Returns deduplicated [(hash64, measure_idx), ...].
    """
    n = len(notes)
    if n < 5:
        return []
    out: List[Tuple[int, int]] = []
    seen: Set[Tuple[int, int]] = set()
    for i in range(n - 4):
        p0, p1, p2, p3, p4 = (
            notes[i][0], notes[i + 1][0], notes[i + 2][0], notes[i + 3][0], notes[i + 4][0],
        )
        iv4 = (
            max(-24, min(24, p1 - p0)),
            max(-24, min(24, p2 - p1)),
            max(-24, min(24, p3 - p2)),
            max(-24, min(24, p4 - p3)),
        )
        if _is_low_entropy_iv4(iv4):
            continue
        m_idx = min(65535, max(0, int(notes[i][2])))
        key = (hash_iv4_64(iv4), m_idx)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def extract_skip1_pitch_4grams(
    notes: Sequence[Tuple[int, float, int]],
) -> List[Tuple[int, int]]:
    """Extract skip-1-note pitch-interval 4-grams from 6-note windows (omitting 1 interior note).

    Hashes into the same `hash_iv4_64` space as contiguous 4-grams so single-note
    insertions, deletions, and substitutions all cross-match automatically.
    """
    n = len(notes)
    if n < 6:
        return []
    out: List[Tuple[int, int]] = []
    seen: Set[Tuple[int, int]] = set()
    for i in range(n - 5):
        win = (
            notes[i][0], notes[i + 1][0], notes[i + 2][0],
            notes[i + 3][0], notes[i + 4][0], notes[i + 5][0],
        )
        m_idx = min(65535, max(0, int(notes[i][2])))
        # Skip each interior note k in {1, 2, 3, 4} (skipping 0 or 5 is just an adjacent contiguous 5-gram)
        for skip_k in (1, 2, 3, 4):
            sub = win[:skip_k] + win[skip_k + 1 :]
            iv4 = (
                max(-24, min(24, sub[1] - sub[0])),
                max(-24, min(24, sub[2] - sub[1])),
                max(-24, min(24, sub[3] - sub[2])),
                max(-24, min(24, sub[4] - sub[3])),
            )
            if _is_low_entropy_iv4(iv4):
                continue
            key = (hash_iv4_64(iv4), m_idx)
            if key not in seen:
                seen.add(key)
                out.append(key)
    return out


def parse_score_to_staff_notes(path: pathlib.Path, fmt: str) -> Dict[int, List[Tuple[int, float, int]]]:
    """Parse a digital score (.mxl/.xml/.musicxml/.musicxml.gz/.krn/.mei) into staff note streams."""
    fmt_l = fmt.lower()
    if not path.is_file():
        return {}
    try:
        if fmt_l == "mxl":
            with zipfile.ZipFile(path, "r") as zf:
                xml_names = [
                    n for n in zf.namelist()
                    if n.lower().endswith((".xml", ".musicxml")) and not n.lower().startswith("meta-inf/")
                ]
                if not xml_names:
                    return {}
                return bisi.parse_musicxml_bytes(zf.read(xml_names[0]))
        if fmt_l in ("xml", "musicxml"):
            return bisi.parse_musicxml_bytes(path.read_bytes())
        if fmt_l == "musicxml.gz":
            with gzip.open(path, "rb") as gz:
                return bisi.parse_musicxml_bytes(gz.read())
        if fmt_l == "krn":
            return bisi.parse_krn_file(path)
        if fmt_l == "mei" and hasattr(bisi, "parse_mei_file"):
            return bisi.parse_mei_file(path)
    except Exception:
        return {}
    return {}


class FuzzyShingleIndex:
    """Fast in-memory (and optional SQLite-backed) pitch-contour 4-gram + skip-1 index."""

    def __init__(self, max_postings: int = DEFAULT_MAX_POSTINGS) -> None:
        self.max_postings = int(max_postings)
        self.works: Dict[int, Dict[str, Any]] = {}
        # h -> list of (work_idx, measure_idx, flags)
        self.postings: Dict[int, List[Tuple[int, int, int]]] = collections.defaultdict(list)
        self._saturated: Set[int] = set()

    def add_work(
        self,
        work_idx: int,
        meta: Dict[str, Any],
        staff_notes: Dict[int, Sequence[Tuple[int, float, int]]],
        include_skip1: bool = True,
    ) -> int:
        """Index one digital work's staff note streams. Returns number of shingles added."""
        meta_copy = dict(meta)
        if "n_staves" not in meta_copy or not meta_copy["n_staves"]:
            meta_copy["n_staves"] = len(staff_notes)
        self.works[int(work_idx)] = meta_copy

        added = 0
        # Deduplicate per (h, m_idx) across staves of this work, keeping highest flag priority
        work_shingles: Dict[Tuple[int, int], int] = {}
        for _sid, notes in staff_notes.items():
            for h, m_idx in extract_pitch_contour_4grams(notes):
                work_shingles[(h, m_idx)] = work_shingles.get((h, m_idx), 0) | FLAG_CONTIGUOUS
            if include_skip1:
                for h, m_idx in extract_skip1_pitch_4grams(notes):
                    work_shingles[(h, m_idx)] = work_shingles.get((h, m_idx), 0) | FLAG_SKIP1

        for (h, m_idx), flags in work_shingles.items():
            if h in self._saturated:
                continue
            plist = self.postings[h]
            if len(plist) >= self.max_postings:
                self._saturated.add(h)
                del self.postings[h]
                continue
            plist.append((int(work_idx), int(m_idx), int(flags)))
            added += 1
        return added

    def build_from_records(
        self,
        records: Iterable[Dict[str, Any]],
        include_skip1: bool = True,
    ) -> Dict[str, int]:
        """Build an on-the-fly fuzzy index from digital work records ({work_id, path, format, ...})."""
        n_ok = 0
        n_empty = 0
        total_shingles = 0
        for idx, rec in enumerate(records):
            p = pathlib.Path(str(rec.get("path") or ""))
            fmt = str(rec.get("format") or p.suffix.lstrip("."))
            sn = parse_score_to_staff_notes(p, fmt)
            if not sn:
                n_empty += 1
                continue
            w_idx = int(rec.get("work_idx", idx))
            total_shingles += self.add_work(w_idx, rec, sn, include_skip1=include_skip1)
            n_ok += 1
        return {
            "indexed_works": n_ok,
            "empty_works": n_empty,
            "unique_shingles": len(self.postings),
            "saturated_shingles": len(self._saturated),
            "total_postings": total_shingles,
        }

    def save_sqlite(self, db_path: pathlib.Path) -> None:
        """Persist the fuzzy index to a compact WITHOUT ROWID SQLite database."""
        db_path = pathlib.Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        if db_path.exists():
            db_path.unlink()
        con = sqlite3.connect(str(db_path))
        con.execute("PRAGMA journal_mode=OFF")
        con.execute("PRAGMA synchronous=OFF")
        con.executescript("""
            CREATE TABLE works (
                work_idx INTEGER PRIMARY KEY,
                work_id TEXT,
                title TEXT,
                composer TEXT,
                era TEXT,
                source TEXT,
                format TEXT,
                path TEXT,
                n_staves INTEGER
            );
            CREATE TABLE fuzzy_shingles (
                h INTEGER PRIMARY KEY,
                postings BLOB
            ) WITHOUT ROWID;
        """)
        con.executemany(
            "INSERT INTO works VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (
                    w_idx,
                    str(m.get("work_id") or ""),
                    str(m.get("title") or ""),
                    str(m.get("composer") or ""),
                    str(m.get("era") or "unknown"),
                    str(m.get("source") or ""),
                    str(m.get("format") or ""),
                    str(m.get("path") or ""),
                    int(m.get("n_staves") or 0),
                )
                for w_idx, m in self.works.items()
            ],
        )
        rows = []
        for h, plist in self.postings.items():
            buf = bytearray(len(plist) * POSTING_STRUCT.size)
            for i, (w_idx, m_idx, flags) in enumerate(plist):
                POSTING_STRUCT.pack_into(buf, i * POSTING_STRUCT.size, w_idx, m_idx, flags)
            rows.append((int(h), bytes(buf)))
        con.executemany("INSERT INTO fuzzy_shingles VALUES (?,?)", rows)
        con.commit()
        con.close()

    @classmethod
    def load_sqlite(cls, db_path: pathlib.Path) -> "FuzzyShingleIndex":
        """Load a persisted SQLite fuzzy index into memory."""
        idx = cls()
        con = sqlite3.connect(str(db_path))
        for row in con.execute(
            "SELECT work_idx, work_id, title, composer, era, source, format, path, n_staves FROM works"
        ):
            w_idx = int(row[0])
            idx.works[w_idx] = {
                "work_idx": w_idx,
                "work_id": row[1],
                "title": row[2],
                "composer": row[3],
                "era": row[4],
                "source": row[5],
                "format": row[6],
                "path": row[7],
                "n_staves": int(row[8] or 0),
            }
        sz = POSTING_STRUCT.size
        for h, blob in con.execute("SELECT h, postings FROM fuzzy_shingles"):
            n = len(blob) // sz
            idx.postings[int(h)] = [POSTING_STRUCT.unpack_from(blob, i * sz) for i in range(n)]
        con.close()
        return idx

    def query_streams(
        self,
        streams: Dict[Any, Sequence[Tuple[int, float, int]]],
        *,
        min_weighted_votes: float = 5.0,
        min_z: float = 7.0,
        top_k: int = 5,
        use_skip1: bool = True,
        offset_slack: int = 1,
        n_staves_filter: Optional[int] = None,
        quarantine_substrings: Sequence[str] = (),
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Run weighted Hough diagonal-offset voting over query note streams.

        Weighting:
          - contiguous digital <-> contiguous query : 1.00
          - contiguous digital <-> skip-1 query     : 0.65
          - skip-1 digital     <-> contiguous query : 0.65
          - skip-1 digital     <-> skip-1 query     : 0.40
        IDF damping: `1.0 / log2(2.0 + df)` downweights common scale/arpeggio patterns.
        Offset slack: votes for `delta` also get consolidated across `[delta-offset_slack .. delta+offset_slack]`
        when selecting the winning alignment anchor (tolerating missed/extra barlines).
        """
        # Collect query shingles: (h, m_q, is_contig, stream_id)
        q_items: List[Tuple[int, int, bool, Any]] = []
        for s_key, notes in streams.items():
            for h, m_q in extract_pitch_contour_4grams(notes):
                q_items.append((h, m_q, True, s_key))
            if use_skip1:
                for h, m_q in extract_skip1_pitch_4grams(notes):
                    q_items.append((h, m_q, False, s_key))

        if not q_items:
            return [], 0

        raw_votes: Dict[Tuple[int, int], float] = collections.defaultdict(float)
        hit_counts: Dict[Tuple[int, int], int] = collections.defaultdict(int)
        stream_hits: Dict[Tuple[int, int], Set[Any]] = collections.defaultdict(set)
        # Prevent one query shingle from double-voting the same (work_idx, delta)
        seen_q_wd: Set[Tuple[int, int, int]] = set()

        for h, m_q, q_is_contig, s_key in q_items:
            plist = self.postings.get(h)
            if not plist:
                continue
            idf = 1.0 / math.log2(2.0 + len(plist))
            for w_idx, m_d, d_flags in plist:
                if n_staves_filter is not None:
                    w_st = int(self.works[w_idx].get("n_staves") or 0)
                    if w_st and w_st != n_staves_filter:
                        continue
                delta = int(m_d) - int(m_q)
                dedup_k = (h, w_idx, delta)
                if dedup_k in seen_q_wd:
                    continue
                seen_q_wd.add(dedup_k)

                d_has_contig = bool(d_flags & FLAG_CONTIGUOUS)
                if q_is_contig and d_has_contig:
                    w = 1.0
                elif q_is_contig or d_has_contig:
                    w = 0.65
                else:
                    w = 0.40
                key = (w_idx, delta)
                raw_votes[key] += w * idf
                hit_counts[key] += 1
                stream_hits[key].add(s_key)

        if not raw_votes:
            return [], len(q_items)

        # Optional +/-offset_slack consolidation for noisy barlines
        if offset_slack > 0:
            by_work: Dict[int, Dict[int, float]] = collections.defaultdict(dict)
            for (w_idx, delta), sc in raw_votes.items():
                by_work[w_idx][delta] = sc
            agg_votes: Dict[Tuple[int, int], float] = {}
            agg_hits: Dict[Tuple[int, int], int] = {}
            agg_streams: Dict[Tuple[int, int], Set[Any]] = {}
            for w_idx, dmap in by_work.items():
                for delta, sc in dmap.items():
                    tot_sc = sc
                    tot_h = hit_counts[(w_idx, delta)]
                    st_set = set(stream_hits[(w_idx, delta)])
                    for d_off in range(-offset_slack, offset_slack + 1):
                        if d_off == 0:
                            continue
                        nd = delta + d_off
                        if nd in dmap:
                            tot_sc += 0.75 * dmap[nd]
                            tot_h += hit_counts[(w_idx, nd)]
                            st_set |= stream_hits[(w_idx, nd)]
                    agg_votes[(w_idx, delta)] = tot_sc
                    agg_hits[(w_idx, delta)] = tot_h
                    agg_streams[(w_idx, delta)] = st_set
        else:
            agg_votes = raw_votes
            agg_hits = hit_counts
            agg_streams = stream_hits

        # Background z-score over per-work peak scores (excluding top 3)
        vals = np.fromiter(agg_votes.values(), dtype=np.float32)
        if vals.size >= 5:
            bg = np.sort(vals)[:-3] if vals.size > 6 else vals
            mean_bg = float(np.mean(bg))
            std_bg = max(0.25, float(np.std(bg)))
        else:
            mean_bg = 0.5
            std_bg = 0.25

        ranked = sorted(agg_votes.items(), key=lambda x: x[1], reverse=True)
        results: List[Dict[str, Any]] = []
        seen_wids: Set[str] = set()
        for (w_idx, delta), w_score in ranked[: top_k * 8]:
            hits = agg_hits[(w_idx, delta)]
            if hits < min_weighted_votes and w_score < min_weighted_votes:
                continue
            z = (float(w_score) - mean_bg) / std_bg
            if z < min_z:
                continue
            meta = self.works.get(w_idx, {})
            wid = str(meta.get("work_id") or w_idx)
            if wid in seen_wids:
                continue
            if quarantine_substrings:
                blob = f"{wid} {meta.get('title','')} {meta.get('source','')} {meta.get('path','')}".lower()
                if any(q in blob for q in quarantine_substrings):
                    continue
            seen_wids.add(wid)
            results.append({
                "work_idx": int(w_idx),
                "work_id": wid,
                "title": str(meta.get("title") or ""),
                "composer": str(meta.get("composer") or ""),
                "era": str(meta.get("era") or "unknown"),
                "source": str(meta.get("source") or ""),
                "format": str(meta.get("format") or ""),
                "path": str(meta.get("path") or ""),
                "n_staves": int(meta.get("n_staves") or 0),
                "measure_offset": int(delta),
                "m_start": max(1, int(delta) + 1),
                "votes": int(hits),
                "weighted_votes": round(float(w_score), 3),
                "z_score": round(float(z), 2),
                "matched_staves": len(agg_streams[(w_idx, delta)]),
                "query_shingles": len(q_items),
                "retrieval_mode": "fuzzy_pc4_skip1" if use_skip1 else "fuzzy_pc4",
            })
            if len(results) >= top_k:
                break
        return results, len(q_items)

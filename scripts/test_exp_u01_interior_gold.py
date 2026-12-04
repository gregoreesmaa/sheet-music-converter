"""Unit tests for EXP-U01 Interior-GOLD Shingle Retrieval Pilot."""
from __future__ import annotations

import pathlib
import sqlite3
import struct
import sys

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_interior_shingle_index as bisi  # type: ignore
import run_exp_u01_interior_gold_pilot as u01  # type: ignore


def test_parse_bekern_to_streams_tracks_key_sig_accidentals_and_voices() -> None:
    s0 = (
        "<schema:full> <part> <staff-def> clef-G-2 key+2 time-4-4 "
        "<staff-def> clef-F-4 key+2 time-4-4 "
        "voice-1 quarter D 4 eighth E 4 eighth F 4 quarter G 4 quarter A 4 bar "
        "half B 4 quarter C 5 quarter D 5 "
        "<staff> "
        "voice-1 half D 3 half A 2 bar whole D 3"
    )
    streams, n_staves, n_meas = u01.parse_bekern_to_streams([s0])
    assert n_staves == 2
    assert n_meas >= 2
    # Staff 0 voice 1: D4(62), E4(64), F#4(66 via key+2!), G4(67), A4(69), B4(71), C#5(73 via key+2!), D5(74)
    pitches_s0 = [p for (p, _, _) in streams[(0, 1)]]
    assert pitches_s0 == [62, 64, 66, 67, 69, 71, 73, 74]
    durs_s0 = [d for (_, d, _) in streams[(0, 1)]]
    assert durs_s0 == [1.0, 0.5, 0.5, 1.0, 1.0, 2.0, 1.0, 1.0]
    # Staff 1 voice 1: D3(50), A2(45), D3(50)
    assert [p for (p, _, _) in streams[(1, 1)]] == [50, 45, 50]


def test_query_page_hough_recovers_exact_interior_measure_offset(tmp_path: pathlib.Path) -> None:
    # Build a tiny in-memory/tmp SQLite shingle index with 1 target work (measures 1..40) + 50 decoy works
    db_path = tmp_path / "mini_shingles.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE works (work_idx INTEGER PRIMARY KEY, work_id TEXT, title TEXT, composer TEXT, era TEXT, source TEXT, format TEXT, path TEXT)")
    conn.execute("CREATE TABLE shingles (h INTEGER PRIMARY KEY, postings BLOB) WITHOUT ROWID")

    # Target melody at measures 15..20 (24 notes -> 19 shingles)
    melody = [
        (60 + (i * 3) % 14, 1.0 if i % 3 else 0.5, 15 + i // 4)
        for i in range(24)
    ]
    target_shingles = bisi.extract_shingles_from_note_stream(melody)
    assert len(target_shingles) >= 15

    conn.execute("INSERT INTO works VALUES (0, 'w_target', 'Sonata No. 1', 'Mozart', '<=18c', 'openscore', 'mxl', 'target.mxl')")
    for d in range(1, 30):
        conn.execute("INSERT INTO works VALUES (?, ?, ?, 'Decoy', '19c', 'pdmx', 'mxl', 'd.mxl')", (d, f"w_decoy_{d}", f"Decoy {d}"))

    postings_by_h: dict[int, bytearray] = {}
    for idx_s, (h, m_idx) in enumerate(target_shingles):
        ba = postings_by_h.setdefault(h, bytearray())
        ba.extend(struct.pack("<IBH", 0, 0, m_idx))
        ba.extend(struct.pack("<IBH", 1 + (idx_s % 25), 0, 5 + idx_s))
    for h, ba in postings_by_h.items():
        conn.execute("INSERT INTO shingles VALUES (?, ?)", (h, bytes(ba)))
    conn.commit()
    conn.close()

    # Query with page-local measure indices (1..6, shifted by -14 -> offset should be +14!)
    query_notes = [(p, d, m - 14) for (p, d, m) in melody]
    idx = bisi.InteriorShingleIndex(db_path)
    try:
        cands, n_sh = u01.query_page_hough(idx, {(0, 1): query_notes}, min_votes=8, min_z=10.0)
    finally:
        idx.close()

    assert n_sh >= 15
    assert len(cands) == 1
    assert cands[0]["work_id"] == "w_target"
    assert cands[0]["measure_offset"] == 14
    assert cands[0]["m_start"] == 15
    assert cands[0]["votes"] == len(target_shingles)
    assert cands[0]["z_score"] >= 10.0

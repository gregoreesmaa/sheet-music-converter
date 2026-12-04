"""Unit tests for EXP-U01 Interior-GOLD Shingle Retrieval Pilot."""
from __future__ import annotations

import pathlib
import sqlite3
import struct
import sys

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import cv2
import numpy as np

import build_interior_shingle_index as bisi  # type: ignore
import promote_exp_u01_interior_gold as p01  # type: ignore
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


def _draw_staff(
    img: np.ndarray,
    y_top: int,
    x0: int,
    x1: int,
    ink_val: int,
    *,
    line_step: int = 7,
    populated: bool = True,
) -> tuple[int, int]:
    """Draw a 5-line staff, optionally populated with noteheads, stems, and barlines."""
    for li in range(5):
        y = y_top + li * line_step
        cv2.line(img, (x0, y), (x1, y), ink_val, 1)
    y_bot = y_top + 4 * line_step
    if populated:
        for bx in range(x0 + 40, x1 - 20, 110):
            cv2.line(img, (bx, y_top), (bx, y_bot), ink_val, 2)
        for nx in range(x0 + 25, x1 - 15, 32):
            ny = y_top + ((nx * 7) % (4 * line_step))
            cv2.circle(img, (nx, ny), 4, ink_val, -1)
            cv2.line(img, (nx + 3, ny), (nx + 3, max(0, ny - 22)), ink_val, 2)
    return y_top, y_bot


def test_detect_physical_systems_aged_dark_sepia_and_blank_title_rejection() -> None:
    # 1. Dark/aged low-contrast sepia scan (paper ~125, ink ~98, dark desk border ~28)
    h, w = 1000, 800
    aged = np.full((h, w), 28, dtype=np.uint8)
    aged[50 : h - 50, 60 : w - 60] = 125
    rng = np.random.default_rng(7)
    aged[50 : h - 50, 60 : w - 60] = np.clip(
        aged[50 : h - 50, 60 : w - 60].astype(np.int16) + rng.integers(-4, 5, size=(h - 100, w - 120)),
        0,
        255,
    ).astype(np.uint8)
    for sys_i in range(3):
        base_y = 110 + sys_i * 270
        y0, _ = _draw_staff(aged, base_y, 120, 680, 96, populated=True)
        _, y1 = _draw_staff(aged, base_y + 70, 120, 680, 96, populated=True)
        # Left-margin brace/barline connecting the 2 staves
        cv2.line(aged, (118, y0), (118, y1), 94, 3)
        cv2.line(aged, (680, y0), (680, y1), 94, 2)

    sys_aged = p01.detect_physical_systems(aged, expected_n_staves=2)
    assert len(sys_aged) == 3

    # 2. Blank ruled staff paper (no notes/stems) -> must reject
    blank = np.full((h, w), 245, dtype=np.uint8)
    for i in range(8):
        _draw_staff(blank, 90 + i * 100, 100, 700, 40, populated=False)
    assert p01.detect_physical_systems(blank, expected_n_staves=2) == []
    assert p01.detect_physical_systems(blank, expected_n_staves=1) == []

    # 3. Title / text-only page (short glyphs, no long horizontal staff lines) -> must reject
    title = np.full((h, w), 245, dtype=np.uint8)
    for row_i in range(6):
        cv2.putText(
            title,
            "SONATE POUR PIANO OPUS 12",
            (140, 200 + row_i * 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            25,
            2,
        )
    assert p01.detect_physical_systems(title, expected_n_staves=2) == []


def test_detect_physical_systems_cornelius_3st_and_partbook_veto() -> None:
    # 1. Cornelius Op. 5 layout: 4 systems of 3 staves separated by unused blank ruled staves
    h, w = 1400, 900
    page = np.full((h, w), 235, dtype=np.uint8)
    y_cursor = 90
    for sys_i in range(4):
        s0_y0, _ = _draw_staff(page, y_cursor, 110, 790, 45, populated=True)
        s1_y0, _ = _draw_staff(page, y_cursor + 68, 110, 790, 45, populated=True)
        _, s2_y1 = _draw_staff(page, y_cursor + 136, 110, 790, 45, populated=True)
        # Piano brace on staves 2-3 + shared right barline
        cv2.line(page, (104, s1_y0), (104, s2_y1), 35, 3)
        cv2.line(page, (790, s0_y0), (790, s2_y1), 40, 2)
        # Unused blank pre-printed staff between systems
        _draw_staff(page, y_cursor + 218, 110, 790, 95, populated=False)
        y_cursor += 300

    sys_3 = p01.detect_physical_systems(page, expected_n_staves=3)
    assert len(sys_3) == 4
    # Must NOT accept a 3-staff score as a 1-staff partbook
    assert p01.detect_physical_systems(page, expected_n_staves=1) == []

    # 2. Genuine 1-staff partbook (6 evenly spaced staves, zero inter-staff connectors)
    partbook = np.full((1200, 900), 240, dtype=np.uint8)
    for i in range(6):
        _draw_staff(partbook, 100 + i * 165, 110, 790, 35, populated=True)

    # Hard veto when matched against a 3-staff or 2-staff score
    assert p01.detect_physical_systems(partbook, expected_n_staves=3) == []
    assert p01.detect_physical_systems(partbook, expected_n_staves=2) == []
    # Exact 6 systems when matched against a 1-staff score
    assert len(p01.detect_physical_systems(partbook, expected_n_staves=1)) == 6

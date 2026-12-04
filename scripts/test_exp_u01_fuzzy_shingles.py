#!/usr/bin/env python3
"""Unit tests for scripts/exp_u01_fuzzy_shingles.py (Wave 10 error-tolerant shingle helper)."""
from __future__ import annotations

import pathlib
import sys
import tempfile

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import exp_u01_fuzzy_shingles as fsh  # type: ignore


def _make_melody(pitches: list[int], durs: list[float] | None = None, bars_per_4: int = 4) -> list[tuple[int, float, int]]:
    if durs is None:
        durs = [1.0] * len(pitches)
    return [(p, d, 1 + i // bars_per_4) for i, (p, d) in enumerate(zip(pitches, durs))]


# Distinct non-trivial classical-like melodic phrases (32 notes each)
MELODY_A = [
    60, 64, 67, 72, 71, 69, 67, 65,
    64, 62, 60, 67, 69, 71, 72, 74,
    76, 74, 72, 69, 67, 64, 62, 65,
    64, 60, 59, 60, 62, 67, 64, 60,
]
MELODY_B = [
    55, 58, 62, 63, 62, 60, 58, 57,
    55, 53, 55, 62, 65, 63, 62, 60,
    58, 60, 62, 67, 65, 63, 62, 58,
    57, 55, 54, 55, 58, 62, 55, 55,
]
MELODY_C = [
    62, 66, 69, 67, 66, 64, 62, 61,
    62, 69, 71, 74, 73, 71, 69, 67,
    66, 69, 67, 64, 62, 61, 59, 61,
    62, 66, 69, 74, 73, 71, 69, 62,
]


def _build_test_index() -> fsh.FuzzyShingleIndex:
    idx = fsh.FuzzyShingleIndex()
    for w_idx, (wid, mel) in enumerate([("work_a", MELODY_A), ("work_b", MELODY_B), ("work_c", MELODY_C)]):
        # Add 10 background decoy works so z-score has realistic background distribution
        idx.add_work(
            w_idx,
            {"work_id": wid, "title": wid, "composer": "Mozart", "n_staves": 2},
            {0: _make_melody(mel, bars_per_4=4)},
            include_skip1=True,
        )
    # Add 15 synthetic decoys
    for d in range(15):
        pitches = [60 + ((i * (d + 3) + i * i) % 19) for i in range(32)]
        idx.add_work(
            100 + d,
            {"work_id": f"decoy_{d}", "title": f"decoy_{d}", "composer": "Anon", "n_staves": 2},
            {0: _make_melody(pitches, bars_per_4=4)},
            include_skip1=True,
        )
    return idx


def test_anti_ostinato_filters_repeated_and_trill_contours() -> None:
    flat = _make_melody([60, 60, 60, 60, 60, 60, 60, 60])
    trill = _make_melody([60, 62, 60, 62, 60, 62, 60, 62])
    assert fsh.extract_pitch_contour_4grams(flat) == []
    assert fsh.extract_pitch_contour_4grams(trill) == []
    assert fsh.extract_skip1_pitch_4grams(flat) == []
    assert fsh.extract_skip1_pitch_4grams(trill) == []


def test_rhythm_agnostic_retrieval_and_offset() -> None:
    idx = _build_test_index()
    # Query bars 3..8 of MELODY_A with completely scrambled durations + transposition (+5 semitones, clefless!)
    sub_pitches = [p + 5 for p in MELODY_A[8:28]]
    scrambled_durs = [0.25, 3.0, 0.5, 1.5] * 5
    q_notes = [(p, d, 1 + i // 4) for i, (p, d) in enumerate(zip(sub_pitches, scrambled_durs))]

    hits, n_q = idx.query_streams({0: q_notes}, min_weighted_votes=4.0, min_z=4.0, top_k=3)
    assert n_q > 0
    assert hits, "Expected rhythm-agnostic clefless match for work_a"
    assert hits[0]["work_id"] == "work_a"
    # Digital slice starts at bar 3 (m_d=3), query starts at bar 1 (m_q=1) -> delta = +2 -> m_start = 3
    assert hits[0]["measure_offset"] == 2
    assert hits[0]["m_start"] == 3


def test_skip1_survives_insertions_deletions_and_substitutions() -> None:
    idx = _build_test_index()
    # Corrupt MELODY_B with a substitution every 5th note + an inserted note + a deleted note!
    corrupted = list(MELODY_B)
    corrupted[4] = 80   # substitution
    corrupted[10] = 45  # substitution
    corrupted[16] = 82  # substitution
    corrupted[22] = 44  # substitution
    corrupted.insert(7, 77)   # spurious inserted note
    del corrupted[19]         # deleted note

    q_notes = _make_melody(corrupted, bars_per_4=4)
    # Without skip1, frequent corruptions severely reduce exact contiguous 5-grams;
    # WITH skip1, work_b should still be #1 cleanly!
    hits, _ = idx.query_streams({0: q_notes}, min_weighted_votes=3.0, min_z=3.0, top_k=3, use_skip1=True)
    assert hits, "Expected skip-1 fuzzy match for heavily corrupted work_b"
    assert hits[0]["work_id"] == "work_b"
    assert hits[0]["retrieval_mode"] == "fuzzy_pc4_skip1"


def test_sqlite_roundtrip_and_n_staves_filter() -> None:
    idx = _build_test_index()
    with tempfile.TemporaryDirectory() as td:
        db_p = pathlib.Path(td) / "fuzzy.sqlite"
        idx.save_sqlite(db_p)
        loaded = fsh.FuzzyShingleIndex.load_sqlite(db_p)
        assert len(loaded.works) == len(idx.works)
        assert len(loaded.postings) == len(idx.postings)

        q_notes = _make_melody(MELODY_C, bars_per_4=4)
        hits_ok, _ = loaded.query_streams({0: q_notes}, min_weighted_votes=4.0, min_z=4.0, n_staves_filter=2)
        assert hits_ok and hits_ok[0]["work_id"] == "work_c"
        hits_wrong_staves, _ = loaded.query_streams({0: q_notes}, min_weighted_votes=4.0, min_z=4.0, n_staves_filter=4)
        assert hits_wrong_staves == []

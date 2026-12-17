"""CPU unit tests for apply_poison_rescue_and_scrub.py repair and deduplication helpers."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import apply_poison_rescue_and_scrub as prs  # noqa: E402
import bekern_full as bf  # noqa: E402


def test_repair_dot_before_step_moves_dots_after_pitch() -> None:
    raw = [
        "<schema:full> <part> <staff-def> lines-5 clef-perc key+0 time-4-4 "
        "voice-1 unpitched quarter dot B 4 unpitched half dot dot C 5 bar"
    ]
    fixed = prs.repair_dot_before_step(raw)
    assert fixed is not None
    assert fixed[0].endswith("unpitched quarter B 4 dot unpitched half C 5 dot dot bar")
    assert prs.repair_dot_before_step(fixed) is None


def test_repair_cvc_multirest_collapses_and_splits_gt_94() -> None:
    # 5 consecutive pure bar-rest bars + 96 consecutive pure bar-rest bars separated by a note bar
    bars_5 = " ".join(["voice-1 bar-rest bar"] * 5)
    note_bar = "voice-1 whole C 4 bar"
    bars_96 = " ".join(["bar-rest bar"] * 95 + ["bar-rest bar-light-heavy"])
    raw = [f"<schema:full> <part> <staff-def> lines-5 clef-G-2 key+0 time-4-4 {bars_5} {note_bar} {bars_96}"]
    fixed = prs.repair_cvc_multirest(raw)
    assert fixed is not None
    toks = fixed[0].split()
    assert "<multirest> multirest-5 bar" in fixed[0]
    assert "<multirest> multirest-94 bar <multirest> multirest-2 bar-light-heavy" in fixed[0]
    enc = bf.encode_bekern_full_sequence(fixed[0], add_bos_eos=True)
    assert len(enc["music_ids"]) > 0
    assert prs.repair_cvc_multirest(fixed) is None


def test_split_multirest_chunks_avoids_chunk_size_1() -> None:
    assert prs._split_multirest_chunks(94) == [94]
    assert prs._split_multirest_chunks(95) == [93, 2]
    assert prs._split_multirest_chunks(96) == [94, 2]
    assert prs._split_multirest_chunks(189) == [94, 93, 2]


def test_repair_unclosed_dyadic_tuplets_closes_and_rejects_bad() -> None:
    good = [
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key+0 time-2-4 "
        "voice-1 tup-open-3:2 quarter C 4 quarter D 4 quarter E 4 bar"
    ]
    fixed = prs.repair_unclosed_dyadic_tuplets(good)
    assert fixed is not None
    assert "quarter E 4 tup-close bar" in fixed[0]

    non_dyadic = [
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key+0 time-4-4 "
        "voice-1 tup-open-5:3 quarter C 4 quarter D 4 quarter E 4 quarter F 4 quarter G 4 bar"
    ]
    assert prs.repair_unclosed_dyadic_tuplets(non_dyadic) is None

    unmatched_close = [
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key+0 time-4-4 "
        "voice-1 quarter C 4 tup-close bar"
    ]
    assert prs.repair_unclosed_dyadic_tuplets(unmatched_close) is None


def test_select_diverse_cluster_winners_prefers_one_clean_plus_diverse_styles() -> None:
    rows = [
        {"style": "s1", "capture": "photo", "is_photo": True, "domain": "hw_sim"},
        {"style": "s1", "capture": "clean", "is_photo": False, "domain": "hw_sim"},
        {"style": "s2", "capture": "photo", "is_photo": True, "domain": "hw_sim"},
        {"style": "s3", "capture": "photo", "is_photo": True, "domain": "synth_hw"},
        {"style": "s4", "capture": "clean", "is_photo": False, "domain": "hw_sim"},
        {"style": "s5", "capture": "photo", "is_photo": True, "domain": "hw_sim"},
        {"style": "s6", "capture": "photo", "is_photo": True, "domain": "hw_sim"},
        {"style": "s7", "capture": "photo", "is_photo": True, "domain": "hw_sim"},
        {"style": "s8", "capture": "photo", "is_photo": True, "domain": "hw_sim"},
        {"style": "s1", "capture": "photo", "is_photo": True, "domain": "hw_sim"},
    ]
    kept = prs._select_diverse_cluster_winners(list(range(len(rows))), rows, cap=8)
    assert len(kept) == 8
    assert 1 in kept  # the clean row
    assert len({rows[i]["style"] for i in kept}) == 8

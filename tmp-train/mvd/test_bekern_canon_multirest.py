#!/usr/bin/env python3
"""Unit tests for multirest GT canonicalization, P0 hygiene gates, and cleaner script."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import audit_hw_variance
from bekern_canon import (
    canonicalize_bekern_full,
    canonicalize_bekern_text,
    detect_multirest_hygiene_violations,
)
from clean_multirest_gt import clean_manifest_multirest_gt


def test_multirest_20_inline_bar_rest_and_19_trailing_bar_rests():
    """Single-staff `<multirest> multirest-20` + inline `bar-rest` + 19 trailing `bar-rest` bars -> 1 canonical measure."""
    trailing = " ".join(["voice-1 bar-rest bar"] * 19)
    src = (
        "<part> <part_name> Trombone </text_span> <staff-def> clef-F-4 key-2 time-4-4 "
        f"<multirest> multirest-20 voice-1 bar-rest bar {trailing}"
    )
    viols_before = detect_multirest_hygiene_violations(src)
    assert viols_before["multirest_inline_bar_rest"] == 1
    assert viols_before["multirest_uncollapsed_tail"] == 1

    canon = canonicalize_bekern_text(src)
    assert canon == (
        "<part> <part_name> Trombone </text_span> <staff-def> clef-F-4 key-2 time-4-4 "
        "<multirest> multirest-20 bar"
    )
    assert canonicalize_bekern_text(canon) == canon
    viols_after = detect_multirest_hygiene_violations(canon)
    assert viols_after == {
        "multirest_eq1": 0,
        "multirest_inline_bar_rest": 0,
        "multirest_uncollapsed_tail": 0,
    }


def test_multirest_4_with_3_trailing_rest_whole_bars():
    """`<multirest> multirest-4` + 3 trailing `rest whole` bars -> 1 canonical measure."""
    src = (
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key0 time-4-4 "
        "<multirest> multirest-4 bar "
        "voice-1 rest whole bar "
        "voice-1 rest whole bar "
        "voice-1 rest whole bar"
    )
    assert detect_multirest_hygiene_violations(src)["multirest_uncollapsed_tail"] == 1
    canon = canonicalize_bekern_full(src)
    assert canon == (
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key0 time-4-4 "
        "<multirest> multirest-4 bar"
    )
    assert canonicalize_bekern_full(canon) == canon
    assert sum(detect_multirest_hygiene_violations(canon).values()) == 0


def test_multirest_4_with_2_trailing_rest_bars_then_note_bar():
    """`<multirest> multirest-4` + 2 trailing rest bars followed by a note bar -> collapses only 2, preserves note bar."""
    src = (
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key0 time-4-4 "
        "<multirest> multirest-4 voice-1 bar-rest bar "
        "voice-1 bar-rest bar "
        "voice-1 rest whole bar "
        "voice-1 quarter C 4 quarter D 4 half E 4 bar"
    )
    canon = canonicalize_bekern_full(src)
    assert canon == (
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key0 time-4-4 "
        "<multirest> multirest-4 bar "
        "voice-1 quarter C 4 quarter D 4 half E 4 bar"
    )
    assert canonicalize_bekern_full(canon) == canon
    assert sum(detect_multirest_hygiene_violations(canon).values()) == 0


def test_multirest_4_stops_before_clef_or_time_signature_change():
    """`<multirest> multirest-4` followed by a rest bar with `clef-G-2` or `time-3/4` -> stops before signature change."""
    for sig_tok in ("clef-G-2", "time-3/4", "time-3-4", "key-2"):
        src = (
            "<schema:full> <part> <staff-def> lines-5 clef-F-4 key0 time-4-4 "
            "<multirest> multirest-4 bar "
            "voice-1 bar-rest bar "
            f"{sig_tok} voice-1 bar-rest bar "
            "voice-1 bar-rest bar"
        )
        canon = canonicalize_bekern_full(src)
        # First trailing pure-rest bar is collapsed; signature-change bar and following bar are preserved!
        assert sig_tok in canon
        assert canon.endswith(f"{sig_tok} voice-1 bar-rest bar voice-1 bar-rest bar")
        assert canonicalize_bekern_full(canon) == canon
        assert sum(detect_multirest_hygiene_violations(canon).values()) == 0


def test_multirest_1_normalized_to_bar_rest():
    """`<multirest> multirest-1` -> normalized to `bar-rest` (never degenerate `multirest-1`)."""
    src_bare = "<schema:full> <part> <staff-def> lines-5 clef-G-2 key0 time-4-4 <multirest> multirest-1 bar"
    assert detect_multirest_hygiene_violations(src_bare)["multirest_eq1"] == 1
    canon_bare = canonicalize_bekern_full(src_bare)
    assert "multirest-1" not in canon_bare
    assert canon_bare.endswith("bar-rest bar")
    assert canonicalize_bekern_full(canon_bare) == canon_bare

    src_with_br = (
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key0 time-4-4 "
        "<multirest> multirest-1 voice-1 bar-rest bar"
    )
    canon_with_br = canonicalize_bekern_full(src_with_br)
    assert "multirest-1" not in canon_with_br
    assert canon_with_br.endswith("voice-1 bar-rest bar")
    assert canon_with_br.count("bar-rest") == 1


def test_multirest_multistaff_safety_and_collapse():
    """Multi-staff pure-rest multirest collapses when all staves are pure-rest; preserves note-bearing staves."""
    # All 2 staves pure-rest in head + 1 trailing pure-rest measure -> collapses cleanly
    src_all_rest = (
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key0 time-4-4 "
        "<staff-def> lines-5 clef-F-4 key0 time-4-4 "
        "<multirest> multirest-2 voice-1 bar-rest <staff> voice-1 bar-rest bar "
        "voice-1 bar-rest <staff> voice-1 bar-rest bar "
        "voice-1 whole C 5 <staff> voice-1 whole C 3 bar"
    )
    canon_all = canonicalize_bekern_full(src_all_rest)
    assert "<multirest> multirest-2 bar voice-1 whole C 5 <staff> voice-1 whole C 3 bar" in canon_all
    assert sum(detect_multirest_hygiene_violations(canon_all).values()) == 0

    # Trailing measure has a note on staff 2 -> MUST NOT collapse that trailing measure!
    src_note_staff2 = (
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key0 time-4-4 "
        "<staff-def> lines-5 clef-F-4 key0 time-4-4 "
        "<multirest> multirest-4 voice-1 bar-rest <staff> voice-1 bar-rest bar "
        "voice-1 bar-rest <staff> voice-1 whole C 3 bar"
    )
    canon_note = canonicalize_bekern_full(src_note_staff2)
    assert "voice-1 whole C 3 bar" in canon_note
    assert sum(detect_multirest_hygiene_violations(canon_note).values()) == 0


def test_multirest_caps_at_n_minus_1_and_propagates_section_barline():
    """Never collapses more than N-1 trailing bars, and propagates closing `bar-double`."""
    # 5 trailing bars after multirest-3 -> collapses exactly 2, keeps 3
    src_cap = (
        "clef-G-2 key0 time-4-4 <multirest> multirest-3 bar "
        + " ".join(["voice-1 bar-rest bar"] * 5)
    )
    canon_cap = canonicalize_bekern_text(src_cap)
    assert canon_cap.count("bar-rest") == 3

    # Propagates bar-double from last collapsed trailing bar
    src_dbl = (
        "clef-G-2 key0 time-4-4 <multirest> multirest-3 bar "
        "voice-1 bar-rest bar voice-1 bar-rest bar-double"
    )
    canon_dbl = canonicalize_bekern_text(src_dbl)
    assert canon_dbl == "clef-G-2 key0 time-4-4 <multirest> multirest-3 bar-double"


def test_multirest_preserves_subdivided_rest_bars_and_stays_idempotent():
    """Subdivided rest bars (`rest half rest half`) after a multirest are NOT whole-measure backing bars."""
    src = (
        "<part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 "
        "<multirest> multirest-3 voice-1 bar-rest bar "
        "voice-1 bar-rest bar voice-1 bar-rest bar "
        "voice-1 rest half rest half bar"
    )
    canon = canonicalize_bekern_text(src)
    assert canon == (
        "<part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 "
        "<multirest> multirest-3 bar voice-1 rest half rest half bar"
    )
    assert canonicalize_bekern_text(canon) == canon
    assert sum(detect_multirest_hygiene_violations(canon).values()) == 0


def test_audit_hw_variance_p0_gate_catches_poisoned_and_passes_cleaned(tmp_path: Path):
    """`audit_hw_variance.py` P0 gate catches poisoned multirest and passes cleaned multirest."""
    poisoned_txt = (
        "<schema:full> <part> <staff-def> lines-5 clef-F-4 key-2 time-4-4 "
        "<multirest> multirest-4 voice-1 bar-rest bar "
        "voice-1 bar-rest bar voice-1 bar-rest bar voice-1 bar-rest bar"
    )
    cleaned_txt = canonicalize_bekern_full(poisoned_txt)

    def _make_row(bk_text: str, stem: str) -> dict:
        bk_path = tmp_path / f"{stem}.txt"
        bk_path.write_text(bk_text, encoding="utf-8")
        return {
            "image": str(tmp_path / f"{stem}.jpg"),
            "bekerns": [str(bk_path)],
            "layer_mask": 15,
            "domain": "printed",
            "license": "CC0-1.0",
            "source_id": "test_mr",
            "era": "20c_21c",
            "tier": "T1_solo",
            "orientation": "portrait",
            "bekern_version": "full",
            "work_id": f"w_{stem}",
        }

    rep_poisoned = audit_hw_variance.audit_rows(
        [_make_row(poisoned_txt, "poisoned")],
        name="poisoned_test",
        check_pixels=False,
        joint_coverage_mode="off",
        v6_micro_mode="off",
    )
    p0_codes_poisoned = {b["code"] for b in rep_poisoned["p0_blockers"]}
    assert "multirest_inline_bar_rest" in p0_codes_poisoned
    assert "multirest_uncollapsed_tail" in p0_codes_poisoned
    assert rep_poisoned["multirest_hygiene_audit"]["inline_bar_rest_rows"] == 1
    assert rep_poisoned["multirest_hygiene_audit"]["uncollapsed_tail_rows"] == 1

    rep_cleaned = audit_hw_variance.audit_rows(
        [_make_row(cleaned_txt, "cleaned")],
        name="cleaned_test",
        check_pixels=False,
        joint_coverage_mode="off",
        v6_micro_mode="off",
    )
    p0_codes_cleaned = {b["code"] for b in rep_cleaned["p0_blockers"]}
    assert "multirest_inline_bar_rest" not in p0_codes_cleaned
    assert "multirest_uncollapsed_tail" not in p0_codes_cleaned
    assert rep_cleaned["multirest_hygiene_audit"]["inline_bar_rest_rows"] == 0
    assert rep_cleaned["multirest_hygiene_audit"]["uncollapsed_tail_rows"] == 0


def test_clean_multirest_gt_preserves_originals_and_cleans_manifest(tmp_path: Path):
    """`clean_multirest_gt.py` never mutates original sidecars or input manifest, and yields 0 poisoned rows."""
    orig_dir = tmp_path / "orig_sidecars"
    orig_dir.mkdir()
    poisoned_file = orig_dir / "p.txt"
    clean_file = orig_dir / "c.txt"
    poisoned_orig_text = (
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key0 time-4-4 "
        "<multirest> multirest-3 voice-1 bar-rest bar voice-1 bar-rest bar voice-1 bar-rest bar"
    )
    clean_orig_text = (
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key0 time-4-4 "
        "voice-1 quarter C 4 quarter D 4 half E 4 bar"
    )
    poisoned_file.write_text(poisoned_orig_text, encoding="utf-8")
    clean_file.write_text(clean_orig_text, encoding="utf-8")

    in_manifest = tmp_path / "in.jsonl"
    out_manifest = tmp_path / "out.jsonl"
    out_sidecars = tmp_path / "clean_sidecars"

    rows = [
        {"image": "a.jpg", "bekerns": [str(poisoned_file)], "n_tokens": 25, "bekern_sha256": "old"},
        {"image": "b.jpg", "bekerns": [str(clean_file)], "n_tokens": 18, "bekern_sha256": "same"},
    ]
    in_manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    summary = clean_manifest_multirest_gt(in_manifest, out_manifest, out_sidecars, verify=True)
    assert summary["total_rows"] == 2
    assert summary["rows_cleaned"] == 1
    assert summary["post_verify"]["remaining_poisoned_rows"] == 0

    # Original file must be byte-for-byte untouched
    assert poisoned_file.read_text(encoding="utf-8") == poisoned_orig_text

    out_rows = [json.loads(line) for line in out_manifest.read_text(encoding="utf-8").splitlines()]
    assert out_rows[0]["bekerns"][0] != str(poisoned_file)
    assert Path(out_rows[0]["bekerns"][0]).read_text(encoding="utf-8") == (
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key0 time-4-4 <multirest> multirest-3 bar"
    )
    assert out_rows[1]["bekerns"][0] == str(clean_file)

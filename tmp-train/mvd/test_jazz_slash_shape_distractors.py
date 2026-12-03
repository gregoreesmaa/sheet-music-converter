#!/usr/bin/env python3
"""Pytest suite for Gap-T10 (`build_jazz_slash_shape_distractors.py`).

Tests determinism, MusicXML 3.1 validity, `assembly-serialize.exe bekern --full`
extraction, `bekern_full.py` 0-OOV & FSA compliance, `<harm>` hygiene, visual-only
distractor GT cleanliness (0 L3/tuplet/<fb>/fingering/bowing leaks), and 14-field
Canonical Row Schema parity with `audit_hw_variance.py`.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys
import xml.etree.ElementTree as ET

import pytest

# Zero-byte C: isolation for tests
_TEST_TMP = pathlib.Path(r"D:\tmp\rerender_full\tmp")
_TEST_TMP.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(_TEST_TMP)
os.environ["TMP"] = str(_TEST_TMP)
os.environ["TMPDIR"] = str(_TEST_TMP)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import audit_hw_variance as ahv  # noqa: E402
import bekern_full as bf  # noqa: E402
import build_jazz_slash_shape_distractors as b  # noqa: E402


@pytest.fixture()
def d_tmp_dir(request: pytest.FixtureRequest) -> pathlib.Path:
    """Create an isolated temp directory on D:\\tmp\\rerender_full\\tmp."""
    d = _TEST_TMP / f"pytest_gapt10_{request.node.name}"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_generators_are_deterministic() -> None:
    xml_j1, meta_j1 = b.generate_jazz_slash_score(7, 12345)
    xml_j2, meta_j2 = b.generate_jazz_slash_score(7, 12345)
    assert xml_j1 == xml_j2
    assert meta_j1 == meta_j2

    xml_s1, meta_s1 = b.generate_shape_note_hymn(3, 23456)
    xml_s2, meta_s2 = b.generate_shape_note_hymn(3, 23456)
    assert xml_s1 == xml_s2
    assert meta_s1 == meta_s2

    base1, _ = b.generate_clean_base_for_distractors(5, 34567)
    vis1, st1 = b.inject_visual_distractors(base1, seed=999)
    vis2, st2 = b.inject_visual_distractors(base1, seed=999)
    assert vis1 == vis2
    assert st1 == st2


def test_jazz_slash_features_and_bekern_full(d_tmp_dir: pathlib.Path) -> None:
    seen_shorthand = False
    seen_continental = False
    seen_mrep = False
    seen_multirest = False
    seen_nc = False
    seen_slash_bass = False
    seen_non_cgf = False

    for i in range(12):
        xml, meta = b.generate_jazz_slash_score(i, 20261203 + 100_000 + i)
        xml_str = xml.decode("utf-8")
        assert "<notehead>slash</notehead>" in xml_str
        assert "<unpitched>" in xml_str
        assert "♫ = ♩³♪" in xml_str
        assert "<harmony>" in xml_str

        if meta["features"]["jazz_shorthand"]:
            seen_shorthand = True
        if meta["features"]["continental_hb"] and ('text="H"' in xml_str or 'text="B"' in xml_str):
            seen_continental = True
        if meta["features"]["has_nc"]:
            seen_nc = True
            assert "<words>N.C.</words>" in xml_str
        if "<bass-step" in xml_str:
            seen_slash_bass = True
        if meta["features"]["key"] not in ("C", "G", "F"):
            seen_non_cgf = True

        p = d_tmp_dir / f"jazz_{i}.musicxml"
        p.write_bytes(xml)
        sys_texts = b.extract_bekern_full_systems(p, meta["system_spans"], d_tmp_dir, f"jazz_{i}")
        ok, stats, err = b.validate_bekern_full_page(sys_texts)
        assert ok, f"jazz_{i} failed: {err}"
        assert stats["nh_slash"] > 0
        assert stats["l3_counts"].get("<harm>", 0) > 0
        if stats["mrep"] > 0:
            seen_mrep = True
        if stats["multirest"] > 0:
            seen_multirest = True

    assert seen_shorthand
    assert seen_continental
    assert seen_mrep
    assert seen_multirest
    assert seen_nc
    assert seen_slash_bass
    assert seen_non_cgf


def test_shape_note_hymn_4part_and_shapes(d_tmp_dir: pathlib.Path) -> None:
    for i in range(6):
        xml, meta = b.generate_shape_note_hymn(i, 20261203 + 200_000 + i)
        root = ET.fromstring(xml)
        parts = [el for el in root if el.tag.split("}")[-1] == "part"]
        assert len(parts) == 4
        assert meta["tier"] == "T4_quartet_satb"
        assert meta["style"] == "folk_pop_hymnal"

        p = d_tmp_dir / f"shape_{i}.musicxml"
        p.write_bytes(xml)
        sys_texts = b.extract_bekern_full_systems(p, meta["system_spans"], d_tmp_dir, f"shape_{i}")
        ok, stats, err = b.validate_bekern_full_page(sys_texts)
        assert ok, f"shape_{i} failed: {err}"
        assert stats["nh_triangle"] > 0
        assert stats["nh_diamond"] > 0
        assert stats["nh_square"] > 0
        assert stats["l3_counts"].get("<sys_lyr>", 0) > 0


def test_visual_distractors_zero_gt_leak(d_tmp_dir: pathlib.Path) -> None:
    for i in range(4):
        gt_xml, meta = b.generate_clean_base_for_distractors(i, 20261203 + 300_000 + i)
        vis_xml, dstats = b.inject_visual_distractors(gt_xml, seed=555 + i)

        assert dstats["every_bar_numbers"] is True
        assert dstats["fingerings_added"] > 0
        assert dstats["bowings_added"] > 0
        assert dstats["plate_footnote_added"] is True
        assert dstats["extra_stanza_block_added"] is True

        vis_str = vis_xml.decode("utf-8")
        assert "<measure-numbering>measure</measure-numbering>" in vis_str
        assert "<fingering>" in vis_str
        assert ("<up-bow" in vis_str) or ("<down-bow" in vis_str)
        assert "Public Domain" in vis_str
        assert "©" not in vis_str
        assert "All Rights Reserved" not in vis_str

        # Clean GT extraction must have ZERO distractor leaks
        gt_p = d_tmp_dir / f"dist_gt_{i}.musicxml"
        gt_p.write_bytes(gt_xml)
        sys_texts = b.extract_bekern_full_systems(gt_p, meta["system_spans"], d_tmp_dir, f"dist_{i}")
        ok, _, err = b.validate_bekern_full_page(sys_texts, check_no_distractor_leak=True)
        assert ok, f"distractor GT leak on {i}: {err}"


def test_distractor_leak_detector_catches_leaks() -> None:
    clean_sys = [
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar"
    ]
    ok, _, err = b.validate_bekern_full_page(clean_sys, check_no_distractor_leak=True)
    assert ok, err

    # Fingering leak
    bad_fing = [
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 fing-1 quarter D 4 quarter E 4 quarter F 4 bar"
    ]
    ok, _, err = b.validate_bekern_full_page(bad_fing, check_no_distractor_leak=True)
    assert not ok and "distractor_token_leak:fing-1" in (err or "")

    # Figured bass leak
    bad_fb = [
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar <fb> @0 6/4 </text_span>"
    ]
    ok, _, err = b.validate_bekern_full_page(bad_fb, check_no_distractor_leak=True)
    assert not ok and "distractor_leak_fb" in (err or "")

    # Plate footnote leak into <dir>
    bad_plate = [
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar <dir> @0 Plate No. S.M.C. 1234 </text_span>"
    ]
    ok, _, err = b.validate_bekern_full_page(bad_plate, check_no_distractor_leak=True)
    assert not ok and "distractor_text_leak:Plate No." in (err or "")


def test_end_to_end_mini_pack_and_canonical_schema(d_tmp_dir: pathlib.Path) -> None:
    summary = b.build_pack(
        out_dir=d_tmp_dir,
        n_jazz=3,
        n_shape=3,
        n_distractors=3,
        base_seed=42,
        workers=2,
    )
    assert summary["total_scores"] == 9
    assert summary["oov_count"] == 0
    assert summary["fsa_pass_rate"] == 1.0
    assert summary["harm_leak_count"] == 0
    assert summary["distractor_gt_leak_count"] == 0

    manifest = d_tmp_dir / "manifest.jsonl"
    assert manifest.is_file()
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 9
    for row in rows:
        assert row["license"] == "CC0-1.0"
        assert row["bekern_version"] == "full"
        assert b.validate_canonical_row(row) is None
        assert ahv.validate_v3_row_schema(row) == []
        # Verify per-system .txt bekern files exist under bekerns/ and resolve cleanly
        assert len(row["bekerns"]) > 0
        for bk_p in row["bekerns"]:
            assert bk_p.endswith(".txt")
            assert "/bekerns/" in bk_p.replace("\\", "/")
            assert pathlib.Path(bk_p).is_file()
            resolved = ahv.resolve_bekern_entry(bk_p)
            assert isinstance(resolved, str) and len(resolved) > 0
        # Verify .musicxml.gz sidecar exists
        assert (d_tmp_dir / row["xml_ref"]["xml_entry"]).is_file()


def test_full_600_pack_on_disk_if_present() -> None:
    manifest = b.DEFAULT_OUT_DIR / "manifest.jsonl"
    if not manifest.is_file():
        pytest.skip("600-score pack not built on this machine")
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 600
    cats = {}
    for row in rows:
        assert row["license"] == "CC0-1.0"
        assert row.get("bekern_version") == "full"
        assert b.validate_canonical_row(row) is None
        assert ahv.validate_v3_row_schema(row) == []
        for bk_p in row["bekerns"]:
            assert bk_p.endswith(".txt") and pathlib.Path(bk_p).is_file()
        cats[row["category"]] = cats.get(row["category"], 0) + 1
    assert cats.get("jazz_slash", 0) >= 200
    assert cats.get("shape_note", 0) >= 200
    assert cats.get("distractors", 0) >= 200

#!/usr/bin/env python3
"""Unit tests for build_pvg_leadsheet_wave.py (VARIANCE.md v4 enhancers) and
build_iter20_manifest.py provenance preservation & v4 wave CLI flags."""
from __future__ import annotations

import collections
import json
import pathlib
import sys
import xml.etree.ElementTree as ET

import pytest
from PIL import Image

MVD_DIR = pathlib.Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import build_iter20_manifest as b20  # noqa: E402
import build_pvg_leadsheet_wave as pvg  # noqa: E402


def _tag_local(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _make_img(path: pathlib.Path, size=(1200, 1600)) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (255, 255, 255)).save(path)
    return path


def _make_bekern(path: pathlib.Path, text: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _sample_pvg_xml() -> bytes:
    chords = [
        ("C", None, "major"),
        ("G", None, "dominant"),
        ("A", None, "minor"),
        ("F", None, "major-seventh"),
        ("D", None, "minor"),
        ("E", None, "dominant"),
        ("B", "-1", "major"),
        ("C", None, "major"),
    ]
    bars = []
    for i, (step, alt, kind) in enumerate(chords, start=1):
        attr = (
            '<attributes><divisions>1</divisions>'
            '<time><beats>4</beats><beat-type>4</beat-type></time>'
            '<clef><sign>G</sign><line>2</line></clef></attributes>'
            if i == 1
            else ""
        )
        alt_xml = f"<root-alter>{alt}</root-alter>" if alt else ""
        harm = f"<harmony><root><root-step>{step}</root-step>{alt_xml}</root><kind>{kind}</kind></harmony>"
        bars.append(
            f'<measure number="{i}">{attr}{harm}'
            f'<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>'
            f"</measure>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        '<part-list><score-part id="P1"><part-name>Vocal + Guitar</part-name></score-part></part-list>'
        '<part id="P1">' + "".join(bars) + "</part>"
        "</score-partwise>"
    ).encode("utf-8")


def _sample_multipart_multirest_xml() -> bytes:
    # P1 = Violin (active every bar), P2 = Trumpet:
    # bar 1: active, bar 2: isolated 1-bar rest (MUST NOT become <multiple-rest>1</multiple-rest>),
    # bar 3: active, bars 4..8: 5-bar rest run before active bar 9 (eligible for cue + multirest >= 2),
    # bar 9: active, bar 10: degenerate <multiple-rest>1</multiple-rest> to verify stripping.
    p1_bars = []
    p2_bars = []
    for m in range(1, 11):
        attr = (
            '<attributes><divisions>1</divisions>'
            '<time><beats>4</beats><beat-type>4</beat-type></time>'
            '<clef><sign>G</sign><line>2</line></clef></attributes>'
            if m == 1
            else ""
        )
        p1_bars.append(
            f'<measure number="{m}">{attr}'
            f'<note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><type>half</type></note>'
            f'<note><pitch><step>G</step><octave>5</octave></pitch><duration>2</duration><type>half</type></note>'
            f"</measure>"
        )
        if m == 2:
            p2_bars.append(
                f'<measure number="{m}">'
                f'<note><rest measure="yes"/><duration>4</duration><type>whole</type></note>'
                f"</measure>"
            )
        elif 4 <= m <= 8:
            p2_bars.append(
                f'<measure number="{m}">'
                f'<note><rest measure="yes"/><duration>4</duration><type>whole</type></note>'
                f"</measure>"
            )
        elif m == 10:
            p2_bars.append(
                f'<measure number="{m}">'
                f'<attributes><measure-style><multiple-rest>1</multiple-rest></measure-style></attributes>'
                f'<note><rest measure="yes"/><duration>4</duration><type>whole</type></note>'
                f"</measure>"
            )
        else:
            p2_bars.append(
                f'<measure number="{m}">{attr}'
                f'<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><type>whole</type></note>'
                f"</measure>"
            )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        '<part-list>'
        '<score-part id="P1"><part-name>Violin I</part-name></score-part>'
        '<score-part id="P2"><part-name>Trumpet in Bb</part-name></score-part>'
        '</part-list>'
        '<part id="P1">' + "".join(p1_bars) + "</part>"
        '<part id="P2">' + "".join(p2_bars) + "</part>"
        "</score-partwise>"
    ).encode("utf-8")


def _sample_melody_xml() -> bytes:
    # Stepwise melody notes suitable for TAB + hopo + bend + 1-line percussion
    seq = [
        [("E", 4), ("F", 4), ("G", 4), ("A", 4)],
        [("A", 4), ("G", 4), ("F", 4), ("E", 4)],
        [("C", 4), ("D", 4), ("E", 4), ("G", 4)],
        [("G", 4), ("A", 4), ("B", 4), ("C", 5)],
    ]
    bars = []
    for m_idx, notes in enumerate(seq, start=1):
        attr = (
            '<attributes><divisions>1</divisions>'
            '<time><beats>4</beats><beat-type>4</beat-type></time>'
            '<clef><sign>G</sign><line>2</line></clef></attributes>'
            if m_idx == 1
            else ""
        )
        n_xml = "".join(
            f'<note><pitch><step>{st}</step><octave>{oc}</octave></pitch><duration>1</duration><type>quarter</type></note>'
            for st, oc in notes
        )
        bars.append(f'<measure number="{m_idx}">{attr}{n_xml}</measure>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        '<part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>'
        '<part id="P1">' + "".join(bars) + "</part>"
        "</score-partwise>"
    ).encode("utf-8")


# ---------------------------------------------------------------------------
# Tests for Enhancer A: Guitar Chord-Box `<frame>` & Navigation
# ---------------------------------------------------------------------------

def test_inject_chord_boxes_and_nav() -> None:
    xml_in = _sample_pvg_xml()
    out1, meta1 = pvg.inject_chord_boxes_and_nav(xml_in, seed=123, add_nav_prob=1.0)
    out2, meta2 = pvg.inject_chord_boxes_and_nav(xml_in, seed=123, add_nav_prob=1.0)
    assert out1 == out2, "Enhancer A must be deterministic for a fixed seed"
    assert meta1["has_chord_diagrams"] is True
    assert meta1["frames_added"] == 8
    assert meta1["nav_added"] is True

    root = ET.fromstring(out1)
    frames = [el for el in root.iter() if _tag_local(el.tag) == "frame"]
    assert len(frames) == 8
    for fr in frames:
        f_strings = [c.text for c in fr if _tag_local(c.tag) == "frame-strings"]
        f_frets = [c.text for c in fr if _tag_local(c.tag) == "frame-frets"]
        f_notes = [c for c in fr if _tag_local(c.tag) == "frame-note"]
        assert f_strings == ["6"]
        assert len(f_frets) == 1 and int(f_frets[0]) >= 4
        assert len(f_notes) >= 4
        for fn in f_notes:
            s_val = int([c.text for c in fn if _tag_local(c.tag) == "string"][0])
            f_val = int([c.text for c in fn if _tag_local(c.tag) == "fret"][0])
            assert 1 <= s_val <= 6
            assert 0 <= f_val <= 15

    # Verify D.S. al Coda + <segno/> + <coda/>
    assert any(_tag_local(el.tag) == "segno" for el in root.iter())
    assert any(_tag_local(el.tag) == "coda" for el in root.iter())
    words = [el.text for el in root.iter() if _tag_local(el.tag) == "words" and el.text]
    assert "D.S. al Coda" in words


# ---------------------------------------------------------------------------
# Tests for Enhancer B: 1-Staff Stand Part with Multirest (>=2) & Cue
# ---------------------------------------------------------------------------

def test_extract_stand_part_with_multirest_and_cue() -> None:
    xml_in = _sample_multipart_multirest_xml()
    out_b, meta = pvg.extract_stand_part_with_multirest_and_cue(
        xml_in, part_id="P2", seed=42, add_cue_prob=1.0, add_direction_prob=1.0
    )
    root = ET.fromstring(out_b)
    parts = [ch for ch in root if _tag_local(ch.tag) == "part"]
    assert len(parts) == 1
    assert parts[0].attrib["id"] == "P2"

    # Zero degenerate <multiple-rest>1</multiple-rest> anywhere!
    mrs = [int(el.text.strip()) for el in root.iter() if _tag_local(el.tag) == "multiple-rest" and el.text]
    assert len(mrs) >= 1
    assert all(v >= 2 for v in mrs), f"Found degenerate multirest < 2: {mrs}"
    assert meta["multirest_runs"] == mrs

    # Cue entrance notes injected from Violin I
    cue_elems = [el for el in root.iter() if _tag_local(el.tag) == "cue"]
    assert len(cue_elems) >= 1
    assert meta["cue_measures_added"] in (1, 2)

    # Rehearsal + V.S./tacet direction present
    assert any(_tag_local(el.tag) == "rehearsal" for el in root.iter())
    words = [el.text for el in root.iter() if _tag_local(el.tag) == "words" and el.text]
    assert any(w in ("V.S.", "tacet") for w in words)


# ---------------------------------------------------------------------------
# Tests for Enhancer C: Dual Standard + TAB (guitar_6, bass_4, bass_5, ukulele_4)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "instrument,expected_lines",
    [
        ("guitar_6", 6),
        ("bass_4", 4),
        ("bass_5", 5),
        ("ukulele_4", 4),
    ],
)
def test_synthesize_dual_std_tab(instrument: str, expected_lines: int) -> None:
    xml_in = _sample_melody_xml()
    out_b, meta = pvg.synthesize_dual_std_tab(
        xml_in, instrument=instrument, seed=7, hopo_prob=1.0, bend_prob=0.5
    )
    assert meta["instrument"] == instrument
    assert meta["staff_lines"] == expected_lines
    assert meta["notes_total"] == 16
    assert meta["fret_coverage"] >= 0.95
    assert meta["hopo_added"] >= 1

    root = ET.fromstring(out_b)
    staves_vals = [el.text for el in root.iter() if _tag_local(el.tag) == "staves"]
    assert "2" in staves_vals

    tab_clefs = [
        el
        for el in root.iter()
        if _tag_local(el.tag) == "clef"
        and any(_tag_local(c.tag) == "sign" and c.text == "TAB" for c in el)
    ]
    assert len(tab_clefs) == 1
    lines_vals = [el.text for el in root.iter() if _tag_local(el.tag) == "staff-lines"]
    assert str(expected_lines) in lines_vals

    strings = [int(el.text) for el in root.iter() if _tag_local(el.tag) == "string" and el.text]
    frets = [int(el.text) for el in root.iter() if _tag_local(el.tag) == "fret" and el.text]
    assert len(strings) == 16 and len(frets) == 16
    assert all(1 <= s <= expected_lines for s in strings)
    assert all(0 <= f <= 20 for f in frets)

    has_hopo = any(_tag_local(el.tag) in ("hammer-on", "pull-off") for el in root.iter())
    assert has_hopo

    # Also test bend generation with bend_prob=1.0 and hopo_prob=0.0
    out_bend, meta_bend = pvg.synthesize_dual_std_tab(
        xml_in, instrument=instrument, seed=7, hopo_prob=0.0, bend_prob=1.0
    )
    assert meta_bend["bends_added"] >= 1
    root_bend = ET.fromstring(out_bend)
    assert any(_tag_local(el.tag) == "bend" for el in root_bend.iter())


# ---------------------------------------------------------------------------
# Tests for Enhancer D: Cutaway & 1-Line Percussion
# ---------------------------------------------------------------------------

def test_cutaway_and_percussion_1line() -> None:
    # 1. Cutaway on multi-part score
    mp_xml = _sample_multipart_multirest_xml()
    out_cut, m_cut = pvg.apply_cutaway_and_percussion_enhancements(mp_xml, mode="cutaway", seed=11)
    assert m_cut["hide_empty_staves"] is True
    assert m_cut["cutaway_systems_marked"] >= 2
    root_cut = ET.fromstring(out_cut)
    misc_fields = {
        el.attrib.get("name"): el.text
        for el in root_cut.iter()
        if _tag_local(el.tag) == "miscellaneous-field"
    }
    assert misc_fields.get("hideEmptyStaves") == "1"
    assert any(_tag_local(el.tag) == "print" and el.attrib.get("new-system") == "yes" for el in root_cut.iter())

    # 2. 1-line percussion (`clef-p-2` + `%` measure-repeat + `R`/`L` stickings)
    mel_xml = _sample_melody_xml()
    out_perc, m_perc = pvg.apply_cutaway_and_percussion_enhancements(mel_xml, mode="percussion_1line", seed=11)
    assert m_perc["staff_lines"] == 1
    assert m_perc["clef"] == "clef-p-2"
    assert m_perc["measure_repeats_added"] >= 1
    assert m_perc["stickings_added"] >= 8

    root_p = ET.fromstring(out_perc)
    assert any(_tag_local(el.tag) == "staff-lines" and el.text == "1" for el in root_p.iter())
    perc_clefs = [
        el
        for el in root_p.iter()
        if _tag_local(el.tag) == "clef"
        and any(_tag_local(c.tag) == "sign" and c.text == "percussion" for c in el)
        and any(_tag_local(c.tag) == "line" and c.text == "2" for c in el)
    ]
    assert len(perc_clefs) == 1
    assert any(_tag_local(el.tag) == "unpitched" for el in root_p.iter())
    assert any(_tag_local(el.tag) == "measure-repeat" and el.attrib.get("type") == "start" for el in root_p.iter())
    stickings = [el.text for el in root_p.iter() if _tag_local(el.tag) == "words" and el.text in {"R", "L"}]
    assert len(stickings) >= 8


def test_commercial_clean_filter_and_dry_run() -> None:
    excl = {"ids": {"blocked_work"}, "titles": set(), "shas": set()}
    assert pvg.is_row_commercial_clean(
        {"license": "cc-zero", "is_original": "True", "path": "a/clean_work.mxl", "title": "Original Rag"}, excl
    )
    assert not pvg.is_row_commercial_clean(
        {"license": "cc-by-nc", "is_original": "True", "path": "a/nc_work.mxl", "title": "NC"}, excl
    )
    assert not pvg.is_row_commercial_clean(
        {"license": "cc-zero", "is_original": "True", "path": "openewld/song.mxl", "title": "Pop"}, excl
    )
    assert not pvg.is_row_commercial_clean(
        {"license": "cc-zero", "is_original": "True", "path": "a/lieder.mxl", "lyricist": "Rainer Maria Rilke"}, excl
    )
    assert pvg.main(["--dry-run"]) == 0


# ---------------------------------------------------------------------------
# Tests for build_iter20_manifest.py provenance preservation & v4 wave CLI flags
# ---------------------------------------------------------------------------

def test_build_iter20_manifest_preserves_provenance_and_v4_waves(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bl = b20.load_blocklists(None, None)
    stats = collections.Counter()

    img1 = _make_img(tmp_path / "pvg_01.jpg")
    bk1 = _make_bekern(tmp_path / "pvg_01_s00.txt", "<schema:full> <part> <staff-def> clef-G-2 <harm> C </harm> 4c\n")
    raw1 = {
        "image": str(img1),
        "bekerns": [str(bk1)],
        "domain": "printed",
        "license": "CC0-1.0",
        "source_id": "v4_pvg_wave",
        "layer_mask": 15,
        "bekern_version": "full",
        "era": "20c_21c",
        "hw_meta": {"pen": "fountain", "slant_deg": 4.2},
        "has_chord_diagrams": True,
        "capture_profile": "phone_overhead_warm",
        "binding_mode": "spiral_open",
        "font": "Petaluma",
    }
    crow = b20.canonicalize_row(raw1, "v4_pvg_wave", bl, tmp_path / "nfc", tmp_path / "cl", stats)
    assert crow is not None
    final_rows, _ = b20.balance_and_assemble([crow], work_dir=tmp_path / "work", apply_photo_degrade=False)
    assert len(final_rows) == 1
    out = final_rows[0]
    assert out["hw_meta"] == {"pen": "fountain", "slant_deg": 4.2}
    assert out["has_chord_diagrams"] is True
    assert out["capture_profile"] == "phone_overhead_warm"
    assert out["binding_mode"] == "spiral_open"
    assert out["font"] == "Petaluma"

    # Also test end-to-end CLI with all 4 optional v4 wave JSONL flags
    wave_files = {}
    for wname in ("bigband", "pvg", "perc_tab", "cutaway"):
        w_img = _make_img(tmp_path / f"{wname}_01.jpg")
        w_bk = _make_bekern(tmp_path / f"{wname}_01_s00.txt", "<schema:full> <part> <staff-def> clef-G-2 4c\n")
        w_row = {
            "image": str(w_img),
            "bekerns": [str(w_bk)],
            "domain": "printed",
            "license": "CC0-1.0",
            "source_id": f"v4_{wname}",
            "layer_mask": 15,
            "bekern_version": "full",
            "era": "20c_21c",
            "has_chord_diagrams": (wname == "pvg"),
            "capture_profile": f"prof_{wname}",
            "binding_mode": "flat_single",
            "font": "Leland",
        }
        w_jsonl = tmp_path / f"{wname}.jsonl"
        w_jsonl.write_text(json.dumps(w_row) + "\n", encoding="utf-8")
        wave_files[wname] = w_jsonl

    out_jsonl = tmp_path / "merged_v4.jsonl"
    sum_json = tmp_path / "merged_v4_summary.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_iter20_manifest.py",
            "--no-defaults",
            "--no-photo-degrade",
            "--v03-blocklist", "",
            "--bad-hw-blocklist", "",
            "--work-dir", str(tmp_path / "cli_work"),
            "--out", str(out_jsonl),
            "--summary-out", str(sum_json),
            "--bigband-wave-jsonl", str(wave_files["bigband"]),
            "--pvg-wave-jsonl", str(wave_files["pvg"]),
            "--perc-tab-wave-jsonl", str(wave_files["perc_tab"]),
            "--cutaway-parts-wave-jsonl", str(wave_files["cutaway"]),
        ],
    )
    assert b20.main() == 0
    merged = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(merged) == 4
    by_src = {r["source_id"]: r for r in merged}
    assert by_src["v4_pvg"]["has_chord_diagrams"] is True
    assert by_src["v4_bigband"]["has_chord_diagrams"] is False
    assert all(r["binding_mode"] == "flat_single" and r["font"] == "Leland" for r in merged)

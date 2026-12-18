#!/usr/bin/env python3
"""Focused CPU unit tests for 20-52st Tier-1 stacking, A3 Verovio presets, and OP_MEASURE_REPEAT."""
from __future__ import annotations

import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import pytest

MVD_DIR = Path(__file__).resolve().parent
REPO_ROOT = MVD_DIR.parent.parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import bekern_canon as bc  # noqa: E402
import jit_orch_stacker as jos  # noqa: E402
import jit_sym_perturb as jsp  # noqa: E402
import jit_verovio as jv  # noqa: E402

ASER_BIN = (
    REPO_ROOT
    / "converter"
    / "assembly-serialize"
    / "target"
    / "release"
    / ("assembly-serialize.exe" if os.name == "nt" else "assembly-serialize")
)


def _make_tier1_donor_xml(
    title: str,
    n_parts: int,
    n_bars: int = 6,
    *,
    beats: int = 4,
    beat_type: int = 4,
    divisions: int = 4,
    include_transpose: bool = False,
    include_percussion: bool = False,
    include_groups: bool = True,
) -> str:
    """Build a synthetic Tier-1 multi-part MusicXML with braces, brackets, transpose, percussion."""
    bar_dur = divisions * beats * 4 // beat_type
    pl_lines = []
    if include_groups and n_parts >= 4:
        pl_lines.append(
            '    <part-group type="start" number="1"><group-symbol>bracket</group-symbol><group-barline>yes</group-barline></part-group>'
        )
    for i in range(n_parts):
        if include_groups and n_parts >= 6 and i == n_parts - 2:
            pl_lines.append(
                '    <part-group type="start" number="2"><group-symbol>brace</group-symbol><group-barline>yes</group-barline></part-group>'
            )
        pl_lines.append(f'    <score-part id="P{i + 1}"><part-name>{title}_Inst{i + 1}</part-name></score-part>')
        if include_groups and n_parts >= 6 and i == n_parts - 1:
            pl_lines.append('    <part-group type="stop" number="2"/>')
    if include_groups and n_parts >= 4:
        pl_lines.append('    <part-group type="stop" number="1"/>')

    parts_xml = []
    steps = ("C", "D", "E", "F", "G", "A", "B")
    for p_i in range(n_parts):
        is_perc = include_percussion and p_i == (n_parts // 2)
        is_transp = include_transpose and p_i == 1
        ms = []
        for m_i in range(1, n_bars + 1):
            attrs = ""
            if m_i == 1:
                tr_xml = "<transpose><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose>" if is_transp else ""
                if is_perc:
                    clef_xml = "<staff-details><staff-lines>1</staff-lines></staff-details><clef><sign>percussion</sign><line>2</line></clef>"
                elif p_i % 3 == 2:
                    clef_xml = "<clef><sign>F</sign><line>4</line></clef>"
                else:
                    clef_xml = "<clef><sign>G</sign><line>2</line></clef>"
                attrs = (
                    f"<attributes><divisions>{divisions}</divisions>"
                    f"<key><fifths>0</fifths></key>"
                    f"<time><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>"
                    f"{clef_xml}{tr_xml}</attributes>"
                )
            elif m_i == 3:
                attrs = ""
            prt = '<print new-system="yes"/>' if m_i == 3 else ""
            if is_perc:
                note_xml = (
                    f"<note><unpitched><display-step>B</display-step><display-octave>4</display-octave></unpitched>"
                    f"<duration>{bar_dur}</duration><voice>1</voice><type>whole</type></note>"
                )
            else:
                st = steps[(p_i + m_i) % len(steps)]
                octv = "3" if p_i % 3 == 2 else "4"
                note_xml = (
                    f"<note><pitch><step>{st}</step><octave>{octv}</octave></pitch>"
                    f"<duration>{bar_dur}</duration><voice>1</voice><type>whole</type>"
                    f"<lyric number=\"1\"><text>la</text></lyric></note>"
                )
            ms.append(f'    <measure number="{m_i}">{prt}{attrs}{note_xml}</measure>')
        parts_xml.append(f'  <part id="P{p_i + 1}">\n' + "\n".join(ms) + "\n  </part>")

    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        '  <part-list>\n'
        + "\n".join(pl_lines)
        + "\n  </part-list>\n"
        + "\n".join(parts_xml)
        + "\n</score-partwise>\n"
    )


def _make_through_composed_xml(n_parts: int = 2, n_bars: int = 6) -> str:
    """Build a score with distinct pitches in every consecutive bar (tests ostinato cloning)."""
    steps = ("C", "D", "E", "F", "G", "A", "B")
    pl = "\n".join(f'    <score-part id="P{i + 1}"><part-name>Part{i + 1}</part-name></score-part>' for i in range(n_parts))
    parts = []
    for p_i in range(n_parts):
        ms = []
        for m_i in range(1, n_bars + 1):
            att = (
                "<attributes><divisions>4</divisions><key><fifths>0</fifths></key>"
                "<time><beats>4</beats><beat-type>4</beat-type></time>"
                "<clef><sign>G</sign><line>2</line></clef></attributes>"
                if m_i == 1
                else ""
            )
            s1 = steps[(m_i + p_i) % len(steps)]
            s2 = steps[(m_i + p_i + 2) % len(steps)]
            notes = (
                f"<note><pitch><step>{s1}</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>"
                f"<note><pitch><step>{s2}</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>"
            )
            ms.append(f'    <measure number="{m_i}">{att}{notes}</measure>')
        parts.append(f'  <part id="P{p_i + 1}">\n' + "\n".join(ms) + "\n  </part>")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        f'  <part-list>\n{pl}\n  </part-list>\n'
        + "\n".join(parts)
        + "\n</score-partwise>\n"
    )


def _make_repeated_span_xml(span: int = 2, n_bars: int = 8) -> str:
    """Build a single-staff score with genuine identical `span`-bar repeated blocks."""
    pattern = [("C", "4"), ("E", "4"), ("G", "4"), ("F", "4")][:span]
    ms = []
    for m_i in range(n_bars):
        att = (
            "<attributes><divisions>4</divisions><key><fifths>0</fifths></key>"
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            "<clef><sign>G</sign><line>2</line></clef></attributes>"
            if m_i == 0
            else ""
        )
        if m_i < 2 * span:
            st, octv = pattern[m_i % span]
        else:
            tail = [("A", "4"), ("B", "4"), ("D", "4"), ("E", "5")]
            st, octv = tail[(m_i - 2 * span) % len(tail)]
        ms.append(
            f'    <measure number="{m_i + 1}">{att}'
            f'<note><pitch><step>{st}</step><octave>{octv}</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>'
            f'</measure>'
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        '  <part-list><score-part id="P1"><part-name>Violin</part-name></score-part></part-list>\n'
        '  <part id="P1">\n' + "\n".join(ms) + "\n  </part>\n</score-partwise>\n"
    )


# ---------------------------------------------------------------------------
# 1. Verovio A3 Conductor Page Presets (20-52 staves)
# ---------------------------------------------------------------------------


def test_verovio_a3_presets_for_20plus_conductor_scores(capfd: pytest.CaptureFixture[str]) -> None:
    import verovio  # type: ignore

    presets = {p[0]: p for p in jv.VEROVIO_PAGE_PRESETS}
    assert "A3_Portrait" in presets
    assert "A3_Landscape" in presets
    assert (presets["A3_Portrait"][1], presets["A3_Portrait"][2]) == (2970, 4200)
    assert (presets["A3_Landscape"][1], presets["A3_Landscape"][2]) == (4200, 2970)
    assert "scaleToPageSize" in jv.VERIFIED_VEROVIO_OPTIONS

    reg = jv.FontRegistry(fonts_root=None)
    seen_presets = set()
    for seed in range(1, 30):
        opts, aux = jv.sample_verovio_options(random.Random(seed), font_registry=reg, n_staves=36)
        assert aux["page_preset"] in ("A3_Portrait", "A3_Landscape")
        assert opts["scaleToPageSize"] is True
        seen_presets.add(aux["page_preset"])
    assert seen_presets == {"A3_Portrait", "A3_Landscape"}

    # Verify Verovio renders 36-part & 52-part scores cleanly onto A3 with zero warnings
    verovio.enableLog(verovio.LOG_WARNING)
    capfd.readouterr()
    for n_p in (24, 36, 52):
        xml = _make_tier1_donor_xml(f"Orch{n_p}", n_parts=n_p, n_bars=3)
        opts, _ = jv.sample_verovio_options(random.Random(n_p), font_registry=reg, n_staves=n_p)
        tk = verovio.toolkit()
        assert tk.setOptions(opts) is True
        assert tk.loadData(xml) is True
        svg = tk.renderToSVG(1)
        assert svg.count('class="measure"') == 3
    combined = capfd.readouterr().err + capfd.readouterr().out
    assert "Warning" not in combined and "Error" not in combined


# ---------------------------------------------------------------------------
# 2. jit_orch_stacker (33-52 parts, single-system, brackets/transpose/perc/cutaway)
# ---------------------------------------------------------------------------


def test_jit_orch_stacker_33_to_52_parts_features_and_cutaway(tmp_path: Path) -> None:
    d1 = _make_tier1_donor_xml("WW", n_parts=16, n_bars=6, divisions=4, include_transpose=True, include_percussion=False)
    d2 = _make_tier1_donor_xml("BrassPerc", n_parts=18, n_bars=6, divisions=12, include_transpose=True, include_percussion=True)
    d3 = _make_tier1_donor_xml("Strings", n_parts=18, n_bars=6, divisions=8, include_transpose=False, include_percussion=False)

    xml_a, meta_a = jos.stack_orchestral_musicxml([d1, d2, d3], seed=101, force_cutaway=True)
    xml_b, meta_b = jos.stack_orchestral_musicxml([d1, d2, d3], seed=101, force_cutaway=True)
    assert xml_a == xml_b
    assert meta_a == meta_b

    assert 33 <= meta_a["n_parts"] <= 52
    assert 33 <= meta_a["n_staves"] <= 52
    assert 2 <= meta_a["n_bars"] <= 4
    assert meta_a["donor_count"] in (2, 3)
    assert meta_a["part_groups_preserved"] >= 2
    assert meta_a["has_transpose"] is True
    assert meta_a["has_percussion_clef"] is True
    assert meta_a["cutaway_active"] is True
    assert 0.12 <= meta_a["cutaway_frac"] <= 0.28

    root = ET.fromstring(xml_a)
    parts = root.findall("part")
    assert len(parts) == meta_a["n_parts"]
    # Every part has exact same bar count 1..n_bars, no lyrics, no mid-slice new-system prints
    for p in parts:
        ms = p.findall("measure")
        assert [m.attrib.get("number") for m in ms] == [str(k) for k in range(1, meta_a["n_bars"] + 1)]
        assert len(p.findall(".//lyric")) == 0
        assert len(p.findall(".//print[@new-system='yes']")) == 0

    # Unique collision-free part-group start/stop pairing
    pg_starts = [el.attrib.get("number") for el in root.findall("./part-list/part-group[@type='start']")]
    pg_stops = [el.attrib.get("number") for el in root.findall("./part-list/part-group[@type='stop']")]
    assert len(pg_starts) == len(set(pg_starts))
    assert sorted(pg_starts) == sorted(pg_stops)
    assert root.findtext(".//identification/miscellaneous/miscellaneous-field[@name='hideEmptyStaves']") == "1"

    # Non-cutaway mode leaves cutaway_parts empty
    xml_nc, meta_nc = jos.stack_orchestral_musicxml([d1, d2, d3], seed=101, force_cutaway=False)
    assert meta_nc["cutaway_active"] is False
    assert meta_nc["cutaway_parts"] == []
    assert ET.fromstring(xml_nc).find(".//miscellaneous-field[@name='hideEmptyStaves']") is None

    # Verify compatibility with Verovio + hw_score_sim + assembly-serialize
    import verovio  # type: ignore
    from hw_score_sim import musescore_compat  # type: ignore

    tk = verovio.toolkit()
    opts, _ = jv.sample_verovio_options(random.Random(55), font_registry=jv.FontRegistry(None), n_staves=meta_a["n_parts"])
    assert tk.setOptions(opts) is True
    assert tk.loadData(xml_a) is True
    assert tk.getPageCount() >= 1
    svg = tk.renderToSVG(1)
    assert svg.count('class="measure"') == meta_a["n_bars"]

    xml_path = tmp_path / "stacked_orch.musicxml"
    xml_path.write_text(xml_a, encoding="utf-8")
    parsed_hw = musescore_compat.parse_score(xml_path)
    assert len(parsed_hw.parts) == meta_a["n_parts"]

    if ASER_BIN.is_file():
        out_dir = tmp_path / "bek"
        out_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [str(ASER_BIN), "bekern", "--full", "--input", str(xml_path), "--out", str(out_dir), "--stem", "stacked", "--measures", f"1..{meta_a['n_bars']}"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert proc.returncode == 0, f"assembly-serialize failed: {proc.stderr}"
        raw_bk = (out_dir / "stacked-bekern.txt").read_text(encoding="utf-8").strip()
        assert raw_bk.startswith("<schema:full>")
        canon = bc.canonicalize_bekern_text(raw_bk)
        assert "<brest>" in canon or "bar-rest" in canon


def _make_mixed_meter_donor_xml(
    title: str,
    n_parts: int,
    bar_meters: list[tuple[int, int]],
    *,
    divisions: int = 4,
    time_only_in_first_part: bool = False,
    corrupt_bar_idx: int | None = None,
) -> str:
    """Build a multi-part MusicXML with bar-by-bar meter sequence and optional corrupt duration."""
    pl_lines = [f'    <score-part id="P{i + 1}"><part-name>{title}_{i + 1}</part-name></score-part>' for i in range(n_parts)]
    parts_xml = []
    steps = ("C", "D", "E", "F", "G", "A", "B")
    for p_i in range(n_parts):
        ms = []
        prev_ts = None
        for m_idx, (beats, beat_type) in enumerate(bar_meters):
            m_num = m_idx + 1
            bar_dur = divisions * beats * 4 // beat_type
            if corrupt_bar_idx is not None and m_idx == corrupt_bar_idx and p_i == n_parts - 1:
                bar_dur = max(1, bar_dur - divisions)
            emit_time = (m_idx == 0) or ((beats, beat_type) != prev_ts and (not time_only_in_first_part or p_i == 0))
            prev_ts = (beats, beat_type)
            if m_idx == 0:
                attrs = (
                    f"<attributes><divisions>{divisions}</divisions><key><fifths>0</fifths></key>"
                    f"<time><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>"
                    "<clef><sign>G</sign><line>2</line></clef></attributes>"
                )
            elif emit_time:
                attrs = f"<attributes><time><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time></attributes>"
            else:
                attrs = ""
            # Add cross-bar slurs on consecutive bars to verify spanner pruning across sparse rest boundaries
            slur_open = '<notations><slur type="start" number="1"/></notations>' if m_idx == 0 else ""
            slur_close = '<notations><slur type="stop" number="1"/></notations>' if m_idx == 1 else ""
            st = steps[(p_i + m_idx) % len(steps)]
            note_xml = (
                f"<note><pitch><step>{st}</step><octave>4</octave></pitch>"
                f"<duration>{bar_dur}</duration><voice>1</voice>{slur_open}{slur_close}</note>"
            )
            ms.append(f'    <measure number="{m_num}">{attrs}{note_xml}</measure>')
        parts_xml.append(f'  <part id="P{p_i + 1}">\n' + "\n".join(ms) + "\n  </part>")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        '  <part-list>\n' + "\n".join(pl_lines) + "\n  </part-list>\n"
        + "\n".join(parts_xml)
        + "\n</score-partwise>\n"
    )


def test_jit_orch_stacker_variable_sparse_entry_patterns() -> None:
    d1 = _make_tier1_donor_xml("WW", n_parts=14, n_bars=6)
    d2 = _make_tier1_donor_xml("Brass", n_parts=14, n_bars=6)
    d3 = _make_tier1_donor_xml("Strings", n_parts=14, n_bars=6)

    seen_patterns: set[str] = set()
    seen_masks: set[tuple[bool, ...]] = set()
    for s in range(10, 26):
        xml_s, meta = jos.stack_orchestral_musicxml(
            [d1, d2, d3],
            seed=s,
            n_bars=4,
            target_parts_range=(24, 36),
            force_cutaway=True,
            sparse_entry_prob=1.0,
            sparse_entry_frac=(0.15, 0.25),
        )
        assert meta["cutaway_active"] is True
        assert meta["n_bars"] == 4
        assert "full_tacet" in meta["cutaway_patterns"].values()
        seen_patterns.update(meta["cutaway_patterns"].values())
        seen_patterns.update(meta["sparse_entry_patterns"].values())
        assert len(meta["sparse_entry_parts"]) >= 1

        root = ET.fromstring(xml_s)
        for p in root.findall("part"):
            ms = p.findall("measure")
            mask = tuple(m.find(".//rest[@measure='yes']") is not None for m in ms)
            if any(mask):
                seen_masks.add(mask)
            # Measure 1 must always retain <attributes>
            assert ms[0].find("attributes") is not None

    # Variable sparse-entry patterns produce multiple distinct patterns & per-part bar masks
    assert len(seen_patterns) >= 4
    assert any(p != "full_tacet" for p in seen_patterns)
    assert len(seen_masks) >= 4

    # Non-cutaway mode can still carry partial sparse-entry rests without hideEmptyStaves=1
    xml_nc, meta_nc = jos.stack_orchestral_musicxml(
        [d1, d2, d3],
        seed=42,
        n_bars=4,
        target_parts_range=(24, 32),
        force_cutaway=False,
        sparse_entry_prob=1.0,
    )
    assert meta_nc["cutaway_active"] is False
    assert meta_nc["cutaway_parts"] == []
    assert len(meta_nc["sparse_entry_parts"]) >= 1
    assert all(pat != "full_tacet" for pat in meta_nc["sparse_entry_patterns"].values())
    assert ET.fromstring(xml_nc).find(".//miscellaneous-field[@name='hideEmptyStaves']") is None


def test_jit_orch_stacker_aligned_mixed_meter_and_duration_consistency(tmp_path: Path) -> None:
    meters_ok = [(4, 4), (3, 4), (2, 4), (4, 4)]
    d1 = _make_mixed_meter_donor_xml("M1", n_parts=14, bar_meters=meters_ok, divisions=4, time_only_in_first_part=False)
    d2 = _make_mixed_meter_donor_xml("M2", n_parts=14, bar_meters=meters_ok, divisions=8, time_only_in_first_part=True)
    # Donor with mismatched bar duration in bar index 1 MUST be rejected on that window
    d_bad = _make_mixed_meter_donor_xml("BadDur", n_parts=14, bar_meters=meters_ok, divisions=4, corrupt_bar_idx=1)

    # Confirm d_bad alone has no valid mixed-meter window touching bar 1
    with pytest.raises(ValueError):
        jos.stack_orchestral_musicxml([d_bad], seed=7, n_bars=4, target_parts_range=(12, 14), allow_mixed_meter=True)

    xml_mm, meta_mm = jos.stack_orchestral_musicxml(
        [d1, d2, d_bad],
        seed=55,
        n_bars=4,
        target_parts_range=(20, 28),
        force_cutaway=True,
        sparse_entry_prob=1.0,
        allow_mixed_meter=True,
        prefer_mixed_meter=True,
    )
    assert meta_mm["is_mixed_meter"] is True
    assert meta_mm["time_sigs"] == [[4, 4], [3, 4], [2, 4], [4, 4]]
    assert "BadDur" not in " ".join(meta_mm["donor_work_ids"])

    root = ET.fromstring(xml_mm)
    parts = root.findall("part")
    assert 20 <= len(parts) <= 28
    expected_beats = ["4", "3", "2", "4"]
    for p in parts:
        ms = p.findall("measure")
        assert len(ms) == 4
        # Every part emits aligned <time> changes across all 4 bars (even d2 where only P1 had it)
        for m_idx, m_el in enumerate(ms):
            t_el = m_el.find("./attributes/time")
            assert t_el is not None, f"Missing <time> on part {p.attrib['id']} bar {m_idx + 1}"
            assert t_el.findtext("beats") == expected_beats[m_idx]
            assert t_el.findtext("beat-type") == "4"
        # Balanced spanners after partial rest replacement
        slurs = p.findall(".//slur")
        starts = sum(1 for s in slurs if s.attrib.get("type") == "start")
        stops = sum(1 for s in slurs if s.attrib.get("type") == "stop")
        assert starts == stops

    # Verify Verovio + assembly-serialize accept the mixed-meter stacked score cleanly
    import verovio  # type: ignore

    tk = verovio.toolkit()
    opts, _ = jv.sample_verovio_options(random.Random(12), font_registry=jv.FontRegistry(None), n_staves=len(parts))
    assert tk.setOptions(opts) is True
    assert tk.loadData(xml_mm) is True
    svg = tk.renderToSVG(1)
    assert svg.count('class="measure"') == 4

    if ASER_BIN.is_file():
        xp = tmp_path / "mixed_meter.musicxml"
        xp.write_text(xml_mm, encoding="utf-8")
        out_dir = tmp_path / "bek_mm"
        out_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [str(ASER_BIN), "bekern", "--full", "--input", str(xp), "--out", str(out_dir), "--stem", "mm", "--measures", "1..4"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert proc.returncode == 0, f"assembly-serialize failed on mixed-meter: {proc.stderr}"
        bk = (out_dir / "mm-bekern.txt").read_text(encoding="utf-8").strip()
        assert "time-4-4" in bk and "time-3-4" in bk and "time-2-4" in bk


# ---------------------------------------------------------------------------
# 3. OP_MEASURE_REPEAT (natural detection, ostinato cloning, rate >= 3.5%, GT parity)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("span", [1, 2, 4])
def test_op_measure_repeat_natural_identical_bars_and_gt_parity(span: int, tmp_path: Path) -> None:
    xml_in = _make_repeated_span_xml(span=span, n_bars=max(4, span * 2 + 1))
    xml_out, sym = jsp.perturb_musicxml_symbolic(
        xml_in,
        random.Random(300 + span),
        p_apply=1.0,
        force_ops=[jsp.OP_MEASURE_REPEAT],
    )
    assert sym["active"] is True
    assert jsp.OP_MEASURE_REPEAT in sym["ops"]

    root_out = ET.fromstring(xml_out)
    starts = [el for el in root_out.findall(".//measure-repeat") if el.attrib.get("type") == "start"]
    stops = [el for el in root_out.findall(".//measure-repeat") if el.attrib.get("type") == "stop"]
    assert len(starts) >= 1
    assert len(stops) >= 1
    assert any((el.text or "").strip() == str(span) for el in starts)

    # Verify Verovio + hw_score_sim + assembly-serialize parity
    import verovio  # type: ignore
    from hw_score_sim import musescore_compat  # type: ignore

    tk = verovio.toolkit()
    assert tk.loadData(xml_out) is True
    svg = tk.renderToSVG(1)
    assert 'class="mRpt"' in svg

    xml_p = tmp_path / f"nat_mrep_{span}.musicxml"
    xml_p.write_text(xml_out, encoding="utf-8")
    parsed_hw = musescore_compat.parse_score(xml_p)
    assert any(m.measure_repeat == span for m in parsed_hw.parts[0].measures)

    if ASER_BIN.is_file():
        out_dir = tmp_path / f"bek_{span}"
        out_dir.mkdir(parents=True, exist_ok=True)
        n_m = len(root_out.findall(".//part[1]/measure"))
        proc = subprocess.run(
            [str(ASER_BIN), "bekern", "--full", "--input", str(xml_p), "--out", str(out_dir), "--stem", "mrep", "--measures", f"1..{n_m}"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, proc.stderr
        bk = (out_dir / "mrep-bekern.txt").read_text(encoding="utf-8").strip()
        assert f"mrep-{span}" in bk


def test_op_measure_repeat_clones_through_composed_ostinato_and_hits_rate_floor(tmp_path: Path) -> None:
    xml_tc = _make_through_composed_xml(n_parts=2, n_bars=6)
    xml_out, sym = jsp.perturb_musicxml_symbolic(
        xml_tc,
        random.Random(77),
        p_apply=1.0,
        force_ops=[jsp.OP_MEASURE_REPEAT],
    )
    assert sym["active"] is True
    assert sym["ops"] == [jsp.OP_MEASURE_REPEAT]

    root_out = ET.fromstring(xml_out)
    starts = [el for el in root_out.findall(".//measure-repeat") if el.attrib.get("type") == "start"]
    assert len(starts) >= 1
    assert any((el.text or "").strip() in ("1", "2", "4") for el in starts)

    if ASER_BIN.is_file():
        xml_p = tmp_path / "tc_mrep.musicxml"
        xml_p.write_text(xml_out, encoding="utf-8")
        out_dir = tmp_path / "bek_tc"
        out_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [str(ASER_BIN), "bekern", "--full", "--input", str(xml_p), "--out", str(out_dir), "--stem", "tc", "--measures", "1..6"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, proc.stderr
        bk = (out_dir / "tc-bekern.txt").read_text(encoding="utf-8").strip()
        assert any(tok in bk for tok in ("mrep-1", "mrep-2", "mrep-4"))

    # Verify live-stream mrep rate >= 3.5% at p_apply=0.20
    rng = random.Random(2026)
    n_trials = 2000
    mrep_hits = 0
    for _ in range(n_trials):
        _, s = jsp.perturb_musicxml_symbolic(xml_tc, rng, p_apply=0.20)
        if jsp.OP_MEASURE_REPEAT in s["ops"]:
            mrep_hits += 1
    rate = mrep_hits / n_trials
    assert rate >= 0.035, f"Expected OP_MEASURE_REPEAT live rate >= 3.5%, got {rate:.4f}"

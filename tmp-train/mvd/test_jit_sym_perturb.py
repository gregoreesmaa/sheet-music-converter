#!/usr/bin/env python3
"""Unit tests for GT-Coupled Symbolic Perturbation (G8: jit_sym_perturb.py)."""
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

import jit_sym_perturb as jsp  # noqa: E402

ASER_BIN = (
    REPO_ROOT
    / "converter"
    / "assembly-serialize"
    / "target"
    / "release"
    / ("assembly-serialize.exe" if os.name == "nt" else "assembly-serialize")
)


def _sample_musicxml(beats: int = 4, beat_type: int = 4, fifths: int = 0) -> str:
    """Return a clean 4-measure 2-staff MusicXML 3.1 test score."""
    # Divisions = 4 -> quarter = 4, eighth = 2, half = 8
    if (beats, beat_type) == (3, 4):
        m_notes = """
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">begin</beam></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">end</beam></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">begin</beam></note>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">end</beam></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>
      <backup><duration>12</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>8</duration><voice>2</voice><type>half</type><staff>2</staff></note>
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>4</duration><voice>2</voice><type>quarter</type><staff>2</staff></note>
"""
    else:
        m_notes = """
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">begin</beam></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">end</beam></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">begin</beam></note>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">end</beam></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>8</duration><voice>2</voice><type>half</type><staff>2</staff></note>
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>8</duration><voice>2</voice><type>half</type><staff>2</staff></note>
"""
    measures = []
    for m_num in range(1, 5):
        attrs = ""
        if m_num == 1:
            attrs = f"""
      <attributes>
        <divisions>4</divisions>
        <key><fifths>{fifths}</fifths></key>
        <time><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>"""
        measures.append(f'    <measure number="{m_num}">{attrs}{m_notes}    </measure>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        '  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>\n'
        '  <part id="P1">\n'
        + "\n".join(measures)
        + "\n  </part>\n</score-partwise>\n"
    )


def _voice_measure_durations(xml_str: str) -> dict[tuple[str, str], int]:
    """Return {(measure_num, voice): total_duration} for part P1."""
    root = ET.fromstring(xml_str)
    out: dict[tuple[str, str], int] = {}
    for m in root.findall(".//measure"):
        m_num = m.attrib.get("number", "")
        for n in m.findall("note"):
            if n.find("chord") is not None or n.find("grace") is not None:
                continue
            v = n.findtext("voice") or "1"
            d = int(n.findtext("duration") or "0")
            out[(m_num, v)] = out.get((m_num, v), 0) + d
    return out


def test_inactive_when_p_apply_zero() -> None:
    xml_in = _sample_musicxml()
    xml_out, sym = jsp.perturb_musicxml_symbolic(xml_in, random.Random(1), p_apply=0.0)
    assert xml_out == xml_in
    assert sym == {"active": False, "ops": [], "actual_beats_errata": False}


def test_transpose_coherent_key_and_intervals() -> None:
    xml_in = _sample_musicxml(fifths=0).encode("utf-8")
    rng = random.Random(42)
    xml_out, sym = jsp.perturb_musicxml_symbolic(
        xml_in, rng, p_apply=1.0, force_ops=[jsp.OP_TRANSPOSE]
    )
    assert sym["active"] is True
    assert sym["ops"] == [jsp.OP_TRANSPOSE]
    assert sym["actual_beats_errata"] is False

    root_in = ET.fromstring(xml_in)
    root_out = ET.fromstring(xml_out)

    def _midis(root: ET.Element) -> list[int]:
        vals = []
        for p in root.findall(".//pitch"):
            st = p.findtext("step") or "C"
            alt = int(p.findtext("alter") or "0")
            octv = int(p.findtext("octave") or "4")
            vals.append((octv + 1) * 12 + jsp._STEP_TO_SEMI[st] + alt)
        return vals

    m_in = _midis(root_in)
    m_out = _midis(root_out)
    assert len(m_in) == len(m_out)
    diffs = {b - a for a, b in zip(m_in, m_out)}
    # Every note shifted by the exact same semitone interval
    assert len(diffs) == 1
    assert next(iter(diffs)) != 0
    fifths_out = int(root_out.findtext(".//key/fifths") or "0")
    assert -7 <= fifths_out <= 7


def test_clef_remap_updates_clef_and_preserves_range() -> None:
    xml_in = _sample_musicxml()
    rng = random.Random(7)
    xml_out, sym = jsp.perturb_musicxml_symbolic(
        xml_in, rng, p_apply=1.0, force_ops=[jsp.OP_CLEF_REMAP]
    )
    assert sym["active"] is True
    assert sym["ops"] == [jsp.OP_CLEF_REMAP]

    root_in = ET.fromstring(xml_in)
    root_out = ET.fromstring(xml_out)
    clefs_in = [(c.findtext("sign"), c.findtext("line")) for c in root_in.findall(".//clef")]
    clefs_out = [(c.findtext("sign"), c.findtext("line")) for c in root_out.findall(".//clef")]
    assert clefs_in != clefs_out

    # All resulting MIDI pitches remain within comfortable playable bounds [28, 98]
    for p in root_out.findall(".//pitch"):
        st = p.findtext("step") or "C"
        alt = int(p.findtext("alter") or "0")
        octv = int(p.findtext("octave") or "4")
        midi = (octv + 1) * 12 + jsp._STEP_TO_SEMI[st] + alt
        assert 28 <= midi <= 98


@pytest.mark.parametrize("beats,beat_type,exp_beats,exp_type", [(4, 4, "2", "2"), (3, 4, "6", "8")])
def test_meter_rebeam_preserves_rhythmic_validity(
    beats: int, beat_type: int, exp_beats: str, exp_type: str
) -> None:
    xml_in = _sample_musicxml(beats=beats, beat_type=beat_type)
    durs_before = _voice_measure_durations(xml_in)

    xml_out, sym = jsp.perturb_musicxml_symbolic(
        xml_in, random.Random(11), p_apply=1.0, force_ops=[jsp.OP_METER_REBEAM]
    )
    assert sym["active"] is True
    assert sym["ops"] == [jsp.OP_METER_REBEAM]

    root_out = ET.fromstring(xml_out)
    assert root_out.findtext(".//time/beats") == exp_beats
    assert root_out.findtext(".//time/beat-type") == exp_type
    # Exact measure durations preserved across every measure & voice
    assert _voice_measure_durations(xml_out) == durs_before
    # Beams are validly paired (every begin has a matching end)
    for m in root_out.findall(".//measure"):
        b_states = [b.text for b in m.findall(".//beam[@number='1']")]
        assert b_states.count("begin") == b_states.count("end")


def test_rhythmic_errata_isolated_zero_sibling_rests_and_measure_numbers_preserved() -> None:
    xml_in = _sample_musicxml()
    root_in = ET.fromstring(xml_in)
    m_nums_before = [m.attrib.get("number") for m in root_in.findall(".//measure")]
    rests_before = len(root_in.findall(".//note/rest"))
    durs_before = _voice_measure_durations(xml_in)

    xml_out, sym = jsp.perturb_musicxml_symbolic(
        xml_in, random.Random(19), p_apply=1.0, force_ops=[jsp.OP_RHYTHMIC_ERRATA]
    )
    assert sym["active"] is True
    assert sym["ops"] == [jsp.OP_RHYTHMIC_ERRATA]
    assert sym["actual_beats_errata"] is True

    root_out = ET.fromstring(xml_out)
    m_nums_after = [m.attrib.get("number") for m in root_out.findall(".//measure")]
    rests_after = len(root_out.findall(".//note/rest"))
    durs_after = _voice_measure_durations(xml_out)

    # Downstream measure numbers strictly unchanged
    assert m_nums_after == m_nums_before
    # Zero sibling rests injected
    assert rests_after == rests_before
    # Exactly ONE (measure, voice) has actual_beats != nominal_beats
    changed = [k for k in durs_before if durs_before[k] != durs_after[k]]
    assert len(changed) == 1


def test_atonal_tuplet_valid_time_mod_and_exact_measure_sum() -> None:
    xml_in = _sample_musicxml()
    xml_out, sym = jsp.perturb_musicxml_symbolic(
        xml_in, random.Random(23), p_apply=1.0, force_ops=[jsp.OP_ATONAL_TUPLET]
    )
    assert sym["active"] is True
    assert sym["ops"] == [jsp.OP_ATONAL_TUPLET]
    assert sym["actual_beats_errata"] is False

    root_out = ET.fromstring(xml_out)
    tms = root_out.findall(".//time-modification")
    assert len(tms) in (5, 7)
    actual_vals = {tm.findtext("actual-notes") for tm in tms}
    normal_vals = {tm.findtext("normal-notes") for tm in tms}
    assert actual_vals in ({"5"}, {"7"})
    assert normal_vals == {"4"}

    tuplets = root_out.findall(".//notations/tuplet")
    types = [t.attrib.get("type") for t in tuplets]
    assert types.count("start") == 1
    assert types.count("stop") == 1

    # Verify every measure & voice still sums to exact 4 * divisions
    div = int(root_out.findtext(".//attributes/divisions") or "1")
    durs_after = _voice_measure_durations(xml_out)
    for (m_num, voice), total in durs_after.items():
        assert total == 4 * div, f"measure {m_num} voice {voice}: {total} != {4 * div}"


def test_live_stream_rates_and_hard_cap_compliance() -> None:
    xml_in = _sample_musicxml()
    rng = random.Random(12345)
    n_trials = 2000
    counts = {op: 0 for op in jsp.ALL_SYM_OPS}
    active_cnt = 0
    errata_flag_cnt = 0

    for _ in range(n_trials):
        _, sym = jsp.perturb_musicxml_symbolic(xml_in, rng, p_apply=0.20)
        if sym["active"]:
            active_cnt += 1
        if sym["actual_beats_errata"]:
            errata_flag_cnt += 1
        for op in sym["ops"]:
            counts[op] += 1

    active_rate = active_cnt / n_trials
    errata_rate = counts[jsp.OP_RHYTHMIC_ERRATA] / n_trials
    tuplet_rate = counts[jsp.OP_ATONAL_TUPLET] / n_trials

    assert 0.16 <= active_rate <= 0.24
    assert 0.08 <= counts[jsp.OP_TRANSPOSE] / n_trials <= 0.14
    assert 0.035 <= counts[jsp.OP_CLEF_REMAP] / n_trials <= 0.08
    assert 0.035 <= counts[jsp.OP_METER_REBEAM] / n_trials <= 0.08
    # Hard caps: rhythmic_errata <= 8%, atonal_tuplet <= 6%
    assert 0.025 <= errata_rate <= jsp.RHYTHMIC_ERRATA_HARD_CAP
    assert 0.020 <= tuplet_rate <= jsp.ATONAL_TUPLET_HARD_CAP
    assert errata_flag_cnt == counts[jsp.OP_RHYTHMIC_ERRATA]


@pytest.mark.skipif(not ASER_BIN.exists(), reason="assembly-serialize binary not built")
@pytest.mark.parametrize("op", list(jsp.ALL_SYM_OPS))
def test_assembly_serialize_and_bekern_canon_compat(op: str) -> None:
    import bekern_canon as bc  # type: ignore

    xml_in = _sample_musicxml()
    xml_out, sym = jsp.perturb_musicxml_symbolic(
        xml_in, random.Random(99), p_apply=1.0, force_ops=[op]
    )
    assert sym["active"] is True
    with tempfile.TemporaryDirectory() as td:
        xml_path = Path(td) / f"pert_{op}.musicxml"
        out_dir = Path(td) / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        xml_path.write_text(xml_out, encoding="utf-8")
        proc = subprocess.run(
            [
                str(ASER_BIN),
                "bekern",
                "--input",
                str(xml_path),
                "--out",
                str(out_dir),
                "--stem",
                f"pert_{op}",
                "--measures",
                "1..4",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, f"assembly-serialize failed for {op}: {proc.stderr}"
        bek_files = sorted(out_dir.glob("*.bekern")) + sorted(out_dir.glob("*.txt"))
        assert len(bek_files) >= 1, f"No bekern output produced in {out_dir}"
        raw_bekern = bek_files[0].read_text(encoding="utf-8").strip()
        assert len(raw_bekern) > 0
        canon = bc.canonicalize_bekern(raw_bekern)
        assert len(canon.split()) > 0

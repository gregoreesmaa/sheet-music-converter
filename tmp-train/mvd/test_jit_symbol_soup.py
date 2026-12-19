#!/usr/bin/env python3
"""CPU-only unit tests for jit_symbol_soup.py, AsyncJitRenderPool wiring, and iter39 recipe."""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

MVD_DIR = Path(__file__).resolve().parent
REPO_ROOT = MVD_DIR.parent.parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import async_jit_renderer as ajr
import bekern_full as bf
import iter_recipe
import jit_symbol_soup as jss
import train_uni_v2

ASER_BIN = (
    REPO_ROOT
    / "converter"
    / "assembly-serialize"
    / "target"
    / "release"
    / ("assembly-serialize.exe" if os.name == "nt" else "assembly-serialize")
)


def _assert_exact_measure_beat_sums(xml_str: str) -> None:
    """Verify every measure in every part has exact MusicXML voice/cursor beat sums."""
    root = ET.fromstring(xml_str)
    parts = root.findall("part")
    assert len(parts) >= 1
    for part in parts:
        divisions = jss.DIVISIONS
        beats = 4
        beat_type = 4
        measures = part.findall("measure")
        assert len(measures) >= 4
        for m in measures:
            attr = m.find("attributes")
            if attr is not None:
                div_el = attr.find("divisions")
                if div_el is not None and div_el.text:
                    divisions = int(div_el.text)
                time_el = attr.find("time")
                if time_el is not None:
                    b_el = time_el.find("beats")
                    bt_el = time_el.find("beat-type")
                    if b_el is not None and b_el.text and bt_el is not None and bt_el.text:
                        beats = int(b_el.text)
                        beat_type = int(bt_el.text)
            expected = beats * (divisions * 4 // beat_type)
            is_pickup = m.attrib.get("implicit") == "yes"
            cursor = 0
            max_cursor = 0
            for child in m:
                if child.tag == "note":
                    if child.find("grace") is not None or child.find("chord") is not None:
                        continue
                    dur_el = child.find("duration")
                    assert dur_el is not None and dur_el.text is not None
                    cursor += int(dur_el.text)
                    if cursor > max_cursor:
                        max_cursor = cursor
                elif child.tag == "backup":
                    dur_el = child.find("duration")
                    assert dur_el is not None and dur_el.text is not None
                    cursor -= int(dur_el.text)
                    assert cursor >= 0, f"Measure {m.attrib.get('number')} negative cursor after <backup>"
                elif child.tag == "forward":
                    dur_el = child.find("duration")
                    assert dur_el is not None and dur_el.text is not None
                    cursor += int(dur_el.text)
                    if cursor > max_cursor:
                        max_cursor = cursor
            if is_pickup:
                assert 0 < max_cursor <= expected, (
                    f"Pickup measure {m.attrib.get('number')} out of range: got {max_cursor}, expected <= {expected}"
                )
            else:
                assert max_cursor == expected and cursor == expected, (
                    f"Measure {m.attrib.get('number')} beat sum mismatch: cursor={cursor}, max={max_cursor}, expected={expected}"
                )


def test_symbol_soup_determinism() -> None:
    xml1, meta1 = jss.generate_symbol_soup_musicxml(random.Random(12345))
    xml2, meta2 = jss.generate_symbol_soup_musicxml(random.Random(12345))
    assert xml1 == xml2
    assert meta1 == meta2
    assert 18 <= len(meta1["features"]) <= 40
    assert len(jss.FEATURE_FAMILIES) == 18


def test_symbol_soup_sparse_and_dense_regimes() -> None:
    # Explicit sparse (1 short system: 4-8 bars)
    xml_sp, meta_sp = jss.generate_symbol_soup_musicxml(random.Random(77), n_bars=6, n_staves=2)
    _assert_exact_measure_beat_sums(xml_sp)
    assert meta_sp["n_bars"] == 6
    assert meta_sp["length_regime"] == "sparse"
    assert len(meta_sp["families"]) == len(jss.FEATURE_FAMILIES)

    # Explicit dense (multi-page: 32-64 bars)
    xml_dn, meta_dn = jss.generate_symbol_soup_musicxml(random.Random(88), n_bars=48, n_staves=2)
    _assert_exact_measure_beat_sums(xml_dn)
    assert meta_dn["n_bars"] == 48
    assert meta_dn["length_regime"] == "dense"
    assert len(meta_dn["families"]) == len(jss.FEATURE_FAMILIES)

    # Unconstrained random sampling naturally hits sparse, medium, AND dense regimes
    regimes_seen = set()
    bar_counts = []
    for s in range(30):
        _, meta = jss.generate_symbol_soup_musicxml(random.Random(500 + s))
        regimes_seen.add(meta["length_regime"])
        bar_counts.append(meta["n_bars"])
    assert {"sparse", "medium", "dense"}.issubset(regimes_seen), f"Got regimes: {regimes_seen}"
    assert min(bar_counts) <= 8
    assert max(bar_counts) >= 32


def test_symbol_soup_40_pages_assembly_serialize_bekern_full(tmp_path: Path) -> None:
    assert ASER_BIN.is_file(), f"assembly-serialize binary not found at {ASER_BIN}"

    all_tokens = set()
    seen_families = set()
    seen_regimes = set()
    all_xml_blobs: list[str] = []

    for idx in range(60):
        xml_str, meta = jss.generate_symbol_soup_musicxml(random.Random(1000 + idx))
        _assert_exact_measure_beat_sums(xml_str)
        assert 18 <= len(meta["features"]) <= 40
        seen_regimes.add(meta["length_regime"])
        all_xml_blobs.append(xml_str)
        for fam, feats in meta["families"].items():
            if feats:
                seen_families.add(fam)

        xml_path = tmp_path / f"soup_{idx}.musicxml"
        xml_path.write_text(xml_str, encoding="utf-8")

        res = subprocess.run(
            [
                str(ASER_BIN),
                "bekern",
                "--input",
                str(xml_path),
                "--out",
                str(tmp_path),
                "--stem",
                f"soup_{idx}",
                "--measures",
                f"1..{meta['n_bars']}",
                "--full",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, f"assembly-serialize failed on seed {idx}: {res.stderr}"
        bek_path = tmp_path / f"soup_{idx}-bekern.txt"
        assert bek_path.is_file()
        toks = bek_path.read_text(encoding="utf-8").split()
        assert len(toks) > 20
        all_tokens.update(toks)

    # All 11 feature families covered across 40 pages
    assert seen_families == set(jss.FEATURE_FAMILIES.keys())
    assert {"sparse", "dense"}.issubset(seen_regimes)

    joined_xml = "\n".join(all_xml_blobs)
    # Verify all new BigBand / Jazz Quirks XML constructs appear
    for snippet in (
        "<falloff/>",
        "<doit/>",
        "<scoop/>",
        "<plop/>",
        '<rehearsal enclosure="square">',
        '<rehearsal enclosure="diamond">',
        '<kind text="N.C.">none</kind>',
        '<notehead parentheses="yes">x</notehead>',
        '<ending number="1, 2" type="start">',
        '<ending number="1, 2" type="stop"/>',
        '<ending number="2" type="discontinue"/>',
        "<breath-mark/>",
    ):
        assert snippet in joined_xml, f"Missing BigBand/Jazz XML snippet: {snippet}"

    # Verify all new Micro-Engraving & Publisher Quirks XML constructs appear
    for snippet in (
        "<attributes><clef><sign>",
        "<bar-style>dotted</bar-style>",
        "<bar-style>dashed</bar-style>",
        'line-type="dashed"',
        '<tied type="let-ring"/>',
        "<cue/>",
        '<tremolo type="start">2</tremolo>',
        '<tremolo type="stop">2</tremolo>',
        '<tremolo type="single">1</tremolo>',
        '<tremolo type="single">2</tremolo>',
        '<tremolo type="single">3</tremolo>',
        'cautionary="yes" parentheses="yes"',
        'cautionary="yes" bracket="yes"',
        "<words>a 2</words>",
        "<words>div.</words>",
        "<words>unis.</words>",
    ):
        assert snippet in joined_xml, f"Missing Micro-Engraving XML snippet: {snippet}"

    # Verify all new Instrument Coverage XML constructs appear
    for snippet in (
        "<staff-lines>1</staff-lines>",
        "<staff-lines>3</staff-lines>",
        "<sign>TAB</sign>",
        "<staff-tuning ",
        "<hammer-on ",
        "<pull-off ",
        "<bend><bend-alter>2</bend-alter></bend>",
        "<up-bow/>",
        "<down-bow/>",
        "<harmonic/>",
    ):
        assert snippet in joined_xml, f"Missing Instrument Coverage XML snippet: {snippet}"

    # Verify real rare bekern_full tokens emitted across original 8 + new 3 families
    assert any(t.startswith("mrep-") for t in all_tokens), "missing mrep-* token"
    assert "<harm>" in all_tokens, "missing <harm> token"
    assert "<slash-start>" in all_tokens, "missing <slash-start> token"
    assert "<slash-stop>" in all_tokens, "missing <slash-stop> token"
    assert "nh-slash" in all_tokens, "missing nh-slash token"
    assert "pedal-start" in all_tokens, "missing pedal-start token"
    assert "pedal-stop" in all_tokens, "missing pedal-stop token"
    assert "15ma-open" in all_tokens or "15mb-open" in all_tokens, "missing 15ma/15mb token"
    assert "Coda" in all_tokens, "missing Coda token"
    assert "Segno" in all_tokens, "missing Segno token"
    assert "dyn-sffz" in all_tokens or "dyn-rfz" in all_tokens, "missing rare dynamic sffz/rfz"
    assert any(t in all_tokens for t in ("q#", "qb", "3q#", "3qb")), "missing microtone accidental"

    # New Tier-1/Tier-2 bekern_full tokens
    assert "<reh>" in all_tokens, "missing <reh> token"
    assert "nh-x" in all_tokens, "missing nh-x token"
    assert "volta-1" in all_tokens, "missing volta-1 token"
    assert "volta-2" in all_tokens, "missing volta-2 token"
    assert "breath" in all_tokens, "missing breath token"
    assert "cue" in all_tokens, "missing cue token"
    assert "tremolo-2n" in all_tokens, "missing tremolo-2n token"
    assert "tremolo-1" in all_tokens, "missing tremolo-1 token"
    assert "tremolo-2" in all_tokens, "missing tremolo-2 token"
    assert "tremolo-3" in all_tokens, "missing tremolo-3 token"
    assert "acc-caut" in all_tokens, "missing acc-caut token"
    assert "acc-paren" in all_tokens, "missing acc-paren token"
    assert "lines-1" in all_tokens, "missing lines-1 token"
    assert "lines-3" in all_tokens, "missing lines-3 token"
    assert "lines-6" in all_tokens, "missing lines-6 token"
    assert any(t.startswith("clef-T") for t in all_tokens), "missing TAB clef token"
    assert "tuning-guitar-std" in all_tokens, "missing tuning-guitar-std token"
    assert any(t.startswith("str-") for t in all_tokens), "missing str-* TAB token"
    assert any(t.startswith("fret-") for t in all_tokens), "missing fret-* TAB token"
    assert "hopo" in all_tokens, "missing hopo TAB token"
    assert "bend" in all_tokens, "missing bend TAB token"
    assert "art-up-bow" in all_tokens, "missing art-up-bow token"
    assert "art-down-bow" in all_tokens, "missing art-down-bow token"
    assert "harmonics" in all_tokens, "missing harmonics token"
    assert "slur-1-open" in all_tokens and "slur-1-close" in all_tokens, "missing slur tokens"


def test_symbol_soup_hw_score_sim_render(tmp_path: Path) -> None:
    # Find a seed that exercises a special staff (TAB or 1/3-line percussion) + new quirks
    chosen_xml = None
    chosen_meta = None
    for s in range(2026, 2060):
        xml_str, meta = jss.generate_symbol_soup_musicxml(random.Random(s), n_staves=2, n_bars=8)
        if any(c in jss.SPECIAL_STAFF_FEATURES for c in meta["clefs"]):
            chosen_xml, chosen_meta = xml_str, meta
            break
    assert chosen_xml is not None and chosen_meta is not None

    xml_path = tmp_path / "soup_hw.musicxml"
    xml_path.write_text(chosen_xml, encoding="utf-8")
    out_png = tmp_path / "soup_hw.png"

    score_entry = {
        "path": str(xml_path),
        "format": "musicxml",
        "source": "jit_symbol_soup",
        "era": "20c_21c",
        "n_parts": chosen_meta["n_staves"],
        "n_staves": chosen_meta["n_staves"],
        "n_measures": chosen_meta["n_bars"],
        "symbol_soup_meta": chosen_meta,
    }
    item = ajr.render_hw_sim_page(
        score_entry=score_entry,
        out_png=out_png,
        seed=2026,
        draw_idx=0,
        aser_bin=ASER_BIN,
        timeout_sec=45.0,
    )
    assert item is not None, "hw-score-sim failed to render symbol_soup page"
    assert Path(item["image_path"]).is_file()
    assert item["domain"] == "hw_sim"
    assert item["renderer"] == "hw_sim"
    assert len(str(item.get("bekern", "")).split()) > 10


def test_async_jit_pool_symbol_soup_wiring_and_hot_reload(tmp_path: Path) -> None:
    cat_path = tmp_path / "empty_catalog.jsonl"
    cat_path.write_text("", encoding="utf-8")

    pool = ajr.AsyncJitRenderPool(
        catalog_path=cat_path,
        n_workers=0,
        symbol_soup_prob=0.04,
        temp_dir=tmp_path / "pool_tmp",
    )
    try:
        st0 = pool.stats()
        assert st0["symbol_soup_prob"] == pytest.approx(0.04)
        assert st0["symbol_soup_rendered"] == 0

        # Simulate WSD cooldown 4x decay via update_weights
        pool.update_weights(symbol_soup_prob=0.01)
        st1 = pool.stats()
        assert st1["symbol_soup_prob"] == pytest.approx(0.01)

        hot_path = tmp_path / "pool_tmp" / "_hot_weights.json"
        assert hot_path.is_file()
        payload = json.loads(hot_path.read_text(encoding="utf-8"))
        assert payload["symbol_soup_prob"] == pytest.approx(0.01)
    finally:
        pool.close()

    # Check ~45% hw_sim / ~35% verovio / ~20% musescore distribution
    rng = random.Random(42)
    counts = {"hw_sim": 0, "verovio": 0, "musescore": 0}
    n_draws = 4000
    for _ in range(n_draws):
        r = ajr.select_symbol_soup_renderer(
            rng, allow_hw=True, allow_verovio=True, allow_musescore=True
        )
        assert r in counts
        counts[r] += 1
    assert 0.41 <= counts["hw_sim"] / n_draws <= 0.49
    assert 0.31 <= counts["verovio"] / n_draws <= 0.39
    assert 0.16 <= counts["musescore"] / n_draws <= 0.24


def test_cli_flag_and_recipe_iter39_symbol_soup() -> None:
    parser = train_uni_v2.build_arg_parser()
    args_default = parser.parse_args([])
    assert args_default.online_jit_symbol_soup_prob == pytest.approx(0.0)

    args_custom = parser.parse_args(["--online-jit-symbol-soup-prob", "0.04"])
    assert args_custom.online_jit_symbol_soup_prob == pytest.approx(0.04)

    rec = iter_recipe.recipe_iter39()
    s2 = rec.stage("s2_full")
    assert s2.flags.get("--online-jit-symbol-soup-prob") == pytest.approx(0.04)


def test_symbol_soup_octave_shift_pitches_keep_written_notes_in_staff(tmp_path: Path) -> None:
    """Inside 15ma/8va/15mb/8vb bars, sounding <pitch><octave> must shift (+2/+1/-2/-1) and stay in 1..7."""
    assert ASER_BIN.is_file(), f"assembly-serialize binary not found at {ASER_BIN}"

    seen_shifts: set[tuple[str, int]] = set()
    for s in range(1, 250):
        xml_str, meta = jss.generate_symbol_soup_musicxml(random.Random(s), n_staves=1, n_bars=8)
        if meta["clefs"][0] != "clef-G2":
            continue
        feats = [f for f in meta["features"] if f in ("oct-15ma", "oct-15mb", "oct-8va", "oct-8vb")]
        if not feats:
            continue

        root = ET.fromstring(xml_str)
        part = root.find("part")
        assert part is not None
        for m in part.findall("measure"):
            active_shift: tuple[str, int] | None = None
            for el in m:
                if el.tag == "direction":
                    os_el = el.find("direction-type/octave-shift")
                    if os_el is not None:
                        otype = os_el.attrib.get("type", "")
                        osize = int(os_el.attrib.get("size", "8"))
                        if otype in ("down", "up"):
                            active_shift = (otype, osize)
                        elif otype == "stop":
                            active_shift = None
                elif el.tag == "note" and active_shift is not None:
                    oct_el = el.find("pitch/octave")
                    if oct_el is not None and oct_el.text:
                        oct_val = int(oct_el.text)
                        assert 1 <= oct_val <= 7, f"Out-of-range octave {oct_val} in seed {s}"
                        if active_shift == ("down", 15):
                            # clef-G2 base_oct=4 + 2 = 6 (or 7 for C/D/E)
                            assert oct_val in (6, 7), f"15ma expected oct in 6..7, got {oct_val}"
                        elif active_shift == ("down", 8):
                            assert oct_val in (5, 6), f"8va expected oct in 5..6, got {oct_val}"
                        elif active_shift == ("up", 15):
                            assert oct_val in (2, 3), f"15mb expected oct in 2..3, got {oct_val}"
                        elif active_shift == ("up", 8):
                            assert oct_val in (3, 4), f"8vb expected oct in 3..4, got {oct_val}"
                        seen_shifts.add(active_shift)

        xml_path = tmp_path / f"oct_{s}.musicxml"
        xml_path.write_text(xml_str, encoding="utf-8")
        res = subprocess.run(
            [
                str(ASER_BIN),
                "bekern",
                "--input",
                str(xml_path),
                "--out",
                str(tmp_path),
                "--stem",
                f"oct_{s}",
                "--measures",
                f"1..{meta['n_bars']}",
                "--full",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, f"assembly-serialize failed on seed {s}: {res.stderr}"
        if len(seen_shifts) == 4:
            break

    assert seen_shifts == {("down", 15), ("down", 8), ("up", 15), ("up", 8)}


def test_symbol_soup_mixed_g2_and_perc_3line_no_part1_clef_bleed(tmp_path: Path) -> None:
    """Part 1 (clef-G2, even with rhythm slash bar) must keep clef-G-2 while Part 2 gets percussion lines-3."""
    assert ASER_BIN.is_file(), f"assembly-serialize binary not found at {ASER_BIN}"
    from hw_score_sim.musescore_compat import _parse_musicxml_xml

    tested_seeds: list[int] = []
    for s in range(1, 200):
        xml_str, meta = jss.generate_symbol_soup_musicxml(random.Random(s), n_staves=2, n_bars=8)
        if meta["clefs"] != ["clef-G2", "staff-perc-3line"]:
            continue
        if not any(f.startswith("slash-") for f in meta["features"]):
            continue

        parsed = _parse_musicxml_xml(xml_str, "mixed_perc.musicxml")
        assert len(parsed.parts) == 2
        assert all(m.clef == "G-2" for m in parsed.parts[0].measures), (
            f"Part 1 clef bled to {[m.clef for m in parsed.parts[0].measures]} on seed {s}"
        )
        assert all(m.clef == "percussion-2" for m in parsed.parts[1].measures)
        assert parsed.parts[1].staff_lines == 3

        xml_path = tmp_path / f"mixed_{s}.musicxml"
        xml_path.write_text(xml_str, encoding="utf-8")
        out_png = tmp_path / f"mixed_{s}.png"
        item = ajr.render_hw_sim_page(
            score_entry={
                "path": str(xml_path),
                "format": "musicxml",
                "source": "jit_symbol_soup",
                "era": "20c_21c",
                "n_parts": 2,
                "n_staves": 2,
                "n_measures": meta["n_bars"],
                "symbol_soup_meta": meta,
            },
            out_png=out_png,
            seed=s,
            draw_idx=0,
            aser_bin=ASER_BIN,
            timeout_sec=45.0,
        )
        assert item is not None, f"render_hw_sim_page failed on seed {s}"
        bek_toks = str(item["bekern"]).split()
        # First <staff-def> is Part 1 (clef-G-2), second is Part 2 (clef-p-2 + lines-3)
        sd_indices = [i for i, t in enumerate(bek_toks) if t == "<staff-def>"]
        assert len(sd_indices) >= 2
        p1_slice = bek_toks[sd_indices[0] : sd_indices[1]]
        p2_slice = bek_toks[sd_indices[1] : sd_indices[1] + 8]
        assert "clef-G-2" in p1_slice and "clef-p-2" not in p1_slice, f"Part 1 header corrupted: {p1_slice}"
        assert "clef-p-2" in p2_slice and "lines-3" in p2_slice, f"Part 2 header wrong: {p2_slice}"
        tested_seeds.append(s)
        if len(tested_seeds) >= 2:
            break

    assert len(tested_seeds) >= 1, "Failed to find seed with ['clef-G2', 'staff-perc-3line'] + slash-*"


def test_symbol_soup_200_seeds_full_bekern_coverage_and_uniformity(tmp_path: Path) -> None:
    """Empirically verify 100% coverage of all musical & text bekern_full families
    and balanced sampling across 200 seeds with 0 assembly-serialize & 0 encoder errors."""
    import collections

    assert ASER_BIN.is_file(), f"assembly-serialize binary not found at {ASER_BIN}"
    bf_vocab = set(bf.FULL_TOKEN_TO_ID.keys())
    tok_counts: collections.Counter[str] = collections.Counter()

    for seed in range(200):
        xml_str, meta = jss.generate_symbol_soup_musicxml(seed)
        _assert_exact_measure_beat_sums(xml_str)
        xml_path = tmp_path / f"cov_{seed}.musicxml"
        xml_path.write_text(xml_str, encoding="utf-8")
        res = subprocess.run(
            [
                str(ASER_BIN),
                "bekern",
                "--input",
                str(xml_path),
                "--out",
                str(tmp_path),
                "--stem",
                f"cov_{seed}",
                "--measures",
                f"1..{meta['n_bars']}",
                "--full",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, f"assembly-serialize failed on seed {seed}: {res.stderr}"
        bek_txt = (tmp_path / f"cov_{seed}-bekern.txt").read_text(encoding="utf-8")
        enc = bf.encode_bekern_full_sequence(bek_txt, add_bos_eos=False)
        for tid in enc["music_ids"]:
            tok_counts[bf.FULL_ID_TO_TOKEN[tid]] += 1
        for msp in enc["text_span_meta"]:
            for t in msp["text"].split():
                if t in bf_vocab:
                    tok_counts[t] += 1

    # 100% coverage across every musical, structural, and text-placement family
    required_families: dict[str, list[str]] = {
        "keys": [f"key{k:+d}" for k in range(-7, 8)],
        "clefs": [t for t in bf_vocab if t.startswith("clef-")],
        "dynamics": [t for t in bf_vocab if t.startswith("dyn-")],
        "hairpins": [t for t in bf_vocab if t.startswith("hairpin-") and t not in ("hairpin-cresc-start", "hairpin-dim-start", "hairpin-stop")],
        "slurs": [f"slur-{n}-{d}" for n in (1, 2, 3, 4) for d in ("open", "close")],
        "pedals": ["pedal-start", "pedal-change", "pedal-stop", "pedal-sost-open", "pedal-sost-close", "pedal-uc-open", "pedal-uc-close"],
        "ottavas": ["ottava-8va", "ottava-8vb", "ottava-stop", "15ma-open", "15ma-close", "15mb-open", "15mb-close"],
        "barlines": ["bar", "bar-double", "bar-light-heavy", "bar-repeat-left", "bar-repeat-right"],
        "noteheads": ["nh-x", "nh-diamond", "nh-slash", "nh-triangle", "nh-circle-x", "nh-square"],
        "stems_beams": ["stem-up", "stem-down", "beam-start", "beam-cont", "beam-end", "beam-hook-l", "beam-hook-r"],
        "durations": ["breve", "whole", "half", "quarter", "eighth", "16th", "32nd", "64th", "128th"],
        "pitches_oct_acc": list("ABCDEFG") + [str(o) for o in range(9)] + ["a-2", "a-1", "a0", "a1", "a2", "q#", "qb", "3q#", "3qb", "acc-caut", "acc-paren"],
        "rests_ties_graces": ["rest", "bar-rest", "<multirest>", "<pickup>", "tie-start", "tie-stop", "grace", "grace-slash", "dot", "cue", "<chord>", "tup-open", ":", "tup-close"],
        "articulations_ornaments": [
            "stacc", "accent", "tenuto", "fermata", "marcato", "art-staccatissimo", "art-soft-accent",
            "art-trill", "trill-line-open", "trill-line-close", "gliss-open", "gliss-close",
            "mordent-up", "mordent-lo", "turn", "turn-inv", "tremolo-1", "tremolo-2", "tremolo-3", "tremolo-2n",
            "art-arpeggiate", "arp-up", "arp-down", "arp-non", "art-up-bow", "art-down-bow", "harmonics", "breath", "caesura",
            "fing-1", "fing-2", "fing-3", "fing-4", "fing-5",
        ],
        "navigation_mrep_volta": ["D.C.", "D.S.", "Segno", "Coda", "Fine", "mrep-1", "mrep-2", "mrep-4", "volta-1", "volta-2", "<slash-start>", "<slash-stop>"],
        "staff_tab_perc": ["lines-1", "lines-2", "lines-3", "lines-4", "lines-6", "tuning-guitar-std", "tuning-lute-ren", "unpitched", "bend", "hopo"] + [f"str-{i}" for i in range(1, 7)] + [f"fret-{i}" for i in range(25)],
        "poly_group_struct": ["<group>", "brace", "bracket", "barline", "<part>", "<staff-def>", "<staff>", "<staff-hidden>", "<transpose>", "<inst-change>", "voice-1", "voice-2", "voice-3", "voice-4", "xstaff-1", "xstaff-2"],
        "text_and_lyrics": ["<harm>", "<tempo>", "<dir>", "<reh>", "<fb>", "<part_name>", "</text_span>", "<sys_lyr>", "lyr-beg", "lyr-mid", "lyr-end", "lyr-ext"] + [f"v={i}" for i in range(1, 9)],
        "meters": [t for t in bf_vocab if t.startswith("time-")],
    }
    for fam_name, toks in required_families.items():
        missing = [t for t in toks if tok_counts[t] == 0]
        assert not missing, f"Family {fam_name!r} missing {len(missing)}/{len(toks)} tokens: {missing}"

    # Verify balanced uniformity on key equal-chance families (max/min ratio bounded)
    for fam_name in ("dynamics", "microtones_check"):
        if fam_name == "microtones_check":
            vals = [tok_counts[t] for t in ("q#", "qb", "3q#", "3qb")]
        else:
            vals = [tok_counts[t] for t in required_families[fam_name]]
        assert min(vals) >= 15, f"{fam_name} underrepresented: min={min(vals)}"
        assert max(vals) / min(vals) <= 3.0, f"{fam_name} skewed: min={min(vals)}, max={max(vals)}"


def test_symbol_soup_lyric_extend_bounded_and_multiverse_capped() -> None:
    """Every lyric <extend> must be start/stop paired within the same measure; multi-staff capped to v=1..3."""
    paired_ext_count = 0
    high_verse_seen: set[int] = set()

    for seed in range(200):
        xml_str, meta = jss.generate_symbol_soup_musicxml(seed)
        assert "<extend/>" not in xml_str, f"Unbounded bare <extend/> emitted on seed {seed}"
        root = ET.fromstring(xml_str)
        parts = root.findall("part")
        is_multi_staff = len(parts) > 1 or ("<staves>2</staves>" in xml_str)

        for part in parts:
            for m in part.findall("measure"):
                open_ext: set[int] = set()
                for note in m.findall("note"):
                    for lyr in note.findall("lyric"):
                        v_num = int(lyr.attrib.get("number", "1"))
                        if is_multi_staff:
                            assert v_num <= 3, (
                                f"Multi-staff seed {seed} emitted verse {v_num} > 3 in measure {m.attrib.get('number')}"
                            )
                        if v_num >= 4:
                            high_verse_seen.add(v_num)
                        ext_el = lyr.find("extend")
                        if ext_el is not None:
                            assert v_num <= 3, f"High verse v={v_num} must not emit <extend> on seed {seed}"
                            etype = ext_el.attrib.get("type", "")
                            assert etype in ("start", "stop"), f"Unexpected extend type={etype!r} on seed {seed}"
                            if etype == "start":
                                assert v_num not in open_ext, f"Nested extend start for v={v_num} on seed {seed}"
                                open_ext.add(v_num)
                            else:
                                assert v_num in open_ext, f"Unmatched extend stop for v={v_num} on seed {seed}"
                                open_ext.remove(v_num)
                                paired_ext_count += 1
                assert not open_ext, (
                    f"Unclosed <extend type='start'/> for verses {open_ext} in measure {m.attrib.get('number')} (seed {seed})"
                )

    assert paired_ext_count >= 20, f"Expected >=20 paired same-bar extends across 200 seeds, got {paired_ext_count}"
    assert high_verse_seen == {4, 5, 6, 7, 8}, f"Expected all high verses 4..8 on 1-staff scores, got {high_verse_seen}"


def test_symbol_soup_tab_rate_and_entry_has_tab_clef_no_false_positive(tmp_path: Path) -> None:
    """TAB staves should appear on ~20-25% of soup pages, and _entry_has_tab_clef must not check features."""
    tab_pages = 0
    n_seeds = 200
    for seed in range(n_seeds):
        _, meta = jss.generate_symbol_soup_musicxml(seed)
        if any(c in jss.TAB_STAFF_FEATURES for c in meta["clefs"]):
            tab_pages += 1
    tab_rate = tab_pages / n_seeds
    assert 0.15 <= tab_rate <= 0.30, f"Expected TAB rate in [0.15, 0.30], got {tab_rate:.3f} ({tab_pages}/{n_seeds})"

    # Non-TAB 1-staff MusicXML whose features list happened to sample staff-guitar-tab
    non_tab_xml = tmp_path / "non_tab.musicxml"
    non_tab_xml.write_text(
        "<score-partwise><part id='P1'><measure number='1'><attributes><clef><sign>G</sign><line>2</line></clef></attributes></measure></part></score-partwise>",
        encoding="utf-8",
    )
    false_pos_entry = {
        "path": str(non_tab_xml),
        "symbol_soup_meta": {
            "clefs": ["clef-G2"],
            "features": ["staff-guitar-tab", "clef-G2"],
        },
    }
    assert ajr._entry_has_tab_clef(false_pos_entry) is False

    # True TAB via clefs
    true_clef_entry = {
        "path": str(non_tab_xml),
        "symbol_soup_meta": {
            "clefs": ["clef-G2", "staff-guitar-tab"],
            "features": ["staff-guitar-tab"],
        },
    }
    assert ajr._entry_has_tab_clef(true_clef_entry) is True

    # True TAB via MusicXML <sign>TAB</sign>
    tab_xml = tmp_path / "tab.musicxml"
    tab_xml.write_text(
        "<score-partwise><part id='P1'><measure number='1'><attributes><clef><sign>TAB</sign><line>5</line></clef></attributes></measure></part></score-partwise>",
        encoding="utf-8",
    )
    assert ajr._entry_has_tab_clef({"path": str(tab_xml)}) is True



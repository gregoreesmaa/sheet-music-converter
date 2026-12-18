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
    """Verify every measure in every part has exact duration == beats * (divisions * 4 / beat_type)."""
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
            total = 0
            for note in m.findall("note"):
                if note.find("chord") is not None:
                    continue
                dur_el = note.find("duration")
                assert dur_el is not None and dur_el.text is not None
                total += int(dur_el.text)
            assert total == expected, (
                f"Measure {m.attrib.get('number')} beat sum mismatch: got {total}, expected {expected}"
            )


def test_symbol_soup_determinism() -> None:
    xml1, meta1 = jss.generate_symbol_soup_musicxml(random.Random(12345))
    xml2, meta2 = jss.generate_symbol_soup_musicxml(random.Random(12345))
    assert xml1 == xml2
    assert meta1 == meta2
    assert 10 <= len(meta1["features"]) <= 15


def test_symbol_soup_sparse_and_dense_regimes() -> None:
    # Explicit sparse (1 short system: 4-8 bars)
    xml_sp, meta_sp = jss.generate_symbol_soup_musicxml(random.Random(77), n_bars=6, n_staves=2)
    _assert_exact_measure_beat_sums(xml_sp)
    assert meta_sp["n_bars"] == 6
    assert meta_sp["length_regime"] == "sparse"
    assert len(meta_sp["families"]) == 8

    # Explicit dense (multi-page: 32-64 bars)
    xml_dn, meta_dn = jss.generate_symbol_soup_musicxml(random.Random(88), n_bars=48, n_staves=2)
    _assert_exact_measure_beat_sums(xml_dn)
    assert meta_dn["n_bars"] == 48
    assert meta_dn["length_regime"] == "dense"
    assert len(meta_dn["families"]) == 8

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


def test_symbol_soup_20_pages_assembly_serialize_bekern_full(tmp_path: Path) -> None:
    assert ASER_BIN.is_file(), f"assembly-serialize binary not found at {ASER_BIN}"

    all_tokens = set()
    seen_families = set()
    seen_regimes = set()

    for idx in range(20):
        xml_str, meta = jss.generate_symbol_soup_musicxml(random.Random(1000 + idx))
        _assert_exact_measure_beat_sums(xml_str)
        assert 10 <= len(meta["features"]) <= 15
        seen_regimes.add(meta["length_regime"])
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

    # All 8 feature families covered across 20 pages
    assert seen_families == set(jss.FEATURE_FAMILIES.keys())
    assert {"sparse", "dense"}.issubset(seen_regimes)

    # Verify real rare bekern_full tokens emitted across all 8 families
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


def test_symbol_soup_hw_score_sim_render(tmp_path: Path) -> None:
    xml_str, meta = jss.generate_symbol_soup_musicxml(random.Random(2026), n_staves=2, n_bars=8)
    xml_path = tmp_path / "soup_hw.musicxml"
    xml_path.write_text(xml_str, encoding="utf-8")
    out_png = tmp_path / "soup_hw.png"

    score_entry = {
        "path": str(xml_path),
        "format": "musicxml",
        "source": "jit_symbol_soup",
        "era": "20c_21c",
        "n_parts": meta["n_staves"],
        "n_staves": meta["n_staves"],
        "n_measures": meta["n_bars"],
        "symbol_soup_meta": meta,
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

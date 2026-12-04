#!/usr/bin/env python3
"""Unit & integration tests for `font_zoo.py` and its pipeline wiring."""

from __future__ import annotations

import collections
import json
import pathlib
import sys

import pytest

MVD_DIR = pathlib.Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import build_bigband_jazz_wave as bbw  # noqa: E402
import build_full_rerender_v1 as bfr  # noqa: E402
import font_zoo as fz  # noqa: E402


def _make_populated_zoo_dir(root: pathlib.Path) -> pathlib.Path:
    """Create a synthetic multi-registry font zoo dir with commercial-clean + disallowed entries."""
    # 1. Music standard (6 families)
    ms_dir = root / "music_standard"
    ms_dir.mkdir(parents=True, exist_ok=True)
    ms_entries = []
    for i, (name, lic) in enumerate(
        [
            ("Leland", "SIL-OFL-1.1"),
            ("Bravura", "SIL-OFL-1.1"),
            ("Leipzig", "SIL-OFL-1.1"),
            ("Gootville", "SIL-OFL-1.1"),
            ("Sebastian", "MIT"),
            ("Finale Maestro", "Apache-2.0"),
        ]
    ):
        fp = ms_dir / f"ms_{i}.otf"
        fp.write_bytes(b"OTTO" + bytes([i]) * 16)
        ms_entries.append({"name": name, "license": lic, "category": "music_standard", "file": fp.name})
    # Add disallowed fonts that MUST be rejected
    ms_entries.extend(
        [
            {"name": "EmmentalerGPL", "license": "GPL-3.0", "category": "music_standard", "file": "bad1.otf"},
            {"name": "ForbiddenAGPL", "license": "AGPL-3.0", "category": "music_standard", "file": "bad2.otf"},
            {"name": "NonCommercialMusic", "license": "CC-BY-NC-4.0", "category": "music_standard", "file": "bad3.otf"},
            {"name": "MysteryMusic", "license": "unknown", "category": "music_standard", "file": "bad4.otf"},
        ]
    )
    (ms_dir / "registry.json").write_text(json.dumps({"fonts": ms_entries}, indent=2), encoding="utf-8")

    # 2. Music distinctive + morphed (8 distinct families across distinctive + morphed)
    md_dir = root / "music_smufl_distinctive"
    md_dir.mkdir(parents=True, exist_ok=True)
    md_entries = [
        {"name": "Petaluma", "license": "SIL-OFL-1.1", "category": "music_distinctive", "genres": ["jazz", "general"]},
        {"name": "MuseJazz", "license": "SIL-OFL-1.1", "category": "music_distinctive", "genres": ["jazz", "general"]},
        {"name": "Finale Broadway", "license": "SIL-OFL-1.1", "category": "music_distinctive", "genres": ["jazz"]},
        {"name": "Beethoven", "license": "CC0-1.0", "category": "music_distinctive", "genres": ["classical"]},
        {"name": "HaydnEngrave", "license": "PDM-1.0", "category": "music_distinctive", "genres": ["classical"]},
        {"name": "MorphRoughA", "license": "Public-Domain", "category": "music_morphed", "genres": ["general"]},
        {"name": "MorphRoughB", "license": "MIT", "category": "music_morphed", "genres": ["general"]},
        {"name": "MorphRoughC", "license": "Apache-2.0", "category": "music_morphed", "genres": ["jazz", "general"]},
    ]
    (md_dir / "registry.json").write_text(json.dumps(md_entries, indent=2), encoding="utf-8")

    # 3. Text standard (6 families)
    ts_dir = root / "text_standard"
    ts_dir.mkdir(parents=True, exist_ok=True)
    ts_entries = [
        {"name": f"StdSerif{i}", "license": "SIL-OFL-1.1", "category": "text_standard", "scripts": ["latin"]}
        for i in range(6)
    ]
    (ts_dir / "registry.json").write_text(json.dumps(ts_entries, indent=2), encoding="utf-8")

    # 4. Text distinctive (7 families)
    td_dir = root / "text_distinctive"
    td_dir.mkdir(parents=True, exist_ok=True)
    td_entries = [
        {"name": f"DistDisplay{i}", "license": "SIL-OFL-1.1", "category": "text_distinctive", "scripts": ["latin"]}
        for i in range(7)
    ]
    (td_dir / "registry.json").write_text(json.dumps(td_entries, indent=2), encoding="utf-8")

    # 5. Text multilingual (Cyrillic, Greek, CJK, Hebrew, Arabic)
    tm_dir = root / "text_multilingual"
    tm_dir.mkdir(parents=True, exist_ok=True)
    tm_entries = [
        {"name": "Noto Cyrillic A", "license": "SIL-OFL-1.1", "category": "text_multilingual", "scripts": ["cyrillic", "latin"]},
        {"name": "PT Serif Cyrl", "license": "SIL-OFL-1.1", "category": "text_multilingual", "scripts": ["cyrillic", "latin"]},
        {"name": "GFS Didot Grk", "license": "SIL-OFL-1.1", "category": "text_multilingual", "scripts": ["greek", "latin"]},
        {"name": "Noto Serif CJK", "license": "SIL-OFL-1.1", "category": "text_multilingual", "scripts": ["cjk", "latin"]},
        {"name": "Frank Ruhl Heb", "license": "SIL-OFL-1.1", "category": "text_multilingual", "scripts": ["hebrew", "latin"]},
        {"name": "Amiri Arab", "license": "SIL-OFL-1.1", "category": "text_multilingual", "scripts": ["arabic", "latin"]},
    ]
    (tm_dir / "registry.json").write_text(json.dumps(tm_entries, indent=2), encoding="utf-8")

    return root


def test_license_allowlist_and_rejection(tmp_path: pathlib.Path) -> None:
    """Reject GPL/AGPL/LGPL/NC/unknown licenses; accept all 6 commercial-clean SPDX licenses."""
    for ok in ("SIL-OFL-1.1", "MIT", "Apache-2.0", "CC0-1.0", "PDM-1.0", "Public-Domain", "OFL-1.1", "cc-zero"):
        assert fz.is_commercial_clean_license(ok), f"Expected allowlisted license to pass: {ok}"

    for bad in ("GPL-3.0", "GPL-2.0-with-font-exception", "AGPL-3.0", "LGPL-2.1", "CC-BY-NC-4.0", "CC-BY-NC-SA", "unknown", "", None, "Proprietary"):
        assert not fz.is_commercial_clean_license(bad), f"Expected disallowed license to fail: {bad}"

    zoo_dir = _make_populated_zoo_dir(tmp_path / "fonts_10x")
    zoo = fz.FontZoo(root_dir=zoo_dir, use_builtin_fallback=False)
    loaded_names = {e.name for e in zoo.all_fonts}

    assert "EmmentalerGPL" not in loaded_names
    assert "ForbiddenAGPL" not in loaded_names
    assert "NonCommercialMusic" not in loaded_names
    assert "MysteryMusic" not in loaded_names
    assert zoo.rejected_count == 4
    assert all(e.license in fz.COMMERCIAL_CLEAN_LICENSES for e in zoo.all_fonts)


def test_stratified_40_60_distribution_over_500_seeds(tmp_path: pathlib.Path) -> None:
    """Over 500 seeds, distinctive_prob=0.60 yields ~40% standard and ~60% distinctive/morphed."""
    zoo_dir = _make_populated_zoo_dir(tmp_path / "fonts_10x")
    zoo = fz.FontZoo(root_dir=zoo_dir, use_builtin_fallback=False)

    n = 500
    music_tiers = collections.Counter()
    text_tiers = collections.Counter()

    # Check determinism on seed=123
    first = zoo.sample_font_pair(seed=123, genre="general", script="latin", distinctive_prob=0.60)
    second = zoo.sample_font_pair(seed=123, genre="general", script="latin", distinctive_prob=0.60)
    assert first == second
    for key in ("music_font", "music_tier", "text_font", "text_tier", "music_file", "text_file"):
        assert key in first

    for s in range(n):
        res = zoo.sample_font_pair(seed=s, genre="general", script="latin", distinctive_prob=0.60)
        music_tiers[res["music_tier"]] += 1
        text_tiers[res["text_tier"]] += 1

    music_dist_frac = (music_tiers["music_distinctive"] + music_tiers["music_morphed"]) / n
    music_std_frac = music_tiers["music_standard"] / n
    text_dist_frac = text_tiers["text_distinctive"] / n
    text_std_frac = text_tiers["text_standard"] / n

    assert 0.53 <= music_dist_frac <= 0.67, f"music distinctive frac out of band: {music_dist_frac:.3f}"
    assert 0.33 <= music_std_frac <= 0.47, f"music standard frac out of band: {music_std_frac:.3f}"
    assert 0.53 <= text_dist_frac <= 0.67, f"text distinctive frac out of band: {text_dist_frac:.3f}"
    assert 0.33 <= text_std_frac <= 0.47, f"text standard frac out of band: {text_std_frac:.3f}"
    # Both distinctive and morphed music tiers should be sampled
    assert music_tiers["music_distinctive"] > 0
    assert music_tiers["music_morphed"] > 0


def test_script_aware_multilingual_zero_tofu(tmp_path: pathlib.Path) -> None:
    """For every non-Latin script, every sampled text font must explicitly support that script (0 tofu)."""
    zoo_dir = _make_populated_zoo_dir(tmp_path / "fonts_10x")
    zoo = fz.FontZoo(root_dir=zoo_dir, use_builtin_fallback=False)
    by_name = {e.name: e for e in zoo.all_fonts if e.is_text}

    for sc in ("cyrillic", "greek", "cjk", "hebrew", "arabic"):
        for seed in range(25):
            res = zoo.sample_font_pair(seed=seed, genre="general", script=sc, distinctive_prob=0.60)
            entry = by_name[res["text_font"]]
            assert sc in entry.scripts, f"Tofu risk! script={sc} sampled {entry.name} with scripts={entry.scripts}"


def test_anti_dominance_cap_max_share_20_percent(tmp_path: pathlib.Path) -> None:
    """No single font family may exceed 20% share over 500 seeds — even with 15 variants of one family."""
    zoo_dir = tmp_path / "anti_dom"
    md_dir = zoo_dir / "music_distinctive"
    md_dir.mkdir(parents=True, exist_ok=True)
    # 15 variants of one family ("MegaFam") + 6 distinct single-variant families
    entries = [
        {"name": f"MegaFam_morph{i:02d}", "family_group": "megafam", "license": "SIL-OFL-1.1", "category": "music_morphed"}
        for i in range(15)
    ] + [
        {"name": f"UniqueMusic{i}", "family_group": f"unique_{i}", "license": "SIL-OFL-1.1", "category": "music_distinctive"}
        for i in range(6)
    ]
    (md_dir / "registry.json").write_text(json.dumps(entries), encoding="utf-8")

    zoo = fz.FontZoo(root_dir=zoo_dir, use_builtin_fallback=True)
    name_to_fam = {e.name: e.family_group for e in zoo.all_fonts if e.is_music}

    n = 500
    fam_counts = collections.Counter()
    font_counts = collections.Counter()
    for s in range(n):
        res = zoo.sample_font_pair(seed=s, genre="general", script="latin", distinctive_prob=0.60)
        fam_counts[name_to_fam[res["music_font"]]] += 1
        font_counts[res["music_font"]] += 1

    max_fam_share = max(fam_counts.values()) / n
    max_font_share = max(font_counts.values()) / n
    assert max_fam_share <= 0.20, f"Family anti-dominance violated: {max_fam_share:.3f} > 0.20 ({fam_counts.most_common(3)})"
    assert max_font_share <= 0.20, f"Font anti-dominance violated: {max_font_share:.3f} > 0.20 ({font_counts.most_common(3)})"


def test_graceful_fallback_when_dir_absent(tmp_path: pathlib.Path) -> None:
    """When `font_zoo_dir` does not exist, FontZoo falls back gracefully to built-in commercial-clean fonts."""
    missing = tmp_path / "does_not_exist_10x"
    zoo = fz.FontZoo(root_dir=missing, use_builtin_fallback=True)
    assert zoo.used_builtin_fallback is True
    assert len(zoo.all_fonts) >= 20
    assert all(e.license in fz.COMMERCIAL_CLEAN_LICENSES for e in zoo.all_fonts)

    res = zoo.sample_font_pair(seed=42, genre="jazz", script="latin", distinctive_prob=0.60)
    assert res["music_font"]
    assert res["text_font"]
    assert res["music_tier"] in ("music_standard", "music_distinctive", "music_morphed")
    assert res["text_tier"] in ("text_standard", "text_distinctive", "text_multilingual")

    # Multilingual fallback also works offline
    res_cjk = zoo.sample_font_pair(seed=42, genre="general", script="cjk", distinctive_prob=0.60)
    assert "CJK" in res_cjk["text_font"]


def test_register_fonts_for_musescore_and_cli_summary(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Staging helper copies existing local font files & CLI `--summary --json` emits valid counts."""
    zoo_dir = _make_populated_zoo_dir(tmp_path / "fonts_10x")
    zoo = fz.FontZoo(root_dir=zoo_dir, use_builtin_fallback=False)
    stage_dir = tmp_path / "ms_staged"
    stage_res = fz.register_fonts_for_musescore(zoo, stage_dir)

    assert stage_res["staged_count"] == 6
    assert pathlib.Path(stage_res["manifest_path"]).is_file()
    for sf in stage_res["staged_files"]:
        assert pathlib.Path(sf).is_file()

    rc = fz.main(["--font-zoo-dir", str(zoo_dir), "--no-fallback", "--summary", "--json"])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["total_fonts"] == 33
    assert captured["rejected_count"] == 4
    assert captured["by_category"]["music_standard"] == 6
    assert captured["by_category"]["music_distinctive"] == 5
    assert captured["by_category"]["music_morphed"] == 3


def test_builder_cli_flags_and_backward_compat(tmp_path: pathlib.Path) -> None:
    """Both `build_full_rerender_v1` and `build_bigband_jazz_wave` accept the new font-zoo flags."""
    args_default = bfr.parse_args([])
    assert str(args_default.font_zoo_dir) == str(fz.DEFAULT_FONT_ZOO_DIR)
    assert abs(args_default.distinctive_font_prob - 0.60) < 1e-9

    custom_dir = tmp_path / "custom_zoo"
    args_custom = bfr.parse_args(["--font-zoo-dir", str(custom_dir), "--distinctive-font-prob", "0.75"])
    assert args_custom.font_zoo_dir == str(custom_dir)
    assert abs(args_custom.distinctive_font_prob - 0.75) < 1e-9

    # Verify build_bigband_jazz_wave exposes font_zoo module & accepts --font-zoo-dir / --distinctive-font-prob
    assert hasattr(bbw, "fz")
    csv_p = tmp_path / "mini_pdmx.csv"
    csv_p.write_text(
        "path,license,is_original,is_draft,subset:deduplicated,n_tracks,tracks,title,composer_name,song_length.bars,genres,tags\n"
        "a/b/testcid1.mxl,cc-zero,True,False,True,10,56-57-64-65-66-0-32-33-24-58,Swing Chart,Tester,32,jazz,bigband\n",
        encoding="utf-8",
    )
    rc = bbw.main(
        [
            "--pdmx-csv",
            str(csv_p),
            "--font-zoo-dir",
            str(custom_dir),
            "--distinctive-font-prob",
            "0.60",
            "--dry-run",
        ]
    )
    assert rc == 0

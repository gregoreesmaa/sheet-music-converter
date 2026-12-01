#!/usr/bin/env python3
"""Unit tests for harvest_21c_contemporary.py (pure CPU, no network calls)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import harvest_21c_contemporary as mod


def _make_synthetic_score(width: int = 900, height: int = 1200, with_notes: bool = True) -> Image.Image:
    """Create a synthetic page with 4 staves, optionally with barlines & notes."""
    img = Image.new("RGB", (width, height), (246, 244, 238))
    draw = ImageDraw.Draw(img)
    for s in range(4):
        y0 = 150 + s * 220
        # 5 horizontal stafflines
        for line in range(5):
            y = y0 + line * 14
            draw.line([(80, y), (width - 80, y)], fill=(35, 35, 38), width=2)
        if with_notes:
            # 5 vertical barlines across the staff
            for bx in (80, 260, 440, 620, width - 80):
                draw.line([(bx, y0), (bx, y0 + 56)], fill=(25, 25, 28), width=3)
            # Noteheads + stems
            for nx in range(120, width - 110, 42):
                ny = y0 + ((nx // 42) % 5) * 14
                draw.ellipse([(nx - 7, ny - 5), (nx + 7, ny + 5)], fill=(20, 20, 25))
                draw.line([(nx + 6, ny), (nx + 6, ny - 38)], fill=(20, 20, 25), width=2)
    return img


def test_license_normalization_strict_whitelist():
    assert mod.normalize_license("CC0")[0] == "CC0"
    assert mod.normalize_license("", "https://creativecommons.org/publicdomain/zero/1.0/")[0] == "CC0"
    assert mod.normalize_license("CC BY 4.0")[0] == "CC-BY-4.0"
    assert mod.normalize_license("", "http://creativecommons.org/licenses/by/4.0/")[0] == "CC-BY-4.0"
    assert mod.normalize_license("MIT")[0] == "MIT"
    assert mod.normalize_license("BSD-3-Clause")[0] == "BSD"
    assert mod.normalize_license("Apache-2.0")[0] == "Apache-2.0"
    assert mod.normalize_license("", "https://creativecommons.org/publicdomain/mark/1.0/")[0] == "PDM 1.0"

    # Strictly rejected licenses
    for bad in [
        "CC-BY-NC-4.0",
        "CC-BY-NC-SA-4.0",
        "CC-BY-ND-4.0",
        "CC-BY-SA-4.0",
        "CC-BY-3.0",
        "CC-BY-2.0",
        "GPL-3.0",
        "Unknown",
        "NOASSERTION",
        "All rights reserved",
        "",
    ]:
        assert mod.normalize_license(bad) is None, f"Should reject license: {bad}"


def test_hard_block_metadata_and_contradictory_copyright():
    assert mod.is_blocked_metadata(title="CVC-MUSCIMA Writer 01") is not None
    assert mod.is_blocked_metadata(title="MUSCIMA++ Page 14") is not None
    assert mod.is_blocked_metadata(title="PRAIG/JAZZMUS lead sheet") is not None
    assert mod.is_blocked_metadata(source_url="https://gallica.bnf.fr/ark:/12148/btv1b10023664v") is not None
    assert mod.is_blocked_metadata(
        title="Symphony No. 1",
        description="Original Music, Copyright (c) by Composer (SABAM, UCMR-ADA)",
        license_str="https://creativecommons.org/publicdomain/mark/1.0/",
    ) is not None
    assert mod.is_blocked_metadata(title="Spanish Songs Correspondence") is not None

    # Clean 20c handwritten score passes
    assert mod.is_blocked_metadata(
        title="Inch'u Lusin? handwritten score",
        description="Handwritten musical score in pencil on printed manuscript paper, 1931.",
        source_url="https://archive.org/details/cafresas_000036",
        license_str="https://creativecommons.org/publicdomain/mark/1.0/",
    ) is None


def test_tdm_opt_out_detection():
    assert mod.check_tdm_opt_out({"TDM-Reservation": "1"}) is True
    assert mod.check_tdm_opt_out({"X-Robots-Tag": "noindex, noai"}) is True
    assert mod.check_tdm_opt_out({"TDM-Reservation": "0"}) is False
    assert mod.check_tdm_opt_out({}) is False


def test_analyze_music_page_accepts_score_rejects_blank_and_non_music():
    # 1. Valid score with staves, barlines, and notes
    score_img = _make_synthetic_score(with_notes=True)
    res_ok = mod.analyze_music_page(score_img)
    assert res_ok["is_music"] is True, res_ok
    assert res_ok["n_staves"] >= 3
    assert res_ok["n_bars"] >= 4

    # 2. Blank un-notated staff paper (staves only, no bars/notes)
    blank_staff = _make_synthetic_score(with_notes=False)
    res_blank = mod.analyze_music_page(blank_staff)
    assert res_blank["is_music"] is False, res_blank

    # 2b. Blank pre-printed staff paper WITH left-margin system barline & brace (x < 0.14*w)
    preprinted_blank = _make_synthetic_score(with_notes=False)
    draw_pb = ImageDraw.Draw(preprinted_blank)
    for s in range(4):
        y0 = 150 + s * 220
        draw_pb.line([(80, y0), (80, y0 + 56)], fill=(25, 25, 28), width=3)
        draw_pb.line([(95, y0), (95, y0 + 56)], fill=(25, 25, 28), width=2)
    res_preprinted = mod.analyze_music_page(preprinted_blank)
    assert res_preprinted["is_music"] is False, res_preprinted

    # 3. Solid white page / non-music noise
    rng = np.random.default_rng(42)
    noise = Image.fromarray(rng.integers(0, 255, size=(800, 600, 3), dtype=np.uint8))
    res_noise = mod.analyze_music_page(noise)
    assert res_noise["is_music"] is False, res_noise

    # 4. Too small
    tiny = Image.new("RGB", (200, 200), (255, 255, 255))
    assert mod.analyze_music_page(tiny)["is_music"] is False


def test_harvester_save_page_and_manifest_schema(tmp_path: Path):
    eval_manifest = tmp_path / "suite31_hw_manifest.json"
    eval_manifest.write_text(json.dumps({"pieces": []}), encoding="utf-8")

    harvester = mod.Contemporary21cHarvester(
        out_dir=tmp_path / "out",
        max_pages=5,
        max_dim=1600,
        jpeg_quality=85,
        min_free_gb=0.01,
        eval_manifest=eval_manifest,
    )
    score_img = _make_synthetic_score(width=2000, height=2600, with_notes=True)
    ok = harvester._save_page(
        img=score_img,
        prefix="test_work",
        source_platform="internet_archive",
        dataset_or_work="Test Handwritten Score",
        year=2024,
        medium_hint="graphite_pencil",
        license_canon="CC-BY-4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        source_url="https://example.org/score/1",
    )
    assert ok is True
    assert len(harvester.records) == 1

    # Duplicate save rejected
    ok_dup = harvester._save_page(
        img=score_img,
        prefix="test_work",
        source_platform="internet_archive",
        dataset_or_work="Test Handwritten Score",
        year=2024,
        medium_hint="graphite_pencil",
        license_canon="CC-BY-4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        source_url="https://example.org/score/1",
    )
    assert ok_dup is False

    # Verify resized max_dim=1600 and exact manifest schema
    rec = json.loads(harvester.manifest_path.read_text(encoding="utf-8").strip())
    expected_keys = {
        "path",
        "source_platform",
        "dataset_or_work",
        "year",
        "medium_hint",
        "license",
        "license_url",
        "source_url",
        "sha256",
        "n_staves",
        "n_bars",
    }
    assert set(rec.keys()) == expected_keys
    saved_img = Image.open(rec["path"])
    assert saved_img.mode == "RGB"
    assert max(saved_img.size) == 1600
    assert rec["n_staves"] >= 3
    assert rec["n_bars"] >= 4

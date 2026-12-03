#!/usr/bin/env python3
"""Pytest suite for VARIANCE.md v3 §1.4 & §6.2 negative-control generator (CPU-only, temp on D:)."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import gen_neg_controls_iter14 as gen  # noqa: E402

D_TMP_ROOT = Path(r"D:\tmp\rerender_full\tmp")


@pytest.fixture()
def d_tmp_dir() -> Path:
    """Create a test working directory on D: (zero bytes on C:) and clean up after."""
    D_TMP_ROOT.mkdir(parents=True, exist_ok=True)
    path = D_TMP_ROOT / f"pytest_neg_ctrl_v3_{os.getpid()}_{int(time.time() * 1000)}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def test_plan_quotas_and_determinism_1000() -> None:
    p1 = gen._build_plan(count=1000, seed=20261203)
    p2 = gen._build_plan(count=1000, seed=20261203)
    assert len(p1) == 1000
    assert p1 == p2

    cats = Counter(r["neg_category"] for r in p1)
    subs = Counter(r["neg_subtype"] for r in p1)
    orients = Counter(r["target_orientation"] for r in p1)
    caps = Counter(r["capture"] for r in p1)
    buckets = set(r["hw_bucket"] for r in p1)

    # VARIANCE.md v3 §1.4 category bounds
    assert cats["blank_staves"] / 1000 <= 0.35
    assert cats["prose_text"] / 1000 <= 0.35
    assert cats["hard_confounder"] / 1000 >= 0.30
    assert sum(cats.values()) == 1000

    # All required subtypes present
    for req_sub in (
        "blank_staves_printed",
        "blank_staves_hand_ruled",
        "title_page",
        "program_notes",
        "multilingual_text",
        "notebook_grid",
        "chord_lyric_sheet",
        "table_diagram_chart",
        "unreadable_glare_blur",
    ):
        assert subs[req_sub] >= 80, f"Subtype {req_sub} underrepresented: {subs[req_sub]}"

    # Landscape in [25%, 40%]
    land_frac = orients["landscape"] / 1000
    assert 0.25 <= land_frac <= 0.40, f"Landscape fraction out of bounds: {land_frac}"

    # >= 80% of (H, W) buckets covered, all max_width <= 2480
    assert len(buckets) / len(gen.ALL_HW_BUCKETS) >= 0.80
    assert all(r["width"] <= gen.MAX_IMAGE_WIDTH for r in p1)

    # 50/50 clean vs photo
    assert caps["clean"] == 500
    assert caps["photo"] == 500


def test_end_to_end_generation_with_photo_degrade_cpu(d_tmp_dir: Path) -> None:
    assert gen.DEFAULT_PHOTO_DEGRADE_BIN.is_file(), (
        f"Expected built photo-degrade.exe at {gen.DEFAULT_PHOTO_DEGRADE_BIN}"
    )

    out_dir = d_tmp_dir / "pack40"
    summary = gen.generate_neg_controls(
        out_dir=out_dir,
        count=40,
        seed=424242,
        photo_degrade_bin=gen.DEFAULT_PHOTO_DEGRADE_BIN,
        temp_root=d_tmp_dir / "tmp",
        workers=4,
    )
    assert summary["count"] == 40
    assert summary["hw_bucket_coverage"] >= 0.80

    manifest_path = out_dir / "manifest.jsonl"
    assert manifest_path.is_file()
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 40

    # No leftover *_photo_params.json sidecars
    leftover_params = list((out_dir / "pages").glob("*_params.json"))
    assert leftover_params == []

    cats = Counter()
    orients = Counter()
    caps = Counter()
    buckets = set()

    for row in rows:
        # 14-Field Canonical Row Schema (VARIANCE.md v3 §6.2)
        for field in gen.CANONICAL_14_FIELDS:
            assert field in row, f"Missing canonical field {field}"

        assert row["bekerns"] == []
        assert row["layer_mask"] == 15
        assert row["domain"] == "neg_control"
        assert row["license"] == "CC0 1.0"
        assert row["xml_ref"] is None
        assert "@" in row["generator"]
        assert row["capture"] in ("clean", "photo")
        assert row["era"] in ("<=18c", "19c", "20c_21c")
        assert row["orientation"] in ("portrait", "landscape")

        img_path = Path(row["image"])
        assert img_path.is_file() and img_path.stat().st_size > 1000
        if row["capture"] == "photo":
            assert img_path.name.endswith("_photo.jpg")
        else:
            assert "_photo" not in img_path.name

        with Image.open(img_path) as im:
            w, h = im.size
            assert im.mode == "RGB"
            assert w == row["width"] and h == row["height"]
            assert w <= gen.MAX_IMAGE_WIDTH
            expected_orient = "landscape" if w > h else "portrait"
            assert row["orientation"] == expected_orient

        cats[row["neg_category"]] += 1
        orients[row["orientation"]] += 1
        caps[row["capture"]] += 1
        buckets.add(row["hw_bucket"])

    assert cats["blank_staves"] / 40 <= 0.35
    assert cats["prose_text"] / 40 <= 0.35
    assert cats["hard_confounder"] / 40 >= 0.30
    assert 0.25 <= orients["landscape"] / 40 <= 0.40
    assert caps["clean"] == 20
    assert caps["photo"] == 20
    assert len(buckets) / len(gen.ALL_HW_BUCKETS) >= 0.80


def test_legacy_exports_for_build_full_rerender_v1() -> None:
    """Ensure symbols imported by build_full_rerender_v1.py remain intact."""
    fonts = gen._discover_fonts()
    assert isinstance(fonts, list)
    import random

    rng = random.Random(123)
    np_rng = np.random.default_rng(123)
    fnt = gen._load_font(fonts, rng, 24)
    assert fnt is not None
    canvas = gen._make_paper_canvas(320, 400, rng, np_rng, aged=True)
    assert canvas.size == (320, 400)
    assert len(gen.TITLES) > 0
    assert len(gen.COMPOSERS) > 0
    assert len(gen.PROGRAM_PARAGRAPHS) > 0


def test_clamp_image_file_max_width_clamps_oversized_photo(d_tmp_dir: Path) -> None:
    over_p = d_tmp_dir / "oversized_photo.jpg"
    Image.new("RGB", (2640, 1980), (240, 240, 238)).save(over_p, format="JPEG", quality=88)
    w, h, sf = gen.clamp_image_file_max_width(over_p, max_width=gen.MAX_IMAGE_WIDTH)
    assert w == gen.MAX_IMAGE_WIDTH
    assert h == int(round(1980 * (gen.MAX_IMAGE_WIDTH / 2640.0)))
    assert sf < 1.0
    with Image.open(over_p) as im:
        assert im.size == (w, h)


def test_clean_paper_canvas_neutral_not_yellowed() -> None:
    import random

    b_vals = []
    clean_p95s = []
    for i in range(40):
        rng = random.Random(100 + i)
        np_rng = np.random.default_rng(100 + i)
        is_aged = (i % 3 == 0)
        im = gen._make_paper_canvas(160, 160, rng, np_rng, aged=is_aged)
        arr = np.asarray(im, dtype=np.float32)
        # Approximate yellow cast (R+G)/2 - B; neutral ivory should stay very small
        b_vals.append(float((0.5 * (arr[:, :, 0] + arr[:, :, 1]) - arr[:, :, 2]).mean()))
        if not is_aged:
            clean_p95s.append(float(np.percentile(arr.mean(axis=2), 95)))
    assert float(np.mean(b_vals)) <= 6.5, f"Paper canvas too yellowed: mean RGB-yellow={np.mean(b_vals):.2f}"
    # Clean non-aged NC canvas should match clean music renders (RGB 252..255, p95 >= 252, median p95 == 255)
    assert float(np.median(clean_p95s)) >= 254.0
    assert min(clean_p95s) >= 251.0


def test_continuous_wh_jitter_in_plan() -> None:
    plan = gen._build_plan(count=100, seed=20261203)
    unique_wh = {(r["width"], r["height"]) for r in plan}
    # Continuous jitter should produce far more unique (W, H) pairs than the 16 discrete buckets
    assert len(unique_wh) >= 60
    for r in plan:
        assert r["width"] <= gen.MAX_IMAGE_WIDTH
        if r["target_orientation"] == "landscape":
            assert r["width"] > r["height"]
        else:
            assert r["height"] > r["width"]

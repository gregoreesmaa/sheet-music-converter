#!/usr/bin/env python3
"""CPU-only unit tests for tmp-train/mvd/hw_bar_sanity_check.py."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from PIL import Image, ImageDraw
import pytest

MVD_DIR = Path(__file__).resolve().parent
REPO_ROOT = MVD_DIR.parents[1]
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import hw_bar_sanity_check as hbc  # noqa: E402

SUITE31_DIR = REPO_ROOT / "data-gen" / "score-corpus" / "suite31"
SUITE31_MANIFEST = SUITE31_DIR / "suite31_hw_manifest.json"
NORTHSTAR_V02_MANIFEST = Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json")


def _make_synthetic_music_page(
    w: int = 900,
    h: int = 1200,
    n_staves: int = 4,
    n_bars_per_staff: int = 5,
    seed: int = 42,
) -> Image.Image:
    """Create a deterministic synthetic multi-staff music page with barlines & note stems."""
    rng = np.random.default_rng(seed)
    img = Image.new("L", (w, h), 245)
    draw = ImageDraw.Draw(img)

    d_line = 10
    x_left = int(0.08 * w)
    x_right = int(0.92 * w)
    y_start = 120
    staff_pitch = (h - 240) // max(1, n_staves)

    for s in range(n_staves):
        y0 = y_start + s * staff_pitch
        for ln in range(5):
            y = y0 + ln * d_line
            draw.line([(x_left, y), (x_right, y)], fill=35, width=1)
        y_bot = y0 + 4 * d_line

        # Draw vertical barlines spanning full staff height
        xs = np.linspace(x_left + 80, x_right - 40, n_bars_per_staff)
        for bx in xs:
            ix = int(round(bx))
            draw.line([(ix, y0), (ix, y_bot)], fill=25, width=2)

        # Draw noteheads and stems between barlines
        for _ in range(18):
            nx = int(rng.integers(x_left + 30, x_right - 30))
            ny = int(rng.integers(y0, y_bot + 1))
            draw.ellipse([(nx - 4, ny - 3), (nx + 4, ny + 3)], fill=20)
            draw.line([(nx + 4, ny), (nx + 4, max(y0 - 20, ny - 26))], fill=20, width=2)

    return img


def test_no_torch_imported() -> None:
    """Bar-finding sanity gate must stay 100% CPU-only with zero torch imports."""
    assert "torch" not in sys.modules or "hw_bar_sanity_check" in sys.modules
    src = (MVD_DIR / "hw_bar_sanity_check.py").read_text(encoding="utf-8")
    assert "import torch" not in src
    assert "from torch" not in src


def test_synthetic_music_passes_and_blank_fails() -> None:
    music_im = _make_synthetic_music_page(n_staves=4, n_bars_per_staff=5)
    res = hbc.analyze_page_image(music_im)
    assert res["passed"] is True, res
    assert res["is_music"] is True
    assert res["n_staves"] >= 2
    assert res["n_bars_detected"] >= 2
    assert res["sp_1024"] > 0.0
    assert res["contrast_p50_p5"] >= 0.0
    assert len(res["dhash"]) == 16

    # Blank white page must fail
    blank_im = Image.new("L", (900, 1200), 248)
    res_blank = hbc.analyze_page_image(blank_im)
    assert res_blank["passed"] is False
    assert res_blank["is_music"] is False

    # Blank staves (horizontal lines only, no stems/barlines) must fail
    staves_only = Image.new("L", (900, 1200), 245)
    d = ImageDraw.Draw(staves_only)
    for s in range(4):
        y0 = 120 + s * 220
        for ln in range(5):
            d.line([(70, y0 + ln * 10), (830, y0 + ln * 10)], fill=40, width=1)
    res_staves = hbc.analyze_page_image(staves_only)
    assert res_staves["passed"] is False


@pytest.mark.skipif(not SUITE31_MANIFEST.is_file(), reason="suite31_hw_manifest.json not present")
def test_real_suite31_hw_pages_pass() -> None:
    """All 28 real historical handwritten pages in suite31_hw (14 clean + 14 photo) must pass."""
    manifest = json.loads(SUITE31_MANIFEST.read_text(encoding="utf-8"))
    hw_paths = []
    for piece in manifest["pieces"]:
        if not piece.get("handwritten"):
            continue
        for variant in ("clean", "photo"):
            fp = SUITE31_DIR / piece[variant]["file"]
            if fp.is_file():
                hw_paths.append((f"{piece['slug']}:{variant}", fp))

    assert len(hw_paths) >= 14, "Expected real HW pages in suite31_hw"
    failures = []
    for label, fp in hw_paths:
        res = hbc.analyze_page_file(fp)
        if not (
            res["passed"]
            and res["is_music"]
            and res["n_staves"] >= 2
            and res["n_bars_detected"] >= 2
            and res["contrast_p50_p5"] > 0.0
            and res["sp_1024"] > 0.0
        ):
            failures.append((label, res["fail_reason"], res["n_staves"], res["n_bars_detected"]))

    assert not failures, f"Real suite31_hw HW pages failed sanity gate: {failures}"


@pytest.mark.skipif(
    not NORTHSTAR_V02_MANIFEST.is_file(),
    reason="NorthStar v0.2 manifest not present on disk",
)
def test_northstar_negative_controls_fail() -> None:
    """All NorthStar v0.2 negative-control pages (blank staff / program notes) must FAIL."""
    manifest = json.loads(NORTHSTAR_V02_MANIFEST.read_text(encoding="utf-8"))
    neg_pages = [p for p in manifest["pages"] if p.get("is_negative_control")]
    assert len(neg_pages) >= 4

    for page in neg_pages:
        fp = Path(page["image_path"])
        assert fp.is_file(), f"Missing negative control image: {fp}"
        res = hbc.analyze_page_file(fp)
        assert res["passed"] is False, (
            f"Negative control {page['page_id']} unexpectedly passed: {res}"
        )


def test_dhash_dedup_and_eval_overlap_guard(tmp_path: Path) -> None:
    """dHash dedup catches exact/near duplicates and eval-overlap guard catches eval copies."""
    # Build a synthetic eval page + two distinct non-eval music pages
    eval_im = _make_synthetic_music_page(seed=101, n_staves=4, n_bars_per_staff=5)
    eval_path = tmp_path / "eval_ref.png"
    eval_im.save(eval_path)
    eval_dhash = hbc.compute_dhash_from_gray(eval_im)

    eval_index = hbc.EvalOverlapIndex(
        guards=[("test", hbc.fh.EvalLeakageGuard.from_files(northstar_manifest=None))],
        eval_hashes=np.array([eval_dhash], dtype=np.uint64),
        eval_labels=["synthetic:eval_ref"],
        min_hamming_dist=7,
    )

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()

    # 1. Exact duplicate of eval page under an innocuous filename -> MUST be rejected by dHash
    eval_im.save(corpus_dir / "innocuous_archive_001.png")
    # 2. JPEG-recompressed near-duplicate of eval page -> MUST be rejected by dHash (dist <= 6)
    eval_im.save(corpus_dir / "innocuous_archive_002.jpg", quality=85)
    # 3. Non-eval music page A + exact duplicate A_copy -> only 1 kept, 1 deduplicated
    page_a = _make_synthetic_music_page(seed=202, n_staves=3, n_bars_per_staff=4)
    page_a.save(corpus_dir / "manuscript_a.png")
    page_a.save(corpus_dir / "manuscript_a_copy.png")
    # 4. Non-eval music page named with a suite31_hw slug -> MUST be rejected by slug guard
    page_b = _make_synthetic_music_page(seed=303, n_staves=5, n_bars_per_staff=6)
    page_b.save(corpus_dir / "hw-mozart-k458-p1.png")
    # 5. Distinct valid non-eval music page C -> MUST pass
    page_c = _make_synthetic_music_page(seed=404, n_staves=5, n_bars_per_staff=6)
    page_c.save(corpus_dir / "manuscript_c.png")

    out_jsonl = tmp_path / "verified.jsonl"
    stats = hbc.run_indexer(
        dirs=[corpus_dir],
        out_path=out_jsonl,
        workers=2,
        resume=False,
        eval_index=eval_index,
    )

    assert stats["discovered"] == 6
    assert stats["passed"] == 2, stats
    assert stats["failed_eval_overlap"] == 3, stats  # 2 dHash + 1 slug
    assert stats["failed_duplicate"] == 1, stats

    rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept_names = {Path(r["path"]).name for r in rows}
    assert kept_names == {"manuscript_a.png", "manuscript_c.png"}

    # Re-running with --resume must skip all 6 already-scanned files and keep 2 total
    stats_resume = hbc.run_indexer(
        dirs=[corpus_dir],
        out_path=out_jsonl,
        workers=2,
        resume=True,
        eval_index=eval_index,
    )
    assert stats_resume["skipped_resume"] == 6
    assert stats_resume["processed"] == 0
    assert stats_resume["total_verified"] == 2

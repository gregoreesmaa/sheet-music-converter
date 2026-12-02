"""Unit tests for tmp-train/mvd/build_real_hw_stitched_v2.py (100% CPU, temp on D:)."""
from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

MVD_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MVD_DIR))

import build_real_hw_stitched_v2 as mod  # noqa: E402


def _make_dummy_strip(path: Path, w: int = 800, h: int = 120, bg=(232, 224, 206)) -> mod.StripRecord:
    arr = np.full((h, w, 3), bg, dtype=np.uint8)
    # Draw 5 horizontal dark staff lines
    for i in range(5):
        y = 30 + i * 12
        arr[y : y + 2, 20 : w - 20] = (35, 30, 25)
    # Draw a few dark notehead blobs
    for x in range(80, w - 80, 90):
        arr[42:54, x : x + 12] = (25, 22, 18)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")
    return mod.StripRecord(
        strip_id=path.stem,
        image_path=str(path),
        bekern_text="<staff> clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar",
        source_pool="unit_test_pool",
        source_page="test_page_01",
        orig_sys_idx=0,
        license="PDM 1.0",
        archive="unit_test_archive",
        width=w,
        height=h,
        bg_rgb=bg,
        n_tokens=9,
    )


def test_commercial_deny_and_eval_overlap():
    eval_stems = {"hw-beethoven-op135", "ns-pilot-010", "suite31_piece_xyz"}
    # Commercial quarantine items MUST be rejected
    assert mod.is_denied_or_eval_overlap(["D:/tmp/debussy-omr/page1.jpg"], eval_stems)
    assert mod.is_denied_or_eval_overlap(["bnf.fr/ark:/12148/btv1b100758011"], eval_stems)
    assert mod.is_denied_or_eval_overlap(["gallica_archive"], eval_stems)
    assert mod.is_denied_or_eval_overlap(["cvc-muscima_001.png"], eval_stems)
    assert mod.is_denied_or_eval_overlap(["hw-mozart-k458-1-s0.png"], eval_stems)
    assert mod.is_denied_or_eval_overlap(["CC-BY-NC-4.0"], eval_stems)
    # Eval overlap items MUST be rejected
    assert mod.is_denied_or_eval_overlap(["hw-beethoven-op135_p1.jpg"], eval_stems)
    assert mod.is_denied_or_eval_overlap(["suite31_piece_xyz"], eval_stems)
    # Commercial-clean non-eval items MUST pass
    assert not mod.is_denied_or_eval_overlap(
        ["D:/tmp/real-hw-train/renders/hw-mozart-k428-1-s0.png", "PDM 1.0", "rism_hw"],
        eval_stems,
    )


def test_canonicalize_and_validate_bekern():
    vocab = mod.get_valid_vocab()
    res = mod.canonicalize_and_validate_bekern(
        "<staff> clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 bar",
        vocab,
    )
    assert res is not None
    canon_txt, n_toks = res
    assert n_toks >= 5
    assert all(t in vocab for t in canon_txt.split())

    # OOV token MUST be rejected
    assert mod.canonicalize_and_validate_bekern("<staff> clef-G2 MADE_UP_OOV_TOKEN bar", vocab) is None
    # Empty / too short MUST be rejected
    assert mod.canonicalize_and_validate_bekern("", vocab) is None
    assert mod.canonicalize_and_validate_bekern("bar", vocab) is None


def test_trim_dark_bezel_and_estimate_paper_rgb():
    arr = np.full((120, 400, 3), (230, 220, 200), dtype=np.uint8)
    # Add dark scanner bezel on left/right (20px) and top (8px)
    arr[:, :20] = (15, 15, 15)
    arr[:, -20:] = (20, 20, 20)
    arr[:8, :] = (10, 10, 10)
    trimmed = mod.trim_dark_bezel(arr, max_frac=0.10)
    assert trimmed.shape[1] == 360
    assert trimmed.shape[0] == 112
    bg = mod.estimate_paper_rgb(trimmed)
    assert abs(bg[0] - 230) <= 3
    assert abs(bg[1] - 220) <= 3
    assert abs(bg[2] - 200) <= 3


def test_composite_single_page_and_pack_tar_shards():
    tmp_root = Path(r"D:\tmp\rerender_full\tmp\test_real_hw_stitched_v2")
    if tmp_root.exists():
        import shutil
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    s1 = _make_dummy_strip(tmp_root / "s1.png", w=900, h=130, bg=(236, 228, 210))
    s2 = _make_dummy_strip(tmp_root / "s2.png", w=860, h=125, bg=(215, 205, 185))
    s3 = _make_dummy_strip(tmp_root / "s3.png", w=920, h=135, bg=(242, 238, 225))

    clean_out = tmp_root / "pages" / "rhw2_000000_clean.jpg"
    stage_out = tmp_root / "_stage" / "rhw2_000000.png"
    clean_out.parent.mkdir(parents=True, exist_ok=True)
    stage_out.parent.mkdir(parents=True, exist_ok=True)

    meta = mod.composite_single_page(
        page_idx=0,
        selected=[s1, s2, s3],
        seed=42,
        is_photo=False,
        clean_out_path=clean_out,
        photo_stage_path=stage_out,
    )
    assert clean_out.is_file()
    assert meta["n_systems"] == 3
    assert meta["aspect_orientation"] in ("portrait", "landscape")
    assert 115 <= meta["dpi_equiv"] <= 300

    with Image.open(clean_out) as im:
        w, h = im.size
        assert (w, h) == (meta["width"], meta["height"])
        # Verify canvas is not blank or black
        arr = np.asarray(im, dtype=np.float32)
        assert 100.0 < float(arr.mean()) < 252.0
        assert float(arr.std()) > 5.0

    # Pack into tar shard and verify schema
    bek_dir = tmp_root / "bekerns"
    bek_dir.mkdir(parents=True, exist_ok=True)
    bpaths = []
    for i, s in enumerate([s1, s2, s3]):
        bp = bek_dir / f"rhw2_000000_s{i:02d}.txt"
        bp.write_text(s.bekern_text + "\n", encoding="utf-8")
        bpaths.append(str(bp))

    row = {
        "image": str(clean_out),
        "bekerns": bpaths,
        "domain": "real_hw_stitched",
        "source": "real_hw_stitched_v2",
        "bekern_version": "v2a",
        "bekern_canon": True,
        "layer_mask": 14,
        "license": "PDM 1.0",
        "variation": "clean_scan",
        "width": meta["width"],
        "height": meta["height"],
        "n_systems": 3,
        "n_tokens": 27,
        "aspect_orientation": meta["aspect_orientation"],
        "dpi_equiv": meta["dpi_equiv"],
        "group": "abc123",
        "slug": "rhw2_000000",
        "constituent_strips": [{"strip_id": s.strip_id} for s in (s1, s2, s3)],
    }
    shards, loc_m, col_m = mod.pack_tar_shards([row], tmp_root, shard_size=10)
    assert len(shards) == 1
    assert shards[0].is_file()
    with tarfile.open(shards[0], "r") as tf:
        names = set(tf.getnames())
        assert "pages/rhw2_000000_clean.jpg" in names
        assert "bekerns/rhw2_000000_s00.txt" in names
        assert "bekerns/rhw2_000000_s02.txt" in names

    rec = json.loads(col_m.read_text(encoding="utf-8").splitlines()[0])
    assert rec["domain"] == "real_hw_stitched"
    assert rec["layer_mask"] == 14
    assert rec["image"].startswith("/content/data/real_hw_stitched_v2/pages/")
    assert len(rec["constituent_strips"]) == 3

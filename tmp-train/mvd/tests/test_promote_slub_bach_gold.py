"""Unit tests for SLUB Bach GOLD promoter and modelfree_slicer v2.5 even_pair_regroup."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

MVD_DIR = Path(__file__).resolve().parents[1]
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import modelfree_slicer as mfs  # noqa: E402
import promote_slub_bach_gold as psb  # noqa: E402


def _make_fake_staff(y_top: int, y_bot: int) -> dict:
    return {"y_top": y_top, "y_bot": y_bot, "x_left": 50, "x_right": 950}


def _make_fake_crop(staves: list[dict]) -> dict:
    return {
        "y_top": staves[0]["y_top"] - 5,
        "y_bot": staves[-1]["y_bot"] + 5,
        "x_left": 50,
        "x_right": 950,
        "staves": staves,
    }


def test_even_pair_regroup_accepts_even_aligned_2staff():
    # Pattern: [2, 1, 1, 2, 2, 2] -> 10 staves, all existing 2-staff systems at even offsets 0, 4, 6, 8
    staves = [_make_fake_staff(50 + i * 70, 80 + i * 70) for i in range(10)]
    crops = [
        _make_fake_crop(staves[0:2]),
        _make_fake_crop(staves[2:3]),
        _make_fake_crop(staves[3:4]),
        _make_fake_crop(staves[4:6]),
        _make_fake_crop(staves[6:8]),
        _make_fake_crop(staves[8:10]),
    ]
    vis = {
        "all_systems_uniform": False,
        "visual_n_staves": 2,
        "visual_n_systems": len(crops),
        "system_crops": crops,
        "system_staff_counts": [2, 1, 1, 2, 2, 2],
        "med_staff_h": 30.0,
        "deskewed": np.full((900, 1000), 255, dtype=np.uint8),
    }
    out, tag = mfs.recover_majority_systems(vis, target_staves=2)
    assert tag == "even_pair_regroup"
    assert out["all_systems_uniform"] is True
    assert out["visual_n_staves"] == 2
    assert out["visual_n_systems"] == 5
    assert out["system_staff_counts"] == [2, 2, 2, 2, 2]


def test_even_pair_regroup_refuses_odd_offset_shift():
    # Pattern: [1, 2, 2, 1] -> total 6 staves, but 2-staff systems start at odd offsets 1, 3 -> MUST refuse!
    staves = [_make_fake_staff(50 + i * 70, 80 + i * 70) for i in range(6)]
    crops = [
        _make_fake_crop(staves[0:1]),
        _make_fake_crop(staves[1:3]),
        _make_fake_crop(staves[3:5]),
        _make_fake_crop(staves[5:6]),
    ]
    vis = {
        "all_systems_uniform": False,
        "visual_n_staves": 2,
        "visual_n_systems": len(crops),
        "system_crops": crops,
        "system_staff_counts": [1, 2, 2, 1],
        "med_staff_h": 30.0,
        "deskewed": np.full((700, 1000), 255, dtype=np.uint8),
    }
    out, tag = mfs.recover_majority_systems(vis, target_staves=2)
    assert tag == ""
    assert out["all_systems_uniform"] is False


def test_crop_slub_footer():
    arr = np.full((1000, 800), 220, dtype=np.uint8)
    arr[945:950, :] = 30  # dark separator
    arr[950:1000, :] = 160  # uniform grey SLUB footer
    im = Image.fromarray(arr, mode="L").convert("RGB")
    cropped = psb.crop_slub_footer(im)
    assert 940 <= cropped.height <= 952
    assert cropped.width == 800


def test_convert_staff1_to_soprano_c1(tmp_path: Path):
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<score-partwise><part id='P1'><measure number='1'>"
        "<attributes>"
        "<clef number='1'><sign>G</sign><line>2</line></clef>"
        "<clef number='2'><sign>F</sign><line>4</line></clef>"
        "</attributes>"
        "<note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>"
        "</measure></part></score-partwise>"
    )
    src = tmp_path / "in.musicxml"
    dst = tmp_path / "out_c1.musicxml"
    src.write_text(xml, encoding="utf-8")
    psb.convert_staff1_to_soprano_c1(src, dst)
    root = ET.parse(dst).getroot()
    clefs = {c.attrib["number"]: (c.find("sign").text, c.find("line").text) for c in root.iter("clef")}
    assert clefs["1"] == ("C", "1")
    assert clefs["2"] == ("F", "4")
    # Sounding pitch preserved identically
    assert root.find(".//pitch/step").text == "G"
    assert root.find(".//pitch/octave").text == "4"


def test_verify_and_promote_oov_and_64tok_guards(tmp_path: Path):
    vocab_p = tmp_path / "vocab.json"
    vocab_p.write_text(
        json.dumps({"vocab": ["clef-C-1", "key+0", "time-4-4", "voice-1", "quarter", "C", "4", "bar"]}),
        encoding="utf-8",
    )
    eval_dir = tmp_path / "eval_gt"
    eval_dir.mkdir()
    # Create an eval GT with 70 tokens
    leak_seq = ["quarter", "C", "4", "bar"] * 18
    (eval_dir / "eval_piece.txt").write_text(" ".join(leak_seq), encoding="utf-8")

    img = tmp_path / "page.jpg"
    Image.new("RGB", (100, 120), color=(240, 235, 220)).save(img)

    # 1. Clean entry
    b_clean = tmp_path / "clean_s0.txt"
    b_clean.write_text("clef-C-1 key+0 time-4-4 voice-1 quarter C 4 bar", encoding="utf-8")
    # 2. OOV entry
    b_oov = tmp_path / "oov_s0.txt"
    b_oov.write_text("clef-C-1 UNKNOWN_TOK bar", encoding="utf-8")
    # 3. 64-tok eval overlap entry
    b_leak = tmp_path / "leak_s0.txt"
    b_leak.write_text(" ".join(leak_seq), encoding="utf-8")

    gold_m = tmp_path / "gold.jsonl"
    gold_m.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {"image": str(img), "bekerns": [str(b_clean)], "page_stem": "p_clean", "work_id": "w1", "title": "Bach WTC BWV 887", "width": 100, "height": 120},
                {"image": str(img), "bekerns": [str(b_oov)], "page_stem": "p_oov", "work_id": "w2", "title": "Bach WTC BWV 888", "width": 100, "height": 120},
                {"image": str(img), "bekerns": [str(b_leak)], "page_stem": "p_leak", "work_id": "w3", "title": "Bach WTC BWV 889", "width": 100, "height": 120},
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    target_m = tmp_path / "commercial_clean.jsonl"
    res1 = psb.verify_and_promote_gold_manifest(
        gold_m, target_m, vocab_path=vocab_p, eval_gt_dirs=[eval_dir]
    )
    assert res1["verified_count"] == 1
    assert res1["rejected_count"] == 2
    assert res1["added_to_manifest"] == 1
    reasons = {r["page_stem"]: r["reason"] for r in res1["rejected"]}
    assert reasons["p_oov"].startswith("oov:")
    assert reasons["p_leak"] == "eval_64tok_gt_overlap"

    # Re-running is idempotent (0 duplicates added)
    res2 = psb.verify_and_promote_gold_manifest(
        gold_m, target_m, vocab_path=vocab_p, eval_gt_dirs=[eval_dir]
    )
    assert res2["added_to_manifest"] == 0
    assert res2["skipped_duplicate"] == 1

#!/usr/bin/env python3
"""Unit tests for `clean_manifest_v6_r1.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import audit_hw_variance as ahv
import clean_manifest_v6_r1 as cleaner


def test_sanitize_clean_filename_hex_hashes() -> None:
    # Single hex _d<digit>
    s1 = cleaner.sanitize_clean_filename("i32hw_00043_d7251cdf89ac.png")
    assert s1 == "i32hw_00043_h7251cdf89ac.png"
    assert not ahv._PRE_DEGRADED_RE.search(s1)
    assert not ahv._DOUBLE_DEG_NAME_RE.search(s1)

    # Double hex _d<digit> (triggered double_degraded)
    s2 = cleaner.sanitize_clean_filename("v32_pdmx_d5ba3f0c4f849c99_p001_d5f18a3216af_rgb.png")
    assert s2 == "v32_pdmx_h5ba3f0c4f849c99_p001_h5f18a3216af_rgb.png"
    assert not ahv._PRE_DEGRADED_RE.search(s2)
    assert not ahv._DOUBLE_DEG_NAME_RE.search(s2)


def test_refuses_overwrite(tmp_path: Path) -> None:
    p = tmp_path / "m.jsonl"
    p.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        cleaner.clean_manifest(p, p, tmp_path / "alias")


def test_clean_manifest_end_to_end(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    f_ok = img_dir / "clean_ok.png"
    f_hex1 = img_dir / "v32_pdmx_0f1d24a41b743840_p001_d4d6719f7bb4_rgb.png"
    f_hex2 = img_dir / "v32_pdmx_d5ba3f0c4f849c99_p001_d5f18a3216af_rgb.png"
    f_lit_photo = img_dir / "mislabeled_photo.jpg"
    for f in (f_ok, f_hex1, f_hex2, f_lit_photo):
        f.write_bytes(b"pngdata")

    rows = [
        # 0: clean ok
        {"image": str(f_ok), "capture": "clean", "width": 1600, "height": 2200, "min_staff_space_px": 14.0, "bekerns": ["<staff-def> clef-G-2 quarter C 4 bar"]},
        # 1: clean with 1 hex _d<digit> -> aliased
        {"image": str(f_hex1), "capture": "clean", "width": 1600, "height": 2200, "min_staff_space_px": 14.0, "bekerns": ["<staff-def> clef-G-2 quarter C 4 bar"]},
        # 2: clean with 2 hex _d<digit> (double_degraded false positive) -> aliased
        {"image": str(f_hex2), "capture": "clean", "width": 1600, "height": 2200, "min_staff_space_px": 14.0, "bekerns": ["<staff-def> clef-G-2 quarter C 4 bar"]},
        # 3: clean with literal 'photo' -> dropped
        {"image": str(f_lit_photo), "capture": "clean", "width": 1600, "height": 2200, "min_staff_space_px": 14.0, "bekerns": ["<staff-def> clef-G-2 quarter C 4 bar"]},
        # 4: nh_slash_pitched_leak -> dropped
        {"image": str(f_ok), "capture": "photo", "width": 1600, "height": 2200, "min_staff_space_px": 14.0, "bekerns": ["voice-1 quarter E 4 nh-slash bar"]},
        # 5: canonical unpitched nh-slash -> kept
        {"image": str(f_lit_photo), "capture": "photo", "width": 1600, "height": 2200, "min_staff_space_px": 14.0, "bekerns": ["voice-1 unpitched quarter B 4 nh-slash bar"]},
        # 6: sp@1024 < 4.5 (13.73 * 1024 / 3145 = 4.47) -> dropped
        {"image": str(f_ok), "capture": "clean", "width": 2126, "height": 3145, "min_staff_space_px": 13.73, "bekerns": ["<staff-def> clef-G-2 quarter C 4 bar"]},
    ]

    in_m = tmp_path / "in.jsonl"
    out_m = tmp_path / "out.jsonl"
    alias_dir = tmp_path / "alias"
    in_m.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    stats = cleaner.clean_manifest(in_m, out_m, alias_dir)
    assert stats["total_in"] == 7
    assert stats["total_out"] == 4
    assert stats["aliased_clean_hex_false_positive"] == 2
    assert stats["resolved_double_degraded_hex_false_positive"] == 1
    assert stats["dropped_clean_literal_pre_degraded"] == 1
    assert stats["dropped_nh_slash_pitched_leak"] == 1
    assert stats["dropped_sp1024_below_floor"] == 1

    out_rows = [json.loads(l) for l in out_m.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(out_rows) == 4
    # Aliased files exist and pass regex checks
    for r in out_rows[1:3]:
        p = Path(r["image"])
        assert p.exists()
        assert not ahv._PRE_DEGRADED_RE.search(p.name)
        assert not ahv._DOUBLE_DEG_NAME_RE.search(p.name)
        assert r["orig_pre_alias_image"] in (str(f_hex1), str(f_hex2))

    # Idempotent re-run succeeds
    stats2 = cleaner.clean_manifest(in_m, out_m, alias_dir)
    assert stats2 == stats


def test_degenerate_multirest_eq1_filtered(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    f_ok = img_dir / "clean_ok.png"
    f_ok.write_bytes(b"pngdata")

    rows = [
        # 0: degenerate <multirest> 1 -> dropped
        {
            "image": str(f_ok),
            "capture": "clean",
            "width": 1600,
            "height": 2200,
            "min_staff_space_px": 14.0,
            "bekerns": ["<staff-def> clef-G-2 <multirest> 1 bar"],
        },
        # 1: degenerate <multirest> 1 at end of string -> dropped
        {
            "image": str(f_ok),
            "capture": "clean",
            "width": 1600,
            "height": 2200,
            "min_staff_space_px": 14.0,
            "bekerns": ["<staff-def> clef-G-2 <multirest> 1"],
        },
        # 2: valid <multirest> 10 -> kept
        {
            "image": str(f_ok),
            "capture": "clean",
            "width": 1600,
            "height": 2200,
            "min_staff_space_px": 14.0,
            "bekerns": ["<staff-def> clef-G-2 <multirest> 10 bar"],
        },
        # 3: valid <multirest> 2 -> kept
        {
            "image": str(f_ok),
            "capture": "clean",
            "width": 1600,
            "height": 2200,
            "min_staff_space_px": 14.0,
            "bekerns": ["<staff-def> clef-G-2 <multirest> 2 bar"],
        },
    ]

    in_m = tmp_path / "in_mr.jsonl"
    out_m = tmp_path / "out_mr.jsonl"
    alias_dir = tmp_path / "alias_mr"
    in_m.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    stats = cleaner.clean_manifest(in_m, out_m, alias_dir)
    assert stats["total_in"] == 4
    assert stats["total_out"] == 2
    assert stats["dropped_degenerate_multirest_eq1"] == 2

    out_rows = [json.loads(l) for l in out_m.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(out_rows) == 2
    assert "<multirest> 10" in out_rows[0]["bekerns"][0]
    assert "<multirest> 2" in out_rows[1]["bekerns"][0]

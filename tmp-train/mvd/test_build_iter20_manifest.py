#!/usr/bin/env python3
"""Unit tests for build_iter20_manifest.py (pure bekern-full + VARIANCE.md v3)."""
from __future__ import annotations

import collections
import json
import pathlib
import sys
import unicodedata

from PIL import Image

MVD_DIR = pathlib.Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import audit_hw_variance as ahv  # noqa: E402
import build_iter20_manifest as b20  # noqa: E402


def _make_img(path: pathlib.Path, size=(1200, 1600), mode="RGB") -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new(mode, size, (255, 255, 255, 255) if mode == "RGBA" else (255, 255, 255))
    im.save(path)
    return path


def _make_bekern(path: pathlib.Path, text: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_rejects_pre_bekern_full_and_quarantine(tmp_path: pathlib.Path) -> None:
    img = _make_img(tmp_path / "p1.jpg")
    bk_ok = _make_bekern(tmp_path / "s00.txt", "<schema:full> clef-G-2 4c\n")
    bk_bad = _make_bekern(tmp_path / "s00_bad.txt", "clef-G-2 4c\n")
    bk_leak = _make_bekern(tmp_path / "s01_leak.txt", "<schema:full> clef-G-2 4d\n")

    bl = b20.load_blocklists(None, None)
    bl["stems"].add("bad_stem_1")
    stats = collections.Counter()

    # lm=14 rejected
    r_lm14 = {"image": str(img), "bekerns": [str(bk_ok)], "domain": "printed", "layer_mask": 14, "bekern_version": "full"}
    assert b20.canonicalize_row(r_lm14, "t", bl, tmp_path / "nfc", tmp_path / "cl", stats) is None

    # missing <schema:full> rejected
    r_pre = {"image": str(img), "bekerns": [str(bk_bad)], "domain": "printed", "layer_mask": 15, "bekern_version": "full"}
    assert b20.canonicalize_row(r_pre, "t", bl, tmp_path / "nfc", tmp_path / "cl", stats) is None

    # Leading <schema:full> on s01 is cleanly stripped to a sanitized copy; mid-text leak is rejected
    r_strip = {"image": str(img), "bekerns": [str(bk_ok), str(bk_leak)], "domain": "printed", "layer_mask": 15, "bekern_version": "full"}
    c_strip = b20.canonicalize_row(r_strip, "t", bl, tmp_path / "nfc", tmp_path / "cl", stats)
    assert c_strip is not None
    assert "<schema:full>" not in pathlib.Path(c_strip["bekerns"][1]).read_text(encoding="utf-8")

    bk_mid_leak = _make_bekern(tmp_path / "s01_mid_leak.txt", "clef-G-2 <schema:full> 4d\n")
    r_leak = {"image": str(img), "bekerns": [str(bk_ok), str(bk_mid_leak)], "domain": "printed", "layer_mask": 15, "bekern_version": "full"}
    assert b20.canonicalize_row(r_leak, "t", bl, tmp_path / "nfc", tmp_path / "cl", stats) is None

    # Regression test: verified bekern-full pseudo-label with stray <schema:v2a> must NOT produce double-schema
    bk_v2a = _make_bekern(tmp_path / "s00_v2a.txt", "<schema:v2a> clef-G-2 4c\n")
    r_pseudo = {
        "image": str(img),
        "bekerns": [str(bk_v2a)],
        "domain": "real_hw_pseudo",
        "layer_mask": 15,
        "bekern_version": "full",
    }
    c_pseudo = b20.canonicalize_row(r_pseudo, "wave6", bl, tmp_path / "nfc", tmp_path / "cl", stats)
    assert c_pseudo is not None
    out_s0 = pathlib.Path(c_pseudo["bekerns"][0]).read_text(encoding="utf-8")
    assert out_s0.startswith("<schema:full> ")
    assert "<schema:v2a>" not in out_s0
    assert "<schema:v1>" not in out_s0

    # Quarantined licenses / sources rejected
    for bad_row in (
        {"image": str(img), "bekerns": [str(bk_ok)], "domain": "printed", "layer_mask": 15, "bekern_version": "full", "source_id": "DoReMi_v1"},
        {"image": str(img), "bekerns": [str(bk_ok)], "domain": "printed", "layer_mask": 15, "bekern_version": "full", "license": "CC-BY-3.0"},
        {"image": str(img), "bekerns": [str(bk_ok)], "domain": "printed", "layer_mask": 15, "bekern_version": "full", "source_id": "openewld_01"},
        {"image": str(img), "bekerns": [str(bk_ok)], "domain": "printed", "layer_mask": 15, "bekern_version": "full", "source_id": "debussy_gallica"},
    ):
        assert b20.canonicalize_row(bad_row, "t", bl, tmp_path / "nfc", tmp_path / "cl", stats) is None

    # Blocked stem rejected
    bad_img = _make_img(tmp_path / "bad_stem_1.jpg")
    r_blk = {"image": str(bad_img), "bekerns": [str(bk_ok)], "domain": "printed", "layer_mask": 15, "bekern_version": "full"}
    assert b20.canonicalize_row(r_blk, "t", bl, tmp_path / "nfc", tmp_path / "cl", stats) is None


def test_nfc_normalization_and_2480_clamp_and_v3_schema(tmp_path: pathlib.Path) -> None:
    # Oversized RGBA image (width=2550 > 2480)
    img = _make_img(tmp_path / "wide_page.png", size=(2550, 3300), mode="RGBA")
    # NFD decomposed e + combining acute accent
    nfd_text = "<schema:full> clef-G-2 <sys_lyr> " + unicodedata.normalize("NFD", "café naïve") + " </sys_lyr> 4c\n"
    assert nfd_text != unicodedata.normalize("NFC", nfd_text)
    bk = _make_bekern(tmp_path / "s00_nfd.txt", nfd_text)

    bl = b20.load_blocklists(None, None)
    stats = collections.Counter()
    raw = {
        "image": str(img),
        "bekerns": [str(bk)],
        "domain": "legacy_printed",
        "source": "pdmx_quota_renders",
        "layer_mask": 15,
        "bekern_version": "full",
    }
    crow = b20.canonicalize_row(raw, "iter19_lm15", bl, tmp_path / "nfc", tmp_path / "cl", stats)
    assert crow is not None
    assert crow["domain"] == "printed"
    assert crow["_needs_clamp"] is True
    # Run balance_and_assemble to execute deferred clamp
    final_rows, _ = b20.balance_and_assemble([crow], work_dir=tmp_path / "work", apply_photo_degrade=False)
    assert len(final_rows) == 1
    out_row = final_rows[0]
    assert out_row["width"] <= 2480
    assert out_row["capture"] == "clean"
    # Verify NFC copy written and normalized
    out_txt = pathlib.Path(out_row["bekerns"][0]).read_text(encoding="utf-8")
    assert out_txt == unicodedata.normalize("NFC", out_txt)
    # Verify 14-field v3 schema passes audit_hw_variance validator
    assert ahv.validate_v3_row_schema(out_row) == []


def test_balance_and_assemble_hits_quotas(tmp_path: pathlib.Path) -> None:
    # Build 60 printed rows (38 photo, 22 clean; 5 with <harm> = 8.3%) + 4 NC rows (2 clean, 2 photo)
    bl = b20.load_blocklists(None, None)
    stats = collections.Counter()
    rows = []
    for i in range(60):
        is_photo = i < 38
        name = f"pr_{i:03d}_photo.jpg" if is_photo else f"pr_{i:03d}.jpg"
        img = _make_img(tmp_path / "pr" / name, size=(1600, 2200))
        harm = " <harm> C7 </harm>" if i < 5 else ""
        bk = _make_bekern(tmp_path / "bk" / f"pr_{i:03d}_s00.txt", f"<schema:full> clef-G-2{harm} 4c\n")
        raw = {
            "image": str(img),
            "bekerns": [str(bk)],
            "domain": "printed",
            "source_id": f"src_{i % 10}",
            "license": "CC0-1.0",
            "layer_mask": 15,
            "bekern_version": "full",
            "era": "19c",
            "group": f"grp_{i}",
        }
        crow = b20.canonicalize_row(raw, "phase1_printed_10k", bl, tmp_path / "nfc", tmp_path / "cl", stats)
        assert crow is not None
        rows.append(crow)

    for i in range(4):
        is_photo = i < 2
        name = f"nc_{i:03d}_photo.jpg" if is_photo else f"nc_{i:03d}.jpg"
        img = _make_img(tmp_path / "nc" / name, size=(1600, 2200))
        raw = {
            "image": str(img),
            "bekerns": [],
            "domain": "neg_control",
            "source_id": "neg_controls_v3",
            "license": "CC0-1.0",
            "layer_mask": 15,
            "group": f"nc_{i}",
        }
        crow = b20.canonicalize_row(raw, "neg_controls_v3", bl, tmp_path / "nfc", tmp_path / "cl", stats)
        assert crow is not None
        rows.append(crow)

    final_rows, summary = b20.balance_and_assemble(
        rows,
        work_dir=tmp_path / "work",
        seed=42,
        target_nc_rate=0.03,
        apply_photo_degrade=False,
    )
    assert summary["by_domain"]["printed"] == 60
    assert summary["by_domain"]["neg_control"] == 2  # ~3.2% inside [2.0%, 3.5%]
    assert 0.06 <= summary["printed_harm_rate"] <= 0.10

    mpath = tmp_path / "iter20_test.jsonl"
    mpath.write_text("\n".join(json.dumps(r) for r in final_rows) + "\n", encoding="utf-8")
    rep = ahv.audit_rows(
        final_rows,
        require_v3_schema=True,
        require_bekern_full=True,
        check_pixels=True,
        canon_sample_n=20,
    )
    assert rep["p0_pass"], f"Unexpected P0 blockers: {rep['p0_blockers']}"

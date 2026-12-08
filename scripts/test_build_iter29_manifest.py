#!/usr/bin/env python3
"""Lightweight single-core CPU unit tests for scripts/build_iter29_manifest.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_iter29_manifest as b29  # noqa: E402


def _make_bk(p: Path, body: str) -> Path:
    p.write_text(body, encoding="utf-8")
    return p


def _make_img(p: Path) -> Path:
    p.write_bytes(b"\xff\xd8\xff\xd9")
    return p


def test_scrub_percussion_inst_change_only_on_perc_staff() -> None:
    # Multi-staff system: staff 0 is pitched treble (KEEP <inst-change>), staff 1 is clef-perc (SCRUB <inst-change>)
    txt = (
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 "
        "<staff-def> clef-perc time-4-4 "
        "voice-1 <inst-change> quarter C 4 "
        "<staff> voice-1 <inst-change> quarter D 4 bar\n"
    )
    cleaned, n_rem = b29.scrub_percussion_inst_change_text(txt)
    assert n_rem == 1
    assert cleaned.count("<inst-change>") == 1
    assert "voice-1 <inst-change> quarter C 4" in cleaned
    assert "<staff> voice-1 quarter D 4 bar" in cleaned

    # Purely pitched system: untouched
    pitched = "<schema:full> <part> <staff-def> clef-G-2 voice-1 <inst-change> quarter C 4 bar\n"
    c2, n2 = b29.scrub_percussion_inst_change_text(pitched)
    assert n2 == 0 and c2 == pitched


def test_iter29_pinned_tail_restore_mask_expressive_ce_and_certified_replacement(tmp_path: Path) -> None:
    bk_clean = _make_bk(
        tmp_path / "clean_s00.txt",
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 bar\n",
    )
    bk_perc_ic = _make_bk(
        tmp_path / "perc_ic_s00.txt",
        "<schema:full> <part> <staff-def> clef-perc time-4-4 voice-1 <inst-change> quarter C 4 bar\n",
    )
    bk_nifc_no_expr = _make_bk(
        tmp_path / "nifc_s00.txt",
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 bar\n",
    )
    bk_sym_with_expr = _make_bk(
        tmp_path / "sym_s00.txt",
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 dyn-p wedge-cresc voice-1 slur-start quarter C 4 slur-stop bar\n",
    )

    # Base iter27: 1 unpinned legacy hw_sim (MUST be replaced), 1 pinned rare-tail jazz_slash (MUST be kept!),
    # 1 printed perc row with <inst-change> (MUST be scrubbed!)
    im_old = _make_img(tmp_path / "exp_d14_0_photo.jpg")
    im_tail = _make_img(tmp_path / "tail_jazz_photo.jpg")
    im_perc = _make_img(tmp_path / "font10x_perc_photo.jpg")
    base_rows = [
        {"image": str(im_old), "bekerns": [str(bk_clean)], "domain": "hw_sim", "generator": "hw-score-sim@v0.10.17+5e9be3a8", "era": "19c", "capture": "photo", "license": "CC0-1.0", "source": "exp_d14"},
        {"image": str(im_tail), "bekerns": [str(bk_clean)], "domain": "hw_sim", "generator": "hw-score-sim@0.10.19", "era": "20c_21c", "capture": "photo", "license": "CC0-1.0", "source": "hwsim_v01019_5k_jazz_slash"},
        {"image": str(im_perc), "bekerns": [str(bk_perc_ic)], "domain": "printed", "era": "20c_21c", "capture": "photo", "license": "CC0-1.0", "source": "font10x"},
    ]
    base_p = tmp_path / "base.jsonl"
    base_p.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")

    # NIFC real_hw_gold (no wedges/slurs -> mask_expressive_ce=True) + Symbolic (has wedges/slurs -> NOT masked)
    im_nifc = _make_img(tmp_path / "nifc_pl_wtm_p01_photo.jpg")
    im_sym = _make_img(tmp_path / "sym_c010_photo.jpg")
    gold_p = tmp_path / "gold.jsonl"
    gold_p.write_text(
        "\n".join([
            json.dumps({"image": str(im_nifc), "bekerns": [str(bk_nifc_no_expr)], "domain": "real_hw_gold", "era": "19c", "capture": "photo", "license": "CC-BY-4.0", "source_id": "nifc:1"}),
            json.dumps({"image": str(im_sym), "bekerns": [str(bk_sym_with_expr)], "domain": "real_hw_gold", "era": "20c_21c", "capture": "photo", "license": "PDM-1.0", "source_id": "sym:1"}),
        ]) + "\n",
        encoding="utf-8",
    )

    # Certified EXP-D25 wave (triggers 100% unpinned legacy hw_sim replacement)
    d25_dir = tmp_path / "exp_d25_unpacked"
    d25_dir.mkdir(exist_ok=True)
    d25_rows = []
    for i, era in enumerate(["19c", "19c", "20c_21c"]):
        im = _make_img(d25_dir / f"d25_{i}_photo.jpg")
        d25_rows.append({"image": str(im), "bekerns": [str(bk_clean)], "domain": "hw_sim", "generator": "hw-score-sim@v4+a66d471b", "era": era, "capture": "photo", "license": "CC0-1.0"})
    d25_p = tmp_path / "exp_d25.jsonl"
    d25_p.write_text("\n".join(json.dumps(r) for r in d25_rows) + "\n", encoding="utf-8")

    rows, summary = b29.build_iter29_manifest(
        base_manifest=base_p,
        wave_specs=[
            ("gold", gold_p, "real_hw_gold", None, False),
            ("exp_d25", d25_p, "hw_sim", None, True),
        ],
        scrub_dir=tmp_path / "scrubbed",
        validate_gt=True,
    )
    st = summary["stats"]
    assert st["legacy_hwsim_replaced_by_certified"] == 1
    assert st["pinned_rare_tail_restored"] == 1
    assert st["perc_inst_change_scrubbed_pages"] == 1
    assert st["perc_inst_change_scrubbed_tokens"] == 1
    assert st["mask_expressive_ce_stamped"] == 1
    assert summary["rare_notation"]["counts"]["max_inst_change_per_perc_page"] == 0
    assert summary["rare_notation"]["gates"]["zero_inst_change_on_perc"] is True

    nifc_r = [r for r in rows if r.get("source_id") == "nifc:1"][0]
    sym_r = [r for r in rows if r.get("source_id") == "sym:1"][0]
    assert nifc_r.get("mask_expressive_ce") is True
    assert not sym_r.get("mask_expressive_ce")


def test_c35c_should_mask_expressive_ce_recognizes_hairpin(tmp_path: Path) -> None:
    """C3.5(c): NIFC/Polona rows containing hairpin-* tokens must NOT be masked."""
    bk_hairpin = _make_bk(
        tmp_path / "nifc_hairpin.txt",
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 hairpin-cresc-start voice-1 quarter C 4 bar\n",
    )
    bk_plain = _make_bk(
        tmp_path / "nifc_plain.txt",
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 bar\n",
    )
    row = {"domain": "real_hw_gold", "image": "D:/tmp/nifc/chopin_p01.jpg", "source_id": "nifc:42"}
    assert b29.should_mask_expressive_ce(row, [str(bk_hairpin)]) is False
    assert b29.should_mask_expressive_ce(row, [str(bk_plain)]) is True


def test_c35c_compute_rare_notation_gates_counts_v4wave03_cutaway_from_image_source(tmp_path: Path) -> None:
    """C3.5(c): compute_rare_notation_gates must detect cutaway from image/source/source_id."""
    bk_plain = _make_bk(
        tmp_path / "plain.txt",
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 bar\n",
    )
    rows = [
        {"image": "D:/tmp/v4wave03_cutaway/score_01.jpg", "bekerns": [str(bk_plain)], "domain": "printed"},
        {"image": "D:/tmp/other/score_02.jpg", "source": "v4wave03_cutaway", "bekerns": [str(bk_plain)], "domain": "printed"},
        {"image": "D:/tmp/other/score_03.jpg", "source_id": "cutaway_lily_03", "bekerns": [str(bk_plain)], "domain": "printed"},
        {"image": "D:/tmp/other/score_04.jpg", "bekerns": [str(bk_plain)], "domain": "printed"},
    ]
    res = b29.compute_rare_notation_gates(rows)
    assert res["counts"]["cutaway_pages"] == 3

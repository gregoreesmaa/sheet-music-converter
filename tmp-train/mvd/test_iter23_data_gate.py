"""Unit tests for the FixWave-D hardened `bekern-full` & `iter23` data gate.

Proves BOTH `build_iter20_manifest.py` AND `audit_hw_variance.py --require-bekern-full`
reject:
  1. Fake `<schema:full>` (`part=0, sd=0` / missing `<staff-def>` in header)
  2. Double-schema (`<schema:full> <schema:v2a> ...`, `<schema:v1>`, `<schema:v2a>`)
  3. Multi-clef (`>= 2` `clef-*` in header) with zero `<staff>` delimiters in body
And tests:
  4. Genuine 1-staff and multi-staff `<schema:full> <part> <staff-def>` rows PASS both
  5. `--require-v01019-hwsim` rejects pre-`0.10.19` `hw_sim` and accepts `hw-score-sim@0.10.19`
  6. `--cap-hwsim-12-staff` keeps 100% of 3/4/5+ staff `hw_sim` while capping 1/2 staves
  7. Category-stratified `neg_control` preserves 100% of `program_notes_hard_200` (0 eviction)
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

from PIL import Image
import pytest

MVD_DIR = pathlib.Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import audit_hw_variance as ahv  # type: ignore
import build_iter20_manifest as bim  # type: ignore


def _make_img(path: pathlib.Path, size=(1200, 1600)) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (255, 255, 255)).save(path, format="JPEG", quality=85)
    return str(path).replace("\\", "/")


def _write_bk(path: pathlib.Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return str(path).replace("\\", "/")


def _write_manifest(path: pathlib.Path, rows: list[dict]) -> pathlib.Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _make_valid_row(img: str, bekerns: list[str], *, domain: str = "real_hw_pseudo", generator: str = "uni_omr_v2") -> dict:
    return {
        "image": img,
        "bekerns": bekerns,
        "layer_mask": 15,
        "bekern_version": "full",
        "domain": domain,
        "license": "CC0-1.0",
        "source_id": "test_src",
        "xml_ref": None,
        "generator": generator,
        "capture": "photo" if img.endswith("_photo.jpg") else "clean",
        "era": "20c_21c",
        "style": "hw_modern_pen",
        "purpose": "study",
        "tier": "T1_solo",
        "orientation": "portrait",
        "width": 1200,
        "height": 1600,
    }


@pytest.mark.parametrize(
    "name,text,expected_builder_err,expected_audit_substr",
    [
        (
            "fake_schema_full_no_staff_def",
            "<schema:full> clef-G-2 key-0 time-4/4 voice-1 4c 4d 4e 4f =\n",
            "missing_staff_def_in_header",
            "missing_staff_def_in_header",
        ),
        (
            "double_schema_v2a",
            "<schema:full> <schema:v2a> <part> <staff-def> clef-G-2 key-0 time-4/4 voice-1 4c =\n",
            "legacy_schema_token",
            "legacy_schema_token",
        ),
        (
            "legacy_v2a_only",
            "<schema:v2a> clef-G-2 key-0 time-4/4 4c =\n",
            "legacy_schema_token",
            "missing_schema_full_on_s0",
        ),
        (
            "legacy_v1_inside_full",
            "<schema:full> <part> <staff-def> clef-G-2 <schema:v1> voice-1 4c =\n",
            "legacy_schema_token",
            "legacy_schema_token",
        ),
        (
            "duplicate_schema_full",
            "<schema:full> <schema:full> <part> <staff-def> clef-G-2 voice-1 4c =\n",
            "duplicate_schema_full_on_s00",
            "duplicate_schema_full",
        ),
        (
            "multi_clef_zero_staff_delim",
            "<schema:full> <part> <staff-def> clef-G-2 key-0 time-4/4 <staff-def> clef-F-4 key-0 time-4/4 voice-1 4c 4d 4e 4f =\n",
            "multi_clef_missing_staff_delim",
            "multi_clef_missing_staff_delim",
        ),
    ],
)
def test_strict_bekern_full_rejects_bad_rows(
    tmp_path: pathlib.Path,
    name: str,
    text: str,
    expected_builder_err: str,
    expected_audit_substr: str,
) -> None:
    bk = _write_bk(tmp_path / f"{name}_s00.txt", text)
    nfc_dir = tmp_path / "nfc"
    out_paths, _has_harm, _s0, err = bim.check_and_nfc_bekerns([bk], nfc_dir)
    assert out_paths is None
    assert err == expected_builder_err

    # Also verify audit_hw_variance.validate_strict_bekern_full_system & audit_rows
    audit_errs = ahv.validate_strict_bekern_full_system(text, [text])
    assert audit_errs and any(expected_audit_substr in e for e in audit_errs)

    img = _make_img(tmp_path / f"{name}_photo.jpg")
    rep = ahv.audit_rows([_make_valid_row(img, [bk])], require_v3_schema=True, require_bekern_full=True)
    p0_codes = {b["code"] for b in rep["p0_blockers"]}
    assert "require_bekern_full_violation" in p0_codes or "pre_bekern_full_l3_poison" in p0_codes


def test_strict_bekern_full_accepts_genuine_1staff_and_multistaff(tmp_path: pathlib.Path) -> None:
    s1 = "<schema:full> <part> <staff-def> clef-G-2 key-0 time-4/4 voice-1 4c 4d 4e 4f =\n"
    s2 = (
        "<schema:full> <part> <staff-def> clef-G-2 key-0 time-4/4 "
        "<staff-def> clef-F-4 key-0 time-4/4 voice-1 4c 4d = <staff> voice-1 4C 4D =\n"
    )
    nfc_dir = tmp_path / "nfc"
    for idx, txt in enumerate((s1, s2)):
        bk = _write_bk(tmp_path / f"ok_{idx}_s00.txt", txt)
        out_paths, _has_harm, _s0, err = bim.check_and_nfc_bekerns([bk], nfc_dir)
        assert err is None and out_paths is not None and len(out_paths) == 1
        assert ahv.validate_strict_bekern_full_system(txt, [txt]) == []


def test_require_v01019_hwsim_and_cap_12_staff(tmp_path: pathlib.Path) -> None:
    bl = bim.load_blocklists(None, None)
    nfc_dir = tmp_path / "nfc"
    clamp_dir = tmp_path / "clamp"
    stats: collections.Counter = collections.Counter()

    s1_txt = "<schema:full> <part> <staff-def> clef-G-2 key-0 time-4/4 voice-1 4c =\n"
    s2_txt = "<schema:full> <part> <staff-def> clef-G-2 <staff-def> clef-F-4 voice-1 4c = <staff> voice-1 4C =\n"
    s3_txt = "<schema:full> <part> <staff-def> clef-G-2 <staff-def> clef-C-3 <staff-def> clef-F-4 voice-1 4c = <staff> voice-1 4g = <staff> voice-1 4C =\n"
    bk1 = _write_bk(tmp_path / "s1.txt", s1_txt)
    bk2 = _write_bk(tmp_path / "s2.txt", s2_txt)
    bk3 = _write_bk(tmp_path / "s3.txt", s3_txt)

    # Pre-v0.10.19 hw_sim MUST be rejected when require_v01019_hwsim=True
    old_img = _make_img(tmp_path / "old_hwsim_photo.jpg")
    old_row = _make_valid_row(old_img, [bk1], domain="hw_sim", generator="hw-score-sim@0.10.18")
    assert bim.canonicalize_row(old_row, "old", bl, nfc_dir, clamp_dir, stats, require_v01019_hwsim=True) is None
    assert stats["rej:pre_v01019_hwsim:hw-score-sim@0.10.18"] == 1

    # v0.10.19 hw_sim MUST be accepted, and cap_hwsim_12_staff=2 keeps 100% of 3-staff while capping 1/2-staff
    rows = []
    for n_st, bk, count in ((1, bk1, 5), (2, bk2, 5), (3, bk3, 4)):
        for i in range(count):
            img = _make_img(tmp_path / f"hs_{n_st}_{i}_photo.jpg")
            r = _make_valid_row(img, [bk], domain="hw_sim", generator="hw-score-sim@0.10.19")
            r["era"] = "20c_21c" if i % 2 == 0 else "19c"
            crow = bim.canonicalize_row(r, "v01019", bl, nfc_dir, clamp_dir, stats, require_v01019_hwsim=True)
            assert crow is not None
            assert crow["_n_staves"] == n_st
            rows.append(crow)

    final_rows, _summary = bim.balance_and_assemble(
        rows,
        work_dir=tmp_path / "work",
        cap_hwsim_12_staff=2,
        apply_photo_degrade=False,
    )
    # 2 (1-staff) + 2 (2-staff) + 4 (3-staff) = 8 total
    assert len(final_rows) == 8


def test_nc_stratified_zero_program_notes_eviction(tmp_path: pathlib.Path) -> None:
    bl = bim.load_blocklists(None, None)
    nfc_dir = tmp_path / "nfc"
    clamp_dir = tmp_path / "clamp"
    stats: collections.Counter = collections.Counter()

    bk1 = _write_bk(tmp_path / "m_s00.txt", "<schema:full> <part> <staff-def> clef-G-2 voice-1 4c =\n")
    rows = []
    # 1000 music rows -> at 3.4% NC, desired_nc ~= 35
    for i in range(1000):
        img = _make_img(tmp_path / f"mus_{i:04d}_photo.jpg") if i < 630 else _make_img(tmp_path / f"mus_{i:04d}.jpg")
        r = _make_valid_row(img, [bk1], domain="printed", generator="musescore@4.6")
        crow = bim.canonicalize_row(r, "printed_test", bl, nfc_dir, clamp_dir, stats)
        assert crow is not None
        rows.append(crow)

    # 12 priority program_notes_hard_200 rows + 30 regular prose + 30 blank_staves + 30 chord_lyric + 30 confounders
    for i in range(12):
        img = _make_img(tmp_path / f"pn_hard_{i}{'_photo' if i % 2 == 0 else ''}.jpg")
        r = _make_valid_row(img, [], domain="neg_control", generator="program_notes_hard@1.0")
        r["source_id"] = "prose_program_notes"
        rows.append(bim.canonicalize_row(r, "neg_control_program_notes_hard", bl, nfc_dir, clamp_dir, stats))
    for cat, sub, prefix in (
        ("prose_text", "title_page", "prose_reg"),
        ("blank_staves", "blank_staves_printed", "blank"),
        ("hard_confounder", "chord_lyric_sheet", "chord"),
        ("hard_confounder", "notebook_grid", "conf"),
    ):
        for i in range(30):
            img = _make_img(tmp_path / f"{prefix}_{i}{'_photo' if i % 2 == 0 else ''}.jpg")
            r = _make_valid_row(img, [], domain="neg_control", generator="neg_controls_v3@3.0")
            r["neg_category"] = cat
            r["neg_subtype"] = sub
            rows.append(bim.canonicalize_row(r, "neg_controls_v3", bl, nfc_dir, clamp_dir, stats))

    final_rows, _ = bim.balance_and_assemble(
        rows,
        work_dir=tmp_path / "work_nc",
        target_nc_rate=0.034,
        apply_photo_degrade=False,
    )
    nc_kept = [r for r in final_rows if r["domain"] == "neg_control"]
    pn_kept = [r for r in nc_kept if r["source_id"] == "prose_program_notes"]
    # 100% of priority program_notes_hard rows preserved (ZERO eviction!)
    assert len(pn_kept) == 12
    assert 30 <= len(nc_kept) <= 38


def test_nc_graphical_chord_lyric_sheet_zero_eviction(tmp_path: pathlib.Path) -> None:
    """Learn23-06 regression test: graphical fretboard chord_lyric_sheet rows must NEVER be evicted."""
    bl = bim.load_blocklists(None, None)
    nfc_dir = tmp_path / "nfc"
    clamp_dir = tmp_path / "clamp"
    stats: collections.Counter = collections.Counter()

    bk1 = _write_bk(tmp_path / "m_s00.txt", "<schema:full> <part> <staff-def> clef-G-2 voice-1 4c =\n")
    rows = []
    for i in range(1000):
        img = _make_img(tmp_path / f"mus_{i:04d}_photo.jpg") if i < 630 else _make_img(tmp_path / f"mus_{i:04d}.jpg")
        r = _make_valid_row(img, [bk1], domain="printed", generator="musescore@4.6")
        rows.append(bim.canonicalize_row(r, "printed_test", bl, nfc_dir, clamp_dir, stats))

    # 8 graphical chord_lyric_sheet rows + 20 chord_lyric_hard rows + 15 blank_staves + 15 confounders
    for i in range(8):
        img = _make_img(tmp_path / f"cls_gfx_{i}{'_photo' if i % 2 == 0 else ''}.jpg")
        r = _make_valid_row(img, [], domain="neg_control", generator="neg_controls_v3@3.0")
        r["neg_category"] = "hard_confounder"
        r["neg_subtype"] = "chord_lyric_sheet"
        rows.append(bim.canonicalize_row(r, "neg_controls_v3", bl, nfc_dir, clamp_dir, stats))
    for i in range(20):
        img = _make_img(tmp_path / f"cl_hard_{i}{'_photo' if i % 2 == 0 else ''}.jpg")
        r = _make_valid_row(img, [], domain="neg_control", generator="chord_lyric_hard@1.0")
        r["source_id"] = "neg_control_chord_lyric_hard"
        rows.append(bim.canonicalize_row(r, "neg_control_chord_lyric_hard", bl, nfc_dir, clamp_dir, stats))
    for cat, sub, pref in (("blank_staves", "blank_staves_printed", "bl"), ("hard_confounder", "notebook_grid", "cf")):
        for i in range(15):
            img = _make_img(tmp_path / f"{pref}_{i}{'_photo' if i % 2 == 0 else ''}.jpg")
            r = _make_valid_row(img, [], domain="neg_control", generator="neg_controls_v3@3.0")
            r["neg_category"] = cat
            r["neg_subtype"] = sub
            rows.append(bim.canonicalize_row(r, "neg_controls_v3", bl, nfc_dir, clamp_dir, stats))

    final_rows, _ = bim.balance_and_assemble(
        rows,
        work_dir=tmp_path / "work_nc2",
        target_nc_rate=0.034,
        apply_photo_degrade=False,
    )
    nc_kept = [r for r in final_rows if r["domain"] == "neg_control"]
    gfx_kept = [r for r in nc_kept if r.get("neg_subtype") == "chord_lyric_sheet"]
    assert len(gfx_kept) == 8, f"Expected all 8 graphical chord_lyric_sheet rows preserved, got {len(gfx_kept)}"


def test_hwsim_bug_b_quarantine_rejects_d17_to_d24(tmp_path: pathlib.Path) -> None:
    """Bug-B quarantine: reject EXP-D17..D24 commits (461f8b55..73e90bb) while allowing clean pre-461f8b55 and post-R45."""
    bl = bim.load_blocklists(None, None)
    nfc_dir = tmp_path / "nfc"
    clamp_dir = tmp_path / "clamp"
    bk = _write_bk(tmp_path / "s00.txt", "<schema:full> <part> <staff-def> clef-G-2 voice-1 4c. =\n")

    for bad_gen in (
        "hw-score-sim@v4+461f8b55",
        "hw-score-sim@v4+7f25422f",
        "hw-score-sim@v4+9ccd127c",
        "hw-score-sim@v4+286d5328",
        "hw-score-sim@v4+fbe2926a",
        "hw-score-sim@v4+73e90bba",
    ):
        stats: collections.Counter = collections.Counter()
        img = _make_img(tmp_path / f"bad_{bad_gen.split('+')[-1]}.jpg")
        r = _make_valid_row(img, [bk], domain="synth_hw", generator=bad_gen)
        assert bim.canonicalize_row(r, "exp_bad", bl, nfc_dir, clamp_dir, stats, require_v01019_hwsim=True) is None
        assert any(k.startswith("rej:hwsim_bug_b_quarantined:") for k in stats)

    # Also reject by path even if generator tag is generic
    stats_p: collections.Counter = collections.Counter()
    d18_dir = tmp_path / "exp_d18_unpacked"
    d18_dir.mkdir(parents=True, exist_ok=True)
    img_d18 = _make_img(d18_dir / "page_001.jpg")
    r_d18 = _make_valid_row(img_d18, [bk], domain="synth_hw", generator="hw-score-sim@v4+clean999")
    assert bim.canonicalize_row(r_d18, "exp_d18", bl, nfc_dir, clamp_dir, stats_p, require_v01019_hwsim=True) is None

    # Clean pre-461f8b55 (EXP-D15/D16) and future post-Round-45 (EXP-D25) MUST pass
    for good_gen in ("hw-score-sim@v0.10.17+e0d1210a", "hw-score-sim@v4+deadbeef"):
        stats_g: collections.Counter = collections.Counter()
        img_g = _make_img(tmp_path / f"good_{good_gen.split('+')[-1]}.jpg")
        r_g = _make_valid_row(img_g, [bk], domain="synth_hw", generator=good_gen)
        out = bim.canonicalize_row(r_g, "exp_good", bl, nfc_dir, clamp_dir, stats_g, require_v01019_hwsim=True)
        assert out is not None, f"Clean generator {good_gen} wrongly rejected: {dict(stats_g)}"

"""Unit tests for VARIANCE.md v5 (10D Variance Hypercube) & audit_hw_variance --v5-10d."""

from __future__ import annotations

import json
import sys
from pathlib import Path

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import audit_hw_variance as A
import variance_v5_10d as V5


def _make_row(
    idx: int,
    *,
    bekern: str,
    domain: str = "printed",
    era: str = "contemporary_1960_2026",
    style: str = "jazz",
    orientation: str = "landscape",
    capture: str = "clean",
    font: str = "MuseJazz",
    hw_meta: dict | None = None,
    var10: dict | None = None,
) -> dict:
    row = {
        "image": f"D:/tmp/fake/p_{idx:04d}.png",
        "bekerns": [bekern] if bekern else [],
        "layer_mask": 15 if bekern else 0,
        "domain": domain,
        "license": "CC0 1.0",
        "source_id": f"src_w{idx % 10}",
        "work_id": f"work_{idx % 10}",
        "capture": capture,
        "era": era,
        "style": style,
        "orientation": orientation,
        "font": font,
        "width": 2000 if orientation == "landscape" else 1600,
        "height": 1400 if orientation == "landscape" else 2200,
    }
    if hw_meta is not None:
        row["hw_meta"] = hw_meta
    if var10 is not None:
        row["var10"] = var10
    return row


def test_10d_dimensions_and_incompatibility_mask():
    assert len(V5.DIMENSIONS_10D) == 10
    cells = V5.valid_t2_cells()
    # 45 pairs, ~900 valid cells after mask
    assert 600 <= len(cells) <= 1200, f"Unexpected valid t=2 cell count: {len(cells)}"
    # Spot check incompatibility rules
    assert V5.is_incompatible_pair("D2_era", "<=18c", "D1_genre", "jazz_bigband")
    assert V5.is_incompatible_pair("D7_scale_dpi", "dpi_115_145", "D3_tier_staves", "T6_8_24st")
    assert V5.is_incompatible_pair("D4_engraver_style", "hw_sim", "D6_font_script", "std_engraving")
    assert V5.is_incompatible_pair("D10_l3_control", "neg_control", "D5_idiom", "tab_guitar")
    assert not V5.is_incompatible_pair("D3_tier_staves", "T6_8_24st", "D9_capture_geom", "photo_landscape")


def test_v5_jazz_and_nonjazz_primitives_extraction():
    # 1. Jazz Big Band: 12-staff landscape + jazz curved triplet + tacet squiggle + clean slash
    staves12 = " ".join(["<staff-def> clef-G-2 key-1 time-4-4"] * 12)
    bk_jazz = (
        f"<schema:full> {staves12} "
        "<harm> Cmaj7 </text_span> tup-open-3:2 quarter nh-slash quarter nh-slash quarter nh-slash tup-close bar "
        "<dir> TACET </text_span> bar-rest bar-light-heavy"
    )
    f_jazz = V5.extract_v5_notation_features(
        bk_jazz, max_staves=12, has_pedaling=False, has_cue=False,
        dual_std_tab=False, has_hopo=False, has_bend=False,
        tab_empty_fret=False, is_cutaway=False, has_multirest_ge2=False,
    )
    assert f_jazz["has_jazz_curved_tup"] is True
    assert f_jazz["tacet_squiggle"] is True
    assert f_jazz["harm_leaked_into_dir"] is False
    assert f_jazz["nh_slash_pitched_leak"] is False

    # 2. Hygiene leaks detected: chord symbol in <dir> + pitched nh-slash + legacy xstaff-up
    bk_bad = "<schema:full> <dir> F#m7b5 </text_span> quarter nh-slash C 4 xstaff-up bar"
    f_bad = V5.extract_v5_notation_features(
        bk_bad, max_staves=2, has_pedaling=False, has_cue=False,
        dual_std_tab=False, has_hopo=False, has_bend=False,
        tab_empty_fret=False, is_cutaway=False, has_multirest_ge2=False,
    )
    assert f_bad["harm_leaked_into_dir"] is True
    assert f_bad["nh_slash_pitched_leak"] is True
    assert f_bad["has_xstaff_legacy"] is True
    assert f_bad["has_xstaff_num"] is False

    # 3. Non-Jazz primitives: xstaff-2, mid_piece_pickup, drumkit_2voice, ornaments, nav_volta, melisma, v3+
    bk_nonjazz = (
        "<schema:full> <staff-def> clef-C-3 key+0 time-4-4 <staff-def> clef-C-4 key+0 time-4-4 "
        "<staff-def> clef-p-2 key+0 time-4-4 "
        "voice-1 quarter C 4 xstaff-2 mordent-up grace eighth D 4 grace eighth E 4 arp-up "
        "<sys_lyr:3> hal-le-lu-jah___ </text_span> "
        "voice-2 quarter nh-x bar "
        "<pickup> eighth G 4 volta-1 <dir> D.S. al Coda </text_span> bar-light-heavy"
    )
    f_nj = V5.extract_v5_notation_features(
        bk_nonjazz, max_staves=3, has_pedaling=True, has_cue=True,
        dual_std_tab=True, has_hopo=True, has_bend=False,
        tab_empty_fret=False, is_cutaway=False, has_multirest_ge2=True,
    )
    assert f_nj["has_xstaff_num"] is True
    assert f_nj["mid_piece_pickup"] is True
    assert f_nj["drumkit_2voice"] is True
    assert f_nj["has_clef_c3"] is True
    assert f_nj["has_clef_c4"] is True
    assert f_nj["has_ornaments"] is True
    assert f_nj["has_nav_volta"] is True
    assert f_nj["has_melisma"] is True
    assert f_nj["has_lyr_v3plus"] is True
    assert f_nj["has_arp"] is True
    assert f_nj["has_grace_cluster"] is True
    assert f_nj["organ_3st_pedal_xstaff"] is True
    assert f_nj["dual_std_tab_hopo_bend"] is True


def test_audit_rows_v5_10d_and_emit_deficits(tmp_path: Path):
    rows = []
    # Mix of Jazz Big Band, Folk mid-piece pickup, 2-voice drumkit, 2-piano 4-staff, 25+st conductor, neg_control
    st12 = " ".join(["<staff-def> clef-G-2 key-1 time-4-4"] * 12)
    st26 = " ".join(["<staff-def> clef-G-2 key+0 time-4-4"] * 26)
    for i in range(10):
        rows.append(_make_row(
            i,
            bekern=f"<schema:full> {st12} <harm> Bb7 </text_span> tup-open-3:2 quarter nh-slash quarter nh-slash quarter nh-slash tup-close bar <dir> TACET </text_span> bar-rest bar",
            font="MuseJazz",
            hw_meta={"binding": "spiral_left", "era_bucket": "contemporary_1960_2026"},
        ))
        rows.append(_make_row(
            100 + i,
            bekern="<schema:full> <staff-def> clef-G-2 key+1 time-4-4 quarter G 4 bar <pickup> eighth A 4 mordent-up bar-light-heavy",
            style="folk",
            orientation="portrait",
        ))
        rows.append(_make_row(
            200 + i,
            bekern="<schema:full> <staff-def> clef-p-2 key+0 time-4-4 voice-1 quarter nh-x voice-2 quarter C 3 bar",
            style="rock",
            orientation="portrait",
        ))
        rows.append(_make_row(
            300 + i,
            bekern=f"<schema:full> {st26} quarter C 4 bar",
            style="classical",
            orientation="portrait",
        ))
        rows.append(_make_row(
            400 + i,
            bekern="",
            domain="neg_control",
            orientation="portrait",
        ))

    mpath = tmp_path / "mini_v5.jsonl"
    mpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    def_path = tmp_path / "deficits.json"

    rc = A.main([
        str(mpath),
        "--no-check-pixels",
        "--joint-coverage-mode", "off",
        "--v5-10d",
        "--emit-deficits", str(def_path),
    ])
    assert rc == 0
    assert def_path.is_file()
    rep = json.loads(def_path.read_text(encoding="utf-8"))
    assert rep["schema_version"] == "v5_10d"
    assert rep["total_rows"] == 50
    assert rep["t2_covering_array"]["n_dim_pairs"] == 45
    assert rep["t3_risk_slices"]["total"] == 12
    assert rep["t3_risk_slices"]["slices"]["t6_landscape_jazz_band"]["pages"] == 10
    assert rep["t3_risk_slices"]["slices"]["folk_mid_piece_pickup_orn"]["pages"] == 10
    assert rep["t3_risk_slices"]["slices"]["drumkit_2voice_perc"]["pages"] == 10
    assert rep["t3_risk_slices"]["slices"]["classical_25plus_conductor"]["pages"] == 10
    assert rep["hygiene"]["harm_leaked_into_dir_pages"] == 0
    assert rep["hygiene"]["nh_slash_pitched_leak_pages"] == 0
    assert "p0_t2_zero_cells" in rep["deficit_plan"]


def test_rw15_nh_slash_unpitched_exempt_and_sanitizer_and_nav_volta():
    import sanitize_nh_slash_manifest as san

    # Canonical unpitched B 4 nh-slash MUST be exempt from nh_slash_pitched_leak
    canon = "<schema:full> clef-G-2 time-4-4 unpitched quarter B 4 nh-slash unpitched quarter dot B 4 nh-slash bar"
    assert V5.has_pitched_nh_slash_leak(canon) is False
    out_canon, n_rw0 = san.sanitize_nh_slash_bekern(canon)
    assert out_canon == canon and n_rw0 == 0

    # Pure pitched nh-slash (without unpitched) MUST be flagged & sanitized to canonical unpitched B 4 nh-slash
    leaked = "<schema:full> clef-G-2 time-4-4 quarter G 4 nh-slash eighth dot F 4 a1 nh-slash bar"
    assert V5.has_pitched_nh_slash_leak(leaked) is True
    fixed, n_rw = san.sanitize_nh_slash_bekern(leaked)
    assert n_rw == 2
    assert V5.has_pitched_nh_slash_leak(fixed) is False
    assert "unpitched quarter B 4 nh-slash" in fixed
    assert "unpitched eighth dot B 4 nh-slash" in fixed

    # Layer-0 Segno/Coda/D.S./D.C./Fine matched by _RE_NAV_VOLTA
    for tok in ("<nav> Segno </text_span>", "<nav> D.S. al Coda </text_span>", "D.C. al Fine"):
        feats = V5.extract_v5_notation_features(
            f"<schema:full> clef-G-2 {tok} whole C 4 bar",
            max_staves=1,
            has_pedaling=False,
            has_cue=False,
            dual_std_tab=False,
            has_hopo=False,
            has_bend=False,
            tab_empty_fret=False,
            is_cutaway=False,
            has_multirest_ge2=False,
        )
        assert feats["has_nav_volta"] is True, f"failed to match {tok!r}"


# ---------------------------------------------------------------------------
# Task 7: VARIANCE.md v5 camera augmentation compliance (uni_omr.py)
# ---------------------------------------------------------------------------
import random  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import uni_omr  # noqa: E402


def _make_dummy_page(h: int = 128, w: int = 96) -> np.ndarray:
    arr = np.full((h, w, 3), 245, dtype=np.uint8)
    arr[20:22, 10:86] = 20
    arr[28:30, 10:86] = 20
    arr[36:38, 10:86] = 20
    arr[44:46, 10:86] = 20
    arr[52:54, 10:86] = 20
    return arr


def test_variance_v5_jpeg_distribution_and_zero_archival_bleed() -> None:
    qs = [uni_omr.sample_jpeg_quality(aug_severity=0.7, rng=np.random.default_rng(i)) for i in range(2000)]
    assert sum(q < 70 for q in qs) / len(qs) <= 0.06
    assert sum(q < 65 for q in qs) / len(qs) <= 0.03
    assert all(55 <= q <= 92 for q in qs)

    qs_none = [uni_omr.sample_jpeg_quality(aug_severity=None, rng=random.Random(i)) for i in range(2000)]
    assert sum(q < 70 for q in qs_none) / len(qs_none) <= 0.06
    assert sum(q < 65 for q in qs_none) / len(qs_none) <= 0.03
    assert all(55 <= q <= 92 for q in qs_none)

    qs0 = [uni_omr.sample_jpeg_quality(aug_severity=0.0, rng=np.random.default_rng(i)) for i in range(200)]
    assert all(72 <= q <= 92 for q in qs0)


@pytest.mark.parametrize("aug_severity", [None, 0.7, 0.0])
def test_apply_real_hw_phone_photo_augment_v5_compliance(aug_severity: float | None) -> None:
    arr = _make_dummy_page()
    captured_kwargs: list[dict] = []
    orig_clean = uni_omr._apply_clean_phone_photo_augment

    def _spy_clean(*args, **kwargs):
        captured_kwargs.append(dict(kwargs))
        return orig_clean(*args, **kwargs)

    captured_qs: list[int] = []
    captured_sevs: list[float | None] = []
    orig_sample_q = uni_omr.sample_jpeg_quality

    def _spy_sample_q(*, aug_severity=None, rng=None):
        captured_sevs.append(aug_severity)
        return orig_sample_q(aug_severity=aug_severity, rng=rng)

    def _spy_jpeg(img, quality: int):
        captured_qs.append(int(quality))
        return img

    n_trials = 100
    with (
        mock.patch.object(uni_omr, "_apply_clean_phone_photo_augment", side_effect=_spy_clean),
        mock.patch.object(uni_omr, "sample_jpeg_quality", side_effect=_spy_sample_q),
        mock.patch.object(uni_omr, "_fast_jpeg_roundtrip", side_effect=_spy_jpeg),
    ):
        for i in range(n_trials):
            uni_omr.apply_real_hw_phone_photo_augment(
                arr, rng=random.Random(1000 + i), aug_severity=aug_severity
            )

    assert len(captured_kwargs) == n_trials
    assert all(float(kw.get("verso_bleed_p", 0.0)) == 0.0 for kw in captured_kwargs)
    assert all(float(kw.get("pencil_lift_p", 0.0)) == 0.0 for kw in captured_kwargs)
    assert len(captured_qs) >= int(n_trials * 0.60)
    assert len(captured_sevs) == len(captured_qs)
    assert all(s == aug_severity for s in captured_sevs)
    if aug_severity == 0.0:
        assert all(72 <= q <= 92 for q in captured_qs)
    else:
        assert all(55 <= q <= 92 for q in captured_qs)


@pytest.mark.parametrize("aug_severity", [None, 0.7, 0.0])
def test_apply_neg_control_photo_augment_v5_compliance(aug_severity: float | None) -> None:
    arr = _make_dummy_page()
    captured_qs: list[int] = []
    captured_sevs: list[float | None] = []
    orig_sample_q = uni_omr.sample_jpeg_quality

    def _spy_sample_q(*, aug_severity=None, rng=None):
        captured_sevs.append(aug_severity)
        return orig_sample_q(aug_severity=aug_severity, rng=rng)

    def _spy_jpeg(img, quality: int):
        captured_qs.append(int(quality))
        return img

    n_trials = 100
    with (
        mock.patch.object(uni_omr, "sample_jpeg_quality", side_effect=_spy_sample_q),
        mock.patch.object(uni_omr, "_fast_jpeg_roundtrip", side_effect=_spy_jpeg),
    ):
        for i in range(n_trials):
            uni_omr.apply_neg_control_photo_augment(
                arr, rng=random.Random(2000 + i), aug_severity=aug_severity
            )

    assert len(captured_qs) >= int(n_trials * 0.55)
    assert len(captured_sevs) == len(captured_qs)
    assert all(s == aug_severity for s in captured_sevs)
    if aug_severity == 0.0:
        assert all(72 <= q <= 92 for q in captured_qs)
    else:
        assert all(55 <= q <= 92 for q in captured_qs)


@pytest.mark.parametrize("aug_severity", [None, 0.7, 0.0])
def test_apply_online_augment_v5_jpeg_distribution(aug_severity: float | None) -> None:
    arr = _make_dummy_page()
    captured_qs: list[int] = []
    captured_sevs: list[float | None] = []
    orig_sample_q = uni_omr.sample_jpeg_quality

    def _spy_sample_q(*, aug_severity=None, rng=None):
        captured_sevs.append(aug_severity)
        return orig_sample_q(aug_severity=aug_severity, rng=rng)

    def _spy_jpeg(img, quality: int):
        captured_qs.append(int(quality))
        return img

    n_trials = 120
    with (
        mock.patch.object(uni_omr, "sample_jpeg_quality", side_effect=_spy_sample_q),
        mock.patch.object(uni_omr, "_fast_jpeg_roundtrip", side_effect=_spy_jpeg),
    ):
        for i in range(n_trials):
            uni_omr.apply_online_augment(
                arr,
                rng=random.Random(3000 + i),
                is_hw=True,
                hw_archival_prob=0.0,
                aug_severity=aug_severity,
            )

    assert len(captured_qs) >= int(n_trials * 0.20)
    assert len(captured_sevs) == len(captured_qs)
    assert all(s == aug_severity for s in captured_sevs)
    if aug_severity == 0.0:
        assert all(72 <= q <= 92 for q in captured_qs)
    else:
        assert all(55 <= q <= 92 for q in captured_qs)


def test_uni_strip_dataset_forces_hw_archival_prob_zero(tmp_path: Path) -> None:
    from PIL import Image

    img_path = tmp_path / "strip_01.png"
    bekern_path = tmp_path / "strip_01.bekern"
    Image.fromarray(_make_dummy_page(64, 192), mode="RGB").save(img_path)
    bekern_path.write_text("clef-G-2 quarter C 4 bar\n", encoding="utf-8")

    ds = uni_omr.UniStripDataset(
        [(str(img_path), str(bekern_path))],
        augment=True,
        aug_prob=1.0,
        is_hw=False,
    )

    seen_archival_probs: list[object] = []

    def _spy_online_aug(img, **kwargs):
        seen_archival_probs.append(kwargs.get("hw_archival_prob"))
        return img

    with mock.patch.object(uni_omr, "apply_online_augment", side_effect=_spy_online_aug):
        _ = ds[0]

    assert seen_archival_probs == [0.0]

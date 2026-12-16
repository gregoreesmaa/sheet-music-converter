#!/usr/bin/env python3
"""CPU-only unit tests for VARIANCE.md v5/v6.4 upgrades in OMR-NorthStar v0.3 builders.

Uses temporary directories and mocks exclusively so nothing under
D:\\tmp\\northstar_v03_eval or any frozen eval pack is ever touched.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Dict, List
from unittest import mock

import pytest
from PIL import Image

MVD_DIR = pathlib.Path(__file__).resolve().parent
NORTHSTAR_REPO = pathlib.Path(r"C:\Users\grego\projects\omr-northstar")
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))
if NORTHSTAR_REPO.is_dir() and str(NORTHSTAR_REPO) not in sys.path:
    sys.path.insert(0, str(NORTHSTAR_REPO))

import build_northstar_v03_capture_nc as cap_mod  # noqa: E402
import build_northstar_v03_hwm_repertoire as hwm_mod  # noqa: E402


def _make_dummy_score_png(path: pathlib.Path, size: tuple[int, int] = (800, 1100)) -> pathlib.Path:
    """Create a synthetic white RGB image with 5-line black staves for metric extraction."""
    img = Image.new("RGB", size, (250, 250, 250))
    px = img.load()
    w, h = size
    for sys_y in (160, 420, 680):
        for li in range(5):
            y = sys_y + li * 12
            for x in range(int(w * 0.1), int(w * 0.9)):
                px[x, y] = (20, 20, 20)
                px[x, y + 1] = (20, 20, 20)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def _make_dummy_musicxml(path: pathlib.Path) -> pathlib.Path:
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        '  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>\n'
        '  <part id="P1"><measure number="1">'
        '    <attributes><divisions>1</divisions><key><fifths>0</fifths></key>'
        '    <time><beats>4</beats><beat-type>4</beat-type></time>'
        '    <clef><sign>G</sign><line>2</line></clef></attributes>'
        '    <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>'
        '  </measure></part>\n'
        '</score-partwise>\n'
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. DPI Buckets & <=4 Staves Guard
# ---------------------------------------------------------------------------


def test_classify_dpi_bucket_boundaries() -> None:
    assert cap_mod.classify_dpi_bucket(115) == "dpi_115_145"
    assert cap_mod.classify_dpi_bucket(145) == "dpi_115_145"
    assert cap_mod.classify_dpi_bucket(150) == "dpi_150_185"
    assert cap_mod.classify_dpi_bucket(185) == "dpi_150_185"
    assert cap_mod.classify_dpi_bucket(200) == "dpi_190_240"
    assert cap_mod.classify_dpi_bucket(240) == "dpi_190_240"
    assert cap_mod.classify_dpi_bucket(250) == "dpi_250_300"
    assert cap_mod.classify_dpi_bucket(300) == "dpi_250_300"


def test_select_dpi_determinism_and_staves_guard() -> None:
    d1 = cap_mod.select_dpi_for_work(20261215, "work-alpha", n_staves=2)
    d2 = cap_mod.select_dpi_for_work(20261215, "work-alpha", n_staves=2)
    assert d1 == d2

    # Across many keys with <=4 staves, all 4 buckets should be reachable
    buckets_small = {cap_mod.select_dpi_for_work(12345, f"k-{i}", n_staves=2)[1] for i in range(120)}
    assert buckets_small == {"dpi_115_145", "dpi_150_185", "dpi_190_240", "dpi_250_300"}

    # Strictly forbidden: dpi_115_145 MUST NEVER be selected when n_staves > 4
    buckets_large = {cap_mod.select_dpi_for_work(12345, f"k-{i}", n_staves=8)[1] for i in range(120)}
    assert "dpi_115_145" not in buckets_large
    assert buckets_large == {"dpi_150_185", "dpi_190_240", "dpi_250_300"}


# ---------------------------------------------------------------------------
# 2. Multi-Renderer & v6.4 Style Selection Determinism & Model-Agnosticism
# ---------------------------------------------------------------------------


def test_multi_renderer_plan_determinism_and_coverage() -> None:
    p1 = cap_mod.select_multi_renderer_plan(
        20261215, "rep:jazz:01", n_staves=2, enable_v64_style=True, dpi_variance=True
    )
    p2 = cap_mod.select_multi_renderer_plan(
        20261215, "rep:jazz:01", n_staves=2, enable_v64_style=True, dpi_variance=True
    )
    assert p1 == p2
    assert p1["engraver_backend"] in cap_mod.MULTI_RENDERER_BACKENDS
    assert len(p1["v64_style_tags"]) >= 3

    # Across 60 keys, all 3 backends (verovio, lilypond, musescore4) must appear
    plans = [
        cap_mod.select_multi_renderer_plan(99, f"work-{i}", n_staves=2, enable_v64_style=True, dpi_variance=True)
        for i in range(60)
    ]
    backends_seen = {p["engraver_backend"] for p in plans}
    assert backends_seen == {"verovio", "lilypond", "musescore4"}

    # Legacy defaults: v64_style_tags empty, fixed 200 DPI
    p_leg = cap_mod.select_multi_renderer_plan(
        99, "work-0", n_staves=2, enable_v64_style=False, dpi_variance=False
    )
    assert p_leg["v64_style_tags"] == []
    assert p_leg["dpi"] == 200
    assert p_leg["dpi_bucket"] == "dpi_190_240"


def test_v64_presets_gt_safe_and_model_agnostic() -> None:
    for preset in cap_mod.V64_OOD_STYLE_PRESETS:
        v_opts = preset.get("verovio_opts", {})
        for forbidden in cap_mod._FORBIDDEN_VEROVIO_OPTS:
            assert forbidden not in v_opts
        for ov in preset.get("lilypond_layout_overrides", ()):
            assert "RemoveEmptyStaves" not in ov
        blob = json.dumps(preset).lower()
        assert "uniomr" not in blob
        assert "bekern" not in blob


# ---------------------------------------------------------------------------
# 3. photo-degrade CLI Command Wiring & Ink-vs-Physical Separation
# ---------------------------------------------------------------------------


def test_build_photo_degrade_cmd_modes(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "clean.png"
    work = tmp_path / "work"

    # Legacy mode: --profile <profile>, no --profile-mix, no --variance-v3
    cmd_legacy = cap_mod.build_photo_degrade_cmd(
        src, work, profile="phone-photo", seed=42, strength=0.6, jpeg_quality=78
    )
    assert "--profile" in cmd_legacy
    assert cmd_legacy[cmd_legacy.index("--profile") + 1] == "phone-photo"
    assert "--profile-mix" not in cmd_legacy
    assert "--variance-v3" not in cmd_legacy

    # variance_v5 mode: --profile-mix variance_v5, no --profile
    cmd_v5 = cap_mod.build_photo_degrade_cmd(
        src,
        work,
        profile=None,
        profile_mix="variance_v5",
        variance_v3_artifacts=True,
        seed=42,
        strength=0.65,
        jpeg_quality=72,
    )
    assert "--profile-mix" in cmd_v5
    assert cmd_v5[cmd_v5.index("--profile-mix") + 1] == "variance_v5"
    assert "--profile" not in cmd_v5
    assert "--variance-v3" in cmd_v5

    # enforce_camera_only=True overrides ANY profile/profile_mix to --profile camera-only
    cmd_cam = cap_mod.build_photo_degrade_cmd(
        src,
        work,
        profile="archival-manuscript",
        profile_mix="variance_v5",
        enforce_camera_only=True,
        seed=42,
        strength=0.55,
        jpeg_quality=80,
    )
    assert "--profile" in cmd_cam
    assert cmd_cam[cmd_cam.index("--profile") + 1] == "camera-only"
    assert "--profile-mix" not in cmd_cam
    assert "archival-manuscript" not in cmd_cam

    # Quality bounds guard
    with pytest.raises(ValueError):
        cap_mod.build_photo_degrade_cmd(src, work, profile="phone-photo", seed=1, strength=0.5, jpeg_quality=35)
    with pytest.raises(ValueError):
        cap_mod.build_photo_degrade_cmd(src, work, profile="phone-photo", seed=1, strength=0.5, jpeg_quality=99)


def test_degrade_hw_page_physical_only_enforces_camera_only(tmp_path: pathlib.Path) -> None:
    hw_img = _make_dummy_score_png(tmp_path / "hw_page.png")
    out_dir = tmp_path / "out"
    params_dir = tmp_path / "params"
    captured_cmds: List[List[str]] = []

    def _fake_run(cmd: List[str], **_kwargs: Any) -> Any:
        captured_cmds.append(list(cmd))
        out_jpg = out_dir / f"{hw_img.stem}_photo.jpg"
        out_prm = out_dir / f"{hw_img.stem}_photo_params.json"
        with Image.open(hw_img) as im:
            im.save(out_jpg, format="JPEG", quality=76)
        out_prm.write_text(
            json.dumps({"capture_profile": "camera-only", "jpeg_quality": 76, "rotation_deg": 1.2}),
            encoding="utf-8",
        )
        return mock.Mock(returncode=0, stdout="", stderr="")

    with mock.patch.object(hwm_mod.subprocess, "run", side_effect=_fake_run):
        jpg, params = hwm_mod.degrade_hw_page_physical_only(
            hw_img, out_dir, params_dir, seed=777, jpeg_quality=76, strength=0.52
        )

    assert jpg.is_file()
    assert params["capture_profile"] == "camera-only"
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "--profile" in cmd and cmd[cmd.index("--profile") + 1] == "camera-only"
    assert "--profile-mix" not in cmd
    assert "archival-manuscript" not in cmd


def test_extract_capture_artifacts_variance_v5_fields(tmp_path: pathlib.Path) -> None:
    img_path = _make_dummy_score_png(tmp_path / "p.png")
    with Image.open(img_path) as im:
        geom = {"rotation_deg": 0.5, "keystone_x_deg": 0.0, "keystone_y_deg": 0.0}
        phot = {"weber_contrast": 0.85, "illumination_gradient_ev": 0.1}
        opt = {"blur_sigma_px": 0.4, "bit_depth": 24, "codec": "jpeg", "quality_factor": 78}
        tags = cap_mod.extract_capture_artifacts(
            im,
            {"capture_profile": "library-overhead", "binding_mode": "spiral"},
            geom,
            phot,
            opt,
        )
        assert "overhead_capture" in tags
        assert "spiral_binding" in tags

        tags_cam = cap_mod.extract_capture_artifacts(
            im,
            {"capture_profile": "camera-only"},
            geom,
            phot,
            opt,
        )
        assert "camera_only" in tags_cam


# ---------------------------------------------------------------------------
# 4. Clean-vs-Degraded Split Determinism
# ---------------------------------------------------------------------------


def test_plan_clean_degraded_split() -> None:
    s1 = cap_mod.plan_clean_degraded_split(20, 0.35, seed=101)
    s2 = cap_mod.plan_clean_degraded_split(20, 0.35, seed=101)
    assert s1 == s2
    assert sum(s1) == 7
    assert len(s1) == 20

    assert sum(cap_mod.plan_clean_degraded_split(20, 0.50, seed=101)) == 10
    with pytest.raises(ValueError):
        cap_mod.plan_clean_degraded_split(10, 1.5, seed=1)


# ---------------------------------------------------------------------------
# 5. End-to-End Mocked Builder Verification (Zero Regression + New Modes)
# ---------------------------------------------------------------------------


def test_build_nc_v03_legacy_and_variance_v5(tmp_path: pathlib.Path) -> None:
    empty_gt = tmp_path / "empty_gt.musicxml"
    empty_gt.write_text(cap_mod.EMPTY_VALID_MUSICXML, encoding="utf-8")

    recorded_calls: List[Dict[str, Any]] = []

    def _fake_degrade(
        src_img: pathlib.Path,
        dst_img: pathlib.Path,
        dst_params: pathlib.Path,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        recorded_calls.append(dict(kwargs))
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        dst_params.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src_img) as im:
            im.convert("RGB").save(dst_img, format="JPEG", quality=int(kwargs["jpeg_quality"]))
        prm = {
            "jpeg_quality": int(kwargs["jpeg_quality"]),
            "rotation_deg": 1.1,
            "blur_sigma": 0.4,
            "capture_profile": "phone-photo" if kwargs.get("profile_mix") else kwargs.get("profile"),
        }
        dst_params.write_text(json.dumps(prm), encoding="utf-8")
        return prm

    # (a) Legacy mode: exact 10 clean / 10 photo, zero profile_mix
    out_legacy = tmp_path / "nc_legacy"
    with mock.patch.object(cap_mod, "run_photo_degrade", side_effect=_fake_degrade):
        recs_legacy = cap_mod.build_nc_v03(out_legacy, empty_gt, seed=20261203)
    assert len(recs_legacy) == 20
    assert sum(1 for r in recs_legacy if r["optics_codec"]["codec"] == "jpeg") == 10
    assert sum(1 for r in recs_legacy if r["optics_codec"]["codec"] == "png") == 10
    assert all(c.get("profile_mix") is None for c in recorded_calls)
    for r in recs_legacy:
        assert r["engraver_backend"] == "synthetic_nc"
        assert "font" in r and "dpi_bucket" in r and "v64_style_tags" in r

    # (b) variance_v5 + clean_ratio=0.35 -> 7 clean / 13 photo, profile_mix="variance_v5"
    recorded_calls.clear()
    out_v5 = tmp_path / "nc_v5"
    with mock.patch.object(cap_mod, "run_photo_degrade", side_effect=_fake_degrade):
        recs_v5 = cap_mod.build_nc_v03(
            out_v5,
            empty_gt,
            seed=20261203,
            degradation_scheme="variance_v5",
            clean_ratio=0.35,
            variance_v3_artifacts=True,
        )
    assert len(recs_v5) == 20
    assert sum(1 for r in recs_v5 if r["optics_codec"]["codec"] == "png") == 7
    assert sum(1 for r in recs_v5 if r["optics_codec"]["codec"] == "jpeg") == 13
    assert len(recorded_calls) == 13
    assert all(c.get("profile_mix") == "variance_v5" for c in recorded_calls)
    assert all(c.get("variance_v3_artifacts") is True for c in recorded_calls)

    # Validate against official omr_northstar schema if available
    try:
        from omr_northstar import validate as ns_validate  # type: ignore

        manifest = {
            "schema_version": "1.0.0",
            "benchmark_version": "0.3.0-test",
            "split": "dev-v1",
            "track": "core_permissive",
            "eval_only": True,
            "canary": "omr-northstar:unit-test:DO-NOT-TRAIN",
            "pages": recs_v5,
        }
        assert ns_validate.validate_manifest(manifest) == []
    except ImportError:
        pass


def test_make_cdr_record_metadata_and_schema(tmp_path: pathlib.Path) -> None:
    img = _make_dummy_score_png(tmp_path / "cdr.png")
    gt = _make_dummy_musicxml(tmp_path / "cdr.musicxml")
    rec = cap_mod._make_cdr_record(
        page_id="cdr-verovio-petaluma-test",
        work_id="work-test",
        paired_anchor_id="anchor-test",
        engraver="Verovio (Petaluma)",
        complexity_tier="T2",
        repertoire_stratum="T2.1",
        era="19c",
        source_dataset="test-live-verovio",
        source_type="born_digital_render",
        music_license="CC0-1.0",
        image_license="CC0-1.0",
        dst_img=img,
        dst_gt=gt,
        engraver_backend="verovio",
        font="Petaluma",
        dpi_bucket="dpi_150_185",
        v64_style_tags=["M0_tuplet_curved_arc", "G7_print_tech_studio_copyist"],
    )
    assert rec["engraver_backend"] == "verovio"
    assert rec["font"] == "Petaluma"
    assert rec["dpi_bucket"] == "dpi_150_185"
    assert rec["v64_style_tags"] == ["M0_tuplet_curved_arc", "G7_print_tech_studio_copyist"]
    assert rec["degradation_scheme"] == "clean"

    try:
        from omr_northstar import validate as ns_validate  # type: ignore

        manifest = {
            "schema_version": "1.0.0",
            "benchmark_version": "0.3.0-test",
            "split": "dev-v1",
            "track": "core_permissive",
            "eval_only": True,
            "canary": "omr-northstar:unit-test:DO-NOT-TRAIN",
            "pages": [rec],
        }
        assert ns_validate.validate_manifest(manifest) == []
    except ImportError:
        pass


def test_render_single_page_multi_renderer_dispatch_and_fallback(tmp_path: pathlib.Path) -> None:
    xml_str = _make_dummy_musicxml(tmp_path / "src.musicxml").read_text(encoding="utf-8")
    work_dir = tmp_path / "render_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verovio succeeds
    def _ok_verovio(_xml: pathlib.Path, dst_png: pathlib.Path, **_kw: Any) -> bool:
        _make_dummy_score_png(dst_png)
        return True

    plan_vrv = {
        "engraver_backend": "verovio",
        "font": "Bravura",
        "text_font": "Georgia",
        "dpi": 170,
        "dpi_bucket": "dpi_150_185",
        "v64_preset": cap_mod.V64_OOD_STYLE_PRESETS[0],
        "v64_style_tags": list(cap_mod.V64_OOD_STYLE_PRESETS[0]["v64_style_tags"]),
    }
    with mock.patch.object(hwm_mod, "_render_verovio_single_page", side_effect=_ok_verovio):
        png, backend, font, dpi, bkt, tags = hwm_mod.render_single_page_multi_renderer(
            xml_str, "w1", work_dir, plan_vrv
        )
    assert png is not None and png.is_file()
    assert backend == "verovio"
    assert font == "Bravura"
    assert dpi == 170
    assert bkt == "dpi_150_185"
    assert len(tags) >= 3

    # 2. LilyPond fails (multi-page) -> gracefully falls back to MuseScore 4
    def _ok_ms(_xml_str: str, stem: str, rdir: pathlib.Path, **_kw: Any) -> pathlib.Path:
        return _make_dummy_score_png(rdir / f"ms_{stem}.png")

    plan_lp = {
        "engraver_backend": "lilypond",
        "font": "Emmentaler",
        "text_font": "Times New Roman",
        "dpi": 275,
        "dpi_bucket": "dpi_250_300",
        "v64_preset": None,
        "v64_style_tags": [],
    }
    with (
        mock.patch.object(hwm_mod, "_render_lilypond_single_page", return_value=False),
        mock.patch.object(hwm_mod, "render_single_page_musescore", side_effect=_ok_ms),
    ):
        png2, backend2, font2, dpi2, bkt2, tags2 = hwm_mod.render_single_page_multi_renderer(
            xml_str, "w2", work_dir, plan_lp, fallback_font="MuseJazz"
        )
    assert png2 is not None and png2.is_file()
    assert backend2 == "musescore4"
    assert font2 == "MuseJazz"
    assert dpi2 == 275
    assert bkt2 == "dpi_250_300"
    assert tags2 == []


def test_build_varied_rwp_als_variance_v5_and_clean_ratio(tmp_path: pathlib.Path) -> None:
    v02_pages: List[Dict[str, Any]] = []
    for i in range(12):
        img = _make_dummy_score_png(tmp_path / f"v02_src_{i}.png")
        gt = _make_dummy_musicxml(tmp_path / f"v02_gt_{i}.musicxml")
        v02_pages.append(
            {
                "page_id": f"cdr-work-{i}",
                "work_id": f"work-{i}",
                "complexity_tier": "T2",
                "repertoire_stratum": "T2.1",
                "era": "19c",
                "license": {"music_license": "CC0-1.0", "image_license": "CC0-1.0"},
                "image_path": str(img),
                "gt_musicxml": str(gt),
            }
        )

    degrade_calls: List[Dict[str, Any]] = []

    def _fake_degrade(
        src_img: pathlib.Path,
        dst_img: pathlib.Path,
        dst_params: pathlib.Path,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        degrade_calls.append(dict(kwargs))
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        dst_params.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src_img) as im:
            im.convert("RGB").save(dst_img, format="JPEG", quality=int(kwargs["jpeg_quality"]))
        prm = {
            "jpeg_quality": int(kwargs["jpeg_quality"]),
            "rotation_deg": float(len(degrade_calls) * 0.4),
            "blur_sigma": 0.6,
            "capture_profile": "sheet-music",
            "binding_mode": "gutter",
        }
        dst_params.write_text(json.dumps(prm), encoding="utf-8")
        return prm

    def _ok_render(_xml: pathlib.Path, dst_png: pathlib.Path, **_kw: Any) -> bool:
        _make_dummy_score_png(dst_png, size=(1100, 800) if _kw.get("landscape") else (800, 1100))
        return True

    out_dir = tmp_path / "rwp_als_v5"
    with (
        mock.patch.object(cap_mod, "run_photo_degrade", side_effect=_fake_degrade),
        mock.patch.object(cap_mod, "_render_verovio_single_page", side_effect=_ok_render),
        mock.patch.object(cap_mod, "_render_lilypond_single_page", side_effect=_ok_render),
        mock.patch.object(cap_mod, "_render_musescore_single_page", side_effect=_ok_render),
    ):
        recs = cap_mod.build_varied_rwp_als(
            v02_pages,
            out_dir,
            seed=20261209,
            degradation_scheme="variance_v5",
            clean_ratio=0.25,
            enable_v64_style=True,
            dpi_variance=True,
            variance_v3_artifacts=True,
        )

    assert len(recs) == 24
    # 25% of 24 = 6 clean CDR + 18 degraded RWP/ALS
    assert sum(1 for r in recs if r["domain"] == "CDR") == 6
    assert sum(1 for r in recs if r["domain"] in ("RWP", "ALS")) == 18
    assert len(degrade_calls) == 18
    assert all(c.get("profile_mix") == "variance_v5" for c in degrade_calls)
    assert all(c.get("variance_v3_artifacts") is True for c in degrade_calls)
    for r in recs:
        assert r["engraver_backend"] in {"verovio", "lilypond", "musescore4"}
        assert r["dpi_bucket"] in {"dpi_115_145", "dpi_150_185", "dpi_190_240", "dpi_250_300"}
        assert len(r["v64_style_tags"]) >= 3
        assert r["engraving_variance"]["tuplet_style"] == r["tuplet_style"]
        if r["domain"] in ("RWP", "ALS"):
            assert r["degradation_scheme"] == "variance_v5"
            assert r["provenance"].get("capture_profile") == "sheet-music"
            assert r["provenance"].get("binding_mode") == "gutter"
            assert "gutter" in r["capture_artifacts"]


# ---------------------------------------------------------------------------
# 6. Full M0 Tuplet Matrix & M1-M10 Engraving Variance Coverage + Schema Check
# ---------------------------------------------------------------------------


def _make_triplet_musicxml() -> str:
    """Create a 4/4 MusicXML with 3 consecutive beamed eighth-note triplets for M0 testing."""
    notes = []
    for grp in range(3):
        for i in range(3):
            step = ("C", "D", "E")[i]
            beam = "begin" if i == 0 else ("continue" if i == 1 else "end")
            notat = ""
            if i == 0:
                notat = '<notations><tuplet type="start"/></notations>'
            elif i == 2:
                notat = '<notations><tuplet type="stop"/></notations>'
            notes.append(
                f"      <note><pitch><step>{step}</step><octave>4</octave></pitch>"
                f"<duration>2</duration><voice>1</voice><type>eighth</type>"
                f"<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>"
                f'<beam number="1">{beam}</beam>{notat}</note>'
            )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        '  <part-list><score-part id="P1"><part-name>Violin</part-name></score-part></part-list>\n'
        '  <part id="P1"><measure number="1">\n'
        '    <attributes><divisions>6</divisions><key><fifths>0</fifths></key>\n'
        '    <time><beats>4</beats><beat-type>4</beat-type></time>\n'
        '    <clef><sign>G</sign><line>2</line></clef></attributes>\n'
        + "\n".join(notes)
        + "\n  </measure></part>\n</score-partwise>\n"
    )


def test_m0_tuplet_matrix_all_renderers_and_musicxml() -> None:
    xml_in = _make_triplet_musicxml()
    seen_xml_brackets = set()
    seen_xml_show_nums = set()
    seen_xml_show_types = set()
    seen_xml_placements = set()
    seen_xml_line_shapes = set()
    seen_simile_drops = 0

    seen_vrv_num_head = set()
    seen_vrv_angled = set()
    seen_vrv_thick = []
    seen_svg_shapes = set()
    seen_svg_digits = set()
    seen_svg_erase_bg = set()

    lp_all = []
    ms_bracket_types = set()
    ms_num_types = set()
    ms_out_of_staff = set()
    ms_font_styles = set()
    ms_slopes = set()

    for tup in cap_mod.M0_TUPLET_STYLE_MATRIX:
        preset = cap_mod._merge_m0_and_m1_m10_preset(cap_mod.M1_M10_ENGRAVING_STYLE_PRESETS[0], tup)

        # 1. MusicXML <tuplet> rewrite preserves <time-modification> 100%
        styled_xml, meta = cap_mod.apply_musicxml_tuplet_style(xml_in, preset, seed=42, key=tup["tuplet_variant_id"])
        assert styled_xml.count("<time-modification>") == xml_in.count("<time-modification>")
        assert meta["tuplets_rewritten"] == 3
        if meta["simile_dropped"] > 0:
            seen_simile_drops += meta["simile_dropped"]
        for m in ("bracket", "show-number", "show-type", "placement", "line-shape"):
            import re

            for hit in re.findall(rf'{m}="([^"]+)"', styled_xml):
                if m == "bracket":
                    seen_xml_brackets.add(hit)
                elif m == "show-number":
                    seen_xml_show_nums.add(hit)
                elif m == "show-type":
                    seen_xml_show_types.add(hit)
                elif m == "placement":
                    seen_xml_placements.add(hit)
                elif m == "line-shape":
                    seen_xml_line_shapes.add(hit)

        # 2. Verovio + SVG perturb hints
        v_opts = cap_mod.build_verovio_options_for_preset(v64_preset=preset)
        seen_vrv_num_head.add(v_opts["tupletNumHead"])
        seen_vrv_angled.add(v_opts["tupletAngledOnBeams"])
        seen_vrv_thick.append(float(v_opts["tupletBracketThickness"]))
        hint = preset["svg_tuplet_hint"]
        seen_svg_shapes.add(hint["bracket_shape"])
        seen_svg_digits.add(hint["digit_style"])
        seen_svg_erase_bg.add(bool(hint["erase_bg"]))

        # 3. LilyPond \layout overrides
        _paper, layout = cap_mod.build_lilypond_style_blocks(preset)
        assert "RemoveEmptyStaves" not in layout
        lp_all.append(layout)

        # 4. MuseScore .mss XML
        mss = cap_mod.build_musescore_style_mss(preset, engraving_font="Leland", text_font="Georgia")
        assert "<hideEmptyStaves>0</hideEmptyStaves>" in mss
        assert "<dontHideStavesInFirstSystem>1</dontHideStavesInFirstSystem>" in mss
        assert "<minEmptyMeasures>2</minEmptyMeasures>" in mss
        ms = preset["musescore_style"]
        ms_bracket_types.add(ms["tupletBracketType"])
        ms_num_types.add(ms["tupletNumberType"])
        ms_out_of_staff.add(ms["tupletOutOfStaff"])
        ms_font_styles.add(ms["tupletFontStyle"])
        ms_slopes.add(ms["tupletSlope"])
        assert "<tupletStemLeftDistance>" in mss
        assert "<tupletStemRightDistance>" in mss
        assert "<tupletBracketHookHeight>" in mss
        assert "<tupletMaxSlope>" in mss

    # Verify full concrete M0 coverage across the matrix
    assert {"yes", "no"}.issubset(seen_xml_brackets)
    assert {"actual", "both", "none"}.issubset(seen_xml_show_nums)
    assert "both" in seen_xml_show_types
    assert {"above", "below"}.issubset(seen_xml_placements)
    assert "curved" in seen_xml_line_shapes
    assert seen_simile_drops >= 1

    assert seen_vrv_num_head == {True, False}
    assert seen_vrv_angled == {True, False}
    assert min(seen_vrv_thick) <= 0.12 and max(seen_vrv_thick) >= 0.30
    assert {"curved_slur_arc", "unbroken_straight", "headless_or_bare", "keep_straight"}.issubset(seen_svg_shapes)
    assert {"italic", "roman", "bold_sans", "bold_italic"}.issubset(seen_svg_digits)
    assert seen_svg_erase_bg == {True, False}

    lp_joined = "\n".join(lp_all)
    assert "TupletBracket.bracket-visibility = ##t" in lp_joined
    assert "TupletBracket.bracket-visibility = ##f" in lp_joined
    assert "TupletBracket.bracket-visibility = #'if-no-beam" in lp_joined
    assert "TupletBracket.tuplet-slur = ##t" in lp_joined
    assert "tuplet-number::calc-fraction-text" in lp_joined
    assert "TupletNumber.font-shape = #'upright" in lp_joined
    assert "TupletNumber.font-shape = #'italic" in lp_joined
    assert "TupletBracket.direction = #UP" in lp_joined
    assert "TupletBracket.direction = #DOWN" in lp_joined
    assert "TupletBracket.thickness" in lp_joined

    assert ms_bracket_types == {0, 1, 2}
    assert ms_num_types == {0, 1, 2}
    assert ms_out_of_staff == {0, 1}
    assert ms_font_styles == {0, 1, 2, 3}
    assert ms_slopes == {0, 1}


def test_m1_m10_all_families_covered_across_three_renderers_and_gt_safe() -> None:
    vrv_all: Dict[str, List[Any]] = {}
    lp_paper_all: List[str] = []
    lp_layout_all: List[str] = []
    mss_all: List[str] = []

    for preset in cap_mod.V64_OOD_STYLE_PRESETS:
        v_opts = cap_mod.build_verovio_options_for_preset(v64_preset=preset)
        for k, v in v_opts.items():
            assert k not in cap_mod._FORBIDDEN_VEROVIO_OPTS
            vrv_all.setdefault(k, []).append(v)

        paper, layout = cap_mod.build_lilypond_style_blocks(preset)
        assert "RemoveEmptyStaves" not in layout
        assert "RemoveEmptyStaves" not in paper
        lp_paper_all.append(paper)
        lp_layout_all.append(layout)

        mss = cap_mod.build_musescore_style_mss(preset, engraving_font="Bravura")
        assert "<hideEmptyStaves>0</hideEmptyStaves>" in mss
        assert "<dontHideStavesInFirstSystem>1</dontHideStavesInFirstSystem>" in mss
        assert "<minEmptyMeasures>2</minEmptyMeasures>" in mss
        mss_all.append(mss)

    lp_text = "\n".join(lp_paper_all + lp_layout_all)
    mss_text = "\n".join(mss_all)

    # M1: beams, stems, flags, tremolos
    assert min(vrv_all["beamMaxSlope"]) == 0 and max(vrv_all["beamMaxSlope"]) >= 18
    assert True in vrv_all["beamFrenchStyle"]
    assert "Beam.french-beaming = ##t" in lp_text
    assert "Beam.damping" in lp_text
    assert "subdivideBeams = ##t" in lp_text
    assert "Stem.stemlet-length" in lp_text
    assert "<useStraightNoteFlags>1</useStraightNoteFlags>" in mss_text
    assert "<tremoloStrokeStyle>" in mss_text

    # M2: slurs, ties, hairpins
    assert "slurCurveFactor" in vrv_all and "slurSymmetry" in vrv_all
    assert "Slur.thickness" in lp_text and "Tie.thickness" in lp_text and "Hairpin.height" in lp_text
    assert "\\slurDashed" in lp_text and "\\slurDotted" in lp_text
    assert "<slurMidWidth>" in mss_text and "<tieMidWidth>" in mss_text and "<hairpinHeight>" in mss_text

    # M3: meters, keys, repeat bars, clefs
    assert "\\numericTimeSignature" in lp_text
    assert "printKeyCancellation" in lp_text
    assert "startRepeatBarType" in lp_text and "clefTranspositionStyle" in lp_text
    assert "<repeatBarTips>1</repeatBarTips>" in mss_text
    assert "<keySigNaturals>" in mss_text

    # M4: rests, multirests, voltas
    assert "Rest.style = #'classical" in lp_text
    assert "MultiMeasureRest.expand-limit = #8" in lp_text
    assert "VoltaBracket.thickness" in lp_text
    assert "<oldStyleMultiMeasureRests>1</oldStyleMultiMeasureRests>" in mss_text
    assert "repeatEndingLineThickness" in vrv_all

    # M5: accidentals
    assert "extraNatural" in lp_text and "Accidental.whiteout = ##t" in lp_text
    assert "leftMarginAccid" in vrv_all and "rightMarginAccid" in vrv_all
    assert "<accidentalNoteDistance>" in mss_text

    # M6: articulations, dynamics, ornaments, ottava
    assert {True, False}.issubset(set(vrv_all["staccatoCenter"]))
    assert {True, False}.issubset(set(vrv_all["dynamSingleGlyphs"]))
    assert {True, False}.issubset(set(vrv_all["octaveAlternativeSymbols"]))
    assert "Script.toward-stem-shift" in lp_text
    assert "<dynamicsPlacement>0</dynamicsPlacement>" in mss_text
    assert "<ornamentStyle>1</ornamentStyle>" in mss_text

    # M7: graces, pedals
    assert all(0.55 <= g <= 0.75 for g in vrv_all["graceFactor"])
    assert "pedalSustainStyle = #'text" in lp_text
    assert "pedalSustainStyle = #'bracket" in lp_text
    assert "pedalSustainStyle = #'mixed" in lp_text
    assert "<graceNoteMag>" in mss_text and "<pedalLineStyle>" in mss_text

    # M8-M10: mnum, dividers, rehearsal marks, ragged-bottom, spacing, ledgers
    assert "mnumInterval" in vrv_all and "systemDivider" in vrv_all and "ledgerLineExtension" in vrv_all
    assert "barNumberVisibility" in lp_text and "rehearsalMarkFormatter" in lp_text
    assert "ragged-bottom = ##t" in lp_text
    assert "<staffDistance>" in mss_text and "<ledgerLineLength>" in mss_text
    assert "<dividerLeft>1</dividerLeft>" in mss_text and "<rehearsalMarkFrameType>" in mss_text


def test_gt_invariance_guards_cannot_be_bypassed() -> None:
    malicious_preset = {
        "verovio_opts": {"hideEmptyStaves": True, "condense": "auto", "beamMaxSlope": 12},
        "lilypond_staff_overrides": ("\\RemoveEmptyStaves", "\\RemoveAllEmptyStaves", "extraNatural = ##t"),
        "musescore_style": {"hideEmptyStaves": 1, "dontHideStavesInFirstSystem": 0, "minEmptyMeasures": 1},
    }
    v_opts = cap_mod.build_verovio_options_for_preset(v64_preset=malicious_preset)
    assert "hideEmptyStaves" not in v_opts and "condense" not in v_opts
    assert v_opts["beamMaxSlope"] == 12

    _paper, layout = cap_mod.build_lilypond_style_blocks(malicious_preset)
    assert "RemoveEmptyStaves" not in layout
    assert "RemoveAllEmptyStaves" not in layout
    assert "extraNatural = ##t" in layout

    mss = cap_mod.build_musescore_style_mss(malicious_preset)
    assert "<hideEmptyStaves>0</hideEmptyStaves>" in mss
    assert "<dontHideStavesInFirstSystem>1</dontHideStavesInFirstSystem>" in mss
    assert "<minEmptyMeasures>2</minEmptyMeasures>" in mss


def test_musescore_renderer_emits_mss_with_m0_m10_overrides(tmp_path: pathlib.Path) -> None:
    xml_path = _make_dummy_musicxml(tmp_path / "score.musicxml")
    dst_png = tmp_path / "out.png"
    preset = cap_mod.V64_OOD_STYLE_PRESETS[1]
    seen_cmds: List[List[str]] = []
    seen_mss: List[str] = []

    def _fake_ms_run(cmd: List[str], **_kw: Any) -> Any:
        seen_cmds.append(list(cmd))
        if "-S" in cmd:
            mss_p = pathlib.Path(cmd[cmd.index("-S") + 1])
            seen_mss.append(mss_p.read_text(encoding="utf-8"))
        out_p = pathlib.Path(cmd[cmd.index("-o") + 1])
        _make_dummy_score_png(out_p)
        return mock.Mock(returncode=0, stdout="", stderr="")

    with mock.patch.object(cap_mod.subprocess, "run", side_effect=_fake_ms_run):
        ok = cap_mod._render_musescore_single_page(
            xml_path,
            dst_png,
            engraving_font="Bravura",
            text_font="Arial",
            dpi=180,
            v64_preset=preset,
            seed=123,
        )
    assert ok and dst_png.is_file()
    assert len(seen_cmds) == 1
    assert "-F" in seen_cmds[0] and "-S" in seen_cmds[0]
    assert len(seen_mss) == 1
    assert "<tupletBracketType>" in seen_mss[0]
    assert "<useStraightNoteFlags>1</useStraightNoteFlags>" in seen_mss[0]
    assert "<hideEmptyStaves>0</hideEmptyStaves>" in seen_mss[0]

    # Also verify build_northstar_v03_hwm_repertoire.render_single_page_musescore
    seen_cmds.clear()
    seen_mss.clear()
    work_dir = tmp_path / "hwm_ms"
    work_dir.mkdir()
    with mock.patch.object(hwm_mod.subprocess, "run", side_effect=_fake_ms_run):
        png = hwm_mod.render_single_page_musescore(
            xml_path.read_text(encoding="utf-8"),
            "rep01",
            work_dir,
            dpi=180,
            engraving_font="Leland",
            text_font="Georgia",
            v64_preset=preset,
            seed=456,
        )
    assert png is not None and png.is_file()
    assert "-F" in seen_cmds[0] and "-S" in seen_cmds[0]
    assert "<tupletBracketType>" in seen_mss[0]
    assert "<hideEmptyStaves>0</hideEmptyStaves>" in seen_mss[0]


def test_engraving_variance_validates_against_northstar_page_metadata_schema() -> None:
    schema_path = NORTHSTAR_REPO / "schemas" / "page_metadata.schema.json"
    assert schema_path.is_file(), f"Missing schema at {schema_path}"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    ev_schema = schema["properties"]["engraving_variance"]
    allowed_keys = set(ev_schema["properties"].keys())

    samples: List[Dict[str, Any]] = []
    for preset in cap_mod.V64_OOD_STYLE_PRESETS:
        for backend, font in (("verovio", "Bravura"), ("lilypond", "Emmentaler"), ("musescore4", "Leland")):
            samples.append(
                cap_mod.build_engraving_variance_metadata(
                    engraver_backend=backend,
                    font=font,
                    text_font=preset["musescore_text_font"],
                    v64_preset=preset,
                )
            )
    # Also test legacy (v64_preset=None)
    samples.append(
        cap_mod.build_engraving_variance_metadata(
            engraver_backend="musescore4",
            font="Leland",
            v64_preset=None,
            v64_style_tags=[],
        )
    )

    # Strict schema check (additionalProperties=false + enum membership + types)
    for ev in samples:
        assert set(ev.keys()).issubset(allowed_keys), f"Unexpected keys: {set(ev.keys()) - allowed_keys}"
        for prop_name, prop_def in ev_schema["properties"].items():
            val = ev.get(prop_name)
            if "enum" in prop_def:
                assert val in prop_def["enum"], f"{prop_name}={val!r} not in {prop_def['enum']}"
            if prop_name == "style_tags":
                assert isinstance(val, list) and len(val) == len(set(val))
                assert all(isinstance(t, str) and len(t) >= 1 for t in val)
            if prop_name == "rastral_size_pt" and val is not None:
                assert isinstance(val, (int, float)) and val >= 0

    # Also validate with jsonschema if installed in .venv
    try:
        import jsonschema  # type: ignore

        for ev in samples:
            jsonschema.validate(instance=ev, schema=ev_schema)
    except ImportError:
        pass


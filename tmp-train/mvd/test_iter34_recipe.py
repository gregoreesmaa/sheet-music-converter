#!/usr/bin/env python3
"""Unit & CPU dry-run tests for VARIANCE.md v6.4 end-to-end wiring into iter34."""
from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
import sys
from typing import Any, Dict, List
from unittest import mock

import pytest

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import async_jit_renderer as ajr  # noqa: E402
from deficit_jit_controller import DeficitJitController  # noqa: E402
import iter_recipe  # noqa: E402
import jit_svg_perturb  # noqa: E402
import jit_verovio  # noqa: E402
import train_uni_v2  # noqa: E402


EXPECTED_ITER34_FLAGS: Dict[str, Any] = {
    # Inherited iter33 auto post-SFT RLVR
    "--auto-post-sft-rlvr": True,
    "--post-sft-rlvr-steps": 400,
    "--post-sft-rlvr-lr": 1.0e-5,
    # Full VARIANCE.md v6.4 stack + iter33 NorthStar autopsy learnings (32k WSD, gentler LR, 4k checkpoints, calibrated halved G11)
    "--steps": 32000,
    "--muon-lr": 2.0e-4,
    "--lr": 1.0e-4,
    "--warmup-steps": 1000,
    "--ema-milestone-steps": "4000,8000,12000,16000,20000,24000,28000,32000",
    "--keep-ema-milestones": 10,
    "--online-rust-degrade": True,
    "--online-rust-degrade-prob": 0.55,
    "--online-rust-degrade-profile-mix": "variance_v5",
    "--dedup-offline-photos": True,
    "--online-jit-render": True,
    "--online-jit-render-prob": 0.20,
    "--online-jit-render-workers": 4,
    "--online-jit-render-timeout-sec": 40.0,
    "--online-jit-render-catalog": r"D:\tmp\symbolic_score_catalog_iter33.jsonl",
    "--online-jit-v64-perturb": True,
    "--online-jit-sym-perturb-prob": 0.18,
    "--online-jit-cutmix-prob": 0.12,
    "--online-jit-deficit-json": r"D:\tmp\iter33_northstar_deficits.json",
    "--enable-g6-visual-aug": True,
    "--enable-g9-loader-parity": True,
    "--g11-batch-fda-prob": 0.10,
    "--g11-local-band-mixstyle-prob": 0.25,
    "--g11-style-norm-drop-prob": 0.10,
    "--g11-online-polarity-prob": 0.015,
    "--g11-enc-patch-drop-prob": 0.05,
    "--g11-style-adv-weight": 0.02,
    "--g11-dual-view-prob": 0.08,
    "--g11-visual-group-dro": True,
    "--online-hpo-every": 1000,
    "--online-hpo-eta": 0.35,
    "--stream-telemetry-interval": 500,
}


def test_iter34_recipe_resolves_and_all_flags_parse(tmp_path: Path) -> None:
    """iter34 s2_full resolves cleanly and every emitted flag parses in train_uni_v2.build_arg_parser()."""
    assert "iter34" in iter_recipe.RECIPES
    rec = iter_recipe.get_recipe("iter34")
    assert rec.tag == "iter34"
    assert rec.preset == "v3_rebalanced_140m"

    st = rec.stage("s2_full")
    assert st.steps == 32000
    for k, expected in EXPECTED_ITER34_FLAGS.items():
        assert k in st.flags, f"missing expected iter34 flag {k}"
        if isinstance(expected, float):
            assert float(st.flags[k]) == pytest.approx(expected), f"mismatch for {k}: {st.flags[k]} != {expected}"
        else:
            assert st.flags[k] == expected, f"mismatch for {k}: {st.flags[k]!r} != {expected!r}"

    parser = train_uni_v2.build_arg_parser()

    # Verify backwards-compatible defaults when new JIT flags are omitted
    defaults = parser.parse_args([])
    assert defaults.online_jit_render_timeout_sec == pytest.approx(40.0)
    assert defaults.online_jit_v64_perturb is False
    assert defaults.online_jit_sym_perturb_prob == 0.0
    assert defaults.online_jit_cutmix_prob == 0.0
    assert defaults.online_jit_deficit_json == ""

    # Verify every emitted flag on both local and colab_a100_80 parses cleanly with zero unknown args
    for plat in ("local", "colab_a100_80"):
        cmd, _warns = iter_recipe.build_train_cmd(
            recipe=rec,
            stage="s2_full",
            platform=plat,
            python_exe=sys.executable,
            train_script=str(MVD_DIR / "train_uni_v2.py"),
            out_dir=str(tmp_path / f"out_{plat}"),
        )
        assert cmd[0] == sys.executable
        assert cmd[1] == "-u"
        assert cmd[2].endswith("train_uni_v2.py")
        cli_args = cmd[3:]
        parsed = parser.parse_args(cli_args)

        assert parsed.online_rust_degrade is True
        assert parsed.online_rust_degrade_prob == pytest.approx(0.55)
        assert parsed.online_rust_degrade_profile_mix == "variance_v5"
        assert parsed.dedup_offline_photos is True
        assert parsed.online_jit_render is True
        assert parsed.online_jit_render_prob == pytest.approx(0.20)
        assert parsed.online_jit_render_workers == 4
        assert parsed.online_jit_render_timeout_sec == pytest.approx(40.0)
        assert parsed.online_jit_render_catalog == r"D:\tmp\symbolic_score_catalog_iter33.jsonl"
        assert parsed.online_jit_v64_perturb is True
        assert parsed.online_jit_sym_perturb_prob == pytest.approx(0.18)
        assert parsed.online_jit_cutmix_prob == pytest.approx(0.12)
        assert parsed.online_jit_deficit_json == r"D:\tmp\iter33_northstar_deficits.json"
        assert parsed.enable_g6_visual_aug is True
        assert parsed.enable_g9_loader_parity is True
        assert parsed.steps == 32000
        assert parsed.muon_lr == pytest.approx(2.0e-4)
        assert parsed.lr == pytest.approx(1.0e-4)
        assert parsed.warmup_steps == 1000
        assert parsed.ema_milestone_steps == "4000,8000,12000,16000,20000,24000,28000,32000"
        assert parsed.keep_ema_milestones == 10
        assert parsed.g11_batch_fda_prob == pytest.approx(0.10)
        assert parsed.g11_local_band_mixstyle_prob == pytest.approx(0.25)
        assert parsed.g11_style_norm_drop_prob == pytest.approx(0.10)
        assert parsed.g11_online_polarity_prob == pytest.approx(0.015)
        assert parsed.g11_enc_patch_drop_prob == pytest.approx(0.05)
        assert parsed.g11_style_adv_weight == pytest.approx(0.02)
        assert parsed.g11_dual_view_prob == pytest.approx(0.08)
        assert parsed.g11_visual_group_dro is True
        assert parsed.online_hpo_every == 1000
        assert parsed.online_hpo_eta == pytest.approx(0.35)
        assert parsed.stream_telemetry_interval == 500
        assert parsed.auto_post_sft_rlvr is True
        assert parsed.post_sft_rlvr_steps == 400
        assert parsed.post_sft_rlvr_lr == pytest.approx(1.0e-5)


def test_enable_v64_perturb_propagates_pool_dispatch_and_verovio(tmp_path: Path) -> None:
    """enable_v64_perturb=True propagates AsyncJitRenderPool -> _worker_loop -> _dispatch_printed_item -> render_verovio_page -> render_verovio_page_v2 -> perturb_verovio_svg."""
    cat_path = tmp_path / "cat.jsonl"
    cat_path.write_text("", encoding="utf-8")

    # 1) AsyncJitRenderPool -> _worker_loop args
    pool = ajr.AsyncJitRenderPool(
        catalog_path=cat_path,
        n_workers=1,
        max_queue_size=4,
        seed=123,
        sym_perturb_prob=0.18,
        cutmix_prob=0.12,
        enable_v64_perturb=True,
        temp_dir=tmp_path / "pool_tmp",
    )
    assert pool.enable_v64_perturb is True
    assert pool.sym_perturb_prob == pytest.approx(0.18)
    assert pool.cutmix_prob == pytest.approx(0.12)

    captured_proc_args: List[Any] = []

    class _DummyProc:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            captured_proc_args.append(kwargs.get("args"))

        def start(self) -> None:
            return None

        def is_alive(self) -> bool:
            return False

        def join(self, timeout: float = 0.0) -> None:
            return None

    try:
        with mock.patch.object(pool._ctx, "Process", side_effect=_DummyProc):
            pool.start()
        assert len(captured_proc_args) == 1
        worker_args = captured_proc_args[0]
        # Last 3 args of _worker_loop: sym_perturb_prob, cutmix_prob, enable_v64_perturb
        assert worker_args[-3] == pytest.approx(0.18)
        assert worker_args[-2] == pytest.approx(0.12)
        assert worker_args[-1] is True
    finally:
        pool.close()

    # 2) _dispatch_printed_item forwards BOTH sym_perturb_prob and enable_v64_perturb on direct + LP/MS fallbacks
    dummy_entry = {"path": str(tmp_path / "dummy.xml"), "work_id": "w1", "source": "test", "era": "19c"}
    seen_calls: List[Dict[str, Any]] = []

    def _rec_vrv(**kwargs: Any) -> Dict[str, Any]:
        seen_calls.append(dict(kwargs))
        return {
            "image_path": str(kwargs["out_png"]),
            "bekern": "<schema:full> clef-G-2 quarter C 4 bar",
            "domain": "printed",
            "renderer": "verovio",
            "work_id": "w1",
            "render_ms": 5.0,
            "meta": {"engraver": "verovio_v2"},
        }

    with (
        mock.patch.object(ajr, "render_verovio_page", side_effect=_rec_vrv),
        mock.patch.object(ajr, "render_lilypond_page", return_value=None),
        mock.patch.object(ajr, "render_musescore_batch", return_value=[]),
    ):
        # Direct Verovio
        it1, fb1 = ajr._dispatch_printed_item(
            rng=random.Random(1),
            printed_weights={"verovio": 1.0},
            vrv_pool=[dummy_entry],
            ms_pool=[dummy_entry],
            ms_buffer=[],
            temp_dir=tmp_path,
            out_png=tmp_path / "d1.png",
            draw_seed=11,
            aser_bin=ajr.DEFAULT_ASER_BIN,
            timeout_sec=5.0,
            sym_perturb_prob=0.18,
            enable_v64_perturb=True,
        )
        assert it1 is not None and fb1 is False

        # LilyPond fallback -> Verovio
        it2, fb2 = ajr._dispatch_printed_item(
            rng=random.Random(2),
            printed_weights={"lilypond": 1.0},
            vrv_pool=[dummy_entry],
            ms_pool=[dummy_entry],
            ms_buffer=[],
            temp_dir=tmp_path,
            out_png=tmp_path / "d2.png",
            draw_seed=22,
            aser_bin=ajr.DEFAULT_ASER_BIN,
            timeout_sec=5.0,
            lp_tools=object(),
            sym_perturb_prob=0.18,
            enable_v64_perturb=True,
        )
        assert it2 is not None and fb2 is True

        # MuseScore fallback -> Verovio
        it3, fb3 = ajr._dispatch_printed_item(
            rng=random.Random(3),
            printed_weights={"musescore": 1.0},
            vrv_pool=[dummy_entry],
            ms_pool=[dummy_entry],
            ms_buffer=[],
            temp_dir=tmp_path,
            out_png=tmp_path / "d3.png",
            draw_seed=33,
            aser_bin=ajr.DEFAULT_ASER_BIN,
            timeout_sec=5.0,
            ms_bin=Path("fake_ms.exe"),
            sym_perturb_prob=0.18,
            enable_v64_perturb=True,
        )
        assert it3 is not None and fb3 is True

    assert len(seen_calls) == 3
    for c in seen_calls:
        assert c.get("sym_perturb_prob") == pytest.approx(0.18)
        assert c.get("enable_v64_perturb") is True

    # 3) render_verovio_page -> jit_verovio.render_verovio_page_v2 (both sym_perturb=0 and >0 branches)
    v2_calls: List[Dict[str, Any]] = []

    def _fake_v2(**kwargs: Any) -> Dict[str, Any]:
        v2_calls.append(dict(kwargs))
        return {
            "image_path": str(kwargs["out_png"]),
            "bekern": "<schema:full> clef-G-2 quarter C 4 bar",
            "domain": "printed",
            "renderer": "verovio",
            "work_id": "w1",
            "render_ms": 5.0,
            "meta": {"engraver": "verovio_v2"},
        }

    with (
        mock.patch.object(jit_verovio, "render_verovio_page_v2", side_effect=_fake_v2),
        mock.patch.object(ajr, "_maybe_apply_sym_perturb", return_value=(dummy_entry, {"applied": False})),
    ):
        ajr.render_verovio_page(
            score_entry=dummy_entry,
            out_png=tmp_path / "r1.png",
            seed=7,
            sym_perturb_prob=0.0,
            enable_v64_perturb=True,
        )
        ajr.render_verovio_page(
            score_entry=dummy_entry,
            out_png=tmp_path / "r2.png",
            seed=8,
            sym_perturb_prob=0.5,
            enable_v64_perturb=True,
        )
    assert len(v2_calls) == 2
    assert v2_calls[0]["enable_v64_perturb"] is True
    assert v2_calls[1]["enable_v64_perturb"] is True

    # 4) jit_verovio.render_verovio_page_v2 -> jit_svg_perturb.perturb_verovio_svg
    tiny_xml = tmp_path / "tiny.musicxml"
    tiny_xml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>P</part-name></score-part></part-list>'
        '<part id="P1"><measure number="1"><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note></measure>'
        '<measure number="2"><note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note></measure></part></score-partwise>',
        encoding="utf-8",
    )
    fake_svg = '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="400"><g class="system"><g class="measure"/><g class="measure"/></g></svg>'
    perturb_calls: List[Dict[str, Any]] = []

    def _fake_perturb(**kwargs: Any) -> Any:
        perturb_calls.append(dict(kwargs))
        return kwargs["svg_text"], {"mode": "clean_vector", "micro_v6": {"svg_perturbed": True, "gt_invariance_ok": True}}

    class _FakeToolkit:
        def setOptions(self, opts: Any) -> None:
            return None

        def loadData(self, data: Any) -> bool:
            return True

        def loadFile(self, p: Any) -> bool:
            return True

        def getPageCount(self) -> int:
            return 1

        def renderToSVG(self, p_idx: int) -> str:
            return fake_svg

    fake_vrv_mod = mock.MagicMock()
    fake_vrv_mod.toolkit.return_value = _FakeToolkit()
    valid_bekern = "<schema:full> " + " ".join(["clef-G-2", "quarter", "C", "4", "bar"] * 6)

    with (
        mock.patch.dict(sys.modules, {"verovio": fake_vrv_mod}),
        mock.patch.object(jit_verovio, "_emit_system_bekern_full", return_value=valid_bekern),
        mock.patch.object(jit_verovio, "render_svg_to_rgb_png", return_value=(600, 800)),
        mock.patch.object(jit_svg_perturb, "perturb_verovio_svg", side_effect=_fake_perturb),
    ):
        res = jit_verovio.render_verovio_page_v2(
            score_entry={"path": str(tiny_xml), "work_id": "tiny", "source": "test", "era": "19c"},
            out_png=tmp_path / "tiny_out.png",
            seed=99,
            enable_svg_perturb=True,
            enable_tuplet_rewrite=False,
            enable_v64_perturb=True,
            fonts_root=None,
        )
    assert res is not None
    assert len(perturb_calls) == 1
    assert perturb_calls[0]["enable_v64_perturb"] is True


def test_deficit_jit_controller_passes_weights_to_pool(tmp_path: Path) -> None:
    """DeficitJitController loads deficits.json and passes printed_weights + hw_sim_prob into AsyncJitRenderPool."""
    deficits_path = tmp_path / "deficits.json"
    sample_deficits = {
        "schema": "variance_v63_deficits",
        "renderer_signals": {
            "verovio": 0.10,
            "lilypond": 0.85,
            "musescore": 0.60,
            "hw_sim": 0.75,
        },
        "micro_v6_signals": {"m1_french_beaming": 0.4, "m4_mmrest_style": 0.8},
    }
    deficits_path.write_text(json.dumps(sample_deficits), encoding="utf-8")

    ctrl = DeficitJitController()
    summary = ctrl.update_from_file(deficits_path)
    pool_kwargs = ctrl.get_pool_kwargs()

    assert set(pool_kwargs.keys()) == {"printed_weights", "hw_sim_prob", "micro_v6_weights", "var10_weights"}
    assert set(pool_kwargs["printed_weights"].keys()) == {"verovio", "lilypond", "musescore"}
    assert sum(pool_kwargs["printed_weights"].values()) == pytest.approx(1.0, abs=1e-5)
    assert 0.0 < pool_kwargs["hw_sim_prob"] < 1.0
    assert summary["step"] == 1

    cat_path = tmp_path / "cat.jsonl"
    cat_path.write_text("", encoding="utf-8")
    pool = ajr.AsyncJitRenderPool(
        catalog_path=cat_path,
        n_workers=0,
        max_queue_size=8,
        seed=42,
        enable_v64_perturb=True,
        sym_perturb_prob=0.18,
        cutmix_prob=0.12,
        temp_dir=tmp_path / "deficit_pool_tmp",
        **pool_kwargs,
    )
    try:
        assert pool.printed_weights == pool_kwargs["printed_weights"]
        assert pool.hw_sim_prob == pytest.approx(pool_kwargs["hw_sim_prob"])
        assert pool.enable_v64_perturb is True
        assert pool.sym_perturb_prob == pytest.approx(0.18)
        assert pool.cutmix_prob == pytest.approx(0.12)
    finally:
        pool.close()


def test_cpu_dry_run_with_iter34_flags(tmp_path: Path) -> None:
    """2-step CPU --preset tiny --dry-run with iter34 G6/G9/G11/G10 flags exits cleanly."""
    out_dir = tmp_path / "dry_run_out"
    cmd = [
        sys.executable,
        "-u",
        str(MVD_DIR / "train_uni_v2.py"),
        "--preset",
        "tiny",
        "--dry-run",
        "--device",
        "cpu",
        "--steps",
        "2",
        "--batch-size",
        "2",
        "--grad-accum",
        "1",
        "--seq-len",
        "32",
        "--log-every",
        "1",
        "--out-dir",
        str(out_dir),
        # iter34 G6 / G9 / G11 / G10 / HPO flags
        "--enable-g6-visual-aug",
        "--enable-g9-loader-parity",
        "--g11-batch-fda-prob",
        "0.18",
        "--g11-local-band-mixstyle-prob",
        "0.50",
        "--g11-style-norm-drop-prob",
        "0.15",
        "--g11-online-polarity-prob",
        "0.015",
        "--g11-enc-patch-drop-prob",
        "0.10",
        "--g11-style-adv-weight",
        "0.05",
        "--g11-dual-view-prob",
        "0.15",
        "--g11-visual-group-dro",
        "--online-hpo-every",
        "1000",
        "--online-hpo-eta",
        "0.35",
        "--stream-telemetry-interval",
        "1",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(MVD_DIR.parent.parent),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"CPU dry-run failed with code {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "dry-run" in proc.stdout.lower() or "step" in proc.stdout.lower()


EXPECTED_ITER35_FLAGS: Dict[str, Any] = {
    **EXPECTED_ITER34_FLAGS,
    "--eos-token-loss-weight": 2.5,
    "--online-jit-render-timeout-sec": 40.0,
    "--online-jit-deficit-json": r"D:\tmp\iter34_8k_northstar_deficits.json",
    "--online-rust-degrade-prob": 0.45,
    "--online-rust-degrade-real-prob": 0.40,
}


def test_iter35_recipe_resolves_and_all_flags_parse(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """iter35 s2_full resolves cleanly, carries over iter34 + 2026-12-16 fixes, and parses with zero unknown args."""
    assert "iter35" in iter_recipe.RECIPES
    rec = iter_recipe.get_recipe("iter35")
    assert rec.tag == "iter35"
    assert rec.preset == "v3_rebalanced_140m"

    st = rec.stage("s2_full")
    assert st.steps == 32000
    assert "v6_r2" in st.notes
    assert "--eos-token-loss-weight 2.5" in st.notes
    assert "tail_bar_loop_penalty" in st.notes
    assert "multirest_double_emit_penalty" in st.notes
    assert "sys_count_alignment_penalty" in st.notes
    assert "--no-online-jit-render" in st.notes

    for k, expected in EXPECTED_ITER35_FLAGS.items():
        assert k in st.flags, f"missing expected iter35 flag {k}"
        if isinstance(expected, float):
            assert float(st.flags[k]) == pytest.approx(expected), f"mismatch for {k}: {st.flags[k]} != {expected}"
        else:
            assert st.flags[k] == expected, f"mismatch for {k}: {st.flags[k]!r} != {expected!r}"

    parser = train_uni_v2.build_arg_parser()

    for plat in ("local", "colab_a100_80"):
        cmd, _warns = iter_recipe.build_train_cmd(
            recipe=rec,
            stage="s2_full",
            platform=plat,
            python_exe=sys.executable,
            train_script=str(MVD_DIR / "train_uni_v2.py"),
            out_dir=str(tmp_path / f"out_iter35_{plat}"),
        )
        assert cmd[0] == sys.executable
        assert cmd[1] == "-u"
        assert cmd[2].endswith("train_uni_v2.py")
        parsed = parser.parse_args(cmd[3:])

        assert parsed.eos_token_loss_weight == pytest.approx(2.5)
        assert parsed.online_jit_render_timeout_sec == pytest.approx(40.0)
        assert parsed.online_jit_deficit_json == r"D:\tmp\iter34_8k_northstar_deficits.json"
        assert parsed.steps == 32000
        assert parsed.muon_lr == pytest.approx(2.0e-4)
        assert parsed.lr == pytest.approx(1.0e-4)
        assert parsed.warmup_steps == 1000
        assert parsed.ema_milestone_steps == "4000,8000,12000,16000,20000,24000,28000,32000"
        assert parsed.auto_post_sft_rlvr is True
        assert parsed.post_sft_rlvr_steps == 400
        assert parsed.post_sft_rlvr_lr == pytest.approx(1.0e-5)
        assert parsed.online_rust_degrade is True
        assert parsed.online_rust_degrade_prob == pytest.approx(0.45)
        assert parsed.online_rust_degrade_real_prob == pytest.approx(0.40)
        assert parsed.online_rust_degrade_profile_mix == "variance_v5"
        assert parsed.online_jit_render is True
        assert parsed.online_jit_render_workers == 4
        assert parsed.online_jit_render_prob == pytest.approx(0.20)
        assert parsed.online_jit_v64_perturb is True
        assert parsed.online_jit_sym_perturb_prob == pytest.approx(0.18)
        assert parsed.online_jit_cutmix_prob == pytest.approx(0.12)
        assert parsed.enable_g6_visual_aug is True
        assert parsed.enable_g9_loader_parity is True
        assert parsed.online_hpo_every == 1000

    rc = iter_recipe.main(["--recipe", "iter35", "--stage", "s2_full", "--print-cmd"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "--eos-token-loss-weight 2.5" in out
    assert "--online-jit-render-timeout-sec 40" in out
    assert r"--online-jit-deficit-json D:\tmp\iter34_8k_northstar_deficits.json" in out
    assert "--online-rust-degrade-prob 0.45" in out
    assert "--online-rust-degrade-real-prob 0.4" in out


def test_g10_stream_telemetry_sid_precedence_and_epoch_reset(tmp_path: Path) -> None:
    """Collision-free sid takes precedence over generic work_id/source_stem, and reset_epoch preserves rolling stats."""
    from stream_variance_telemetry import StreamVarianceTelemetry

    out_jsonl = tmp_path / "g10_sid_epoch.jsonl"
    with StreamVarianceTelemetry(
        out_jsonl,
        sample_rate=1.0,
        min_samples=4,
        repeat_cap=2,
        window_size=20000,
    ) as telem:
        # Distinct archival manuscripts sharing generic work_id/source_stem ("p0011") must NOT collide when sid differs.
        for i in range(6):
            train_uni_v2.record_batch_stream_telemetry(
                telem,
                step=i + 1,
                sample_ids=[f"archive_{i}::p0011"],
                domains=["real_hw"],
                batch_meta=[
                    {
                        "source": "rism_hw",
                        "jit_engine": "disk",
                        "jit_fallback": False,
                        "work_id": "p0011",
                        "source_stem": "p0011",
                        "degrade_applied": (i % 2 == 0),
                        "micro_v6": {
                            "schema": "micro_v6",
                            "m0_bracket": "bare" if i % 2 == 0 else "square",
                            "m1_stuck": "only_val",
                        },
                    }
                ],
            )

        snap_distinct = telem.summary()
        assert snap_distinct["unique_sample_uids"] == 6
        assert snap_distinct["max_repeat_count"] == 1
        assert snap_distinct["repeat_cap_violations"] == 0
        assert snap_distinct["window_samples"] == 6
        assert snap_distinct["p_eff"] == pytest.approx(0.5)
        assert "m1_stuck" in snap_distinct["dead_knobs"]

        # Empty sid falls back to work_id -> source_stem.
        for j in range(3):
            train_uni_v2.record_batch_stream_telemetry(
                telem,
                step=10 + j,
                sample_ids=[""],
                domains=["printed"],
                batch_meta=[
                    {
                        "source": "pdmx",
                        "jit_engine": "verovio",
                        "jit_fallback": False,
                        "work_id": "fallback_work",
                        "source_stem": "fallback_stem",
                        "degrade_applied": True,
                    }
                ],
            )
        snap_before_reset = telem.summary()
        assert snap_before_reset["max_repeat_count"] == 3
        assert snap_before_reset["repeat_cap_violations"] == 1
        assert snap_before_reset["window_samples"] == 9
        p_eff_before = snap_before_reset["p_eff"]

        # Micro-epoch reset clears per-epoch repeat counters while preserving the rolling window, p_eff, and dead_knobs.
        telem.reset_epoch()
        snap_after_reset = telem.summary()
        assert snap_after_reset["unique_sample_uids"] == 0
        assert snap_after_reset["max_repeat_count"] == 0
        assert snap_after_reset["repeat_cap_violations"] == 0
        assert snap_after_reset["total_samples"] == 9
        assert snap_after_reset["window_samples"] == 9
        assert snap_after_reset["p_eff"] == pytest.approx(p_eff_before)
        assert "m1_stuck" in snap_after_reset["dead_knobs"]

    # Verify micro-epoch size resolution helper across stratified/raw/unstratified cases.
    class _StratEpoch:
        epoch_size = 3800
        raw_epoch_size = 4096

    class _StratRawOnly:
        raw_epoch_size = 4096

    assert train_uni_v2.resolve_stream_telemetry_epoch_size(_StratEpoch(), [1, 2, 3]) == 3800
    assert train_uni_v2.resolve_stream_telemetry_epoch_size(_StratRawOnly(), [1, 2, 3]) == 4096
    assert train_uni_v2.resolve_stream_telemetry_epoch_size(None, [1, 2, 3, 4, 5]) == 5
    assert train_uni_v2.resolve_stream_telemetry_epoch_size(None, None) == 0


def test_iter35_notes_match_eos_25_and_teacher_drop_step_stripped_without_teacher() -> None:
    rec = iter_recipe.get_recipe("iter35")
    s2 = rec.stage("s2_full")
    assert float(s2.flags["--eos-token-loss-weight"]) == pytest.approx(2.5)
    assert "--eos-token-loss-weight 2.5" in s2.notes
    assert "--eos-token-loss-weight 2.5" in rec.description
    assert "5.0" not in s2.notes
    assert "5.0" not in rec.description

    argv_no_teacher, _ = iter_recipe.build_train_cmd(
        recipe=rec,
        stage="s2_full",
        platform="local",
        python_exe="python",
        train_script="train_uni_v2.py",
        out_dir="OUT",
        teacher_ckpt=None,
        overrides=["--teacher-drop-step=4000"],
    )
    assert "--teacher-drop-step" not in argv_no_teacher

    argv_with_teacher, _ = iter_recipe.build_train_cmd(
        recipe=rec,
        stage="s2_full",
        platform="local",
        python_exe="python",
        train_script="train_uni_v2.py",
        out_dir="OUT",
        teacher_ckpt="teacher.pt",
        overrides=["--teacher-drop-step=4000"],
    )
    assert "--teacher-drop-step" in argv_with_teacher


EXPECTED_ITER36_FLAGS: Dict[str, Any] = {
    **EXPECTED_ITER35_FLAGS,
    "--stratified-preset": "v14_iter30",
    "--max-run-epochs-per-bucket": (
        "real_hw_archival:12,pre_engraved:12,orchestral_8plus:10,"
        "printed_tails_perc_tab:10,real_hw_pseudo:4,neg_control:6"
    ),
    "--online-jit-render-prob": 0.50,
    "--online-jit-render-catalog": r"D:\tmp\symbolic_score_catalog_iter36.jsonl",
    "--online-jit-deficit-json": r"D:\tmp\iter35_16k_northstar_deficits.json",
    "--post-sft-rlvr-steps": 600,
    "--post-sft-rlvr-lr": 1.5e-5,
    "--prefix-corrupt-prob": 0.20,
    "--unlikelihood-weight": 0.15,
    "--reg-cooldown-decay": True,
    "--learnable-task-weights": True,
    "--learnable-router-blend": True,
    "--part-name-drop-prob": 0.15,
    "--online-hpo-arms": "buckets,kd_alpha,kd_prob,tok_dropout,lr_mult,online_rust_degrade_prob",
    "--gear2-cotrain-prob": 0.25,
    "--visual-grounding-loss-weight": 0.05,
    "--lr-coupled-ema": True,
}


def test_rlvr_stage_defaults_reconciled(tmp_path: Path) -> None:
    """Standalone _make_rlvr_stage defaults agree with automatic post-SFT RLVR (temp=0.85, lr=1.5e-5)."""
    parser = train_uni_v2.build_arg_parser()
    for tag, expected_steps in (("iter31_rlvr", 400), ("iter35", 400), ("iter36", 600)):
        rec = iter_recipe.get_recipe(tag)
        rlvr_st = rec.stage("rlvr")
        assert rlvr_st.steps == expected_steps
        assert float(rlvr_st.flags["--rlvr-temp"]) == pytest.approx(0.85)
        assert float(rlvr_st.flags["--lr"]) == pytest.approx(1.5e-5)
        assert float(rlvr_st.flags["--muon-lr"]) == pytest.approx(1.5e-5)

        cmd, _warns = iter_recipe.build_train_cmd(
            recipe=rec,
            stage="rlvr",
            platform="local",
            python_exe=sys.executable,
            train_script=str(MVD_DIR / "train_uni_v2.py"),
            out_dir=str(tmp_path / f"out_{tag}_rlvr"),
        )
        parsed = parser.parse_args(cmd[3:])
        assert parsed.rlvr_grpo is True
        assert parsed.rlvr_temp == pytest.approx(0.85)
        assert parsed.lr == pytest.approx(1.5e-5)
        assert parsed.muon_lr == pytest.approx(1.5e-5)
        assert parsed.steps == expected_steps


def test_iter36_recipe_resolves_and_all_flags_parse(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fix 4: iter36 s2_full inherits iter35, adds NS >= 90 Phase 1 upgrades, and parses cleanly."""
    assert "iter36" in iter_recipe.RECIPES
    rec = iter_recipe.get_recipe("iter36")
    assert rec.tag == "iter36"
    assert rec.preset == "v3_rebalanced_140m"

    st = rec.stage("s2_full")
    assert st.steps == 32000
    assert rec.stage("rlvr").steps == 600

    for k, expected in EXPECTED_ITER36_FLAGS.items():
        assert k in st.flags, f"missing expected iter36 flag {k}"
        if isinstance(expected, float):
            assert float(st.flags[k]) == pytest.approx(expected), f"mismatch for {k}: {st.flags[k]} != {expected}"
        else:
            assert st.flags[k] == expected, f"mismatch for {k}: {st.flags[k]!r} != {expected!r}"

    parser = train_uni_v2.build_arg_parser()

    for plat in ("local", "colab_a100_80", "colab_h100"):
        cmd, _warns = iter_recipe.build_train_cmd(
            recipe=rec,
            stage="s2_full",
            platform=plat,
            python_exe=sys.executable,
            train_script=str(MVD_DIR / "train_uni_v2.py"),
            out_dir=str(tmp_path / f"out_iter36_{plat}"),
        )
        cli_args = list(cmd[3:])
        assert "--prefix-corrupt-prob" in cli_args
        assert "--unlikelihood-weight" in cli_args
        assert "--reg-cooldown-decay" in cli_args
        assert "--learnable-task-weights" in cli_args
        assert "--learnable-router-blend" in cli_args
        assert "--part-name-drop-prob" in cli_args
        assert "--online-hpo-arms" in cli_args

        parsed = parser.parse_args(cli_args)
        assert parsed.stratified_preset == "v14_iter30"
        assert parsed.max_run_epochs_per_bucket == (
            "real_hw_archival:12,pre_engraved:12,orchestral_8plus:10,"
            "printed_tails_perc_tab:10,real_hw_pseudo:4,neg_control:6"
        )
        assert parsed.online_jit_render_prob == pytest.approx(0.50)
        assert parsed.online_jit_render_catalog == r"D:\tmp\symbolic_score_catalog_iter36.jsonl"
        assert parsed.online_jit_deficit_json == r"D:\tmp\iter35_16k_northstar_deficits.json"
        assert parsed.post_sft_rlvr_steps == 600
        assert parsed.post_sft_rlvr_lr == pytest.approx(1.5e-5)
        assert parsed.eos_token_loss_weight == pytest.approx(2.5)
        assert parsed.auto_post_sft_rlvr is True
        assert parsed.reg_cooldown_decay is True
        assert parsed.learnable_task_weights is True
        assert parsed.learnable_router_blend is True
        assert parsed.part_name_drop_prob == pytest.approx(0.15)
        assert parsed.online_hpo_arms == "buckets,kd_alpha,kd_prob,tok_dropout,lr_mult,online_rust_degrade_prob"
        assert parsed.gear2_cotrain_prob == pytest.approx(0.25)
        assert parsed.visual_grounding_loss_weight == pytest.approx(0.05)
        assert parsed.lr_coupled_ema is True
        assert parsed.prefix_corrupt_prob == pytest.approx(0.20)
        assert parsed.unlikelihood_weight == pytest.approx(0.15)

    defaults = parser.parse_args([])
    assert defaults.gear2_cotrain_prob == pytest.approx(0.0)
    assert defaults.visual_grounding_loss_weight == pytest.approx(0.0)
    assert defaults.lr_coupled_ema is False
    assert defaults.learnable_router_blend is False
    assert defaults.part_name_drop_prob == pytest.approx(0.0)
    assert defaults.post_sft_rlvr_lr == pytest.approx(1.5e-5)

    rc = iter_recipe.main(["--recipe", "iter36", "--stage", "s2_full", "--print-cmd"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "--stratified-preset v14_iter30" in out
    assert "--online-jit-render-prob 0.5" in out
    assert "--post-sft-rlvr-steps 600" in out
    assert "--prefix-corrupt-prob 0.2" in out
    assert "--unlikelihood-weight 0.15" in out
    assert "--reg-cooldown-decay" in out
    assert "--learnable-task-weights" in out
    assert "--gear2-cotrain-prob 0.25" in out
    assert "--visual-grounding-loss-weight 0.05" in out
    assert "--lr-coupled-ema" in out
    assert "--online-hpo-arms buckets,kd_alpha,kd_prob,tok_dropout,lr_mult,online_rust_degrade_prob" in out
    assert "real_hw_archival:12,pre_engraved:12,orchestral_8plus:10,printed_tails_perc_tab:10,real_hw_pseudo:4,neg_control:6" in out


def test_queue_depth_jit_throttle_and_deficit_hot_reload(tmp_path: Path) -> None:
    """Queue-depth-aware JIT pop throttle and 1000-step DeficitJitController mtime hot-reload."""
    import os
    import uni_omr

    class _MockDepthPool:
        def __init__(self, q: int, cap: int) -> None:
            self._q = q
            self._cap = cap

        def queue_depth(self, bucket: Any = None) -> Any:
            return self._q, self._cap

    # Formula: min(target_prob, qsize / max(1, 0.25 * max_qsize))
    assert uni_omr.compute_effective_jit_render_prob(0.50, _MockDepthPool(0, 48), "printed") == pytest.approx(0.0)
    assert uni_omr.compute_effective_jit_render_prob(0.50, _MockDepthPool(3, 48), "printed") == pytest.approx(3.0 / 12.0)
    assert uni_omr.compute_effective_jit_render_prob(0.50, _MockDepthPool(6, 48), "printed") == pytest.approx(0.50)
    assert uni_omr.compute_effective_jit_render_prob(0.50, _MockDepthPool(48, 48), "printed") == pytest.approx(0.50)
    # High target_prob=0.80 throttles below 25% capacity
    assert uni_omr.compute_effective_jit_render_prob(0.80, _MockDepthPool(9, 48), "printed") == pytest.approx(9.0 / 12.0)

    # DeficitJitController 1000-step mtime hot-reload
    def_path = tmp_path / "deficits.json"
    cat_path = tmp_path / "cat.jsonl"
    cat_path.write_text("", encoding="utf-8")
    def_v1 = {
        "renderer_signals": {"verovio": 0.1, "lilypond": 0.1, "musescore": 0.1, "hw_sim": 1.0},
    }
    def_path.write_text(json.dumps(def_v1), encoding="utf-8")
    t1 = float(def_path.stat().st_mtime)

    pool = ajr.AsyncJitRenderPool(
        catalog_path=cat_path,
        n_workers=0,
        max_queue_size=16,
        temp_dir=tmp_path / "pool_hot",
    )
    try:
        # Non-multiple of 1000 does not trigger
        ctrl, mt, reloaded = train_uni_v2.maybe_hot_reload_deficit_jit_controller(
            str(def_path), None, pool, None, step=500, check_every=1000
        )
        assert reloaded is False and ctrl is None

        # Step 1000 loads initial file
        ctrl, mt, reloaded = train_uni_v2.maybe_hot_reload_deficit_jit_controller(
            str(def_path), None, pool, None, step=1000, check_every=1000
        )
        assert reloaded is True and ctrl is not None and mt is not None
        hw_prob_v1 = float(pool.hw_sim_prob)
        assert (tmp_path / "pool_hot" / "_hot_weights.json").is_file()

        # Step 2000 with unchanged mtime does NOT reload
        ctrl2, mt2, reloaded2 = train_uni_v2.maybe_hot_reload_deficit_jit_controller(
            str(def_path), ctrl, pool, mt, step=2000, check_every=1000
        )
        assert reloaded2 is False and mt2 == mt

        # Update file with newer mtime -> step 3000 hot-reloads shifted weights
        def_v2 = {
            "renderer_signals": {"verovio": 1.0, "lilypond": 0.8, "musescore": 0.1, "hw_sim": 0.0},
        }
        def_path.write_text(json.dumps(def_v2), encoding="utf-8")
        os.utime(def_path, (t1 + 10.0, t1 + 10.0))

        ctrl3, mt3, reloaded3 = train_uni_v2.maybe_hot_reload_deficit_jit_controller(
            str(def_path), ctrl2, pool, mt2, step=3000, check_every=1000
        )
        assert reloaded3 is True and mt3 is not None and mt3 > mt2
        assert float(pool.hw_sim_prob) < hw_prob_v1
    finally:
        pool.close()


def test_build_post_sft_rlvr_args_skips_unlabeled_companion_and_resets_sft_knobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """build_post_sft_rlvr_args must not overwrite fullpage_manifest with an unlabeled tar index JSONL."""
    # Create an unlabeled tar-index JSONL (0 bekerns, nonexistent relative pages/ paths)
    unlabeled_tar = tmp_path / "rlvr_megacorp_unlabeled_10k.tar"
    unlabeled_jsonl = unlabeled_tar.with_suffix(".jsonl")
    unlabeled_jsonl.write_text(
        json.dumps({"image": "pages/0001.jpg", "source": "imslp"}) + "\n"
        + json.dumps({"image": "pages/0002.jpg", "bekerns": []}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(train_uni_v2, "DEFAULT_POST_SFT_RLVR_TAR", str(unlabeled_tar))
    monkeypatch.setattr(train_uni_v2, "FALLBACK_POST_SFT_RLVR_TAR", str(tmp_path / "missing.tar"))

    orig_manifest = str(tmp_path / "sft_fullpage_manifest.jsonl")
    parser = train_uni_v2.build_arg_parser()
    args = parser.parse_args([
        "--fullpage-manifest", orig_manifest,
        "--prefix-corrupt-prob", "0.20",
        "--reg-cooldown-decay",
        "--out-dir", str(tmp_path / "run"),
    ])

    rlvr_args = train_uni_v2.build_post_sft_rlvr_args(args, tmp_path / "ema.pt")
    assert rlvr_args.fullpage_manifest == orig_manifest
    assert rlvr_args.prefix_corrupt_prob == pytest.approx(0.0)
    assert rlvr_args.reg_cooldown_decay is False
    assert rlvr_args.lr == pytest.approx(1.5e-5)
    assert rlvr_args.muon_lr == pytest.approx(1.5e-5)

    # Now verify that a genuinely labeled companion JSONL with an existing image file IS accepted.
    img_file = tmp_path / "valid_page.png"
    img_file.write_bytes(b"fake-png")
    labeled_tar = tmp_path / "rlvr_labeled.tar"
    labeled_jsonl = labeled_tar.with_suffix(".jsonl")
    labeled_jsonl.write_text(
        json.dumps({"image": str(img_file), "bekerns": ["**kern\t4c"]}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(train_uni_v2, "DEFAULT_POST_SFT_RLVR_TAR", str(labeled_tar))
    rlvr_args_ok = train_uni_v2.build_post_sft_rlvr_args(args, tmp_path / "ema.pt")
    assert rlvr_args_ok.fullpage_manifest == str(labeled_jsonl)


def test_online_hpo_kd_prob_bandit_updates_without_teacher_loss() -> None:
    """When teacher_loss is None (train_uni_v2 default), OnlineHPO still explores & updates kd_prob via bandit."""
    import online_hpo

    ctrl = online_hpo.OnlineHPOController(
        initial_knobs={"kd_prob": 0.45, "kd_alpha": 0.20},
        arms="kd_prob",
    )
    assert "kd_prob" in ctrl.continuous_arms
    assert "kd_prob" in online_hpo.LEGACY_BANDIT_ARMS

    # With kd_active=False, kd_prob must remain untouched
    r0 = ctrl.step(step=500, val_loss=1.50, kd_active=False)
    assert r0["next_trial"] is None
    assert ctrl.knobs["kd_prob"] == pytest.approx(0.45)

    # With kd_active=True and teacher_loss=None, bandit proposes a kd_prob trial
    r1 = ctrl.step(step=1000, val_loss=1.40, kd_active=True)
    assert r1["next_trial"] is not None
    assert r1["next_trial"]["arm"] == "kd_prob"
    assert ctrl.knobs["kd_prob"] != pytest.approx(0.45)

    # Improved val_loss keeps the trial
    trial_val = ctrl.knobs["kd_prob"]
    r2 = ctrl.step(step=2000, val_loss=1.30, kd_active=True)
    assert r2["prev_trial_verdict"] == "keep"
    assert r2["prev_trial"]["final_value"] == pytest.approx(trial_val)


def test_async_jit_renderer_t7_orchestra_aliases_to_t6_large_band_orch() -> None:
    """Catalog rows tagged T7_orchestra / t7_orchestra must receive t6_large_band_orch var10 boost."""
    pool = [
        {"tier": "t1_solo", "era": "19c", "source": "solo"},
        {"tier": "T7_orchestra", "era": "19c", "source": "orch_a"},
        {"tier": "t7_orchestra", "era": "19c", "source": "orch_b"},
    ]
    cdf = ajr._build_var10_catalog_cdf(pool, {"tier:t6_large_band_orch": 1.0})
    assert cdf is not None
    assert len(cdf) == 3
    w0 = cdf[0]
    w1 = cdf[1] - cdf[0]
    w2 = cdf[2] - cdf[1]
    assert w0 == pytest.approx(1.0)
    assert w1 == pytest.approx(4.0)
    assert w2 == pytest.approx(4.0)

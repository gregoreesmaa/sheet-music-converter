#!/usr/bin/env python3
"""CPU-only unit tests for ScoreStroke MIT + jazz_leadsheet wiring in async_jit_renderer.py."""
from __future__ import annotations

import os
from pathlib import Path
import random
import sys
from typing import Any, Dict, List
from unittest import mock

import numpy as np
from PIL import Image
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import async_jit_renderer as ajr  # noqa: E402


def _make_dummy_score(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = tmp_path / "tiny.musicxml"
    p.write_text("<score-partwise version='3.1'></score-partwise>", encoding="utf-8")
    return p


class _FakePart:
    pass


class _FakeParsed:
    parts = [_FakePart()]
    num_measures = 4


def _run_mocked_hwsim_render(
    tmp_path: Path,
    *,
    seed: int,
    draw_idx: int = 0,
    style_override_map: Dict[str, Dict[str, Any]] | None = None,
    scorestroke_prob: float = 0.0,
    scorestroke_blend: float = 0.35,
    jazz_leadsheet_prob: float = 0.0,
    fail_jazz_lookup: bool = False,
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    score_path = _make_dummy_score(tmp_path)
    out_png = tmp_path / f"out_{seed}_{draw_idx}.png"
    captured_styles: List[Dict[str, Any]] = []

    from hw_score_sim import modern_presets, renderer as hw_renderer, styles as hw_styles  # type: ignore

    orig_get_modern = modern_presets.get_modern_preset
    orig_get_style = hw_styles.get_style

    def _fake_get_modern(name: str, *, seed: int | None = None, jitter: bool = False) -> Dict[str, Any]:
        if fail_jazz_lookup and name == "jazz_leadsheet":
            raise KeyError("jazz_leadsheet unavailable in mock older hw-score-sim")
        if style_override_map and name in style_override_map:
            return dict(style_override_map[name])
        return orig_get_modern(name, seed=seed, jitter=jitter)

    def _fake_get_style(name: str) -> Dict[str, Any]:
        if style_override_map and name in style_override_map:
            return dict(style_override_map[name])
        return orig_get_style(name)

    def _fake_render(
        *,
        score_path: Path,
        style_name: Any,
        out_png: Path,
        seed: int,
        page_w: int,
        page_h: int,
        export_train_dir: Path,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        captured_styles.append(dict(style_name) if isinstance(style_name, dict) else {"name": str(style_name)})
        export_train_dir.mkdir(parents=True, exist_ok=True)
        xml_sys = export_train_dir / "sys_0.musicxml"
        xml_sys.write_text("<score-partwise/>", encoding="utf-8")
        arr = np.random.default_rng(int(seed)).integers(200, 255, size=(320, 280, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(out_png)
        return {
            "systems": [{"system_index": 0, "measure_start": 1, "measure_end": 5, "staff_space_px": 10.0}],
            "train_exports": [{"system_index": 0, "musicxml": str(xml_sys)}],
            "handoff_meta": {"era": "20c_21c"},
        }

    fake_bek = (
        "<schema:full> clef-G-2 key+0 time-4-4 "
        "quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar "
        "quarter G 4 quarter A 4 quarter B 4 quarter C 5 bar"
    )
    import hw_score_sim.musescore_compat as mc  # type: ignore

    with (
        mock.patch.object(mc, "parse_score", return_value=_FakeParsed()),
        mock.patch.object(modern_presets, "get_modern_preset", side_effect=_fake_get_modern),
        mock.patch.object(hw_styles, "get_style", side_effect=_fake_get_style),
        mock.patch.object(hw_renderer, "render_score_handwritten", side_effect=_fake_render),
        mock.patch.object(ajr, "_emit_system_bekern_full", return_value=fake_bek),
    ):
        item = ajr.render_hw_sim_page(
            score_entry={"path": str(score_path), "work_id": "w1", "source": "test"},
            out_png=out_png,
            seed=seed,
            draw_idx=draw_idx,
            scorestroke_prob=scorestroke_prob,
            scorestroke_blend=scorestroke_blend,
            jazz_leadsheet_prob=jazz_leadsheet_prob,
        )
    assert item is not None
    return item, captured_styles


def test_default_zero_parity_in_sampler_and_render(tmp_path: Path) -> None:
    era_styles = {"18c": ["baroque_quill_neat"], "19c": ["romantic_pen"], "20c_21c": ["modern_pen"]}
    modern_names = ("modern_pencil_hb", "modern_ballpoint_blue", "modern_tablet_stylus")

    for d_idx in range(40):
        rng_a = random.Random(1000 + d_idx)
        rng_b = random.Random(1000 + d_idx)
        res_a = ajr._sample_hwsim_era_and_style(d_idx, rng_a, era_styles, modern_names)
        res_b = ajr._sample_hwsim_era_and_style(
            d_idx, rng_b, era_styles, modern_names, jazz_leadsheet_prob=0.0
        )
        assert res_a == res_b
        assert res_a[1] != "jazz_leadsheet"
        assert rng_a.random() == rng_b.random()

    # With defaults (0.0), style_obj is untouched and meta records False / 0.0
    item, styles_seen = _run_mocked_hwsim_render(
        tmp_path, seed=42, draw_idx=0, scorestroke_prob=0.0, jazz_leadsheet_prob=0.0
    )
    assert len(styles_seen) == 1
    assert "use_scorestroke_vectors" not in styles_seen[0]
    assert item["meta"]["use_scorestroke_vectors"] is False
    assert item["meta"]["scorestroke_blend"] == 0.0
    assert item["meta"]["jazz_leadsheet"] is False


def test_jazz_leadsheet_prob_one_and_scorestroke_exclusion(tmp_path: Path) -> None:
    era_styles = {"18c": ["baroque_quill_neat"], "19c": ["romantic_pen"], "20c_21c": ["modern_pen"]}
    modern_names = ("modern_pencil_hb", "modern_ballpoint_blue", "modern_tablet_stylus")

    # On 20c_21c draw_idx=0, jazz_leadsheet_prob=1.0 draws jazz_leadsheet (except 6% tablet branch)
    n_jazz = 0
    n_tablet = 0
    for s in range(400):
        era, st, is_mod = ajr._sample_hwsim_era_and_style(
            0, random.Random(s), era_styles, modern_names, jazz_leadsheet_prob=1.0
        )
        assert era == "20c_21c"
        assert is_mod is True
        if st == "jazz_leadsheet":
            n_jazz += 1
        elif st == "modern_tablet_stylus":
            n_tablet += 1
        else:
            pytest.fail(f"Unexpected non-jazz non-tablet style {st!r} at jazz_leadsheet_prob=1.0")
    assert n_jazz >= 350
    assert n_tablet >= 1

    # Non-20c_21c draws (draw_idx=1 -> 19c, draw_idx=3 -> 18c) NEVER draw jazz_leadsheet
    assert ajr._sample_hwsim_era_and_style(1, random.Random(5), era_styles, modern_names, jazz_leadsheet_prob=1.0)[1] == "romantic_pen"
    assert ajr._sample_hwsim_era_and_style(3, random.Random(5), era_styles, modern_names, jazz_leadsheet_prob=1.0)[1] == "baroque_quill_neat"

    # Pick a seed that hits jazz_leadsheet on draw_idx=0; render_hw_sim_page MUST NOT overwrite
    # jazz_leadsheet's built-in preset scorestroke config with scorestroke_blend=0.77
    jazz_seed = next(
        s for s in range(50)
        if ajr._sample_hwsim_era_and_style(
            0, random.Random(s), era_styles, modern_names, jazz_leadsheet_prob=1.0
        )[1] == "jazz_leadsheet"
    )
    item, styles_seen = _run_mocked_hwsim_render(
        tmp_path, seed=jazz_seed, draw_idx=0, scorestroke_prob=1.0, scorestroke_blend=0.77, jazz_leadsheet_prob=1.0
    )
    assert item["meta"]["style_name"] == "jazz_leadsheet"
    assert item["meta"]["jazz_leadsheet"] is True
    assert styles_seen[0].get("scorestroke_blend") != pytest.approx(0.77)
    assert item["meta"]["scorestroke_blend"] == pytest.approx(styles_seen[0].get("scorestroke_blend"))

    # Graceful fallback when older hw-score-sim lacks jazz_leadsheet
    item_fb, _ = _run_mocked_hwsim_render(
        tmp_path / "fb",
        seed=jazz_seed,
        draw_idx=0,
        scorestroke_prob=1.0,
        scorestroke_blend=0.35,
        jazz_leadsheet_prob=1.0,
        fail_jazz_lookup=True,
    )
    assert item_fb["meta"]["style_name"] == "modern_fineliner_jazz"
    assert item_fb["meta"]["jazz_leadsheet"] is False


def test_scorestroke_prob_one_and_exclusions(tmp_path: Path) -> None:
    # 19c historical draw (draw_idx=1) is eligible for ScoreStroke
    item, styles_seen = _run_mocked_hwsim_render(
        tmp_path / "elig", seed=7, draw_idx=1, scorestroke_prob=1.0, scorestroke_blend=0.42
    )
    assert styles_seen[0]["use_scorestroke_vectors"] is True
    assert styles_seen[0]["scorestroke_blend"] == pytest.approx(0.42)
    assert item["meta"]["use_scorestroke_vectors"] is True
    assert item["meta"]["scorestroke_blend"] == pytest.approx(0.42)
    assert item["meta"]["jazz_leadsheet"] is False

    # Tablet, exact_archetype, dense_archival, hairline_ink_mode MUST be excluded even at scorestroke_prob=1.0
    era_styles, modern_names = ajr._build_hwsim_style_pools()
    tablet_seed = next(
        s for s in range(200)
        if ajr._sample_hwsim_era_and_style(0, random.Random(s), era_styles, modern_names)[1] == "modern_tablet_stylus"
    )
    item_tab, styles_tab = _run_mocked_hwsim_render(
        tmp_path / "tab", seed=tablet_seed, draw_idx=0, scorestroke_prob=1.0, scorestroke_blend=0.45
    )
    assert item_tab["meta"]["style_name"] == "modern_tablet_stylus"
    assert item_tab["meta"]["use_scorestroke_vectors"] is False
    assert item_tab["meta"]["scorestroke_blend"] == 0.0
    assert not styles_tab[0].get("use_scorestroke_vectors", False)

    # Check exact_archetype, dense_archival, hairline_ink_mode exclusions on 19c draw_idx=1
    for flag_key, flag_val in (
        ("exact_archetype", True),
        ("dense_archival", True),
        ("hairline_ink_mode", "fine_1px"),
    ):
        _, mod_p = ajr._build_hwsim_style_pools()
        es, _ = ajr._build_hwsim_style_pools()
        _, st_19c, _ = ajr._sample_hwsim_era_and_style(1, random.Random(11), es, mod_p)
        from hw_score_sim.styles import get_style  # type: ignore

        base_st = get_style(st_19c)
        base_st[flag_key] = flag_val
        sub = tmp_path / f"excl_{flag_key}"
        sub.mkdir(parents=True, exist_ok=True)
        it_ex, st_ex = _run_mocked_hwsim_render(
            sub,
            seed=11,
            draw_idx=1,
            style_override_map={st_19c: base_st},
            scorestroke_prob=1.0,
            scorestroke_blend=0.5,
        )
        assert it_ex["meta"]["use_scorestroke_vectors"] is False
        assert it_ex["meta"]["scorestroke_blend"] == 0.0
        assert not st_ex[0].get("use_scorestroke_vectors", False)


def test_pool_and_worker_loop_thread_kwargs(tmp_path: Path) -> None:
    cat = tmp_path / "cat.jsonl"
    cat.write_text("", encoding="utf-8")

    pool = ajr.AsyncJitRenderPool(
        catalog_path=cat,
        n_workers=1,
        temp_dir=tmp_path / "jit_tmp",
        hwsim_scorestroke_prob=0.65,
        hwsim_scorestroke_blend=0.28,
        hwsim_jazz_leadsheet_prob=0.22,
    )
    assert pool.hwsim_scorestroke_prob == pytest.approx(0.65)
    assert pool.hwsim_scorestroke_blend == pytest.approx(0.28)
    assert pool.hwsim_jazz_leadsheet_prob == pytest.approx(0.22)

    spawned: List[Dict[str, Any]] = []

    class _FakeProc:
        def __init__(self, target=None, args=(), kwargs=None, daemon=None, name=None) -> None:
            spawned.append({"target": target, "args": args, "kwargs": dict(kwargs or {})})

        def start(self) -> None:
            pass

        def is_alive(self) -> bool:
            return False

        def join(self, timeout=None) -> None:
            pass

    with mock.patch.object(pool._ctx, "Process", side_effect=_FakeProc):
        pool.start()
    try:
        assert len(spawned) == 1
        kw = spawned[0]["kwargs"]
        assert kw["hwsim_scorestroke_prob"] == pytest.approx(0.65)
        assert kw["hwsim_scorestroke_blend"] == pytest.approx(0.28)
        assert kw["hwsim_jazz_leadsheet_prob"] == pytest.approx(0.22)
    finally:
        pool.close()

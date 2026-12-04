"""CPU-only unit tests for area-budget scaling (--area-budget) and export max_dim=1536."""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import eval_uni_northstar_infer
import eval_uni_suite31
import uni_omr


def test_compute_area_budget_dims_landscape_and_parity():
    # Dense 15-staff landscape (2480x1754) at max_dim=1536 -> 1824x1280 (exact JS parity)
    w, h = uni_omr.compute_area_budget_dims(2480, 1754, max_dim=1536, max_edge=2048, min_max_dim=1280)
    assert (w, h) == (1824, 1280)
    assert w * h <= 1536 * 1536
    assert max(w, h) <= 2048
    assert w % 16 == 0 and h % 16 == 0

    # Small portrait (640x900) upscaled to min_max_dim=1280
    w_s, h_s = uni_omr.compute_area_budget_dims(640, 900, max_dim=1536, max_edge=2048, min_max_dim=1280)
    assert (w_s, h_s) == (912, 1280)
    assert w_s * h_s <= 1536 * 1536

    # Extreme panorama (4000x800) capped at max_edge=2048
    w_p, h_p = uni_omr.compute_area_budget_dims(4000, 800, max_dim=1536, max_edge=2048)
    assert w_p == 2048
    assert w_p * h_p <= 1536 * 1536

    # Square (3000x3000) stays exact 1536x1536
    assert uni_omr.compute_area_budget_dims(3000, 3000, max_dim=1536, max_edge=2048) == (1536, 1536)


def test_resize_fullpage_pil_area_budget_opt_in():
    im_land = Image.new("RGB", (2480, 1754), (255, 255, 255))

    # Default (area_budget=False) preserves bit-identical legacy long-edge scaling
    legacy = uni_omr._resize_fullpage_pil(im_land, fullpage_max_dim=1536, min_max_dim=1280)
    assert legacy.size == (1536, 1088)

    # Opt-in area_budget=True boosts vertical resolution +18% at same pixel budget
    ab = uni_omr._resize_fullpage_pil(
        im_land, fullpage_max_dim=1536, min_max_dim=1280, area_budget=True, max_edge=2048
    )
    assert ab.size == (1824, 1280)
    assert ab.size[0] * ab.size[1] <= 1536 * 1536

    # Low-res upscale under area_budget=True
    im_small = Image.new("RGB", (640, 900), (255, 255, 255))
    ab_small = uni_omr._resize_fullpage_pil(
        im_small, fullpage_max_dim=1536, min_max_dim=1280, area_budget=True, max_edge=2048
    )
    assert ab_small.size == (912, 1280)


def test_eval_cli_flags_default_off():
    ns_default = eval_uni_northstar_infer.build_args(
        ["--ckpt", "dummy.pt", "--manifest", "dummy.jsonl", "--pred-dir", "out"]
    )
    assert ns_default.area_budget is False
    assert ns_default.area_budget_max_edge == 2048

    ns_on = eval_uni_northstar_infer.build_args(
        [
            "--ckpt", "dummy.pt", "--manifest", "dummy.jsonl", "--pred-dir", "out",
            "--area-budget", "--area-budget-max-edge", "1920",
        ]
    )
    assert ns_on.area_budget is True
    assert ns_on.area_budget_max_edge == 1920

    s31_text = (MVD_DIR / "eval_uni_suite31.py").read_text(encoding="utf-8")
    assert '"--area-budget"' in s31_text
    assert '"--area-budget-max-edge"' in s31_text


def test_export_v2_onnx_max_dim_1536():
    src = (MVD_DIR / "export_uni_v2_onnx.py").read_text(encoding="utf-8")
    assert '"max_dim": 1536,' in src

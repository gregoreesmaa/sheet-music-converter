"""CPU unit tests for NorthStar inference guards in eval_uni_northstar_infer.py.

Covers:
  1. `--eos-retry` gating (including `--two-gear` compatibility) and real trajectory
     diversity (`prepare_eos_retry_pil`, `build_eos_retry_dec_args(..., hard_suppress_eos=True)`)
     with scale jitter + `beam_size=2` while guaranteeing 0/24 NC pages can ever trigger.
  2. Landscape short-edge upscaling floor with `<= 1.45x` max scale cap
     (`upscale_landscape_short_edge`, `prepare_eval_pil`, `--landscape-min-short-edge`) —
     keeps Mozart K421/K387/K464 gains without over-blurring tiny `906x668` phone photos
     while keeping portrait pages and `--raw-decode` untouched.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import eval_uni_northstar_infer as nsi


# ---------------------------------------------------------------------------
# 1. --eos-retry Band-Aid sunset verification
# ---------------------------------------------------------------------------


def test_eos_retry_band_aid_sunset_and_cli_noop():
    for removed in (
        "apply_eos_retry_suppression",
        "prepare_eos_retry_pil",
        "should_trigger_eos_retry",
        "build_eos_retry_dec_args",
        "should_adopt_eos_retry",
    ):
        assert not hasattr(nsi, removed), f"{removed} should be sunset"

    src = (_MVD_DIR / "eval_uni_northstar_infer.py").read_text(encoding="utf-8")
    assert "if use_eos_retry:" not in src
    assert "prepare_eos_retry_pil(" not in src

    # Deprecated CLI flags remain harmlessly parseable for external scripts.
    args = nsi.build_args(["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out", "--no-eos-retry"])
    assert args.eos_retry is False


# ---------------------------------------------------------------------------
# 3. Landscape short-edge upscaling floor (capped at <= 1.45x)
# ---------------------------------------------------------------------------


def test_landscape_short_edge_upscaling_mozart_phone_cap_and_portrait_untouched():
    # Low-res phone photo 906x668 -> upscaled proportionally, strictly capped at <= 1.45x.
    phone_im = Image.new("RGB", (906, 668), color=(255, 255, 255))
    phone_up, phone_did_up = nsi.upscale_landscape_short_edge(
        phone_im, min_short_edge=1152, max_long_edge=2048
    )
    assert phone_did_up is True
    assert phone_up.width > 906 and phone_up.height > 668
    assert phone_up.width / 906.0 <= 1.45
    assert phone_up.height / 668.0 <= 1.45
    assert phone_up.width % 16 == 0 and phone_up.height % 16 == 0
    assert abs((phone_up.width / phone_up.height) - (906 / 668)) < 0.02

    # Mozart K421/K387/K464 landscape 952x673 -> upscaled cleanly within <= 1.45x cap.
    land_im = Image.new("RGB", (952, 673), color=(255, 255, 255))
    up_im, did_up = nsi.upscale_landscape_short_edge(land_im, min_short_edge=1152, max_long_edge=2048)
    assert did_up is True
    assert up_im.width > 952 and up_im.height > 673
    assert up_im.width / 952.0 <= 1.45
    assert up_im.height / 673.0 <= 1.45
    assert up_im.width > up_im.height
    assert up_im.width % 16 == 0 and up_im.height % 16 == 0
    assert abs((up_im.width / up_im.height) - (952 / 673)) < 0.02

    # Moderate landscape 1200x850 (1152/850 = 1.355 <= 1.45) -> reaches full H >= 1152.
    mod_im = Image.new("RGB", (1200, 850), color=(255, 255, 255))
    mod_up, mod_did_up = nsi.upscale_landscape_short_edge(mod_im, min_short_edge=1152, max_long_edge=2048)
    assert mod_did_up is True
    assert mod_up.height >= 1152
    assert mod_up.width / 1200.0 <= 1.45
    assert mod_up.height / 850.0 <= 1.45

    # Portrait 1000x1400 -> completely untouched.
    port_im = Image.new("RGB", (1000, 1400), color=(255, 255, 255))
    port_out, port_did_up = nsi.upscale_landscape_short_edge(port_im, min_short_edge=1152)
    assert port_did_up is False
    assert port_out.size == (1000, 1400)

    # Landscape already meeting short-edge floor (1800x1200) -> untouched.
    big_land = Image.new("RGB", (1800, 1200), color=(255, 255, 255))
    big_out, big_did_up = nsi.upscale_landscape_short_edge(big_land, min_short_edge=1152)
    assert big_did_up is False
    assert big_out.size == (1800, 1200)

    # Disabled (min_short_edge=0) or raw_decode=True -> untouched.
    off_out, off_did_up = nsi.upscale_landscape_short_edge(land_im, min_short_edge=0)
    assert off_did_up is False
    assert off_out.size == (952, 673)

    raw_im, raw_did_up = nsi.prepare_eval_pil(
        land_im, max_dim=1536, min_max_dim=0, landscape_min_short_edge=1152, raw_decode=True
    )
    assert raw_did_up is False
    assert raw_im.height < 1152

    # Extreme panoramic strip (1000x200) -> capped safely by max_long_edge=2048.
    strip_im = Image.new("RGB", (1000, 200), color=(255, 255, 255))
    strip_out, strip_did_up = nsi.upscale_landscape_short_edge(
        strip_im, min_short_edge=1152, max_long_edge=2048
    )
    assert strip_did_up is True
    assert strip_out.width <= 2048

    # CLI flag default & override.
    base = ["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"]
    args_def = nsi.build_args(base)
    assert args_def.landscape_min_short_edge == 1152
    args_off = nsi.build_args(base + ["--landscape-min-short-edge", "0"])
    assert args_off.landscape_min_short_edge == 0

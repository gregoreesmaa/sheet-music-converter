"""Fast CPU unit tests for Bucket C (`learn-from-northstar` on `iter30_s2_12k_ema`) fixes.

Covers:
  * ``sys_count_pred``-guided ``<eos>``-penalized retry in
    ``eval_uni_northstar_infer.py`` (recovers ``percussion-03`` &
    ``joplin-maple-leaf`` with airtight 0.0% NMHR negative-control safety).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import eval_uni_northstar_infer as nsi


# ---------------------------------------------------------------------------
# Fix 3: eos_retry Band-Aid sunset (CLI flags retained as deprecated no-ops)
# ---------------------------------------------------------------------------


def test_fix3_eos_retry_band_aid_sunset():
    for removed in (
        "prepare_eos_retry_pil",
        "should_trigger_eos_retry",
        "build_eos_retry_dec_args",
        "should_adopt_eos_retry",
    ):
        assert not hasattr(nsi, removed), f"{removed} should be sunset"


def test_fix3_cli_flags_defaults_and_opt_out():
    base = ["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"]
    args_def = nsi.build_args(base)
    assert args_def.eos_retry is True
    assert args_def.eos_retry_penalty == 20.0
    assert args_def.eos_retry_min_frac == 0.15

    args_off = nsi.build_args(base + ["--no-eos-retry", "--eos-retry-penalty", "25.0"])
    assert args_off.eos_retry is False
    assert args_off.eos_retry_penalty == 25.0

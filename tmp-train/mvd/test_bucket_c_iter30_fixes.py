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
# Fix 3: sys_count_pred-guided <eos>-penalized retry
# ---------------------------------------------------------------------------


def test_fix3_eos_retry_triggers_on_percussion03_and_joplin_maple_leaf():
    # percussion-03: emitted_sys=2 vs sys_count_pred=5.0 (2 < round(5.0)-1 = 4)
    perc03 = {
        "hit_eos": True,
        "emitted_sys": 2,
        "sys_count_pred": 5.0,
        "toks": ["clef-perc", "quarter", "unpitched", "bar", "<sys>", "quarter", "unpitched", "bar"],
    }
    assert nsi.should_trigger_eos_retry(perc03) is True

    # joplin-maple-leaf: emitted_sys=2 vs sys_count_pred=3.26 (2 == floor(3.26)-1 and 0.26 >= 0.15)
    joplin = {
        "hit_eos": True,
        "emitted_sys": 2,
        "sys_count_pred": 3.26,
        "toks": ["clef-G-2", "quarter", "C", "4", "bar", "<sys>", "quarter", "D", "4", "bar"],
    }
    assert nsi.should_trigger_eos_retry(joplin) is True

    # build_eos_retry_dec_args strengthens EOS penalty without mutating original args.
    orig_args = SimpleNamespace(
        suppress_early_eos=True,
        eos_penalty=8.0,
        eos_min_sys_gap=2,
        eos_min_tokens_per_sys=180,
    )
    retry_args = nsi.build_eos_retry_dec_args(orig_args, retry_eos_penalty=20.0)
    assert retry_args.suppress_early_eos is True
    assert retry_args.eos_penalty == 20.0
    assert retry_args.eos_min_sys_gap == 1
    assert retry_args.eos_min_tokens_per_sys == 0
    assert orig_args.eos_penalty == 8.0
    assert orig_args.eos_min_sys_gap == 2


def test_fix3_eos_retry_nc_safety_zero_nmhr():
    # 1) Clean NC abstention (0.0% NMHR invariant): NEVER trigger, even if sys_count_pred is noisy!
    for noisy_pred in (0.0, 0.05, 2.5, 4.8):
        nc_empty = {
            "hit_eos": True,
            "emitted_sys": 0,
            "sys_count_pred": noisy_pred,
            "toks": [],
        }
        assert nsi.should_trigger_eos_retry(nc_empty) is False

    # 2) Rest-only / note-less page NEVER triggers retry.
    rest_only = {
        "hit_eos": True,
        "emitted_sys": 1,
        "sys_count_pred": 4.0,
        "toks": ["clef-G-2", "key+0", "time-4-4", "bar-rest", "bar"],
    }
    assert nsi.should_trigger_eos_retry(rest_only) is False

    # 3) Borderline 2-system page (2 vs 2.60) does NOT trigger.
    borderline = {
        "hit_eos": True,
        "emitted_sys": 2,
        "sys_count_pred": 2.60,
        "toks": ["clef-G-2", "quarter", "C", "4", "bar", "<sys>", "quarter", "D", "4", "bar"],
    }
    assert nsi.should_trigger_eos_retry(borderline) is False

    # 4) Low fractional confidence above floor (2 vs 3.05, frac=0.05 < 0.15) does NOT trigger.
    low_conf = {
        "hit_eos": True,
        "emitted_sys": 2,
        "sys_count_pred": 3.05,
        "toks": ["clef-G-2", "quarter", "C", "4", "bar", "<sys>", "quarter", "D", "4", "bar"],
    }
    assert nsi.should_trigger_eos_retry(low_conf) is False

    # 5) Already truncated (hit_eos=False) does NOT trigger.
    trunc = {
        "hit_eos": False,
        "emitted_sys": 2,
        "sys_count_pred": 5.0,
        "toks": ["clef-G-2", "quarter", "C", "4", "bar", "<sys>", "quarter", "D", "4", "bar"],
    }
    assert nsi.should_trigger_eos_retry(trunc) is False


def test_fix3_eos_retry_adoption_gate():
    orig = {
        "hit_eos": True,
        "emitted_sys": 2,
        "sys_count_pred": 3.26,
        "toks": ["quarter", "C", "4", "bar", "<sys>", "quarter", "D", "4", "bar"],
    }

    # Clean recovery (3 systems, more notes, hit_eos=True) -> ADOPTED.
    good_retry = {
        "hit_eos": True,
        "emitted_sys": 3,
        "toks": orig["toks"] + ["<sys>", "quarter", "E", "4", "bar"],
    }
    assert nsi.should_adopt_eos_retry(orig, good_retry) is True

    # Max-len truncation (hit_eos=False) -> REJECTED.
    trunc_retry = dict(good_retry, hit_eos=False)
    assert nsi.should_adopt_eos_retry(orig, trunc_retry) is False

    # Pure-rest extra system (zero new notes) -> REJECTED.
    rest_retry = {
        "hit_eos": True,
        "emitted_sys": 3,
        "toks": orig["toks"] + ["<sys>", "bar-rest", "bar"],
    }
    assert nsi.should_adopt_eos_retry(orig, rest_retry) is False

    # System explosion (9 systems vs ceil(3.26)+1 = 5) -> REJECTED.
    exploded_retry = {
        "hit_eos": True,
        "emitted_sys": 9,
        "toks": orig["toks"] + ["<sys>", "quarter", "E", "4", "bar"] * 7,
    }
    assert nsi.should_adopt_eos_retry(orig, exploded_retry) is False

    # Same system count (no recovery) -> REJECTED.
    same_sys_retry = {
        "hit_eos": True,
        "emitted_sys": 2,
        "toks": orig["toks"] + ["quarter", "E", "4", "bar"],
    }
    assert nsi.should_adopt_eos_retry(orig, same_sys_retry) is False


def test_fix3_cli_flags_defaults_and_opt_out():
    base = ["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"]
    args_def = nsi.build_args(base)
    assert args_def.eos_retry is True
    assert args_def.eos_retry_penalty == 20.0
    assert args_def.eos_retry_min_frac == 0.15

    args_off = nsi.build_args(base + ["--no-eos-retry", "--eos-retry-penalty", "25.0"])
    assert args_off.eos_retry is False
    assert args_off.eos_retry_penalty == 25.0

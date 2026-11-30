"""CPU tests for the reusable milestone watcher helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import watch_milestones as W


def test_configure_prefix_regex():
    W.configure(run_tag="iter15p", hf_prefix="checkpoints/x/milestones/")
    m = W._MILESTONE_FILE_RE.match("checkpoints/x/milestones/step_064000_ema.pt")
    assert m and m.group(2) == "064000"
    assert not W._MILESTONE_FILE_RE.match("checkpoints/iter15_pro200m_64k/milestones/step_001_ema.pt")


def test_counters_and_fallback_guard():
    st = {"a": "ok-rust", "b": "ok-rust", "c": "ok-py-fallback", "d": "neg-gate:blank", "e": "infer-err:X"}
    c = W.conversion_counters(st, {"a": {"no_eos": True, "truncated": True, "rest_bar_excess": 2}, "b": {}})
    assert (c["rust"], c["py_fallback"], c["neg_gate"], c["errors"]) == (2, 1, 1, 1)
    assert (c["no_eos"], c["truncated"], c["rest_bar_excess"]) == (1, 1, 2)
    with pytest.raises(RuntimeError):
        W.assert_no_py_fallback(c)
    W.assert_no_py_fallback(c, allow=True)
    W.assert_no_py_fallback({"py_fallback": 0})


def test_bekern_export_falls_back_and_tags(tmp_path):
    class DV:
        @staticmethod
        def bekern_to_musicxml_fallback(toks):
            return "<score-partwise></score-partwise>"

    xml, ok, tag = W._bekern_to_musicxml(
        ["a"], aser_bin=tmp_path / "missing.exe", stem="p", empty_xml="", dv_mod=DV
    )
    assert ok and tag == "ok-py-fallback"
    _, ok2, tag2 = W._bekern_to_musicxml([], aser_bin=tmp_path / "m", stem="p", empty_xml="E", dv_mod=DV)
    assert tag2 == "empty-tokens"


def test_parse_args_defaults(tmp_path):
    a = W.parse_args(["--run-tag", "t1", "--hf-prefix", "ck/t1/ms"])
    assert str(a.download_dir).endswith("t1-milestones") and a.leaderboard.name == "milestones.json"

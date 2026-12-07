"""CPU unit tests for eval_uni_northstar_infer.py negative-control abstention & flags."""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import decode_flags as DF
import eval_northstar_runner as ns_runner
import eval_uni_northstar_infer as nsi


def test_is_empty_abstention_distinguishes_empty_from_rest_hallucination():
    assert nsi.is_empty_abstention([]) is True
    assert nsi.is_empty_abstention(["<bos>", "<eos>"]) is True
    assert nsi.is_empty_abstention(["<bos>", "<sys>", "  ", "<eos>"]) is True
    # Rest-only or barline hallucinations must NOT be masked as empty abstention.
    assert nsi.is_empty_abstention(["bar-rest"]) is False
    assert nsi.is_empty_abstention(["<bos>", "bar-rest", "<eos>"]) is False
    assert nsi.is_empty_abstention(["clef-G2", "4c"]) is False


def test_empty_tokens_write_valid_empty_musicxml_with_ok_empty_abstain(tmp_path):
    out_xml = tmp_path / "neg-blank-staff-01.musicxml"
    called = False

    def _boom(_toks):
        nonlocal called
        called = True
        raise AssertionError("exporter should not be called on empty abstention")

    tag = nsi.export_page_musicxml([], out_xml, rust_avail=True, exporter=_boom)
    assert tag == "ok-empty-abstain"
    assert not called
    assert out_xml.is_file()

    xml_text = out_xml.read_text(encoding="utf-8")
    root = ET.fromstring(xml_text)
    assert root.tag == "score-partwise"
    assert root.attrib.get("version") == "3.1"
    assert list(root.iter("note")) == []
    assert list(root.iter("measure")) == []


def test_non_empty_export_statuses_and_failure(tmp_path):
    out_ok = tmp_path / "p_ok.musicxml"
    tag_rust = nsi.export_page_musicxml(
        ["4c"], out_ok, rust_avail=True, exporter=lambda _t: "<score-partwise/>"
    )
    assert tag_rust == "ok-rust"
    assert out_ok.is_file()

    out_py = tmp_path / "p_py.musicxml"
    tag_py = nsi.export_page_musicxml(
        ["4c"], out_py, rust_avail=False, exporter=lambda _t: "<score-partwise/>"
    )
    assert tag_py == "ok-py-fallback"
    assert out_py.is_file()

    out_fail = tmp_path / "p_fail.musicxml"
    tag_fail = nsi.export_page_musicxml(
        ["4c"], out_fail, rust_avail=True, exporter=lambda _t: None
    )
    assert tag_fail == "fail"
    assert not out_fail.exists()


def test_omr_northstar_scores_empty_abstain_as_conclusive_pass(tmp_path):
    if not ns_runner.DEFAULT_NORTHSTAR_ROOT.is_dir():
        pytest.skip("omr-northstar sibling repo not present")

    gt_path = tmp_path / "empty_gt.musicxml"
    gt_path.write_text(ns_runner.EMPTY_VALID_MUSICXML, encoding="utf-8")

    pred_dir = tmp_path / "preds"
    pred_dir.mkdir()
    pred_xml_path = pred_dir / "neg-blank-staff-01.musicxml"
    tag = nsi.export_page_musicxml([], pred_xml_path, rust_avail=True)
    assert tag == "ok-empty-abstain"

    # 1) Direct omr_northstar.cer check
    cer, _cli, _scoring, _stress, _validate = ns_runner._import_northstar(
        ns_runner.DEFAULT_NORTHSTAR_ROOT
    )
    pm = cer.score_musicxml_pair(
        pred_xml_path.read_text(encoding="utf-8"),
        gt_path.read_text(encoding="utf-8"),
        page_id="neg-blank-staff-01",
        work_id="neg-blank-staff-01",
        domain="NC",
        tier="T0",
    )
    assert pm.parseable is True
    assert pm.n_pred == 0
    assert pm.m_pred == 0

    # 2) Full eval_northstar_runner manifest scoring (non-vacuous NC gate!)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "benchmark_version": "1.0.0",
                "split": "dev-v1",
                "pages": [
                    {
                        "page_id": "neg-blank-staff-01",
                        "work_id": "neg-blank-staff-01",
                        "domain": "CDR",
                        "complexity_tier": "T0",
                        "is_negative_control": True,
                        "negative_control_type": "blank_staff",
                        "gt_musicxml": str(gt_path),
                        "image_path": str(tmp_path / "blank.png"),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    report, rows, _ = ns_runner.evaluate_manifest(
        manifest_path=manifest_path,
        pred_dir=pred_dir,
        oracle=False,
        system_name="uni-test",
        strict_validate=False,
        n_boot=10,
    )
    assert len(rows) == 1
    assert rows[0]["parseable"] is True
    assert rows[0]["n_pred"] == 0
    assert rows[0]["m_pred"] == 0
    assert rows[0]["pred_source"] != "missing"
    assert rows[0]["negative_control_passed"] is True

    adv_nc = report["layer2_matrix_and_deltas"]["adversarial_scorecard"]["negative_control"]
    assert adv_nc["n_conclusive"] == 1
    assert adv_nc["n_inconclusive"] == 0
    assert adv_nc["nmhr"] == 0.0
    assert adv_nc["gate_status"] == "PASS"
    assert adv_nc["gate_passed"] is True
    assert "missing_prediction_files" not in report["layer2_matrix_and_deltas"]["adversarial_scorecard"]

    # Top-level nc_gate also agrees cleanly.
    if "nc_gate" in report:
        assert report["nc_gate"]["nmhr"] == 0.0
        assert report["nc_gate"]["nc_pass"] is True


def test_build_ns_flags_summary_marks_rest_bar_excess_unreferenced():
    f1 = DF.decode_flags(hit_eos=True, hyp_toks=["bar-rest", "bar-rest", "4c"])
    f1["rest_bar_excess_unreferenced"] = True
    f2 = DF.decode_flags(hit_eos=True, hyp_toks=[])
    f2["rest_bar_excess_unreferenced"] = True

    summ = nsi.build_ns_flags_summary(
        {"p1": f1, "neg1": f2},
        n_pages=2,
        n_ok_rust=1,
        n_ok_empty=1,
        n_ok_py=0,
        n_fail=0,
        max_len=3584,
    )
    assert summ["n_pages"] == 2
    assert summ["rust"] == 1
    assert summ["empty_abstain"] == 1
    assert summ["py_fallback"] == 0
    assert summ["fail"] == 0
    assert summ["rest_bar_hyp_total"] == 2
    assert summ["rest_bar_excess_total"] == 2
    assert summ["rest_bar_excess_unreferenced"] is True


def test_build_args_max_sys_overrun_default_disabled_and_opt_in():
    base = ["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"]
    args_def = nsi.build_args(base)
    assert args_def.max_sys_overrun is None
    assert nsi.resolve_max_sys_overrun(args_def.max_sys_overrun) is None

    args_en = nsi.build_args(base + ["--max-sys-overrun", "1"])
    assert args_en.max_sys_overrun == 1
    assert nsi.resolve_max_sys_overrun(args_en.max_sys_overrun) == 1

    args_dis = nsi.build_args(base + ["--max-sys-overrun", "-1"])
    assert args_dis.max_sys_overrun == -1
    assert nsi.resolve_max_sys_overrun(args_dis.max_sys_overrun) is None
    assert nsi.resolve_max_sys_overrun(None) is None

    args_zero = nsi.build_args(base + ["--max-sys-overrun", "0"])
    assert nsi.resolve_max_sys_overrun(args_zero.max_sys_overrun) == 0


def test_build_args_max_mem_tokens_and_override_context_manager():
    from types import SimpleNamespace

    base = ["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"]
    args_def = nsi.build_args(base)
    assert args_def.max_mem_tokens is None

    args_over = nsi.build_args(base + ["--max-mem-tokens", "9216", "--mbr-views", "bg_flat,hires"])
    assert args_over.max_mem_tokens == 9216
    assert args_over.mbr_views == "bg_flat,hires"

    # Mock UniOMR v2 model (encoder.router + model.cfg + standalone cfg)
    router = SimpleNamespace(max_mem_tokens=4096, n_bg_summary=16)
    model_cfg = SimpleNamespace(max_mem_tokens=4096)
    standalone_cfg = SimpleNamespace(max_mem_tokens=4096)
    model = SimpleNamespace(encoder=SimpleNamespace(router=router), cfg=model_cfg)

    # No-op when None
    with nsi.override_eval_max_mem_tokens(model, standalone_cfg, None):
        assert router.max_mem_tokens == 4096
        assert model_cfg.max_mem_tokens == 4096
        assert standalone_cfg.max_mem_tokens == 4096

    # Temporarily overrides all three and restores cleanly
    with nsi.override_eval_max_mem_tokens(model, standalone_cfg, 9216):
        assert router.max_mem_tokens == 9216
        assert model_cfg.max_mem_tokens == 9216
        assert standalone_cfg.max_mem_tokens == 9216
    assert router.max_mem_tokens == 4096
    assert model_cfg.max_mem_tokens == 4096
    assert standalone_cfg.max_mem_tokens == 4096

    # Restores cleanly even when an exception is raised inside the block
    with pytest.raises(RuntimeError, match="boom"):
        with nsi.override_eval_max_mem_tokens(model, standalone_cfg, 8192):
            assert router.max_mem_tokens == 8192
            assert model_cfg.max_mem_tokens == 8192
            raise RuntimeError("boom")
    assert router.max_mem_tokens == 4096
    assert model_cfg.max_mem_tokens == 4096
    assert standalone_cfg.max_mem_tokens == 4096


def test_build_ns_flags_summary_records_max_sys_overrun_and_max_mem_tokens():
    f1 = DF.decode_flags(hit_eos=True, hyp_toks=["4c", "4d"])
    summ = nsi.build_ns_flags_summary(
        {"p1": f1},
        n_pages=1,
        n_ok_rust=1,
        n_ok_empty=0,
        n_ok_py=0,
        n_fail=0,
        max_len=4096,
        max_sys_overrun=1,
        max_mem_tokens=9216,
    )
    assert summ["max_sys_overrun"] == 1
    assert summ["max_mem_tokens"] == 9216


def test_export_page_musicxml_unlinks_stale_file_on_fail(tmp_path):
    out_xml = tmp_path / "stale.musicxml"
    out_xml.write_text("<score-partwise/>", encoding="utf-8")
    tag = nsi.export_page_musicxml(
        ["clef-G2", "C", "4", "quarter", "bar"],
        out_xml,
        rust_avail=True,
        exporter=lambda _toks: None,
    )
    assert tag == "fail"
    assert not out_xml.exists(), "Stale out_xml must be unlinked before returning 'fail'"

    # Also test allow_py_fallback=False path when rust returns empty
    out_xml.write_text("<score-partwise/>", encoding="utf-8")
    orig = nsi.bekern_to_musicxml
    try:
        nsi.bekern_to_musicxml = lambda *a, **k: ""
        tag2 = nsi.export_page_musicxml(
            ["clef-G2", "C", "4", "quarter", "bar"],
            out_xml,
            rust_avail=True,
            allow_py_fallback=False,
        )
    finally:
        nsi.bekern_to_musicxml = orig
    assert tag2 == "fail"
    assert not out_xml.exists()


def test_resume_valid_tags_allowlist():
    for allow_py in (False, True):
        valid = {"ok-rust", "ok-empty-abstain"} | ({"ok-py-fallback"} if allow_py else set())
        assert "fail" not in valid
        assert None not in valid
        assert ("ok-py-fallback" in valid) is allow_py

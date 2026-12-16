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
    assert args_def.max_mem_tokens == 8192

    args_zero = nsi.build_args(base + ["--max-mem-tokens", "0"])
    assert args_zero.max_mem_tokens == 0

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


def test_max_mem_tokens_8192_rope2d_forward_and_suite31_default():
    import torch
    import eval_uni_suite31 as E
    import uni_omr_v2

    # Both eval CLIs default to 8192 for dense high-ink HWM headroom.
    assert E.DEFAULT_EVAL_MAX_MEM_TOKENS == 8192
    s31_args = E.build_arg_parser().parse_args(["--ckpt", "dummy.pt"])
    assert s31_args.max_mem_tokens == 8192
    s31_zero = E.build_arg_parser().parse_args(["--ckpt", "dummy.pt", "--max-mem-tokens", "0"])
    assert s31_zero.max_mem_tokens == 0

    # Verify a 6144-configured UniOMRv2Net handles 8192 override cleanly with RoPE2D (no fixed 6144 table).
    cfg = uni_omr_v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=1,
        ffn_mult=2.0,
        axial_ffn_mult=2.0,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        max_mem_tokens=6144,
        n_bg_summary=4,
        mtp_k=2,
    )
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    img = torch.rand(1, 3, 256, 256)
    with nsi.override_eval_max_mem_tokens(model, cfg, 8192), torch.no_grad():
        assert model.encoder.router.max_mem_tokens == 8192
        assert model.cfg.max_mem_tokens == 8192
        assert cfg.max_mem_tokens == 8192
        mem, _, rinfo = model.encode_image(img, return_aux=False)
        assert torch.isfinite(mem[-1]).all()
        assert int(rinfo["n_out"]) <= 8192
    # Directly verify AspectNormalizedRoPE2D supports >6144 (8192) routed tokens with no fixed table
    rope2d = uni_omr_v2.AspectNormalizedRoPE2D(head_dim=16)
    kept_idx = torch.arange(8192, dtype=torch.long).unsqueeze(0)
    cos, sin = rope2d.forward_indexed(kept_idx, grid_hw=(96, 96), n_bg_summary=4, dtype=torch.float32)
    assert cos.shape == (1, 1, 8196, 16)
    assert sin.shape == (1, 1, 8196, 16)
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()
    assert model.encoder.router.max_mem_tokens == 6144
    assert cfg.max_mem_tokens == 6144


def test_export_page_musicxml_rust_empty_after_lenient_nc_guard_vs_note_fallback(tmp_path, monkeypatch):
    from unittest import mock
    import dual_verifier as dv

    empty_shell = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        '  <part-list><score-part id="P1"><part-name>Music</part-name></score-part></part-list>\n'
        '  <part id="P1"></part>\n'
        '</score-partwise>\n'
    )
    fake_exe = tmp_path / "assembly-serialize.exe"
    fake_exe.write_text("", encoding="utf-8")

    def _fake_run(cmd, **_kwargs):
        out_dir = Path(cmd[cmd.index("--out") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "pred.musicxml").write_text(empty_shell, encoding="utf-8")
        return mock.MagicMock(
            returncode=0,
            stderr="warning: pred.txt: lenient decode recovered 1 issue(s) (malformed_headers=1, unclosed_spans=0, orphan_closers=0, skipped_tokens=0)\n",
        )

    monkeypatch.setattr(dv, "find_assembly_serialize_bin", lambda: fake_exe)
    monkeypatch.setattr(dv.subprocess, "run", _fake_run)

    # 1) All-bar-rest NC page: MUST keep empty shell (0 notes/measures) and NOT fall back.
    nc_xml = tmp_path / "nc_blank.musicxml"
    nc_info: dict = {}
    nc_tag = nsi.export_page_musicxml(
        ["clef-G-2", "key+0", "time-4-4", "bar-rest", "bar", "bar-rest", "bar"],
        nc_xml,
        rust_avail=True,
        export_info=nc_info,
        allow_py_fallback=True,
    )
    assert nc_tag == "ok-rust"
    assert nc_info["rust_empty_after_lenient"] is True
    nc_text = nc_xml.read_text(encoding="utf-8")
    assert "<measure" not in nc_text
    assert "<note" not in nc_text

    # 2) Note-bearing page: MUST fall through to Python fallback and preserve notes.
    note_xml = tmp_path / "note_page.musicxml"
    note_info: dict = {}
    note_tag = nsi.export_page_musicxml(
        ["clef-G-2", "key+0", "time-4-4", "quarter", "C", "4", "quarter", "D", "4", "bar"],
        note_xml,
        rust_avail=True,
        export_info=note_info,
        allow_py_fallback=True,
    )
    assert note_tag == "ok-py-fallback"
    assert note_info["rust_empty_after_lenient"] is True
    note_text = note_xml.read_text(encoding="utf-8")
    assert "<measure" in note_text
    assert "<step>C</step>" in note_text
    assert "<step>D</step>" in note_text


def test_build_args_parallel_pipeline_flags_defaults_and_overrides():
    base = ["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"]
    args_def = nsi.build_args(base)
    assert args_def.prefetch_workers == 2
    assert args_def.export_workers == 4
    assert args_def.flags_flush_interval == 10

    args_custom = nsi.build_args(
        base + ["--prefetch-workers", "0", "--export-workers", "0", "--flags-flush-interval", "1"]
    )
    assert args_custom.prefetch_workers == 0
    assert args_custom.export_workers == 0
    assert args_custom.flags_flush_interval == 1


def test_preprocess_page_image_and_export_artifacts_parallel_parity(tmp_path):
    import concurrent.futures
    from types import SimpleNamespace
    import torch
    from PIL import Image

    # Create 4 distinct synthetic RGB pages (portrait + landscape)
    img_paths = []
    for idx, (w, h, color) in enumerate(
        [(200, 300, (245, 245, 240)), (320, 200, (235, 235, 235)), (256, 384, (250, 248, 242)), (400, 240, (240, 242, 244))]
    ):
        p = tmp_path / f"page_{idx}.png"
        Image.new("RGB", (w, h), color=color).save(p)
        img_paths.append(p)

    dec_args = SimpleNamespace(max_dim=512, raw_decode=False)
    pre_kwargs = dict(
        raw_decode=True,
        use_crop_dark_borders=False,
        use_router_pbt=False,
        use_auto_bg_flat=False,
        use_gated_no_dewarp=False,
        use_dewarp_2d_3band=False,
        landscape_min_short_edge=0,
        max_dim=512,
        min_max_dim=0,
        area_budget=False,
        area_budget_max_edge=2048,
        two_gear=False,
        dec_args=dec_args,
        pre_tensor=True,
    )
    seq_bundles = [nsi._preprocess_page_image(p, **pre_kwargs) for p in img_paths]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        par_bundles = list(pool.map(lambda p: nsi._preprocess_page_image(p, **pre_kwargs), img_paths))

    for sb, pb in zip(seq_bundles, par_bundles):
        assert sb["pil_im"].size == pb["pil_im"].size
        assert sb["pil_im"].tobytes() == pb["pil_im"].tobytes()
        assert torch.equal(sb["img_t_cpu"], pb["img_t_cpu"])
        assert sb["pre_meta"] == pb["pre_meta"]
        assert sb["page_dec_args"].max_dim == pb["page_dec_args"].max_dim

    # Verify _export_page_artifacts produces bit-identical MusicXML + OCR JSON + pf in parallel
    seq_dir = tmp_path / "seq_out"
    par_dir = tmp_path / "par_out"
    seq_dir.mkdir()
    par_dir.mkdir()

    sample_cases = [
        ("p_empty", [], []),
        ("p_notes_1", ["clef-G2", "4c"], [{"cls": "title", "orientation_deg": 0}]),
        ("p_notes_2", ["clef-F4", "4d"], [{"cls": "header", "orientation_deg": 90}]),
    ]

    def _fake_exporter(toks):
        return f"<score-partwise><!-- {' '.join(toks)} --></score-partwise>\n"

    seq_res = [
        nsi._export_page_artifacts(
            pid=pid,
            toks_clean=toks,
            out_xml=seq_dir / f"{pid}.musicxml",
            pred_dir=seq_dir,
            rust_avail=True,
            allow_py_fallback=False,
            pf={"base": 1},
            emit_ocr_active=True,
            page_regions=regs,
            exporter=_fake_exporter,
        )
        for pid, toks, regs in sample_cases
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        par_res = list(
            pool.map(
                lambda item: nsi._export_page_artifacts(
                    pid=item[0],
                    toks_clean=item[1],
                    out_xml=par_dir / f"{item[0]}.musicxml",
                    pred_dir=par_dir,
                    rust_avail=True,
                    allow_py_fallback=False,
                    pf={"base": 1},
                    emit_ocr_active=True,
                    page_regions=item[2],
                    exporter=_fake_exporter,
                ),
                sample_cases,
            )
        )

    assert seq_res == par_res
    for pid, _toks, _regs in sample_cases:
        assert (seq_dir / f"{pid}.musicxml").read_text(encoding="utf-8") == (
            par_dir / f"{pid}.musicxml"
        ).read_text(encoding="utf-8")
        assert (seq_dir / "ocr_regions" / f"{pid}.ocr.json").read_text(encoding="utf-8") == (
            par_dir / "ocr_regions" / f"{pid}.ocr.json"
        ).read_text(encoding="utf-8")


def test_decode_view_candidate_pre_tensor_and_inference_mode_parity():
    from types import SimpleNamespace
    import torch
    from PIL import Image
    import eval_uni_suite31 as E
    import uni_omr
    import uni_omr_v2

    torch.manual_seed(7)
    cfg = uni_omr_v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=1,
        ffn_mult=2.0,
        axial_ffn_mult=2.0,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        max_mem_tokens=256,
        n_bg_summary=4,
        mtp_k=2,
    )
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    pil_im = Image.new("RGB", (128, 128), color=(240, 240, 240))
    dec_args = SimpleNamespace(
        max_dim=128,
        min_max_dim=0,
        area_budget=False,
        area_budget_max_edge=256,
        max_len=12,
        use_grammar=True,
        strict_grammar=False,
        use_mtp_spec=True,
        suppress_early_eos=False,
        eos_penalty=8.0,
        eos_min_sys_gap=2,
        eos_min_tokens_per_sys=180,
        all_rest_gate=False,
        all_rest_max_bars=3,
        max_consec_rest_bars=8,
        all_rest_penalty=10.0,
        max_sys_overrun=None,
        soft_sys_overrun_penalty=0.0,
        max_staves_per_measure=None,
        header_staff_cap_margin=1,
        max_in_sys_measure_repeat=3,
        raw_decode=False,
        bar_kv_rewind=False,
        bar_kv_rewind_max_per_page=3,
        bar_kv_rewind_beam=4,
        bar_kv_rewind_max_bar_toks=64,
        bar_kv_rewind_visual_kl=False,
        rewind_visual_kl_thr=None,
    )
    _, _, eos_id, _, _, _ = E._vocab_spec(int(cfg.vocab_size))
    img_t_cpu = uni_omr._pil_to_chw_tensor(pil_im).unsqueeze(0)

    c_direct = nsi._decode_view_candidate(
        view_name="orig",
        pil_im=pil_im,
        model=model,
        cfg=cfg,
        dec_args=dec_args,
        device=torch.device("cpu"),
        eos_id=eos_id,
        all_rest_gate=False,
        compute_logprob=True,
        img_t_cpu=None,
    )
    c_pre = nsi._decode_view_candidate(
        view_name="orig",
        pil_im=pil_im,
        model=model,
        cfg=cfg,
        dec_args=dec_args,
        device=torch.device("cpu"),
        eos_id=eos_id,
        all_rest_gate=False,
        compute_logprob=True,
        img_t_cpu=img_t_cpu,
    )
    assert c_direct["toks"] == c_pre["toks"]
    assert c_direct["hit_eos"] == c_pre["hit_eos"]
    assert c_direct["mean_logprob"] == c_pre["mean_logprob"]


def test_eval_northstar_runner_parallel_workers_bit_exact_parity(tmp_path):
    if not ns_runner.DEFAULT_NORTHSTAR_ROOT.is_dir():
        pytest.skip("omr-northstar sibling repo not present")

    sample_musicxml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        '  <part-list><score-part id="P1"><part-name>Music</part-name></score-part></part-list>\n'
        '  <part id="P1">\n'
        '    <measure number="1">\n'
        '      <attributes><divisions>1</divisions><key><fifths>0</fifths></key>'
        '<time><beats>4</beats><beat-type>4</beat-type></time>'
        '<clef><sign>G</sign><line>2</line></clef></attributes>\n'
        '      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>\n'
        '    </measure>\n'
        '  </part>\n'
        '</score-partwise>\n'
    )
    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "pred"
    gt_dir.mkdir()
    pred_dir.mkdir()

    pages = []
    for idx in range(6):
        pid = f"cdr-p{idx:02d}"
        gt_p = gt_dir / f"{pid}.musicxml"
        gt_p.write_text(sample_musicxml, encoding="utf-8")
        (pred_dir / f"{pid}.musicxml").write_text(sample_musicxml, encoding="utf-8")
        pages.append(
            {
                "page_id": pid,
                "work_id": f"w-{idx}",
                "domain": "CDR",
                "complexity_tier": "T1",
                "is_negative_control": False,
                "gt_musicxml": str(gt_p),
                "image_path": str(tmp_path / f"{pid}.png"),
            }
        )
    # Add two negative controls (one empty MusicXML, one .abstain marker)
    for idx, mode in enumerate(("xml", "abstain")):
        pid = f"nc-p{idx:02d}"
        gt_p = gt_dir / f"{pid}.musicxml"
        gt_p.write_text(ns_runner.EMPTY_VALID_MUSICXML, encoding="utf-8")
        if mode == "xml":
            (pred_dir / f"{pid}.musicxml").write_text(ns_runner.EMPTY_VALID_MUSICXML, encoding="utf-8")
        else:
            (pred_dir / f"{pid}.abstain").write_text("", encoding="utf-8")
        pages.append(
            {
                "page_id": pid,
                "work_id": pid,
                "domain": "CDR",
                "complexity_tier": "T0",
                "is_negative_control": True,
                "negative_control_type": "blank_staff",
                "gt_musicxml": str(gt_p),
                "image_path": str(tmp_path / f"{pid}.png"),
            }
        )

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"benchmark_version": "1.0.0", "split": "dev-v1", "pages": pages}),
        encoding="utf-8",
    )

    rep_seq, rows_seq, sc_seq = ns_runner.evaluate_manifest(
        manifest_path=manifest_path,
        pred_dir=pred_dir,
        oracle=False,
        system_name="parity-test",
        strict_validate=False,
        n_boot=20,
        bootstrap_seed=42,
        workers=1,
    )
    rep_par, rows_par, sc_par = ns_runner.evaluate_manifest(
        manifest_path=manifest_path,
        pred_dir=pred_dir,
        oracle=False,
        system_name="parity-test",
        strict_validate=False,
        n_boot=20,
        bootstrap_seed=42,
        workers=2,
    )
    assert json.dumps(rep_seq, sort_keys=True) == json.dumps(rep_par, sort_keys=True)
    assert json.dumps(rows_seq, sort_keys=True) == json.dumps(rows_par, sort_keys=True)
    assert sc_seq == sc_par


def _make_prose_layout_out(peaks: list[tuple[str, int, int, float]]) -> dict:
    """Build a synthetic ProseLayoutHead output tensor dict with specified (cls, y, x, logit) peaks."""
    import torch
    import prose_layout_head as plh

    hm = torch.full((1, len(plh.PROSE_CLASSES), 8, 8), -10.0)
    boxes = torch.zeros((1, 8, 8, 4))
    orient = torch.zeros((1, 8, 8, 3))
    orient[..., 0] = 5.0
    for cls_name, y, x, logit in peaks:
        c_idx = plh.PROSE_CLASS_TO_IDX[cls_name]
        hm[0, c_idx, y, x] = float(logit)
        boxes[0, y, x] = torch.tensor([0.1, 0.1, 0.5, 0.25])
    return {"heatmap": hm, "boxes_norm": boxes, "orient_logits": orient}


def test_prose_score_thresh_default_072_and_filters_uncalibrated_noise():
    base = ["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"]
    args_def = nsi.build_args(base)
    assert nsi.DEFAULT_PROSE_SCORE_THRESH == pytest.approx(0.72)
    assert args_def.prose_score_thresh == pytest.approx(0.72)

    args_override = nsi.build_args(base + ["--prose-score-thresh", "0.45"])
    assert args_override.prose_score_thresh == pytest.approx(0.45)

    # logit 0.5 -> sigmoid ~0.622 (uncalibrated [0.50-0.70] noise peak)
    # logit 3.0 -> sigmoid ~0.953 (true high-confidence prose peak)
    p_out = _make_prose_layout_out([
        ("title", 1, 2, 0.5),
        ("composer", 2, 5, 3.0),
    ])
    toks = ["clef-G2", "4c"]

    # Default 0.72 suppresses the 0.622 noise peak and retains the 0.953 peak.
    regs_def = nsi.extract_page_ocr_regions({"prose_layout_out": p_out}, tokens=toks)
    assert [r["cls"] for r in regs_def] == ["composer"]

    # Explicit CLI-style lower threshold recovers the 0.622 peak.
    regs_low = nsi.extract_page_ocr_regions(
        {"prose_layout_out": p_out}, tokens=toks, score_thresh=0.50
    )
    assert sorted(r["cls"] for r in regs_low) == ["composer", "title"]


def test_prose_layout_regions_suppressed_on_nc_empty_abstain(tmp_path):
    # Strong >0.95 peak that would otherwise emit a false-positive box on an NC page.
    p_out = _make_prose_layout_out([("title", 1, 2, 4.0)])

    # Gear-1: suppressed on empty / special-only abstention tokens
    assert nsi.extract_page_ocr_regions({"prose_layout_out": p_out}, tokens=[]) == []
    assert (
        nsi.extract_page_ocr_regions(
            {"prose_layout_out": p_out}, tokens=["<bos>", "<sys>", "<eos>"]
        )
        == []
    )

    # Gear-2: suppressed on empty abstention tokens
    gear2_cand = {
        "prose_bands": [
            {"y_range_norm": [0.0, 1.0], "prose_layout_out": p_out},
        ]
    }
    assert nsi.extract_page_ocr_regions(gear2_cand, tokens=[]) == []

    # Musical page with the same head outputs still emits the box.
    music_regs = nsi.extract_page_ocr_regions(
        {"prose_layout_out": p_out}, tokens=["clef-G2", "4c"]
    )
    assert [r["cls"] for r in music_regs] == ["title"]
    music_regs_g2 = nsi.extract_page_ocr_regions(gear2_cand, tokens=["clef-G2", "4c"])
    assert [r["cls"] for r in music_regs_g2] == ["title"]

    # _export_page_artifacts defense-in-depth: ok-empty-abstain clears any pre-supplied regions
    pid, tag, pf_out, eff_regions = nsi._export_page_artifacts(
        pid="nc-prose-01",
        toks_clean=[],
        out_xml=tmp_path / "nc-prose-01.musicxml",
        pred_dir=tmp_path,
        rust_avail=True,
        allow_py_fallback=False,
        pf={},
        emit_ocr_active=True,
        page_regions=[{"cls": "title", "orientation_deg": 0}],
    )
    assert pid == "nc-prose-01"
    assert tag == "ok-empty-abstain"
    assert eff_regions == []
    assert pf_out["ocr_region_count"] == 0
    assert pf_out["ocr_rotated_count"] == 0
    sidecar = json.loads((tmp_path / "ocr_regions" / "nc-prose-01.ocr.json").read_text(encoding="utf-8"))
    assert sidecar["n_regions"] == 0
    assert sidecar["ocr_regions"] == []



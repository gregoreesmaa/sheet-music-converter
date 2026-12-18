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


def test_prose_score_thresh_default_035_and_recovers_all_classes():
    base = ["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"]
    args_def = nsi.build_args(base)
    assert nsi.DEFAULT_PROSE_SCORE_THRESH == pytest.approx(0.35)
    assert args_def.prose_score_thresh == pytest.approx(0.35)

    args_override = nsi.build_args(base + ["--prose-score-thresh", "0.75"])
    assert args_override.prose_score_thresh == pytest.approx(0.75)

    # logit -1.5 -> sigmoid ~0.182 (low-confidence noise, below 0.35)
    # logit  0.5 -> sigmoid ~0.622 (valid calibrated class peak, >= 0.35)
    # logit  3.0 -> sigmoid ~0.953 (high-confidence prose peak, >= 0.35)
    p_out = _make_prose_layout_out([
        ("page_number", 0, 1, -1.5),
        ("title", 1, 2, 0.5),
        ("composer", 2, 5, 3.0),
    ])
    toks = ["clef-G2", "4c"]

    # Default 0.35 suppresses the 0.182 noise peak and retains both 0.622 and 0.953 peaks.
    regs_def = nsi.extract_page_ocr_regions({"prose_layout_out": p_out}, tokens=toks)
    assert sorted(r["cls"] for r in regs_def) == ["composer", "title"]

    # Explicit higher threshold (0.75) suppresses 0.622 and keeps only 0.953.
    regs_high = nsi.extract_page_ocr_regions(
        {"prose_layout_out": p_out}, tokens=toks, score_thresh=0.75
    )
    assert [r["cls"] for r in regs_high] == ["composer"]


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


def test_build_args_ocr_backend_and_conf_thresh_defaults_and_parsing():
    base = ["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"]
    args_def = nsi.build_args(base)
    assert args_def.ocr_backend == "none"
    assert args_def.ocr_conf_thresh == pytest.approx(0.65)

    for backend in ("none", "rapidocr", "trocr", "hybrid"):
        a = nsi.build_args(base + ["--ocr-backend", backend, "--ocr-conf-thresh", "0.78"])
        assert a.ocr_backend == backend
        assert a.ocr_conf_thresh == pytest.approx(0.78)

    with pytest.raises(SystemExit):
        nsi.build_args(base + ["--ocr-backend", "unknown_backend"])


def test_extract_page_ocr_regions_with_sys_y_norms_produces_real_bboxes():
    import torch
    from PIL import Image, ImageDraw
    import ocr_bridge

    toks = [
        "<sys>",
        "clef-G-2",
        "<dir>",
        "@0",
        "dolce",
        "</text_span>",
        "4c",
        "4d",
        "<sys_lyr>",
        "v=1",
        "@0",
        "Hal",
        "lyr-beg",
        "@1",
        "lo",
        "lyr-end",
        "</text_span>",
        "bar",
        "<sys>",
        "clef-G-2",
        "<dir>",
        "@2",
        "espressivo",
        "</text_span>",
        "4e",
        "bar",
    ]
    p_out = _make_prose_layout_out([("title", 0, 4, 3.5)])

    # 1. Explicit sys_y_norms kwarg -> all Layer-3 <dir>/<sys_lyr> spans have non-dummy bboxes
    regs = nsi.extract_page_ocr_regions(
        {"prose_layout_out": p_out},
        tokens=toks,
        sys_y_norms=[0.25, 0.72],
    )
    l3_regs = [r for r in regs if r.get("musical_anchor") is not None]
    assert len(l3_regs) == 3
    for r in l3_regs:
        assert r["is_dummy_bbox"] is False
        assert ocr_bridge.is_dummy_bbox(r["bbox"]) is False
    dir_regs = [r for r in l3_regs if r["cls"] == "verbal_directive_comment"]
    lyr_regs = [r for r in l3_regs if r["cls"] == "lyric_block"]
    assert len(dir_regs) == 2
    assert len(lyr_regs) == 1
    # System-1 directive/lyric near y=0.25, System-2 directive near y=0.72
    assert dir_regs[0]["bbox"][1] < 0.45
    assert dir_regs[1]["bbox"][1] > 0.50
    assert lyr_regs[0]["bbox"][1] > 0.15 and lyr_regs[0]["bbox"][3] < 0.50

    # 2. Works when sys_y_norms is stored in cand["sys_y_norms"] or cand["sys_y"] (Tensor)
    regs_from_cand = nsi.extract_page_ocr_regions(
        {"prose_layout_out": p_out, "sys_y": torch.tensor([[0.25, 0.72]])},
        tokens=toks,
    )
    l3_cand = [r for r in regs_from_cand if r.get("musical_anchor") is not None]
    assert len(l3_cand) == 3
    assert all(r["is_dummy_bbox"] is False for r in l3_cand)

    # 3. Works even when prose_layout_out is absent (legacy checkpoint + sys_y_norms)
    regs_no_head = nsi.extract_page_ocr_regions({}, tokens=toks, sys_y_norms=[0.25, 0.72])
    assert len(regs_no_head) == 3
    assert all(r["is_dummy_bbox"] is False for r in regs_no_head)

    # 4. _estimate_sys_y_norms_from_image detects 2 horizontal staff bands cleanly on CPU
    img = Image.new("RGB", (400, 500), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for y_base in (110, 340):
        for k in range(5):
            draw.line([(35, y_base + k * 8), (365, y_base + k * 8)], fill=(15, 15, 15), width=2)
    est_bands = nsi._estimate_sys_y_norms_from_image(img, n_systems=2)
    assert est_bands is not None and len(est_bands) == 2
    assert 0.18 <= est_bands[0][0] <= 0.25
    assert 0.64 <= est_bands[1][0] <= 0.72


def test_eval_uni_northstar_infer_main_ocr_bridge_mock_and_none_parity(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PIL import Image, ImageDraw
    import eval_uni_suite31 as E
    import ocr_bridge

    # Build 3 synthetic pages: CDR (printed), HWM (handwritten), and NC (empty abstention)
    img_cdr = tmp_path / "p_cdr.png"
    img_hwm = tmp_path / "p_hwm.png"
    img_nc = tmp_path / "p_nc.png"
    for p in (img_cdr, img_hwm):
        im = Image.new("RGB", (400, 500), (255, 255, 255))
        d = ImageDraw.Draw(im)
        for k in range(5):
            d.line([(30, 120 + k * 8), (370, 120 + k * 8)], fill=(15, 15, 15), width=2)
        im.save(p)
    Image.new("RGB", (200, 200), (255, 255, 255)).save(img_nc)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "pages": [
                    {"page_id": "p_cdr", "domain": "CDR", "image_path": str(img_cdr)},
                    {"page_id": "p_hwm", "domain": "HWM", "image_path": str(img_hwm)},
                    {"page_id": "p_nc", "domain": "CDR", "image_path": str(img_nc)},
                ]
            }
        ),
        encoding="utf-8",
    )

    cdr_toks = [
        "<sys>",
        "clef-G-2",
        "<tempo>",
        "@0",
        "Alegro",
        "</text_span>",
        "<dir>",
        "@0",
        "dolc",
        "</text_span>",
        "4c",
        "4d",
        "<sys_lyr>",
        "v=1",
        "@0",
        "Blum",
        "lyr-beg",
        "@1",
        "len",
        "lyr-end",
        "</text_span>",
        "bar",
    ]
    hwm_toks = [
        "<sys>",
        "clef-G-2",
        "<dir>",
        "@0",
        "espres",
        "</text_span>",
        "4e",
        "bar",
    ]

    fake_model = SimpleNamespace(
        encoder=SimpleNamespace(prose_layout_head=object()),
        cfg=SimpleNamespace(vocab_size=265, max_mem_tokens=4096, mode_gate_conf_thresh=0.5),
    )
    fake_cfg = fake_model.cfg
    fake_meta = {"arch": "uni_omr_v2", "step": 4000, "missing_keys": []}
    p_out = _make_prose_layout_out([("title", 0, 4, 3.5)])

    fake_rust = tmp_path / "fake_rust.exe"
    fake_rust.write_text("", encoding="utf-8")
    monkeypatch.setattr(nsi, "find_assembly_serialize_bin", lambda: fake_rust)
    monkeypatch.setattr(E, "load_uni_checkpoint", lambda ckpt, dev: (fake_model, fake_cfg, fake_meta))
    monkeypatch.setattr(E, "apply_raw_decode_overrides", lambda args, model=None: None)
    monkeypatch.setattr(E, "_get_model_router", lambda model: None)
    monkeypatch.setattr(E, "override_router_eval_thr", lambda m, t: nsi.contextlib.nullcontext())
    monkeypatch.setattr(E, "override_router_percentile_border_thr", lambda m, b: nsi.contextlib.nullcontext())
    monkeypatch.setattr(nsi.preprocess_dewarp, "oemer_staffline_vertical_dewarp", lambda im, **kw: (im, {}))

    def _run_with_backend(backend_name: str, pred_sub: str):
        call_idx = {"i": 0}
        exported_tokens: dict[str, list[str]] = {}
        observed_hw_flags: list[bool] = []

        def _fake_decode_cand(**_kw):
            idx = call_idx["i"]
            call_idx["i"] += 1
            if idx == 0:
                toks = list(cdr_toks)
                sys_y = [0.28]
            elif idx == 1:
                toks = list(hwm_toks)
                sys_y = [0.28]
            else:
                toks = []
                sys_y = None
            return {
                "view": "orig",
                "toks": toks,
                "hyp_toks": toks,
                "hit_eos": True,
                "mean_logprob": -0.1,
                "mtp_acc": None,
                "sys_count_pred": 1.0 if toks else 0.0,
                "sys_y_norms": sys_y,
                "rewind_telemetry": None,
                "prose_layout_out": p_out,
                "emitted_sys": 1 if toks else 0,
                "rest_bar_excess": 0,
                "rest_bar_excess_unreferenced": True,
                "pf": {"truncated": False, "no_eos": False, "rest_bar_hyp": 0, "rest_bar_excess": 0},
            }

        def _fake_bekern_to_xml(toks, **_kw):
            key = f"call_{len(exported_tokens)}"
            exported_tokens[key] = list(toks)
            return '<score-partwise version="3.1"><part id="P1"><measure number="1"/></part></score-partwise>'

        class _MockHybrid(ocr_bridge.HybridOCRBackend):
            def __init__(self):
                self._resps = [
                    ("Allegro", 0.96),
                    ("dolce", 0.94),
                    ("Blüm-lein", 0.95),
                    ("espressivo", 0.92),
                ]
                self._k = 0
                self.name = "mock_hybrid"

            def recognize_crop(self, crop_rgb, *, is_handwritten=None, multiline=False):
                observed_hw_flags.append(bool(is_handwritten))
                r = self._resps[min(self._k, len(self._resps) - 1)]
                self._k += 1
                return r

        monkeypatch.setattr(nsi, "_decode_view_candidate", _fake_decode_cand)
        monkeypatch.setattr(nsi, "bekern_to_musicxml", _fake_bekern_to_xml)
        monkeypatch.setattr(
            ocr_bridge,
            "build_ocr_backend",
            lambda name, **kw: None if name == "none" else _MockHybrid(),
        )

        pred_dir = tmp_path / pred_sub
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "eval_uni_northstar_infer.py",
                "--ckpt",
                "dummy.pt",
                "--manifest",
                str(manifest_path),
                "--pred-dir",
                str(pred_dir),
                "--device",
                "cpu",
                "--no-eos-retry",
                "--prefetch-workers",
                "0",
                "--export-workers",
                "0",
                "--ocr-backend",
                backend_name,
                "--ocr-conf-thresh",
                "0.65",
            ],
        )
        rc = nsi.main()
        assert rc == 0
        flags = json.loads((pred_dir / "ns_infer_flags.json").read_text(encoding="utf-8"))
        return exported_tokens, observed_hw_flags, flags

    # 1. --ocr-backend none -> 100% untouched tokens, zero OCR bridge spans replaced
    toks_none, hw_none, flags_none = _run_with_backend("none", "pred_none")
    assert toks_none["call_0"] == cdr_toks
    assert toks_none["call_1"] == hwm_toks
    assert hw_none == []
    assert flags_none["ocr_bridge_backend"] == "none"
    assert flags_none["ocr_bridge_spans_replaced"] == 0
    assert flags_none["ocr_bridge_spans_kept_omr"] == 0
    assert flags_none["ocr_bridge_dummy_bbox_skipped"] == 0
    assert "ocr_bridge" not in flags_none["pages"]["p_cdr"]

    # 2. --ocr-backend hybrid -> replaces UTF-8 payloads upstream of assembly-serialize while keeping @nidx & affixes
    toks_ocr, hw_ocr, flags_ocr = _run_with_backend("hybrid", "pred_hybrid")
    assert toks_ocr["call_0"] == [
        "<sys>",
        "clef-G-2",
        "<tempo>",
        "@0",
        "Allegro",
        "</text_span>",
        "<dir>",
        "@0",
        "dolce",
        "</text_span>",
        "4c",
        "4d",
        "<sys_lyr>",
        "v=1",
        "@0",
        "Blüm",
        "lyr-beg",
        "@1",
        "lein",
        "lyr-end",
        "</text_span>",
        "bar",
    ]
    assert toks_ocr["call_1"] == [
        "<sys>",
        "clef-G-2",
        "<dir>",
        "@0",
        "espressivo",
        "</text_span>",
        "4e",
        "bar",
    ]
    # Inference must NEVER leak manifest GT domain="HWM" into is_handwritten (all spans False)
    assert hw_ocr == [False, False, False, False]
    assert flags_ocr["ocr_bridge_backend"] == "hybrid"
    assert flags_ocr["ocr_bridge_spans_replaced"] == 4
    assert flags_ocr["ocr_bridge_spans_kept_omr"] == 0
    assert flags_ocr["ocr_bridge_dummy_bbox_skipped"] == 0
    assert flags_ocr["ocr_bridge_total_ms"] >= 0.0
    assert flags_ocr["pages"]["p_cdr"]["ocr_bridge"]["ocr_spans_replaced"] == 3
    assert flags_ocr["pages"]["p_hwm"]["ocr_bridge"]["ocr_spans_replaced"] == 1
    assert "ocr_bridge" not in flags_ocr["pages"]["p_nc"]


def test_eval_uni_northstar_infer_real_rapidocr_on_synthetic_score(tmp_path, monkeypatch):
    pytest.importorskip("rapidocr")
    from types import SimpleNamespace
    from PIL import Image, ImageDraw, ImageFont
    import eval_uni_suite31 as E

    # Render a crisp synthetic 1-system score with "Allegro" above the staff where <tempo> bbox lands
    w, h = 600, 600
    im = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    font = None
    for fpath in (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/times.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(fpath).exists():
            try:
                font = ImageFont.truetype(fpath, 34)
                break
            except Exception:
                continue
    if font is None:
        font = ImageFont.load_default()

    # With sys_y_norms=[(0.42, 0.56)], <tempo> bbox sits just above y=0.42 (approx y in [0.34, 0.42], x in [0.06, 0.40])
    draw.text((48, 208), "Allegro", fill=(10, 10, 10), font=font)
    for k in range(5):
        y_line = int(round(h * 0.44)) + k * 14
        draw.line([(40, y_line), (560, y_line)], fill=(15, 15, 15), width=2)

    img_path = tmp_path / "synth_allegro.png"
    im.save(img_path)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"pages": [{"page_id": "p_allegro", "domain": "CDR", "image_path": str(img_path)}]}),
        encoding="utf-8",
    )

    fake_model = SimpleNamespace(
        encoder=SimpleNamespace(prose_layout_head=None),
        cfg=SimpleNamespace(vocab_size=265, max_mem_tokens=4096, mode_gate_conf_thresh=0.5),
    )
    fake_rust = tmp_path / "fake_rust.exe"
    fake_rust.write_text("", encoding="utf-8")

    monkeypatch.setattr(nsi, "find_assembly_serialize_bin", lambda: fake_rust)
    monkeypatch.setattr(E, "load_uni_checkpoint", lambda ckpt, dev: (fake_model, fake_model.cfg, {"arch": "uni_omr_v2", "step": 1, "missing_keys": []}))
    monkeypatch.setattr(E, "apply_raw_decode_overrides", lambda args, model=None: None)
    monkeypatch.setattr(E, "_get_model_router", lambda model: None)
    monkeypatch.setattr(E, "override_router_eval_thr", lambda m, t: nsi.contextlib.nullcontext())
    monkeypatch.setattr(E, "override_router_percentile_border_thr", lambda m, b: nsi.contextlib.nullcontext())
    monkeypatch.setattr(nsi.preprocess_dewarp, "oemer_staffline_vertical_dewarp", lambda img, **kw: (img, {}))

    init_toks = ["<sys>", "clef-G-2", "<tempo>", "@0", "Al1egr0", "</text_span>", "4c", "bar"]
    captured: list[list[str]] = []

    monkeypatch.setattr(
        nsi,
        "_decode_view_candidate",
        lambda **_kw: {
            "view": "orig",
            "toks": list(init_toks),
            "hyp_toks": list(init_toks),
            "hit_eos": True,
            "mean_logprob": -0.1,
            "mtp_acc": None,
            "sys_count_pred": 1.0,
            "sys_y_norms": [(0.42, 0.56)],
            "rewind_telemetry": None,
            "prose_layout_out": None,
            "emitted_sys": 1,
            "rest_bar_excess": 0,
            "rest_bar_excess_unreferenced": True,
            "pf": {"truncated": False, "no_eos": False, "rest_bar_hyp": 0, "rest_bar_excess": 0},
        },
    )
    monkeypatch.setattr(
        nsi,
        "bekern_to_musicxml",
        lambda toks, **_kw: (
            captured.append(list(toks))
            or '<score-partwise version="3.1"><part id="P1"><measure number="1"/></part></score-partwise>'
        ),
    )

    pred_dir = tmp_path / "pred_rapid"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_uni_northstar_infer.py",
            "--ckpt",
            "dummy.pt",
            "--manifest",
            str(manifest_path),
            "--pred-dir",
            str(pred_dir),
            "--device",
            "cpu",
            "--no-eos-retry",
            "--prefetch-workers",
            "0",
            "--export-workers",
            "0",
            "--ocr-backend",
            "rapidocr",
            "--ocr-conf-thresh",
            "0.55",
        ],
    )
    rc = nsi.main()
    assert rc == 0
    assert len(captured) == 1
    assert captured[0][:4] == ["<sys>", "clef-G-2", "<tempo>", "@0"]
    assert captured[0][-3:] == ["</text_span>", "4c", "bar"]
    # Real RapidOCR should recognize "Allegro" from the synthetic score crop and replace "Al1egr0"
    assert "Allegro" in captured[0]
    flags = json.loads((pred_dir / "ns_infer_flags.json").read_text(encoding="utf-8"))
    assert flags["ocr_bridge_backend"] == "rapidocr"
    assert flags["ocr_bridge_spans_replaced"] == 1
    assert flags["ocr_bridge_dummy_bbox_skipped"] == 0


def test_build_args_save_bekern_and_replay_ocr_from_cli_and_validation(tmp_path, monkeypatch):
    base = ["--manifest", "man.json", "--pred-dir", "out"]

    # Default: --save-bekern is None, --replay-ocr-from is None, --ckpt is optional in parser
    a_def = nsi.build_args(base + ["--ckpt", "m.pt"])
    assert a_def.ckpt == "m.pt"
    assert a_def.save_bekern is None
    assert a_def.replay_ocr_from is None
    assert nsi.resolve_save_bekern_path(Path("out"), a_def.save_bekern) is None

    # --save-bekern with no argument resolves to <pred_dir>/decoded_bekern.jsonl (and sharded variant)
    a_auto = nsi.build_args(base + ["--ckpt", "m.pt", "--save-bekern", "--ocr-backend", "none"])
    assert a_auto.save_bekern == nsi.AUTO_SAVE_BEKERN_SENTINEL
    assert nsi.resolve_save_bekern_path(Path("out"), a_auto.save_bekern) == Path("out") / "decoded_bekern.jsonl"
    assert (
        nsi.resolve_save_bekern_path(Path("out"), a_auto.save_bekern, shard_idx=1, num_shards=2)
        == Path("out") / "decoded_bekern.shard1_of_2.jsonl"
    )

    # --save-bekern with explicit path
    explicit_p = str(tmp_path / "custom_bekern.jsonl")
    a_exp = nsi.build_args(base + ["--ckpt", "m.pt", "--save-bekern", explicit_p])
    assert a_exp.save_bekern == explicit_p
    assert nsi.resolve_save_bekern_path(Path("out"), a_exp.save_bekern) == Path(explicit_p)

    # --replay-ocr-from works without --ckpt
    a_rep = nsi.build_args(base + ["--replay-ocr-from", explicit_p, "--ocr-backend", "rapidocr"])
    assert a_rep.ckpt is None
    assert a_rep.replay_ocr_from == explicit_p
    assert a_rep.ocr_backend == "rapidocr"

    # Runtime validation: neither --ckpt nor --replay-ocr-from -> returns 1 cleanly
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval_uni_northstar_infer.py", "--manifest", "man.json", "--pred-dir", str(tmp_path / "p")],
    )
    assert nsi.main() == 1

    # Missing --replay-ocr-from file -> returns 1 cleanly without touching checkpoint loader
    fake_rust = tmp_path / "fake_rust.exe"
    fake_rust.write_text("", encoding="utf-8")
    monkeypatch.setattr(nsi, "find_assembly_serialize_bin", lambda: fake_rust)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_uni_northstar_infer.py",
            "--manifest",
            "man.json",
            "--pred-dir",
            str(tmp_path / "p2"),
            "--replay-ocr-from",
            str(tmp_path / "does_not_exist.jsonl"),
        ],
    )
    assert nsi.main() == 1


def test_save_bekern_and_replay_ocr_from_bit_exact_and_rapidocr_cpu(tmp_path, monkeypatch):
    """End-to-end CPU test: --save-bekern writes pre-OCR JSONL; --replay-ocr-from runs
    without --ckpt, reproduces bit-identical .musicxml under --ocr-backend none, and
    cleanly applies both mock and real RapidOCR under --ocr-backend rapidocr."""
    from types import SimpleNamespace
    from PIL import Image, ImageDraw, ImageFont
    import eval_uni_suite31 as E

    # 1. Build a crisp synthetic score page with "Allegro" above the first staff + a blank NC page
    w, h = 600, 600
    im_score = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(im_score)
    font = None
    for fpath in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(fpath).exists():
            try:
                font = ImageFont.truetype(fpath, 34)
                break
            except Exception:
                continue
    if font is None:
        font = ImageFont.load_default()
    draw.text((48, 208), "Allegro", fill=(10, 10, 10), font=font)
    for k in range(5):
        y_line = int(round(h * 0.44)) + k * 14
        draw.line([(40, y_line), (560, y_line)], fill=(15, 15, 15), width=2)
    score_img_path = tmp_path / "p_allegro.png"
    im_score.save(score_img_path)

    nc_img_path = tmp_path / "neg_blank.png"
    Image.new("RGB", (200, 200), (255, 255, 255)).save(nc_img_path)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "pages": [
                    {"page_id": "p_allegro", "domain": "CDR", "image_path": str(score_img_path)},
                    {"page_id": "neg_blank", "domain": "NC", "image_path": str(nc_img_path)},
                ]
            }
        ),
        encoding="utf-8",
    )

    fake_model = SimpleNamespace(
        encoder=SimpleNamespace(prose_layout_head=None),
        cfg=SimpleNamespace(vocab_size=265, max_mem_tokens=4096, mode_gate_conf_thresh=0.5),
    )
    fake_rust = tmp_path / "fake_rust.exe"
    fake_rust.write_text("", encoding="utf-8")

    monkeypatch.setattr(nsi, "find_assembly_serialize_bin", lambda: fake_rust)
    monkeypatch.setattr(
        E,
        "load_uni_checkpoint",
        lambda ckpt, dev: (fake_model, fake_model.cfg, {"arch": "uni_omr_v2", "step": 1, "missing_keys": []}),
    )
    monkeypatch.setattr(E, "apply_raw_decode_overrides", lambda args, model=None: None)
    monkeypatch.setattr(E, "_get_model_router", lambda model: None)
    monkeypatch.setattr(E, "override_router_eval_thr", lambda m, t: nsi.contextlib.nullcontext())
    monkeypatch.setattr(E, "override_router_percentile_border_thr", lambda m, b: nsi.contextlib.nullcontext())
    monkeypatch.setattr(nsi.preprocess_dewarp, "oemer_staffline_vertical_dewarp", lambda img, **kw: (img, {}))

    init_toks = ["<sys>", "clef-G-2", "<tempo>", "@0", "Al1egr0", "</text_span>", "4c", "bar"]
    decode_calls = {"n": 0}

    def _fake_decode(**_kw):
        idx = decode_calls["n"]
        decode_calls["n"] += 1
        if idx == 0:
            return {
                "view": "orig",
                "toks": list(init_toks),
                "hyp_toks": list(init_toks),
                "hit_eos": True,
                "mean_logprob": -0.1,
                "mtp_acc": None,
                "sys_count_pred": 1.0,
                "sys_y_norms": [(0.42, 0.56)],
                "rewind_telemetry": None,
                "prose_layout_out": None,
                "emitted_sys": 1,
                "rest_bar_excess": 0,
                "rest_bar_excess_unreferenced": True,
                "pf": {"truncated": False, "no_eos": False, "rest_bar_hyp": 0, "rest_bar_excess": 0},
            }
        return {
            "view": "orig",
            "toks": [],
            "hyp_toks": [],
            "hit_eos": True,
            "mean_logprob": -0.01,
            "mtp_acc": None,
            "sys_count_pred": 0.0,
            "sys_y_norms": None,
            "rewind_telemetry": None,
            "prose_layout_out": None,
            "emitted_sys": 0,
            "rest_bar_excess": 0,
            "rest_bar_excess_unreferenced": True,
            "pf": {"truncated": False, "no_eos": False, "rest_bar_hyp": 0, "rest_bar_excess": 0},
        }

    def _deterministic_exporter(toks, **_kw):
        payload = " ".join(toks)
        return f'<score-partwise version="3.1"><work><work-title>{payload}</work-title></work></score-partwise>'

    monkeypatch.setattr(nsi, "_decode_view_candidate", _fake_decode)
    monkeypatch.setattr(nsi, "bekern_to_musicxml", _deterministic_exporter)

    # 2. Initial inference run with --save-bekern (default auto path) and --ocr-backend none
    orig_dir = tmp_path / "orig_none"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_uni_northstar_infer.py",
            "--ckpt",
            "dummy.pt",
            "--manifest",
            str(manifest_path),
            "--pred-dir",
            str(orig_dir),
            "--device",
            "cpu",
            "--no-eos-retry",
            "--prefetch-workers",
            "0",
            "--export-workers",
            "0",
            "--ocr-backend",
            "none",
            "--save-bekern",
        ],
    )
    assert nsi.main() == 0

    bekern_jsonl = orig_dir / "decoded_bekern.jsonl"
    assert bekern_jsonl.is_file()
    rows = nsi.load_bekern_jsonl(bekern_jsonl)
    assert set(rows.keys()) == {"p_allegro", "neg_blank"}
    r_score = rows["p_allegro"]
    assert r_score["domain"] == "CDR"
    assert r_score["toks_clean"] == init_toks
    assert r_score["sys_y_norms"] == [[0.42, 0.56]]
    assert r_score["ocr_regions"] is None
    assert r_score["preprocess_cfg"]["max_dim"] == 1536
    assert r_score["preprocess_cfg"]["dewarp"] is True
    assert "ocr_bridge" not in r_score["pf"]

    r_nc = rows["neg_blank"]
    assert r_nc["domain"] == "NC"
    assert r_nc["toks_clean"] == []
    assert r_nc["ocr_regions"] is None

    # 3. Forbid any checkpoint/model loading during replay!
    def _boom_load(*_a, **_kw):
        raise AssertionError("load_uni_checkpoint must NOT be called during --replay-ocr-from")

    monkeypatch.setattr(E, "load_uni_checkpoint", _boom_load)

    # 4. Replay with --ocr-backend none (no --ckpt, parallel export_workers=2) -> 100% bit-identical .musicxml
    replay_none_dir = tmp_path / "replay_none"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_uni_northstar_infer.py",
            "--manifest",
            str(manifest_path),
            "--pred-dir",
            str(replay_none_dir),
            "--replay-ocr-from",
            str(bekern_jsonl),
            "--ocr-backend",
            "none",
            "--prefetch-workers",
            "0",
            "--export-workers",
            "2",
        ],
    )
    assert nsi.main() == 0
    for pid in ("p_allegro", "neg_blank"):
        assert (replay_none_dir / f"{pid}.musicxml").read_bytes() == (
            orig_dir / f"{pid}.musicxml"
        ).read_bytes()
    assert not (replay_none_dir / "ocr_regions" / "p_allegro.ocr.json").exists()
    assert not (replay_none_dir / "ocr_regions" / "neg_blank.ocr.json").exists()
    flags_none = json.loads((replay_none_dir / "ns_infer_flags.json").read_text(encoding="utf-8"))
    assert flags_none["replay_source"] == str(bekern_jsonl)
    assert flags_none["ocr_bridge_backend"] == "none"
    assert flags_none["rust"] == 1
    assert flags_none["empty_abstain"] == 1

    # 5. Replay with mock OCR backend -> cleanly replaces text span while leaving NC empty abstention untouched
    class _MockOcrBackend:
        name = "mock_rapid"

        def recognize_crop(self, crop, **_kw):
            return ("Presto", 0.99)

    monkeypatch.setattr(nsi.ocr_bridge, "build_ocr_backend", lambda name: _MockOcrBackend())
    replay_mock_dir = tmp_path / "replay_mock"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_uni_northstar_infer.py",
            "--manifest",
            str(manifest_path),
            "--pred-dir",
            str(replay_mock_dir),
            "--replay-ocr-from",
            str(bekern_jsonl),
            "--ocr-backend",
            "rapidocr",
            "--ocr-conf-thresh",
            "0.55",
            "--prefetch-workers",
            "2",
            "--export-workers",
            "2",
        ],
    )
    assert nsi.main() == 0
    mock_xml = (replay_mock_dir / "p_allegro.musicxml").read_text(encoding="utf-8")
    assert "Presto" in mock_xml and "Al1egr0" not in mock_xml
    assert (replay_mock_dir / "neg_blank.musicxml").read_bytes() == (
        orig_dir / "neg_blank.musicxml"
    ).read_bytes()
    flags_mock = json.loads((replay_mock_dir / "ns_infer_flags.json").read_text(encoding="utf-8"))
    assert flags_mock["replay_source"] == str(bekern_jsonl)
    assert flags_mock["ocr_bridge_backend"] == "rapidocr"
    assert flags_mock["ocr_bridge_spans_replaced"] == 1

    # 6. Replay with REAL RapidOCR (when installed) -> recognizes "Allegro" from synthetic score on CPU
    monkeypatch.undo()
    try:
        import rapidocr  # noqa: F401
    except Exception:
        return

    monkeypatch.setattr(nsi, "find_assembly_serialize_bin", lambda: fake_rust)
    monkeypatch.setattr(E, "load_uni_checkpoint", _boom_load)
    monkeypatch.setattr(nsi.preprocess_dewarp, "oemer_staffline_vertical_dewarp", lambda img, **kw: (img, {}))
    monkeypatch.setattr(nsi, "bekern_to_musicxml", _deterministic_exporter)

    replay_rapid_dir = tmp_path / "replay_rapid"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_uni_northstar_infer.py",
            "--manifest",
            str(manifest_path),
            "--pred-dir",
            str(replay_rapid_dir),
            "--replay-ocr-from",
            str(bekern_jsonl),
            "--ocr-backend",
            "rapidocr",
            "--ocr-conf-thresh",
            "0.55",
            "--prefetch-workers",
            "0",
            "--export-workers",
            "2",
        ],
    )
    assert nsi.main() == 0
    rapid_xml = (replay_rapid_dir / "p_allegro.musicxml").read_text(encoding="utf-8")
    assert "Allegro" in rapid_xml
    assert (replay_rapid_dir / "neg_blank.musicxml").read_bytes() == (
        orig_dir / "neg_blank.musicxml"
    ).read_bytes()
    flags_rapid = json.loads((replay_rapid_dir / "ns_infer_flags.json").read_text(encoding="utf-8"))
    assert flags_rapid["replay_source"] == str(bekern_jsonl)
    assert flags_rapid["ocr_bridge_backend"] == "rapidocr"
    assert flags_rapid["ocr_bridge_spans_replaced"] == 1
    assert flags_rapid["ocr_bridge_dummy_bbox_skipped"] == 0


def test_save_bekern_captures_strictly_pre_ocr_tokens_even_when_ocr_active(tmp_path, monkeypatch):
    """When --save-bekern is combined with an active --ocr-backend, saved JSONL rows
    MUST contain raw pre-OCR toks_clean and pf (without ocr_bridge mutations)."""
    from types import SimpleNamespace
    from PIL import Image
    import eval_uni_suite31 as E

    img_path = tmp_path / "p1.png"
    Image.new("RGB", (400, 400), (255, 255, 255)).save(img_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"pages": [{"page_id": "p1", "domain": "CDR", "image_path": str(img_path)}]}),
        encoding="utf-8",
    )

    fake_model = SimpleNamespace(
        encoder=SimpleNamespace(prose_layout_head=None),
        cfg=SimpleNamespace(vocab_size=265, max_mem_tokens=4096, mode_gate_conf_thresh=0.5),
    )
    fake_rust = tmp_path / "fake_rust.exe"
    fake_rust.write_text("", encoding="utf-8")

    class _MockOcr:
        name = "mock"

        def recognize_crop(self, crop, **_kw):
            return ("Vivace", 0.98)

    monkeypatch.setattr(nsi, "find_assembly_serialize_bin", lambda: fake_rust)
    monkeypatch.setattr(
        E,
        "load_uni_checkpoint",
        lambda ckpt, dev: (fake_model, fake_model.cfg, {"arch": "uni_omr_v2", "step": 1, "missing_keys": []}),
    )
    monkeypatch.setattr(E, "apply_raw_decode_overrides", lambda args, model=None: None)
    monkeypatch.setattr(E, "_get_model_router", lambda model: None)
    monkeypatch.setattr(E, "override_router_eval_thr", lambda m, t: nsi.contextlib.nullcontext())
    monkeypatch.setattr(E, "override_router_percentile_border_thr", lambda m, b: nsi.contextlib.nullcontext())
    monkeypatch.setattr(nsi.preprocess_dewarp, "oemer_staffline_vertical_dewarp", lambda img, **kw: (img, {}))
    monkeypatch.setattr(nsi.ocr_bridge, "build_ocr_backend", lambda name: _MockOcr())

    raw_toks = ["<sys>", "clef-G-2", "<tempo>", "@0", "V1vace", "</text_span>", "4c", "bar"]
    monkeypatch.setattr(
        nsi,
        "_decode_view_candidate",
        lambda **_kw: {
            "view": "orig",
            "toks": list(raw_toks),
            "hyp_toks": list(raw_toks),
            "hit_eos": True,
            "mean_logprob": -0.1,
            "mtp_acc": None,
            "sys_count_pred": 1.0,
            "sys_y_norms": [(0.40, 0.55)],
            "rewind_telemetry": None,
            "prose_layout_out": None,
            "emitted_sys": 1,
            "rest_bar_excess": 0,
            "rest_bar_excess_unreferenced": True,
            "pf": {"truncated": False, "no_eos": False, "rest_bar_hyp": 0, "rest_bar_excess": 0},
        },
    )
    monkeypatch.setattr(
        nsi,
        "bekern_to_musicxml",
        lambda toks, **_kw: f'<score-partwise version="3.1"><work><work-title>{" ".join(toks)}</work-title></work></score-partwise>',
    )

    pred_dir = tmp_path / "pred_active"
    explicit_jsonl = tmp_path / "saved" / "pre_ocr.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_uni_northstar_infer.py",
            "--ckpt",
            "dummy.pt",
            "--manifest",
            str(manifest_path),
            "--pred-dir",
            str(pred_dir),
            "--device",
            "cpu",
            "--no-eos-retry",
            "--prefetch-workers",
            "0",
            "--export-workers",
            "0",
            "--ocr-backend",
            "rapidocr",
            "--save-bekern",
            str(explicit_jsonl),
        ],
    )
    assert nsi.main() == 0
    # Exported MusicXML has post-OCR "Vivace"
    assert "Vivace" in (pred_dir / "p1.musicxml").read_text(encoding="utf-8")
    # Saved JSONL has strictly pre-OCR "V1vace" and no ocr_bridge in pf
    saved_rows = nsi.load_bekern_jsonl(explicit_jsonl)
    assert saved_rows["p1"]["toks_clean"] == raw_toks
    assert "ocr_bridge" not in saved_rows["p1"]["pf"]


def test_preprocess_page_image_skips_resize_when_not_pre_tensor(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PIL import Image
    import uni_omr

    img_path = tmp_path / "p_replay.png"
    Image.new("RGB", (600, 800), (255, 255, 255)).save(img_path)

    resize_called = False

    def _boom_resize(*a, **kw):
        nonlocal resize_called
        resize_called = True
        raise AssertionError("_resize_fullpage_pil must be skipped when pre_tensor=False")

    monkeypatch.setattr(uni_omr, "_resize_fullpage_pil", _boom_resize)
    dec_args = SimpleNamespace(max_dim=1536, min_max_dim=1280, area_budget=False, area_budget_max_edge=2048, raw_decode=True)
    out = nsi._preprocess_page_image(
        img_path,
        raw_decode=True,
        use_crop_dark_borders=False,
        use_router_pbt=False,
        use_auto_bg_flat=False,
        use_gated_no_dewarp=False,
        use_dewarp_2d_3band=False,
        landscape_min_short_edge=0,
        max_dim=1536,
        min_max_dim=1280,
        area_budget=False,
        area_budget_max_edge=2048,
        two_gear=False,
        dec_args=dec_args,
        pre_tensor=False,
    )
    assert not resize_called
    assert out["pil_im"] is None
    assert out["img_t_cpu"] is None
    assert out["page_work_rgb"].size == (600, 800)


def test_replay_ocr_no_gt_hwm_leak_and_respects_null_ocr_regions(tmp_path, monkeypatch):
    from PIL import Image
    import ocr_bridge

    img_path = tmp_path / "p_hwm.png"
    Image.new("RGB", (512, 512), (255, 255, 255)).save(img_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "pages": [
                    {"page_id": "p_hwm", "domain": "HWM", "image_path": str(img_path)},
                ]
            }
        ),
        encoding="utf-8",
    )
    bekern_jsonl = tmp_path / "decoded_bekern.jsonl"
    bekern_jsonl.write_text(
        json.dumps(
            {
                "page_id": "p_hwm",
                "domain": "HWM",
                "toks_clean": ["<sys>", "clef-G-2", "<dir>", "@0", "espr", "</text_span>", "4e", "bar"],
                "ocr_regions": None,
                "sys_y_norms": [[0.2, 0.4]],
                "preprocess_cfg": {"raw_decode": True},
                "pf": {},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    observed_hw: list[bool] = []

    class _SpyOCR(ocr_bridge.HybridOCRBackend):
        def __init__(self):
            self.name = "spy_hybrid"

        def recognize_crop(self, crop_rgb, *, is_handwritten=None, multiline=False):
            observed_hw.append(bool(is_handwritten))
            return ("espressivo", 0.95)

    fake_rust = tmp_path / "fake_rust.exe"
    fake_rust.write_text("", encoding="utf-8")
    monkeypatch.setattr(ocr_bridge, "build_ocr_backend", lambda name, **kw: _SpyOCR())
    monkeypatch.setattr(nsi, "find_assembly_serialize_bin", lambda: fake_rust)
    monkeypatch.setattr(
        nsi,
        "bekern_to_musicxml",
        lambda toks, **kw: '<score-partwise version="3.1"><part id="P1"><measure number="1"/></part></score-partwise>',
    )

    pred_dir = tmp_path / "pred_replay"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_uni_northstar_infer.py",
            "--replay-ocr-from",
            str(bekern_jsonl),
            "--manifest",
            str(manifest_path),
            "--pred-dir",
            str(pred_dir),
            "--ocr-backend",
            "hybrid",
            "--prefetch-workers",
            "0",
            "--export-workers",
            "0",
        ],
    )
    assert nsi.main() == 0
    assert observed_hw == [False]
    assert not (pred_dir / "ocr_regions" / "p_hwm.ocr.json").exists()


def test_replay_ocr_none_strips_cached_sys_lyr_words(tmp_path, monkeypatch):
    from PIL import Image

    img_path = tmp_path / "p_lyr.png"
    Image.new("RGB", (256, 256), (255, 255, 255)).save(img_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"pages": [{"page_id": "p_lyr", "domain": "CDR", "image_path": str(img_path)}]}),
        encoding="utf-8",
    )
    bekern_jsonl = tmp_path / "decoded_bekern.jsonl"
    bekern_jsonl.write_text(
        json.dumps(
            {
                "page_id": "p_lyr",
                "domain": "CDR",
                "toks_clean": [
                    "<schema:full>",
                    "<sys>",
                    "clef-G-2",
                    "quarter", "C", "4",
                    "<dir>", "@0", "dolce", "</text_span>",
                    "<sys_lyr>", "v1", "@0", "CachedWord", "lyr-beg", "@1", "Leak", "lyr-end", "</text_span>",
                    "bar",
                ],
                "ocr_regions": None,
                "sys_y_norms": [[0.2, 0.4]],
                "preprocess_cfg": {"raw_decode": True},
                "pf": {},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    exported_toks: list[list[str]] = []
    fake_rust = tmp_path / "fake_rust.exe"
    fake_rust.write_text("", encoding="utf-8")
    monkeypatch.setattr(nsi, "find_assembly_serialize_bin", lambda: fake_rust)

    def _capture_export(toks, **kw):
        exported_toks.append(list(toks))
        return '<score-partwise version="3.1"><part id="P1"><measure number="1"/></part></score-partwise>'

    monkeypatch.setattr(nsi, "bekern_to_musicxml", _capture_export)

    pred_dir = tmp_path / "pred_replay_none"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_uni_northstar_infer.py",
            "--replay-ocr-from",
            str(bekern_jsonl),
            "--manifest",
            str(manifest_path),
            "--pred-dir",
            str(pred_dir),
            "--ocr-backend",
            "none",
            "--prefetch-workers",
            "0",
            "--export-workers",
            "0",
        ],
    )
    assert nsi.main() == 0
    assert len(exported_toks) == 1
    assert "CachedWord" not in exported_toks[0]
    assert "Leak" not in exported_toks[0]
    assert exported_toks[0] == [
        "<schema:full>",
        "<sys>",
        "clef-G-2",
        "quarter", "C", "4",
        "<dir>", "@0", "dolce", "</text_span>",
        "<sys_lyr>", "v=1", "@0", "lyr-beg", "@1", "lyr-end", "</text_span>",
        "bar",
    ]


def test_hybrid_paddleocr_vl_cli_and_decoupled_post_decode_pass(tmp_path, monkeypatch):
    """--ocr-backend hybrid --ocr-tier2 paddleocr_vl parses cleanly, builds PaddleOCRVLBackend
    lazy-loaded, and runs in a decoupled post-decode pass AFTER UniOMR model is deleted so
    UniOMR and PaddleOCR-VL never co-reside in VRAM.
    """
    from types import SimpleNamespace
    from PIL import Image, ImageDraw
    import eval_uni_suite31 as E
    import ocr_bridge

    base = ["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"]
    args_vl = nsi.build_args(base + ["--ocr-backend", "hybrid", "--ocr-tier2", "paddleocr_vl"])
    assert args_vl.ocr_backend == "hybrid"
    assert args_vl.ocr_tier2 == "paddleocr_vl"
    assert nsi._is_decoupled_ocr_backend(args_vl.ocr_backend, args_vl.ocr_tier2) is True
    assert nsi._is_decoupled_ocr_backend("hybrid", "trocr") is False
    assert nsi._is_decoupled_ocr_backend("paddleocr_vl", "trocr") is True

    built = nsi._build_ocr_backend_from_args(args_vl, device_str="cpu")
    assert isinstance(built, ocr_bridge.HybridOCRBackend)
    assert isinstance(built.tier2, ocr_bridge.PaddleOCRVLBackend)
    assert built.tier2.device == "cpu"
    assert len(ocr_bridge._PADDLEOCR_VL_MODELS) == 0

    # End-to-end ordering test: decode ALL pages first, delete model, THEN build & run OCR + unload.
    img1 = tmp_path / "p1.png"
    img2 = tmp_path / "p2.png"
    for p in (img1, img2):
        im = Image.new("RGB", (400, 500), (255, 255, 255))
        d = ImageDraw.Draw(im)
        for k in range(5):
            d.line([(30, 120 + k * 8), (370, 120 + k * 8)], fill=(15, 15, 15), width=2)
        im.save(p)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "pages": [
                    {"page_id": "p1", "domain": "HWM", "image_path": str(img1)},
                    {"page_id": "p2", "domain": "CDR", "image_path": str(img2)},
                ]
            }
        ),
        encoding="utf-8",
    )

    events: list[str] = []

    class _TrackedModel:
        def __init__(self):
            self.encoder = SimpleNamespace(prose_layout_head=None)
            self.cfg = SimpleNamespace(vocab_size=265, max_mem_tokens=4096, mode_gate_conf_thresh=0.5)

        def __del__(self):
            events.append("model_deleted")

    fake_cfg = SimpleNamespace(vocab_size=265, max_mem_tokens=4096, mode_gate_conf_thresh=0.5)
    fake_meta = {"arch": "uni_omr_v2", "step": 100, "missing_keys": []}
    fake_rust = tmp_path / "fake_rust.exe"
    fake_rust.write_text("", encoding="utf-8")

    monkeypatch.setattr(nsi, "find_assembly_serialize_bin", lambda: fake_rust)
    monkeypatch.setattr(E, "load_uni_checkpoint", lambda ckpt, dev: (_TrackedModel(), fake_cfg, fake_meta))
    monkeypatch.setattr(E, "apply_raw_decode_overrides", lambda args, model=None: None)
    monkeypatch.setattr(E, "_get_model_router", lambda model: None)
    monkeypatch.setattr(E, "override_router_eval_thr", lambda m, t: nsi.contextlib.nullcontext())
    monkeypatch.setattr(E, "override_router_percentile_border_thr", lambda m, b: nsi.contextlib.nullcontext())
    monkeypatch.setattr(nsi.preprocess_dewarp, "oemer_staffline_vertical_dewarp", lambda im, **kw: (im, {}))

    decode_n = {"i": 0}

    def _fake_decode(**_kw):
        decode_n["i"] += 1
        events.append(f"decode_{decode_n['i']}")
        toks = ["<sys>", "clef-G-2", "<dir>", "@0", "dolc", "</text_span>", "4c", "bar"]
        return {
            "view": "orig",
            "toks": toks,
            "hyp_toks": toks,
            "hit_eos": True,
            "mean_logprob": -0.1,
            "mtp_acc": None,
            "sys_count_pred": 1.0,
            "sys_y_norms": [0.28],
            "rewind_telemetry": None,
            "prose_layout_out": None,
            "emitted_sys": 1,
            "rest_bar_excess": 0,
            "rest_bar_excess_unreferenced": True,
            "pf": {"truncated": False, "no_eos": False, "rest_bar_hyp": 0, "rest_bar_excess": 0},
        }

    class _MockDecoupledVL(ocr_bridge.HybridOCRBackend):
        def __init__(self):
            self.name = "hybrid:rapidocr+paddleocr_vl"
            self.tier2 = SimpleNamespace(unload=lambda: events.append("ocr_unloaded"))

        def recognize_crop(self, crop_rgb, *, is_handwritten=None, multiline=False):
            events.append("ocr_recognize")
            return "dolce", 0.94

    def _fake_build(name, **kw):
        events.append(f"ocr_built:{name}:{kw.get('tier2_backend')}")
        return _MockDecoupledVL()

    exported: list[list[str]] = []

    def _fake_export(toks, **_kw):
        exported.append(list(toks))
        return '<score-partwise version="3.1"><part id="P1"><measure number="1"/></part></score-partwise>'

    monkeypatch.setattr(nsi, "_decode_view_candidate", _fake_decode)
    monkeypatch.setattr(ocr_bridge, "build_ocr_backend", _fake_build)
    monkeypatch.setattr(nsi, "bekern_to_musicxml", _fake_export)

    pred_dir = tmp_path / "pred_decoupled_vl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_uni_northstar_infer.py",
            "--ckpt",
            "dummy.pt",
            "--manifest",
            str(manifest_path),
            "--pred-dir",
            str(pred_dir),
            "--device",
            "cpu",
            "--no-eos-retry",
            "--prefetch-workers",
            "0",
            "--export-workers",
            "0",
            "--ocr-backend",
            "hybrid",
            "--ocr-tier2",
            "paddleocr_vl",
        ],
    )
    assert nsi.main() == 0

    # Strict ordering: BOTH decodes finish & model is deleted BEFORE ocr_built / ocr_recognize!
    assert events.index("decode_1") < events.index("decode_2")
    assert events.index("decode_2") < events.index("model_deleted")
    assert events.index("model_deleted") < events.index("ocr_built:hybrid:paddleocr_vl")
    assert events.index("ocr_built:hybrid:paddleocr_vl") < events.index("ocr_recognize")
    assert events[-1] == "ocr_unloaded"
    assert len(exported) == 2
    assert all("dolce" in t for t in exported)
    flags = json.loads((pred_dir / "ns_infer_flags.json").read_text(encoding="utf-8"))
    assert flags["ocr_bridge_spans_replaced"] == 2


def test_ocr_rec_version_cli_and_backend_forwarding():
    """--ocr-rec-version {v5,v6} parses cleanly and forwards to RapidOCRBackend & HybridOCRBackend."""
    import ocr_bridge

    base = ["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"]

    # Default is v5 (PP-OCRv5 Latin mobile)
    args_def = nsi.build_args(base + ["--ocr-backend", "rapidocr"])
    assert args_def.ocr_rec_version == "v5"
    b_v5 = nsi._build_ocr_backend_from_args(args_def, device_str="cpu")
    assert isinstance(b_v5, ocr_bridge.RapidOCRBackend)
    assert b_v5.rec_version == "v5"
    assert b_v5.ocr_version == "PPOCRV5"
    assert b_v5.lang == "LATIN"
    assert b_v5.model_type == "MOBILE"

    # Explicit v6 (PP-OCRv6_small 52-lang unified) for rapidocr
    args_r6 = nsi.build_args(base + ["--ocr-backend", "rapidocr", "--ocr-rec-version", "v6"])
    assert args_r6.ocr_rec_version == "v6"
    b_r6 = nsi._build_ocr_backend_from_args(args_r6, device_str="cpu")
    assert isinstance(b_r6, ocr_bridge.RapidOCRBackend)
    assert b_r6.rec_version == "v6"
    assert b_r6.ocr_version == "PPOCRV6"
    assert b_r6.lang == "CH"
    assert b_r6.model_type == "SMALL"

    # Explicit v6 forwarded to HybridOCRBackend with paddleocr_vl, trocr, and none Tier-2
    for tier2_name, expected_t2_cls in (
        ("paddleocr_vl", ocr_bridge.PaddleOCRVLBackend),
        ("trocr", ocr_bridge.TrOCRHTRBackend),
        ("none", type(None)),
    ):
        args_h6 = nsi.build_args(
            base + ["--ocr-backend", "hybrid", "--ocr-tier2", tier2_name, "--ocr-rec-version", "v6"]
        )
        b_h6 = nsi._build_ocr_backend_from_args(args_h6, device_str="cpu")
        assert isinstance(b_h6, ocr_bridge.HybridOCRBackend)
        assert isinstance(b_h6.tier1, ocr_bridge.RapidOCRBackend)
        assert b_h6.tier1.rec_version == "v6"
        assert b_h6.tier1.ocr_version == "PPOCRV6"
        assert b_h6.tier1.model_type == "SMALL"
        assert isinstance(b_h6.tier2, expected_t2_cls)
    assert len(ocr_bridge._PADDLEOCR_VL_MODELS) == 0
    assert len(ocr_bridge._TROCR_MODELS) == 0


def test_prose_score_thresh_11_float_csv_json_and_decode_cfg(tmp_path):
    import hpo_decode_sweep as hpo_sweep
    import prose_layout_head as plh

    base = ["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"]

    # 1. 11-float CSV and JSON list parsing + scalar float backward compatibility
    thr_11 = [0.25, 0.30, 0.90, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    csv_str = ",".join(str(v) for v in thr_11)
    json_str = json.dumps(thr_11)

    args_csv = nsi.build_args(base + ["--prose-score-thresh", csv_str])
    assert isinstance(args_csv.prose_score_thresh, list)
    assert args_csv.prose_score_thresh == pytest.approx(thr_11)

    args_json = nsi.build_args(base + ["--prose-score-thresh", json_str])
    assert args_json.prose_score_thresh == pytest.approx(thr_11)

    with pytest.raises(ValueError):
        nsi.parse_prose_score_thresh("0.3,0.4,0.5")

    # 2. Per-class threshold behavior in extract_page_ocr_regions:
    # title (idx 0): logit 0.0 -> sigmoid 0.50 >= 0.25 (KEPT)
    # composer (idx 2): logit 1.0 -> sigmoid 0.731 < 0.90 (SUPPRESSED)
    p_out = _make_prose_layout_out([("title", 1, 2, 0.0), ("composer", 2, 5, 1.0)])
    regs = nsi.extract_page_ocr_regions(
        {"prose_layout_out": p_out},
        tokens=["clef-G2", "4c"],
        score_thresh=thr_11,
    )
    assert [r["cls"] for r in regs] == ["title"]

    # 3. extract_prose_peaks_raw caches raw peaks at 0.05 (even on NC pages, pre-NMS)
    raw_peaks = nsi.extract_prose_peaks_raw({"prose_layout_out": p_out}, score_thresh=0.05, topk=128)
    assert raw_peaks is not None
    assert sorted(p["cls"] for p in raw_peaks) == ["composer", "title"]

    # 4. New Bar-KV-Rewind & VCD CLI flags + hpo_decode_sweep KnobSpec wiring
    args_rw = nsi.build_args(
        base
        + [
            "--bar-kv-rewind",
            "--bar-kv-rewind-loop-dice-thr",
            "0.85",
            "--bar-kv-rewind-max-lp-drop",
            "2.2",
            "--vcd-alpha",
            "0.4",
            "--prose-nms-iou",
            "0.55",
        ]
    )
    assert args_rw.bar_kv_rewind_loop_dice_thr == pytest.approx(0.85)
    assert args_rw.bar_kv_rewind_max_lp_drop == pytest.approx(2.2)
    assert args_rw.vcd_alpha == pytest.approx(0.4)
    assert args_rw.prose_nms_iou == pytest.approx(0.55)
    assert "loop_dice_thr" in hpo_sweep.SWEEP_KNOBS
    assert "max_lp_drop" in hpo_sweep.SWEEP_KNOBS
    assert hpo_sweep.SWEEP_KNOBS["loop_dice_thr"].cli_flag == "--bar-kv-rewind-loop-dice-thr"
    assert hpo_sweep.SWEEP_KNOBS["max_lp_drop"].cli_flag == "--bar-kv-rewind-max-lp-drop"

    # 5. --decode-cfg loads calibrated knobs while letting explicit CLI flags override
    cfg_path = tmp_path / "best_decode_cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "prose_score_thresh": thr_11,
                "prose_nms_iou": 0.50,
                "ocr_conf_thresh": 0.72,
                "bar_kv_rewind_loop_dice_thr": 0.88,
                "bar_kv_rewind_max_lp_drop": 1.5,
                "vcd_alpha": 0.35,
            }
        ),
        encoding="utf-8",
    )
    args_cfg = nsi.build_args(base + ["--decode-cfg", str(cfg_path), "--vcd-alpha", "0.2"])
    assert args_cfg.prose_score_thresh == pytest.approx(thr_11)
    assert args_cfg.prose_nms_iou == pytest.approx(0.50)
    assert args_cfg.ocr_conf_thresh == pytest.approx(0.72)
    assert args_cfg.bar_kv_rewind_loop_dice_thr == pytest.approx(0.88)
    assert args_cfg.bar_kv_rewind_max_lp_drop == pytest.approx(1.5)
    # Explicit CLI flag overrides JSON value
    assert args_cfg.vcd_alpha == pytest.approx(0.2)
    assert len(plh.PROSE_CLASSES) == 11


def test_post_ckpt_hpo_stage1_and_stage2_dry_run(tmp_path):
    import post_ckpt_hpo
    import prose_layout_head as plh

    # Build synthetic manifest (20 music pages across 4 domains + 24 NC pages)
    pages = []
    bekern_rows = []
    for dom in ("CDR", "ALS", "RWP", "HWM"):
        for idx in range(5):
            pid = f"{dom.lower()}-{idx:02d}"
            pages.append(
                {
                    "page_id": pid,
                    "work_id": pid,
                    "domain": dom,
                    "complexity_tier": "T1",
                    "is_negative_control": False,
                    "image_path": str(tmp_path / f"{pid}.png"),
                }
            )
            bekern_rows.append(
                {
                    "page_id": pid,
                    "domain": dom,
                    "toks_clean": ["clef-G-2", "key+0", "time-4-4", "whole", "C", "4", "bar"],
                    "prose_peaks_raw": [
                        {
                            "cls": "title",
                            "cls_idx": plh.PROSE_CLASS_TO_IDX["title"],
                            "orientation_deg": 0,
                            "bbox": [0.2, 0.05, 0.8, 0.12],
                            "conf": 0.88,
                        },
                        {
                            "cls": "title",
                            "cls_idx": plh.PROSE_CLASS_TO_IDX["title"],
                            "orientation_deg": 0,
                            "bbox": [0.21, 0.05, 0.79, 0.12],
                            "conf": 0.48,
                        },
                        {
                            "cls": "page_number",
                            "cls_idx": plh.PROSE_CLASS_TO_IDX["page_number"],
                            "orientation_deg": 0,
                            "bbox": [0.90, 0.02, 0.96, 0.06],
                            "conf": 0.82,
                        },
                    ],
                    "gt_prose_boxes": [
                        {"cls": "title", "bbox": [0.2, 0.05, 0.8, 0.12]},
                        {"cls": "page_number", "bbox": [0.90, 0.02, 0.96, 0.06]},
                    ],
                    "ocr_span_candidates": [
                        {
                            "tier1_conf": 0.60,
                            "tier1_correct": False,
                            "tier2_conf": 0.90,
                            "tier2_correct": True,
                            "omr_correct": False,
                        }
                    ],
                    "pf": {"export_tag": "ok-rust"},
                }
            )

    for idx in range(24):
        pid = f"nc-{idx:02d}"
        pages.append(
            {
                "page_id": pid,
                "work_id": pid,
                "domain": "CDR",
                "complexity_tier": "NC",
                "is_negative_control": True,
                "image_path": str(tmp_path / f"{pid}.png"),
            }
        )
        # Inject NC false-positive prose peaks on first two NC pages to verify Stage-1 NC floor
        nc_peaks = []
        if idx == 0:
            nc_peaks.append(
                {
                    "cls": "title",
                    "cls_idx": plh.PROSE_CLASS_TO_IDX["title"],
                    "orientation_deg": 0,
                    "bbox": [0.1, 0.1, 0.4, 0.2],
                    "conf": 0.42,
                }
            )
        if idx == 1:
            nc_peaks.append(
                {
                    "cls": "page_number",
                    "cls_idx": plh.PROSE_CLASS_TO_IDX["page_number"],
                    "orientation_deg": 0,
                    "bbox": [0.85, 0.02, 0.95, 0.06],
                    "conf": 0.61,
                }
            )
        bekern_rows.append(
            {
                "page_id": pid,
                "domain": "CDR",
                "toks_clean": [],
                "prose_peaks_raw": nc_peaks,
                "pf": {"export_tag": "ok-empty-abstain"},
            }
        )

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"benchmark_version": "0.3.0", "split": "dev-v1", "pages": pages}),
        encoding="utf-8",
    )
    bekern_path = tmp_path / "decoded_bekern.jsonl"
    bekern_path.write_text(
        "\n".join(json.dumps(r) for r in bekern_rows) + "\n",
        encoding="utf-8",
    )
    ckpt_dir = tmp_path / "ckpt"

    rc = post_ckpt_hpo.main(
        [
            "--bekern-jsonl",
            str(bekern_path),
            "--manifest",
            str(manifest_path),
            "--ckpt-dir",
            str(ckpt_dir),
            "--dry-run",
        ]
    )
    assert rc == 0

    best_cfg_path = ckpt_dir / "best_decode_cfg.json"
    assert best_cfg_path.is_file()
    cfg_data = json.loads(best_cfg_path.read_text(encoding="utf-8"))
    assert cfg_data["dry_run"] is True
    assert len(cfg_data["prose_score_thresh"]) == 11
    assert cfg_data["nc_gate"]["nc_pass"] is True
    assert cfg_data["nc_gate"]["nc_passed"] == 24
    assert cfg_data["nc_gate"]["nc_total"] == 24
    assert cfg_data["nc_gate"]["nc_fp_boxes"] == 0
    # Calibrated thresholds strictly exceed NC max peaks (0.42 for title, 0.61 for page_number)
    assert cfg_data["prose_score_thresh"][plh.PROSE_CLASS_TO_IDX["title"]] > 0.42
    assert cfg_data["prose_score_thresh"][plh.PROSE_CLASS_TO_IDX["page_number"]] > 0.61

    # Verify eval_uni_northstar_infer.py --decode-cfg loads best_decode_cfg.json cleanly
    ns_loaded = nsi.build_args(
        [
            "--ckpt",
            "m.pt",
            "--manifest",
            str(manifest_path),
            "--pred-dir",
            str(tmp_path / "out"),
            "--decode-cfg",
            str(best_cfg_path),
        ]
    )
    assert ns_loaded.prose_score_thresh == pytest.approx(cfg_data["prose_score_thresh"])
    assert ns_loaded.prose_nms_iou == pytest.approx(cfg_data["prose_nms_iou"])
    assert ns_loaded.ocr_conf_thresh == pytest.approx(cfg_data["ocr_conf_thresh"])


def test_northstar_ocr_passes_sys_y_norms_and_selected_candidate_rgb(tmp_path, monkeypatch):
    """OCR refinement must receive sys_y_norms and the winning candidate's RGB frame (pre_dewarp_rgb when no_dewarp_retry wins)."""
    from types import SimpleNamespace
    from PIL import Image
    import numpy as np
    import eval_uni_suite31 as E
    import ocr_bridge

    img_path = tmp_path / "p_dewarp.png"
    # Pre-dewarp image is pure red (200, 10, 10); dewarped image will be pure blue (10, 10, 200)
    pre_rgb = Image.new("RGB", (320, 400), (200, 10, 10))
    pre_rgb.save(img_path)
    dewarp_rgb = Image.new("RGB", (320, 400), (10, 10, 200))

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"pages": [{"page_id": "p1", "domain": "RWP", "image_path": str(img_path)}]}),
        encoding="utf-8",
    )

    class _DummyModel:
        def __init__(self):
            self.encoder = SimpleNamespace(prose_layout_head=None)
            self.cfg = SimpleNamespace(vocab_size=265, max_mem_tokens=4096, mode_gate_conf_thresh=0.5)

    fake_cfg = SimpleNamespace(vocab_size=265, max_mem_tokens=4096, mode_gate_conf_thresh=0.5)
    fake_meta = {"arch": "uni_omr_v2", "step": 100, "missing_keys": []}
    fake_rust = tmp_path / "fake_rust.exe"
    fake_rust.write_text("", encoding="utf-8")

    monkeypatch.setattr(nsi, "find_assembly_serialize_bin", lambda: fake_rust)
    monkeypatch.setattr(E, "load_uni_checkpoint", lambda ckpt, dev: (_DummyModel(), fake_cfg, fake_meta))
    monkeypatch.setattr(E, "apply_raw_decode_overrides", lambda args, model=None: None)
    monkeypatch.setattr(E, "_get_model_router", lambda model: None)
    monkeypatch.setattr(E, "override_router_eval_thr", lambda m, t: nsi.contextlib.nullcontext())
    monkeypatch.setattr(E, "override_router_percentile_border_thr", lambda m, b: nsi.contextlib.nullcontext())
    monkeypatch.setattr(
        nsi.preprocess_dewarp,
        "oemer_staffline_vertical_dewarp",
        lambda im, **kw: (dewarp_rgb.copy(), {"applied": True}),
    )

    def _fake_decode(view_name, **_kw):
        if view_name == "orig":
            toks = ["<sys>", "clef-G-2", "4c", "bar"]
            return {
                "view": "orig",
                "toks": toks,
                "hyp_toks": toks,
                "hit_eos": True,
                "mean_logprob": -0.2,
                "mtp_acc": None,
                "sys_count_pred": 3.0,
                "sys_y_norms": [0.25],
                "rewind_telemetry": None,
                "prose_layout_out": None,
                "emitted_sys": 1,
                "rest_bar_excess": 0,
                "rest_bar_excess_unreferenced": True,
                "pf": {"truncated": False, "no_eos": False, "rest_bar_hyp": 0, "rest_bar_excess": 0, "n_sys": 1},
            }
        # no_dewarp_retry wins with 2 systems > 1
        toks = ["<sys>", "clef-G-2", "4c", "bar", "<sys>", "clef-G-2", "4d", "bar"]
        return {
            "view": "no_dewarp_retry",
            "toks": toks,
            "hyp_toks": toks,
            "hit_eos": True,
            "mean_logprob": -0.1,
            "mtp_acc": None,
            "sys_count_pred": 3.0,
            "sys_y_norms": [0.22, 0.71],
            "rewind_telemetry": None,
            "prose_layout_out": None,
            "emitted_sys": 2,
            "rest_bar_excess": 0,
            "rest_bar_excess_unreferenced": True,
            "pf": {"truncated": False, "no_eos": False, "rest_bar_hyp": 0, "rest_bar_excess": 0, "n_sys": 2},
        }

    captured_calls: list[dict] = []

    def _spy_refine(toks, image_rgb, regions, backend, **kw):
        captured_calls.append(
            {
                "mean_rgb": tuple(int(round(float(image_rgb[:, :, c].mean()))) for c in range(3)),
                "sys_y_norms": kw.get("sys_y_norms"),
            }
        )
        return list(toks), {"spans_total": 0, "spans_replaced": 0}

    monkeypatch.setattr(nsi, "_decode_view_candidate", _fake_decode)
    monkeypatch.setattr(ocr_bridge, "build_ocr_backend", lambda name, **kw: SimpleNamespace(name=name))
    monkeypatch.setattr(ocr_bridge, "refine_bekern_with_ocr", _spy_refine)
    monkeypatch.setattr(
        nsi,
        "bekern_to_musicxml",
        lambda toks, **kw: '<score-partwise version="3.1"><part id="P1"><measure number="1"/></part></score-partwise>',
    )

    # 1. Immediate OCR pass (rapidocr)
    pred_dir_1 = tmp_path / "pred_imm"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_uni_northstar_infer.py",
            "--ckpt", "dummy.pt",
            "--manifest", str(manifest_path),
            "--pred-dir", str(pred_dir_1),
            "--device", "cpu",
            "--gated-no-dewarp",
            "--no-eos-retry",
            "--prefetch-workers", "0",
            "--export-workers", "0",
            "--ocr-backend", "rapidocr",
        ],
    )
    assert nsi.main() == 0
    assert len(captured_calls) == 1
    assert captured_calls[0]["sys_y_norms"] == [0.22, 0.71]
    # Red channel dominant -> pre_dewarp_rgb was passed, NOT dewarped blue page_work_rgb!
    assert captured_calls[0]["mean_rgb"][0] > 150 and captured_calls[0]["mean_rgb"][2] < 50

    # 2. Decoupled OCR pass (hybrid + paddleocr_vl)
    captured_calls.clear()
    pred_dir_2 = tmp_path / "pred_decoupled"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_uni_northstar_infer.py",
            "--ckpt", "dummy.pt",
            "--manifest", str(manifest_path),
            "--pred-dir", str(pred_dir_2),
            "--device", "cpu",
            "--gated-no-dewarp",
            "--no-eos-retry",
            "--prefetch-workers", "0",
            "--export-workers", "0",
            "--ocr-backend", "hybrid",
            "--ocr-tier2", "paddleocr_vl",
        ],
    )
    assert nsi.main() == 0
    assert len(captured_calls) == 1
    assert captured_calls[0]["sys_y_norms"] == [0.22, 0.71]
    assert captured_calls[0]["mean_rgb"][0] > 150 and captured_calls[0]["mean_rgb"][2] < 50


def test_page_ids_requires_debug_subset_and_filters_before_sharding(tmp_path, monkeypatch):
    # 1. CLI build_args must refuse --page-ids unless --debug-subset is passed
    with pytest.raises(SystemExit):
        nsi.build_args(
            [
                "--ckpt", "dummy.pt",
                "--manifest", str(tmp_path / "m.json"),
                "--pred-dir", str(tmp_path / "p"),
                "--page-ids", "p1,p2",
            ]
        )

    # 2. Direct helper enforces --debug-subset and fails fast on empty match
    pages = [{"page_id": "p1"}, {"page_id": "p2"}, {"page_id": "p3"}, {"page_id": "p4"}]
    with pytest.raises(ValueError, match="--debug-subset"):
        nsi.filter_pages_by_ids(pages, page_ids_arg="p1,p3", debug_subset=False)
    with pytest.raises(ValueError, match="matched 0 pages"):
        nsi.filter_pages_by_ids(pages, page_ids_arg="does_not_exist", debug_subset=True)

    # 3. Supports both comma-separated IDs and file paths
    filtered_csv = nsi.filter_pages_by_ids(pages, page_ids_arg="p2, p4", debug_subset=True)
    assert [p["page_id"] for p in filtered_csv] == ["p2", "p4"]

    ids_file = tmp_path / "subset_ids.txt"
    ids_file.write_text("# comment\np1\np3, p4\n", encoding="utf-8")
    filtered_file = nsi.filter_pages_by_ids(pages, page_ids_arg=str(ids_file), debug_subset=True)
    assert [p["page_id"] for p in filtered_file] == ["p1", "p3", "p4"]

    # 4. Replay path filters pages BEFORE shard_pages
    from PIL import Image

    imgs = {}
    for pid in ("p1", "p2", "p3"):
        p_img = tmp_path / f"{pid}.png"
        Image.new("RGB", (64, 64), (255, 255, 255)).save(p_img)
        imgs[pid] = str(p_img)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "pages": [
                    {"page_id": pid, "domain": "CDR", "image_path": imgs[pid]}
                    for pid in ("p1", "p2", "p3")
                ]
            }
        ),
        encoding="utf-8",
    )
    replay_jsonl = tmp_path / "decoded_bekern.jsonl"
    replay_jsonl.write_text(
        "\n".join(
            json.dumps({"page_id": pid, "toks": ["<sys>", "clef-G-2", "4c", "bar"], "sys_y_norms": [0.5]})
            for pid in ("p1", "p2", "p3")
        )
        + "\n",
        encoding="utf-8",
    )
    fake_rust = tmp_path / "fake_rust.exe"
    fake_rust.write_text("", encoding="utf-8")
    monkeypatch.setattr(nsi, "find_assembly_serialize_bin", lambda: fake_rust)
    monkeypatch.setattr(
        nsi,
        "bekern_to_musicxml",
        lambda toks, **kw: '<score-partwise version="3.1"><part id="P1"><measure number="1"/></part></score-partwise>',
    )

    pred_replay = tmp_path / "pred_replay"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_uni_northstar_infer.py",
            "--replay-ocr-from", str(replay_jsonl),
            "--manifest", str(manifest_path),
            "--pred-dir", str(pred_replay),
            "--page-ids", "p2,p3",
            "--debug-subset",
            "--shard-idx", "1",
            "--num-shards", "2",
            "--export-workers", "0",
        ],
    )
    assert nsi.main() == 0
    # After filtering to [p2, p3], shard 1 of 2 selects ONLY p3 (whereas sharding first would have selected p2).
    assert sorted(p.stem for p in pred_replay.glob("*.musicxml")) == ["p3"]


def test_eval_northstar_runner_debug_subset_and_stamps(tmp_path, monkeypatch):
    import eval_northstar_runner as runner

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "split": "dev-v1",
                "benchmark_version": "0.3.0",
                "pages": [
                    {"page_id": "p1", "domain": "CDR", "image_path": "a.png", "gt_path": "a.xml"},
                    {"page_id": "p2", "domain": "HWM", "image_path": "b.png", "gt_path": "b.xml"},
                ],
            }
        ),
        encoding="utf-8",
    )

    # 1. CLI refuses --page-ids without --debug-subset
    with pytest.raises(SystemExit):
        runner.main(
            [
                "--manifest", str(manifest_path),
                "--oracle",
                "--system-name", "test-sys",
                "--out", str(tmp_path / "out.json"),
                "--page-ids", "p2",
            ]
        )

    # 2. Direct evaluate_manifest refuses page_ids without debug_subset
    with pytest.raises(ValueError, match="--debug-subset"):
        runner.evaluate_manifest(
            manifest_path=manifest_path,
            pred_dir=None,
            oracle=True,
            system_name="test-sys",
            page_ids="p2",
            debug_subset=False,
        )

    # 3. With --debug-subset, filters pages_spec after backfill, skips validate_report, and stamps report JSON
    validate_report_called = {"count": 0}
    scored_ids: list[str] = []

    class _FakeValidate:
        @staticmethod
        def validate_manifest(_m):
            return []

        @staticmethod
        def validate_report(_r):
            validate_report_called["count"] += 1
            return ["should-not-be-called"]

    class _FakeScoring:
        @staticmethod
        def build_report(page_metrics_list, **kw):
            return {
                "system_name": kw["system_name"],
                "n_pages": len(page_metrics_list),
                "layer4_forensic_pack": {},
            }

    class _FakeCLI:
        @staticmethod
        def format_scorecard(report):
            return f"scorecard({report['n_pages']})"

    monkeypatch.setattr(
        runner,
        "_import_northstar",
        lambda _root: (object(), _FakeCLI(), _FakeScoring(), object(), _FakeValidate()),
    )

    def _fake_score_single(rec, pred_dir, oracle, latency_s, cer, scoring, stress):
        scored_ids.append(str(rec["page_id"]))
        return (
            {"page_id": rec["page_id"]},
            {
                "page_id": rec["page_id"],
                "era": rec.get("era", "unknown"),
                "q_score": 90.0,
                "s_note": 92.0,
                "s_struct": 95.0,
                "s_expr": 85.0,
                "catastrophic_failure": False,
            },
            None,
            False,
        )

    monkeypatch.setattr(runner, "_score_single_page", _fake_score_single)

    out_json = tmp_path / "subset_report.json"
    rc = runner.main(
        [
            "--manifest", str(manifest_path),
            "--oracle",
            "--system-name", "test-sys",
            "--out", str(out_json),
            "--page-ids", "p2",
            "--debug-subset",
            "--workers", "1",
        ]
    )
    assert rc == 0
    assert scored_ids == ["p2"]
    assert validate_report_called["count"] == 0
    emitted = json.loads(out_json.read_text(encoding="utf-8"))
    assert emitted["n_pages"] == 1
    assert emitted["official_benchmark"] is False
    assert emitted["subset_debug_only"] is True

    # 4. Empty match fails fast
    with pytest.raises(ValueError, match="matched 0 pages"):
        runner.evaluate_manifest(
            manifest_path=manifest_path,
            pred_dir=None,
            oracle=True,
            system_name="test-sys",
            page_ids="nonexistent",
            debug_subset=True,
            workers=1,
        )


def test_northstar_passes_prose_regions_and_layout_trained_gate(tmp_path, monkeypatch):
    """eval_uni_northstar_infer must forward prose_regions & prose_layout_trained into ocr_bridge.refine_bekern_with_ocr."""
    from types import SimpleNamespace
    from PIL import Image
    import eval_uni_suite31 as E
    import ocr_bridge

    # 1. resolve_prose_layout_trained helper semantics
    no_head = SimpleNamespace(encoder=SimpleNamespace(prose_layout_head=None))
    assert nsi.resolve_prose_layout_trained(no_head, None, {"prose_layout_trained": True}) is False
    with_head = SimpleNamespace(encoder=SimpleNamespace(prose_layout_head=object()))
    assert nsi.resolve_prose_layout_trained(with_head, None, {"prose_layout_trained": True}) is True
    assert nsi.resolve_prose_layout_trained(with_head, None, {"prose_layout_trained": False}) is False
    assert nsi.resolve_prose_layout_trained(with_head, None, {}) is None

    # 2. Live + replay wiring checks
    img_path = tmp_path / "p_prose.png"
    Image.new("RGB", (320, 400), (255, 255, 255)).save(img_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"pages": [{"page_id": "p1", "domain": "RWP", "image_path": str(img_path)}]}),
        encoding="utf-8",
    )

    class _HeadModel:
        def __init__(self):
            self.encoder = SimpleNamespace(prose_layout_head=object())
            self.cfg = SimpleNamespace(vocab_size=265, max_mem_tokens=4096, mode_gate_conf_thresh=0.5)

    fake_cfg = SimpleNamespace(vocab_size=265, max_mem_tokens=4096, mode_gate_conf_thresh=0.5)
    fake_meta = {"arch": "uni_omr_v2", "step": 100, "missing_keys": [], "prose_layout_trained": True}
    fake_rust = tmp_path / "fake_rust.exe"
    fake_rust.write_text("", encoding="utf-8")

    monkeypatch.setattr(nsi, "find_assembly_serialize_bin", lambda: fake_rust)
    monkeypatch.setattr(E, "load_uni_checkpoint", lambda ckpt, dev: (_HeadModel(), fake_cfg, fake_meta))
    monkeypatch.setattr(E, "apply_raw_decode_overrides", lambda args, model=None: None)
    monkeypatch.setattr(E, "_get_model_router", lambda model: None)
    monkeypatch.setattr(E, "override_router_eval_thr", lambda m, t: nsi.contextlib.nullcontext())
    monkeypatch.setattr(E, "override_router_percentile_border_thr", lambda m, b: nsi.contextlib.nullcontext())

    unanchored_box = {"cls": "tempo_prose", "conf": 0.92, "bbox": [0.12, 0.10, 0.35, 0.17], "orientation_deg": 0}
    monkeypatch.setattr(nsi, "extract_page_ocr_regions", lambda *a, **kw: [dict(unanchored_box)])
    monkeypatch.setattr(nsi, "extract_prose_peaks_raw", lambda *a, **kw: [])

    def _fake_decode(view_name, **_kw):
        toks = ["<sys>", "clef-G-2", "quarter", "C", "4", "bar"]
        return {
            "view": view_name,
            "toks": toks,
            "hyp_toks": toks,
            "hit_eos": True,
            "mean_logprob": -0.1,
            "mtp_acc": None,
            "sys_count_pred": 1.0,
            "sys_y_norms": [0.25],
            "rewind_telemetry": None,
            "prose_layout_out": None,
            "emitted_sys": 1,
            "rest_bar_excess": 0,
            "rest_bar_excess_unreferenced": True,
            "pf": {"truncated": False, "no_eos": False, "rest_bar_hyp": 0, "rest_bar_excess": 0, "n_sys": 1},
        }

    calls: list[dict] = []

    def _spy_refine(toks, image_rgb, regions, backend, **kw):
        calls.append({
            "prose_regions": kw.get("prose_regions"),
            "prose_layout_trained": kw.get("prose_layout_trained"),
        })
        return ocr_bridge._insert_promoted_prose_spans(
            toks,
            [{"musical_anchor": {"system_index": 0, "note_index": 0}, "bekern_tokens": ["<tempo>", "@0", "Andante", "</text_span>"]}],
        ), {"ocr_prose_boxes_promoted": 1}

    monkeypatch.setattr(nsi, "_decode_view_candidate", _fake_decode)
    monkeypatch.setattr(ocr_bridge, "build_ocr_backend", lambda name, **kw: SimpleNamespace(name=name))
    monkeypatch.setattr(ocr_bridge, "refine_bekern_with_ocr", _spy_refine)
    monkeypatch.setattr(
        nsi,
        "bekern_to_musicxml",
        lambda toks, **kw: '<score-partwise version="3.1"><part id="P1"><measure number="1"/></part></score-partwise>',
    )

    save_bekern_path = tmp_path / "saved.jsonl"
    pred_dir_live = tmp_path / "pred_live"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_uni_northstar_infer.py",
            "--ckpt", "dummy.pt",
            "--manifest", str(manifest_path),
            "--pred-dir", str(pred_dir_live),
            "--device", "cpu",
            "--no-eos-retry",
            "--prefetch-workers", "0",
            "--export-workers", "0",
            "--ocr-backend", "rapidocr",
            "--save-bekern", str(save_bekern_path),
        ],
    )
    assert nsi.main() == 0
    assert len(calls) == 1
    assert calls[0]["prose_layout_trained"] is True
    assert calls[0]["prose_regions"] == [unanchored_box]

    # Replay mode preserves prose_layout_trained and passes regions
    calls.clear()
    pred_dir_replay = tmp_path / "pred_replay"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_uni_northstar_infer.py",
            "--replay-ocr-from", str(save_bekern_path),
            "--manifest", str(manifest_path),
            "--pred-dir", str(pred_dir_replay),
            "--prefetch-workers", "0",
            "--export-workers", "0",
            "--ocr-backend", "rapidocr",
        ],
    )
    assert nsi.main() == 0
    assert len(calls) == 1
    assert calls[0]["prose_layout_trained"] is True
    assert calls[0]["prose_regions"] == [unanchored_box]











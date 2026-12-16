"""CPU unit tests for Item #8: OMR -> OCR handoff in eval_uni_northstar_infer.py & iter_recipe.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import pytest
import torch
from PIL import Image

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import eval_uni_northstar_infer as nsi  # noqa: E402
import eval_uni_suite31 as E  # noqa: E402
import iter_recipe as rec  # noqa: E402
import prose_layout_head as plh  # noqa: E402
import train_uni_v2 as tv2  # noqa: E402
import uni_omr_v2 as v2  # noqa: E402


def _make_tiny_v2_cfg(*, use_prose_layout_head: bool) -> v2.UniOMRv2Config:
    return v2.UniOMRv2Config(
        vocab_size=265,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=2,
        yoco_cross_banks=(1,),
        max_mem_tokens=128,
        use_prose_layout_head=use_prose_layout_head,
        use_sys_count_aux=False,
        use_sys_y_aux=False,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
        use_bd3_repair_head=False,
    )


def _synthetic_prose_out(h3: int = 16, w3: int = 12) -> Dict[str, Any]:
    """Build deterministic ProseLayoutHead tensors with 3 clear peaks: title(0°), part_label(90°), page_number(0°)."""
    heatmap = torch.full((1, len(plh.PROSE_CLASSES), h3, w3), -10.0, dtype=torch.float32)
    boxes = torch.zeros((1, h3, w3, 4), dtype=torch.float32)
    orient = torch.zeros((1, h3, w3, len(plh.ORIENTATION_CLASSES)), dtype=torch.float32)
    orient[..., 0] = 5.0  # default 0 deg

    # 1. title at (cy=2, cx=6), 0 deg
    c_title = plh.PROSE_CLASS_TO_IDX["title"]
    heatmap[0, c_title, 2, 6] = 4.0
    boxes[0, 2, 6] = torch.tensor([0.20, 0.05, 0.80, 0.12])

    # 2. part_label at (cy=8, cx=2), 90 deg rotated
    c_part = plh.PROSE_CLASS_TO_IDX["part_label"]
    heatmap[0, c_part, 8, 2] = 3.5
    boxes[0, 8, 2] = torch.tensor([0.02, 0.30, 0.08, 0.65])
    orient[0, 8, 2] = torch.tensor([-2.0, 6.0, -2.0])  # index 1 -> 90 deg

    # 3. page_number at (cy=1, cx=10), 0 deg (boilerplate)
    c_pn = plh.PROSE_CLASS_TO_IDX["page_number"]
    heatmap[0, c_pn, 1, 10] = 3.0
    boxes[0, 1, 10] = torch.tensor([0.88, 0.02, 0.95, 0.06])

    return {
        "heatmap": heatmap,
        "boxes_norm": boxes,
        "orient_logits": orient,
        "content_hw_px": (h3 * 8, w3 * 8),
    }


def test_encode_image_captures_prose_with_zero_extra_backbone_pass():
    cfg_on = _make_tiny_v2_cfg(use_prose_layout_head=True)
    model_on = v2.UniOMRv2Net(cfg_on).eval()
    assert nsi.has_prose_layout_head(model_on) is True

    calls = {"n": 0}
    orig_bb_fwd = model_on.backbone.forward

    def _counted_fwd(*args, **kwargs):
        calls["n"] += 1
        return orig_bb_fwd(*args, **kwargs)

    model_on.backbone.forward = _counted_fwd  # type: ignore[method-assign]
    img = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        _, _, rinfo = model_on.encode_image(img, return_aux=False)

    assert calls["n"] == 1, "ProseLayoutHead must reuse backbone p3 with ZERO extra backbone pass"
    assert "prose_layout_out" in rinfo
    p_out = rinfo["prose_layout_out"]
    assert p_out["heatmap"].shape[:2] == (1, len(plh.PROSE_CLASSES))
    assert p_out["boxes_norm"].shape[-1] == 4
    assert p_out["orient_logits"].shape[-1] == len(plh.ORIENTATION_CLASSES)
    assert p_out["content_hw_px"] == (64, 64)
    assert p_out["heatmap"].device.type == "cpu"

    # Legacy model without prose_layout_head (e.g. iter29): cleanly skips
    cfg_off = _make_tiny_v2_cfg(use_prose_layout_head=False)
    model_off = v2.UniOMRv2Net(cfg_off).eval()
    assert nsi.has_prose_layout_head(model_off) is False
    with torch.no_grad():
        _, _, rinfo_off = model_off.encode_image(img, return_aux=False)
    assert "prose_layout_out" not in rinfo_off


def test_load_uni_checkpoint_autodetects_prose_layout_head(tmp_path):
    cfg = _make_tiny_v2_cfg(use_prose_layout_head=True)
    model = v2.UniOMRv2Net(cfg).eval()
    ckpt_path = tmp_path / "tiny_prose.pt"
    # Deliberately omit use_prose_layout_head from saved cfg dict to verify state-dict auto-detection
    cfg_dict = {
        k: getattr(cfg, k)
        for k in (
            "vocab_size",
            "d_model",
            "n_heads",
            "n_kv_heads",
            "backbone_channels",
            "backbone_blocks",
            "n_axial_layers",
            "n_global_layers",
            "n_dec_layers",
            "yoco_cross_banks",
            "max_mem_tokens",
            "use_sys_count_aux",
            "use_sys_y_aux",
            "use_staff_seg_aux",
            "use_stroke_hog_head",
            "use_bd3_repair_head",
        )
    }
    torch.save({"arch": "uni_omr_v2", "cfg": cfg_dict, "model": model.state_dict()}, ckpt_path)

    loaded, loaded_cfg, meta = E.load_uni_checkpoint(ckpt_path, torch.device("cpu"))
    assert loaded_cfg.use_prose_layout_head is True
    assert nsi.has_prose_layout_head(loaded) is True
    assert not any("prose_layout_head" in k for k in meta["missing_keys"])


def test_extract_and_summarize_ocr_regions_gear1_and_gear2(tmp_path):
    p_out = _synthetic_prose_out()
    toks = ["clef-G2", "<tempo>", "Allegro", "</text_span>", "4c"]
    regions = nsi.extract_page_ocr_regions(
        {"prose_layout_out": p_out},
        tokens=toks,
        score_thresh=0.35,
        topk=64,
    )
    classes = [r["cls"] for r in regions]
    assert "title" in classes
    assert "part_label" in classes
    assert "page_number" in classes
    assert "tempo_prose" in classes  # anchored from Layer-3 <tempo>

    part_r = [r for r in regions if r["cls"] == "part_label"][0]
    assert part_r["orientation_deg"] == 90
    pn_r = [r for r in regions if r["cls"] == "page_number"][0]
    assert pn_r["is_boilerplate"] is True

    # Write per-page JSON sidecar and check schema
    sidecar = nsi.write_page_ocr_regions(tmp_path, "page_001", regions)
    assert sidecar == tmp_path / "ocr_regions" / "page_001.ocr.json"
    loaded = json.loads(sidecar.read_text(encoding="utf-8"))
    assert loaded["page_id"] == "page_001"
    assert loaded["n_regions"] == len(regions)
    assert len(loaded["ocr_regions"]) == len(regions)

    # Aggregate telemetry
    telem = nsi.summarize_ocr_regions({"page_001": regions, "page_002": []})
    assert telem["n_pages"] == 2
    assert telem["n_pages_with_regions"] == 1
    assert telem["total_regions"] == len(regions)
    assert telem["mean_regions_per_page"] == round(len(regions) / 2.0, 4)
    assert telem["rotated_region_count"] == 1
    assert telem["boilerplate_region_count"] == 1
    assert telem["anchored_region_count"] == 1
    assert telem["per_class_counts"]["title"] == 1
    assert telem["per_class_counts"]["part_label"] == 1

    # Gear-2 multi-band seam union
    b0_hm = torch.full((1, len(plh.PROSE_CLASSES), 8, 8), -10.0)
    b0_box = torch.zeros((1, 8, 8, 4))
    b0_ori = torch.zeros((1, 8, 8, 3))
    b0_ori[..., 0] = 5.0
    c_lyr = plh.PROSE_CLASS_TO_IDX["lyric_block"]
    b0_hm[0, c_lyr, 7, 4] = 4.0
    b0_box[0, 7, 4] = torch.tensor([0.20, 0.90, 0.70, 1.00])  # bottom of band 0 -> page y in [0.45, 0.50]

    b1_hm = torch.full((1, len(plh.PROSE_CLASSES), 8, 8), -10.0)
    b1_box = torch.zeros((1, 8, 8, 4))
    b1_ori = torch.zeros((1, 8, 8, 3))
    b1_ori[..., 0] = 5.0
    b1_hm[0, c_lyr, 0, 4] = 4.0
    b1_box[0, 0, 4] = torch.tensor([0.20, 0.00, 0.70, 0.10])  # top of band 1 -> page y in [0.50, 0.55]

    g2_regions = nsi.extract_page_ocr_regions(
        {
            "prose_bands": [
                {"y_range_norm": [0.0, 0.5], "prose_layout_out": {"heatmap": b0_hm, "boxes_norm": b0_box, "orient_logits": b0_ori}},
                {"y_range_norm": [0.5, 1.0], "prose_layout_out": {"heatmap": b1_hm, "boxes_norm": b1_box, "orient_logits": b1_ori}},
            ]
        },
        tokens=["<sys>", "clef-G-2", "4c4"],
    )
    assert len(g2_regions) == 1
    assert g2_regions[0]["cls"] == "lyric_block"
    assert g2_regions[0]["bbox"][1] == pytest.approx(0.45, abs=1e-4)
    assert g2_regions[0]["bbox"][3] == pytest.approx(0.55, abs=1e-4)


def test_build_args_emit_ocr_regions_flags():
    base = ["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"]
    a_def = nsi.build_args(base)
    assert a_def.emit_ocr_regions is True
    assert a_def.prose_score_thresh == pytest.approx(0.72)
    assert a_def.prose_topk == 64

    a_off = nsi.build_args(base + ["--no-emit-ocr-regions"])
    assert a_off.emit_ocr_regions is False

    a_on = nsi.build_args(base + ["--emit-ocr-regions", "--prose-score-thresh", "0.45", "--prose-topk", "32"])
    assert a_on.emit_ocr_regions is True
    assert a_on.prose_score_thresh == pytest.approx(0.45)
    assert a_on.prose_topk == 32


@pytest.mark.parametrize("with_prose_head,cli_flag", [(True, True), (False, True), (True, False)])
def test_eval_uni_northstar_infer_main_ocr_handoff_and_graceful_skip(
    tmp_path, monkeypatch, with_prose_head: bool, cli_flag: bool
):
    img_music = tmp_path / "p_music.png"
    img_nc = tmp_path / "p_nc.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(img_music)
    Image.new("RGB", (64, 64), (255, 255, 255)).save(img_nc)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "pages": [
                    {"page_id": "p_music", "image_path": str(img_music)},
                    {"page_id": "p_nc", "image_path": str(img_nc)},
                ]
            }
        ),
        encoding="utf-8",
    )
    pred_dir = tmp_path / f"pred_{with_prose_head}_{cli_flag}"

    fake_model = SimpleNamespace(
        encoder=SimpleNamespace(prose_layout_head=(object() if with_prose_head else None)),
        cfg=SimpleNamespace(vocab_size=265, max_mem_tokens=4096, mode_gate_conf_thresh=0.5),
    )
    fake_cfg = fake_model.cfg
    fake_meta = {"arch": "uni_omr_v2", "step": 1000, "missing_keys": []}

    monkeypatch.setattr(nsi, "find_assembly_serialize_bin", lambda: tmp_path / "fake_rust.exe")
    (tmp_path / "fake_rust.exe").write_text("", encoding="utf-8")
    monkeypatch.setattr(E, "load_uni_checkpoint", lambda ckpt, dev: (fake_model, fake_cfg, fake_meta))
    monkeypatch.setattr(E, "apply_raw_decode_overrides", lambda args, model=None: None)
    monkeypatch.setattr(E, "_get_model_router", lambda model: None)
    monkeypatch.setattr(E, "override_router_eval_thr", lambda m, t: nsi.contextlib.nullcontext())
    monkeypatch.setattr(E, "override_router_percentile_border_thr", lambda m, b: nsi.contextlib.nullcontext())
    monkeypatch.setattr(nsi.preprocess_dewarp, "oemer_staffline_vertical_dewarp", lambda im, **kw: (im, {}))

    call_idx = {"i": 0}
    synth_prose = _synthetic_prose_out()

    def _fake_decode_cand(**kwargs):
        idx = call_idx["i"]
        call_idx["i"] += 1
        if idx == 0:
            toks = ["clef-G2", "4c"]
        else:
            toks = []  # NC empty abstention
        return {
            "view": "orig",
            "toks": toks,
            "hyp_toks": toks,
            "hit_eos": True,
            "mean_logprob": -0.1,
            "mtp_acc": None,
            "sys_count_pred": 1.0 if idx == 0 else 0.0,
            "rewind_telemetry": None,
            "prose_layout_out": synth_prose if with_prose_head else None,
            "emitted_sys": 1 if idx == 0 else 0,
            "rest_bar_excess": 0,
            "rest_bar_excess_unreferenced": True,
            "pf": {"truncated": False, "no_eos": False, "rest_bar_hyp": 0, "rest_bar_excess": 0},
        }

    monkeypatch.setattr(nsi, "_decode_view_candidate", _fake_decode_cand)
    monkeypatch.setattr(
        nsi,
        "bekern_to_musicxml",
        lambda toks, **kw: '<score-partwise version="3.1"><part id="P1"><measure number="1"/></part></score-partwise>',
    )

    argv = [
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
    ]
    if not cli_flag:
        argv.append("--no-emit-ocr-regions")
    monkeypatch.setattr(sys, "argv", argv)

    rc = nsi.main()
    assert rc == 0

    # MusicXML + NC abstention untouched in all modes
    assert (pred_dir / "p_music.musicxml").is_file()
    assert (pred_dir / "p_nc.musicxml").read_text(encoding="utf-8") == nsi.EMPTY_VALID_MUSICXML

    flags_data = json.loads((pred_dir / "ns_infer_flags.json").read_text(encoding="utf-8"))
    assert flags_data["rust"] == 1
    assert flags_data["empty_abstain"] == 1

    expect_ocr = with_prose_head and cli_flag
    assert flags_data["ocr_regions_enabled"] is expect_ocr
    if expect_ocr:
        assert (pred_dir / "ocr_regions" / "p_music.ocr.json").is_file()
        assert (pred_dir / "ocr_regions" / "p_nc.ocr.json").is_file()
        assert (pred_dir / "ocr_regions_summary.json").is_file()
        telem = flags_data["ocr_regions_telemetry"]
        assert telem["n_pages"] == 2
        assert telem["total_regions"] == 3  # 3 regions on p_music; p_nc suppressed on empty_abstain
        assert telem["rotated_region_count"] == 1
        assert telem["per_class_counts"]["title"] == 1
        assert telem["per_class_counts"]["part_label"] == 1
        assert telem["per_class_counts"]["page_number"] == 1
    else:
        assert "ocr_regions_telemetry" not in flags_data
        assert not (pred_dir / "ocr_regions_summary.json").exists()
        assert not (pred_dir / "ocr_regions").exists()


def test_recipe_iter31_prose_refresh_builds_valid_train_cli():
    r_standalone = rec.recipe_iter31_prose_refresh()
    assert r_standalone.tag == "iter31_prose_refresh"
    assert r_standalone.preset == "v3_rebalanced_140m"
    assert rec.get_recipe("iter31_prose_refresh").tag == "iter31_prose_refresh"

    # Also exposed as post-SFT stage on iter31
    r_iter31 = rec.get_recipe("iter31")
    st_from_iter31 = r_iter31.stage("prose_refresh")
    st_standalone = r_standalone.stage("prose_refresh")
    assert st_from_iter31.flags == st_standalone.flags

    parser = tv2.build_arg_parser()
    for plat in ("local", "colab_a100", "colab_h100"):
        cmd, _ = rec.build_train_cmd(
            recipe=r_standalone,
            stage="prose_refresh",
            platform=plat,
            python_exe="python",
            train_script="tmp-train/mvd/train_uni_v2.py",
            out_dir="D:/tmp/iter31_prose_refresh",
            init_from="D:/tmp/iter31_s2/step_012000_ema.pt",
            inputs={"--fullpage-manifest": "D:/tmp/prose_layout_gt_manifest.jsonl"},
        )
        assert "--train-prose-head-only" in cmd
        assert "--channels-last" not in cmd
        ns = parser.parse_args(cmd[3:])
        assert ns.train_prose_head_only is True
        assert ns.preset == "v3_rebalanced_140m"
        assert ns.prose_layout_loss_weight == pytest.approx(1.0)
        assert ns.bf16 is True
        assert ns.init_from == "D:/tmp/iter31_s2/step_012000_ema.pt"
        assert ns.fullpage_manifest == "D:/tmp/prose_layout_gt_manifest.jsonl"
        if plat == "local":
            assert ns.no_cudnn is True
            assert ns.batch_size == 1

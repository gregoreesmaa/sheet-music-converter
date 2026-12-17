"""End-to-end CPU integration tests for UniOMR v2 iter37 upgrades."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pytest
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import export_uni_v2_onnx
import iter_recipe
import jepa_hw_ssl
import tag_insert_editor
import train_grpo_rlvr
import train_uni_v2
from uni_omr import GPUEmaShadow
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net


def _tiny_cfg(**overrides: Any) -> UniOMRv2Config:
    base = dict(
        use_yoco_cla=True,
        use_diff_cross_attn=True,
        use_coordkey_ca=True,
        use_chained_mtp=True,
        use_quantvla_head_temp=True,
        use_resformer_v_res=True,
        n_dec_layers=4,
        mtp_k=2,
        keep_ratio=0.5,
        dynamic_routing=False,
        grad_checkpoint=False,
    )
    base.update(overrides)
    return train_uni_v2.build_v2_config("tiny", **base)


def test_default_flags_backward_compatible_and_bit_identical() -> None:
    cfg = train_uni_v2.build_v2_config("tiny")
    assert cfg.use_upgear_head is False
    assert cfg.use_system_ribbon_head is False
    assert cfg.use_query_spatial_bias is False
    assert cfg.use_tag_insert_editor is False
    assert cfg.tag_insert_canvas_len == 48

    net = UniOMRv2Net(cfg).eval()
    assert net.upgear_head is None
    assert net.system_ribbon_head is None
    assert net.tag_insert_editor is None
    for layer in net.dec_layers:
        assert layer.cross_attn.query_spatial_bias is None
        assert layer.self_attn.query_spatial_bias is None

    args = train_uni_v2.build_arg_parser().parse_args([])
    assert args.use_upgear_head is False
    assert args.upgear_loss_weight == 0.0
    assert args.use_system_ribbon_head is False
    assert args.system_ribbon_loss_weight == 0.0
    assert args.query_spatial_bias is False
    assert args.use_tag_insert_editor is False
    assert args.tag_insert_loss_weight == 0.0
    assert args.jepa_unlabeled_manifest == ""
    assert args.jepa_prob == 0.0
    assert args.jepa_loss_weight == 0.0
    assert args.jepa_vis_anchor_weight == 0.0
    assert args.jepa_vicreg_var_weight == 0.0
    assert args.jepa_vicreg_cov_weight == 0.0
    assert args.jepa_mask_min == 0.0
    assert args.jepa_mask_max == 0.0
    assert args.online_jit_hwsim_scorestroke_prob == 0.0
    assert args.online_jit_hwsim_scorestroke_blend == 0.0
    assert args.online_jit_hwsim_jazz_prob == 0.0


def test_warm_start_parity_and_strip_aux_heads() -> None:
    torch.manual_seed(7)
    base_cfg = _tiny_cfg()
    i37_cfg = _tiny_cfg(
        use_upgear_head=True,
        use_system_ribbon_head=True,
        use_query_spatial_bias=True,
        use_tag_insert_editor=True,
    )

    m_base = UniOMRv2Net(base_cfg).eval()
    m_i37 = UniOMRv2Net(i37_cfg).eval()

    inc = m_i37.load_state_dict(m_base.state_dict(), strict=False)
    assert inc.unexpected_keys == []
    assert inc.missing_keys
    allowed_prefixes = (
        "upgear_head.",
        "system_ribbon_head.",
        "tag_insert_editor.",
    )
    for k in inc.missing_keys:
        assert k.startswith(allowed_prefixes) or ".cross_attn.query_spatial_bias." in k, k

    imgs = torch.rand(1, 3, 64, 64)
    tgt_ids = torch.tensor([[1, 5, 7, 9, 2]], dtype=torch.long)
    with torch.no_grad():
        out_base = m_base(imgs, tgt_ids)
        out_i37 = m_i37(imgs, tgt_ids)

    diff = float((out_base["logits"] - out_i37["logits"]).abs().max().item())
    assert diff == 0.0
    assert out_i37["upgear_pred"] is not None and tuple(out_i37["upgear_pred"].shape) == (1, 4)
    assert out_i37["system_ribbons"] is not None and tuple(out_i37["system_ribbons"].shape) == (1, 16, 6)
    assert out_i37.get("mem_final") is not None

    # Even with zero-init spatial_bias_alpha == 0, backward gives non-zero alpha grad.
    m_i37.train()
    m_i37.zero_grad(set_to_none=True)
    out_tr = m_i37(imgs, tgt_ids)
    out_tr["logits"].pow(2).mean().backward()
    alpha_grads = [
        float(layer.cross_attn.query_spatial_bias.spatial_bias_alpha.grad.abs().sum().item())
        for layer in m_i37.dec_layers
        if layer.cross_attn.query_spatial_bias is not None
        and layer.cross_attn.query_spatial_bias.spatial_bias_alpha.grad is not None
    ]
    assert alpha_grads and all(g > 0.0 for g in alpha_grads)

    # strip_aux_heads keeps inference heads when strip_mtp=False, strips all when strip_mtp=True.
    m_i37.strip_aux_heads(strip_mtp=False)
    assert m_i37.upgear_head is not None
    assert m_i37.system_ribbon_head is not None
    assert m_i37.tag_insert_editor is not None
    m_i37.strip_aux_heads(strip_mtp=True)
    assert m_i37.upgear_head is None
    assert m_i37.system_ribbon_head is None
    assert m_i37.tag_insert_editor is None


def test_jepa_encode_only_functional_call_backward_skips_decoder() -> None:
    torch.manual_seed(11)
    cfg = _tiny_cfg(
        use_upgear_head=True,
        use_system_ribbon_head=True,
        use_query_spatial_bias=True,
        use_tag_insert_editor=True,
    )
    model = UniOMRv2Net(cfg)
    for n, _ in model.named_parameters():
        assert "jepa" not in n.lower()
        assert "mask_token" not in n.lower()

    jepa_head = jepa_hw_ssl.JointSFTJEPAHead(d_model=cfg.d_model)
    jepa_opt = jepa_hw_ssl.build_jepa_optimizer(jepa_head, lr=1e-4)
    ema = GPUEmaShadow(model, decay=0.99, update_every=1, use_warmup=False)

    imgs = torch.rand(2, 3, 64, 64)
    model.eval()
    with torch.no_grad():
        ema_out = torch.func.functional_call(
            model,
            ema.shadow,
            args=(imgs,),
            kwargs={"tgt_ids": None, "encode_only": True, "return_aux": False},
        )
    assert set(("mem_levels", "aux_enc", "router_info", "mem_final")).issubset(ema_out.keys())
    rinfo = ema_out["router_info"]
    fg_mask = jepa_hw_ssl.anisotropic_staff_measure_mask(
        rinfo["grid_hw"], rinfo["kept_idx"], mask_min=0.30, mask_max=0.50, rng=123
    )

    model.train()
    model.zero_grad(set_to_none=True)
    jepa_opt.zero_grad(set_to_none=True)
    stu_mem_levels, stu_aux, _ = model.encode_image(
        imgs,
        return_aux=True,
        forced_router_state=rinfo,
        jepa_fg_mask=fg_mask,
        jepa_mask_token=jepa_head.mask_token,
    )
    jlosses = jepa_hw_ssl.compute_jepa_hw_ssl_loss(
        jepa_head,
        stu_mem_levels[-1],
        ema_out["mem_final"].detach(),
        fg_mask,
        vis_anchor_weight=0.15,
        vicreg_var_weight=0.10,
        vicreg_cov_weight=0.004,
        stroke_hog_pred=stu_aux.get("stroke_hog_pred"),
        images=imgs,
        stroke_hog_weight=0.05,
    )
    jlosses["loss"].backward()

    enc_grad_sum = sum(
        float(p.grad.abs().sum().item())
        for p in model.encoder.parameters()
        if p.grad is not None
    )
    jepa_grad_sum = sum(
        float(p.grad.abs().sum().item())
        for p in jepa_head.parameters()
        if p.grad is not None
    )
    assert enc_grad_sum > 0.0
    assert jepa_grad_sum > 0.0
    assert jepa_head.mask_token.grad is not None
    assert float(jepa_head.mask_token.grad.abs().sum().item()) > 0.0

    # Decoder & TagInsertEditor receive ZERO gradients on JEPA micro-step.
    for mod in (model.dec_layers, model.tok_emb, model.lm_head, model.dec_norm, model.mtp_heads, model.tag_insert_editor):
        assert mod is not None
        for p in mod.parameters():
            assert p.grad is None

    jepa_opt.step()


def test_tag_insert_editor_forward_and_loss_backward() -> None:
    torch.manual_seed(17)
    cfg = _tiny_cfg(use_tag_insert_editor=True, use_query_spatial_bias=True)
    model = UniOMRv2Net(cfg).train()
    imgs = torch.rand(2, 3, 64, 64)
    seq = torch.tensor(
        [
            [1, 10, 11, 12, 13, 14, 15, 16, 17, 2],
            [1, 20, 21, 22, 23, 24, 25, 0, 0, 0],
        ],
        dtype=torch.long,
    )

    # Normal forward_and_loss_v2 path
    model.zero_grad(set_to_none=True)
    losses, _ = train_uni_v2.forward_and_loss_v2(
        model, imgs, seq, tag_insert_loss_weight=0.20
    )
    assert "tag_insert_loss" in losses
    assert torch.isfinite(losses["tag_insert_loss"])
    losses["loss"].backward()
    assert model.tag_insert_editor is not None
    ti_grads = [
        float(p.grad.abs().sum().item())
        for p in model.tag_insert_editor.parameters()
        if p.grad is not None
    ]
    assert ti_grads and sum(ti_grads) > 0.0

    # CASS path also exposes mem_final and computes tag_insert_loss
    model.zero_grad(set_to_none=True)
    losses_cass, out_cass = train_uni_v2.forward_and_loss_v2(
        model, imgs, seq, cass_prob=0.5, cass_batch_prob=1.0, tag_insert_loss_weight=0.20
    )
    assert out_cass.get("mem_final") is not None
    assert "tag_insert_loss" in losses_cass
    assert torch.isfinite(losses_cass["tag_insert_loss"])
    losses_cass["loss"].backward()


def test_recipe_iter37_cli_and_denylist() -> None:
    rec = iter_recipe.get_recipe("iter37")
    s2 = rec.stage("s2_full")
    expected_flags = {
        "--use-upgear-head": True,
        "--use-system-ribbon-head": True,
        "--query-spatial-bias": True,
        "--use-tag-insert-editor": True,
        "--tag-insert-loss-weight": 0.05,
        "--stroke-hog-weight": 0.05,
        "--jepa-prob": 0.125,
        "--jepa-vis-anchor-weight": 0.15,
        "--jepa-vicreg-var-weight": 0.10,
        "--jepa-vicreg-cov-weight": 0.004,
        "--jepa-unlabeled-manifest": r"D:\tmp\iter37_unlabeled_real_hw_jepa_clean.jsonl",
        "--online-jit-hwsim-scorestroke-prob": 0.35,
        "--online-jit-hwsim-jazz-prob": 0.15,
        "--fullpage-manifest": r"D:\tmp\uni_fullpage_v3_140m_v8_unpoisoned.jsonl",
        "--online-jit-render-catalog": r"D:\tmp\symbolic_score_catalog_iter36.jsonl",
    }
    for k, v in expected_flags.items():
        assert s2.flags.get(k) == v, f"mismatch for {k}: {s2.flags.get(k)!r} != {v!r}"

    cmd, warns = iter_recipe.build_train_cmd(
        recipe=rec,
        stage="s2_full",
        platform="local",
        python_exe="python",
        train_script="tmp-train/mvd/train_uni_v2.py",
        out_dir="OUT_I37",
    )
    assert warns == []

    parsed = train_uni_v2.build_arg_parser().parse_args(cmd[3:])
    assert parsed.use_upgear_head is True
    assert parsed.use_system_ribbon_head is True
    assert parsed.query_spatial_bias is True
    assert parsed.use_tag_insert_editor is True
    assert parsed.tag_insert_loss_weight == pytest.approx(0.05)
    assert parsed.stroke_hog_weight == pytest.approx(0.05)
    assert parsed.jepa_prob == pytest.approx(0.125)
    assert parsed.jepa_vis_anchor_weight == pytest.approx(0.15)
    assert parsed.jepa_vicreg_var_weight == pytest.approx(0.10)
    assert parsed.jepa_vicreg_cov_weight == pytest.approx(0.004)
    assert parsed.jepa_unlabeled_manifest == r"D:\tmp\iter37_unlabeled_real_hw_jepa_clean.jsonl"
    assert parsed.fullpage_manifest == r"D:\tmp\uni_fullpage_v3_140m_v8_unpoisoned.jsonl"
    assert parsed.online_jit_hwsim_scorestroke_prob == pytest.approx(0.35)
    assert parsed.online_jit_hwsim_jazz_prob == pytest.approx(0.15)

    built_cfg = train_uni_v2._build_cfg_from_args(parsed)
    assert built_cfg.use_upgear_head is True
    assert built_cfg.use_system_ribbon_head is True
    assert built_cfg.use_query_spatial_bias is True
    assert built_cfg.use_tag_insert_editor is True

    assert "--jepa-unlabeled-manifest" in iter_recipe.INPUT_PATH_FLAGS
    with pytest.raises(ValueError, match="denylist"):
        iter_recipe.build_train_cmd(
            recipe=rec,
            stage="s2_full",
            platform="local",
            python_exe="python",
            train_script="tmp-train/mvd/train_uni_v2.py",
            out_dir="OUT_I37",
            inputs={"--jepa-unlabeled-manifest": r"D:\data\omr-northstar\leak.jsonl"},
        )


def test_rlvr_load_ref_tokens_strips_lyrics_always_ocr(tmp_path: Path) -> None:
    s1 = tmp_path / "sys1.bekern"
    s2 = tmp_path / "sys2.bekern"
    s1.write_text(
        "<schema:full> 4c <harm> Cmaj7 </text_span> dyn-f <sys_lyr> v=1 @0 Hello lyr-beg @1 world lyr-end </text_span>",
        encoding="utf-8",
    )
    s2.write_text(
        "<schema:full> <tempo> Allegro </text_span> <sys_lyr:alt> @0 Singing </text_span> 4d",
        encoding="utf-8",
    )
    toks = train_grpo_rlvr.load_ref_tokens_from_files([s1, s2])
    assert "Hello" not in toks
    assert "world" not in toks
    assert "Singing" not in toks
    for keep in ("4c", "<harm>", "Cmaj7", "dyn-f", "<sys_lyr>", "v=1", "@0", "lyr-beg", "@1", "lyr-end", "<sys>", "<tempo>", "Allegro", "4d"):
        assert keep in toks


def test_run_train_v2_jepa_micro_batch_and_checkpoint_save(tmp_path: Path) -> None:
    from PIL import Image

    img_dir = tmp_path / "imgs"
    img_dir.mkdir(parents=True)
    rows: List[str] = []
    for i in range(2):
        p = img_dir / f"hw_{i}.png"
        Image.fromarray(np.full((64, 64, 3), 230 - 10 * i, dtype=np.uint8)).save(p)
        rows.append(json.dumps({"image_path": str(p), "license_spdx": "CC0-1.0"}))
    jepa_manifest = tmp_path / "unlabeled_hw.jsonl"
    jepa_manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "run_out"
    args = train_uni_v2.build_arg_parser().parse_args(
        [
            "--preset", "tiny",
            "--steps", "1",
            "--batch-size", "1",
            "--grad-accum", "2",
            "--seq-len", "16",
            "--no-eval",
            "--no-auto-post-sft-rlvr",
            "--out-dir", str(out_dir),
            "--gpu-ema-decay", "0.99",
            "--use-upgear-head",
            "--use-system-ribbon-head",
            "--query-spatial-bias",
            "--use-tag-insert-editor",
            "--tag-insert-loss-weight", "0.20",
            "--jepa-unlabeled-manifest", str(jepa_manifest),
            "--jepa-prob", "1.0",
            "--jepa-vis-anchor-weight", "0.15",
            "--jepa-vicreg-var-weight", "0.10",
            "--jepa-vicreg-cov-weight", "0.004",
        ]
    )
    res = train_uni_v2.run_train_v2(args)
    assert res["steps"] == 1
    assert len(res["history"]) == 1
    assert res["history"][0]["jepa_loss"] > 0.0
    assert (out_dir / "jepa_head_latest.pt").is_file()


def test_onnx_export_iter37_heads_and_spatial_bias_parity(tmp_path: Path) -> None:
    import onnxruntime as ort

    torch.manual_seed(23)
    cfg = _tiny_cfg(
        use_upgear_head=True,
        use_system_ribbon_head=True,
        use_query_spatial_bias=True,
        use_tag_insert_editor=True,
    )
    model = UniOMRv2Net(cfg).eval()
    # Non-zero spatial_bias_alpha so QueryBoundedSpatialBias actively contributes to attention scores.
    with torch.no_grad():
        for layer in model.dec_layers:
            if layer.cross_attn.query_spatial_bias is not None:
                layer.cross_attn.query_spatial_bias.spatial_bias_alpha.fill_(0.5)

    out_dir = tmp_path / "onnx_i37"
    manifest = export_uni_v2_onnx.export_all_targets(
        model,
        cfg,
        out_dir,
        targets=("cpu",),
        opset=17,
        quantize=False,
        dummy_hw=(64, 64),
        npu_k_mem=32,
    )
    assert manifest["model"]["has_upgear_head"] is True
    assert manifest["model"]["has_system_ribbon_head"] is True
    assert manifest["model"]["use_query_spatial_bias"] is True
    assert manifest["model"]["has_tag_insert_editor"] is True
    assert (out_dir / "tag_insert_editor.onnx").is_file()

    enc_path = out_dir / "cpu" / "uni_omr_v2_encoder.onnx"
    dec_path = out_dir / "cpu" / "uni_omr_v2_decoder.onnx"
    enc_sess = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(dec_path), providers=["CPUExecutionProvider"])

    enc_out_names = [o.name for o in enc_sess.get_outputs()]
    assert "upgear_pred" in enc_out_names
    assert "system_ribbons" in enc_out_names
    assert "mem_y_norm" in enc_out_names
    assert "mem_y_norm" in [i.name for i in dec_sess.get_inputs()]

    enc_wrap = export_uni_v2_onnx.UniOMRv2EncoderONNX(model, use_chunked_sdpa=True).eval()
    dec_wrap = export_uni_v2_onnx.UniOMRv2DecoderDynamicONNX(model).eval()

    img = torch.rand(1, 3, 80, 96, dtype=torch.float32)
    with torch.no_grad():
        pt_enc = enc_wrap(img)
    ort_enc = enc_sess.run(None, {"image": img.numpy()})
    enc_map = dict(zip(enc_out_names, ort_enc))
    assert enc_map["upgear_pred"].shape == (1, 4)
    assert enc_map["system_ribbons"].shape == (1, 16, 6)
    n_dec = cfg.n_dec_layers
    assert enc_map["mem_y_norm"].shape == (1, enc_map["cross_k_0"].shape[2])
    for pt_t, ort_arr in zip(pt_enc, ort_enc):
        assert float(np.max(np.abs(pt_t.numpy() - ort_arr))) < 1e-4

    toks = torch.tensor([[1, 5, 7]], dtype=torch.long)
    step_pos = torch.tensor([0], dtype=torch.long)
    self_kv_h = export_uni_v2_onnx._yoco_self_kv_heads(cfg)
    head_dim = cfg.d_model // cfg.n_heads
    past_ks = [torch.zeros(1, self_kv_h, 0, head_dim, dtype=torch.float32) for _ in range(n_dec)]
    past_vs = [torch.zeros(1, self_kv_h, 0, head_dim, dtype=torch.float32) for _ in range(n_dec)]
    cross_ks = [torch.from_numpy(enc_map[f"cross_k_{i}"]) for i in range(n_dec)]
    cross_vs = [torch.from_numpy(enc_map[f"cross_v_{i}"]) for i in range(n_dec)]
    mem_y_norm = torch.from_numpy(enc_map["mem_y_norm"])

    with torch.no_grad():
        pt_dec = dec_wrap(toks, step_pos, *past_ks, *past_vs, *cross_ks, *cross_vs, mem_y_norm)

    feed: Dict[str, np.ndarray] = {
        "token_ids": toks.numpy(),
        "step_pos": step_pos.numpy(),
        "mem_y_norm": enc_map["mem_y_norm"],
    }
    for i in range(n_dec):
        feed[f"past_k_{i}"] = past_ks[i].numpy()
        feed[f"past_v_{i}"] = past_vs[i].numpy()
        feed[f"cross_k_{i}"] = enc_map[f"cross_k_{i}"]
        feed[f"cross_v_{i}"] = enc_map[f"cross_v_{i}"]
    ort_dec = dec_sess.run(None, feed)
    assert float(np.max(np.abs(pt_dec[0].numpy() - ort_dec[0]))) < 1e-4

    ti_meta = export_uni_v2_onnx.export_tag_insert_editor_onnx(
        model.tag_insert_editor,
        model.tok_emb,
        model.lm_head,
        tmp_path / "ti_verified.onnx",
        static_k_mem=int(mem_y_norm.shape[1]),
        opset=17,
        verify_parity=True,
    )
    assert ti_meta["forbidden_ops"] == []
    assert ti_meta["max_rank"] <= 4
    assert ti_meta["max_abs_diff"] is not None and ti_meta["max_abs_diff"] < 1e-4

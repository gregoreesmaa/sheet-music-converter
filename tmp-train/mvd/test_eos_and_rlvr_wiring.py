"""CPU-only unit tests for Permanent Root-Cause Fix 2:
1. --eos-token-loss-weight (default 5.0) CE weight vector & forward_and_loss_v2 wiring.
2. _cap_token_ids trailing-EOS preservation (len == max_seq_len + 1) & truncation telemetry.
3. RLVR wiring: sys_count_pred + hit_eos passed to score_bekern_rollout,
   build_post_sft_rlvr_args disabling online_jit_render & setting T=0.85,
   and rlvr_stats persisted into train_log.jsonl cleanly.
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest
import torch

torch.set_num_threads(2)

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_full  # noqa: E402
import data  # noqa: E402
import train_uni_v2 as tv2  # noqa: E402
import uni_omr  # noqa: E402
from uni_omr_v2 import UniOMRv2Net  # noqa: E402
from train_uni_v2 import build_v2_config  # noqa: E402


# ---------------------------------------------------------------------------
# 1. EOS CE Loss Weight Tests
# ---------------------------------------------------------------------------


def test_eos_token_loss_weight_cli_default_and_override() -> None:
    ap = tv2.build_arg_parser()
    defaults = ap.parse_args([])
    assert math.isclose(defaults.eos_token_loss_weight, 5.0, abs_tol=1e-6)

    custom = ap.parse_args(["--eos-token-loss-weight", "7.5"])
    assert math.isclose(custom.eos_token_loss_weight, 7.5, abs_tol=1e-6)


@pytest.mark.parametrize("vocab_size", [uni_omr.VOCAB_SIZE, bekern_full.FULL_VOCAB_SIZE])
def test_build_ce_token_weights_assigns_eos_weight(vocab_size: int) -> None:
    w_base = tv2.build_ce_token_weights(
        vocab_size,
        state_weight=2.5,
        expr_weight=1.5,
        struct_weight=3.0,
        eos_weight=1.0,
    )
    w_eos = tv2.build_ce_token_weights(
        vocab_size,
        state_weight=2.5,
        expr_weight=1.5,
        struct_weight=3.0,
        eos_weight=5.0,
    )
    assert math.isclose(float(w_base[tv2.EOS_ID].item()), 1.0, abs_tol=1e-6)
    assert math.isclose(float(w_eos[tv2.EOS_ID].item()), 5.0, abs_tol=1e-6)

    # Non-EOS tokens must be bit-identical between eos_weight=1.0 and eos_weight=5.0
    mask = torch.ones(vocab_size, dtype=torch.bool)
    mask[tv2.EOS_ID] = False
    assert torch.equal(w_base[mask], w_eos[mask])


def test_forward_and_loss_v2_applies_eos_token_loss_weight() -> None:
    torch.manual_seed(11)
    cfg = build_v2_config(
        "tiny",
        use_sys_y_aux=False,
        use_sys_count_aux=False,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
    )
    model = UniOMRv2Net(cfg)
    model.eval()
    images = torch.rand(1, 3, 64, 64)
    toks = ["clef-G-2", "key+0", "time-4-4", "quarter", "C", "4", "bar"]
    seq = torch.tensor([[tv2.BOS_ID] + [data.TOKEN_TO_ID[t] for t in toks] + [tv2.EOS_ID]], dtype=torch.long)

    with torch.no_grad():
        losses_w1, _ = tv2.forward_and_loss_v2(
            model,
            images,
            seq,
            eos_token_loss_weight=1.0,
            mtp_loss_weight=0.0,
            saliency_loss_weight=0.0,
            sys_y_loss_weight=0.0,
            sys_count_loss_weight=0.0,
            staff_seg_loss_weight=0.0,
            stroke_hog_weight=0.0,
            label_smoothing=0.0,
            device=torch.device("cpu"),
        )
        losses_w5, _ = tv2.forward_and_loss_v2(
            model,
            images,
            seq,
            eos_token_loss_weight=5.0,
            mtp_loss_weight=0.0,
            saliency_loss_weight=0.0,
            sys_y_loss_weight=0.0,
            sys_count_loss_weight=0.0,
            staff_seg_loss_weight=0.0,
            stroke_hog_weight=0.0,
            label_smoothing=0.0,
            device=torch.device("cpu"),
        )
    assert torch.isfinite(losses_w1["ce_loss"])
    assert torch.isfinite(losses_w5["ce_loss"])
    assert not torch.isclose(losses_w1["ce_loss"], losses_w5["ce_loss"], atol=1e-5)


def test_eos_token_loss_weight_rejects_below_one() -> None:
    args = tv2.build_arg_parser().parse_args(
        ["--preset", "tiny", "--dry-run", "--steps", "1", "--eos-token-loss-weight", "0.5"]
    )
    with pytest.raises(ValueError, match="eos-token-loss-weight"):
        tv2.run_train_v2(args)


# ---------------------------------------------------------------------------
# 2. _cap_token_ids Truncation Cure & Telemetry Tests
# ---------------------------------------------------------------------------


def test_cap_token_ids_preserves_trailing_eos_at_plus_one_and_tracks_truncation() -> None:
    uni_omr.reset_cap_truncation_stats()

    # 1. Under limit -> unchanged, zero truncations
    short_ids = [uni_omr.BOS_ID, 10, 11, 12, uni_omr.EOS_ID]
    assert uni_omr._cap_token_ids(short_ids, 10) == short_ids
    assert uni_omr.get_cap_truncation_stats() == {
        "cap_truncated_count": 0,
        "eos_truncated_count": 0,
    }

    # 2. Exact boundary len == max_seq_len + 1 ending in EOS_ID -> preserve EOS_ID!
    boundary_ids = [uni_omr.BOS_ID] + list(range(10, 29)) + [uni_omr.EOS_ID]  # len=21
    assert len(boundary_ids) == 21
    kept = uni_omr._cap_token_ids(boundary_ids, 20)
    assert kept == boundary_ids
    assert kept[-1] == uni_omr.EOS_ID
    assert uni_omr.get_cap_truncation_stats() == {
        "cap_truncated_count": 0,
        "eos_truncated_count": 0,
    }

    # 3. Genuine over-length truncation -> never fabricates premature EOS_ID, records telemetry
    long_ids = [uni_omr.BOS_ID] + list(range(10, 50)) + [uni_omr.EOS_ID]  # len=42
    capped = uni_omr._cap_token_ids(long_ids, 20)
    assert len(capped) == 20
    assert capped == long_ids[:20]
    assert uni_omr.EOS_ID not in capped
    assert uni_omr.get_cap_truncation_stats() == {
        "cap_truncated_count": 1,
        "eos_truncated_count": 1,
    }


# ---------------------------------------------------------------------------
# 3. RLVR Wiring Tests (sys_count_pred, hit_eos, build_post_sft_rlvr_args, logging)
# ---------------------------------------------------------------------------


def test_build_post_sft_rlvr_args_disables_jit_and_sets_temp_085(tmp_path: Path) -> None:
    ap = tv2.build_arg_parser()

    # CLI supports --no-online-jit-render explicitly
    parsed_no_jit = ap.parse_args(["--online-jit-render", "--no-online-jit-render"])
    assert parsed_no_jit.online_jit_render is False

    # Default --rlvr-temp is 0.85
    assert math.isclose(ap.parse_args([]).rlvr_temp, 0.85, abs_tol=1e-6)

    # SFT args with --online-jit-render and lower temp (0.70) -> post-SFT RLVR disables JIT & raises temp to 0.85
    sft_args = ap.parse_args(
        [
            "--preset", "v3_rebalanced_140m",
            "--steps", "10000",
            "--out-dir", str(tmp_path / "sft"),
            "--online-jit-render",
            "--rlvr-temp", "0.70",
        ]
    )
    assert sft_args.online_jit_render is True
    rlvr_args = tv2.build_post_sft_rlvr_args(sft_args, tmp_path / "sft" / "ema.pt")
    assert rlvr_args.online_jit_render is False
    assert math.isclose(rlvr_args.rlvr_temp, 0.85, abs_tol=1e-6)

    # Higher explicit temp (0.95) is preserved
    sft_args_hi = ap.parse_args(
        [
            "--preset", "v3_rebalanced_140m",
            "--steps", "10000",
            "--out-dir", str(tmp_path / "sft_hi"),
            "--rlvr-temp", "0.95",
        ]
    )
    rlvr_args_hi = tv2.build_post_sft_rlvr_args(sft_args_hi, tmp_path / "sft_hi" / "ema.pt")
    assert math.isclose(rlvr_args_hi.rlvr_temp, 0.95, abs_tol=1e-6)


def test_rlvr_grpo_step_wires_sys_count_pred_and_hit_eos() -> None:
    torch.manual_seed(13)
    cfg = build_v2_config(
        "tiny",
        use_sys_count_aux=True,
        use_sys_y_aux=False,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
    )
    model = UniOMRv2Net(cfg)
    ref_model = copy.deepcopy(model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    images = torch.rand(1, 3, 64, 64)
    ref_toks = ["clef-G-2", "key+0", "time-4-4", "quarter", "C", "4", "bar"]
    seq = torch.tensor([[tv2.BOS_ID] + [data.TOKEN_TO_ID[t] for t in ref_toks] + [tv2.EOS_ID]], dtype=torch.long)

    captured_calls = []
    orig_scorer = tv2.score_bekern_rollout

    def _spy_scorer(*args, **kwargs):
        captured_calls.append(dict(kwargs))
        return orig_scorer(*args, **kwargs)

    with patch.object(tv2, "score_bekern_rollout", side_effect=_spy_scorer):
        losses, stats = tv2.rlvr_grpo_step(
            model,
            ref_model,
            images,
            seq,
            group_size=2,
            temperature=0.85,
            max_len=10,
            use_bf16=False,
            device=torch.device("cpu"),
        )

    assert len(captured_calls) == 2
    for call_kw in captured_calls:
        assert "sys_count_pred" in call_kw
        assert call_kw["sys_count_pred"] is not None
        assert math.isfinite(float(call_kw["sys_count_pred"]))
        assert "hit_eos" in call_kw
        assert isinstance(call_kw["hit_eos"], bool)

    for key in (
        "tail_bar_loop_penalty_mean",
        "multirest_double_emit_penalty_mean",
        "sys_count_alignment_penalty_mean",
        "hit_eos_rate",
    ):
        assert key in stats, f"Missing {key} in rlvr_grpo_step stats"
        assert math.isfinite(float(stats[key]))
    assert torch.isfinite(losses["loss"])


def test_rlvr_stats_persisted_to_train_log_jsonl(tmp_path: Path) -> None:
    torch.manual_seed(17)
    out_dir = tmp_path / "rlvr_log_run"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Create a tiny valid PNG + bekern manifest so run_train_v2 runs real (non-dry-run) train_log.jsonl
    from PIL import Image

    img_p = tmp_path / "page0.png"
    Image.new("RGB", (64, 64), color=(255, 255, 255)).save(img_p)
    bk_p = tmp_path / "page0-bekern.txt"
    bk_p.write_text("clef-G-2 key+0 time-4-4 quarter C 4 bar\n", encoding="utf-8")
    manifest_p = tmp_path / "manifest.jsonl"
    manifest_p.write_text(
        json.dumps({"image": str(img_p), "bekerns": [str(bk_p)], "domain": "printed"}) + "\n",
        encoding="utf-8",
    )

    # Save a tiny ref checkpoint
    cfg = build_v2_config("tiny", use_sys_count_aux=True)
    ref_model = UniOMRv2Net(cfg)
    ref_ckpt = tmp_path / "ref.pt"
    torch.save({"model": ref_model.state_dict(), "cfg": cfg.__dict__}, ref_ckpt)

    args = tv2.build_arg_parser().parse_args(
        [
            "--preset", "tiny",
            "--fullpage-manifest", str(manifest_p),
            "--curriculum", "fullpage",
            "--steps", "2",
            "--batch-size", "1",
            "--grad-accum", "1",
            "--fullpage-max-dim", "64",
            "--max-seq-len", "32",
            "--log-every", "1",
            "--eval-every", "0",
            "--save-every-minutes", "0",
            "--no-augment",
            "--init-from", str(ref_ckpt),
            "--rlvr-grpo",
            "--rlvr-ref-ckpt", str(ref_ckpt),
            "--rlvr-every", "1",
            "--rlvr-group-size", "2",
            "--rlvr-temp", "0.85",
            "--out-dir", str(out_dir),
            "--num-workers", "0",
        ]
    )
    tv2.run_train_v2(args)

    log_path = out_dir / "train_log.jsonl"
    assert log_path.is_file(), "train_log.jsonl was not written"
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    for row in rows:
        assert "+rlvr" in row["kind"]
        for k in (
            "rlvr_pg_loss",
            "rlvr_kl_loss",
            "rlvr_reward_mean",
            "rlvr_reward_std",
            "rlvr_r_meter_mean",
            "rlvr_expr_l3_f1_mean",
            "rlvr_dense_prm_active",
            "rlvr_tail_bar_loop_penalty_mean",
            "rlvr_multirest_double_emit_penalty_mean",
            "rlvr_sys_count_alignment_penalty_mean",
            "rlvr_span_balance_penalty_mean",
            "rlvr_spine_collapse_penalty_mean",
            "rlvr_staff_count_consistency_penalty_mean",
            "rlvr_hit_eos_rate",
        ):
            assert k in row, f"Missing {k} in train_log.jsonl row: {row.keys()}"
            assert math.isfinite(float(row[k]))


def test_visual_group_dro_buffered_flush_matches_immediate() -> None:
    """Deferred VisualGroupDRO buffering across micro-batches matches immediate update on flush()."""
    dro_imm = tv2.VisualGroupDRO(ema_decay=0.9, eta=0.3)
    dro_buf = tv2.VisualGroupDRO(ema_decay=0.9, eta=0.3)

    batches = [
        (["gA", "gB"], torch.tensor([1.2, 2.4])),
        (["gA", "gC"], torch.tensor([1.8, 0.7])),
        (["gB"], torch.tensor([2.1])),
    ]
    for keys, loss_t in batches:
        dro_imm.update(keys, loss_t.tolist())
        dro_buf.buffer_update(keys, loss_t)

    # Before flush, buffered DRO has not synced or mutated EMA yet
    assert dro_buf.group_loss_ema == {}
    dro_buf.flush()
    assert dro_buf.group_loss_ema.keys() == dro_imm.group_loss_ema.keys()
    for k in dro_imm.group_loss_ema:
        assert math.isclose(dro_buf.group_loss_ema[k], dro_imm.group_loss_ema[k], rel_tol=1e-6, abs_tol=1e-6)
        assert math.isclose(dro_buf.group_weights[k], dro_imm.group_weights[k], rel_tol=1e-6, abs_tol=1e-6)

    # clear_buffer discards pending tensors cleanly
    dro_buf.buffer_update(["gZ"], torch.tensor([9.9]))
    dro_buf.clear_buffer()
    dro_buf.flush()
    assert "gZ" not in dro_buf.group_loss_ema


def test_mixed_pseudo_sw_out_preserves_eos_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mixed-pseudo build_ce_token_weights in sw_out path must forward eos_weight=eos_w."""
    seen_eos_weights: list[float] = []
    orig_build = tv2.build_ce_token_weights

    def _spy_build(*args: object, **kwargs: object) -> torch.Tensor:
        seen_eos_weights.append(float(kwargs.get("eos_weight", 1.0)))
        return orig_build(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(tv2, "build_ce_token_weights", _spy_build)
    cfg = build_v2_config("tiny", bekern_full=True)
    model = UniOMRv2Net(cfg).eval()
    images = torch.zeros((2, 3, 64, 64), dtype=torch.float32)
    eos_id = cfg.resolved_eos_id()
    seq = torch.tensor(
        [[cfg.resolved_bos_id(), 10, 11, eos_id], [cfg.resolved_bos_id(), 12, 13, eos_id]],
        dtype=torch.long,
    )
    sw = torch.ones((2, 4), dtype=torch.float32)
    tv2.forward_and_loss_v2(
        model,
        images,
        seq,
        domains=["printed", "real_hw_pseudo"],
        struct_token_loss_weight=2.5,
        eos_token_loss_weight=3.5,
        pseudo_struct_rkl_weight=0.25,
        pseudo_ref_model=model,
        pseudo_rkl_damp_struct_ce=True,
        soft_token_weights=sw,
        device=torch.device("cpu"),
    )
    assert len(seen_eos_weights) >= 2
    assert all(math.isclose(w, 3.5, abs_tol=1e-6) for w in seen_eos_weights)


def test_pre_cooldown_checkpoint_persists_online_hpo_state(tmp_path: Path) -> None:
    """prepare_v2_pre_cooldown_payload & atomic_save_v2_pre_cooldown persist online_hpo_state."""
    cfg = build_v2_config("tiny")
    model = UniOMRv2Net(cfg)
    hpo_state = {"step_count": 7, "knobs": {"aug_prob": 0.42}, "bucket_weights": {"printed": 0.5}}
    snap_path = tv2.atomic_save_v2_pre_cooldown(
        tmp_path,
        model,
        cfg,
        step=100,
        online_hpo_state=hpo_state,
    )
    loaded = torch.load(snap_path, map_location="cpu", weights_only=False)
    assert loaded.get("pre_cooldown_snapshot") is True
    assert loaded.get("online_hpo_state") == hpo_state


def test_online_hpo_val_slice_derives_split_iter30_buckets() -> None:
    """_resolve_hpo_split_iter30 returns False for v13_iter29 and True for v14_iter30."""
    pairs = [
        {"image": "a.png", "domain": "synth_hw", "bekerns": ["clef-G-2"]},
        {"image": "b.png", "domain": "printed", "bekerns": ["clef-G-2"]},
    ]
    s_v13 = tv2.ArchivalStratifiedFullPageSampler(pairs, preset="v13_iter29")
    s_v14 = tv2.ArchivalStratifiedFullPageSampler(pairs, preset="v14_iter30")
    assert tv2._resolve_hpo_split_iter30(s_v13, "v13_iter29") is False
    assert tv2._resolve_hpo_split_iter30(s_v14, "v14_iter30") is True
    assert tv2._resolve_hpo_split_iter30(None, "v13_iter29") is False
    assert tv2._resolve_hpo_split_iter30(None, "v14_iter30") is True


# ---------------------------------------------------------------------------
# 4. Track-5 Phase-0 Fixes: DEFAULT_POST_SFT_RLVR_TAR, work_freq_alpha=0.5, Dense PRM
# ---------------------------------------------------------------------------


def test_default_post_sft_rlvr_tar_resolution_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DEFAULT_POST_SFT_RLVR_TAR points to mega_corpus_200gb with fallback to D:\\tmp."""
    assert tv2.DEFAULT_POST_SFT_RLVR_TAR == r"D:\tmp\mega_corpus_200gb\rlvr_megacorp_unlabeled_10k.tar"
    assert tv2.FALLBACK_POST_SFT_RLVR_TAR == r"D:\tmp\rlvr_megacorp_unlabeled_10k.tar"

    ap = tv2.build_arg_parser()
    sft_manifest = tmp_path / "sft_train.jsonl"
    sft_manifest.write_text("", encoding="utf-8")
    sft_args = ap.parse_args(
        [
            "--preset", "v3_rebalanced_140m",
            "--steps", "10000",
            "--out-dir", str(tmp_path / "sft"),
            "--fullpage-manifest", str(sft_manifest),
        ]
    )

    primary_tar = tmp_path / "mega_corpus_200gb" / "rlvr_megacorp_unlabeled_10k.tar"
    primary_jsonl = primary_tar.with_suffix(".jsonl")
    fallback_tar = tmp_path / "rlvr_megacorp_unlabeled_10k.tar"
    fallback_jsonl = fallback_tar.with_suffix(".jsonl")

    monkeypatch.setattr(tv2, "DEFAULT_POST_SFT_RLVR_TAR", str(primary_tar))
    monkeypatch.setattr(tv2, "FALLBACK_POST_SFT_RLVR_TAR", str(fallback_tar))

    # 1. Neither exists -> falls back cleanly to --fullpage-manifest
    out_none = tv2.build_post_sft_rlvr_args(sft_args, tmp_path / "sft" / "ema.pt")
    assert out_none.fullpage_manifest == str(sft_manifest)

    # 1b. Unlabeled companion JSONL (0 bekerns) -> rejected, keeps --fullpage-manifest
    fallback_jsonl.write_text("{}\n", encoding="utf-8")
    out_unlabeled = tv2.build_post_sft_rlvr_args(sft_args, tmp_path / "sft" / "ema.pt")
    assert out_unlabeled.fullpage_manifest == str(sft_manifest)

    # 2. Only valid labeled fallback exists -> resolves fallback JSONL
    dummy_img = tmp_path / "rlvr_page.png"
    dummy_img.write_bytes(b"fake-png")
    valid_row = json.dumps({"image": str(dummy_img), "bekerns": ["**kern\t4c"]}) + "\n"
    fallback_jsonl.write_text(valid_row, encoding="utf-8")
    out_fb = tv2.build_post_sft_rlvr_args(sft_args, tmp_path / "sft" / "ema.pt")
    assert out_fb.fullpage_manifest == str(fallback_jsonl)

    # 3. Both valid labeled JSONLs exist -> prefers primary mega_corpus_200gb JSONL
    primary_jsonl.parent.mkdir(parents=True, exist_ok=True)
    primary_jsonl.write_text(valid_row, encoding="utf-8")
    out_pri = tv2.build_post_sft_rlvr_args(sft_args, tmp_path / "sft" / "ema.pt")
    assert out_pri.fullpage_manifest == str(primary_jsonl)


def test_archival_stratified_sampler_work_freq_alpha_debiasing() -> None:
    """ArchivalStratifiedFullPageSampler defaults to work_freq_alpha=0.5 (1 / sqrt(work_count))."""
    import random

    pairs = []
    # 1 giant 100-page work
    for i in range(100):
        pairs.append(
            {
                "image": f"printed_giant_p{i:03d}.png",
                "domain": "printed",
                "piece_key": "giant_work",
                "bekerns": ["clef-G-2"],
            }
        )
    # 10 distinct 1-page works
    for j in range(10):
        pairs.append(
            {
                "image": f"printed_short_{j}.png",
                "domain": "printed",
                "piece_key": f"short_work_{j}",
                "bekerns": ["clef-G-2"],
            }
        )

    sampler_inv = tv2.ArchivalStratifiedFullPageSampler(pairs, epoch_size=220, preset="v14_iter30")
    sampler_unif = tv2.ArchivalStratifiedFullPageSampler(
        pairs, epoch_size=220, preset="v14_iter30", work_freq_alpha=0.0
    )

    assert math.isclose(sampler_inv.work_freq_alpha, 0.5, abs_tol=1e-6)
    assert math.isclose(sampler_inv._row_weights[0], 100.0 ** -0.5, abs_tol=1e-6)
    assert math.isclose(sampler_inv._row_weights[100], 1.0, abs_tol=1e-6)

    # Across drawn indices, 1-page works must be sampled much more frequently under alpha=0.5 than alpha=0.0
    rng_inv = random.Random(42)
    rng_unif = random.Random(42)
    draws_inv = sampler_inv._draw_from_deck(next(iter(sampler_inv.active_weights)), 220, rng_inv)
    draws_unif = sampler_unif._draw_from_deck(next(iter(sampler_unif.active_weights)), 220, rng_unif)

    short_inv = sum(1 for idx in draws_inv if idx >= 100)
    short_unif = sum(1 for idx in draws_unif if idx >= 100)
    assert short_inv > short_unif * 2


def test_rlvr_dense_prm_cli_and_step_wiring() -> None:
    """--rlvr-dense-prm defaults to True and wires compute_dense_prm_token_rewards into rlvr_grpo_step."""
    ap = tv2.build_arg_parser()
    defaults = ap.parse_args([])
    assert defaults.rlvr_dense_prm is True
    assert math.isclose(defaults.rlvr_dense_prm_alpha, 0.35, abs_tol=1e-6)
    assert ap.parse_args(["--no-rlvr-dense-prm"]).rlvr_dense_prm is False

    torch.manual_seed(23)
    cfg = build_v2_config(
        "tiny",
        use_sys_count_aux=True,
        use_sys_y_aux=False,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
    )
    model = UniOMRv2Net(cfg)
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    images = torch.rand(1, 3, 64, 64)
    ref_toks = ["clef-G-2", "key+0", "time-4-4", "quarter", "C", "4", "bar"]
    seq = torch.tensor(
        [[tv2.BOS_ID] + [data.TOKEN_TO_ID[t] for t in ref_toks] + [tv2.EOS_ID]],
        dtype=torch.long,
    )

    prm_calls = []
    orig_prm = tv2.compute_dense_prm_token_rewards

    def _spy_prm(*args, **kwargs):
        prm_calls.append(dict(kwargs))
        return orig_prm(*args, **kwargs)

    with patch.object(tv2, "compute_dense_prm_token_rewards", side_effect=_spy_prm):
        losses_on, stats_on = tv2.rlvr_grpo_step(
            model,
            ref_model,
            images,
            seq,
            group_size=2,
            temperature=0.85,
            max_len=10,
            dense_prm=True,
            dense_prm_alpha=0.35,
            use_bf16=False,
            device=torch.device("cpu"),
        )
    assert len(prm_calls) == 2
    assert stats_on["dense_prm_active"] == 1.0
    assert math.isfinite(float(stats_on["r_meter_mean"]))
    assert math.isfinite(float(stats_on["expr_l3_f1_mean"]))
    assert torch.isfinite(losses_on["loss"])

    prm_calls.clear()
    with patch.object(tv2, "compute_dense_prm_token_rewards", side_effect=_spy_prm):
        losses_off, stats_off = tv2.rlvr_grpo_step(
            model,
            ref_model,
            images,
            seq,
            group_size=2,
            temperature=0.85,
            max_len=10,
            dense_prm=False,
            use_bf16=False,
            device=torch.device("cpu"),
        )
    assert len(prm_calls) == 0
    assert stats_off["dense_prm_active"] == 0.0
    assert torch.isfinite(losses_off["loss"])


def test_adaptive_rlvr_controller_kl_dual_ascent_and_temp_guard() -> None:
    """AdaptiveRLVRController adjusts kl_beta every 10 steps in [0.005, 0.25] and guards reward_std floor."""
    ctrl = tv2.AdaptiveRLVRController(init_kl_beta=0.04, init_temp=0.85, target_kl=0.03, adjust_every=10)
    # 9 steps: no adjustment yet
    for _ in range(9):
        ctrl.update(kl_loss=0.10, reward_std=0.01)
    assert math.isclose(ctrl.kl_beta, 0.04, abs_tol=1e-9)
    assert math.isclose(ctrl.temp, 0.85, abs_tol=1e-9)
    # 10th step: high KL -> kl_beta increases; low reward_std -> temp increases by +0.05
    ctrl.update(kl_loss=0.10, reward_std=0.01)
    assert ctrl.kl_beta > 0.04
    assert math.isclose(ctrl.temp, 0.90, abs_tol=1e-9)

    # Clamp upper bounds
    for _ in range(200):
        ctrl.update(kl_loss=0.50, reward_std=0.005)
    assert ctrl.kl_beta <= 0.25 + 1e-9
    assert ctrl.temp <= 1.05 + 1e-9

    # Low KL decreases kl_beta down to >= 0.005
    for _ in range(200):
        ctrl.update(kl_loss=0.001, reward_std=0.20)
    assert ctrl.kl_beta >= 0.005 - 1e-9
    assert ctrl.kl_beta < 0.04


def test_prefix_corrupt_and_unlikelihood_cli_and_forward_loss() -> None:
    """Verify CLI defaults, vectorized unlikelihood loss, prefix-corrupt wiring, and sw_out LearnableTaskWeights."""
    parser = tv2.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.prefix_corrupt_prob == 0.0
    assert defaults.prefix_corrupt_start_frac == pytest.approx(0.15)
    assert defaults.prefix_corrupt_end_frac == pytest.approx(0.90)
    assert defaults.unlikelihood_weight == 0.0

    # Vectorized unlikelihood loss: repeated 4-gram & multi-staff false bar-rest
    v_sz = 300
    pad_id = 299
    # Sequence with repeated 3-gram (10, 11, 12) followed first by 13, then by target 14
    tgt_in = torch.tensor([[250, 10, 11, 12, 13, 10, 11, 12]], dtype=torch.long)
    tgt_out = torch.tensor([[10, 11, 12, 13, 10, 11, 12, 2]], dtype=torch.long)  # 2 = pitch 'C' on multi-staff
    logits = torch.zeros((1, 8, v_sz), dtype=torch.float32)
    # Assign high prob to repeated continuation 13 and false bar-rest 95 at final step
    logits[0, 7, 13] = 5.0
    logits[0, 7, 95] = 5.0
    ul_high = tv2._compute_unlikelihood_loss(logits, tgt_in, tgt_out, pad_id=pad_id, bar_rest_id=95, staff_id=250)
    logits_low = torch.zeros((1, 8, v_sz), dtype=torch.float32)
    logits_low[0, 7, 2] = 5.0
    ul_low = tv2._compute_unlikelihood_loss(logits_low, tgt_in, tgt_out, pad_id=pad_id, bar_rest_id=95, staff_id=250)
    assert torch.isfinite(ul_high) and torch.isfinite(ul_low)
    assert float(ul_high.item()) > float(ul_low.item())

    # End-to-end forward_and_loss_v2 with unlikelihood_weight=0.0 vs >0.0, prefix_corrupt_prob=1.0, and sw_out + LearnableTaskWeights
    torch.manual_seed(42)
    cfg = build_v2_config("tiny", bekern_full=True, learnable_task_weights=True)
    model = UniOMRv2Net(cfg).train()
    images = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
    bos_id = cfg.resolved_bos_id()
    eos_id = cfg.resolved_eos_id()
    # Multi-staff sequence with bar & pitched notes so both prefix_corrupt and unlikelihood activate
    seq = torch.tensor([[bos_id, 33, 54, 62, 250, 2, 18, 31, 3, 18, 31, 4, 18, eos_id]], dtype=torch.long)
    losses_zero, _ = tv2.forward_and_loss_v2(
        model, images, seq, unlikelihood_weight=0.0, prefix_corrupt_prob=0.0, device=torch.device("cpu")
    )
    assert "unlikelihood_loss" not in losses_zero

    sw = torch.ones_like(seq, dtype=torch.float32)
    losses_on, _ = tv2.forward_and_loss_v2(
        model,
        images,
        seq,
        soft_token_weights=sw,
        unlikelihood_weight=0.5,
        prefix_corrupt_prob=1.0,
        device=torch.device("cpu"),
    )
    assert "unlikelihood_loss" in losses_on
    assert torch.isfinite(losses_on["unlikelihood_loss"])
    assert torch.isfinite(losses_on["loss"])
    losses_on["loss"].backward()
    assert model.task_weights is not None
    # MTP parameter receives gradient through sw_out tw.weight_loss("mtp", ...)
    tw_grads = [p.grad for p in model.task_weights.parameters() if p.grad is not None]
    assert len(tw_grads) > 0
    assert any(float(g.abs().sum().item()) > 0.0 for g in tw_grads)


def test_online_hpo_val_slice_default_64() -> None:
    """_build_online_hpo_val_slice defaults to max_pages=64."""
    import inspect

    sig = inspect.signature(tv2._build_online_hpo_val_slice)
    assert sig.parameters["max_pages"].default == 64


def test_gear2_cotrain_crop_and_forward_scale_id(tmp_path: Path) -> None:
    """Two-Gear scale_id=1 co-training crops 1..n_sys//2 systems, sets y_range_norm, and flows through encode_image."""
    import numpy as np
    from PIL import Image
    import uni_omr

    # Create a 4-system synthetic page with 4 distinct horizontal dark bands
    H, W = 256, 192
    arr = np.full((H, W, 3), 255, dtype=np.uint8)
    for y_c in (32, 96, 160, 224):
        arr[y_c - 6 : y_c + 6, 16 : W - 16] = 20
    img_path = tmp_path / "page4sys.png"
    Image.fromarray(arr, mode="RGB").save(img_path)

    bek_paths = []
    for i in range(4):
        bp = tmp_path / f"s{i}.bekern"
        prefix = "<schema:full> " if i == 0 else ""
        bp.write_text(f"{prefix}clef-G-2 bar bar", encoding="utf-8")
        bek_paths.append(bp)

    pair = {
        "image": str(img_path),
        "bekerns": [str(p) for p in bek_paths],
        "domain": "printed",
        "bekern_version": "full",
        "layer_mask": 15,
        "sys_y_norms": [0.125, 0.375, 0.625, 0.875],
    }

    # Backward parity: gear2_cotrain_prob=0.0 omits scale_id / y_range_norm
    ds_off = uni_omr.UniFullPageDataset(
        [pair], fullpage_max_dim=256, max_seq_len=256, bekern_full=True, gear2_cotrain_prob=0.0
    )
    sample_off = ds_off[0]
    assert "scale_id" not in sample_off
    assert "y_range_norm" not in sample_off
    batch_off = uni_omr.collate_uni_batch([sample_off])
    assert "scale_id" not in batch_off

    # Active: gear2_cotrain_prob=1.0 crops 1..2 systems, sets scale_id=1, y_range_norm=[y0, y1]
    ds_on = uni_omr.UniFullPageDataset(
        [pair], fullpage_max_dim=256, max_seq_len=256, bekern_full=True, gear2_cotrain_prob=1.0
    )
    sample_on = ds_on[0]
    assert sample_on["scale_id"] == 1
    y0, y1 = sample_on["y_range_norm"]
    assert 0.0 <= y0 < y1 <= 1.0
    assert int(sample_on["image"].shape[1]) < H
    sys_id = bekern_full.FULL_TOKEN_TO_ID["<sys>"]
    n_sys_off = int((sample_off["seq"] == sys_id).sum().item()) + 1
    n_sys_on = int((sample_on["seq"] == sys_id).sum().item()) + 1
    assert n_sys_off == 4
    assert 1 <= n_sys_on <= 2

    batch_on = uni_omr.collate_uni_batch([sample_on])
    assert batch_on["scale_id"].tolist() == [1]
    assert batch_on["y_range_norm"].shape == (1, 2)

    cfg = build_v2_config("tiny", bekern_full=True, vocab_size=bekern_full.FULL_VOCAB_SIZE, use_scale_id_emb=True)
    model = UniOMRv2Net(cfg).train()
    losses, out = tv2.forward_and_loss_v2(
        model,
        batch_on["images"].float(),
        batch_on["seq"],
        scale_id=batch_on["scale_id"],
        y_range_norm=batch_on["y_range_norm"],
        use_sys_y_aux=True,
        sys_y_loss_weight=0.25,
        device=torch.device("cpu"),
    )
    assert torch.isfinite(losses["loss"])
    assert "scale_id" in out["router_info"]
    assert out["router_info"]["scale_id"].tolist() == [1]
    losses["loss"].backward()


def test_visual_grounding_loss_and_lr_coupled_ema() -> None:
    """Visual grounding loss (<=128 anchors) backprops cleanly when >0, skips when 0; --lr-coupled-ema scales (1-d_t) during warmup only."""
    # 1) LR-coupled EMA scaling during warmup (step < warmup_steps)
    d_base = tv2.compute_ema_decay_for_step(
        step=50, total_steps=2000, warmup_steps=100, base_decay=0.998,
        cooldown_decay=0.0, schedule="wsd", wsd_decay_frac=0.2, lr_coupled=False,
    )
    assert math.isclose(d_base, 0.998, abs_tol=1e-9)
    d_full = tv2.compute_ema_decay_for_step(
        step=50, total_steps=2000, warmup_steps=100, base_decay=0.998,
        cooldown_decay=0.0, schedule="wsd", wsd_decay_frac=0.2,
        lr_coupled=True, cur_lr=1.0e-4, max_lr=1.0e-4,
    )
    assert math.isclose(d_full, 0.998, abs_tol=1e-9)
    d_half = tv2.compute_ema_decay_for_step(
        step=50, total_steps=2000, warmup_steps=100, base_decay=0.998,
        cooldown_decay=0.0, schedule="wsd", wsd_decay_frac=0.2,
        lr_coupled=True, cur_lr=0.5e-4, max_lr=1.0e-4,
    )
    assert math.isclose(1.0 - d_half, 0.5 * (1.0 - 0.998), abs_tol=1e-9)
    d_tenth = tv2.compute_ema_decay_for_step(
        step=50, total_steps=2000, warmup_steps=100, base_decay=0.998,
        cooldown_decay=0.0, schedule="wsd", wsd_decay_frac=0.2,
        lr_coupled=True, cur_lr=0.1e-4, max_lr=1.0e-4,
    )
    assert math.isclose(1.0 - d_tenth, 0.1 * (1.0 - 0.998), abs_tol=1e-9)
    # Post-warmup / WSD cooldown: lr_coupled does NOT reverse cooldown annealing
    d_cd_ref = tv2.compute_ema_decay_for_step(
        step=1900, total_steps=2000, warmup_steps=100, base_decay=0.998,
        cooldown_decay=0.990, schedule="wsd", wsd_decay_frac=0.2,
        lr_coupled=False, cur_lr=0.1e-4, max_lr=1.0e-4,
    )
    d_cd_coupled = tv2.compute_ema_decay_for_step(
        step=1900, total_steps=2000, warmup_steps=100, base_decay=0.998,
        cooldown_decay=0.990, schedule="wsd", wsd_decay_frac=0.2,
        lr_coupled=True, cur_lr=0.1e-4, max_lr=1.0e-4,
    )
    assert math.isclose(d_cd_coupled, d_cd_ref, abs_tol=1e-12)

    # 2) Training-only anchor 2D visual grounding & coverage loss
    torch.manual_seed(7)
    cfg = build_v2_config("tiny", bekern_full=True, vocab_size=bekern_full.FULL_VOCAB_SIZE)
    model = UniOMRv2Net(cfg).train()
    images = torch.rand((1, 3, 64, 64), dtype=torch.float32)
    bos_id = cfg.resolved_bos_id()
    eos_id = cfg.resolved_eos_id()
    sys_id = bekern_full.FULL_TOKEN_TO_ID["<sys>"]
    bar_id = bekern_full.FULL_TOKEN_TO_ID["bar"]
    part_id = bekern_full.FULL_TOKEN_TO_ID.get("<part>", bar_id)
    dir_id = bekern_full.FULL_TOKEN_TO_ID.get("<dir>", bar_id)
    seq = torch.tensor([[bos_id, part_id, 33, 54, bar_id, dir_id, 62, sys_id, 33, bar_id, eos_id]], dtype=torch.long)

    # weight == 0.0: skipped completely (no dec_h, no visual_grounding_loss)
    losses_off, out_off = tv2.forward_and_loss_v2(
        model, images, seq, visual_grounding_loss_weight=0.0, device=torch.device("cpu")
    )
    assert "visual_grounding_loss" not in losses_off
    assert "dec_h" not in out_off

    # weight > 0.0: computes finite >= 0 loss and backpropagates through last cross-attn bank
    model.zero_grad(set_to_none=True)
    losses_on, out_on = tv2.forward_and_loss_v2(
        model, images, seq, visual_grounding_loss_weight=0.05, device=torch.device("cpu")
    )
    assert "visual_grounding_loss" in losses_on
    assert "dec_h" in out_on
    vg = losses_on["visual_grounding_loss"]
    assert torch.isfinite(vg) and float(vg.item()) >= 0.0
    losses_on["loss"].backward()
    q_grad = model.dec_layers[-1].cross_attn.q_proj.weight.grad
    assert q_grad is not None and float(q_grad.abs().sum().item()) > 0.0

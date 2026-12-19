#!/usr/bin/env python3
"""CPU-only unit tests for ~8x-10x RLVR-GRPO speedups and bug fixes."""
from __future__ import annotations

import copy
import dataclasses
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest
import torch

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import iter_recipe  # noqa: E402
import train_uni_v2 as tv2  # noqa: E402
from uni_omr_v2 import StaticSelfKVCache, UniOMRv2Config, UniOMRv2Net  # noqa: E402


def _make_tiny_model(*, use_yoco_cla: bool = True, vocab_size: int = 32) -> UniOMRv2Net:
    cfg = tv2._build_cfg_from_args(_parse(["--preset", "tiny"]))
    cfg.vocab_size = vocab_size
    cfg.use_yoco_cla = use_yoco_cla
    cfg.n_dec_layers = 4 if use_yoco_cla else 2
    cfg.yoco_cross_banks = (0, 2) if use_yoco_cla else ()
    cfg.use_diff_attn = False
    cfg.max_dec_len = 256
    torch.manual_seed(7)
    model = UniOMRv2Net(cfg)
    model.eval()
    return model


def _tiny_id2tok(vocab_size: int = 32) -> Dict[int, str]:
    toks = {
        0: "<pad>",
        1: "<bos>",
        2: "<eos>",
        3: "<sys>",
        4: "bar",
        5: "bar-rest",
        6: "<staff>",
        7: "4c",
        8: "4d",
        9: "4e",
        10: "4f",
        11: "4g",
    }
    for i in range(12, vocab_size):
        toks[i] = f"tok_{i}"
    return toks


def _parse(cli: List[str]):
    return tv2.build_arg_parser().parse_args(cli)


def test_rlvr_micros_per_step_and_single_adaptive_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify grad_accum=8 with rlvr_micros_per_step=2 runs 2 RLVR micros/step and 1 controller update/step."""
    init_ckpt = tmp_path / "init.pt"
    tiny_cfg = tv2._build_cfg_from_args(_parse(["--preset", "tiny"]))
    tiny_model = UniOMRv2Net(tiny_cfg)
    torch.save({"model": tiny_model.state_dict(), "cfg": dataclasses.asdict(tiny_cfg)}, init_ckpt)

    rlvr_calls: List[Dict[str, Any]] = []
    ctrl_updates: List[Tuple[float, float]] = []

    def _fake_rlvr_grpo_step(model, ref_model, images, seq, **kwargs):
        call_idx = len(rlvr_calls)
        rlvr_calls.append({"max_len": kwargs.get("max_len"), "seq_len": int(seq.shape[1])})
        # Create a small loss connected to model parameters so backward() produces grads.
        anchor = sum(p.float().sum() for p in model.parameters() if p.requires_grad) * 0.0
        loss = anchor + torch.tensor(0.5, dtype=torch.float32)
        kl_val = 0.02 + 0.01 * (call_idx % 2)  # 0.02 and 0.03 -> step average 0.025
        rstd_val = 0.10 + 0.02 * (call_idx % 2)  # 0.10 and 0.12 -> step average 0.11
        losses = {
            "loss": loss,
            "pg_loss": torch.tensor(0.4, dtype=torch.float32),
            "kl_loss": torch.tensor(kl_val, dtype=torch.float32),
        }
        stats = {
            "reward_mean": 0.5,
            "reward_std": rstd_val,
            "tok_lcs_mean": 0.5,
            "bar_note_f1_mean": 0.5,
            "sys_completeness_mean": 1.0,
            "r_meter_mean": 1.0,
            "expr_music_f1_mean": 0.0,
            "l3_text_f1_mean": 0.0,
            "expr_l3_f1_mean": 0.0,
            "dense_prm_active": 0.0,
            "rbe_penalty_mean": 0.0,
            "staff_drop_penalty_mean": 0.0,
            "tail_bar_loop_penalty_mean": 0.0,
            "multirest_double_emit_penalty_mean": 0.0,
            "sys_count_alignment_penalty_mean": 0.0,
            "span_balance_penalty_mean": 0.0,
            "spine_collapse_penalty_mean": 0.0,
            "staff_count_consistency_penalty_mean": 0.0,
            "transpose_mismatch_penalty_mean": 0.0,
            "header_explosion_penalty_mean": 0.0,
            "ngram_spam_penalty_mean": 0.0,
            "cross_system_dup_penalty_mean": 0.0,
            "hit_eos_rate": 1.0,
            "loop_abort_rate": 0.0,
            "gen_len_mean": 16.0,
            "router_info": {"n_in": 16, "n_out": 8},
        }
        return losses, stats

    orig_update = tv2.AdaptiveRLVRController.update

    def _spy_update(self, *, kl_loss: float, reward_std: float):
        ctrl_updates.append((float(kl_loss), float(reward_std)))
        return orig_update(self, kl_loss=kl_loss, reward_std=reward_std)

    monkeypatch.setattr(tv2, "rlvr_grpo_step", _fake_rlvr_grpo_step)
    monkeypatch.setattr(tv2.AdaptiveRLVRController, "update", _spy_update)

    # Case 1: grad_accum=8, rlvr_micros_per_step=2, rlvr_every=1, steps=2
    args = _parse(
        [
            "--preset", "tiny",
            "--steps", "2",
            "--batch-size", "1",
            "--grad-accum", "8",
            "--eval-every", "0",
            "--log-every", "1",
            "--save-every-minutes", "15",
            "--out-dir", str(tmp_path / "run_capped"),
            "--init-from", str(init_ckpt),
            "--rlvr-grpo",
            "--rlvr-ref-ckpt", str(init_ckpt),
            "--rlvr-every", "1",
            "--rlvr-micros-per-step", "2",
            "--rlvr-max-len", "1536",
            "--no-cudnn",
        ]
    )
    tv2.run_train_v2(args)

    # 2 steps * 2 micros/step = 4 RLVR calls (NOT 2 * 8 = 16!)
    assert len(rlvr_calls) == 4, f"Expected 4 RLVR micro calls, got {len(rlvr_calls)}"
    # Adaptive controller updated ONCE per optimizer step (2 total, NOT 4 or 16!)
    assert len(ctrl_updates) == 2, f"Expected 2 controller updates, got {len(ctrl_updates)}"
    for kl_avg, rstd_avg in ctrl_updates:
        assert kl_avg == pytest.approx(0.025, abs=1e-6)
        assert rstd_avg == pytest.approx(0.11, abs=1e-6)
    # Check max_len cap: min(seq_len + 128, 1536)
    for c in rlvr_calls:
        assert c["max_len"] == min(c["seq_len"] + 128, 1536)

    # Case 2: legacy rlvr_micros_per_step=0 with grad_accum=4, steps=1
    rlvr_calls.clear()
    ctrl_updates.clear()
    args_legacy = _parse(
        [
            "--preset", "tiny",
            "--steps", "1",
            "--batch-size", "1",
            "--grad-accum", "4",
            "--eval-every", "0",
            "--log-every", "1",
            "--save-every-minutes", "15",
            "--out-dir", str(tmp_path / "run_legacy"),
            "--init-from", str(init_ckpt),
            "--rlvr-grpo",
            "--rlvr-ref-ckpt", str(init_ckpt),
            "--rlvr-every", "1",
            "--rlvr-micros-per-step", "0",
            "--rlvr-max-len", "64",
            "--no-cudnn",
        ]
    )
    tv2.run_train_v2(args_legacy)
    assert len(rlvr_calls) == 4, f"Expected 4 legacy RLVR micro calls, got {len(rlvr_calls)}"
    assert len(ctrl_updates) == 1, f"Expected 1 controller update even in legacy mode, got {len(ctrl_updates)}"
    for c in rlvr_calls:
        assert c["max_len"] == min(c["seq_len"] + 128, 64)


@pytest.mark.parametrize("use_yoco_cla", [True, False])
def test_static_self_kv_cache_rollout_parity(use_yoco_cla: bool) -> None:
    """Verify StaticSelfKVCache rollout decoding matches dynamic KV cache bit-for-bit on CPU."""
    model = _make_tiny_model(use_yoco_cla=use_yoco_cla, vocab_size=32)
    ref_model = copy.deepcopy(model)
    for p in ref_model.parameters():
        p.requires_grad_(False)
    id2tok = _tiny_id2tok(32)

    torch.manual_seed(99)
    images = torch.randn(1, 3, 64, 64)
    seq = torch.tensor([[1, 3, 7, 8, 4, 9, 10, 2]], dtype=torch.long)

    # Confirm precompute_cross_kv + _repeat_past_kvs produces StaticSelfKVCache with batch_size = B*G
    with torch.no_grad():
        mem, _, rinfo = model.encode_image(images, return_aux=False)
        base_kv = model.precompute_cross_kv(mem, coord_feat=rinfo.get("coord_feat"), static_self_kv_capacity=20)
        rep_kv = tv2._repeat_past_kvs(base_kv, 3)
        if use_yoco_cla:
            assert isinstance(rep_kv, dict)
            for sb in rep_kv["self_banks"]:
                assert isinstance(sb, StaticSelfKVCache)
                assert sb.batch_size == 3
                assert sb.capacity == 20
        else:
            assert isinstance(rep_kv, list)
            for skv, _ in rep_kv:
                assert isinstance(skv, StaticSelfKVCache)
                assert skv.batch_size == 3
                assert skv.capacity == 20

    # Run rlvr_grpo_step with identical seeds: use_static_kv=True vs False
    torch.manual_seed(2026)
    losses_static, stats_static = tv2.rlvr_grpo_step(
        model,
        ref_model,
        images,
        seq,
        id2tok=id2tok,
        group_size=3,
        temperature=0.85,
        top_p=0.92,
        max_len=24,
        use_static_kv=True,
    )
    torch.manual_seed(2026)
    losses_dyn, stats_dyn = tv2.rlvr_grpo_step(
        model,
        ref_model,
        images,
        seq,
        id2tok=id2tok,
        group_size=3,
        temperature=0.85,
        top_p=0.92,
        max_len=24,
        use_static_kv=False,
    )

    assert losses_static["loss"].item() == pytest.approx(losses_dyn["loss"].item(), abs=1e-5)
    assert losses_static["pg_loss"].item() == pytest.approx(losses_dyn["pg_loss"].item(), abs=1e-5)
    assert losses_static["kl_loss"].item() == pytest.approx(losses_dyn["kl_loss"].item(), abs=1e-5)
    assert stats_static["reward_mean"] == pytest.approx(stats_dyn["reward_mean"], abs=1e-6)
    assert stats_static["gen_len_mean"] == pytest.approx(stats_dyn["gen_len_mean"], abs=1e-6)
    assert stats_static["hit_eos_rate"] == pytest.approx(stats_dyn["hit_eos_rate"], abs=1e-6)


def test_straggler_early_exit_identical_token_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify >=12 identical tokens triggers per-slot early-exit well before max_len and does not credit hit_eos."""
    model = _make_tiny_model(use_yoco_cla=True, vocab_size=32)
    ref_model = copy.deepcopy(model)
    id2tok = _tiny_id2tok(32)

    images = torch.randn(1, 3, 64, 64)
    seq = torch.tensor([[1, 3, 7, 8, 4, 2]], dtype=torch.long)

    orig_decode = model._decode_tokens_impl

    def _looping_decode(cur_ids, *args, **kwargs):
        logits, a, b, c, past_kvs = orig_decode(cur_ids, *args, **kwargs)
        # Force every slot to always pick token 7 ("4c") with overwhelming probability
        forced = torch.full_like(logits, -1e4)
        forced[..., 7] = 20.0
        return forced, a, b, c, past_kvs

    monkeypatch.setattr(model, "_decode_tokens_impl", _looping_decode)

    _, stats = tv2.rlvr_grpo_step(
        model,
        ref_model,
        images,
        seq,
        id2tok=id2tok,
        group_size=2,
        temperature=0.85,
        top_p=0.92,
        max_len=128,
        max_consec_same_tok=12,
        max_consec_empty_bars=10,
    )
    assert stats["loop_abort_rate"] == pytest.approx(1.0)
    assert stats["hit_eos_rate"] == pytest.approx(0.0)
    # Aborts at 12 identical tokens (and batch check breaks by step 16), far below max_len=128
    assert stats["gen_len_mean"] <= 16.0


def test_straggler_early_exit_empty_bar_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify >=10 consecutive empty bars (bar + bar-rest cycling) aborts slot early without crediting hit_eos."""
    model = _make_tiny_model(use_yoco_cla=True, vocab_size=32)
    ref_model = copy.deepcopy(model)
    id2tok = _tiny_id2tok(32)

    images = torch.randn(1, 3, 64, 64)
    seq = torch.tensor([[1, 3, 7, 8, 4, 2]], dtype=torch.long)

    orig_decode = model._decode_tokens_impl
    step_counter = {"t": 0}

    def _empty_bar_decode(cur_ids, *args, **kwargs):
        logits, a, b, c, past_kvs = orig_decode(cur_ids, *args, **kwargs)
        t = step_counter["t"]
        step_counter["t"] += 1
        # Alternate token 4 ("bar") and token 5 ("bar-rest") -> never hits identical-token loop,
        # but hits 10 consecutive empty bars at t=18 (0, 2, 4, ..., 18).
        tok_id = 4 if (t % 2 == 0) else 5
        forced = torch.full_like(logits, -1e4)
        forced[..., tok_id] = 20.0
        return forced, a, b, c, past_kvs

    monkeypatch.setattr(model, "_decode_tokens_impl", _empty_bar_decode)

    _, stats = tv2.rlvr_grpo_step(
        model,
        ref_model,
        images,
        seq,
        id2tok=id2tok,
        group_size=2,
        temperature=0.85,
        top_p=0.92,
        max_len=128,
        max_consec_same_tok=12,
        max_consec_empty_bars=10,
    )
    assert stats["loop_abort_rate"] == pytest.approx(1.0)
    assert stats["hit_eos_rate"] == pytest.approx(0.0)
    # 10 empty bars * 2 tokens/bar = 19..24 tokens, far below max_len=128
    assert stats["gen_len_mean"] <= 24.0


def test_build_post_sft_rlvr_args_and_iter39_recipe_defaults(tmp_path: Path) -> None:
    """Verify build_post_sft_rlvr_args defaults and iter39 --post-sft-rlvr-steps 200."""
    base_low = _parse(["--preset", "tiny", "--save-every-minutes", "5.0", "--jepa-prob", "0.15", "--out-dir", str(tmp_path)])
    rlvr_args = tv2.build_post_sft_rlvr_args(base_low, tmp_path / "ema.pt")
    assert rlvr_args.save_every_minutes == pytest.approx(15.0)
    assert rlvr_args.rlvr_micros_per_step == 2
    assert rlvr_args.rlvr_max_len == 1536
    assert rlvr_args.jepa_prob == 0.0

    base_high = _parse(["--preset", "tiny", "--save-every-minutes", "25.0", "--out-dir", str(tmp_path)])
    rlvr_high = tv2.build_post_sft_rlvr_args(base_high, tmp_path / "ema.pt")
    assert rlvr_high.save_every_minutes == pytest.approx(25.0)
    assert rlvr_high.rlvr_micros_per_step == 2
    assert rlvr_high.rlvr_max_len == 1536

    # Verify iter39 recipe emits --post-sft-rlvr-steps 200
    rec = iter_recipe.get_recipe("iter39")
    cmd_s2, _ = iter_recipe.build_train_cmd(
        recipe=rec,
        stage="s2_full",
        platform="local",
        python_exe=sys.executable,
        train_script=str(MVD_DIR / "train_uni_v2.py"),
        out_dir=str(tmp_path / "iter39_s2"),
    )
    parsed_s2 = tv2.build_arg_parser().parse_args(cmd_s2[3:])
    assert parsed_s2.post_sft_rlvr_steps == 200
    assert parsed_s2.rlvr_micros_per_step == 2
    assert parsed_s2.rlvr_max_len == 1536

    # Standalone rlvr stage in iter39 also uses 200 steps + 15 min autosave + speedup flags
    cmd_rlvr, _ = iter_recipe.build_train_cmd(
        recipe=rec,
        stage="rlvr",
        platform="local",
        python_exe=sys.executable,
        train_script=str(MVD_DIR / "train_uni_v2.py"),
        out_dir=str(tmp_path / "iter39_rlvr"),
    )
    parsed_rlvr = tv2.build_arg_parser().parse_args(cmd_rlvr[3:])
    assert parsed_rlvr.steps == 200
    assert parsed_rlvr.save_every_minutes == pytest.approx(15.0)
    assert parsed_rlvr.rlvr_micros_per_step == 2
    assert parsed_rlvr.rlvr_max_len == 1536

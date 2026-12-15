"""CPU unit tests for hardcoded automatic in-process post-SFT RLVR (iter33+)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Dict, List

import pytest
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_full  # noqa: E402
import iter_recipe  # noqa: E402
import train_uni_v2 as tv2  # noqa: E402
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402


def _parse(argv: List[str]):
    return tv2.build_arg_parser().parse_args(argv)


def test_should_run_auto_post_sft_rlvr_truth_table() -> None:
    # 1. Auto-enabled by default on flagship v3_rebalanced_140m >= 4k steps (no flag needed!)
    args_flagship = _parse(["--preset", "v3_rebalanced_140m", "--steps", "10000"])
    assert args_flagship.auto_post_sft_rlvr is None
    assert tv2.should_run_auto_post_sft_rlvr(args_flagship) is True

    args_boundary = _parse(["--preset", "v3_rebalanced_140m", "--steps", "4000"])
    assert tv2.should_run_auto_post_sft_rlvr(args_boundary) is True

    # 2. Below 4k steps or non-flagship preset -> False by default
    assert tv2.should_run_auto_post_sft_rlvr(_parse(["--preset", "v3_rebalanced_140m", "--steps", "20"])) is False
    assert tv2.should_run_auto_post_sft_rlvr(_parse(["--preset", "v3_rebalanced_140m", "--steps", "3999"])) is False
    assert tv2.should_run_auto_post_sft_rlvr(_parse(["--preset", "small_45m", "--steps", "10000"])) is False

    # 3. Hard safety guards: perf_gate, rlvr_grpo (no recursion!), train_prose_head_only, dry_run
    assert tv2.should_run_auto_post_sft_rlvr(
        _parse(["--preset", "v3_rebalanced_140m", "--steps", "10000", "--perf-gate"])
    ) is False
    assert tv2.should_run_auto_post_sft_rlvr(
        _parse(["--preset", "v3_rebalanced_140m", "--steps", "10000", "--perf-gate", "--auto-post-sft-rlvr"])
    ) is False
    assert tv2.should_run_auto_post_sft_rlvr(
        _parse(["--preset", "v3_rebalanced_140m", "--steps", "10000", "--rlvr-grpo"])
    ) is False
    assert tv2.should_run_auto_post_sft_rlvr(
        _parse(["--preset", "v3_rebalanced_140m", "--steps", "10000", "--rlvr-grpo", "--auto-post-sft-rlvr"])
    ) is False
    assert tv2.should_run_auto_post_sft_rlvr(
        _parse(["--preset", "v3_rebalanced_140m", "--steps", "10000", "--train-prose-head-only"])
    ) is False
    assert tv2.should_run_auto_post_sft_rlvr(
        _parse(["--preset", "v3_rebalanced_140m", "--steps", "10000", "--dry-run"])
    ) is False

    # 4. Explicit opt-out via --no-auto-post-sft-rlvr
    args_opt_out = _parse(["--preset", "v3_rebalanced_140m", "--steps", "10000", "--no-auto-post-sft-rlvr"])
    assert args_opt_out.auto_post_sft_rlvr is False
    assert tv2.should_run_auto_post_sft_rlvr(args_opt_out) is False

    # 5. Explicit force via --auto-post-sft-rlvr even on tiny 1-step runs
    args_forced = _parse(["--preset", "tiny", "--steps", "1", "--auto-post-sft-rlvr"])
    assert args_forced.auto_post_sft_rlvr is True
    assert tv2.should_run_auto_post_sft_rlvr(args_forced) is True

    # 6. Zero RLVR steps disables handoff
    assert tv2.should_run_auto_post_sft_rlvr(
        _parse(["--preset", "v3_rebalanced_140m", "--steps", "10000", "--post-sft-rlvr-steps", "0"])
    ) is False


def test_build_post_sft_rlvr_args_derivation(tmp_path: Path) -> None:
    sft_out = tmp_path / "iter33_s2"
    sft_ckpt = sft_out / "uni_omr_v2_ema_step10000.pt"
    sft_manifest = tmp_path / "train.jsonl"

    args = _parse(
        [
            "--preset", "v3_rebalanced_140m",
            "--steps", "10000",
            "--lr", "2e-4",
            "--muon-lr", "3e-4",
            "--out-dir", str(sft_out),
            "--resume", str(sft_out / "uni_omr_v2_latest.pt"),
            "--teacher-ckpt", str(tmp_path / "teacher.pt"),
            "--kd-prob", "0.35",
            "--online-hpo-every", "1000",
            "--fullpage-manifest", str(sft_manifest),
            "--no-cudnn",
            "--bf16",
            "--grad-checkpoint",
            "--bekern-full",
            "--online-rust-degrade",
        ]
    )
    rlvr_args = tv2.build_post_sft_rlvr_args(args, str(sft_ckpt))

    assert rlvr_args.rlvr_grpo is True
    assert rlvr_args.auto_post_sft_rlvr is False
    assert tv2.should_run_auto_post_sft_rlvr(rlvr_args) is False
    assert rlvr_args.init_from == str(sft_ckpt)
    assert rlvr_args.rlvr_ref_ckpt == str(sft_ckpt)
    assert rlvr_args.resume is None
    assert rlvr_args.steps == 400
    assert rlvr_args.lr == pytest.approx(1e-5)
    assert rlvr_args.muon_lr == pytest.approx(1e-5)
    assert rlvr_args.out_dir == os.path.join(str(sft_out), "rlvr")

    # Preserved flags
    assert rlvr_args.no_cudnn is True
    assert rlvr_args.bf16 is True
    assert rlvr_args.grad_checkpoint is True
    assert rlvr_args.bekern_full is True
    assert rlvr_args.preset == "v3_rebalanced_140m"
    assert rlvr_args.online_rust_degrade is True

    # SFT-only KD & online HPO disabled in RLVR stage
    assert rlvr_args.teacher_ckpt is None
    assert rlvr_args.kd_prob == 0.0
    assert rlvr_args.online_hpo_every == 0

    # Manifest fallback when absent tar is passed explicitly
    args_tar = _parse(
        [
            "--preset", "v3_rebalanced_140m",
            "--steps", "10000",
            "--out-dir", str(sft_out),
            "--fullpage-manifest", str(sft_manifest),
            "--post-sft-rlvr-manifest", str(tmp_path / "missing_rlvr.tar"),
        ]
    )
    rlvr_tar_args = tv2.build_post_sft_rlvr_args(args_tar, str(sft_ckpt))
    assert rlvr_tar_args.fullpage_manifest == str(sft_manifest)

    # Explicit JSONL manifest override
    custom_rlvr_jsonl = tmp_path / "custom_rlvr.jsonl"
    args_custom = _parse(
        [
            "--preset", "v3_rebalanced_140m",
            "--steps", "10000",
            "--out-dir", str(sft_out),
            "--fullpage-manifest", str(sft_manifest),
            "--post-sft-rlvr-manifest", str(custom_rlvr_jsonl),
        ]
    )
    rlvr_custom_args = tv2.build_post_sft_rlvr_args(args_custom, str(sft_ckpt))
    assert rlvr_custom_args.fullpage_manifest == str(custom_rlvr_jsonl)


def test_iter33_recipe_includes_auto_post_sft_rlvr() -> None:
    rec = iter_recipe.get_recipe("iter33")
    cmd, _warns = iter_recipe.build_train_cmd(
        recipe=rec,
        stage="s2_full",
        platform="local",
        python_exe="python",
        train_script="tmp-train/mvd/train_uni_v2.py",
        out_dir="D:/tmp/iter33_s2",
    )
    assert "--auto-post-sft-rlvr" in cmd
    idx = cmd.index("--post-sft-rlvr-steps")
    assert cmd[idx + 1] == "400"

    # Must parse cleanly with train_uni_v2 CLI parser
    ns = _parse(cmd[3:])
    assert ns.auto_post_sft_rlvr is True
    assert ns.post_sft_rlvr_steps == 400
    assert tv2.should_run_auto_post_sft_rlvr(ns) is True


def test_rlvr_dead_tokens_747_748_masked_in_sampling_and_kl() -> None:
    torch.manual_seed(0)
    cfg = tv2.uni_omr_v2_tiny(
        bekern_full=True,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
    )
    pad_id = int(cfg.resolved_pad_id())
    bos_id = int(cfg.resolved_bos_id())
    eos_id = int(cfg.resolved_eos_id())

    model = UniOMRv2Net(cfg)
    ref_model = UniOMRv2Net(cfg)
    ref_model.load_state_dict(model.state_dict())
    ref_model.eval()

    # Force huge positive bias on dead tokens 747/748 to prove masking suppresses them completely.
    with torch.no_grad():
        if model.lm_head.bias is not None:
            model.lm_head.bias[bekern_full.PREV_STATE_OPEN_ID] = 50.0
            model.lm_head.bias[bekern_full.PREV_STATE_CLOSE_ID] = 50.0
        if ref_model.lm_head.bias is not None:
            ref_model.lm_head.bias[bekern_full.PREV_STATE_OPEN_ID] = 50.0
            ref_model.lm_head.bias[bekern_full.PREV_STATE_CLOSE_ID] = 50.0

    # Direct helper check
    logits = torch.zeros((2, 4, cfg.vocab_size), dtype=torch.float32)
    tv2._mask_rlvr_dead_logits_(logits, pad_id, bos_id, is_bekern_full=True)
    assert torch.isneginf(logits[..., pad_id]).all()
    assert torch.isneginf(logits[..., bos_id]).all()
    assert torch.isneginf(logits[..., bekern_full.PREV_STATE_OPEN_ID]).all()
    assert torch.isneginf(logits[..., bekern_full.PREV_STATE_CLOSE_ID]).all()

    # Full rlvr_grpo_step check (policy == ref -> KL must be ~0 and loss finite!)
    images = torch.rand(1, 3, 64, 128)
    seq = torch.tensor([[bos_id, 5, 6, eos_id]], dtype=torch.long)
    losses, stats = tv2.rlvr_grpo_step(
        model,
        ref_model,
        images,
        seq,
        group_size=2,
        max_len=8,
        use_bf16=False,
        device=torch.device("cpu"),
    )
    assert torch.isfinite(losses["loss"])
    assert torch.isfinite(losses["pg_loss"])
    assert torch.isfinite(losses["kl_loss"])
    # Identical policy & ref_model must have ~0 KL (proves dead-token masking matches between rollout & TF pass)
    assert float(losses["kl_loss"].item()) < 1e-4
    assert stats["gen_len_mean"] >= 1.0


def test_tiny_1step_sft_hands_off_cleanly_to_rlvr_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sft_out = tmp_path / "tiny_sft"
    calls: List[Dict[str, Any]] = []
    real_run_train_v2 = tv2.run_train_v2

    def _spy_run_train_v2(call_args: Any) -> Dict[str, Any]:
        if bool(getattr(call_args, "rlvr_grpo", False)):
            calls.append(
                {
                    "rlvr_grpo": call_args.rlvr_grpo,
                    "auto_post_sft_rlvr": call_args.auto_post_sft_rlvr,
                    "init_from": call_args.init_from,
                    "rlvr_ref_ckpt": call_args.rlvr_ref_ckpt,
                    "resume": call_args.resume,
                    "steps": call_args.steps,
                    "lr": call_args.lr,
                    "out_dir": call_args.out_dir,
                    "should_recurse": tv2.should_run_auto_post_sft_rlvr(call_args),
                }
            )
            return {"steps": int(call_args.steps), "mock_rlvr": True}
        return real_run_train_v2(call_args)

    monkeypatch.setattr(tv2, "run_train_v2", _spy_run_train_v2)

    args = _parse(
        [
            "--preset", "tiny",
            "--steps", "1",
            "--batch-size", "1",
            "--grad-accum", "1",
            "--eval-every", "0",
            "--log-every", "1",
            "--gpu-ema-decay", "0.99",
            "--gpu-ema-every", "1",
            "--ema-milestone-steps", "1",
            "--out-dir", str(sft_out),
            "--auto-post-sft-rlvr",
            "--post-sft-rlvr-steps", "2",
            "--post-sft-rlvr-lr", "1e-5",
            "--no-cudnn",
        ]
    )
    res = real_run_train_v2(args)

    assert len(calls) == 1, f"Expected exactly 1 RLVR handoff call, got {len(calls)}"
    c = calls[0]
    expected_ema_ckpt = sft_out / "uni_omr_v2_ema_step000001.pt"
    assert expected_ema_ckpt.is_file()
    assert c["rlvr_grpo"] is True
    assert c["auto_post_sft_rlvr"] is False
    assert c["should_recurse"] is False
    assert c["init_from"] == str(expected_ema_ckpt)
    assert c["rlvr_ref_ckpt"] == str(expected_ema_ckpt)
    assert c["resume"] is None
    assert c["steps"] == 2
    assert c["lr"] == pytest.approx(1e-5)
    assert c["out_dir"] == os.path.join(str(sft_out), "rlvr")
    assert res["post_sft_rlvr"] == {"steps": 2, "mock_rlvr": True}

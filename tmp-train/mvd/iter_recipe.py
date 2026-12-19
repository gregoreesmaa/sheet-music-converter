#!/usr/bin/env python3
"""Generic, run-agnostic UniOMR training recipes + `train_uni_v2.py` command builder.

Replaces the per-iteration hardcoded launchers (``D:\\tmp\\run_colab_iter15p.py``,
``run_iter15_stage*.ps1``).  A *recipe* is an ordered set of *stages*; each stage is an
ordered ``flag -> value`` mapping (``True`` = bare flag, ``None``/``False`` = omitted).
Platform rules (``local`` Windows RTX 4080 SUPER vs ``colab`` Linux A100/H100) are applied
at build time so no launcher can regress the known pitfalls:

* never ``--channels-last`` (Windows cuDNN 9.10 shape-recompile; Colab fused-Adam resume crash);
* local: always ``--no-cudnn``, batch 1, fullpage max-dim <= 1280 (VRAM < 14 GB);
* training inputs must not point at eval or quarantined data (path denylist).

CLI:  python iter_recipe.py --recipe iter16a --stage s2_full --platform local --print-cmd
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

Flags = Dict[str, Any]

# Flags whose values are filesystem inputs that must never be eval / quarantined data.
INPUT_PATH_FLAGS: Tuple[str, ...] = (
    "--strip-dirs",
    "--hw-strip-dirs",
    "--fullpage-dirs",
    "--fullpage-manifest",
    "--rism-style-dir",
    "--jepa-unlabeled-manifest",
)
# Lower-cased substrings. Eval sets + licence/quality-quarantined sources (AGENTS.md).
PATH_DENYLIST: Tuple[str, ...] = (
    "suite31",
    "gate20",
    "northstar",
    "omr-northstar",
    "corpus10x-nc",
    "cvc-muscima",
    "rism-pdm-hw-intl",
    "stage2_strips",
    "internal_canary12",
)
CHANNELS_LAST = "--channels-last"


@dataclass(frozen=True)
class PlatformProfile:
    name: str  # "local" | "colab"
    batch_size: int
    grad_accum: int
    fullpage_max_dim: int
    num_workers: int
    prefetch_threads: int
    no_cudnn: bool
    max_vram_gb: Optional[float] = None
    strip_batch_size: Optional[int] = None
    # None = keep stage default (grad_checkpoint=True for safety on A100-40GB/L4/Local).
    # False = disable grad_checkpoint by default on 80 GB cards (verified by 20-step VRAM gate <= 72 GB).
    grad_checkpoint: Optional[bool] = None
    pin_memory: bool = False
    persistent_workers: bool = False
    prefetch_factor: Optional[int] = None
    # Single-loader (--curriculum fullpage) worker count when distinct from mixed-curriculum num_workers.
    fullpage_num_workers: Optional[int] = None
    # Optional high-res platform overrides (e.g. colab_h100_highres: 2048px / 8192 mem & seq / 12288 dec / 100000 RoPE / 512 chunked CE / gear2 0.25).
    target_fullpage_max_dim: Optional[int] = None
    max_mem_tokens: Optional[int] = None
    max_seq_len: Optional[int] = None
    max_dec_len: Optional[int] = None
    dec_rope_base: Optional[float] = None
    chunked_ce_tokens: Optional[int] = None
    gear2_cotrain_prob: Optional[float] = None


PLATFORMS: Dict[str, PlatformProfile] = {
    # Windows WDDM silently swaps past VRAM -> stay < 14 GB: B=1, accum 8, 1280 px, NCHW, no cuDNN.
    # num_workers=0 + prefetch_threads=4 activates AsyncThreadPrefetcher (avoids Windows spawn + WDDM pin_memory=True).
    "local": PlatformProfile("local", 1, 8, 1280, 0, 4, True, 14.0),
    # Linux Colab profiles use persistent DataLoader workers (prefetch_threads=0 avoids dead flag + thread clamp).
    "colab_a100": PlatformProfile(
        "colab", 4, 4, 1536, 6, 0, False,
        strip_batch_size=8,
        pin_memory=True, persistent_workers=True, prefetch_factor=4,
        fullpage_num_workers=8,
    ),
    "colab_a100_80": PlatformProfile(
        "colab", 8, 2, 1536, 8, 0, False,
        strip_batch_size=12, grad_checkpoint=False,
        pin_memory=True, persistent_workers=True, prefetch_factor=4,
        fullpage_num_workers=8,
    ),
    "colab_h100": PlatformProfile(
        "colab", 8, 2, 1536, 8, 0, False,
        strip_batch_size=12, grad_checkpoint=False,
        pin_memory=True, persistent_workers=True, prefetch_factor=4,
        fullpage_num_workers=12,
    ),
    "colab_h100_highres": PlatformProfile(
        "colab", 2, 8, 2048, 8, 0, False,
        strip_batch_size=12, grad_checkpoint=True,
        pin_memory=True, persistent_workers=True, prefetch_factor=4,
        fullpage_num_workers=12,
        target_fullpage_max_dim=2048,
        max_mem_tokens=8192,
        max_seq_len=8192,
        max_dec_len=12288,
        dec_rope_base=100000.0,
        chunked_ce_tokens=512,
        gear2_cotrain_prob=0.25,
    ),
    "colab_l4": PlatformProfile(
        "colab", 1, 16, 1536, 2, 0, False,
        pin_memory=True, persistent_workers=True, prefetch_factor=4,
    ),
}


def platform_kind(platform: str) -> str:
    if platform not in PLATFORMS:
        raise ValueError(f"unknown platform {platform!r}; choose from {sorted(PLATFORMS)}")
    return PLATFORMS[platform].name


@dataclass
class StageSpec:
    name: str
    steps: int
    flags: Flags
    notes: str = ""
    # Milestone EMA saves (HF `milestones/`), consumed by the syncer + eval hook.
    milestones: Tuple[int, ...] = ()


@dataclass
class Recipe:
    tag: str
    preset: str
    description: str
    stages: List[StageSpec] = field(default_factory=list)
    gates: str = "iter16a"
    parent_tag: Optional[str] = None

    def stage(self, name: str) -> StageSpec:
        for s in self.stages:
            if s.name == name:
                return s
        raise KeyError(f"stage {name!r} not in recipe {self.tag!r}: {[s.name for s in self.stages]}")


# --------------------------------------------------------------------------------------
# Recipes
# --------------------------------------------------------------------------------------
def _common_losses() -> Flags:
    return {
        "--schema-mask-v1": True,
        "--bd3-repair-weight": 0.25,  # sequence-level repair head (already in Iter 15)
        "--bd3-n-views": 1,
        "--stroke-hog-weight": 0.15,
        "--state-token-loss-weight": 2.5,
        "--expr-token-loss-weight": 2.5,
        "--label-smoothing": 0.05,  # active-class smoothing fix already in trainer
        "--mixstyle-prob": 0.0,
        "--tok-dropout": 0.12,
    }


def _common_opt(muon_lr: float, steps: int, warmup: int, decay_frac: float) -> Flags:
    return {
        "--optimizer": "muon",
        "--muon-lr": muon_lr,
        "--lr": 2.0e-4,
        "--weight-decay": 0.01,
        "--no-decay-1d": True,
        "--grad-clip": 1.0,
        "--lr-schedule": "wsd",
        "--warmup-steps": warmup,
        "--wsd-decay-frac": decay_frac,
        "--min-lr-ratio": 0.05,
        "--steps": steps,
    }


def _kd_flags() -> Flags:
    return {
        "--teacher-max-dim": 1024,
        "--kd-beta": 0.5,
        "--kd-alpha": 0.30,
        "--kd-temp": 1.5,
        "--kd-teacher-ce-cap": 1.5,
        "--kd-hw-scale": 0.0,  # A/B arm: 0.5 (Iter14 teacher is ahead on HW)
        "--kd-prob": 0.5,
        "--kd-stop-frac": 0.65,
    }


def recipe_iter16a() -> Recipe:
    """Conservative 'Iter 15 recipe + fixes' (legacy 265-vocab ``iter15_pro200m``)."""
    s1_steps = 4000
    s1 = StageSpec(
        name="s1_strip",
        steps=s1_steps,
        notes="Optional 4k strip warmup (skip when --init-from an Iter-15 64k EMA). ~45 min local.",
        milestones=(2000, 4000),
        flags={
            "--preset": "iter15_pro200m",
            "--curriculum": "strip",
            "--hw-frac": 0.30,
            "--strip-batch-size": 8,
            **_common_opt(1.0e-3, s1_steps, 200, 0.15),
            **_common_losses(),
            "--augment": True,
            "--aug-prob": 0.75,
            "--gpu-ema-decay": 0.995,
            "--gpu-ema-every": 2,
            "--save-every-minutes": 5.0,
            "--eval-every": 2000,
            "--val-count": 16,
            "--eval-max-len": 1024,
            "--log-every": 10,
            "--seed": 42,
            "--bf16": True,
            "--grad-checkpoint": True,
            **_kd_flags(),
        },
    )
    s2_steps = 24000
    s2 = StageSpec(
        name="s2_full",
        steps=s2_steps,
        notes=(
            "Mixed full-page (85%) + real-HW strips (15%, bar-clean iter7 strips). 24k not 64k: Iter 15 "
            "bought ~0.02 HW between 16k and 64k. Gates at 8k/16k decide continuation."
        ),
        milestones=(2000, 4000, 8000, 12000, 16000, 24000),
        flags={
            "--preset": "iter15_pro200m",
            "--adaptive-ink-target": True,
            "--curriculum": "mixed",
            "--fullpage-frac": 0.85,
            "--hw-frac": 0.30,
            "--strip-batch-size": 4,
            "--max-systems-per-page": 16,
            "--stratified-fullpage": True,
            "--stratified-preset": "v5_iter16_24k",
            "--val-count": 16,
            "--val-real-hw-count": 16,
            "--fullpage-max-dim": 1536,
            "--multi-scale": True,
            "--fixed-hw-buckets": True,
            "--max-seq-len": 3840,
            **_common_opt(2.5e-4, s2_steps, 500, 0.20),
            **_common_losses(),
            # --- Iter 16 ordering-targeted signal (see docs/UNIOMR.md "Iter 16 plan") ---
            "--struct-token-loss-weight": 2.0,  # <sys>/<staff>/bar* anchors (cheap, low risk)
            "--cass-batch-prob": 0.5,
            "--cass-prob": 0.30,
            "--cass-start-frac": 0.20,  # scheduled-sampling-style, earlier than Iter 15 (0.35)
            "--augment": True,
            "--aug-prob": 0.75,
            "--rism-fda-prob": 0.25,
            "--rism-adain-prob": 0.20,
            "--rism-fda-beta": 0.02,
            "--gpu-ema-decay": 0.9985,
            "--gpu-ema-every": 5,
            "--save-every-minutes": 5.0,
            "--save-ema-milestones": 0,
            "--keep-ema-milestones": 0,
            "--best-min-step": 4000,
            "--eval-every": 4000,
            "--eval-ema-only": True,
            "--eval-max-len": 1024,
            "--log-every": 10,
            "--seed": 42,
            "--bf16": True,
            "--grad-checkpoint": True,
            **_kd_flags(),
        },
    )
    return Recipe(
        tag="iter16a",
        preset="iter15_pro200m",
        description="Iter 15 recipe + ordering/anchor fixes; legacy 265 vocab (bekern-full deferred to Iter 17).",
        stages=[s1, s2],
        gates="iter16a",
    )


def recipe_iter16b() -> Recipe:
    """Iter 16b: v0.9/v0.91 compact-scale/SQ/archival HW data + struct-token fix + earlier CASS + canonicalized strips."""
    base = recipe_iter16a()
    s1 = copy.deepcopy(base.stage("s1_strip"))
    s1.flags["--canonicalize-strips"] = True

    s2 = copy.deepcopy(base.stage("s2_full"))
    s2.notes = (
        "Iter 16b 24k warm-start from iter16a_s2 step_008000_ema.pt on uni_fullpage_iter16b_ready.jsonl "
        "(59,715 rows: +4,599 hw-score-sim v0.9/v0.91 + 12 real-HW archival), v5_iter16b_24k (65/34.5/0.5), "
        "struct-token-loss-weight 2.0 (76f5023 fix), --canonicalize-strips, --use-sys-count-aux, "
        "--cass-start-frac 0.05, --max-seq-len 4096, --kd-hw-scale 0.0."
    )
    s2.flags.update(
        {
            "--stratified-preset": "v5_iter16b_24k",
            "--canonicalize-strips": True,
            "--use-sys-count-aux": True,
            "--cass-start-frac": 0.05,
            "--max-seq-len": 4096,
            "--struct-token-loss-weight": 2.0,
            "--kd-hw-scale": 0.0,
        }
    )
    return Recipe(
        tag="iter16b",
        preset="iter15_pro200m",
        description=(
            "Iter 16b: hw-score-sim v0.9/v0.91 + real-HW archival expansion, struct-token fix (76f5023), "
            "canonicalized strips, earlier CASS (0.05), max-seq-len 4096, v5_iter16b_24k (65/34.5/0.5)."
        ),
        stages=[s1, s2],
        gates="iter16b",
    )


def recipe_iter18() -> Recipe:
    """Iter 18 HW-dominant (85% HW / 15% PR+NC): aniso1x2 + sys-y aux + EXP-D2/D3 + 4,096 All-Centuries style pool."""
    base = recipe_iter16b()
    s1 = copy.deepcopy(base.stage("s1_strip"))

    s2 = copy.deepcopy(base.stage("s2_full"))
    s2.steps = 16000
    s2.notes = (
        "Iter 18 HW-dominant 16k warm-start on uni_fullpage_iter18_colab.jsonl "
        "(iter16b + EXP-D2 v0.10.0 + EXP-D3 v0.10.4), v6_hw85 (85% HW / 14.5% PR / 0.5% NC), "
        "aniso-patch-merger, use-sys-y-aux (0.25), struct-token-loss-weight 3.0, "
        "4,096 All-Centuries Real-HW style pool (FDA 0.35 / AdaIN 0.30), kd-prob 0.2, kd-hw-scale 0.0."
    )
    s2.flags.update(
        {
            "--stratified-preset": "v6_hw85",
            "--aniso-patch-merger": True,
            "--max-mem-tokens": 6144,
            "--use-sys-y-aux": True,
            "--sys-y-loss-weight": 0.25,
            "--struct-token-loss-weight": 3.0,
            "--kd-prob": 0.2,
            "--kd-hw-scale": 0.0,
            "--rism-fda-prob": 0.35,
            "--rism-adain-prob": 0.30,
            "--rism-style-max-cached": 4096,
            "--muon-lr": 2e-4,
            "--lr": 1.5e-4,
            "--warmup-steps": 300,
            "--wsd-decay-frac": 0.25,
            "--max-seq-len": 4096,
        }
    )
    return Recipe(
        tag="iter18",
        preset="iter15_pro200m",
        description=(
            "Iter 18 HW-dominant: v6_hw85 (85/14.5/0.5), aniso-patch-merger, sys-y aux, "
            "EXP-D2/D3 modern+contclef synth HW, 4,096 All-Centuries Real-HW style pool."
        ),
        stages=[s1, s2],
        gates="iter16b",
    )


def recipe_iter19() -> Recipe:
    """Iter 19: bekern-full (746-vocab + Layer 3 lyrics/words/tempo/harmony/reh/fb) + EXP-HW-01 winners + v7_hw85_full."""
    base = recipe_iter18()
    _stale_kd = ("--teacher-max-dim", "--kd-beta", "--kd-alpha", "--kd-temp", "--kd-teacher-ce-cap", "--kd-stop-frac")

    # Stage 1: Freeze music backbone & legacy 0..264 slices; warm up new 265..745 embeddings/heads +
    # text_mode_gate + Layer 3 UTF-8 text head for 2,000 steps.
    st1 = copy.deepcopy(base.stage("s2_full"))
    for k in _stale_kd:
        st1.flags.pop(k, None)
    st1.name = "stage1"
    st1.steps = 2000
    st1.milestones = (1000, 2000)
    st1.notes = (
        "Iter 19 Stage 1 (2k warmup): 265->746 zero-shock warm-start from EXP-HW-01 8k / iter18_s2; freezes core "
        "backbone + legacy 0..264 vocab slices; trains new 265..745 embeddings/LM head, ModeGate, "
        "text_mode_gate, and Layer 3 UTF-8 text head on bekern-full + legacy v2 (layer-masked, 0 L3 poisoning), "
        "no-KD, tok-dropout 0.12."
    )
    st1.flags.update(
        {
            "--bekern-full": True,
            "--bekern-full-stage": 1,
            "--aniso-patch-merger": True,
            "--max-mem-tokens": 6144,
            "--use-sys-y-aux": True,
            "--sys-y-loss-weight": 0.25,
            "--stratified-preset": "v7_hw85_full",
            "--tok-dropout": 0.12,
            "--kd-prob": 0.0,
            "--kd-hw-scale": 0.0,
            "--steps": 2000,
            "--muon-lr": 5.0e-4,
            "--lr": 3.0e-4,
            "--warmup-steps": 200,
            "--wsd-decay-frac": 0.15,
            "--eval-every": 1000,
            "--best-min-step": 1000,
        }
    )

    # Stage 2: Unfreeze full network for joint bekern-full + v7_hw85_full training (16k steps).
    st2 = copy.deepcopy(base.stage("s2_full"))
    for k in _stale_kd:
        st2.flags.pop(k, None)
    st2.name = "stage2"
    st2.steps = 16000
    st2.milestones = (2000, 4000, 8000, 12000, 16000)
    st2.notes = (
        "Iter 19 Stage 2 (16k joint fine-tune): full network unfrozen from Stage-1 EMA with "
        "bekern-full (746-vocab + Layer 3 UTF-8 text head + 4-bit layer CE masking), "
        "EXP-HW-01 winners (no-KD, tok-dropout 0.12, aniso-patch-merger 6144, sys-y aux 0.25, "
        "struct-token-loss-weight 3.0, 4096 All-Centuries style pool), v7_hw85_full (83.5% HW w/ 6% real_hw_pseudo / 14.5% PR / 2.0% NC)."
    )
    st2.flags.update(
        {
            "--bekern-full": True,
            "--bekern-full-stage": 2,
            "--aniso-patch-merger": True,
            "--max-mem-tokens": 6144,
            "--use-sys-y-aux": True,
            "--sys-y-loss-weight": 0.25,
            "--stratified-preset": "v7_hw85_full",
            "--tok-dropout": 0.12,
            "--kd-prob": 0.0,
            "--kd-hw-scale": 0.0,
            "--steps": 16000,
        }
    )

    return Recipe(
        tag="iter19",
        preset="iter15_pro200m",
        description=(
            "Iter 19 bekern-full (746-vocab + Layer 3 lyrics/words/tempo/harmony/reh/fb): 2-stage zero-shock "
            "warm-start from EXP-HW-01 / iter18_s2, no-KD, tok-dropout 0.12, aniso-patch-merger (6144), "
            "sys-y aux (0.25), v7_hw85_full, 0 L3 poisoning."
        ),
        stages=[st1, st2],
        gates="iter16b",
    )


def recipe_iter20() -> Recipe:
    """Iter 20: 100% pure bekern-full (747-vocab + pos_weight=32 text_mode_gate), tight 6k SFT cycle."""
    base = recipe_iter19()
    st2 = copy.deepcopy(base.stage("stage2"))
    st2.name = "stage2"
    st2.steps = 6000
    st2.milestones = (2000, 4000, 6000)
    st2.notes = (
        "Iter 20 (6k tight SFT cycle): 100% pure bekern-full (747-vocab, --require-bekern-full-gt, "
        "text_mode_gate_pos_weight=32.0, NFC-normalized Unicode, VARIANCE.md v3 Exit-0 manifest) + "
        "--aug-curriculum-ramp + --max-image-repeats 4 + aniso-patch-merger (6144) + sys-y aux (0.25) + "
        "struct-token-loss-weight 3.0 + no-KD + tok-dropout 0.12."
    )
    st2.flags.update(
        {
            "--bekern-full": True,
            "--bekern-full-stage": 2,
            "--require-bekern-full-gt": True,
            "--curriculum": "fullpage",
            "--fullpage-frac": 1.0,
            "--aug-curriculum-ramp": True,
            "--max-image-repeats": 4,
            "--aniso-patch-merger": True,
            "--max-mem-tokens": 6144,
            "--use-sys-y-aux": True,
            "--sys-y-loss-weight": 0.25,
            "--stratified-preset": "v8_iter20_pure",
            "--rism-style-max-cached": 1500,
            "--tok-dropout": 0.12,
            "--kd-prob": 0.0,
            "--kd-hw-scale": 0.0,
            "--steps": 6000,
            "--wsd-decay-frac": 0.15,
            "--eval-every": 2000,
            "--best-min-step": 2000,
            "--torch-compile": True,
        }
    )

    return Recipe(
        tag="iter20",
        preset="iter15_pro200m",
        description=(
            "Iter 20 pure bekern-full (747-vocab, text_mode_gate_pos_weight=32.0, VARIANCE.md v3 Exit-0): "
            "tight 6k SFT cycle with --aug-curriculum-ramp, --max-image-repeats 4, --require-bekern-full-gt, "
            "aniso-patch-merger (6144), sys-y aux (0.25), no-KD, tok-dropout 0.12."
        ),
        stages=[st2],
        gates="iter16b",
    )


def _make_rlvr_stage(
    preset: str = "v3_rebalanced_140m",
    steps: int = 400,
) -> StageSpec:
    """Post-SFT RLVR-GRPO stage (interleaved verifiable-reward GRPO with SFT + frozen pi_ref KL anchor)."""
    return StageSpec(
        name="rlvr",
        steps=int(steps),
        milestones=tuple(sorted({m for m in (100, 200, int(steps)) if m <= int(steps)})),
        notes=(
            "Mandatory post-SFT RLVR-GRPO stage (--rlvr-grpo): verifiable-reward GRPO (Rust compile + "
            "interior rhythmic consistency + zero-loop + NC abstention) with frozen pi_ref KL anchor "
            "(kl_beta=0.04, group_size=4, rlvr_every=2, rlvr_micros_per_step=2, rlvr_max_len=1536), "
            "gated on OMR-NorthStar v0.3."
        ),
        flags={
            "--preset": str(preset),
            "--bekern-full": True,
            "--bekern-full-stage": 2,
            "--require-bekern-full-gt": True,
            "--rlvr-grpo": True,
            "--rlvr-group-size": 4,
            "--rlvr-temp": 0.85,
            "--rlvr-top-p": 0.92,
            "--rlvr-kl-beta": 0.04,
            "--rlvr-clip-eps": 0.20,
            "--rlvr-every": 2,
            "--rlvr-micros-per-step": 2,
            "--rlvr-max-len": 1536,
            "--curriculum": "fullpage",
            "--fullpage-frac": 1.0,
            "--fullpage-max-dim": 1280,
            "--multi-scale": True,
            "--fixed-hw-buckets": True,
            "--max-seq-len": 4096,
            "--optimizer": "muon",
            "--lr": 1.5e-5,
            "--muon-lr": 1.5e-5,
            "--weight-decay": 0.01,
            "--no-decay-1d": True,
            "--grad-clip": 1.0,
            "--lr-schedule": "wsd",
            "--warmup-steps": 25,
            "--wsd-decay-frac": 0.25,
            "--min-lr-ratio": 0.10,
            "--steps": int(steps),
            "--val-count": 16,
            "--eval-every": 200,
            "--best-min-step": 100,
            "--save-every-minutes": 15.0,
            "--log-every": 10,
            "--seed": 42,
            "--bf16": True,
            "--grad-checkpoint": True,
        },
    )


def recipe_iter31_rlvr() -> Recipe:
    """Iter 31 post-SFT RLVR-GRPO stage recipe."""
    st = _make_rlvr_stage(preset="v3_rebalanced_140m", steps=400)
    return Recipe(
        tag="iter31_rlvr",
        preset="v3_rebalanced_140m",
        description=(
            "Mandatory post-SFT RLVR-GRPO stage for UniOMR-144M (iter31+): "
            "--rlvr-grpo with verifiable Rust/meter/loop/NC rewards and frozen pi_ref KL anchor."
        ),
        stages=[st],
        gates="iter16b",
    )


def _make_prose_refresh_stage(
    preset: str = "v3_rebalanced_140m",
    steps: int = 2000,
) -> StageSpec:
    """Post-SFT detached 11-class ProseLayoutHead refresh stage (222k params, GIoU + photometric aug + FP16/BF16)."""
    return StageSpec(
        name="prose_refresh",
        steps=int(steps),
        milestones=(500, 1000, 1500, int(steps)),
        notes=(
            "Post-SFT ProseLayoutHead-only refresh (--train-prose-head-only): freezes backbone/encoder/decoder "
            "and trains the upgraded 222k-param detached 11-class oriented ProseLayoutHead with CenterNet focal + "
            "scale-invariant GIoU/L1 + orientation CE loss, geometry-preserving photometric aug, and auto FP16/BF16."
        ),
        flags={
            "--preset": str(preset),
            "--bekern-full": True,
            "--bekern-full-stage": 2,
            "--train-prose-head-only": True,
            "--prose-layout-loss-weight": 1.0,
            "--prose-class-weights": "sqrt_inv",
            "--augment": True,
            "--curriculum": "fullpage",
            "--fullpage-frac": 1.0,
            "--fullpage-max-dim": 1280,
            "--multi-scale": True,
            "--fixed-hw-buckets": True,
            "--max-seq-len": 4096,
            "--optimizer": "adamw",
            "--lr": 5.0e-4,
            "--weight-decay": 0.01,
            "--no-decay-1d": True,
            "--grad-clip": 1.0,
            "--lr-schedule": "wsd",
            "--warmup-steps": 100,
            "--wsd-decay-frac": 0.20,
            "--min-lr-ratio": 0.05,
            "--steps": int(steps),
            "--val-count": 439,
            "--eval-every": 500,
            "--best-min-step": 500,
            "--save-every-minutes": 5.0,
            "--log-every": 10,
            "--seed": 42,
            "--bf16": True,
        },
    )


def recipe_iter31_prose_refresh() -> Recipe:
    """Iter 31 post-SFT ProseLayoutHead refresh recipe (222k-param head, GIoU + photometric aug + FP16/BF16)."""
    st = _make_prose_refresh_stage(preset="v3_rebalanced_140m", steps=2000)
    return Recipe(
        tag="iter31_prose_refresh",
        preset="v3_rebalanced_140m",
        description=(
            "Post-SFT 11-class ProseLayoutHead refresh for UniOMR-144M (iter31+): "
            "--train-prose-head-only, 222k-param anisotropic-strip head, GIoU+L1+Focal+Orient loss, "
            "geometry-preserving photometric aug, auto FP16/BF16."
        ),
        stages=[st],
        gates="iter16b",
    )


def recipe_iter31() -> Recipe:
    """Iter 31: Two-Gear UniOMR-144M (v3_rebalanced_140m) with restored proven iter29 loss weights."""
    steps = 12000
    s2 = StageSpec(
        name="s2_full",
        steps=steps,
        milestones=(2000, 4000, 6000, 8000, 10000, 12000),
        notes=(
            "Iter 31 (12k Two-Gear UniOMR-144M SFT+KD): restores proven iter29 loss weights "
            "(use_sys_y_aux=True [0.25], sys_count=0.25, struct=3.0, state=2.5, expr=1.5, "
            "logit_z=1e-4, label_smoothing=0.0, mtp=0.05, text_aux=0.10, stroke_hog=0.0, "
            "bd3_repair_weight=0.0, staff_seg=0.0, mixstyle=0.0) on v3_rebalanced_140m "
            "(max_mem_tokens=4096, v13_iter29, VARIANCE.md v5 Exit-0 manifest)."
        ),
        flags={
            "--preset": "v3_rebalanced_140m",
            "--bekern-full": True,
            "--bekern-full-stage": 2,
            "--require-bekern-full-gt": True,
            "--adaptive-ink-target": True,
            "--max-mem-tokens": 4096,
            "--curriculum": "fullpage",
            "--fullpage-frac": 1.0,
            "--max-systems-per-page": 16,
            "--stratified-fullpage": True,
            "--stratified-preset": "v13_iter29",
            "--max-image-repeats": 4,
            "--val-count": 16,
            "--val-real-hw-count": 16,
            "--fullpage-max-dim": 1280,
            "--multi-scale": True,
            "--fixed-hw-buckets": True,
            "--max-seq-len": 4096,
            # Optimizer & WSD schedule
            **_common_opt(3.0e-4, steps, 300, 0.20),
            "--pos2d-lr-scale": 0.25,
            # Proven iter29 loss weights (goal.md §6.2 #3/#4)
            "--schema-mask-v1": True,
            "--use-sys-y-aux": True,
            "--sys-y-loss-weight": 0.25,
            "--use-sys-count-aux": True,
            "--sys-count-loss-weight": 0.25,
            "--no-use-staff-seg-aux": True,
            "--staff-seg-loss-weight": 0.0,
            "--struct-token-loss-weight": 3.0,
            "--state-token-loss-weight": 2.5,
            "--expr-token-loss-weight": 1.5,
            "--logit-z-loss-weight": 1e-4,
            "--label-smoothing": 0.0,
            "--mtp-loss-weight": 0.05,
            "--text-aux-loss-weight": 0.10,
            "--saliency-loss-weight": 0.10,
            "--stroke-hog-weight": 0.0,
            "--bd3-repair-weight": 0.0,
            "--mixstyle-prob": 0.0,
            "--tok-dropout": 0.12,
            "--cass-prob": 0.0,
            # Online augmentation & EMA/eval
            "--augment": True,
            "--aug-prob": 0.75,
            "--aug-curriculum-ramp": True,
            "--gpu-ema-decay": 0.9985,
            "--gpu-ema-every": 5,
            "--save-every-minutes": 5.0,
            "--save-ema-milestones": 0,
            "--keep-ema-milestones": 0,
            "--best-min-step": 2000,
            "--eval-every": 2000,
            "--eval-ema-only": True,
            "--eval-max-len": 1024,
            "--log-every": 10,
            "--seed": 42,
            "--bf16": True,
            "--grad-checkpoint": True,
            # KD flags (auto-dropped by build_train_cmd when teacher_ckpt is None)
            "--kd-beta": 0.5,
            "--kd-alpha": 0.30,
            "--kd-temp": 1.5,
            "--kd-teacher-ce-cap": 1.5,
            "--kd-hw-scale": 0.5,
            "--kd-prob": 0.35,
            "--teacher-drop-step": 6000,
        },
    )
    return Recipe(
        tag="iter31",
        preset="v3_rebalanced_140m",
        description=(
            "Iter 31 Two-Gear UniOMR-144M (v3_rebalanced_140m): restored proven iter29 loss weights "
            "(SysY 0.25, SysCount 0.25, struct 3.0, state 2.5, expr 1.5, logit_z 1e-4, label_smoothing 0.0, "
            "mtp 0.05, text_aux 0.10, stroke_hog 0.0, bd3 0.0, mixstyle 0.0), v13_iter29, 12k WSD SFT+KD."
        ),
        stages=[
            s2,
            _make_rlvr_stage(preset="v3_rebalanced_140m", steps=400),
            _make_prose_refresh_stage(preset="v3_rebalanced_140m", steps=2000),
        ],
        gates="iter16b",
    )


def recipe_iter33() -> Recipe:
    """Iter 33+: Two-Gear UniOMR-144M (v3_rebalanced_140m) with hardcoded in-process automatic post-SFT RLVR."""
    base = recipe_iter31()
    s2 = copy.deepcopy(base.stage("s2_full"))
    s2.notes = (
        "Iter 33+ flagship SFT + built-in automatic in-process post-SFT RLVR "
        "(--auto-post-sft-rlvr --post-sft-rlvr-steps 400 --post-sft-rlvr-lr 1e-5): "
        "RLVR runs automatically inside the main run_train_v2() invocation right after "
        "final SFT EMA checkpointing (no manual second-command chaining needed)."
    )
    s2.flags.update(
        {
            "--auto-post-sft-rlvr": True,
            "--post-sft-rlvr-steps": 400,
            "--post-sft-rlvr-lr": 1.0e-5,
        }
    )
    return Recipe(
        tag="iter33",
        preset="v3_rebalanced_140m",
        description=(
            "Iter 33+ Two-Gear UniOMR-144M (v3_rebalanced_140m): flagship SFT with hardcoded "
            "automatic in-process post-SFT RLVR (--auto-post-sft-rlvr --post-sft-rlvr-steps 400) "
            "built directly into s2_full (no manual second-command chaining)."
        ),
        stages=[
            s2,
            _make_rlvr_stage(preset="v3_rebalanced_140m", steps=400),
            _make_prose_refresh_stage(preset="v3_rebalanced_140m", steps=2000),
        ],
        gates="iter16b",
    )


def recipe_iter34() -> Recipe:
    """Iter 34: Two-Gear UniOMR-144M (v3_rebalanced_140m) 32k WSD w/ 4k checkpoints + full VARIANCE.md v6.4 stack + auto post-SFT RLVR."""
    base = recipe_iter33()
    s2 = copy.deepcopy(base.stage("s2_full"))
    s2.steps = 32000
    s2.milestones = (4000, 8000, 12000, 16000, 20000, 24000, 28000, 32000)
    s2.notes = (
        "Iter 34 flagship 32k SFT (4k milestone checkpoints for per-checkpoint OMR-NorthStar v0.3 eval + 6-scout learning) "
        "+ built-in automatic in-process post-SFT RLVR + full VARIANCE.md v6.4 stack + iter33 NorthStar autopsy fixes: "
        "gentler LR/longer warmup (muon_lr=2e-4, lr=1e-4, warmup=1000 to eliminate iter33 warm-start LR-shock), "
        "online Rust photo-degrade (variance_v5), offline photo dedup, capped async JIT rendering (prob=0.20, 4-engine + hw-score-sim, "
        "v64 SVG perturb, sym perturb 0.18, G4 CutMix 0.12, closed-loop G10 DeficitJitController from iter33_northstar_deficits.json), "
        "G6 visual aug, G9 loader parity, calibrated halved G11 trainer invariance (avoids regularization trap on 256k page-views), "
        "online HPO (every=1000, eta=0.35), and G10 stream telemetry (interval=500)."
    )
    s2.flags.update(
        {
            "--steps": 32000,
            "--muon-lr": 2.0e-4,
            "--lr": 1.0e-4,
            "--warmup-steps": 1000,
            "--ema-milestone-steps": "4000,8000,12000,16000,20000,24000,28000,32000",
            "--keep-ema-milestones": 10,
            "--online-rust-degrade": True,
            "--online-rust-degrade-prob": 0.55,
            "--online-rust-degrade-profile-mix": "variance_v5",
            "--dedup-offline-photos": True,
            "--online-jit-render": True,
            "--online-jit-render-prob": 0.20,
            "--online-jit-render-workers": 4,
            "--online-jit-render-timeout-sec": 40.0,
            "--online-jit-render-catalog": r"D:\tmp\symbolic_score_catalog_iter33.jsonl",
            "--online-jit-v64-perturb": True,
            "--online-jit-sym-perturb-prob": 0.18,
            "--online-jit-cutmix-prob": 0.12,
            "--online-jit-deficit-json": r"D:\tmp\iter33_northstar_deficits.json",
            "--enable-g6-visual-aug": True,
            "--enable-g9-loader-parity": True,
            "--g11-batch-fda-prob": 0.10,
            "--g11-local-band-mixstyle-prob": 0.25,
            "--g11-style-norm-drop-prob": 0.10,
            "--g11-online-polarity-prob": 0.015,
            "--g11-enc-patch-drop-prob": 0.05,
            "--g11-style-adv-weight": 0.02,
            "--g11-dual-view-prob": 0.08,
            "--g11-visual-group-dro": True,
            "--online-hpo-every": 1000,
            "--online-hpo-eta": 0.35,
            "--stream-telemetry-interval": 500,
        }
    )
    return Recipe(
        tag="iter34",
        preset="v3_rebalanced_140m",
        description=(
            "Iter 34 Two-Gear UniOMR-144M (v3_rebalanced_140m): inherits iter33 auto post-SFT RLVR and enables "
            "100% of the VARIANCE.md v6.4 online JIT, Rust degrade, G6/G9/G11 invariance, HPO, and G10 telemetry stack."
        ),
        stages=[
            s2,
            _make_rlvr_stage(preset="v3_rebalanced_140m", steps=400),
            _make_prose_refresh_stage(preset="v3_rebalanced_140m", steps=2000),
        ],
        gates="iter16b",
    )


def recipe_iter35() -> Recipe:
    """Iter 35: Two-Gear UniOMR-144M (v3_rebalanced_140m) 32k WSD + 2026-12-16 root-cause fixes (EOS 2.5, 40s JIT timeout, v6_r2 clean multirest manifest, upgraded RLVR verifier)."""
    base = recipe_iter34()
    s2 = copy.deepcopy(base.stage("s2_full"))
    s2.notes = (
        "Iter 35 flagship 32k SFT (4k milestone checkpoints for per-checkpoint OMR-NorthStar v0.3 eval + 6-scout learning) "
        "+ built-in automatic in-process post-SFT RLVR (400 steps @ 1e-5 with upgraded RLVR verifier: "
        "tail_bar_loop_penalty, multirest_double_emit_penalty, sys_count_alignment_penalty, --no-online-jit-render, T=0.85) "
        "+ full VARIANCE.md v6.4 stack + 2026-12-16 root-cause fixes: "
        "v6_r2 clean multirest manifest (D:\\tmp\\uni_fullpage_v3_140m_v6_r2_jit.jsonl), "
        "--eos-token-loss-weight 2.5 (eliminates tail-bar EOS suppression), "
        "40s JIT render timeouts (--online-jit-render-timeout-sec 40.0 for full LilyPond budget), "
        "closed-loop G10 DeficitJitController from D:\\tmp\\iter34_8k_northstar_deficits.json, "
        "online Rust photo-degrade (variance_v5), G6/G9/G11 invariance, and online HPO (every=1000)."
    )
    s2.flags.update(
        {
            "--eos-token-loss-weight": 2.5,
            "--online-jit-render-timeout-sec": 40.0,
            "--online-jit-deficit-json": r"D:\tmp\iter34_8k_northstar_deficits.json",
            "--online-rust-degrade-prob": 0.45,
            "--online-rust-degrade-real-prob": 0.40,
        }
    )
    return Recipe(
        tag="iter35",
        preset="v3_rebalanced_140m",
        description=(
            "Iter 35 Two-Gear UniOMR-144M (v3_rebalanced_140m): inherits iter34 32k WSD + VARIANCE.md v6.4 stack "
            "and adds 2026-12-16 root-cause fixes (--eos-token-loss-weight 2.5, 40s JIT timeouts, "
            "iter34_8k_northstar_deficits.json, v6_r2 clean multirest manifest, and upgraded post-SFT RLVR verifier)."
        ),
        stages=[
            s2,
            _make_rlvr_stage(preset="v3_rebalanced_140m", steps=400),
            _make_prose_refresh_stage(preset="v3_rebalanced_140m", steps=2000),
        ],
        gates="iter16b",
    )


def recipe_iter36() -> Recipe:
    """Iter 36 (NS >= 90 Phase 1): inherits iter35 + v14_iter30 stratified preset, per-bucket run epoch caps, 50% online JIT render prob, and 600-step auto post-SFT RLVR."""
    base = recipe_iter35()
    s2 = copy.deepcopy(base.stage("s2_full"))
    s2.notes = (
        "Iter 36 (NS >= 90 Phase 1) 32k SFT + 600-step built-in automatic in-process post-SFT RLVR: "
        "inherits iter35 root-cause fixes (EOS 2.5, 40s JIT timeouts, v6_r2 clean multirest manifest, "
        "VARIANCE.md v6.4 stack) and upgrades to --stratified-preset v14_iter30 (neg_control=3%, "
        "synth_hw_8plus split), --max-run-epochs-per-bucket "
        "real_hw_archival:12,pre_engraved:12,orchestral_8plus:10,printed_tails_perc_tab:10,real_hw_pseudo:4,neg_control:6, "
        "--online-jit-render-prob 0.50 (with tail-bucket non-dilution, DeficitJitController var10/micro_v6 wiring, "
        "hw_sim 16-part cap lift, and pinned LilyPond worker), --post-sft-rlvr-steps 600, "
        "--prefix-corrupt-prob 0.20, --unlikelihood-weight 0.15, --reg-cooldown-decay, "
        "--learnable-task-weights, expanded --online-hpo-arms, "
        "--gear2-cotrain-prob 0.25, --visual-grounding-loss-weight 0.05, and --lr-coupled-ema."
    )
    s2.flags.update(
        {
            "--fullpage-manifest": r"D:\tmp\uni_fullpage_v3_140m_v8_unpoisoned.jsonl",
            "--stratified-preset": "v14_iter30",
            "--max-run-epochs-per-bucket": (
                "real_hw_archival:12,pre_engraved:12,orchestral_8plus:10,"
                "printed_tails_perc_tab:10,real_hw_pseudo:4,neg_control:6"
            ),
            "--online-jit-render-prob": 0.50,
            "--online-jit-render-catalog": r"D:\tmp\symbolic_score_catalog_iter36.jsonl",
            "--online-jit-deficit-json": r"D:\tmp\iter35_16k_northstar_deficits.json",
            "--post-sft-rlvr-steps": 600,
            "--post-sft-rlvr-lr": 1.5e-5,
            "--prefix-corrupt-prob": 0.20,
            "--unlikelihood-weight": 0.15,
            "--reg-cooldown-decay": True,
            "--learnable-task-weights": True,
            "--learnable-router-blend": True,
            "--part-name-drop-prob": 0.15,
            "--online-hpo-arms": "buckets,kd_alpha,kd_prob,tok_dropout,lr_mult,online_rust_degrade_prob",
            "--gear2-cotrain-prob": 0.25,
            "--visual-grounding-loss-weight": 0.05,
            "--lr-coupled-ema": True,
        }
    )
    return Recipe(
        tag="iter36",
        preset="v3_rebalanced_140m",
        description=(
            "Iter 36 (NS >= 90 Phase 1) Two-Gear UniOMR-144M (v3_rebalanced_140m): inherits iter35 and adds "
            "v14_iter30 stratified preset (neg_control=3%, synth_hw_8plus), per-bucket run epoch caps, "
            "--online-jit-render-prob 0.50, --post-sft-rlvr-steps 600, --prefix-corrupt-prob 0.20, "
            "--unlikelihood-weight 0.15, --reg-cooldown-decay, --learnable-task-weights, expanded --online-hpo-arms, "
            "--gear2-cotrain-prob 0.25, --visual-grounding-loss-weight 0.05, and --lr-coupled-ema."
        ),
        stages=[
            s2,
            _make_rlvr_stage(preset="v3_rebalanced_140m", steps=600),
            _make_prose_refresh_stage(preset="v3_rebalanced_140m", steps=2000),
        ],
        gates="iter16b",
        parent_tag="iter35",
    )


def recipe_iter37() -> Recipe:
    """Iter 37: inherits iter36 + Upgear/SystemRibbon heads, QueryBoundedSpatialBias, TagInsertEditor, Joint-SFT HW JEPA SSL, and hwsim scorestroke/jazz."""
    base = recipe_iter36()
    s2 = copy.deepcopy(base.stage("s2_full"))
    s2.notes = (
        "Iter 37 Two-Gear UniOMR-144M (v3_rebalanced_140m): inherits iter36 and enables "
        "UpgearHead, SystemRibbonHead, QueryBoundedSpatialBias, TagInsertEditorHead (--tag-insert-loss-weight 0.05), "
        "Joint-SFT EMA-anchored HW JEPA SSL (--jepa-prob 0.125, VICReg + stroke_hog 0.05), "
        "and hw-score-sim scorestroke (0.35) + jazz leadsheet (0.15) JIT rendering."
    )
    s2.flags.update(
        {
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
            # Gate 4: iter37 bundles 3 backbone-attached heads over iter35
            # (learnable_router_blend, use_query_spatial_bias, use_stroke_hog_head).
            "--allow-multi-head-bundle": True,
        }
    )
    return Recipe(
        tag="iter37",
        preset="v3_rebalanced_140m",
        description=(
            "Iter 37 Two-Gear UniOMR-144M (v3_rebalanced_140m): inherits iter36 and enables "
            "UpgearHead, SystemRibbonHead, QueryBoundedSpatialBias, TagInsertEditorHead, "
            "Joint-SFT HW JEPA SSL (--jepa-prob 0.125), and hwsim scorestroke/jazz JIT rendering."
        ),
        stages=[
            s2,
            _make_rlvr_stage(preset="v3_rebalanced_140m", steps=600),
            _make_prose_refresh_stage(preset="v3_rebalanced_140m", steps=2000),
        ],
        gates="iter16b",
        parent_tag="iter35",
    )


def recipe_iter38() -> Recipe:
    """Iter 38: inherits iter37 + staff-stratified real_hw (v15_iter38), directed real_hw->multi-staff hw_sim G11 style transfer, 24-part hw_sim JIT cap, and audit fixes."""
    base = recipe_iter37()
    s2 = copy.deepcopy(base.stage("s2_full"))
    s2.notes = (
        "Iter 38 Two-Gear UniOMR-144M (v3_rebalanced_140m): inherits iter37 core upgrades and enables "
        "--stratified-preset v15_iter38 (staff-stratified real_hw_3plus 6% / real_hw_1_2 4% so 1-staff folk tunes "
        "never drown out multi-staff real HW), --g11-directed-realhw-style-prob 0.35 (directed real_hw -> multi-staff "
        "hw_sim staff-notched FDA + local-band style transfer), --online-jit-hwsim-max-parts 24, "
        "--jepa-loss-weight 0.15 (preventing 1.0 default from dominating SFT), and disables dead/harmful flags "
        "(--use-upgear-head, --use-system-ribbon-head, --learnable-task-weights, --part-name-drop-prob 0.0)."
    )
    # Disable dead untrained heads and harmful/no-op flags inherited from iter36/iter37
    s2.flags.pop("--use-upgear-head", None)
    s2.flags.pop("--use-system-ribbon-head", None)
    s2.flags.pop("--learnable-task-weights", None)
    s2.flags.update(
        {
            "--stratified-preset": "v15_iter38",
            "--max-run-epochs-per-bucket": (
                "real_hw_3plus:16,real_hw_1_2:8,pre_engraved:12,orchestral_8plus:10,"
                "printed_tails_perc_tab:10,real_hw_pseudo:4,neg_control:6"
            ),
            "--g11-directed-realhw-style-prob": 0.35,
            "--online-jit-hwsim-max-parts": 24,
            "--tag-insert-loss-weight": 0.05,
            "--jepa-loss-weight": 0.15,
            "--part-name-drop-prob": 0.0,
        }
    )
    return Recipe(
        tag="iter38",
        preset="v3_rebalanced_140m",
        description=(
            "Iter 38 Two-Gear UniOMR-144M (v3_rebalanced_140m): inherits iter37 core upgrades and adds "
            "v15_iter38 staff-stratified real_hw_3plus/real_hw_1_2, directed real_hw -> multi-staff hw_sim "
            "G11 style transfer (--g11-directed-realhw-style-prob 0.35), --online-jit-hwsim-max-parts 24, "
            "--jepa-loss-weight 0.15, and disables dead heads/learnable-task-weights/part-name-drop."
        ),
        stages=[
            s2,
            _make_rlvr_stage(preset="v3_rebalanced_140m", steps=600),
            _make_prose_refresh_stage(preset="v3_rebalanced_140m", steps=2000),
        ],
        gates="iter16b",
        parent_tag="iter35",
    )


def recipe_iter39() -> Recipe:
    """Iter 39: inherits iter38 + VerticalSpatialLayoutHead, ce-inv-freq-gamma 0.25, 52-part hw_sim Wave A+B+C, symbol-soup 4%->1% WSD, v6.5 band-folder distractors, and 4096/10000 local vs 12288/100000/512 highres context."""
    base = recipe_iter38()
    s2 = copy.deepcopy(base.stage("s2_full"))
    # Keep Meta-Guardrails Gate 4.1 active (do not inherit iter37's multi-head bundle override).
    s2.flags.pop("--allow-multi-head-bundle", None)
    s2.notes = (
        "Iter 39 Two-Gear UniOMR-144M (v3_rebalanced_140m): inherits iter38 and enables "
        "--ce-inv-freq-gamma 0.25, --gear2-cotrain-prob 0.25, --use-vertical-spatial-layout-head, "
        "--auto-post-sft-rlvr, --online-jit-hwsim-max-parts 52 (full T8 33-52st orchestral hw_sim "
        "coverage with hw-score-sim Wave A+B+C handwritten liberties), --online-jit-symbol-soup-prob "
        "0.04 (4% -> 1% WSD cooldown, 18-family 100% bekern_full), and v6.5 band-folder distractors "
        "(via variance_v5 Rust photo-degrade), while keeping max_seq_len=4096 / max_dec_len=4096 / "
        "dec_rope_base=10000.0 on local RTX 4080 SUPER warm-start (and scaling to 2048px / "
        "max_mem_tokens=8192 / max_seq_len=8192 / max_dec_len=12288 / dec_rope_base=100000 / "
        "chunked_ce_tokens=512 on colab_h100_highres)."
    )
    s2.flags.update(
        {
            "--max-seq-len": 4096,
            "--max-dec-len": 4096,
            "--dec-rope-base": 10000.0,
            "--ce-inv-freq-gamma": 0.25,
            "--text-gate-loss-weight": 0.25,
            "--gear2-cotrain-prob": 0.25,
            "--use-vertical-spatial-layout-head": True,
            "--auto-post-sft-rlvr": True,
            "--post-sft-rlvr-steps": 200,
            "--online-jit-deficit-json": r"D:\tmp\iter38_northstar_deficits.json",
            "--online-jit-hwsim-max-parts": 52,
            "--online-jit-symbol-soup-prob": 0.04,
        }
    )
    return Recipe(
        tag="iter39",
        preset="v3_rebalanced_140m",
        description=(
            "Iter 39 Two-Gear UniOMR-144M (v3_rebalanced_140m): inherits iter38 and adds "
            "--ce-inv-freq-gamma 0.25, --use-vertical-spatial-layout-head, --gear2-cotrain-prob 0.25, "
            "--auto-post-sft-rlvr, --online-jit-hwsim-max-parts 52 (hw-score-sim Wave A+B+C handwritten "
            "liberties), --online-jit-symbol-soup-prob 0.04 (4% -> 1% WSD cooldown, 18-family 100% "
            "bekern_full), v6.5 band-folder distractors (variance_v5), and explicit 4096/10000.0 local "
            "vs 12288/100000/512 colab_h100_highres split."
        ),
        stages=[
            s2,
            _make_rlvr_stage(preset="v3_rebalanced_140m", steps=200),
            _make_prose_refresh_stage(preset="v3_rebalanced_140m", steps=2000),
        ],
        gates="iter16b",
        parent_tag="iter38",
    )


RECIPES = {
    "iter16a": recipe_iter16a,
    "iter16b": recipe_iter16b,
    "iter18": recipe_iter18,
    "iter19": recipe_iter19,
    "iter20": recipe_iter20,
    "iter31": recipe_iter31,
    "iter31_rlvr": recipe_iter31_rlvr,
    "iter31_prose_refresh": recipe_iter31_prose_refresh,
    "iter33": recipe_iter33,
    "iter34": recipe_iter34,
    "iter35": recipe_iter35,
    "iter36": recipe_iter36,
    "iter37": recipe_iter37,
    "iter38": recipe_iter38,
    "iter39": recipe_iter39,
}


def get_recipe(tag: str) -> Recipe:
    if tag not in RECIPES:
        raise KeyError(f"unknown recipe {tag!r}; choose from {sorted(RECIPES)}")
    return RECIPES[tag]()


# --------------------------------------------------------------------------------------
# Platform rules + safety checks
# --------------------------------------------------------------------------------------
def check_input_paths(flags: Mapping[str, Any]) -> List[str]:
    """Return a list of violations (empty = ok) for denylisted training-input paths."""
    bad: List[str] = []
    for fl in INPUT_PATH_FLAGS:
        val = flags.get(fl)
        if not val or val is True:
            continue
        low = str(val).replace("\\", "/").lower()
        for deny in PATH_DENYLIST:
            if deny in low:
                bad.append(f"{fl}={val} matches denylisted {deny!r}")
    return bad


_FALLBACK_BACKBONE_ATTACHED_CFG_ATTRS: Tuple[str, ...] = (
    "use_query_spatial_bias",
    "learnable_router_blend",
    "enable_staff_rectifier",
    "enable_vprofile_struct_head",
    "staff_geometry_field",
    "sys_staff_bar_head",
    "soft_band_cross_attn",
    "visual_gated_xattn",
    "use_staff_seg_aux",
    "use_sys_count_aux",
    "use_sys_y_aux",
    "use_text_aux_head",
    "use_stroke_hog_head",
    "use_chained_mtp",
    "g11_enable_style_adv_head",
    "use_bd3_repair_head",
)


def _flags_to_uni_cfg(flags: Mapping[str, Any]) -> Any:
    """Resolve ``UniOMRv2Config`` from a recipe stage flag dict via ``train_uni_v2``."""
    this_dir = str(Path(__file__).resolve().parent)
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)
    import train_uni_v2  # type: ignore

    parser = train_uni_v2.build_arg_parser()
    parsed, _unknown = parser.parse_known_args(flags_to_argv(flags))
    return train_uni_v2._build_cfg_from_args(parsed)


def check_recipe_head_bundle(
    recipe: Recipe,
    stage: str,
    flags: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    """Enforce Meta-Guardrails Gate 4.1 head-bundle guard on ``>= 4k``-step recipes with ``parent_tag``."""
    if not recipe.parent_tag:
        return None
    if bool(flags.get("--train-prose-head-only", False)) or bool(flags.get("--rlvr-grpo", False)):
        return None
    steps_val = int(flags.get("--steps", 0) or 0)
    if steps_val < 4000:
        return None
    allow_bundle = bool(flags.get("--allow-multi-head-bundle", False))
    parent_rec = get_recipe(recipe.parent_tag)
    try:
        parent_stage = parent_rec.stage(stage)
    except KeyError:
        parent_stage = parent_rec.stages[0]
    cur_cfg = _flags_to_uni_cfg(flags)
    parent_cfg = _flags_to_uni_cfg(parent_stage.flags)

    this_dir = str(Path(__file__).resolve().parent)
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)
    try:
        import prelaunch_gates  # type: ignore

        return prelaunch_gates.check_head_bundle_guard(
            cur_cfg,
            parent_cfg,
            steps=steps_val,
            allow_multi_head_bundle=allow_bundle,
        )
    except ImportError:
        added = [
            attr
            for attr in _FALLBACK_BACKBONE_ATTACHED_CFG_ATTRS
            if bool(getattr(cur_cfg, attr, False)) and not bool(getattr(parent_cfg, attr, False))
        ]
        if len(added) > 1 and not allow_bundle:
            raise RuntimeError(
                f"[Gate 4.1 Head-Bundle Guard] Refusing >=4000-step recipe {recipe.tag!r} "
                f"(parent={recipe.parent_tag!r}, steps={steps_val}) enabling {len(added)} "
                f"brand-new backbone-attached heads: {added}. Pass --allow-multi-head-bundle to override."
            )
        return {
            "exempt": False,
            "reason": "ok",
            "added_heads": added,
            "allowed_override": allow_bundle,
        }


def _override_keys(overrides: Sequence[str]) -> set[str]:
    keys: set[str] = set()
    for ov in overrides:
        k = ov.split("=", 1)[0].strip()
        if not k:
            continue
        if not k.startswith("--"):
            k = "--" + k
        keys.add(k)
    return keys


def apply_platform(
    flags: Mapping[str, Any],
    platform: str,
    *,
    vram_gb: Optional[float] = None,
    explicit_overrides: Optional[Sequence[str]] = None,
) -> Tuple[Flags, List[str]]:
    """Return ``(flags', warnings)`` with platform-safe overrides applied (inputs untouched)."""
    if platform not in PLATFORMS:
        raise ValueError(f"unknown platform {platform!r}")
    prof = PLATFORMS[platform]
    ov_keys = _override_keys(explicit_overrides or ())
    is_linux_colab = prof.name != "local"
    out: Flags = dict(flags)
    warns: List[str] = []
    if CHANNELS_LAST in out:
        out.pop(CHANNELS_LAST)
        warns.append("dropped --channels-last (Windows cuDNN 9.10 recompile / Colab fused-Adam resume crash)")
    if prof.name == "local" and ("--torch-compile" in out or "--torch-compile-mode" in out):
        out.pop("--torch-compile", None)
        out.pop("--torch-compile-mode", None)
        warns.append("dropped --torch-compile on local Windows (Linux CUDA A100/H100 only)")
    bs, ga = prof.batch_size, prof.grad_accum
    user_bs = is_linux_colab and "--batch-size" in ov_keys
    user_ga = is_linux_colab and "--grad-accum" in ov_keys
    if out.get("--preset") == "v3_rebalanced_140m":
        out.setdefault("--max-mem-tokens", 4096)
    if out.get("--aniso-patch-merger"):
        out.setdefault(
            "--max-mem-tokens",
            4096 if out.get("--preset") == "v3_rebalanced_140m" else 6144,
        )
        if not user_bs and bs > 1 and (vram_gb is None or vram_gb < 64.0):
            bs = max(1, bs // 2)
            ga = ga * (prof.batch_size // bs)
            warns.append(
                f"halved --batch-size {prof.batch_size}->{bs} (grad-accum {prof.grad_accum}->{ga}) "
                f"for --aniso-patch-merger VRAM safety on {platform}"
            )
    if not user_bs:
        out["--batch-size"] = bs
    if not user_ga:
        out["--grad-accum"] = ga
    if not (is_linux_colab and "--num-workers" in ov_keys):
        nw = (
            prof.fullpage_num_workers
            if (out.get("--curriculum") == "fullpage" and prof.fullpage_num_workers is not None)
            else prof.num_workers
        )
        out["--num-workers"] = nw
    out["--prefetch-threads"] = prof.prefetch_threads
    if prof.strip_batch_size is not None and "--strip-batch-size" in out:
        out["--strip-batch-size"] = prof.strip_batch_size
    if not (is_linux_colab and "--grad-checkpoint" in ov_keys):
        if prof.grad_checkpoint is True:
            out["--grad-checkpoint"] = True
        elif prof.grad_checkpoint is False:
            out.pop("--grad-checkpoint", None)
    if prof.target_fullpage_max_dim is not None:
        if out.get("--curriculum") != "strip" and not (is_linux_colab and "--fullpage-max-dim" in ov_keys):
            out["--fullpage-max-dim"] = int(prof.target_fullpage_max_dim)
    elif "--fullpage-max-dim" in out:
        cap = prof.fullpage_max_dim
        if int(out["--fullpage-max-dim"]) > cap:
            warns.append(f"clamped --fullpage-max-dim {out['--fullpage-max-dim']} -> {cap} on {platform}")
            out["--fullpage-max-dim"] = cap
    if prof.max_mem_tokens is not None and not (is_linux_colab and "--max-mem-tokens" in ov_keys):
        out["--max-mem-tokens"] = int(prof.max_mem_tokens)
    if prof.max_seq_len is not None and not (is_linux_colab and "--max-seq-len" in ov_keys):
        out["--max-seq-len"] = int(prof.max_seq_len)
    if prof.max_dec_len is not None and not (is_linux_colab and "--max-dec-len" in ov_keys):
        out["--max-dec-len"] = int(prof.max_dec_len)
    if prof.dec_rope_base is not None and not (is_linux_colab and "--dec-rope-base" in ov_keys):
        out["--dec-rope-base"] = float(prof.dec_rope_base)
    if prof.chunked_ce_tokens is not None and not (is_linux_colab and "--chunked-ce-tokens" in ov_keys):
        out["--chunked-ce-tokens"] = int(prof.chunked_ce_tokens)
    if prof.gear2_cotrain_prob is not None and out.get("--curriculum") != "strip":
        if not (is_linux_colab and "--gear2-cotrain-prob" in ov_keys):
            out["--gear2-cotrain-prob"] = float(prof.gear2_cotrain_prob)
    if prof.no_cudnn:
        out["--no-cudnn"] = True
    else:
        out.pop("--no-cudnn", None)  # Linux cuDNN + fixed buckets is fast
    if vram_gb is not None and vram_gb < 15.0:
        # < 15 GB card: anything beyond B=1 risks OOM / WDDM swap.
        out["--batch-size"] = 1
    return out, warns


def apply_overrides(flags: Mapping[str, Any], overrides: Sequence[str]) -> Flags:
    """Apply ``--set --flag=value`` style overrides (``none`` drops a flag, ``true`` = bare flag)."""
    out: Flags = dict(flags)
    for ov in overrides:
        if "=" not in ov:
            raise ValueError(f"override {ov!r} must be --flag=value")
        k, v = ov.split("=", 1)
        if not k.startswith("--"):
            k = "--" + k
        lv = v.strip().lower()
        if lv in ("none", "null", "false"):
            out.pop(k, None)
        elif lv == "true":
            out[k] = True
        else:
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


def flags_to_argv(flags: Mapping[str, Any]) -> List[str]:
    argv: List[str] = []
    for k, v in flags.items():
        if v is None or v is False:
            continue
        argv.append(k)
        if v is not True:
            argv.append(_fmt(v))
    return argv


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def build_train_cmd(
    *,
    recipe: Recipe,
    stage: str,
    platform: str,
    python_exe: str,
    train_script: str,
    out_dir: str,
    inputs: Optional[Mapping[str, Any]] = None,
    resume: Optional[str] = None,
    init_from: Optional[str] = None,
    teacher_ckpt: Optional[str] = None,
    milestones: Optional[Sequence[int]] = None,
    overrides: Sequence[str] = (),
    vram_gb: Optional[float] = None,
    steps: Optional[int] = None,
) -> Tuple[List[str], List[str]]:
    """Build the exact train command. Returns ``(argv, warnings)``; raises on data-leak violations.

    ``resume`` wins over ``init_from`` (a resumed run already carries its own weights).
    """
    st = recipe.stage(stage)
    flags: Flags = copy.deepcopy(st.flags)
    if steps is not None:
        flags["--steps"] = int(steps)
    flags = apply_overrides(flags, overrides)
    flags.update(dict(inputs or {}))
    violations = check_input_paths(flags)
    if violations:
        raise ValueError("training-input denylist violation: " + "; ".join(violations))
    check_recipe_head_bundle(recipe, stage, flags)
    flags, warns = apply_platform(
        flags,
        platform,
        vram_gb=vram_gb,
        explicit_overrides=tuple(_override_keys(overrides)),
    )
    flags["--out-dir"] = str(out_dir)
    ms = tuple(milestones) if milestones is not None else st.milestones
    if ms:
        flags["--ema-milestone-steps"] = ",".join(str(int(m)) for m in ms)
    if resume:
        flags["--resume"] = str(resume)
        flags.pop("--init-from", None)
        # Preserve original init_from as frozen EXP-U05 KL-Lock anchor across resumes
        # unless user explicitly provided --pseudo-rkl-ref-ckpt or --pseudo-rkl-use-ema.
        if (
            init_from
            and float(flags.get("--pseudo-struct-rkl-weight", 0.0) or 0.0) > 0.0
            and not bool(flags.get("--pseudo-rkl-use-ema", False))
            and not flags.get("--pseudo-rkl-ref-ckpt")
        ):
            flags["--pseudo-rkl-ref-ckpt"] = str(init_from)
    elif init_from:
        flags["--init-from"] = str(init_from)
    if teacher_ckpt:
        flags["--teacher-ckpt"] = str(teacher_ckpt)
    else:  # KD flags without a teacher are inert/confusing: drop them
        for k in [
            k
            for k in flags
            if k.startswith("--kd-") or k in ("--teacher-max-dim", "--teacher-drop-step")
        ]:
            flags.pop(k)
    return [python_exe, "-u", train_script, *flags_to_argv(flags)], warns


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", default="iter16a", choices=sorted(RECIPES))
    ap.add_argument("--stage", default="s2_full")
    ap.add_argument("--platform", default="local", choices=sorted(PLATFORMS))
    ap.add_argument("--out-dir", default="OUT")
    ap.add_argument("--init-from")
    ap.add_argument("--resume")
    ap.add_argument("--teacher-ckpt")
    ap.add_argument("--set", action="append", default=[], dest="overrides", metavar="flag=value")
    ap.add_argument("--input", action="append", default=[], metavar="flag=path")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--print-cmd", action="store_true")
    ap.add_argument("--dump-spec", action="store_true", help="print the recipe stage as JSON")
    a = ap.parse_args(argv)
    rec = get_recipe(a.recipe)
    if a.dump_spec:
        print(json.dumps({"tag": rec.tag, "stage": a.stage, "steps": rec.stage(a.stage).steps,
                          "flags": rec.stage(a.stage).flags}, indent=2))
        return 0
    inputs = dict(i.split("=", 1) for i in a.input)
    cmd, warns = build_train_cmd(
        recipe=rec, stage=a.stage, platform=a.platform, python_exe="python",
        train_script="tmp-train/mvd/train_uni_v2.py", out_dir=a.out_dir, inputs=inputs,
        resume=a.resume, init_from=a.init_from, teacher_ckpt=a.teacher_ckpt,
        overrides=a.overrides, steps=a.steps,
    )
    for w in warns:
        print(f"# WARN: {w}", file=sys.stderr)
    print(" ".join(cmd))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

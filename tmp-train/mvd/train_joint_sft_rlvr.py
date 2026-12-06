#!/usr/bin/env python3
r"""Unified Joint SFT + RLVR Trainer for `iter27+` (Interleaved CE + RLVR-Next in One Loop).

Combines our proven `iter26b_s2` SFT recipe (`-PureCEKeepSysStruct`: `InkTokenRouterV2`,
`SysYHead / sys_count 0.25`, `struct-token-loss-weight 3.0` incl. `<pickup>`,
`EXP-U05 KL-Lock 0.25`, `text-aux 0.75`, `expr 1.5`, `v11` stratification) with
interleaved `RLVR-Next` steps (`1` RLVR step every `N=8..16` SFT steps after warmup:
`DAPO` + `DensePRM` + `MVSC` + `--expr-preserve-weight 0.25` + `c606d77` 3 era-invariant
structural guards on mixed labeled + unlabeled 10k pure-HW + `>= 5%` hard `neg_control`).

Both SFT and RLVR share ONE unified optimizer, ONE WSD LR schedule, ONE EMA shadow,
and ONE atomic checkpoint / milestone stream — so SFT never drifts into `CFR_HWM`
and RLVR never forgets `S_expr_text` or printed precision.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import rlvr_clean_verifier as rcv  # noqa: E402
import train_grpo_rlvr as tgr  # noqa: E402


@dataclass
class JointSftRlvrConfig:
    """Configuration for unified Joint SFT + RLVR training (`iter27+`)."""

    # Core SFT (`iter26b_s2 -PureCEKeepSysStruct`) recipe knobs
    max_steps: int = 6000
    lr: float = 1.0e-4
    muon_lr: float = 1.5e-4
    warmup_steps: int = 300
    wsd_decay_frac: float = 0.30
    min_lr_ratio: float = 0.05
    sft_grad_clip: float = 1.0
    ema_decay: float = 0.999
    stratified_preset: str = "v11_iter26"
    struct_token_loss_weight: float = 3.0
    state_token_loss_weight: float = 2.5
    sys_y_loss_weight: float = 0.25
    sys_count_loss_weight: float = 0.25
    saliency_loss_weight: float = 0.10
    pseudo_struct_rkl_weight: float = 0.25
    text_aux_loss_weight: float = 0.75
    expr_token_loss_weight: float = 1.5
    tok_dropout: float = 0.12

    # Interleaved RLVR-Next schedule & trust-region knobs
    rlvr_warmup_steps: int = 300
    rlvr_every: int = 10
    rlvr_loss_scale: float = 0.50
    rlvr_grad_clip: float = 0.50
    rlvr_ref_sync_every: int = 500
    rlvr_nc_frac: float = 0.10
    rlvr_unlabeled_frac: float = 0.50
    rlvr_group_size: int = 4
    rlvr_max_gen_len: int = 3584
    rlvr_kl_beta: float = 0.04
    rlvr_expr_preserve_weight: float = 0.25
    rlvr_extra_struct_weight: float = 0.15
    use_dapo: bool = True
    rlvr_ppo_epochs: int = 2
    rlvr_clip_low: float = 0.20
    rlvr_clip_high: float = 0.28
    use_dense_prm: bool = True
    rlvr_dense_prm_alpha: float = 0.35
    use_mvsc: bool = True
    rlvr_mvsc_compile_gate: bool = True
    mvsc_zoomed_anchor: bool = False
    mvsc_zoom_scale: float = 2.0
    mvsc_anchor_weight: float = 2.5

    # Checkpointing & logging
    milestones: Tuple[int, ...] = (2000, 4000, 6000)
    log_every: int = 20
    seed: int = 20261206

    def validate(self) -> None:
        if self.rlvr_every < 1:
            raise ValueError(f"rlvr_every must be >= 1, got {self.rlvr_every}")
        if self.rlvr_nc_frac < 0.05:
            raise ValueError(
                f"rlvr_nc_frac must be >= 0.05 to protect 24/24 NC PASS, got {self.rlvr_nc_frac}"
            )
        if self.rlvr_unlabeled_frac < 0.0 or (self.rlvr_unlabeled_frac + self.rlvr_nc_frac) > 1.0:
            raise ValueError(
                f"rlvr_unlabeled_frac ({self.rlvr_unlabeled_frac}) + rlvr_nc_frac ({self.rlvr_nc_frac}) must be <= 1.0"
            )
        if self.sys_count_loss_weight <= 0.0 or self.struct_token_loss_weight < 1.5:
            raise ValueError(
                "iter27+ requires SysYHead/sys_count (>0) and struct_token_loss_weight (>=1.5) active!"
            )


class JointSftRlvrScheduler:
    """Deterministic step-level schedule for interleaved SFT + RLVR + EMA ref sync."""

    def __init__(self, cfg: JointSftRlvrConfig):
        cfg.validate()
        self.cfg = cfg

    def should_run_rlvr(self, step: int) -> bool:
        if step < self.cfg.rlvr_warmup_steps:
            return False
        return ((step - self.cfg.rlvr_warmup_steps) % self.cfg.rlvr_every) == 0

    def should_sync_ref_from_ema(self, step: int) -> bool:
        if self.cfg.rlvr_ref_sync_every <= 0 or step <= 0:
            return False
        return (step % self.cfg.rlvr_ref_sync_every) == 0

    def lr_multiplier(self, step: int) -> float:
        """WSD schedule: linear warmup -> flat plateau -> cosine cooldown."""
        if step < self.cfg.warmup_steps:
            return float(step + 1) / float(max(1, self.cfg.warmup_steps))
        decay_steps = max(1, int(round(self.cfg.max_steps * self.cfg.wsd_decay_frac)))
        decay_start = max(self.cfg.warmup_steps, self.cfg.max_steps - decay_steps)
        if step < decay_start:
            return 1.0
        prog = min(1.0, float(step - decay_start) / float(decay_steps))
        cos_v = 0.5 * (1.0 + math.cos(math.pi * prog))
        return self.cfg.min_lr_ratio + (1.0 - self.cfg.min_lr_ratio) * cos_v

    def sample_rlvr_batch_kinds(self, batch_size: int, rng: random.Random) -> List[str]:
        """Sample RLVR batch item kinds (`neg_control`, `unlabeled_hw`, `labeled`)."""
        kinds: List[str] = []
        for _ in range(batch_size):
            u = rng.random()
            if u < self.cfg.rlvr_nc_frac:
                kinds.append("neg_control")
            elif u < self.cfg.rlvr_nc_frac + self.cfg.rlvr_unlabeled_frac:
                kinds.append("unlabeled_hw")
            else:
                kinds.append("labeled")
        return kinds


class UnifiedEMAShadow:
    """Lightweight EMA shadow updated on BOTH SFT and interleaved RLVR steps."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }
        self.updates: int = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def copy_to(self, target_model: nn.Module) -> None:
        sd = target_model.state_dict()
        for k, v in self.shadow.items():
            if k in sd:
                sd[k].copy_(v)
        target_model.load_state_dict(sd, strict=False)


def build_rlvr_next_grpo_cfg(cfg: JointSftRlvrConfig) -> tgr.GRPOTrainerConfig:
    """Construct `GRPOTrainerConfig` with the full verified RLVR-Next stack."""
    valid_fields = set(tgr.GRPOTrainerConfig.__dataclass_fields__.keys())
    candidate_map: Dict[str, Any] = {
        "group_size": cfg.rlvr_group_size,
        "max_len": cfg.rlvr_max_gen_len,
        "kl_beta": cfg.rlvr_kl_beta,
        "enable_v23_struct_rewards": True,
        "ppo_epochs": cfg.rlvr_ppo_epochs if cfg.use_dapo else 1,
        "clip_low": cfg.rlvr_clip_low if cfg.use_dapo else 0.0,
        "clip_high": cfg.rlvr_clip_high if cfg.use_dapo else 0.0,
        "loss_norm": "token" if cfg.use_dapo else "auto",
        "kl_token_mean": bool(cfg.use_dapo),
        "dense_prm": bool(cfg.use_dense_prm),
        "dense_prm_alpha": float(cfg.rlvr_dense_prm_alpha),
        "unlabeled_multiview": bool(cfg.use_mvsc),
        "unlabeled_compile_gate": bool(cfg.use_mvsc and cfg.rlvr_mvsc_compile_gate),
        "mvsc_zoomed_anchor": bool(cfg.mvsc_zoomed_anchor),
        "mvsc_zoom_scale": float(cfg.mvsc_zoom_scale),
        "mvsc_anchor_weight": float(cfg.mvsc_anchor_weight),
        "expr_preserve_weight": float(cfg.rlvr_expr_preserve_weight),
    }
    kwargs = {k: v for k, v in candidate_map.items() if k in valid_fields}
    return tgr.GRPOTrainerConfig(**kwargs)


def compute_extra_struct_guard_bonus(
    rollout_tokens: Sequence[Sequence[str]],
    is_neg_controls: Sequence[bool],
    weight: float = 0.15,
) -> List[float]:
    """Apply `c606d77` 3 era-invariant structural guards (strictly 0.0 on neg_control)."""
    if weight <= 0.0:
        return [0.0 for _ in rollout_tokens]
    penalties: List[float] = []
    for toks, is_nc in zip(rollout_tokens, is_neg_controls):
        if is_nc:
            penalties.append(0.0)
        else:
            inv = rcv.check_structural_invariants(toks)
            penalties.append(-float(weight) * float(inv["extra_struct_penalty"]))
    return penalties


def _atomic_save_ckpt(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, path)


def run_joint_training_loop(
    model: nn.Module,
    ref_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    sft_batch_iter: Iterable[Any],
    rlvr_batch_iter: Iterable[Any],
    *,
    sft_loss_fn: Callable[[nn.Module, nn.Module, Any], Tuple[torch.Tensor, Dict[str, Any]]],
    rlvr_loss_fn: Callable[[nn.Module, nn.Module, Any], Tuple[torch.Tensor, Dict[str, Any]]],
    cfg: JointSftRlvrConfig,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute unified Joint SFT + RLVR loop sharing one optimizer, EMA, and checkpoint stream."""
    sched = JointSftRlvrScheduler(cfg)
    ema = UnifiedEMAShadow(model, decay=cfg.ema_decay)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    base_lrs = [float(pg["lr"]) for pg in optimizer.param_groups]
    sft_it = iter(sft_batch_iter)
    rlvr_it = iter(rlvr_batch_iter)

    history: List[Dict[str, Any]] = []
    n_sft_steps = 0
    n_rlvr_steps = 0
    n_ref_syncs = 0
    t0 = time.time()

    for step in range(1, cfg.max_steps + 1):
        # 1. Update WSD LR on unified optimizer
        mult = sched.lr_multiplier(step - 1)
        for pg, blr in zip(optimizer.param_groups, base_lrs):
            pg["lr"] = blr * mult

        # 2. SFT CE step
        model.train()
        optimizer.zero_grad(set_to_none=True)
        sft_batch = next(sft_it)
        sft_loss, sft_metrics = sft_loss_fn(model, ref_model, sft_batch)
        if not torch.isfinite(sft_loss):
            raise RuntimeError(f"Non-finite SFT loss at step {step}: {sft_loss}")
        sft_loss.backward()
        sft_gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.sft_grad_clip))
        optimizer.step()
        ema.update(model)
        n_sft_steps += 1

        step_rec: Dict[str, Any] = {
            "step": step,
            "lr_mult": round(mult, 5),
            "sft_loss": round(float(sft_loss.detach().item()), 5),
            "sft_gnorm": round(sft_gnorm, 4),
            "ran_rlvr": False,
        }
        if isinstance(sft_metrics, dict):
            step_rec["sft_metrics"] = sft_metrics

        # 3. Interleaved RLVR-Next step (on exact same model, optimizer, and EMA!)
        if sched.should_run_rlvr(step):
            optimizer.zero_grad(set_to_none=True)
            rlvr_batch = next(rlvr_it)
            rlvr_loss, rlvr_metrics = rlvr_loss_fn(model, ref_model, rlvr_batch)
            scaled_rlvr_loss = rlvr_loss * float(cfg.rlvr_loss_scale)
            if torch.isfinite(scaled_rlvr_loss):
                scaled_rlvr_loss.backward()
                rlvr_gnorm = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.rlvr_grad_clip)
                )
                if math.isfinite(rlvr_gnorm):
                    optimizer.step()
                    ema.update(model)
                    n_rlvr_steps += 1
                    step_rec["ran_rlvr"] = True
                    step_rec["rlvr_loss"] = round(float(rlvr_loss.detach().item()), 5)
                    step_rec["rlvr_gnorm"] = round(rlvr_gnorm, 4)
                    if isinstance(rlvr_metrics, dict):
                        step_rec["rlvr_metrics"] = rlvr_metrics
                else:
                    optimizer.zero_grad(set_to_none=True)
                    step_rec["rlvr_skipped"] = "nonfinite_grad"
            else:
                optimizer.zero_grad(set_to_none=True)
                step_rec["rlvr_skipped"] = "nonfinite_loss"

        # 4. Periodic frozen-ref refresh from EMA so KL anchor tracks improving SFT policy
        if sched.should_sync_ref_from_ema(step):
            ema.copy_to(ref_model)
            ref_model.eval()
            n_ref_syncs += 1
            step_rec["ref_synced"] = True

        history.append(step_rec)

        # 5. Atomic milestone & rolling checkpoint saves
        if out_dir is not None and (step in cfg.milestones or step == cfg.max_steps):
            ema_state = copy.deepcopy(model.state_dict())
            for k, v in ema.shadow.items():
                if k in ema_state:
                    ema_state[k] = v.detach().cpu()
            payload = {
                "step": step,
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "ema_state_dict": ema_state,
                "optimizer_state_dict": optimizer.state_dict(),
                "joint_cfg": asdict(cfg),
                "n_sft_steps": n_sft_steps,
                "n_rlvr_steps": n_rlvr_steps,
            }
            if step in cfg.milestones:
                _atomic_save_ckpt(out_dir / f"step_{step:06d}_ema.pt", payload)
            _atomic_save_ckpt(out_dir / "uni_omr_v2_joint_latest.pt", payload)

    return {
        "max_steps": cfg.max_steps,
        "n_sft_steps": n_sft_steps,
        "n_rlvr_steps": n_rlvr_steps,
        "n_ref_syncs": n_ref_syncs,
        "ema_updates": ema.updates,
        "elapsed_s": round(time.time() - t0, 3),
        "history": history,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="iter27+ Unified Joint SFT + RLVR Trainer")
    ap.add_argument("--init-from", type=Path, default=None)
    ap.add_argument("--sft-manifest", type=Path, default=None)
    ap.add_argument("--unlabeled-manifest", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path(r"D:\tmp\iter27_joint_sft_rlvr"))
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--rlvr-every", type=int, default=10)
    ap.add_argument("--rlvr-warmup-steps", type=int, default=300)
    ap.add_argument("--rlvr-loss-scale", type=float, default=0.50)
    ap.add_argument("--rlvr-nc-frac", type=float, default=0.10)
    ap.add_argument("--rlvr-unlabeled-frac", type=float, default=0.50)
    ap.add_argument("--rlvr-ref-sync-every", type=int, default=500)
    ap.add_argument("--rlvr-expr-preserve-weight", "--expr-preserve-weight", dest="rlvr_expr_preserve_weight", type=float, default=0.25)
    ap.add_argument("--rlvr-extra-struct-weight", type=float, default=0.15)
    ap.add_argument("--struct-token-loss-weight", type=float, default=3.0)
    ap.add_argument("--state-token-loss-weight", type=float, default=2.5)
    ap.add_argument("--sys-y-loss-weight", type=float, default=0.25)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--clip-low", type=float, default=0.20)
    ap.add_argument("--clip-high", type=float, default=0.28)
    ap.add_argument("--dense-prm-alpha", type=float, default=0.35)
    ap.add_argument("--mvsc-zoomed-anchor", "--mvsc-zoom-anchor", dest="mvsc_zoomed_anchor", action="store_true")
    ap.add_argument("--mvsc-zoom-scale", type=float, default=2.0)
    ap.add_argument("--mvsc-anchor-weight", type=float, default=2.5)
    ap.add_argument("--dry-run", action="store_true", help="Validate Joint SFT+RLVR config & RLVR-Next wiring only")
    args = ap.parse_args(argv)

    cfg = JointSftRlvrConfig(
        max_steps=args.max_steps,
        struct_token_loss_weight=args.struct_token_loss_weight,
        state_token_loss_weight=args.state_token_loss_weight,
        sys_y_loss_weight=args.sys_y_loss_weight,
        rlvr_every=args.rlvr_every,
        rlvr_warmup_steps=args.rlvr_warmup_steps,
        rlvr_loss_scale=args.rlvr_loss_scale,
        rlvr_nc_frac=args.rlvr_nc_frac,
        rlvr_unlabeled_frac=args.rlvr_unlabeled_frac,
        rlvr_ref_sync_every=args.rlvr_ref_sync_every,
        rlvr_expr_preserve_weight=args.rlvr_expr_preserve_weight,
        rlvr_extra_struct_weight=args.rlvr_extra_struct_weight,
        rlvr_ppo_epochs=args.ppo_epochs,
        rlvr_clip_low=args.clip_low,
        rlvr_clip_high=args.clip_high,
        rlvr_dense_prm_alpha=args.dense_prm_alpha,
        mvsc_zoomed_anchor=bool(args.mvsc_zoomed_anchor),
        mvsc_zoom_scale=args.mvsc_zoom_scale,
        mvsc_anchor_weight=args.mvsc_anchor_weight,
    )
    cfg.validate()
    grpo_cfg = build_rlvr_next_grpo_cfg(cfg)
    sched = JointSftRlvrScheduler(cfg)
    n_rlvr_planned = sum(1 for s in range(1, cfg.max_steps + 1) if sched.should_run_rlvr(s))

    summary = {
        "dry_run": bool(args.dry_run),
        "joint_cfg": asdict(cfg),
        "planned_sft_steps": cfg.max_steps,
        "planned_rlvr_steps": n_rlvr_planned,
        "grpo_cfg_summary": {
            "group_size": grpo_cfg.group_size,
            "kl_beta": grpo_cfg.kl_beta,
            "ppo_epochs": grpo_cfg.ppo_epochs,
            "clip_low": grpo_cfg.clip_low,
            "clip_high": grpo_cfg.clip_high,
            "loss_norm": grpo_cfg.loss_norm,
            "dense_prm": grpo_cfg.dense_prm,
            "dense_prm_alpha": grpo_cfg.dense_prm_alpha,
            "unlabeled_multiview": grpo_cfg.unlabeled_multiview,
            "unlabeled_compile_gate": grpo_cfg.unlabeled_compile_gate,
            "mvsc_zoomed_anchor": grpo_cfg.mvsc_zoomed_anchor,
            "mvsc_zoom_scale": grpo_cfg.mvsc_zoom_scale,
            "mvsc_anchor_weight": grpo_cfg.mvsc_anchor_weight,
            "expr_preserve_weight": grpo_cfg.expr_preserve_weight,
        },
    }
    print(json.dumps(summary, indent=2))
    if args.dry_run:
        return 0
    print(
        "[joint-sft-rlvr] Full Colab A100/H100 training should be launched via the Colab runner "
        "which hydrates iter27 shards + rlvr_megacorp_unlabeled_10k.tar and passes the UniOMR data loaders "
        "into `run_joint_training_loop(...)`."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

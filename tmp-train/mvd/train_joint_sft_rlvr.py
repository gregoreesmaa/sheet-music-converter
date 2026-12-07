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
from dataclasses import asdict, dataclass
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

import bekern_full as bf  # noqa: E402
import rlvr_clean_verifier as rcv  # noqa: E402
import train_grpo_rlvr as tgr  # noqa: E402
import train_uni_v2 as tuv  # noqa: E402
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402


@dataclass
class JointSftRlvrConfig:
    """Configuration for unified Joint SFT + RLVR training (`iter27+`)."""

    # Core SFT (`iter26b_s2 -PureCEKeepSysStruct`) recipe knobs
    max_steps: int = 6000
    lr: float = 1.0e-4
    warmup_steps: int = 300
    wsd_decay_frac: float = 0.30
    min_lr_ratio: float = 0.05
    sft_grad_clip: float = 1.0
    ema_decay: float = 0.999
    stratified_preset: str = "v12_iter28"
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
    """Lightweight CPU-backed EMA shadow updated on BOTH SFT and interleaved RLVR steps."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().float().cpu().clone()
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
                self.shadow[k].mul_(d).add_(v.detach().float().cpu(), alpha=1.0 - d)

    @torch.no_grad()
    def copy_to(self, target_model: nn.Module) -> None:
        sd = target_model.state_dict()
        for k, v in self.shadow.items():
            if k in sd:
                sd[k].copy_(v.to(device=sd[k].device, dtype=sd[k].dtype))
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
        "extra_struct_weight": float(cfg.rlvr_extra_struct_weight),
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


_HISTORY_STRIP_KEYS = frozenset(("rewards", "advantages", "eff_advantages", "_ppo_cache"))


def _sanitize_metrics_for_history(metrics: Any) -> Dict[str, Any]:
    """Strip multi-element tensors and caches; convert 1-element tensors to plain Python floats."""
    if not isinstance(metrics, dict):
        return {}
    out: Dict[str, Any] = {}
    for k, v in metrics.items():
        if k in _HISTORY_STRIP_KEYS:
            continue
        if isinstance(v, torch.Tensor):
            if v.numel() == 1:
                out[k] = float(v.detach().item())
            # Multi-element tensors are stripped to prevent live CUDA VRAM leaks in history
            continue
        out[k] = v
    return out


def _atomic_save_ckpt(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, path)


def _resolve_vocab_list(
    model: nn.Module,
    model_cfg: Optional[UniOMRv2Config],
    model_cfg_dict: Optional[Dict[str, Any]],
) -> List[str]:
    """Resolve serialized vocab list for eval-ready checkpoints."""
    cfg_obj = model_cfg if model_cfg is not None else getattr(model, "cfg", None)
    if cfg_obj is not None:
        return tuv._model_vocab_list(cfg_obj)
    if isinstance(model_cfg_dict, dict):
        valid = set(UniOMRv2Config.__dataclass_fields__.keys())
        filtered = {k: v for k, v in model_cfg_dict.items() if k in valid}
        for tk in ("backbone_channels", "backbone_blocks"):
            if tk in filtered and isinstance(filtered[tk], list):
                filtered[tk] = tuple(filtered[tk])
        if filtered:
            return tuv._model_vocab_list(UniOMRv2Config(**filtered))
    return list(bf.FULL_VOCAB)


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
    start_step: int = 0,
    save_every_minutes: float = 5.0,
    initial_ema: Optional[UnifiedEMAShadow] = None,
    initial_counts: Optional[Dict[str, int]] = None,
    model_cfg_dict: Optional[Dict[str, Any]] = None,
    model_cfg: Optional[UniOMRv2Config] = None,
    base_lrs: Optional[Sequence[float]] = None,
    grpo_cfg: Optional[tgr.GRPOTrainerConfig] = None,
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, Any]:
    """Execute unified Joint SFT + RLVR loop sharing one optimizer, EMA, and checkpoint stream."""
    sched = JointSftRlvrScheduler(cfg)
    ema = initial_ema if initial_ema is not None else UnifiedEMAShadow(model, decay=cfg.ema_decay)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Derive base_lrs strictly from explicit base_lrs or cfg.lr — NEVER from already-scaled
    # post-resume optimizer.param_groups[i]["lr"] (which would double-scale WSD LR on resume!).
    if base_lrs is not None:
        resolved_base_lrs = [float(x) for x in base_lrs]
    else:
        resolved_base_lrs = [float(cfg.lr) for _ in optimizer.param_groups]
    sft_it = iter(sft_batch_iter)
    rlvr_it = iter(rlvr_batch_iter)

    history: List[Dict[str, Any]] = []
    counts = initial_counts or {}
    n_sft_steps = int(counts.get("n_sft_steps", 0))
    n_rlvr_steps = int(counts.get("n_rlvr_steps", 0))
    n_ref_syncs = int(counts.get("n_ref_syncs", 0))
    t0 = time.time()
    last_save_t = t0

    vocab_list = _resolve_vocab_list(model, model_cfg, model_cfg_dict)

    def _build_ckpt_payloads(cur_step: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        model_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        ema_state = {
            k: (ema.shadow[k].to(dtype=v.dtype).clone() if k in ema.shadow else v.clone())
            for k, v in model_sd.items()
        }
        # Lean eval-ready EMA checkpoint (NO optimizer bloat!)
        ema_payload: Dict[str, Any] = {
            "model": ema_state,
            "cfg": model_cfg_dict,
            "vocab": vocab_list,
            "iteration": int(cur_step),
            "step": int(cur_step),
            "ema_updates": int(ema.updates),
        }
        # Full resumable checkpoint (+ eval-compatible model/cfg/vocab keys)
        latest_payload: Dict[str, Any] = {
            "step": int(cur_step),
            "iteration": int(cur_step),
            "model": model_sd,
            "model_state_dict": model_sd,
            "ema_state_dict": ema_state,
            "optimizer_state_dict": tgr._to_cpu_obj(optimizer.state_dict()),
            "rng_state": tgr._capture_rng_state(),
            "ema_updates": int(ema.updates),
            "joint_cfg": asdict(cfg),
            "vocab": vocab_list,
            "n_sft_steps": n_sft_steps,
            "n_rlvr_steps": n_rlvr_steps,
            "n_ref_syncs": n_ref_syncs,
        }
        if model_cfg_dict is not None:
            latest_payload["cfg"] = model_cfg_dict
            latest_payload["model_cfg"] = model_cfg_dict
            latest_payload["config"] = model_cfg_dict
        if n_ref_syncs > 0:
            latest_payload["ref_state_dict"] = {
                k: v.detach().cpu() for k, v in ref_model.state_dict().items()
            }
        return latest_payload, ema_payload

    _first_p = next(model.parameters(), None)
    loop_device = _first_p.device if _first_p is not None else torch.device("cpu")
    empty_cache_threshold_bytes = (
        tuv._compute_empty_cache_threshold_bytes(loop_device)
        if hasattr(tuv, "_compute_empty_cache_threshold_bytes")
        else 0
    )
    last_empty_cache_step = int(start_step) - 15

    for step in range(int(start_step) + 1, cfg.max_steps + 1):
        # 1. Update WSD LR on unified optimizer
        mult = sched.lr_multiplier(step - 1)
        for pg, blr in zip(optimizer.param_groups, resolved_base_lrs):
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
            step_rec["sft_metrics"] = _sanitize_metrics_for_history(sft_metrics)

        # 3. Interleaved RLVR-Next step (on exact same model, optimizer, and EMA!)
        if sched.should_run_rlvr(step):
            optimizer.zero_grad(set_to_none=True)
            rlvr_batch = next(rlvr_it)
            rlvr_loss, rlvr_metrics = rlvr_loss_fn(model, ref_model, rlvr_batch)
            ppo_cache = (
                rlvr_metrics.pop("_ppo_cache", None)
                if isinstance(rlvr_metrics, dict)
                else None
            )
            is_zero_var = isinstance(rlvr_metrics, dict) and bool(
                rlvr_metrics.get("skipped_zero_var", False)
            )
            scaled_rlvr_loss = rlvr_loss * float(cfg.rlvr_loss_scale)
            try:
                if is_zero_var:
                    optimizer.zero_grad(set_to_none=True)
                    step_rec["rlvr_skipped"] = "zero_var"
                    if isinstance(rlvr_metrics, dict):
                        step_rec["rlvr_metrics"] = _sanitize_metrics_for_history(rlvr_metrics)
                elif torch.isfinite(scaled_rlvr_loss) and scaled_rlvr_loss.requires_grad:
                    scaled_rlvr_loss.backward()
                    rlvr_gnorm = float(
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.rlvr_grad_clip)
                    )
                    if math.isfinite(rlvr_gnorm):
                        optimizer.step()
                        # Additional DAPO / PPO epochs (1 .. ppo_epochs - 1) over cached rollouts
                        if (
                            ppo_cache is not None
                            and grpo_cfg is not None
                            and int(grpo_cfg.ppo_epochs) > 1
                        ):
                            for _ppo_ep in range(1, int(grpo_cfg.ppo_epochs)):
                                optimizer.zero_grad(set_to_none=True)
                                ep_loss, ep_stats = tgr.compute_ppo_epoch_loss(
                                    model, ppo_cache, grpo_cfg, amp_dtype=amp_dtype
                                )
                                scaled_ep = ep_loss * float(cfg.rlvr_loss_scale)
                                if torch.isfinite(scaled_ep) and scaled_ep.requires_grad:
                                    scaled_ep.backward()
                                    ep_gnorm = float(
                                        torch.nn.utils.clip_grad_norm_(
                                            model.parameters(), cfg.rlvr_grad_clip
                                        )
                                    )
                                    if math.isfinite(ep_gnorm):
                                        optimizer.step()
                                        step_rec["rlvr_ppo_epochs_run"] = _ppo_ep + 1
                                        step_rec["rlvr_clip_frac"] = round(
                                            float(ep_stats.get("clip_frac", 0.0)), 4
                                        )
                                    else:
                                        optimizer.zero_grad(set_to_none=True)
                                        break
                        ema.update(model)
                        n_rlvr_steps += 1
                        step_rec["ran_rlvr"] = True
                        step_rec["rlvr_loss"] = round(float(rlvr_loss.detach().item()), 5)
                        step_rec["rlvr_gnorm"] = round(rlvr_gnorm, 4)
                        if isinstance(rlvr_metrics, dict):
                            step_rec["rlvr_metrics"] = _sanitize_metrics_for_history(rlvr_metrics)
                    else:
                        optimizer.zero_grad(set_to_none=True)
                        step_rec["rlvr_skipped"] = "nonfinite_grad"
                elif torch.isfinite(scaled_rlvr_loss):
                    optimizer.zero_grad(set_to_none=True)
                    step_rec["rlvr_skipped"] = "zero_var_or_no_grad"
                    if isinstance(rlvr_metrics, dict):
                        step_rec["rlvr_metrics"] = _sanitize_metrics_for_history(rlvr_metrics)
                else:
                    optimizer.zero_grad(set_to_none=True)
                    step_rec["rlvr_skipped"] = "nonfinite_loss"
            finally:
                if isinstance(ppo_cache, dict):
                    ppo_cache.clear()
                del ppo_cache

        # 4. Periodic frozen-ref refresh from EMA so KL anchor tracks improving SFT policy
        if sched.should_sync_ref_from_ema(step):
            ema.copy_to(ref_model)
            ref_model.eval()
            n_ref_syncs += 1
            step_rec["ref_synced"] = True

        history.append(step_rec)

        if cfg.log_every > 0 and (step % cfg.log_every == 0 or step == cfg.max_steps):
            rlvr_str = (
                f" rlvr_loss={step_rec.get('rlvr_loss')} rlvr_gnorm={step_rec.get('rlvr_gnorm')}"
                if step_rec.get("ran_rlvr")
                else ""
            )
            print(
                f"[joint step {step}/{cfg.max_steps}] lr_mult={step_rec['lr_mult']:.4f} "
                f"sft_loss={step_rec['sft_loss']:.4f} sft_gnorm={step_rec['sft_gnorm']:.3f}{rlvr_str}",
                flush=True,
            )

        # 5. Atomic milestone, final, and time-based rolling checkpoint saves
        now_t = time.time()
        time_due = (save_every_minutes > 0.0) and ((now_t - last_save_t) >= (save_every_minutes * 60.0))
        if out_dir is not None and (step in cfg.milestones or step == cfg.max_steps or time_due):
            latest_payload, ema_payload = _build_ckpt_payloads(step)
            latest_path = out_dir / "uni_omr_v2_joint_latest.pt"
            if step in cfg.milestones:
                mile_path = out_dir / f"step_{step:06d}_ema.pt"
                _atomic_save_ckpt(mile_path, ema_payload)
            _atomic_save_ckpt(latest_path, latest_payload)
            last_save_t = now_t

        if (
            loop_device.type == "cuda"
            and empty_cache_threshold_bytes > 0
            and (step - last_empty_cache_step) >= 15
            and torch.cuda.memory_reserved(loop_device) > empty_cache_threshold_bytes
        ):
            torch.cuda.empty_cache()
            last_empty_cache_step = step

    return {
        "max_steps": cfg.max_steps,
        "start_step": int(start_step),
        "n_sft_steps": n_sft_steps,
        "n_rlvr_steps": n_rlvr_steps,
        "n_ref_syncs": n_ref_syncs,
        "ema_updates": ema.updates,
        "elapsed_s": round(time.time() - t0, 3),
        "history": history,
    }


def _reconstruct_v2_config(
    ckpt_path: Optional[Path],
    preset: str = "iter16_pro200m",
) -> UniOMRv2Config:
    """Reconstruct `UniOMRv2Config` from checkpoint metadata when present, else preset."""
    if ckpt_path is not None and ckpt_path.is_file():
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            raw_cfg = ckpt.get("cfg") or ckpt.get("model_cfg") or ckpt.get("config")
            if isinstance(raw_cfg, dict):
                valid = set(UniOMRv2Config.__dataclass_fields__.keys())
                filtered = {k: v for k, v in raw_cfg.items() if k in valid}
                for tk in ("backbone_channels", "backbone_blocks"):
                    if tk in filtered and isinstance(filtered[tk], list):
                        filtered[tk] = tuple(filtered[tk])
                if filtered:
                    return UniOMRv2Config(**filtered)
    if preset == "tiny":
        return tuv.uni_omr_v2_tiny(vocab_size=bf.FULL_VOCAB_SIZE)
    return tuv.build_v2_config(preset, vocab_size=bf.FULL_VOCAB_SIZE)


def build_joint_sft_loss_fn(
    cfg: JointSftRlvrConfig,
    *,
    device: torch.device,
    use_bf16: bool = False,
) -> Callable[[nn.Module, nn.Module, Any], Tuple[torch.Tensor, Dict[str, Any]]]:
    """Build real `train_uni_v2.forward_and_loss_v2` SFT loss callable for `UniOMRv2Net`."""

    def _sft_loss_fn(model: nn.Module, ref_model: nn.Module, batch: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, Any]]:
        images = batch["images"].to(device, non_blocking=(device.type == "cuda"))
        if images.dtype == torch.uint8:
            images = images.float().div_(255.0)
        seq = batch["seq"].to(device, non_blocking=(device.type == "cuda"))
        layer_masks = batch.get("layer_masks")
        if isinstance(layer_masks, torch.Tensor):
            layer_masks = layer_masks.to(device, non_blocking=(device.type == "cuda"))
        text_byte_inputs = batch.get("text_byte_inputs")
        if isinstance(text_byte_inputs, torch.Tensor):
            text_byte_inputs = text_byte_inputs.to(device, non_blocking=(device.type == "cuda"))
        text_byte_targets = batch.get("text_byte_targets")
        if isinstance(text_byte_targets, torch.Tensor):
            text_byte_targets = text_byte_targets.to(device, non_blocking=(device.type == "cuda"))
        l3_packed = batch.get("l3_packed")
        if isinstance(l3_packed, dict):
            l3_packed = {
                k: v.to(device, non_blocking=(device.type == "cuda")) if isinstance(v, torch.Tensor) else v
                for k, v in l3_packed.items()
            }
        sys_y_target = batch.get("sys_y_target")
        if isinstance(sys_y_target, torch.Tensor):
            sys_y_target = sys_y_target.to(device, non_blocking=(device.type == "cuda"))
        sys_y_mask = batch.get("sys_y_mask")
        if isinstance(sys_y_mask, torch.Tensor):
            sys_y_mask = sys_y_mask.to(device, non_blocking=(device.type == "cuda"))
        staff_seg_target = batch.get("staff_seg_target")
        if isinstance(staff_seg_target, torch.Tensor):
            staff_seg_target = staff_seg_target.to(device, non_blocking=(device.type == "cuda"))

        losses, _aux = tuv.forward_and_loss_v2(
            model,
            images,
            seq,
            domains=batch.get("domains"),
            kind="fullpage",
            saliency_loss_weight=float(cfg.saliency_loss_weight),
            sys_y_loss_weight=float(cfg.sys_y_loss_weight),
            sys_count_loss_weight=float(cfg.sys_count_loss_weight),
            state_token_loss_weight=float(cfg.state_token_loss_weight),
            expr_token_loss_weight=float(cfg.expr_token_loss_weight),
            struct_token_loss_weight=float(cfg.struct_token_loss_weight),
            text_aux_loss_weight=float(cfg.text_aux_loss_weight),
            layer_masks=layer_masks,
            text_byte_inputs=text_byte_inputs,
            text_byte_targets=text_byte_targets,
            l3_packed=l3_packed,
            sys_y_target=sys_y_target,
            sys_y_mask=sys_y_mask,
            use_sys_y_aux=bool(getattr(getattr(model, "cfg", None), "use_sys_y_aux", False)),
            staff_seg_target=staff_seg_target,
            pseudo_struct_rkl_weight=float(cfg.pseudo_struct_rkl_weight),
            pseudo_ref_model=ref_model,
            use_bf16=bool(use_bf16),
            device=device,
        )
        total_loss = losses["loss"]
        metrics = {
            k: round(float(v.detach().item()), 5)
            for k, v in losses.items()
            if isinstance(v, torch.Tensor) and v.numel() == 1
        }
        return total_loss, metrics

    return _sft_loss_fn


def build_joint_rlvr_loss_fn(
    grpo_cfg: tgr.GRPOTrainerConfig,
    *,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
) -> Callable[[nn.Module, nn.Module, Any], Tuple[torch.Tensor, Dict[str, Any]]]:
    """Build real `train_grpo_rlvr.grpo_rlvr_step` callable for `UniOMRv2Net`."""
    need_cache = int(grpo_cfg.ppo_epochs) > 1

    def _rlvr_loss_fn(model: nn.Module, ref_model: nn.Module, batch: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, Any]]:
        images = batch["images"].to(device, non_blocking=(device.type == "cuda"))
        loss, raw_metrics = tgr.grpo_rlvr_step(
            model,
            ref_model,
            images,
            batch["ref_tokens"],
            cfg=grpo_cfg,
            amp_dtype=amp_dtype,
            layer_masks=batch.get("layer_masks"),
            is_unlabeled_batch=batch.get("is_unlabeled"),
            expected_sys_counts=batch.get("expected_sys_counts"),
            expected_staves_batch=batch.get("expected_staves"),
            return_cache=need_cache,
        )
        # Strip multi-element tensors (`rewards`, `advantages`, `eff_advantages`) and convert
        # 1-element tensors to plain Python floats to prevent live CUDA VRAM leaks in history.
        clean_metrics = _sanitize_metrics_for_history(raw_metrics)
        if need_cache and isinstance(raw_metrics, dict) and "_ppo_cache" in raw_metrics:
            clean_metrics["_ppo_cache"] = raw_metrics["_ppo_cache"]
        return loss, clean_metrics

    return _rlvr_loss_fn


def make_sft_batch_iterator(
    rows: Sequence[Tuple[Any, ...]],
    *,
    batch_size: int = 2,
    fullpage_max_dim: int = 1024,
    max_seq_len: int = 3584,
    stratified_preset: str = "v12_iter28",
    num_workers: int = 0,
    augment: bool = True,
    bekern_full: bool = True,
    seed: int = 20261206,
) -> Iterable[Dict[str, Any]]:
    """Infinite SFT `DataLoader` iterator over `UniFullPageDataset`."""
    ds = tuv.UniFullPageDataset(
        rows,
        fullpage_max_dim=int(fullpage_max_dim),
        max_seq_len=int(max_seq_len),
        augment=bool(augment),
        bekern_full=bool(bekern_full),
    )
    use_strat = len(rows) >= 16 and bool(stratified_preset)
    sampler = (
        tuv._StratifiedEpochSampler(
            tuv.ArchivalStratifiedFullPageSampler(rows, preset=stratified_preset, max_image_repeats=7),
            seed=int(seed),
        )
        if use_strat
        else None
    )
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=max(1, int(batch_size)),
        shuffle=(sampler is None),
        sampler=sampler,
        generator=gen if sampler is None else None,
        num_workers=max(0, int(num_workers)),
        collate_fn=tuv.collate_uni_batch,
        drop_last=False,
    )
    while True:
        for batch in loader:
            yield batch


def make_rlvr_batch_iterator(
    labeled_rows: Sequence[Tuple[Any, ...]],
    unlabeled_rows: Optional[Sequence[tgr.UnlabeledHWRow]] = None,
    *,
    batch_size: int = 2,
    unlabeled_frac: float = 0.0,
    nc_frac: float = 0.10,
    max_width: int = 1024,
    max_height: int = 1536,
    seed: int = 20261206,
    use_curriculum: bool = True,
) -> Iterable[Dict[str, Any]]:
    """Infinite RLVR-Next batch iterator mixing labeled + unlabeled pure-HW + neg_control."""
    rng = random.Random(int(seed) + 17)
    eff_unlab_frac = float(unlabeled_frac) if (unlabeled_rows and len(unlabeled_rows) > 0) else 0.0
    nc_rows = [r for r in labeled_rows if tgr.classify_curriculum_row(r)[0] == "nc"]
    non_nc_rows = [r for r in labeled_rows if tgr.classify_curriculum_row(r)[0] != "nc"]
    if float(nc_frac) >= 0.05 and not nc_rows:
        raise ValueError(
            f"make_rlvr_batch_iterator: nc_frac={float(nc_frac):.3f} >= 0.05 requires >= 1 neg_control row "
            f"in labeled_rows to protect 24/24 NC PASS (found 0 neg_control rows out of {len(labeled_rows)})."
        )
    eff_nc_frac = float(max(0.0, min(1.0, nc_frac))) if nc_rows else 0.0
    sampler_pool = non_nc_rows if (eff_nc_frac > 0.0 and non_nc_rows) else labeled_rows
    sampler = tgr.CurriculumSampler(sampler_pool) if (use_curriculum and len(sampler_pool) >= 8) else None

    while True:
        if eff_nc_frac > 0.0 and nc_rows:
            items: List[Dict[str, Any]] = []
            for _ in range(max(1, int(batch_size))):
                u = rng.random()
                if u < eff_nc_frac:
                    row = rng.choice(nc_rows)
                    items.append(
                        {
                            "is_unlabeled": False,
                            "image_path": row[0],
                            "bucket": "neg_control",
                            "bekern_paths": row[1],
                            "layer_mask": tgr._row_layer_mask(row),
                            "expected_sys_count": None,
                            "expected_staves": None,
                        }
                    )
                elif u < eff_nc_frac + eff_unlab_frac and unlabeled_rows:
                    urow = rng.choice(unlabeled_rows)
                    items.append(
                        {
                            "is_unlabeled": True,
                            "image_path": urow.image_path,
                            "bucket": "hw",
                            "bekern_paths": None,
                            "layer_mask": None,
                            "expected_sys_count": urow.expected_sys_count,
                            "expected_staves": urow.expected_staves,
                        }
                    )
                else:
                    if sampler is not None:
                        row, bkt = sampler.sample(rng)
                    else:
                        row = rng.choice(sampler_pool)
                        bkt = tgr.classify_curriculum_row(row)[0]
                    items.append(
                        {
                            "is_unlabeled": False,
                            "image_path": row[0],
                            "bucket": bkt,
                            "bekern_paths": row[1],
                            "layer_mask": tgr._row_layer_mask(row),
                            "expected_sys_count": None,
                            "expected_staves": None,
                        }
                    )
        else:
            items = tgr.sample_mixed_batch_items(
                max(1, int(batch_size)),
                labeled_rows,
                rng,
                sampler=sampler,
                unlabeled_rows=unlabeled_rows if eff_unlab_frac > 0.0 else None,
                unlabeled_frac=eff_unlab_frac,
            )
        imgs: List[torch.Tensor] = []
        ref_tokens: List[Optional[List[str]]] = []
        layer_masks: List[Optional[int]] = []
        is_unlabeled: List[bool] = []
        expected_sys_counts: List[Optional[float]] = []
        expected_staves: List[Optional[int]] = []

        for it in items:
            img_t = tgr.load_page_tensor(
                Path(it["image_path"]),
                max_width=int(max_width),
                max_height=int(max_height),
            )
            imgs.append(img_t)
            if it.get("is_unlabeled", False):
                ref_tokens.append(None)
                layer_masks.append(None)
                is_unlabeled.append(True)
                expected_sys_counts.append(it.get("expected_sys_count"))
                expected_staves.append(it.get("expected_staves"))
            else:
                bks = it.get("bekern_paths") or []
                ref_tokens.append(tgr.load_ref_tokens_from_files(bks) if bks else [])
                layer_masks.append(it.get("layer_mask"))
                is_unlabeled.append(False)
                expected_sys_counts.append(None)
                expected_staves.append(None)

        yield {
            "images": tgr.pad_image_batch(imgs),
            "ref_tokens": ref_tokens,
            "layer_masks": layer_masks,
            "is_unlabeled": is_unlabeled,
            "expected_sys_counts": expected_sys_counts,
            "expected_staves": expected_staves,
        }


def execute_joint_training(
    args: argparse.Namespace,
    cfg: JointSftRlvrConfig,
    grpo_cfg: tgr.GRPOTrainerConfig,
) -> Dict[str, Any]:
    """Run full end-to-end Unified Joint SFT + RLVR training on `UniOMRv2Net`."""
    if not args.sft_manifest:
        raise ValueError("--sft-manifest is required when executing joint training.")
    if not Path(args.sft_manifest).is_file():
        raise FileNotFoundError(f"--sft-manifest not found: {args.sft_manifest}")

    no_cudnn = bool(getattr(args, "no_cudnn", False)) or (sys.platform == "win32")
    if no_cudnn:
        torch.backends.cudnn.enabled = False

    torch.manual_seed(int(cfg.seed))
    random.seed(int(cfg.seed))

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and hasattr(tuv, "_configure_cuda_sdp_backends"):
        tuv._configure_cuda_sdp_backends(device, no_cudnn=no_cudnn)
    use_bf16 = bool(args.bf16) and (device.type == "cuda")
    amp_dtype = torch.bfloat16 if use_bf16 else None

    ckpt_src = args.resume_from if (args.resume_from and Path(args.resume_from).is_file()) else args.init_from
    model_cfg = _reconstruct_v2_config(ckpt_src, preset=str(args.preset))
    model_cfg.tok_dropout = float(cfg.tok_dropout)
    model = UniOMRv2Net(model_cfg).to(device)

    start_step = 0
    initial_ema: Optional[UnifiedEMAShadow] = None
    initial_counts: Dict[str, int] = {}
    resume_opt_state: Optional[Dict[str, Any]] = None
    resume_rng_state: Optional[Dict[str, Any]] = None
    resume_ref_sd: Optional[Dict[str, torch.Tensor]] = None

    if args.resume_from is not None:
        rpath = Path(args.resume_from)
        if not rpath.is_file():
            raise FileNotFoundError(f"--resume-from checkpoint not found: {rpath}")
        rckpt = torch.load(str(rpath), map_location="cpu", weights_only=False)
        sd = rckpt.get("model_state_dict") or rckpt.get("model") or rckpt.get("state_dict")
        if sd is None:
            raise ValueError(f"--resume-from checkpoint missing model_state_dict: {rpath}")
        model.load_state_dict(sd, strict=True)
        start_step = int(rckpt.get("step", 0))
        resume_opt_state = rckpt.get("optimizer_state_dict") or rckpt.get("optimizer")
        resume_rng_state = rckpt.get("rng_state")
        raw_ref_sd = rckpt.get("ref_state_dict")
        if isinstance(raw_ref_sd, dict):
            resume_ref_sd = raw_ref_sd
        initial_ema = UnifiedEMAShadow(model, decay=cfg.ema_decay)
        ema_sd = rckpt.get("ema_state_dict")
        if isinstance(ema_sd, dict):
            for k, v in ema_sd.items():
                if k in initial_ema.shadow:
                    initial_ema.shadow[k].copy_(v.detach().float().cpu())
        initial_ema.updates = int(rckpt.get("ema_updates", start_step))
        initial_counts = {
            "n_sft_steps": int(rckpt.get("n_sft_steps", 0)),
            "n_rlvr_steps": int(rckpt.get("n_rlvr_steps", 0)),
            "n_ref_syncs": int(rckpt.get("n_ref_syncs", 0)),
        }
        del rckpt, sd, ema_sd
        print(f"[joint-resume] Loaded {rpath} (start_step={start_step}, ema_updates={initial_ema.updates})", flush=True)
    elif args.init_from is not None:
        load_info = tuv.load_v2_checkpoint(model, Path(args.init_from), encoder_only=False)
        print(f"[joint-init] Loaded {args.init_from}: {load_info}", flush=True)

    # Validate resume KL anchor before building frozen reference model
    tgr.validate_resume_kl_anchor(
        str(args.resume_from) if getattr(args, "resume_from", None) is not None else None,
        str(args.init_from) if getattr(args, "init_from", None) is not None else None,
        str(args.ref_ckpt) if getattr(args, "ref_ckpt", None) is not None else None,
        allow_resume_as_ref=bool(getattr(args, "allow_resume_as_ref", False)),
    )

    # Frozen reference model for KL anchor + pseudo_struct_rkl (built & loaded on CPU,
    # unused aux/MTP heads stripped, then moved directly to device/bf16).
    ref_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else None
    ref_ckpt_arg = getattr(args, "ref_ckpt", None)
    explicit_ref_ckpt = ref_ckpt_arg is not None and Path(ref_ckpt_arg).is_file()
    if explicit_ref_ckpt:
        ref_model = tgr.load_frozen_reference_from_ckpt(
            model_cfg, Path(ref_ckpt_arg), device=device, dtype=ref_dtype
        )
    elif resume_ref_sd is not None:
        with torch.random.fork_rng(devices=[]):
            ref_model = UniOMRv2Net(model_cfg)
        tgr._strip_ref_unused_heads(ref_model, keep_sys_count_head=True)
        expected_keys = set(ref_model.state_dict().keys())
        filtered_ref_sd = {k: v for k, v in resume_ref_sd.items() if k in expected_keys}
        ref_model.load_state_dict(filtered_ref_sd, strict=True)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        if ref_dtype is not None:
            ref_model = ref_model.to(device=device, dtype=ref_dtype)
        else:
            ref_model = ref_model.to(device=device)
        del resume_ref_sd, filtered_ref_sd
    elif args.resume_from is not None and args.init_from is not None and Path(args.init_from).is_file():
        ref_model = tgr.load_frozen_reference_from_ckpt(
            model_cfg, Path(args.init_from), device=device, dtype=ref_dtype
        )
        # Fallback for legacy checkpoints that synced EMA->ref without persisting ref_state_dict
        if initial_ema is not None and int(initial_counts.get("n_ref_syncs", 0)) > 0:
            initial_ema.copy_to(ref_model)
            ref_model.eval()
    else:
        ref_model = tgr.make_frozen_reference(model, dtype=ref_dtype)
        # Fallback for legacy checkpoints that synced EMA->ref without persisting ref_state_dict
        if initial_ema is not None and int(initial_counts.get("n_ref_syncs", 0)) > 0:
            initial_ema.copy_to(ref_model)
            ref_model.eval()

    param_groups = tgr.build_adamw_param_groups(model, weight_decay=0.01)
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=float(cfg.lr),
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )
    if resume_opt_state is not None:
        optimizer.load_state_dict(resume_opt_state)
        for pg in optimizer.param_groups:
            pg["lr"] = float(cfg.lr)
        del resume_opt_state

    sft_bekern_full = bool(model_cfg.bekern_full) or bf.is_bekern_full_vocab_size(
        int(model_cfg.vocab_size)
    )
    sft_rows = tuv.load_fullpage_manifest_rows(
        Path(args.sft_manifest),
        require_bekern_full_gt=sft_bekern_full,
        fail_fast=sft_bekern_full,
    )
    if not sft_rows:
        raise RuntimeError(f"No valid SFT rows in {args.sft_manifest}")
    if hasattr(tuv, "_check_startup_eval_leakage"):
        tuv._check_startup_eval_leakage(sft_rows)

    unlabeled_rows: List[tgr.UnlabeledHWRow] = []
    if args.unlabeled_manifest is not None:
        unlab_path = Path(args.unlabeled_manifest)
        if not unlab_path.exists():
            raise FileNotFoundError(f"--unlabeled-manifest not found: {unlab_path}")
        unlabeled_rows = tgr.load_unlabeled_hw_manifest_rows(unlab_path)
        if unlabeled_rows and hasattr(tuv, "_check_startup_eval_leakage"):
            tuv._check_startup_eval_leakage([(r.image_path,) for r in unlabeled_rows])
        print(f"[joint-data] Loaded {len(unlabeled_rows)} unlabeled HW rows from {args.unlabeled_manifest}", flush=True)

    iter_seed = int(cfg.seed) + int(start_step)
    sft_iter = make_sft_batch_iterator(
        sft_rows,
        batch_size=int(args.batch_size),
        fullpage_max_dim=int(args.max_width),
        max_seq_len=int(cfg.rlvr_max_gen_len),
        stratified_preset=str(cfg.stratified_preset),
        num_workers=int(args.num_workers),
        augment=not bool(args.no_augment),
        bekern_full=sft_bekern_full,
        seed=iter_seed,
    )
    rlvr_iter = make_rlvr_batch_iterator(
        sft_rows,
        unlabeled_rows,
        batch_size=int(args.rlvr_batch_size),
        unlabeled_frac=float(cfg.rlvr_unlabeled_frac) if unlabeled_rows else 0.0,
        nc_frac=float(cfg.rlvr_nc_frac),
        max_width=int(args.max_width),
        max_height=int(args.max_height),
        seed=iter_seed,
    )
    sft_loss_fn = build_joint_sft_loss_fn(cfg, device=device, use_bf16=use_bf16)
    rlvr_loss_fn = build_joint_rlvr_loss_fn(grpo_cfg, device=device, amp_dtype=amp_dtype)

    if resume_rng_state is not None:
        tgr._restore_rng_state(resume_rng_state)
        del resume_rng_state

    return run_joint_training_loop(
        model,
        ref_model,
        optimizer,
        sft_iter,
        rlvr_iter,
        sft_loss_fn=sft_loss_fn,
        rlvr_loss_fn=rlvr_loss_fn,
        cfg=cfg,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        start_step=start_step,
        save_every_minutes=float(args.save_every_minutes),
        initial_ema=initial_ema,
        initial_counts=initial_counts,
        model_cfg_dict=asdict(model_cfg),
        model_cfg=model_cfg,
        base_lrs=[float(cfg.lr)] * len(optimizer.param_groups),
        grpo_cfg=grpo_cfg,
        amp_dtype=amp_dtype,
    )


def _parse_milestones(raw: str) -> Tuple[int, ...]:
    out: List[int] = []
    for tok in str(raw or "").split(","):
        s = tok.strip()
        if s:
            out.append(int(s))
    return tuple(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="iter27+ Unified Joint SFT + RLVR Trainer")
    ap.add_argument("--init-from", type=Path, default=None)
    ap.add_argument("--resume-from", type=Path, default=None)
    ap.add_argument("--ref-ckpt", type=Path, default=None)
    ap.add_argument("--allow-resume-as-ref", action="store_true")
    ap.add_argument("--sft-manifest", type=Path, default=None)
    ap.add_argument("--unlabeled-manifest", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path(r"D:\tmp\iter27_joint_sft_rlvr"))
    ap.add_argument("--preset", type=str, default="iter16_pro200m")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--no-cudnn", action="store_true", help="Disable cuDNN (auto-enabled on Windows for variable-size batches)")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--rlvr-batch-size", type=int, default=2)
    ap.add_argument("--max-width", type=int, default=1024)
    ap.add_argument("--max-height", type=int, default=1536)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument(
        "--stratified-preset",
        type=str,
        default="v12_iter28",
        choices=[
            "v1", "v2", "v3", "v4_hw70", "v5_iter16_24k", "v5_iter16b_24k",
            "v6_hw85", "v7_hw85_full", "v8_iter20_pure", "v9_iter23",
            "v10_iter24", "v11_iter26", "v12_iter28",
        ],
        help="Stratified full-page sampler preset passed to ArchivalStratifiedFullPageSampler (default: v12_iter28)",
    )
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--milestones", type=str, default="2000,4000,6000")
    ap.add_argument("--save-every-minutes", type=float, default=5.0)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--rlvr-every", type=int, default=10)
    ap.add_argument("--rlvr-warmup-steps", type=int, default=300)
    ap.add_argument("--rlvr-group-size", type=int, default=4)
    ap.add_argument("--rlvr-max-gen-len", type=int, default=3584)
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
    ap.add_argument("--execute", action="store_true", help="Execute full end-to-end Joint SFT + RLVR training")
    ap.add_argument("--dry-run", "--dry-run-config", dest="dry_run", action="store_true", help="Validate Joint SFT+RLVR config & RLVR-Next wiring only")
    args = ap.parse_args(argv)

    cfg = JointSftRlvrConfig(
        max_steps=args.max_steps,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        ema_decay=args.ema_decay,
        stratified_preset=args.stratified_preset,
        struct_token_loss_weight=args.struct_token_loss_weight,
        state_token_loss_weight=args.state_token_loss_weight,
        sys_y_loss_weight=args.sys_y_loss_weight,
        rlvr_every=args.rlvr_every,
        rlvr_warmup_steps=args.rlvr_warmup_steps,
        rlvr_group_size=args.rlvr_group_size,
        rlvr_max_gen_len=args.rlvr_max_gen_len,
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
        milestones=_parse_milestones(args.milestones),
        log_every=args.log_every,
        seed=args.seed,
    )
    cfg.validate()
    grpo_cfg = build_rlvr_next_grpo_cfg(cfg)
    sched = JointSftRlvrScheduler(cfg)
    n_rlvr_planned = sum(1 for s in range(1, cfg.max_steps + 1) if sched.should_run_rlvr(s))

    summary = {
        "dry_run": bool(args.dry_run),
        "execute": bool(args.execute or (args.sft_manifest is not None and not args.dry_run)),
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
            "extra_struct_weight": grpo_cfg.extra_struct_weight,
        },
    }
    print(json.dumps(summary, indent=2))
    if args.dry_run or not (args.execute or args.sft_manifest is not None):
        return 0

    res = execute_joint_training(args, cfg, grpo_cfg)
    print(
        f"[joint-sft-rlvr] COMPLETE: sft_steps={res['n_sft_steps']} rlvr_steps={res['n_rlvr_steps']} "
        f"ref_syncs={res['n_ref_syncs']} ema_updates={res['ema_updates']} elapsed_s={res['elapsed_s']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

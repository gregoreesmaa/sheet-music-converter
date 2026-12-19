"""UniOMR v2 — Iter-11 Training & Hybrid v1 -> v2 Distillation Harness.

Trains ``UniOMRv2Net`` (Anisotropic FPN + Hybrid Axial/Merger/2D-RoPE Encoder +
DeepStack GQA MTP-4 Decoder) with:

  1. Model Presets & Warm-Start:
     - ``--preset small_45m|edge85m|tiny``
     - ``--init-from`` (resume full v2 checkpoint)
     - ``--init-encoder-from`` (load encoder weights from ``pretrain_ijepa_rism_v2.py``
       with ``strict=False``, logging missing/unexpected keys)
     - Automatic Axial-Only Selective Checkpointing (``--grad-checkpoint``) using
       ``uni_omr_v2.py``'s built-in thresholds (``axial`` always checkpointed,
       ``global``/``dec`` uncheckpointed at ``B=2``).

  2. Hybrid ``v1 -> v2`` Distillation (Scout 2 Blueprint):
     - Offline Top-K Teacher Logit Cache (``TopKTeacherCache``): ``fp16`` values +
       ``uint8`` token indices (``K=8``) in flat ``.npy`` memmap files
       (``--precompute-teacher-cache`` + ``--teacher-cache-dir``) for Phase-1
       Clean -> Noisy KD.
     - Online Frozen ``v1`` BF16 Teacher (``--teacher-ckpt``): Generalized JSD
       (``--kd-beta 0.5``, ``--kd-alpha 0.35``, ``--kd-temp 2.0``, cosine-annealed
       over last 25% of training) between ``v1`` teacher and ``v2`` student logits.

  3. Optimizer & WSD Schedule (Scout 5 Blueprint):
     - ``--optimizer muon|adamw``: routes 2D Transformer matrices to native
       ``torch.optim.Muon(adjust_lr_fn="match_rms_adamw", momentum=0.95,
       nesterov=True, ns_steps=5)`` and 4D convs/embeddings/norms/biases/aux heads
       to ``AdamW(fused=True on CUDA)`` (clean fallback to ``AdamW`` on CPU).
     - ``--lr-schedule wsd|cosine`` (``--warmup-steps``, ``--wsd-decay-frac``,
       ``--min-lr-ratio``).

  4. Full Loss Suite + QAT + EMA + Atomic Autosave:
     - Supervised CE + MTP-4 + Router saliency BCE + Layout Aux (``SysY``,
       ``SysCount``, ``StaffSeg``) + Sobel-HOG (``--stroke-hog-weight 0.15``) +
       optional KD JSD + CASS (``--cass-prob``).
     - ``QATInt4ControllerV2`` (``--qat-int4``, ``--qat-int4-last-frac 0.15``,
       ``--qat-int4-block-size 32``).
     - ``GPUEmaShadow`` (``--gpu-ema-decay 0.997``) + ``--save-every-minutes 20.0``
       atomic ``.tmp -> os.replace`` saving BOTH ``uni_omr_v2_latest.pt`` and
       ``uni_omr_v2_ema_latest.pt``.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import contextlib
import copy
from dataclasses import asdict
import functools
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
import zlib
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
try:
    import cv2 as _cv2
    _cv2.setNumThreads(0)
except Exception:
    pass
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt
from torch.utils.data import DataLoader, Dataset, Subset

# Ensure sibling imports resolve regardless of CWD.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_full  # noqa: E402
import data  # noqa: E402
from uni_omr import (  # noqa: E402
    BOS_ID,
    EOS_ID,
    PAD_ID,
    SYS_ID,
    SYS_TOKEN,
    UNI_ID_TO_TOKEN,
    VOCAB_SIZE,
    AsyncThreadPrefetcher,
    GPUEmaShadow,
    MultiScaleBatchSampler,
    RismStylePool,
    StratifiedFullPageSampler,
    StripDomainMixer,
    UniFullPageDataset,
    UniOMRConfig,
    _extract_work_key,
    dedup_offline_photo_pairs,
    UniOMRNet,
    UniStripDataset,
    _dl_worker_init_fn,
    _fast_image_is_landscape,
    _images_to_device_float,
    _infinite_loader,
    _lr_for_step,
    _make_synthetic_batch,
    _sample_weighted_fullpage_dim,
    _strip_group_key,
    _bekern_entry_starts_with_schema_full,
    build_aspect_len_buckets,
    classify_fullpage_bucket,
    collate_uni_batch,
    wsd_decay_bounds,
    compute_aug_curriculum_state,
    compute_epoch_repeat_stats,
    compute_token_f1,
    decode_uni,
    filter_require_bekern_full_pairs,
    discover_fullpage_pairs,
    filter_fullpage_pairs_by_systems,
    discover_strip_pairs,
    eval_dataset,
    levenshtein_distance,
    split_train_val,
    unpack_collated_batch,
)
from uni_omr_v2 import (  # noqa: E402
    QATInt4ControllerV2,
    StaticSelfKVCache,
    UniOMRv2Config,
    UniOMRv2Net,
    _get_expr_ce_mask_col,
    _slice_masked_cols_chunk,
    chunked_active_ce_from_logits,
    chunked_lm_head_active_ce,
    chunked_mtp_active_ce,
    compute_stroke_hog_loss,
    compute_sys_count_loss,
    restore_bekern_full_stage1_frozen_slices,
    set_bekern_full_stage,
    warm_start_from_v265_checkpoint,
    warm_start_patch_merger_2x2_to_1x2,
)
from rlvr_verifier import (  # noqa: E402
    compute_dense_prm_token_rewards,
    compute_grpo_advantages,
    score_bekern_rollout,
)
from online_hpo import (  # noqa: E402
    OnlineHPOController,
    apply_bucket_weights_to_sampler,
)
from stream_variance_telemetry import (  # noqa: E402
    StreamVarianceTelemetry,
)


def _model_vocab_list(cfg: UniOMRv2Config) -> List[str]:
    """Return the exact serialized vocab list for ``cfg`` (``FULL_VOCAB`` for bekern-full else ``data.VOCAB``)."""
    vsz = int(getattr(cfg, "vocab_size", VOCAB_SIZE))
    if bool(getattr(cfg, "bekern_full", False)) or bekern_full.is_bekern_full_vocab_size(vsz):
        return list(bekern_full.FULL_VOCAB[:vsz])
    return list(data.VOCAB)


# ---------------------------------------------------------------------------
# 1. Model Presets & Warm-Start Helpers
# ---------------------------------------------------------------------------

def uni_omr_v2_small_45m(**overrides: Any) -> UniOMRv2Config:
    """Return ``UniOMRv2Config`` for the ~43M ``small_45m`` preset."""
    return UniOMRv2Config.small_45m(**overrides)


def uni_omr_v2_edge85m(**overrides: Any) -> UniOMRv2Config:
    """Return ``UniOMRv2Config`` for the ~81M ``edge85m`` preset."""
    return UniOMRv2Config.edge85m(**overrides)


def uni_omr_v2_pro200m(**overrides: Any) -> UniOMRv2Config:
    """Return ``UniOMRv2Config`` for the ~195M ``pro200m`` (d=768) preset."""
    return UniOMRv2Config.pro200m(**overrides)


def uni_omr_v2_iter15_pro200m(**overrides: Any) -> UniOMRv2Config:
    """Return ``UniOMRv2Config`` for the Iter 15 flagship ``iter15_pro200m`` preset."""
    return UniOMRv2Config.iter15_pro200m(**overrides)


def uni_omr_v2_iter16_pro200m(**overrides: Any) -> UniOMRv2Config:
    """Return ``UniOMRv2Config`` for the Iter 16 bekern-full ``iter16_pro200m`` preset."""
    return UniOMRv2Config.iter16_pro200m(**overrides)


def uni_omr_v2_iter16_edge85m(**overrides: Any) -> UniOMRv2Config:
    """Return ``UniOMRv2Config`` for the Iter 16 WebGPU bekern-full ``iter16_edge85m`` preset."""
    return UniOMRv2Config.iter16_edge85m(**overrides)


def uni_omr_v2_tiny(**overrides: Any) -> UniOMRv2Config:
    """Return a tiny CPU-fast ``UniOMRv2Config`` for smoke tests & unit verification."""
    params: Dict[str, Any] = dict(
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
        backbone_expand=2.0,
        router_hidden=32,
        max_mem_tokens=256,
        mtp_k=4,
    )
    params.update(overrides)
    return UniOMRv2Config(**params)


def _infer_ckpt_vocab_size(
    ckpt_or_path: Optional[Union[str, Path, Mapping[str, Any]]],
) -> Optional[int]:
    """Inspect a checkpoint dict or file's ``vocab_size`` (e.g. 265, 746, 747) before model init."""
    if ckpt_or_path is None:
        return None
    if isinstance(ckpt_or_path, Mapping):
        ckpt: Any = ckpt_or_path
    else:
        p = Path(ckpt_or_path)
        if not p.is_file():
            return None
        try:
            ckpt = torch.load(str(p), map_location="cpu", weights_only=True)
        except Exception:
            try:
                ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
            except Exception:
                return None
    if not isinstance(ckpt, Mapping):
        return None
    raw_cfg = ckpt.get("cfg")
    if isinstance(raw_cfg, Mapping) and raw_cfg.get("vocab_size") is not None:
        return int(raw_cfg["vocab_size"])
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
    if isinstance(sd, Mapping):
        for k in ("tok_emb.weight", "lm_head.weight"):
            t = sd.get(k)
            if isinstance(t, torch.Tensor) and t.ndim == 2:
                return int(t.shape[0])
    raw_vocab = ckpt.get("vocab")
    if isinstance(raw_vocab, (list, tuple)) and len(raw_vocab) > 0:
        return int(len(raw_vocab))
    return None


def _build_cfg_from_args(
    args: argparse.Namespace,
    resume_ckpt: Optional[Mapping[str, Any]] = None,
) -> UniOMRv2Config:
    """Resolve ``UniOMRv2Config`` from parsed CLI ``args``.

    Auto-scales ``max_mem_tokens=6144`` (2x the ``/16`` default ``3072``) when
    ``--aniso-patch-merger`` (``PatchMerger1x2``) is enabled and ``--max-mem-tokens``
    was not explicitly overridden by the user.
    """
    _resume_has_bd3 = False
    if isinstance(resume_ckpt, Mapping):
        _rcfg_bd3 = resume_ckpt.get("cfg") or resume_ckpt.get("config")
        if isinstance(_rcfg_bd3, Mapping) and bool(_rcfg_bd3.get("use_bd3_repair_head", False)):
            _resume_has_bd3 = True
        else:
            _rsd_bd3 = resume_ckpt.get("model") or resume_ckpt.get("state_dict") or resume_ckpt
            if isinstance(_rsd_bd3, Mapping) and any(str(k).startswith("bd3_repair_head.") for k in _rsd_bd3):
                _resume_has_bd3 = True

    cfg_overrides: Dict[str, Any] = dict(
        grad_checkpoint=bool(args.grad_checkpoint),
        dropout=float(args.dropout),
        mixstyle_prob=float(args.mixstyle_prob),
        tok_dropout=float(args.tok_dropout),
        keep_ratio=float(args.keep_ratio),
        dynamic_routing=bool(args.dynamic_routing),
        adaptive_ink_target=bool(getattr(args, "adaptive_ink_target", True)),
        mtp_k=int(args.mtp_k),
        use_sys_y_aux=bool(args.use_sys_y_aux and float(args.sys_y_loss_weight) > 0.0),
        use_sys_count_aux=bool(args.use_sys_count_aux and float(args.sys_count_loss_weight) > 0.0),
        use_staff_seg_aux=bool(args.use_staff_seg_aux and float(args.staff_seg_loss_weight) > 0.0),
        use_stroke_hog_head=bool(args.stroke_hog_weight > 0.0),
        use_bd3_repair_head=bool(float(getattr(args, "bd3_repair_weight", 0.0)) > 0.0 or _resume_has_bd3),
    )
    if args.max_mem_tokens is not None:
        cfg_overrides["max_mem_tokens"] = int(args.max_mem_tokens)
    _rcfg_resume = (resume_ckpt.get("cfg") or resume_ckpt.get("config")) if isinstance(resume_ckpt, Mapping) else None
    if getattr(args, "max_dec_len", None) is not None:
        cfg_overrides["max_dec_len"] = int(args.max_dec_len)
    elif isinstance(_rcfg_resume, Mapping) and _rcfg_resume.get("max_dec_len") is not None:
        cfg_overrides["max_dec_len"] = int(_rcfg_resume["max_dec_len"])
    if getattr(args, "dec_rope_base", None) is not None:
        cfg_overrides["dec_rope_base"] = float(args.dec_rope_base)
    elif isinstance(_rcfg_resume, Mapping) and _rcfg_resume.get("dec_rope_base") is not None:
        cfg_overrides["dec_rope_base"] = float(_rcfg_resume["dec_rope_base"])
    if getattr(args, "n_axial_layers", None) is not None:
        cfg_overrides["n_axial_layers"] = int(args.n_axial_layers)
    if getattr(args, "n_global_layers", None) is not None:
        cfg_overrides["n_global_layers"] = int(args.n_global_layers)
    if getattr(args, "vrfm_band_alpha", None) is not None:
        cfg_overrides["vrfm_band_alpha"] = float(args.vrfm_band_alpha)
    if getattr(args, "n_register_tokens", None) is not None:
        cfg_overrides["n_register_tokens"] = int(args.n_register_tokens)
    if getattr(args, "rope_jitter", None) is not None:
        cfg_overrides["rope_jitter"] = float(args.rope_jitter)
    preset_norm = str(getattr(args, "preset", "") or "").strip().lower()
    if bool(getattr(args, "aniso_patch_merger", False)):
        cfg_overrides["aniso_patch_merger"] = True
        if args.max_mem_tokens is None:
            cfg_overrides["max_mem_tokens"] = 4096 if preset_norm == "v3_rebalanced_140m" else 6144
    if preset_norm == "v3_rebalanced_140m" and args.max_mem_tokens is None:
        cfg_overrides["max_mem_tokens"] = 4096
    if getattr(args, "adaptive_k_train", None) is not None:
        cfg_overrides["adaptive_k_train"] = bool(args.adaptive_k_train)
    if getattr(args, "router_ink_max_weight", None) is not None:
        cfg_overrides["router_ink_max_weight"] = float(args.router_ink_max_weight)
    if getattr(args, "router_bg_percentile", None) is not None:
        cfg_overrides["router_bg_percentile"] = float(args.router_bg_percentile)
    if bool(getattr(args, "train_prose_head_only", False)) or bool(getattr(args, "cotrain_prose_head", False)):
        cfg_overrides["use_prose_layout_head"] = True
    if bool(getattr(args, "enable_staff_rectifier", False)):
        cfg_overrides["enable_staff_rectifier"] = True
        cfg_overrides["rectifier_max_disp"] = float(getattr(args, "rectifier_max_disp", 0.06))
        cfg_overrides["rectifier_smooth_weight"] = float(getattr(args, "rectifier_smooth_weight", 0.05))
    if bool(getattr(args, "enable_vprofile_struct_head", False)):
        cfg_overrides["enable_vprofile_struct_head"] = True
        cfg_overrides["vprofile_struct_loss_weight"] = float(getattr(args, "vprofile_struct_loss_weight", 0.20))
    if bool(getattr(args, "sys_staff_bar_head", False)):
        cfg_overrides["sys_staff_bar_head"] = True
    if bool(getattr(args, "vertical_conv_sys_count", False)):
        cfg_overrides["vertical_conv_sys_count"] = True
        cfg_overrides["use_sys_count_aux"] = True
    if bool(getattr(args, "soft_band_cross_attn", False)):
        cfg_overrides["soft_band_cross_attn"] = True
    if bool(getattr(args, "visual_gated_xattn", False)):
        cfg_overrides["visual_gated_xattn"] = True
    if getattr(args, "rope_coord_scale_y", None) is not None:
        cfg_overrides["rope_coord_scale_y"] = float(args.rope_coord_scale_y)
    if bool(getattr(args, "staff_geometry_field", False)):
        cfg_overrides["staff_geometry_field"] = True
    # EXP-DIFF-01..03: Live differentiable hyperparameters (all default False; preserve on --resume if saved in ckpt cfg)
    _rcfg_diff = (resume_ckpt.get("cfg") or resume_ckpt.get("config")) if isinstance(resume_ckpt, Mapping) else None
    for _diff_flag in (
        "learnable_task_weights",
        "learnable_coordkey_scale",
        "learnable_router_temp",
        "learnable_router_blend",
    ):
        _on_cli = bool(getattr(args, _diff_flag, False))
        _on_res = bool(isinstance(_rcfg_diff, Mapping) and _rcfg_diff.get(_diff_flag, False))
        if _on_cli or _on_res:
            cfg_overrides[_diff_flag] = True
    # Iter37 opt-in heads & bounded spatial bias (all default False; preserve on --resume)
    for _i37_cli, _i37_cfg in (
        ("use_upgear_head", "use_upgear_head"),
        ("use_system_ribbon_head", "use_system_ribbon_head"),
        ("use_vertical_spatial_layout_head", "use_vertical_spatial_layout_head"),
        ("query_spatial_bias", "use_query_spatial_bias"),
        ("use_tag_insert_editor", "use_tag_insert_editor"),
    ):
        _on_cli = bool(getattr(args, _i37_cli, False))
        _on_res = bool(isinstance(_rcfg_diff, Mapping) and _rcfg_diff.get(_i37_cfg, False))
        if _on_cli or _on_res:
            cfg_overrides[_i37_cfg] = True
    if float(getattr(args, "part_name_drop_prob", 0.0) or 0.0) > 0.0:
        cfg_overrides["part_name_drop_prob"] = float(args.part_name_drop_prob)
    # G11 GPU Model Visual Invariance (strictly opt-in; default 0.0 / False)
    if float(getattr(args, "g11_batch_fda_prob", 0.0) or 0.0) > 0.0:
        cfg_overrides["g11_batch_fda_prob"] = float(args.g11_batch_fda_prob)
    if float(getattr(args, "g11_local_band_mixstyle_prob", 0.0) or 0.0) > 0.0:
        cfg_overrides["g11_local_band_mixstyle_prob"] = float(args.g11_local_band_mixstyle_prob)
    if float(getattr(args, "g11_style_norm_drop_prob", 0.0) or 0.0) > 0.0:
        cfg_overrides["g11_style_norm_drop_prob"] = float(args.g11_style_norm_drop_prob)
    if float(getattr(args, "g11_online_polarity_prob", 0.0) or 0.0) > 0.0:
        cfg_overrides["g11_polarity_aug_prob"] = float(args.g11_online_polarity_prob)
    if float(getattr(args, "g11_enc_patch_drop_prob", 0.0) or 0.0) > 0.0:
        cfg_overrides["g11_enc_patch_drop_prob"] = float(args.g11_enc_patch_drop_prob)
    if float(getattr(args, "g11_style_adv_weight", 0.0) or 0.0) > 0.0:
        cfg_overrides["g11_enable_style_adv_head"] = True
    vision_backbone = str(getattr(args, "vision_backbone", "aniso_hybrid") or "aniso_hybrid").strip().lower()
    if vision_backbone != "aniso_hybrid":
        cfg_overrides["vision_backbone"] = vision_backbone
        cfg_overrides["siglip2_model_id"] = str(
            getattr(args, "siglip2_model_id", "google/siglip2-so400m-patch16-naflex")
        )
        cfg_overrides["siglip2_max_patches"] = int(getattr(args, "siglip2_max_patches", 1536))
        cfg_overrides["siglip2_pretrained"] = bool(getattr(args, "siglip2_pretrained", True))
        # When resuming from a saved SigLIP2 checkpoint, reload offline from its cached vision_config
        if isinstance(resume_ckpt, Mapping):
            _rcfg = resume_ckpt.get("cfg") or resume_ckpt.get("config")
            if isinstance(_rcfg, Mapping) and _rcfg.get("siglip2_vision_config") is not None:
                cfg_overrides["siglip2_vision_config"] = dict(_rcfg["siglip2_vision_config"])
                cfg_overrides["siglip2_pretrained"] = False
    resume_vsz = _infer_ckpt_vocab_size(
        resume_ckpt if resume_ckpt is not None else getattr(args, "resume", None)
    )
    use_bekern_full = bool(getattr(args, "bekern_full", False)) or (
        resume_vsz is not None and bekern_full.is_bekern_full_vocab_size(resume_vsz)
    )
    if use_bekern_full:
        eff_vsz = (
            int(resume_vsz)
            if (resume_vsz is not None and bekern_full.is_bekern_full_vocab_size(resume_vsz))
            else int(bekern_full.FULL_VOCAB_SIZE)
        )
        cfg_overrides.update(
            bekern_full=True,
            vocab_size=eff_vsz,
            pad_id=bekern_full.PAD_ID,
            bos_id=bekern_full.BOS_ID,
            eos_id=bekern_full.EOS_ID,
            sys_id=bekern_full.SYS_ID,
            music_vocab_end=bekern_full.MUSIC_VOCAB_END,
            use_text_aux_head=True,
            text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
            text_aux_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        )
    elif resume_vsz is not None and resume_vsz > 0:
        cfg_overrides["vocab_size"] = int(resume_vsz)
    return build_v2_config(args.preset, **cfg_overrides)


def build_v2_config(preset: str, **overrides: Any) -> UniOMRv2Config:
    """Build a ``UniOMRv2Config`` from ``small_45m``, ``edge85m``, ``pro200m``, ``iter15_pro200m``, ``iter16_pro200m``, ``iter16_edge85m``, or ``tiny``."""
    p = str(preset).strip().lower()
    if p == "small_45m":
        return uni_omr_v2_small_45m(**overrides)
    if p == "edge85m":
        return uni_omr_v2_edge85m(**overrides)
    if p == "pro200m":
        return uni_omr_v2_pro200m(**overrides)
    if p == "iter15_pro200m":
        return uni_omr_v2_iter15_pro200m(**overrides)
    if p == "iter16_pro200m":
        return uni_omr_v2_iter16_pro200m(**overrides)
    if p == "iter16_edge85m":
        return uni_omr_v2_iter16_edge85m(**overrides)
    if p == "v3_rebalanced_140m":
        return UniOMRv2Config.v3_rebalanced_140m(**overrides)
    if p == "tiny":
        return uni_omr_v2_tiny(**overrides)
    raise ValueError(
        f"Unknown preset={preset!r}; expected one of: small_45m, edge85m, pro200m, iter15_pro200m, iter16_pro200m, iter16_edge85m, v3_rebalanced_140m, tiny"
    )


def _extract_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        if "model" in ckpt and isinstance(ckpt["model"], dict):
            return ckpt["model"]
        if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            return ckpt["state_dict"]
    if isinstance(ckpt, dict):
        return ckpt
    raise ValueError(f"Unsupported checkpoint payload type: {type(ckpt)!r}")


_VOCAB_EXPAND_KEY_MARKERS: Tuple[str, ...] = (
    "tok_emb",
    "lm_head",
    "mtp_head",
    "mtp_heads",
)

DIFF_HPARAM_KEY_SUFFIXES: Tuple[str, ...] = (
    "task_log_vars",
    "coordkey_log_scale",
    "router_log_tau",
    "router_thresh_bias",
    "vrfm_band_alpha_logit",
    "ink_max_weight_logit",
)


def is_diff_hparam_key(key: str) -> bool:
    """Return True iff ``key`` is one of the EXP-DIFF-01..03 learnable scalar hparams."""
    leaf = str(key).rsplit(".", 1)[-1]
    return leaf in DIFF_HPARAM_KEY_SUFFIXES


def load_state_dict_strict_with_diff_hparam_tolerance(
    model: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
) -> Dict[str, List[str]]:
    """Load ``state_dict`` with ``strict=True`` on all backbone/decoder/head weights,
    tolerating missing keys ONLY for ``DIFF_HPARAM_KEY_SUFFIXES``
    (``task_log_vars``, ``coordkey_log_scale``, ``router_log_tau``, ``router_thresh_bias``).

    Validates key sets BEFORE mutating ``model`` so a failing load never partially
    overwrites weights. Raises ``RuntimeError`` on any missing non-diff-hparam key,
    any unexpected key, or any tensor shape mismatch.
    """
    model_sd = model.state_dict()
    sd_keys = set(state_dict.keys())
    model_keys = set(model_sd.keys())

    unexpected = sorted(sd_keys - model_keys)
    missing = sorted(model_keys - sd_keys)
    bad_missing = [k for k in missing if not is_diff_hparam_key(k)]
    missing_diff = [k for k in missing if is_diff_hparam_key(k)]

    if bad_missing or unexpected:
        parts: List[str] = []
        if bad_missing:
            parts.append(f"Missing non-diff-hparam key(s): {bad_missing[:8]}")
        if unexpected:
            parts.append(f"Unexpected key(s): {unexpected[:8]}")
        raise RuntimeError(f"Error(s) in loading state_dict for {type(model).__name__}: {'; '.join(parts)}")

    shape_mismatches = [
        f"{k}: ckpt={tuple(state_dict[k].shape)} vs model={tuple(model_sd[k].shape)}"
        for k in sorted(sd_keys & model_keys)
        if tuple(state_dict[k].shape) != tuple(model_sd[k].shape)
    ]
    if shape_mismatches:
        raise RuntimeError(
            f"Size mismatch(es) in loading state_dict for {type(model).__name__}: {shape_mismatches[:8]}"
        )

    if not missing_diff:
        model.load_state_dict(state_dict, strict=True)
    else:
        model.load_state_dict(state_dict, strict=False)
    return {"missing_diff_hparam_keys": missing_diff}


def _format_diff_hparams_log(model: nn.Module) -> str:
    """Format active EXP-DIFF-01..03 learnable hparams (exp(-s_i), ck_scale, r_tau/r_bias) for --log-every."""
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    parts: List[str] = []
    tw = getattr(raw, "task_weights", None)
    if tw is not None and hasattr(tw, "multipliers"):
        mults = tw.multipliers()
        core_keys = ("mtp", "router_sal", "sys_y", "sys_count", "mode_gate", "text_aux")
        shown = [f"{k}={mults[k]:.2f}" for k in core_keys if k in mults]
        if shown:
            parts.append("tw(" + ",".join(shown) + ")")
    dec_layers = getattr(raw, "dec_layers", None)
    if dec_layers is not None:
        ck_scales: List[float] = []
        for layer in dec_layers:
            ca = getattr(layer, "cross_attn", None)
            if ca is not None and getattr(ca, "coordkey_log_scale", None) is not None:
                ck_scales.append(float(ca.effective_coordkey_scale()))
        if ck_scales:
            mean_ck = sum(ck_scales) / len(ck_scales)
            parts.append(f"ck_scale={mean_ck:.2f}[{min(ck_scales):.2f}..{max(ck_scales):.2f}]")
    router = getattr(getattr(raw, "encoder", None), "router", None)
    if router is not None and getattr(router, "router_log_tau", None) is not None:
        parts.append(f"r_tau={router.effective_tau():.2f}/r_bias={router.effective_thresh_bias():+.2f}")
    if router is not None and getattr(router, "vrfm_band_alpha_logit", None) is not None:
        parts.append(f"r_vrfm={router.effective_vrfm_band_alpha():.2f}/r_imax={router.effective_ink_max_weight():.2f}")
    return (" | " + " ".join(parts)) if parts else ""


def _expand_vocab_tensor(
    old_t: torch.Tensor,
    new_t: torch.Tensor,
    old_v: int,
    new_v: int,
) -> torch.Tensor:
    """Append-only vocab expansion preserving ``0..old_v-5`` and remapping trailing 4 specials.

    UniOMR vocab layout is ``[base_tokens (0..V-5), PAD (V-4), BOS (V-3), EOS (V-2), SYS (V-1)]``.
    When expanding ``old_v -> new_v`` (e.g. ``237 -> 265`` for ``bekern+v2`` Phase A), regular
    token rows ``0..old_base-1`` are copied verbatim, trailing 4 special token rows
    ``old_base..old_v-1`` are remapped to ``new_base..new_v-1``, and newly appended token rows
    ``old_base..new_base-1`` keep ``new_t``'s fresh initialization.
    """
    if old_v < 4 or new_v <= old_v:
        raise ValueError(f"Invalid vocab expansion {old_v} -> {new_v}")
    old_base = old_v - 4
    new_base = new_v - 4
    out = new_t.clone()
    out[:old_base] = old_t[:old_base].to(dtype=out.dtype)
    out[new_base:new_v] = old_t[old_base:old_v].to(dtype=out.dtype)
    return out


def load_v2_checkpoint(
    model: UniOMRv2Net,
    ckpt_path: Path | str,
    encoder_only: bool = False,
    strict_diff_hparams: bool = False,
) -> Dict[str, Any]:
    """Load full v2 or I-JEPA encoder-only weights with ``strict=False`` and shape safety.

    When ``encoder_only=True``, only ``backbone.*`` and ``encoder.*`` keys from the
    checkpoint are loaded into ``model`` (compatible with ``pretrain_ijepa_rism_v2.py``).

    When ``encoder_only=False`` and the checkpoint has an append-only smaller vocabulary
    (e.g. Iter 13 ``vocab_size=237`` -> Iter 14 ``bekern+v2`` Phase A ``vocab_size=265``),
    vocab-axis weights (``tok_emb``, ``lm_head``, ``mtp_heads``) are expanded cleanly:
    regular tokens ``0..old_base-1`` are copied verbatim, the 4 trailing special tokens
    (``PAD/BOS/EOS/SYS``) are remapped to ``new_base..new_v-1``, and newly appended token
    rows keep their fresh initialization.
    """
    try:
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    except Exception:
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    raw_sd = _extract_state_dict(ck)
    model_sd = model.state_dict()

    new_v = int(getattr(model.cfg, "vocab_size", VOCAB_SIZE))
    old_v: Optional[int] = None
    ckpt_vocab: Optional[List[str]] = None
    if isinstance(ck, dict):
        raw_cfg = ck.get("cfg") or ck.get("config")
        if isinstance(raw_cfg, dict) and raw_cfg.get("vocab_size") is not None:
            old_v = int(raw_cfg["vocab_size"])
        if isinstance(ck.get("vocab"), list):
            ckpt_vocab = [str(t) for t in ck["vocab"]]
            if old_v is None:
                old_v = (
                    len(ckpt_vocab)
                    if bekern_full.is_bekern_full_vocab_size(len(ckpt_vocab))
                    else (len(ckpt_vocab) + 4)
                )
    if old_v is None and "tok_emb.weight" in raw_sd and raw_sd["tok_emb.weight"].ndim == 2:
        old_v = int(raw_sd["tok_emb.weight"].shape[0])

    # Iter 16+ bekern-full append-only warm-start:
    #   - legacy vocab_size=265 -> bekern-full (746 or 747)
    #   - append-only bekern-full expansion (e.g. iter19 746 -> iter20 747)
    # Preserves all existing token indices [:old_v] (including specials 261..264) in-place
    # and freshly initializes newly appended rows [old_v:new_v].
    if (
        (not encoder_only)
        and (old_v is not None)
        and (old_v == bekern_full.LEGACY_VOCAB_SIZE or bekern_full.is_bekern_full_vocab_size(old_v))
        and (bekern_full.is_bekern_full_vocab_size(new_v) or bool(getattr(model.cfg, "bekern_full", False)))
        and (new_v > old_v)
    ):
        info = warm_start_from_v265_checkpoint(model, ck)
        pm_proj = info.get("patch_merger_projected") or []
        print(
            f"[UniOMRv2 init-from bekern-full] warm-started {ckpt_path} "
            f"({old_v} -> {new_v}, loaded={info['loaded_count']}, "
            f"vocab_expanded={info['vocab_expanded']}, "
            f"register_expanded={info['register_expanded']}, "
            f"patch_merger_projected={pm_proj}, "
            f"missing={len(info['missing_keys'])}, "
            f"shape_skipped={len(info['shape_skipped'])})",
            flush=True,
        )
        return info

    # Guard: never fall through to legacy _expand_vocab_tensor (which shifts trailing 4 specials)
    # when loading into a bekern-full model from an unsupported mismatched vocab size!
    if (
        (not encoder_only)
        and bool(getattr(model.cfg, "bekern_full", False))
        and (old_v is not None)
        and (old_v != new_v)
        and not (
            (old_v == bekern_full.LEGACY_VOCAB_SIZE or bekern_full.is_bekern_full_vocab_size(old_v))
            and (new_v > old_v)
        )
    ):
        raise ValueError(
            f"Cannot load {ckpt_path} with vocab_size={old_v} into bekern-full model "
            f"(vocab_size={new_v}): only exact match ({new_v}) or append-only warm-start "
            f"from v{bekern_full.LEGACY_VOCAB_SIZE} or smaller bekern-full vocab "
            f"({sorted(bekern_full.COMPAT_FULL_VOCAB_SIZES)}) is supported."
        )

    can_vocab_expand = (
        (not encoder_only)
        and (old_v is not None)
        and (old_v >= 4)
        and (new_v > old_v)
    )
    if can_vocab_expand and ckpt_vocab is not None:
        if list(data.VOCAB[: len(ckpt_vocab)]) != ckpt_vocab:
            raise ValueError(
                f"Cannot vocab-expand {ckpt_path}: checkpoint vocab (len={len(ckpt_vocab)}) "
                f"is not an exact prefix of current data.VOCAB (len={len(data.VOCAB)})"
            )

    filtered_sd: Dict[str, torch.Tensor] = {}
    shape_skipped: List[str] = []
    vocab_expanded: List[str] = []
    patch_merger_projected: List[str] = []
    for k, v in raw_sd.items():
        if encoder_only and not (k.startswith("backbone.") or k.startswith("encoder.")):
            continue
        if k in model_sd and tuple(v.shape) != tuple(model_sd[k].shape):
            if (
                k.endswith("patch_merger.fc1.weight")
                and v.ndim == 2
                and model_sd[k].ndim == 2
                and int(v.shape[0]) == int(model_sd[k].shape[0])
                and int(v.shape[1]) == 2 * int(model_sd[k].shape[1])
                and (int(v.shape[1]) % 4 == 0)
            ):
                filtered_sd[k] = warm_start_patch_merger_2x2_to_1x2(v).to(dtype=model_sd[k].dtype)
                patch_merger_projected.append(f"{k}:{tuple(v.shape)}->{tuple(model_sd[k].shape)}")
                continue
            if (
                can_vocab_expand
                and old_v is not None
                and v.ndim >= 1
                and int(v.shape[0]) == old_v
                and int(model_sd[k].shape[0]) == new_v
                and tuple(v.shape[1:]) == tuple(model_sd[k].shape[1:])
                and any(marker in k for marker in _VOCAB_EXPAND_KEY_MARKERS)
            ):
                filtered_sd[k] = _expand_vocab_tensor(v, model_sd[k], old_v, new_v)
                vocab_expanded.append(k)
                continue
            shape_skipped.append(f"{k}:{tuple(v.shape)}!={tuple(model_sd[k].shape)}")
            continue
        filtered_sd[k] = v

    if strict_diff_hparams and not encoder_only:
        if shape_skipped:
            raise RuntimeError(
                f"Strict diff-hparam warm-start refused shape_skipped tensors from {ckpt_path}: {shape_skipped[:6]}"
            )
        diff_res = load_state_dict_strict_with_diff_hparam_tolerance(model, filtered_sd)
        missing_keys_out = list(diff_res["missing_diff_hparam_keys"])
        unexpected_keys_out: List[str] = []
    else:
        inc = model.load_state_dict(filtered_sd, strict=False)
        missing_keys_out = list(inc.missing_keys)
        unexpected_keys_out = list(inc.unexpected_keys)
    tag = "init-encoder-from" if encoder_only else "init-from"
    print(
        f"[UniOMRv2 {tag}] loaded {ckpt_path} "
        f"(loaded={len(filtered_sd)}, vocab_expanded={len(vocab_expanded)}, "
        f"patch_merger_projected={len(patch_merger_projected)}, "
        f"missing={len(missing_keys_out)}, unexpected={len(unexpected_keys_out)}, "
        f"shape_skipped={len(shape_skipped)})",
        flush=True,
    )
    if patch_merger_projected:
        print(
            f"  [UniOMRv2 {tag}] zero-shock PatchMerger2x2 -> PatchMerger1x2 transfer: "
            f"{', '.join(patch_merger_projected)}",
            flush=True,
        )
    if vocab_expanded and old_v is not None:
        old_base = old_v - 4
        new_base = new_v - 4
        print(
            f"  [UniOMRv2 {tag}] vocab-expanded {', '.join(vocab_expanded)}: "
            f"{old_v} -> {new_v} (copied 0..{old_base - 1}, remapped specials "
            f"{old_base}..{old_v - 1} -> {new_base}..{new_v - 1}, "
            f"fresh-init {old_base}..{new_base - 1})",
            flush=True,
        )
    if missing_keys_out:
        preview = ", ".join(missing_keys_out[:6])
        suffix = f", ... (+{len(missing_keys_out) - 6} more)" if len(missing_keys_out) > 6 else ""
        print(f"  [UniOMRv2 {tag}] missing keys: {preview}{suffix}", flush=True)
    if unexpected_keys_out:
        preview = ", ".join(unexpected_keys_out[:6])
        suffix = f", ... (+{len(unexpected_keys_out) - 6} more)" if len(unexpected_keys_out) > 6 else ""
        print(f"  [UniOMRv2 {tag}] unexpected keys: {preview}{suffix}", flush=True)
    if shape_skipped:
        print(f"  [UniOMRv2 {tag}] shape_skipped: {shape_skipped[:6]}", flush=True)

    siglip2_summary: Optional[Dict[str, Any]] = None
    if getattr(model.cfg, "vision_backbone", "aniso_hybrid") == "siglip2_naflex":
        from siglip2_naflex_omr import summarize_siglip2_warm_start

        siglip2_summary = summarize_siglip2_warm_start(
            model_keys=list(model_sd.keys()),
            loaded_keys=list(filtered_sd.keys()),
            missing_keys=missing_keys_out,
            unexpected_keys=unexpected_keys_out,
        )
        print(
            f"  [UniOMRv2 {tag} siglip2_naflex] decoder_loaded={siglip2_summary['decoder_loaded_count']} | "
            f"siglip2_preserved={siglip2_summary['siglip2_preserved_count']} | "
            f"fresh_proj={siglip2_summary['fresh_proj_keys']} | "
            f"skipped_legacy_enc={siglip2_summary['skipped_legacy_encoder_count']} | "
            f"other_missing={siglip2_summary['other_missing_keys']}",
            flush=True,
        )

    out_meta: Dict[str, Any] = {
        "loaded_count": len(filtered_sd),
        "vocab_expanded": vocab_expanded,
        "patch_merger_projected": patch_merger_projected,
        "missing_keys": missing_keys_out,
        "unexpected_keys": unexpected_keys_out,
        "shape_skipped": shape_skipped,
        "src_iteration": _ckpt_iteration(ck),
        "src_cfg": (ck.get("cfg") or ck.get("config")) if isinstance(ck, dict) else None,
        "src_vocab": ck.get("vocab") if isinstance(ck, dict) else None,
    }
    if siglip2_summary is not None:
        out_meta["siglip2_warm_start"] = siglip2_summary
    return out_meta


def _is_v2_teacher_checkpoint(raw_cfg: Any, sd: Dict[str, torch.Tensor]) -> bool:
    """Return True if a checkpoint payload belongs to ``UniOMRv2Net`` rather than legacy ``UniOMRNet``."""
    if isinstance(raw_cfg, UniOMRv2Config):
        return True
    if isinstance(raw_cfg, dict):
        v2_cfg_keys = (
            "n_axial_layers",
            "n_global_layers",
            "n_kv_heads",
            "backbone_channels",
            "vrfm_band_alpha",
        )
        if any(k in raw_cfg for k in v2_cfg_keys):
            return True
    v2_sd_prefixes = (
        "encoder.axial_layers.",
        "encoder.global_layers.",
        "encoder.patch_merger.",
        "deepstack_fusions.",
    )
    return any(k.startswith(v2_sd_prefixes) for k in sd.keys())


def load_teacher(
    teacher_ckpt: Path | str,
    device: torch.device,
    use_bf16: bool = False,
) -> nn.Module:
    """Load a frozen ``UniOMRNet`` (v1) or ``UniOMRv2Net`` (v2) teacher from checkpoint in eval mode.

    Auto-detects v1 vs v2 from checkpoint config / state_dict keys. When ``use_bf16=True``
    on CUDA, casts frozen weights to ``torch.bfloat16`` to cut teacher weight memory
    bandwidth by 2x; always stays ``float32`` on CPU.
    """
    try:
        ck = torch.load(str(teacher_ckpt), map_location="cpu", weights_only=True)
    except Exception:
        ck = torch.load(str(teacher_ckpt), map_location="cpu", weights_only=False)
    raw_cfg = ck.get("cfg") or ck.get("config") or {}
    sd = _extract_state_dict(ck)
    cast_bf16 = bool(use_bf16 and device.type == "cuda")

    if _is_v2_teacher_checkpoint(raw_cfg, sd):
        if isinstance(raw_cfg, UniOMRv2Config):
            t_cfg_v2 = raw_cfg
        else:
            valid_fields = set(UniOMRv2Config.__dataclass_fields__.keys())
            cfg_dict = {k: v for k, v in dict(raw_cfg).items() if k in valid_fields}
            for tup_key in ("backbone_channels", "backbone_blocks", "yoco_cross_banks", "deepstack_bank_map"):
                if tup_key in cfg_dict and isinstance(cfg_dict[tup_key], (list, tuple)):
                    cfg_dict[tup_key] = tuple(int(x) for x in cfg_dict[tup_key])
            if "stage_expand" in cfg_dict and isinstance(cfg_dict["stage_expand"], (list, tuple)):
                cfg_dict["stage_expand"] = tuple(float(x) for x in cfg_dict["stage_expand"])
            if "vocab_size" not in cfg_dict and "tok_emb.weight" in sd and sd["tok_emb.weight"].ndim == 2:
                cfg_dict["vocab_size"] = int(sd["tok_emb.weight"].shape[0])
            t_cfg_v2 = UniOMRv2Config(**cfg_dict)
        teacher_v2 = UniOMRv2Net(t_cfg_v2)
        inc = teacher_v2.load_state_dict(sd, strict=False)
        teacher_v2.strip_aux_heads(strip_mtp=True)
        if cast_bf16:
            teacher_v2.to(device=device, dtype=torch.bfloat16)
        else:
            teacher_v2.to(device=device)
        teacher_v2.eval()
        for p in teacher_v2.parameters():
            p.requires_grad_(False)
        print(
            f"[UniOMRv2 teacher-v2] loaded frozen v2 teacher from {teacher_ckpt} "
            f"(d_model={t_cfg_v2.d_model}, vocab={t_cfg_v2.vocab_size}, "
            f"ax={t_cfg_v2.n_axial_layers}/gl={t_cfg_v2.n_global_layers}/dec={t_cfg_v2.n_dec_layers}, "
            f"dtype={'bfloat16' if cast_bf16 else 'float32'}, "
            f"missing={len(inc.missing_keys)}, unexpected={len(inc.unexpected_keys)})",
            flush=True,
        )
        return teacher_v2

    if isinstance(raw_cfg, UniOMRConfig):
        t_cfg = raw_cfg
    else:
        valid_fields = set(UniOMRConfig.__dataclass_fields__.keys())
        cfg_dict = {k: v for k, v in dict(raw_cfg).items() if k in valid_fields}
        if "vocab_size" not in cfg_dict and "tok_emb.weight" in sd and sd["tok_emb.weight"].ndim == 2:
            cfg_dict["vocab_size"] = int(sd["tok_emb.weight"].shape[0])
        t_cfg = UniOMRConfig(**cfg_dict)
    teacher = UniOMRNet(t_cfg)
    inc = teacher.load_state_dict(sd, strict=False)
    if cast_bf16:
        teacher.to(device=device, dtype=torch.bfloat16)
    else:
        teacher.to(device=device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(
        f"[UniOMRv2 teacher-v1] loaded frozen v1 teacher from {teacher_ckpt} "
        f"(d_model={t_cfg.d_model}, vocab={t_cfg.vocab_size}, "
        f"dtype={'bfloat16' if cast_bf16 else 'float32'}, "
        f"missing={len(inc.missing_keys)}, unexpected={len(inc.unexpected_keys)})",
        flush=True,
    )
    return teacher


def load_v1_teacher(
    teacher_ckpt: Path | str,
    device: torch.device,
    use_bf16: bool = False,
) -> nn.Module:
    """Backward-compatible wrapper around :func:`load_teacher` (supports both v1 and v2 teachers)."""
    return load_teacher(teacher_ckpt, device=device, use_bf16=use_bf16)


def build_pseudo_ref_model(
    *,
    cfg: UniOMRv2Config,
    model: UniOMRv2Net,
    device: torch.device,
    use_bf16: bool,
    pseudo_rkl_w: float,
    use_ema: bool = False,
    gpu_ema: Optional[GPUEmaShadow] = None,
    ref_ckpt: Optional[str] = None,
    teacher_v1: Optional[nn.Module] = None,
    rlvr_ref_model: Optional[nn.Module] = None,
    init_from: Optional[str] = None,
    is_resume: bool = False,
) -> Tuple[Optional[nn.Module], Optional[GPUEmaShadow], str]:
    """Build or select the frozen reference for EXP-U05 KL-Lock (``--pseudo-struct-rkl-weight > 0``).

    Returns ``(pseudo_ref_model, pseudo_ref_ema, src_label)``.

    Precedence:
      1. ``use_ema=True`` -> zero-VRAM ``GPUEmaShadow`` self-distillation via ``torch.func.functional_call``
         (raises ``RuntimeError`` if ``gpu_ema is None``).
      2. ``ref_ckpt`` -> explicit frozen reference checkpoint (survives ``--resume``).
      3. ``teacher_v1`` -> reuse already-loaded frozen KD teacher (0 extra VRAM).
      4. ``rlvr_ref_model`` -> reuse already-loaded frozen RLVR policy (0 extra VRAM).
      5. ``init_from`` -> load fresh frozen ``UniOMRv2Net`` on CPU, strip aux/MTP heads, move to device/BF16.
      6. ``is_resume`` + ``gpu_ema`` -> anchor to restored EMA shadow (warns if ``ref_ckpt`` omitted).
      7. Fallback -> clone ``model.state_dict()`` on CPU, strip aux/MTP heads, move to device/BF16.
    """
    if float(pseudo_rkl_w) <= 0.0:
        return None, None, "disabled"

    if use_ema:
        if gpu_ema is None:
            raise RuntimeError(
                "--pseudo-rkl-use-ema requires --gpu-ema-decay > 0 (GPUEmaShadow is None)! "
                "Refusing silent no-op."
            )
        return None, gpu_ema, "ema_shadow"

    if ref_ckpt:
        ref_m = load_teacher(ref_ckpt, device=device, use_bf16=use_bf16)
        return ref_m, None, "pseudo_rkl_ref_ckpt"

    if teacher_v1 is not None:
        return teacher_v1, None, "teacher_v1"

    if rlvr_ref_model is not None:
        return rlvr_ref_model, None, "rlvr_ref_model"

    # Build on CPU first to avoid transient FP32 GPU peak on 16GB/40GB cards, then strip unused
    # aux/MTP heads and move directly to target device/dtype.
    _pr = UniOMRv2Net(cfg)
    if init_from:
        load_v2_checkpoint(_pr, init_from, encoder_only=False)
        src = "init_from"
    elif is_resume and gpu_ema is not None:
        ema_cpu_sd = {k: v.detach().cpu() for k, v in gpu_ema.shadow.items()}
        _pr.load_state_dict(ema_cpu_sd, strict=True)
        src = "resume_ema"
        print(
            "[WARN] [UniOMRv2 EXP-U05 KL-Lock] --resume without --pseudo-rkl-ref-ckpt or --init-from: "
            "anchoring frozen pseudo_ref_model to resumed EMA shadow (pass --pseudo-rkl-ref-ckpt "
            "<orig_init.pt> to pin the original pre-training anchor across resumes).",
            flush=True,
        )
    else:
        model_cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        _pr.load_state_dict(model_cpu_sd, strict=True)
        src = "model_clone"
    _pr.strip_aux_heads(strip_mtp=True)
    if use_bf16 and device.type == "cuda":
        _pr = _pr.to(device=device, dtype=torch.bfloat16)
    else:
        _pr = _pr.to(device=device)
    _pr.eval()
    for p_ref in _pr.parameters():
        p_ref.requires_grad_(False)
    return _pr, None, src


# ---------------------------------------------------------------------------
# 2. Hybrid v1 -> v2 Distillation: Generalized JSD + Offline Top-K Cache
# ---------------------------------------------------------------------------

def kd_alpha_for_step(
    step: int,
    total_steps: int,
    base_alpha: float,
    anneal_last_frac: float = 0.25,
    teacher_drop_step: int = 0,
) -> float:
    """Cosine-anneal ``kd_alpha`` from ``base_alpha`` to ``0.0`` over the last ``anneal_last_frac``
    of the active KD horizon ``min(total_steps, teacher_drop_step)`` (when ``teacher_drop_step > 0``).
    """
    alpha = float(max(0.0, base_alpha))
    if alpha <= 0.0:
        return 0.0
    drop_step = int(teacher_drop_step)
    if drop_step > 0 and step >= drop_step:
        return 0.0
    horizon = min(int(total_steps), drop_step) if drop_step > 0 else int(total_steps)
    frac = float(max(0.0, min(1.0, anneal_last_frac)))
    if frac <= 0.0 or horizon <= 1:
        return alpha
    anneal_steps = max(1, int(round(horizon * frac)))
    anneal_start = max(1, horizon - anneal_steps)
    if step <= anneal_start:
        return alpha
    prog = float(step - anneal_start) / float(max(1, anneal_steps))
    prog = min(1.0, max(0.0, prog))
    return alpha * 0.5 * (1.0 + math.cos(math.pi * prog))


class _GeneralizedJSDAutograd(torch.autograd.Function):
    """Memory- & bandwidth-efficient exact Generalized JSD ``G-JSD_beta(P_T || P_S) * tau^2``.

    Computes forward loss and exact analytic ``dL/dz_S`` in a single ``no_grad`` pass with
    in-place FP32 buffer reuse, saving only one ``(B, T, V)`` gradient tensor in
    ``student_logits.dtype`` (eliminating 10+ FP32 intermediate autograd tensors).
    Optionally gates KD to tokens where teacher CE (at ``tau=1``) ``<= teacher_ce_cap``
    using ``O(B*T)`` memory (``logsumexp - gather`` on the existing FP32 teacher buffer).
    """

    @staticmethod
    def forward(
        ctx: Any,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor,
        beta: float,
        temp: float,
        ignore_index: int,
        teacher_ce_cap: float = 0.0,
        sample_weights: Optional[torch.Tensor] = None,
        rel_adv_margin: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        tau = float(max(1e-4, temp))
        inv_tau = 1.0 / tau
        b = float(max(0.0, min(1.0, beta)))
        ce_cap = float(max(0.0, teacher_ce_cap))
        use_rel_adv = rel_adv_margin is not None
        rel_margin = float(rel_adv_margin) if use_rel_adv else 0.0
        need_grad = bool(ctx.needs_input_grad[0])

        with torch.no_grad():
            t_buf = teacher_logits.detach().to(torch.float32, copy=True)

            base_valid = targets != ignore_index
            safe_tgt: Optional[torch.Tensor] = None
            teacher_ce: Optional[torch.Tensor] = None
            if ce_cap > 0.0 or use_rel_adv:
                safe_tgt = torch.where(base_valid, targets, torch.zeros_like(targets))
                t_lse = torch.logsumexp(t_buf, dim=-1)
                t_tgt = t_buf.gather(dim=-1, index=safe_tgt.unsqueeze(-1)).squeeze(-1)
                teacher_ce = t_lse - t_tgt
                del t_lse, t_tgt

            if tau != 1.0:
                t_buf.mul_(inv_tau)
            log_p_t = F.log_softmax(t_buf, dim=-1)
            del t_buf

            s_buf = student_logits.detach().to(torch.float32, copy=True)
            if ce_cap > 0.0 or use_rel_adv:
                assert safe_tgt is not None and teacher_ce is not None
                gate_mask = base_valid
                if ce_cap > 0.0:
                    gate_mask = gate_mask & (teacher_ce <= ce_cap)
                if use_rel_adv:
                    s_lse = torch.logsumexp(s_buf, dim=-1)
                    s_tgt = s_buf.gather(dim=-1, index=safe_tgt.unsqueeze(-1)).squeeze(-1)
                    student_ce = s_lse - s_tgt
                    gate_mask = gate_mask & (teacher_ce <= (student_ce - rel_margin))
                    del s_lse, s_tgt, student_ce
                base_count = base_valid.to(torch.float32).sum().clamp(min=1.0)
                gate_frac = gate_mask.to(torch.float32).sum() / base_count
                valid = gate_mask.to(torch.float32)
                del safe_tgt, teacher_ce, gate_mask
            else:
                gate_frac = student_logits.new_ones((), dtype=torch.float32)
                valid = base_valid.to(torch.float32)
            denom = valid.sum().clamp(min=1.0)
            if sample_weights is not None:
                sw = sample_weights.detach().to(device=valid.device, dtype=torch.float32).reshape(-1, 1)
                eff_valid = valid * sw
            else:
                eff_valid = valid

            if tau != 1.0:
                s_buf.mul_(inv_tau)
            log_p_s = F.log_softmax(s_buf, dim=-1)
            del s_buf

            if b <= 1e-6:
                # Pure reverse KL: KL(P_S || P_T)
                p_s = log_p_s.exp()
                diff = log_p_s.sub_(log_p_t)
                del log_p_t
                per_tok = (p_s * diff).sum(dim=-1)
                if need_grad:
                    diff.sub_(per_tok.unsqueeze(-1))
                    diff.mul_(p_s)
                    diff.mul_((eff_valid * (tau / denom)).unsqueeze(-1))
                    grad_s = diff.to(student_logits.dtype)
                del p_s, diff
            elif b >= 1.0 - 1e-6:
                # Pure forward KL: KL(P_T || P_S)
                p_t = log_p_t.exp()
                per_tok = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
                del log_p_t
                if need_grad:
                    p_s = log_p_s.exp_()
                    p_s.sub_(p_t)
                    p_s.mul_((eff_valid * (tau / denom)).unsqueeze(-1))
                    grad_s = p_s.to(student_logits.dtype)
                    del p_s
                del p_t, log_p_s
            else:
                log_b = math.log(b)
                log_1mb = math.log(1.0 - b)
                log_m = torch.logaddexp(log_p_t + log_b, log_p_s + log_1mb)

                p_t = log_p_t.exp()
                log_p_t.sub_(log_m)
                kl_t = (p_t * log_p_t).sum(dim=-1)
                del p_t, log_p_t

                p_s = log_p_s.exp()
                log_p_s.sub_(log_m)
                del log_m
                kl_s = (p_s * log_p_s).sum(dim=-1)

                per_tok = b * kl_t + (1.0 - b) * kl_s

                if need_grad:
                    # Exact analytic gradient: d(G-JSD_beta * tau^2)/dz_S
                    # = (1 - beta) * tau * P_S * ((log_p_s - log_m) - KL(P_S || M))
                    log_p_s.sub_(kl_s.unsqueeze(-1))
                    log_p_s.mul_(p_s)
                    log_p_s.mul_((eff_valid * ((1.0 - b) * tau / denom)).unsqueeze(-1))
                    grad_s = log_p_s.to(student_logits.dtype)
                del p_s, log_p_s

            loss = ((per_tok * eff_valid).sum() / denom) * (tau * tau)

        if need_grad:
            ctx.save_for_backward(grad_s)
        ctx.mark_non_differentiable(gate_frac)
        return loss.to(student_logits.dtype), gate_frac

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor, _grad_gate: Optional[torch.Tensor]
    ) -> Tuple[Optional[torch.Tensor], None, None, None, None, None, None, None, None]:
        (grad_s,) = ctx.saved_tensors
        return grad_s * grad_output.to(grad_s.dtype), None, None, None, None, None, None, None, None


def compute_generalized_jsd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    beta: float = 0.5,
    temp: float = 2.0,
    ignore_index: int = PAD_ID,
    teacher_ce_cap: float = 0.0,
    return_gate_frac: bool = False,
    sample_weights: Optional[torch.Tensor] = None,
    rel_adv_margin: Optional[float] = None,
) -> Any:
    """Generalized Jensen-Shannon Divergence ``G-JSD_beta(P_T || P_S) * temp^2``.

    Numerically stable in float32 using ``log_softmax`` + ``logaddexp`` with analytic
    backward (eliminates intermediate ``(B, T, V)`` autograd tensors).
    Masked over ``targets != ignore_index`` (and optionally ``teacher_ce <= teacher_ce_cap``
    and/or relative advantage ``teacher_ce <= student_ce - rel_adv_margin``)
    with optional per-sample ``sample_weights`` ``(B,)`` and zero CUDA-CPU syncs.
    """
    loss, gate_frac = _GeneralizedJSDAutograd.apply(
        student_logits,
        teacher_logits,
        targets,
        float(beta),
        float(temp),
        int(ignore_index),
        float(teacher_ce_cap),
        sample_weights,
        None if rel_adv_margin is None else float(rel_adv_margin),
    )
    if return_gate_frac:
        return loss, gate_frac
    return loss


def compute_sparse_topk_jsd_loss(
    student_logits: torch.Tensor,
    teacher_topk_vals: torch.Tensor,
    teacher_topk_idx: torch.Tensor,
    targets: torch.Tensor,
    beta: float = 0.5,
    temp: float = 2.0,
    valid_mask: Optional[torch.Tensor] = None,
    ignore_index: int = PAD_ID,
    teacher_ce_cap: float = 0.0,
    return_gate_frac: bool = False,
    sample_weights: Optional[torch.Tensor] = None,
    rel_adv_margin: Optional[float] = None,
) -> Any:
    """Sparse Top-K Generalized JSD over cached ``(B, T, K)`` teacher logits & indices.

    Gathers student logits at ``teacher_topk_idx`` (``uint8``/``long``), normalizes both
    student and teacher over the Top-K support at temperature ``temp``, and computes
    masked ``G-JSD_beta * temp^2`` with zero CUDA-CPU syncs.
    """
    tau = float(max(1e-4, temp))
    b = float(max(0.0, min(1.0, beta)))

    nb = student_logits.device.type == "cuda"
    idx_long = teacher_topk_idx.to(device=student_logits.device, dtype=torch.long, non_blocking=nb)
    s_topk = torch.gather(student_logits, dim=-1, index=idx_long).float()
    t_topk = teacher_topk_vals.to(device=student_logits.device, dtype=torch.float32, non_blocking=nb)

    log_p_s = F.log_softmax(s_topk / tau, dim=-1)
    log_p_t = F.log_softmax(t_topk / tau, dim=-1)
    p_s = log_p_s.exp()
    p_t = log_p_t.exp()

    if b <= 1e-6:
        per_tok = (p_s * (log_p_s - log_p_t)).sum(dim=-1)
    elif b >= 1.0 - 1e-6:
        per_tok = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
    else:
        log_b = math.log(b)
        log_1mb = math.log(1.0 - b)
        log_m = torch.logaddexp(log_b + log_p_t, log_1mb + log_p_s)
        kl_t = (p_t * (log_p_t - log_m)).sum(dim=-1)
        kl_s = (p_s * (log_p_s - log_m)).sum(dim=-1)
        per_tok = b * kl_t + (1.0 - b) * kl_s

    mask = targets != ignore_index
    if valid_mask is not None:
        mask = mask & valid_mask.to(device=student_logits.device, dtype=torch.bool, non_blocking=nb)
    ce_cap = float(max(0.0, teacher_ce_cap))
    use_rel_adv = rel_adv_margin is not None
    if ce_cap > 0.0 or use_rel_adv:
        with torch.no_grad():
            tgt_match = idx_long == targets.unsqueeze(-1)
            in_topk = tgt_match.any(dim=-1)
            t_lse_k = torch.logsumexp(t_topk, dim=-1)
            t_tgt_k = (t_topk * tgt_match.to(torch.float32)).sum(dim=-1)
            t_ce_k = t_lse_k - t_tgt_k
            base_mask = mask
            gate_mask = base_mask & in_topk
            if ce_cap > 0.0:
                gate_mask = gate_mask & (t_ce_k <= ce_cap)
            if use_rel_adv:
                s_topk_d = s_topk.detach()
                s_lse_k = torch.logsumexp(s_topk_d, dim=-1)
                s_tgt_k = (s_topk_d * tgt_match.to(torch.float32)).sum(dim=-1)
                s_ce_k = s_lse_k - s_tgt_k
                gate_mask = gate_mask & (t_ce_k <= (s_ce_k - float(rel_adv_margin)))
            mask = gate_mask
            gate_frac = mask.to(torch.float32).sum() / base_mask.to(torch.float32).sum().clamp(min=1.0)
    else:
        gate_frac = student_logits.new_ones((), dtype=torch.float32)
    mask_f = mask.float()
    denom = mask_f.sum().clamp(min=1.0)
    if sample_weights is not None:
        sw = sample_weights.detach().to(
            device=student_logits.device, dtype=torch.float32, non_blocking=nb
        ).reshape(-1, 1)
        eff_mask_f = mask_f * sw
    else:
        eff_mask_f = mask_f
    loss = (per_tok * eff_mask_f).sum() / denom
    out_loss = (loss * (tau * tau)).to(student_logits.dtype)
    if return_gate_frac:
        return out_loss, gate_frac
    return out_loss


class TopKTeacherCache:
    """Offline flat ``.npy`` memmap cache of Top-K teacher logits (``fp16``) + indices (``uint8``).

    On-disk layout inside ``cache_dir``:
      - ``topk_vals.npy``: shape ``(N_total_tokens, K)``, dtype ``float16``
      - ``topk_idx.npy``:  shape ``(N_total_tokens, K)``, dtype ``uint8``
      - ``index.json``:    metadata + ``{sample_id: [offset, length]}``
    """

    VALS_NAME: str = "topk_vals.npy"
    IDX_NAME: str = "topk_idx.npy"
    INDEX_NAME: str = "index.json"

    def __init__(self, cache_dir: Path | str) -> None:
        self.cache_dir = Path(cache_dir)
        meta_path = self.cache_dir / self.INDEX_NAME
        if not meta_path.is_file():
            raise FileNotFoundError(f"TopKTeacherCache index not found: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.k: int = int(meta["k"])
        self.vocab_size: int = int(meta.get("vocab_size", VOCAB_SIZE))
        self.entries: Dict[str, Tuple[int, int]] = {
            str(sid): (int(pair[0]), int(pair[1]))
            for sid, pair in meta["entries"].items()
        }
        self._vals_mm: np.ndarray = np.load(self.cache_dir / self.VALS_NAME, mmap_mode="r")
        self._idx_mm: np.ndarray = np.load(self.cache_dir / self.IDX_NAME, mmap_mode="r")

    def __len__(self) -> int:
        return len(self.entries)

    def has(self, sample_id: str) -> bool:
        return str(sample_id) in self.entries

    def get(self, sample_id: str) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(vals_fp16 (L, K), idx_u8 (L, K))`` memmap views for ``sample_id``."""
        off, length = self.entries[str(sample_id)]
        return (
            self._vals_mm[off : off + length],
            self._idx_mm[off : off + length],
        )

    def get_batch(
        self,
        sample_ids: Sequence[str],
        seq_len: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Fetch padded ``(vals, idx, valid_mask, n_hits)`` tensors for a mini-batch."""
        B = len(sample_ids)
        T = int(seq_len)
        vals = np.zeros((B, T, self.k), dtype=np.float16)
        idx_dtype = self._idx_mm.dtype if self._idx_mm.size > 0 else (np.uint8 if self.vocab_size <= 256 else np.int16)
        idx = np.zeros((B, T, self.k), dtype=idx_dtype)
        mask = np.zeros((B, T), dtype=np.bool_)
        n_hits = 0
        for i, sid in enumerate(sample_ids):
            entry = self.entries.get(str(sid))
            if entry is None:
                continue
            off, length = entry
            copy_len = min(T, length)
            if copy_len > 0:
                vals[i, :copy_len] = self._vals_mm[off : off + copy_len]
                idx[i, :copy_len] = self._idx_mm[off : off + copy_len]
                mask[i, :copy_len] = True
                n_hits += 1
        vals_t = torch.from_numpy(vals).to(device=device, non_blocking=(device.type == "cuda"))
        idx_np = idx if idx.dtype in (np.uint8, np.int16, np.int32, np.int64) else idx.astype(np.int32)
        idx_t = torch.from_numpy(idx_np).to(device=device, non_blocking=(device.type == "cuda"))
        mask_t = torch.from_numpy(mask).to(device=device, non_blocking=(device.type == "cuda"))
        return vals_t, idx_t, mask_t, n_hits

    def close(self) -> None:
        """Release underlying memmap handles (important on Windows before tempdir cleanup)."""
        for mm in (self._vals_mm, self._idx_mm):
            mmap_obj = getattr(mm, "_mmap", None)
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass
        self._vals_mm = np.empty((0, self.k), dtype=np.float16)
        self._idx_mm = np.empty((0, self.k), dtype=np.uint8)

    @classmethod
    def write(
        cls,
        cache_dir: Path | str,
        records: Sequence[Tuple[str, np.ndarray, np.ndarray]],
        k: int = 8,
        vocab_size: int = VOCAB_SIZE,
        teacher_ckpt: str = "",
    ) -> "TopKTeacherCache":
        """Write ``(sample_id, vals_fp16 (L, K), idx_u8 (L, K))`` records to flat ``.npy`` files."""
        if vocab_size > 32767:
            raise ValueError(f"TopKTeacherCache requires vocab_size <= 32767, got {vocab_size}")
        idx_np_dtype = np.uint8 if int(vocab_size) <= 256 else np.int16
        out = Path(cache_dir)
        out.mkdir(parents=True, exist_ok=True)

        total_tokens = sum(int(v.shape[0]) for _, v, _ in records)
        all_vals = np.empty((total_tokens, int(k)), dtype=np.float16)
        all_idx = np.empty((total_tokens, int(k)), dtype=idx_np_dtype)
        entries: Dict[str, List[int]] = {}

        offset = 0
        for sid, v_arr, i_arr in records:
            v_np = np.asarray(v_arr, dtype=np.float16)
            i_np = np.asarray(i_arr, dtype=idx_np_dtype)
            if v_np.ndim != 2 or i_np.ndim != 2 or v_np.shape != i_np.shape or v_np.shape[1] != int(k):
                raise ValueError(
                    f"Record {sid!r} shape mismatch: vals={v_np.shape}, idx={i_np.shape}, expected (*, {k})"
                )
            length = int(v_np.shape[0])
            all_vals[offset : offset + length] = v_np
            all_idx[offset : offset + length] = i_np
            entries[str(sid)] = [offset, length]
            offset += length

        vals_path = out / cls.VALS_NAME
        idx_path = out / cls.IDX_NAME
        meta_path = out / cls.INDEX_NAME

        vals_tmp = out / (cls.VALS_NAME + ".tmp.npy")
        idx_tmp = out / (cls.IDX_NAME + ".tmp.npy")
        meta_tmp = out / (cls.INDEX_NAME + ".tmp")

        np.save(vals_tmp, all_vals)
        np.save(idx_tmp, all_idx)
        os.replace(vals_tmp, vals_path)
        os.replace(idx_tmp, idx_path)

        payload = {
            "version": 1,
            "k": int(k),
            "vocab_size": int(vocab_size),
            "total_tokens": int(total_tokens),
            "n_samples": len(entries),
            "teacher_ckpt": str(teacher_ckpt),
            "entries": entries,
        }
        meta_tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(meta_tmp, meta_path)
        return cls(out)


@torch.inference_mode()
def extract_topk_from_logits(
    logits: torch.Tensor,
    k: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract Top-K ``(vals_fp16, idx_u8/i16)`` arrays from ``(T, V)`` or ``(B, T, V)`` logits."""
    vals, idx = torch.topk(logits.detach().float(), k=int(k), dim=-1, largest=True, sorted=True)
    idx_dtype = torch.uint8 if int(logits.shape[-1]) <= 256 else torch.int16
    return (
        vals.to(torch.float16).cpu().numpy(),
        idx.to(idx_dtype).cpu().numpy(),
    )


def _strip_dl_num_workers(num_workers: int, curriculum: str) -> int:
    """Cap auxiliary strip DataLoader workers in ``mixed`` curriculum to avoid 3x worker oversubscription."""
    nw = max(0, int(num_workers))
    if str(curriculum or "").strip().lower() == "mixed":
        return min(nw, 2)
    return nw


def _linux_dl_kwargs(
    num_workers: int,
    device: torch.device,
    base_seed: int = 42,
) -> Dict[str, Any]:
    """Return DataLoader worker/pinning kwargs (fast persistent workers on Linux, WDDM-safe on Windows)."""
    nw = max(0, int(num_workers))
    pin_mem = (device.type == "cuda") and (sys.platform != "win32")
    if nw > 0 and sys.platform != "win32":
        return {
            "num_workers": nw,
            "persistent_workers": True,
            "prefetch_factor": 4,
            "pin_memory": pin_mem,
            "worker_init_fn": functools.partial(_dl_worker_init_fn, base_seed=int(base_seed)),
        }
    kw: Dict[str, Any] = {
        "num_workers": nw,
        "pin_memory": pin_mem,
    }
    if nw > 0:
        kw["worker_init_fn"] = functools.partial(_dl_worker_init_fn, base_seed=int(base_seed))
    return kw


def parse_prog_res_schedule(spec: str) -> List[Tuple[float, int]]:
    """Parse progressive resolution schedule ``'0.0:896,0.35:1152,0.65:1408'`` into sorted ``(frac, dim)`` pairs."""
    raw = str(spec or "").strip()
    if not raw:
        return []
    stages: List[Tuple[float, int]] = []
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid --prog-res-schedule entry {item!r} (expected 'frac:dim')")
        frac_s, dim_s = item.split(":", 1)
        frac = float(frac_s.strip())
        dim = int(dim_s.strip())
        if not (0.0 <= frac <= 1.0):
            raise ValueError(f"--prog-res-schedule fraction must be in [0, 1], got {frac}")
        if dim < 128:
            raise ValueError(f"--prog-res-schedule dim must be >= 128, got {dim}")
        stages.append((frac, dim))
    stages.sort(key=lambda t: t[0])
    return stages


def resolve_prog_res_dim(
    schedule: Sequence[Tuple[float, int]],
    progress_frac: float,
) -> Optional[int]:
    """Return the active ``fullpage_max_dim`` for ``progress_frac`` in ``[0, 1]``."""
    if not schedule:
        return None
    chosen: Optional[int] = None
    for frac, dim in schedule:
        if progress_frac >= frac:
            chosen = int(dim)
        else:
            break
    return chosen


@torch.inference_mode()
def precompute_teacher_cache(
    teacher: UniOMRNet,
    datasets: Sequence[Tuple[str, Any]],
    cache_dir: Path | str,
    device: torch.device,
    k: int = 8,
    batch_size: int = 4,
    use_bf16: bool = False,
    teacher_ckpt: str = "",
    skip_hw: bool = False,
    keep_ratio_override: Optional[float] = 0.45,
    compute_ink_recall: bool = False,
    num_workers: Optional[int] = None,
    teacher_max_dim: int = 0,
) -> TopKTeacherCache:
    """Run frozen v1 teacher on clean datasets and write an offline ``TopKTeacherCache``."""
    teacher.eval()
    records: List[Tuple[str, np.ndarray, np.ndarray]] = []
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else contextlib.nullcontext()
    )
    eff_workers = (
        (0 if sys.platform == "win32" else min(8, os.cpu_count() or 4))
        if num_workers is None
        else max(0, int(num_workers))
    )
    t_max_d = int(teacher_max_dim)

    for ds_name, ds in datasets:
        if skip_hw and str(ds_name).strip().lower() == "hw_strips":
            print(
                f"[TopKTeacherCache] skipping {ds_name} (skip_hw=True)",
                flush=True,
            )
            continue

        ds_to_run: Any = ds
        n_skipped_hw = 0
        if skip_hw and isinstance(ds, UniFullPageDataset):
            keep_indices: List[int] = []
            for idx, entry in enumerate(ds.pairs):
                img_path = entry[0]
                if len(entry) > 2:
                    dom = str(entry[2]).strip().lower()
                elif ds.domains is not None and idx < len(ds.domains):
                    dom = str(ds.domains[idx]).strip().lower()
                else:
                    dom = ""
                if _is_hw_domain(dom) or _is_hw_sample_id(Path(img_path).stem):
                    n_skipped_hw += 1
                    continue
                keep_indices.append(idx)
            if not keep_indices:
                print(
                    f"[TopKTeacherCache] skipping {ds_name}: all {n_skipped_hw} samples are HW (skip_hw=True)",
                    flush=True,
                )
                continue
            if n_skipped_hw > 0:
                ds_to_run = torch.utils.data.Subset(ds, keep_indices)

        loader = DataLoader(
            ds_to_run,
            batch_size=max(1, int(batch_size)),
            shuffle=False,
            collate_fn=collate_uni_batch,
            **_linux_dl_kwargs(eff_workers, device),
        )
        t0 = time.perf_counter()
        n_before = len(records)
        t_first_param = next(teacher.parameters(), None)
        t_dtype = t_first_param.dtype if t_first_param is not None else torch.float32
        for batch in loader:
            sids = batch["sample_ids"]
            domains = batch.get("domains")
            orig_lens = batch["orig_seq_len"]
            active_idx: Optional[List[int]] = None
            if skip_hw:
                active_idx = []
                for i, sid in enumerate(sids):
                    dom_i = domains[i] if (domains is not None and i < len(domains)) else ""
                    if _is_hw_domain(dom_i) or _is_hw_sample_id(sid):
                        n_skipped_hw += 1
                        continue
                    active_idx.append(i)
                if not active_idx:
                    continue
                if len(active_idx) == len(sids):
                    active_idx = None

            images = _images_to_device_float(batch["images"], device, non_blocking=(device.type == "cuda"))
            seq = batch["seq"].to(device, non_blocking=(device.type == "cuda"))
            if active_idx is not None:
                idx_t = torch.tensor(active_idx, device=device, dtype=torch.long)
                images = images.index_select(0, idx_t)
                seq = seq.index_select(0, idx_t)
                sids = [sids[i] for i in active_idx]
                orig_lens = [orig_lens[i] for i in active_idx]
            if t_max_d > 0:
                th, tw = int(images.shape[-2]), int(images.shape[-1])
                if max(th, tw) > t_max_d:
                    scale = float(t_max_d) / float(max(th, tw))
                    cap_32 = max(32, (t_max_d // 32) * 32)
                    new_h = max(32, min(cap_32, (int(round(th * scale)) // 32) * 32))
                    new_w = max(32, min(cap_32, (int(round(tw * scale)) // 32) * 32))
                    interp_in = images.float() if images.dtype == torch.bfloat16 else images
                    images = F.interpolate(
                        interp_in,
                        size=(new_h, new_w),
                        mode="bilinear",
                        align_corners=False,
                        antialias=True,
                    )
            if images.dtype != t_dtype:
                images = images.to(dtype=t_dtype)

            tgt_in = seq[:, :-1]
            with amp_ctx:
                if isinstance(teacher, UniOMRv2Net):
                    out = teacher(
                        images,
                        tgt_in,
                        keep_ratio_override=keep_ratio_override,
                        return_aux=False,
                        return_mtp=False,
                    )
                else:
                    out = teacher(
                        images,
                        tgt_in,
                        keep_ratio_override=keep_ratio_override,
                        return_aux=False,
                        return_mtp=False,
                        compute_ink_recall=compute_ink_recall,
                    )
            vals_b, idx_b = extract_topk_from_logits(out["logits"], k=k)
            for i, sid in enumerate(sids):
                eff_len = max(0, int(orig_lens[i]) - 1)
                records.append((str(sid), vals_b[i, :eff_len], idx_b[i, :eff_len]))
        dt = max(1e-6, time.perf_counter() - t0)
        skip_msg = f" (skipped_hw={n_skipped_hw})" if n_skipped_hw > 0 else ""
        print(
            f"[TopKTeacherCache] precomputed {ds_name}: {len(records) - n_before} samples in {dt:.1f}s{skip_msg}",
            flush=True,
        )

    cache = TopKTeacherCache.write(
        cache_dir=cache_dir,
        records=records,
        k=k,
        vocab_size=VOCAB_SIZE,
        teacher_ckpt=teacher_ckpt,
    )
    print(
        f"[TopKTeacherCache] wrote {len(cache)} samples (K={cache.k}) to {cache_dir}",
        flush=True,
    )
    return cache


# ---------------------------------------------------------------------------
# 3. Optimizer (Muon + AdamW) & WSD Schedule (Scout 5 Blueprint)
# ---------------------------------------------------------------------------

_MUON_TRANSFORMER_PREFIXES: Tuple[str, ...] = (
    "encoder.axial_layers.",
    "encoder.patch_merger.",
    "encoder.global_layers.",
    "deepstack_fusions.",
    "dec_layers.",
)


def partition_muon_adamw_params(
    model: nn.Module,
) -> Tuple[List[Tuple[str, nn.Parameter]], List[Tuple[str, nn.Parameter]]]:
    """Partition trainable parameters into ``(muon_named, adamw_named)``.

    Routes 2D Transformer block matrices (``axial_layers``, ``patch_merger``,
    ``global_layers``, ``deepstack_fusions``, ``dec_layers``) to ``Muon``, and
    all 4D convs (``backbone``, ``router.saliency_net``, ``staff_seg_head``,
    ``stroke_hog_head``), embeddings (``tok_emb``), output projection
    (``lm_head``), positional/router projections, norms, biases, and aux/MTP
    heads to ``AdamW``. Guarantees 0 dropped and 0 duplicated parameters.
    """
    muon_named: List[Tuple[str, nn.Parameter]] = []
    adamw_named: List[Tuple[str, nn.Parameter]] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        clean_name = name
        changed = True
        while changed:
            changed = False
            for _pfx in ("_orig_mod.", "module.", "base."):
                if clean_name.startswith(_pfx):
                    clean_name = clean_name[len(_pfx):]
                    changed = True
        is_transformer_2d = (
            p.ndim == 2
            and min(p.shape) >= 2
            and clean_name.startswith(_MUON_TRANSFORMER_PREFIXES)
            and (".q_down." not in clean_name)
            and (".q_up." not in clean_name)
            and (".visual_gate." not in clean_name)
            and (".p2_proj." not in clean_name)
        )
        if is_transformer_2d:
            muon_named.append((name, p))
        else:
            adamw_named.append((name, p))

    return muon_named, adamw_named


def _is_no_decay_param(name: str, p: nn.Parameter) -> bool:
    """Return True for 1D/0D (including squeezed) params (norms, biases, scalar gates) and special embeddings."""
    if is_diff_hparam_key(name):
        return True
    if p.squeeze().ndim < 2:
        return True
    low = name.lower()
    return (
        "tok_emb" in low
        or "embed" in low
        or "pos_emb" in low
        or "pos_embed" in low
        or "mask_emb" in low
        or "register_tokens" in low
        or "bg_queries" in low
        or low.endswith(".bias")
        or low == "bias"
    )


def _is_pos2d_proj_param(name: str) -> bool:
    """Return True for ``encoder.pos2d_proj.*`` (or wrapped ``*.pos2d_proj.*``) parameters."""
    return ".pos2d_proj." in f".{name}."


def _muon_adjust_lr(lr: float, adjust_lr_fn: Optional[str], param_shape: torch.Size) -> float:
    """Learning rate adjustment matching ``torch.optim.Muon`` with fused-projection cap."""
    a_dim, b_dim = int(param_shape[0]), int(param_shape[1])
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        ratio = math.sqrt(max(1.0, float(a_dim) / float(b_dim)))
    elif adjust_lr_fn == "match_rms_adamw":
        # Cap aspect ratio at 2:1 so fused projections (qkv_proj 3D, w_gate_up 5.33D)
        # do not suffer sqrt(3)..sqrt(5.33) LR inflation relative to unfused projections.
        eff_max = min(max(a_dim, b_dim), 2 * min(a_dim, b_dim))
        ratio = 0.2 * math.sqrt(float(eff_max))
    elif adjust_lr_fn == "spectral_unclamped":
        ratio = math.sqrt(float(a_dim) / float(b_dim))
    else:
        ratio = 1.0
    return float(lr) * ratio


def _ns_ortho_bf16(
    x: torch.Tensor,
    a: float,
    b: float,
    c: float,
    eps: float,
    ns_steps: int,
) -> torch.Tensor:
    """Batched quintic Newton-Schulz orthogonalization in bfloat16 (expects rows <= cols)."""
    norms = x.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
    x = x / norms
    for _ in range(ns_steps):
        gram = torch.bmm(x, x.transpose(1, 2))
        gram_upd = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, gram_upd, x, beta=a, alpha=1.0)
    return x


class BatchedMuon(torch.optim.Optimizer):
    """Shape-batched ``bmm`` Muon optimizer with exact parity to ``torch.optim.Muon``.

    Groups same-shape 2D parameters into 3D batches, runs batched quintic Newton-Schulz
    (``ns_steps=5``) in ``bfloat16`` via ``torch.bmm`` / ``torch.baddbmm``, and applies
    ``torch._foreach_*`` momentum + decoupled weight decay + parameter updates.
    """

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: Tuple[float, float, float] = (3.4445, -4.7750, 2.0315),
        eps: float = 1e-7,
        ns_steps: int = 5,
        adjust_lr_fn: Optional[str] = "match_rms_adamw",
        compile_ns: bool = False,
        cautious: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if adjust_lr_fn is not None and adjust_lr_fn not in (
            "original",
            "match_rms_adamw",
            "spectral_unclamped",
        ):
            raise ValueError(f"Unsupported adjust_lr_fn: {adjust_lr_fn}")
        defaults = dict(
            lr=float(lr),
            weight_decay=float(weight_decay),
            momentum=float(momentum),
            nesterov=bool(nesterov),
            ns_coefficients=tuple(float(c) for c in ns_coefficients),
            eps=float(eps),
            ns_steps=int(ns_steps),
            adjust_lr_fn=adjust_lr_fn,
            cautious=bool(cautious),
        )
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(f"BatchedMuon only supports 2D parameters, got shape {tuple(p.shape)}")
        self._ns_fn: Any = _ns_ortho_bf16
        if compile_ns and (not sys.platform.startswith("win")) and torch.cuda.is_available():
            try:
                self._ns_fn = torch.compile(_ns_ortho_bf16, dynamic=False)
            except Exception:
                self._ns_fn = _ns_ortho_bf16
        self._static_group_cache: Dict[int, Tuple[Tuple[int, ...], List[Tuple[List[torch.Tensor], List[torch.Tensor], List[Tuple[int, int, List[torch.Tensor], List[torch.Tensor]]]]]]] = {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self._static_group_cache.clear()
        super().load_state_dict(state_dict)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            a, b, c = group["ns_coefficients"]
            eps = float(group["eps"])
            ns_steps = int(group["ns_steps"])
            adjust_lr_fn = group["adjust_lr_fn"]
            cautious = bool(group.get("cautious", False))
            g_params = group["params"]

            # Fast path: reuse cached static (ps, bufs, shape_buckets) when every param has a grad.
            gid = id(group)
            all_have_grad = all(p.grad is not None for p in g_params)
            cached = self._static_group_cache.get(gid) if all_have_grad else None
            if all_have_grad:
                sig = tuple(id(p) for p in g_params)
                if cached is None or cached[0] != sig:
                    dev_map: Dict[
                        Tuple[torch.dtype, torch.device],
                        Tuple[List[torch.Tensor], List[torch.Tensor], Dict[Tuple[int, int], Tuple[List[torch.Tensor], List[torch.Tensor]]]],
                    ] = {}
                    for p in g_params:
                        grad = p.grad
                        if grad is not None and grad.ndim != 2:
                            raise ValueError(f"BatchedMuon gradient must be 2D, got {tuple(grad.shape)}")
                        state = self.state[p]
                        buf = state.get("momentum_buffer")
                        if buf is None:
                            buf = torch.zeros_like(p)
                            state["momentum_buffer"] = buf
                        dk = (p.dtype, p.device)
                        shape_hw = (int(p.shape[0]), int(p.shape[1]))
                        dm = dev_map.get(dk)
                        if dm is None:
                            dm = ([p], [buf], {shape_hw: ([p], [buf])})
                            dev_map[dk] = dm
                        else:
                            dm[0].append(p)
                            dm[1].append(buf)
                            sb = dm[2].get(shape_hw)
                            if sb is None:
                                dm[2][shape_hw] = ([p], [buf])
                            else:
                                sb[0].append(p)
                                sb[1].append(buf)
                    dev_plan = [
                        (
                            all_ps,
                            all_bufs,
                            [(h, w, bps, bbufs) for (h, w), (bps, bbufs) in sbs.items()],
                        )
                        for all_ps, all_bufs, sbs in dev_map.values()
                    ]
                    self._static_group_cache[gid] = (sig, dev_plan)
                else:
                    dev_plan = cached[1]

                for all_ps, all_bufs, shape_buckets_plan in dev_plan:
                    all_gs = [p.grad for p in all_ps]
                    torch._foreach_lerp_(all_bufs, all_gs, 1.0 - momentum)
                    if wd != 0.0:
                        torch._foreach_mul_(all_ps, 1.0 - lr * wd)
                    for h, w, ps, bufs in shape_buckets_plan:
                        if nesterov:
                            gs = [p.grad for p in ps]
                            if cautious:
                                updates = torch._foreach_lerp(gs, bufs, momentum)
                            else:
                                torch._foreach_lerp_(gs, bufs, momentum)
                                updates = gs
                        else:
                            updates = bufs
                        x = torch.empty((len(updates), h, w), dtype=torch.bfloat16, device=ps[0].device)
                        torch.stack(updates, dim=0, out=x)
                        transposed = h > w
                        if transposed:
                            x = x.transpose(1, 2)
                        x = self._ns_fn(x, a, b, c, eps, ns_steps)
                        if transposed:
                            x = x.transpose(1, 2)
                        if cautious:
                            raw_g = torch.stack([p.grad for p in ps], dim=0).to(dtype=x.dtype)
                            c_mask = (x * raw_g > 0).to(dtype=x.dtype)
                            c_scale = c_mask.mean(dim=(-2, -1), keepdim=True).clamp(min=0.1)
                            x = x * (c_mask / c_scale)
                        ortho_list = list(x.unbind(0))
                        adj_lr = _muon_adjust_lr(lr, adjust_lr_fn, ps[0].shape)
                        torch._foreach_add_(ps, ortho_list, alpha=-adj_lr)
                continue

            # Dynamic fallback when some parameters have grad=None
            dev_groups: Dict[
                Tuple[torch.dtype, torch.device],
                Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[Tuple[int, int]]],
            ] = {}
            for p in g_params:
                grad = p.grad
                if grad is None:
                    continue
                if grad.ndim != 2:
                    raise ValueError(f"BatchedMuon gradient must be 2D, got {tuple(grad.shape)}")
                state = self.state[p]
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = torch.zeros_like(p)
                    state["momentum_buffer"] = buf
                dk = (p.dtype, p.device)
                shape_hw = (int(p.shape[0]), int(p.shape[1]))
                dg = dev_groups.get(dk)
                if dg is None:
                    dev_groups[dk] = ([p], [grad], [buf], [shape_hw])
                else:
                    dg[0].append(p)
                    dg[1].append(grad)
                    dg[2].append(buf)
                    dg[3].append(shape_hw)

            for _, (all_ps, all_gs, all_bufs, all_shapes) in dev_groups.items():
                torch._foreach_lerp_(all_bufs, all_gs, 1.0 - momentum)
                if wd != 0.0:
                    torch._foreach_mul_(all_ps, 1.0 - lr * wd)

                shape_buckets: Dict[
                    Tuple[int, int],
                    Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]],
                ] = {}
                for p, g, buf, shape_hw in zip(all_ps, all_gs, all_bufs, all_shapes):
                    sb = shape_buckets.get(shape_hw)
                    if sb is None:
                        shape_buckets[shape_hw] = ([p], [g], [buf])
                    else:
                        sb[0].append(p)
                        sb[1].append(g)
                        sb[2].append(buf)

                for (h, w), (ps, gs, bufs) in shape_buckets.items():
                    if nesterov:
                        if cautious:
                            updates = torch._foreach_lerp(gs, bufs, momentum)
                        else:
                            torch._foreach_lerp_(gs, bufs, momentum)
                            updates = gs
                    else:
                        updates = bufs
                    x = torch.empty((len(updates), h, w), dtype=torch.bfloat16, device=ps[0].device)
                    torch.stack(updates, dim=0, out=x)
                    transposed = h > w
                    if transposed:
                        x = x.transpose(1, 2)
                    x = self._ns_fn(x, a, b, c, eps, ns_steps)
                    if transposed:
                        x = x.transpose(1, 2)
                    if cautious:
                        raw_g = torch.stack([p.grad for p in ps], dim=0).to(dtype=x.dtype)
                        c_mask = (x * raw_g > 0).to(dtype=x.dtype)
                        c_scale = c_mask.mean(dim=(-2, -1), keepdim=True).clamp(min=0.1)
                        x = x * (c_mask / c_scale)
                    ortho_list = list(x.unbind(0))
                    adj_lr = _muon_adjust_lr(lr, adjust_lr_fn, ps[0].shape)
                    torch._foreach_add_(ps, ortho_list, alpha=-adj_lr)

        return loss


class HybridOptimizerV2:
    """Unified wrapper over ``Muon + AdamW`` (or pure ``AdamW`` fallback)."""

    def __init__(
        self,
        optimizers: Sequence[Tuple[torch.optim.Optimizer, float]],
        mode: str,
        muon_param_names: Sequence[str] = (),
        adamw_param_names: Sequence[str] = (),
        no_decay_param_names: Sequence[str] = (),
    ) -> None:
        self._opts: List[Tuple[torch.optim.Optimizer, float]] = list(optimizers)
        self.mode = mode
        self.muon_param_names = list(muon_param_names)
        self.adamw_param_names = list(adamw_param_names)
        self.no_decay_param_names = list(no_decay_param_names)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt, _ in self._opts:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt, _ in self._opts:
            opt.step()

    def set_lr(self, lr_scale: float) -> None:
        """Set each optimizer's LR to ``base_lr * lr_scale * pg.get('lr_scale', 1.0)``."""
        s = float(lr_scale)
        for opt, base_lr in self._opts:
            for pg in opt.param_groups:
                pg["lr"] = base_lr * s * float(pg.get("lr_scale", 1.0))

    def set_muon_weight_decay(self, wd: float) -> None:
        """Update decoupled weight decay on any Muon sub-optimizer param groups."""
        w = float(wd)
        for idx, (opt, _) in enumerate(self._opts):
            if self._opt_norm_key(idx, opt) == "grad_norm_muon":
                for pg in opt.param_groups:
                    pg["weight_decay"] = w

    def _opt_norm_key(self, idx: int, opt: torch.optim.Optimizer) -> str:
        if isinstance(opt, BatchedMuon) or type(opt).__name__ == "Muon":
            return "grad_norm_muon"
        if isinstance(opt, (torch.optim.AdamW, torch.optim.Adam)):
            return "grad_norm_adamw"
        if self.mode == "muon+adamw" and idx == 0:
            return "grad_norm_muon"
        return f"grad_norm_{type(opt).__name__.lower()}_{idx}"

    def clip_grad_norm_tensors_(
        self,
        max_norm: float,
        muon_max_norm: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Decoupled gradient clipping returning on-device scalar tensors (zero GPU->CPU sync).

        Because Muon is Frobenius-scale-invariant, joint clipping lets 2D Transformer spikes
        shrink AdamW's effective step on backbone/embeddings/lm_head while leaving Muon untouched.
        """
        norms: Dict[str, torch.Tensor] = {}
        adamw_limit = float(max_norm)
        muon_limit = float(max_norm) if muon_max_norm is None else float(muon_max_norm)
        if adamw_limit <= 0.0 and muon_limit <= 0.0:
            return norms
        for idx, (opt, _) in enumerate(self._opts):
            key = self._opt_norm_key(idx, opt)
            if key in norms:
                key = f"{key}_{idx}"
            is_muon = key.startswith("grad_norm_muon")
            limit = muon_limit if is_muon else adamw_limit
            if limit <= 0.0:
                continue
            params = [
                p
                for pg in opt.param_groups
                for p in pg["params"]
                if p.requires_grad and p.grad is not None
            ]
            if params:
                gn = torch.nn.utils.clip_grad_norm_(params, limit)
                norms[key] = gn.detach()
        return norms

    def clip_grad_norm_(
        self,
        max_norm: float,
        muon_max_norm: Optional[float] = None,
    ) -> Dict[str, float]:
        """Decoupled gradient clipping: clip each sub-optimizer (Muon vs AdamW) independently."""
        return {
            k: float(v.item())
            for k, v in self.clip_grad_norm_tensors_(max_norm, muon_max_norm=muon_max_norm).items()
        }

    @property
    def muon_base_lr(self) -> Optional[float]:
        for idx, (opt, base_lr) in enumerate(self._opts):
            if self._opt_norm_key(idx, opt) == "grad_norm_muon":
                return float(base_lr)
        return None

    @property
    def adamw_base_lr(self) -> Optional[float]:
        for idx, (opt, base_lr) in enumerate(self._opts):
            if self._opt_norm_key(idx, opt) == "grad_norm_adamw":
                return float(base_lr)
        return None

    @property
    def optimizers(self) -> List[torch.optim.Optimizer]:
        """Return underlying torch optimizers for checkpoint save/resume."""
        return [opt for opt, _ in self._opts]


def _restore_optimizer_states_preserving_lr_scale(
    optimizers: Sequence[torch.optim.Optimizer],
    saved_opt_states: Sequence[Dict[str, Any]],
) -> None:
    """Restore optimizer state dicts while preserving current ``lr_scale`` on every param group.

    ``torch.optim.Optimizer.load_state_dict()`` overwrites custom param-group keys like
    ``lr_scale`` (used by ``--pos2d-lr-scale``) with whatever was stored in the checkpoint.
    Snapshotting and restoring ``lr_scale`` keeps CLI-configured LR multipliers intact on ``--resume``.
    """
    for o_inst, o_sd in zip(optimizers, saved_opt_states):
        saved_lr_scales = [pg.get("lr_scale", 1.0) for pg in o_inst.param_groups]
        o_inst.load_state_dict(o_sd)
        for pg, sc in zip(o_inst.param_groups, saved_lr_scales):
            pg["lr_scale"] = sc


def _clean_param_name(name: str) -> str:
    clean_name = name
    changed = True
    while changed:
        changed = False
        for _pfx in ("_orig_mod.", "module.", "base."):
            if clean_name.startswith(_pfx):
                clean_name = clean_name[len(_pfx):]
                changed = True
    return clean_name


def _param_layer_lr_scale(
    name: str,
    *,
    pos2d_lr_scale: float = 1.0,
    backbone_lr_scale: float = 1.0,
    encoder_lr_scale: float = 1.0,
    early_dec_lr_scale: float = 1.0,
    n_dec_layers: int = 0,
) -> float:
    """Resolve discriminative layer-wise LR multiplier for a parameter name."""
    clean = _clean_param_name(name)
    if pos2d_lr_scale != 1.0 and _is_pos2d_proj_param(clean):
        return float(pos2d_lr_scale)
    if backbone_lr_scale != 1.0 and clean.startswith("backbone."):
        return float(backbone_lr_scale)
    if encoder_lr_scale != 1.0 and clean.startswith(("encoder.", "deepstack_fusions.")):
        return float(encoder_lr_scale)
    if early_dec_lr_scale != 1.0 and clean.startswith("dec_layers."):
        parts = clean.split(".")
        if len(parts) >= 2 and parts[1].isdigit():
            layer_idx = int(parts[1])
            half = max(1, int(n_dec_layers) // 2) if n_dec_layers > 0 else 1
            if layer_idx < half:
                return float(early_dec_lr_scale)
    return 1.0


@torch.no_grad()
def clamp_lm_head_spectral_norm_(
    model: nn.Module,
    max_sigma: float = 25.0,
    n_iters: int = 1,
) -> Optional[torch.Tensor]:
    """1-step power-iteration spectral-norm clamp on ``lm_head.weight`` (<0.05ms, zero GPU->CPU sync)."""
    cap = float(max_sigma)
    if cap <= 0.0:
        return None
    raw_m = model._orig_mod if hasattr(model, "_orig_mod") else model
    raw_m = raw_m.module if hasattr(raw_m, "module") else raw_m
    lm_head = getattr(raw_m, "lm_head", None)
    if lm_head is None or not hasattr(lm_head, "weight") or lm_head.weight is None:
        return None
    w = lm_head.weight
    if w.ndim != 2 or w.numel() == 0:
        return None
    w_f = w.detach().float()
    u = getattr(lm_head, "_spec_norm_u", None)
    if (
        not isinstance(u, torch.Tensor)
        or u.shape != (w_f.shape[0],)
        or u.device != w_f.device
    ):
        u = F.normalize(w_f.norm(dim=1).clamp(min=1e-6), dim=0, eps=1e-12)
    v = torch.empty(w_f.shape[1], device=w_f.device, dtype=torch.float32)
    for _ in range(max(1, int(n_iters))):
        v = F.normalize(torch.mv(w_f.t(), u), dim=0, eps=1e-12)
        u = F.normalize(torch.mv(w_f, v), dim=0, eps=1e-12)
    lm_head._spec_norm_u = u
    sigma_t = torch.dot(u, torch.mv(w_f, v))
    scale_t = torch.clamp(cap / sigma_t.clamp(min=1e-12), max=1.0).to(dtype=w.dtype)
    w.mul_(scale_t)
    return sigma_t


def compute_muon_wd_for_step(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_wd: float,
    cooldown_wd: float = 0.005,
    schedule: str = "wsd",
    wsd_decay_frac: float = 0.25,
) -> float:
    """Linearly anneal Muon decoupled weight decay during WSD cooldown (e.g. 0.03 -> 0.005)."""
    bw = float(base_wd)
    cw = float(cooldown_wd)
    if cw < 0.0 or str(schedule).lower() != "wsd":
        return bw
    decay_start, decay_steps = wsd_decay_bounds(total_steps, warmup_steps, wsd_decay_frac)
    if decay_steps <= 0 or int(step) <= decay_start:
        return bw
    frac = min(1.0, max(0.0, float(int(step) - decay_start) / float(decay_steps)))
    return bw + frac * (cw - bw)


def compute_aux_cooldown_scales(
    step: int,
    total_steps: int,
    warmup_steps: int,
    *,
    schedule: str = "wsd",
    wsd_decay_frac: float = 0.25,
    enabled: bool = True,
) -> Tuple[float, float]:
    """Return ``(sys_aux_scale, text_aux_scale)`` for WSD cooldown decay.

    Linearly decays ``sys_y`` / ``sys_count`` to ``0.1x`` across the WSD cooldown
    window so late steps focus on primary notation CE, while keeping ``text_aux``
    / ``text_gate`` locked at ``1.0x`` (iter32 forensic fix: decaying ``text_aux``
    to ``0.2x`` during WSD cooldown starved lyric/expression text learning).
    """
    if (not enabled) or str(schedule).lower() != "wsd":
        return 1.0, 1.0
    decay_start, decay_steps = wsd_decay_bounds(total_steps, warmup_steps, wsd_decay_frac)
    if decay_steps <= 0 or int(step) <= decay_start:
        return 1.0, 1.0
    frac = min(1.0, max(0.0, float(int(step) - decay_start) / float(decay_steps)))
    sys_scale = 1.0 + frac * (0.1 - 1.0)
    text_scale = 1.0
    return sys_scale, text_scale


def build_optimizer_v2(
    model: nn.Module,
    optimizer_name: str = "muon",
    lr: float = 3e-4,
    muon_lr: Optional[float] = None,
    weight_decay: float = 0.04,
    muon_weight_decay: Optional[float] = 0.03,
    adamw_beta2: float = 0.98,
    device_type: str = "cpu",
    allow_cpu_muon: bool = False,
    no_decay_1d: bool = True,
    compile_muon_ns: bool = False,
    pos2d_lr_scale: float = 1.0,
    cautious_muon: bool = True,
    lm_head_weight_decay: Optional[float] = None,
    backbone_lr_scale: float = 1.0,
    encoder_lr_scale: float = 1.0,
    early_dec_lr_scale: float = 1.0,
    backbone_weight_decay: Optional[float] = None,
) -> HybridOptimizerV2:
    """Build ``BatchedMuon`` (2D Transformer matrices) + ``AdamW`` (rest).

    On CUDA with ``optimizer_name="muon"``, uses ``BatchedMuon(
    adjust_lr_fn="match_rms_adamw", momentum=0.95, nesterov=True, ns_steps=5,
    weight_decay=muon_weight_decay, cautious=cautious_muon)`` plus ``AdamW(
    betas=(0.9, adamw_beta2), fused=True)``. Cleanly falls back to ``AdamW`` on
    CPU (unless ``allow_cpu_muon=True``) or when ``optimizer_name="adamw"``.
    Supports discriminative layer-wise LR scales (``pos2d_lr_scale``,
    ``backbone_lr_scale``, ``encoder_lr_scale``, ``early_dec_lr_scale``) and
    targeted weight decays (``lm_head_weight_decay``, ``backbone_weight_decay``).
    """
    pos2d_scale = float(pos2d_lr_scale)
    bb_scale = float(backbone_lr_scale)
    enc_scale = float(encoder_lr_scale)
    edec_scale = float(early_dec_lr_scale)
    for _lbl, _val in (
        ("pos2d_lr_scale", pos2d_scale),
        ("backbone_lr_scale", bb_scale),
        ("encoder_lr_scale", enc_scale),
        ("early_dec_lr_scale", edec_scale),
    ):
        if _val < 0.0:
            raise ValueError(f"{_lbl} must be >= 0.0, got {_val}")
    eff_adamw_beta2 = float(adamw_beta2)
    if not (0.0 <= eff_adamw_beta2 < 1.0):
        raise ValueError(f"adamw_beta2 must be in [0.0, 1.0), got {eff_adamw_beta2}")
    eff_muon_wd = float(weight_decay) if muon_weight_decay is None else float(muon_weight_decay)
    if eff_muon_wd < 0.0:
        raise ValueError(f"muon_weight_decay must be >= 0.0, got {eff_muon_wd}")
    eff_lm_head_wd: Optional[float] = None if lm_head_weight_decay is None else float(lm_head_weight_decay)
    if eff_lm_head_wd is not None and eff_lm_head_wd < 0.0:
        raise ValueError(f"lm_head_weight_decay must be >= 0.0, got {eff_lm_head_wd}")
    eff_bb_wd: Optional[float] = None if backbone_weight_decay is None else float(backbone_weight_decay)
    if eff_bb_wd is not None and eff_bb_wd < 0.0:
        raise ValueError(f"backbone_weight_decay must be >= 0.0, got {eff_bb_wd}")

    raw_m = model._orig_mod if hasattr(model, "_orig_mod") else model
    dec_layers_attr = getattr(raw_m, "dec_layers", None)
    n_dec_layers = len(dec_layers_attr) if dec_layers_attr is not None else 0
    has_lr_scaling = any(s != 1.0 for s in (pos2d_scale, bb_scale, enc_scale, edec_scale))

    muon_named, adamw_named = partition_muon_adamw_params(model)
    muon_params = [p for _, p in muon_named]
    muon_names = [n for n, _ in muon_named]
    adamw_names = [n for n, _ in adamw_named]

    def _build_adamw_groups(
        named_params: Sequence[Tuple[str, nn.Parameter]],
        cur_lr: float,
    ) -> Tuple[Any, List[str]]:
        stage1_frozen = bool(getattr(model, "_stage1_frozen_slices", None))
        has_custom_wd = (eff_lm_head_wd is not None and eff_lm_head_wd != float(weight_decay)) or (
            eff_bb_wd is not None and eff_bb_wd != float(weight_decay)
        )
        has_diff_hparams = any(is_diff_hparam_key(n) for n, _ in named_params)
        if (not no_decay_1d) and (not stage1_frozen) and (not has_lr_scaling) and (not has_custom_wd) and (not has_diff_hparams):
            return [p for _, p in named_params], []
        buckets: Dict[Tuple[float, float], List[nn.Parameter]] = {}
        nodecay_names: List[str] = []
        for n, p in named_params:
            clean = _clean_param_name(n)
            is_stage1_exempt = stage1_frozen and (
                clean in ("tok_emb.weight", "lm_head.weight", "lm_head.bias")
                or clean.endswith("register_tokens")
            )
            is_nd = is_diff_hparam_key(n) or (no_decay_1d and _is_no_decay_param(n, p)) or is_stage1_exempt
            if is_nd:
                nodecay_names.append(n)
                p_wd = 0.0
            elif eff_lm_head_wd is not None and clean == "lm_head.weight":
                p_wd = eff_lm_head_wd
            elif eff_bb_wd is not None and clean.startswith("backbone."):
                p_wd = eff_bb_wd
            else:
                p_wd = float(weight_decay)
            p_lrs = _param_layer_lr_scale(
                n,
                pos2d_lr_scale=pos2d_scale,
                backbone_lr_scale=bb_scale,
                encoder_lr_scale=enc_scale,
                early_dec_lr_scale=edec_scale,
                n_dec_layers=n_dec_layers,
            )
            buckets.setdefault((p_lrs, p_wd), []).append(p)
        groups: List[Dict[str, Any]] = []
        for (p_lrs, p_wd), plist in buckets.items():
            g: Dict[str, Any] = {"params": plist, "weight_decay": float(p_wd)}
            if has_lr_scaling:
                g["lr"] = float(cur_lr) * float(p_lrs)
                g["lr_scale"] = float(p_lrs)
            groups.append(g)
        return groups, nodecay_names

    def _build_muon_groups(
        named_params: Sequence[Tuple[str, nn.Parameter]],
        cur_lr: float,
    ) -> Any:
        if not has_lr_scaling:
            return [p for _, p in named_params]
        buckets: Dict[float, List[nn.Parameter]] = {}
        for n, p in named_params:
            p_lrs = _param_layer_lr_scale(
                n,
                pos2d_lr_scale=pos2d_scale,
                backbone_lr_scale=bb_scale,
                encoder_lr_scale=enc_scale,
                early_dec_lr_scale=edec_scale,
                n_dec_layers=n_dec_layers,
            )
            buckets.setdefault(p_lrs, []).append(p)
        return [
            {
                "params": plist,
                "lr": float(cur_lr) * float(p_lrs),
                "lr_scale": float(p_lrs),
            }
            for p_lrs, plist in buckets.items()
        ]

    def _make_adamw(param_or_groups: Any, cur_lr: float) -> torch.optim.Optimizer:
        adamw_betas = (0.9, eff_adamw_beta2)
        if device_type == "cuda":
            try:
                return torch.optim.AdamW(
                    param_or_groups,
                    lr=cur_lr,
                    betas=adamw_betas,
                    weight_decay=weight_decay,
                    fused=True,
                )
            except (RuntimeError, TypeError):
                pass
        return torch.optim.AdamW(
            param_or_groups,
            lr=cur_lr,
            betas=adamw_betas,
            weight_decay=weight_decay,
        )

    want_muon = (
        str(optimizer_name).strip().lower() == "muon"
        and (device_type == "cuda" or allow_cpu_muon)
        and len(muon_params) > 0
    )
    if want_muon:
        eff_muon_lr = float(muon_lr) if muon_lr is not None else float(lr)
        try:
            muon_param_groups = _build_muon_groups(muon_named, eff_muon_lr)
            opt_muon = BatchedMuon(
                muon_param_groups,
                lr=eff_muon_lr,
                weight_decay=eff_muon_wd,
                momentum=0.95,
                nesterov=True,
                ns_steps=5,
                adjust_lr_fn="match_rms_adamw",
                compile_ns=bool(compile_muon_ns and device_type == "cuda"),
                cautious=bool(cautious_muon),
            )
            opts: List[Tuple[torch.optim.Optimizer, float]] = [(opt_muon, eff_muon_lr)]
            nodecay_names: List[str] = []
            if adamw_named:
                adamw_groups, nodecay_names = _build_adamw_groups(adamw_named, float(lr))
                opts.append((_make_adamw(adamw_groups, float(lr)), float(lr)))
            return HybridOptimizerV2(
                opts,
                mode="muon+adamw",
                muon_param_names=muon_names,
                adamw_param_names=adamw_names,
                no_decay_param_names=nodecay_names,
            )
        except (RuntimeError, TypeError):
            pass

    all_named = list(muon_named) + list(adamw_named)
    all_groups, all_nodecay = _build_adamw_groups(all_named, float(lr))
    return HybridOptimizerV2(
        [(_make_adamw(all_groups, float(lr)), float(lr))],
        mode="adamw",
        muon_param_names=[],
        adamw_param_names=muon_names + adamw_names,
        no_decay_param_names=all_nodecay,
    )


# ---------------------------------------------------------------------------
# 4. Atomic 5-Min Autosave & Checkpoint Helpers
# ---------------------------------------------------------------------------
# Model iteration stamping (every model change increments the iteration number)


def _stamp_iteration(
    payload: Dict[str, Any], cfg: UniOMRv2Config, preset: str = ""
) -> Dict[str, Any]:
    """Stamp model ``iteration`` (+ preset name) into a checkpoint payload, in place."""
    payload["iteration"] = int(getattr(cfg, "iteration", 0) or 0)
    payload["preset"] = str(preset or "")
    return payload


def _ckpt_iteration(ckpt: Any) -> int:
    """Read the stamped iteration from a checkpoint (top-level or nested cfg)."""
    if not isinstance(ckpt, dict):
        return 0
    top = ckpt.get("iteration", 0) or 0
    if int(top) != 0:
        return int(top)
    for key in ("cfg", "config"):
        nested = ckpt.get(key)
        if isinstance(nested, dict) and int(nested.get("iteration", 0) or 0) != 0:
            return int(nested["iteration"])
    return 0


def check_iteration_compatible(
    ckpt: Any,
    cfg: UniOMRv2Config,
    *,
    context: str,
    warm_start: bool = False,
) -> int:
    """Enforce the iteration-number rule on checkpoint loads; return ckpt iteration.

    Exact continuation (``--resume``) requires a match whenever both sides are
    stamped; cross-iteration continuation must warm-start via ``--init-from``
    instead. Unstamped legacy checkpoints warn and proceed (backward compatible).
    """
    have = int(getattr(cfg, "iteration", 0) or 0)
    got = _ckpt_iteration(ckpt)
    if got == 0:
        print(
            f"[WARN] {context}: checkpoint carries no iteration stamp (legacy); proceeding",
            flush=True,
        )
        return 0
    if have != 0 and got != have and not warm_start:
        raise RuntimeError(
            f"{context}: iteration mismatch (checkpoint={got}, current model={have}). "
            "Every model change increments the iteration number: resume only within "
            "the same iteration, or warm-start across iterations with --init-from."
        )
    if have != 0 and got != have:
        print(
            f"[UniOMRv2 {context}] cross-iteration warm-start: "
            f"ckpt iteration={got} -> model iteration={have}",
            flush=True,
        )
    return got


def check_preset_compatible(
    ckpt: Any,
    preset: str,
    *,
    context: str,
    warm_start: bool = False,
) -> str:
    """Compare the checkpoint's stamped ``preset`` with the current ``--preset``.

    Raises on ``--resume`` (``warm_start=False``) only when BOTH are stamped and
    differ; warm-starts (``--init-from``) and legacy/unstamped sides stay
    permissive. Returns the (normalized) stamped checkpoint preset or ``""``.
    """
    got = str(ckpt.get("preset", "") or "").strip().lower() if isinstance(ckpt, dict) else ""
    have = str(preset or "").strip().lower()
    if got and have and got != have:
        if not warm_start:
            raise RuntimeError(
                f"{context}: preset mismatch (checkpoint={got!r}, current --preset={have!r}). "
                "Resume with the same --preset, or warm-start with --init-from."
            )
        print(f"[UniOMRv2 {context}] cross-preset warm-start: {got} -> {have}", flush=True)
    return got


def _lazy_import_prelaunch_gates() -> Optional[Any]:
    """Lazily import ``prelaunch_gates`` (returns ``None`` if unavailable)."""
    this_dir = str(Path(__file__).resolve().parent)
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)
    try:
        import prelaunch_gates  # type: ignore

        return prelaunch_gates
    except ImportError:
        return None


def _run_inprocess_canary_hook(
    *,
    model: nn.Module,
    cfg: Any,
    manifest_path: Union[str, Path],
    device: torch.device,
    step: int,
    tag: str = "sft",
    canary_root: Optional[Union[str, Path]] = None,
    out_dir: Optional[Path] = None,
    dry_run: bool = False,
    amp_dtype: Optional[torch.dtype] = None,
    max_dim: int = 1280,
    max_new_tokens: int = 2560,
    gpu_ema: Optional[Any] = None,
    qat_ctrl: Optional[Any] = None,
    opt: Optional[Any] = None,
    pg_mod: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """Run OMR-only EMA in-process canary via ``prelaunch_gates.run_internal_canary12``."""
    if opt is not None:
        opt.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    was_training = bool(model.training)
    eff_pg = pg_mod if pg_mod is not None else _lazy_import_prelaunch_gates()
    _compiler_mod = getattr(torch, "compiler", None)
    _eager_ctx = (
        _compiler_mod.set_stance("force_eager")
        if (_compiler_mod is not None and hasattr(_compiler_mod, "set_stance"))
        else contextlib.nullcontext()
    )
    _ema_ctx = (
        gpu_ema.swap_into(model, qat_ctrl=qat_ctrl)
        if gpu_ema is not None
        else contextlib.nullcontext()
    )

    try:
        with _ema_ctx, _eager_ctx, torch.inference_mode():
            model.eval()
            manifest_str = str(manifest_path or "").strip()
            manifest_p = Path(manifest_str) if manifest_str else Path("")
            if (
                manifest_str == "tmp-train/mvd/internal_canary12.jsonl"
                and (not manifest_p.is_file())
                and (_THIS_DIR / "internal_canary12.jsonl").is_file()
            ):
                manifest_p = _THIS_DIR / "internal_canary12.jsonl"

            canary_fn = (
                getattr(eff_pg, "run_internal_canary12", None)
                if eff_pg is not None
                else None
            )
            if not manifest_str or (not manifest_p.is_file()):
                print(
                    f"[Meta-Guardrails Canary | {tag} @ step {step}] "
                    f"canary manifest absent ({manifest_str or '<empty>'}); skipping in-process canary.",
                    flush=True,
                )
                return None
            if canary_fn is None:
                print(
                    f"[Meta-Guardrails Canary | {tag} @ step {step}] "
                    f"in-process canary runner not yet installed; EMA swap + eager/inference_mode verified.",
                    flush=True,
                )
                return None

            use_bf_tok = (
                bool(getattr(cfg, "bekern_full", False))
                or bekern_full.is_bekern_full_vocab_size(int(getattr(cfg, "vocab_size", VOCAB_SIZE)))
            )
            tok_arg = bekern_full if use_bf_tok else None
            out_json_path = (
                (out_dir / "canary12_results.jsonl")
                if (out_dir is not None and not dry_run)
                else None
            )
            try:
                res = canary_fn(
                    model,
                    tok_arg,
                    manifest_p,
                    device,
                    max_new_tokens=int(max_new_tokens),
                    out_json=out_json_path,
                    canary_root=canary_root,
                    amp_dtype=amp_dtype,
                    max_dim=int(max_dim),
                    step=int(step),
                    tag=str(tag),
                )
            except FileNotFoundError as exc:
                print(
                    f"[Meta-Guardrails Canary | {tag} @ step {step}] "
                    f"canary images unavailable on this host ({exc}); skipping in-process canary.",
                    flush=True,
                )
                return None

            passed = bool(res.get("passed", True))
            print(
                f"[Meta-Guardrails Canary | {tag} @ step {step}] "
                f"status={'PASS' if passed else 'FAIL'} | "
                f"norm_edit_sim={float(res.get('norm_edit_sim', 0.0)):.4f} | "
                f"zero_bar={float(res.get('zero_bar_rate', 0.0)):.2%} | "
                f"nc_pass={float(res.get('nc_pass_rate', 1.0)):.2%} | "
                f"loop={float(res.get('repeat_loop_rate', 0.0)):.2%} | "
                f"mean_len={float(res.get('mean_len', 0.0)):.1f} | "
                f"elapsed={float(res.get('elapsed_sec', 0.0)):.2f}s"
                + (f" | reason={res.get('reason')}" if not passed else ""),
                flush=True,
            )
            if not passed:
                err_cls = (
                    getattr(eff_pg, "CircuitBreakerTripped", RuntimeError)
                    if eff_pg is not None
                    else RuntimeError
                )
                raise err_cls(
                    f"[Meta-Guardrails Canary | {tag} @ step {step}] ABORT: "
                    f"{res.get('reason', 'red-flag threshold tripped')}"
                )
            return res
    finally:
        model.train(was_training)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)


def _check_payload_tensors_finite_fallback(obj: Any, prefix: str = "") -> None:
    """Inline fallback finiteness guard when ``prelaunch_gates`` is not yet importable."""
    if isinstance(obj, torch.Tensor):
        if (obj.is_floating_point() or obj.is_complex()) and not bool(torch.isfinite(obj).all().item()):
            loc = prefix or "<tensor>"
            raise RuntimeError(
                f"Refusing to save checkpoint: non-finite tensor detected at {loc} "
                f"(shape={tuple(obj.shape)}, dtype={obj.dtype})."
            )
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _check_payload_tensors_finite_fallback(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_payload_tensors_finite_fallback(v, f"{prefix}[{i}]")


def atomic_save_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    """Atomically save a PyTorch checkpoint via ``.tmp`` -> ``os.replace``.

    Refuses to write (raising ``RuntimeError`` / ``PrelaunchGateError``) if any
    floating-point tensor in ``payload`` contains NaN or Inf so a corrupted step
    can never overwrite a healthy checkpoint on disk.
    """
    _pg = _lazy_import_prelaunch_gates()
    if _pg is not None and hasattr(_pg, "check_tensors_finite"):
        _pg.check_tensors_finite(payload)
    else:
        _check_payload_tensors_finite_fallback(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(payload, str(tmp_path))
    os.replace(tmp_path, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write JSON via ``.tmp`` -> ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _append_jsonl_rows(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    """Append compact JSONL rows (O(delta), avoids O(N^2) full-log rewrites during training)."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(buf)


def _load_train_log_history(out_dir: Path, max_step: int) -> List[Dict[str, Any]]:
    """Load training history up to ``max_step`` from ``train_log.jsonl`` (preferred) or legacy ``train_log.json``."""
    jsonl_path = out_dir / "train_log.jsonl"
    if jsonl_path.is_file():
        rows: List[Dict[str, Any]] = []
        try:
            with jsonl_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                    except json.JSONDecodeError:
                        # Tolerate a partially-written trailing line after an abrupt crash.
                        continue
                    if isinstance(obj, dict) and int(obj.get("step", 0)) <= max_step:
                        rows.append(obj)
            return rows
        except Exception:
            pass
    json_path = out_dir / "train_log.json"
    if json_path.is_file():
        try:
            loaded_hist = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(loaded_hist, list):
                return [r for r in loaded_hist if isinstance(r, dict) and int(r.get("step", 0)) <= max_step]
        except Exception:
            pass
    return []


def _capture_rng_state() -> Dict[str, Any]:
    """Capture Python, NumPy, torch CPU, and torch CUDA RNG state using weights_only-safe primitives."""
    np_st = np.random.get_state()
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": [str(np_st[0]), np_st[1].tolist(), int(np_st[2]), int(np_st[3]), float(np_st[4])],
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        try:
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
        except Exception:
            pass
    return state


def _restore_rng_state(rng_state: Optional[Dict[str, Any]]) -> None:
    """Restore Python, NumPy, torch CPU, and torch CUDA RNG state saved by ``_capture_rng_state``."""
    if not isinstance(rng_state, dict):
        return
    py_st = rng_state.get("python")
    if py_st is not None:
        try:
            random.setstate(py_st)
        except Exception:
            pass
    np_st = rng_state.get("numpy")
    if isinstance(np_st, (list, tuple)) and len(np_st) == 5:
        try:
            np.random.set_state(
                (str(np_st[0]), np.asarray(np_st[1], dtype=np.uint32), int(np_st[2]), int(np_st[3]), float(np_st[4]))
            )
        except Exception:
            pass
    t_cpu = rng_state.get("torch_cpu")
    if isinstance(t_cpu, torch.Tensor):
        try:
            torch.set_rng_state(t_cpu.to(device="cpu", dtype=torch.uint8))
        except Exception:
            pass
    t_cuda = rng_state.get("torch_cuda")
    if t_cuda is not None and torch.cuda.is_available():
        try:
            cuda_states = [s.to(device="cpu", dtype=torch.uint8) for s in t_cuda]
            if len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_states)
            elif cuda_states:
                torch.cuda.set_rng_state(cuda_states[0])
        except Exception:
            pass


def parse_ema_milestone_steps(spec: str) -> set[int]:
    """Parse comma-separated global step integers for permanent EMA milestones."""
    out: set[int] = set()
    raw = str(spec or "").strip()
    if not raw:
        return out
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        val = int(tok)
        if val > 0:
            out.add(val)
    return out


def _snapshot_to_cpu(obj: Any) -> Any:
    """Recursively snapshot tensors to independent CPU copies for safe async serialization.

    Uses plain ``t.to(device="cpu", copy=True)`` (no per-tensor ``pin_memory=True``) to avoid
    ephemeral ``cudaHostAlloc`` driver stalls and pinned-RAM spikes during background autosaves.
    """
    def _rec(x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            return x.detach().to(device="cpu", copy=True)
        if isinstance(x, dict):
            return {k: _rec(v) for k, v in x.items()}
        if isinstance(x, list):
            return [_rec(v) for v in x]
        if isinstance(x, tuple):
            return tuple(_rec(v) for v in x)
        return x

    return _rec(obj)


def _snapshot_ema_state_dict(
    gpu_ema: GPUEmaShadow,
    model: UniOMRv2Net,
    *,
    copy_cpu_tensors: bool = False,
) -> Dict[str, torch.Tensor]:
    """Return a CPU state_dict for ``gpu_ema`` without duplicating CUDA-sourced copies."""
    shadow = getattr(gpu_ema, "shadow", None)
    if copy_cpu_tensors and isinstance(shadow, dict):
        return _snapshot_to_cpu(shadow)
    ema_sd = gpu_ema.cpu_state_dict(model)
    if copy_cpu_tensors:
        # Only copy tensors that were already on CPU (CUDA tensors from cpu_state_dict are fresh).
        src_map = shadow if isinstance(shadow, dict) else ema_sd
        if any(isinstance(v, torch.Tensor) and v.device.type == "cpu" for v in src_map.values()):
            ema_sd = {
                k: (v.detach().to(device="cpu", copy=True) if isinstance(v, torch.Tensor) else v)
                for k, v in ema_sd.items()
            }
    return ema_sd


def _extract_guardrail_metadata(
    args: Optional[Any] = None,
    guardrail_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, bool]:
    """Return permanent escape-hatch & head-training flags recorded in every checkpoint payload (Gate 4)."""
    if guardrail_meta is not None:
        return {
            "unsafe_skip_prelaunch_gate": bool(guardrail_meta.get("unsafe_skip_prelaunch_gate", False)),
            "unsafe_skip_canary": bool(guardrail_meta.get("unsafe_skip_canary", False)),
            "allow_multi_head_bundle": bool(guardrail_meta.get("allow_multi_head_bundle", False)),
            "prose_layout_trained": bool(guardrail_meta.get("prose_layout_trained", False)),
        }
    return {
        "unsafe_skip_prelaunch_gate": bool(getattr(args, "unsafe_skip_prelaunch_gate", False)),
        "unsafe_skip_canary": bool(getattr(args, "unsafe_skip_canary", False)),
        "allow_multi_head_bundle": bool(getattr(args, "allow_multi_head_bundle", False)),
        "prose_layout_trained": bool(
            getattr(args, "cotrain_prose_head", False)
            or getattr(args, "train_prose_head_only", False)
        ),
    }


def build_ema_checkpoint_payload(
    model: UniOMRv2Net,
    cfg: UniOMRv2Config,
    step: int,
    gpu_ema: Optional[GPUEmaShadow] = None,
    *,
    best_ema_ser: float = float("inf"),
    ema_decay: Optional[float] = None,
    copy_cpu_tensors: bool = False,
    preset: str = "",
    extra_fields: Optional[Mapping[str, Any]] = None,
    guardrail_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Unified EMA checkpoint payload serializer (Meta-Guardrails Gate 2.1 + Gate 4).

    Routes all 4 EMA save paths (``prepare_v2_latest_payloads``, ``prepare_v2_ema_milestone_payload``,
    ``ensure_v2_best_checkpoints``, and inline ``ema_best_payload``) through one helper so
    ``cfg``, ``config``, ``vocab``, ``ema_decay``, ``model``, iteration stamps, and
    escape-hatch metadata stay 100% consistent.
    """
    cfg_dict = asdict(cfg)
    if gpu_ema is not None:
        ema_sd = _snapshot_ema_state_dict(gpu_ema, model, copy_cpu_tensors=copy_cpu_tensors)
        decay_val = float(gpu_ema.decay) if ema_decay is None else float(ema_decay)
    else:
        ema_sd = (
            _snapshot_to_cpu(model.state_dict())
            if copy_cpu_tensors
            else {k: v.detach().cpu() for k, v in model.state_dict().items()}
        )
        decay_val = 0.0 if ema_decay is None else float(ema_decay)
    meta = _extract_guardrail_metadata(guardrail_meta=guardrail_meta)
    payload: Dict[str, Any] = {
        "cfg": cfg_dict,
        "config": cfg_dict,
        "vocab": _model_vocab_list(cfg),
        "step": int(step),
        "best_val_ser": float(best_ema_ser),
        "val_ser": float(best_ema_ser),
        "ema_decay": decay_val,
        "model": ema_sd,
        "unsafe_skip_prelaunch_gate": bool(meta["unsafe_skip_prelaunch_gate"]),
        "unsafe_skip_canary": bool(meta["unsafe_skip_canary"]),
        "allow_multi_head_bundle": bool(meta["allow_multi_head_bundle"]),
        "prose_layout_trained": bool(meta["prose_layout_trained"]),
    }
    if extra_fields:
        for k, v in extra_fields.items():
            payload[k] = v
    return _stamp_iteration(payload, cfg, preset)


def prepare_v2_latest_payloads(
    out_dir: Path,
    model: UniOMRv2Net,
    cfg: UniOMRv2Config,
    step: int,
    best_val_ser: float = float("inf"),
    gpu_ema: Optional[GPUEmaShadow] = None,
    best_ema_ser: float = float("inf"),
    opt: Optional[HybridOptimizerV2] = None,
    include_rng_state: bool = True,
    copy_cpu_tensors: bool = False,
    preset: str = "",
    online_hpo_state: Optional[Dict[str, Any]] = None,
    visual_group_dro_state: Optional[Dict[str, Any]] = None,
    guardrail_meta: Optional[Mapping[str, Any]] = None,
) -> Tuple[Path, Dict[str, Any], Optional[Path], Optional[Dict[str, Any]]]:
    """Build CPU-resident payloads for ``uni_omr_v2_latest.pt`` and optional ``uni_omr_v2_ema_latest.pt``.

    When ``copy_cpu_tensors=True`` (used for async background serialization), every tensor
    (model weights, optimizer states, EMA weights, RNG state) is cloned into an independent
    CPU copy on the calling thread so subsequent optimizer steps cannot mutate serialized data.
    """
    cfg_dict = asdict(cfg)
    meta = _extract_guardrail_metadata(guardrail_meta=guardrail_meta)
    latest_path = out_dir / "uni_omr_v2_latest.pt"
    if copy_cpu_tensors:
        model_sd = _snapshot_to_cpu(model.state_dict())
    else:
        model_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    latest_payload: Dict[str, Any] = _stamp_iteration(
        {
            "cfg": cfg_dict,
            "config": cfg_dict,
            "vocab": _model_vocab_list(cfg),
            "step": int(step),
            "best_val_ser": float(best_val_ser),
            "best_ema_ser": float(best_ema_ser),
            "warm_start_old_registers": int(getattr(model, "_warm_start_old_registers", 0)),
            "model": model_sd,
            "unsafe_skip_prelaunch_gate": bool(meta["unsafe_skip_prelaunch_gate"]),
            "unsafe_skip_canary": bool(meta["unsafe_skip_canary"]),
            "allow_multi_head_bundle": bool(meta["allow_multi_head_bundle"]),
            "prose_layout_trained": bool(meta["prose_layout_trained"]),
        },
        cfg,
        preset,
    )
    if opt is not None:
        raw_opt_states = [o.state_dict() for o in opt.optimizers]
        latest_payload["optimizer_states"] = (
            _snapshot_to_cpu(raw_opt_states) if copy_cpu_tensors else raw_opt_states
        )
        latest_payload["optimizer_mode"] = str(opt.mode)
    if include_rng_state:
        raw_rng = _capture_rng_state()
        latest_payload["rng_state"] = _snapshot_to_cpu(raw_rng) if copy_cpu_tensors else raw_rng
    if online_hpo_state is not None:
        latest_payload["online_hpo_state"] = dict(online_hpo_state)
    if visual_group_dro_state is not None:
        latest_payload["visual_group_dro_state"] = dict(visual_group_dro_state)

    ema_path: Optional[Path] = None
    ema_payload: Optional[Dict[str, Any]] = None
    if gpu_ema is not None:
        ema_path = out_dir / "uni_omr_v2_ema_latest.pt"
        ema_payload = build_ema_checkpoint_payload(
            model=model,
            cfg=cfg,
            step=step,
            gpu_ema=gpu_ema,
            best_ema_ser=best_ema_ser,
            copy_cpu_tensors=copy_cpu_tensors,
            preset=preset,
            guardrail_meta=meta,
        )
    return latest_path, latest_payload, ema_path, ema_payload


def _write_v2_latest_payloads(
    latest_path: Path,
    latest_payload: Dict[str, Any],
    ema_path: Optional[Path],
    ema_payload: Optional[Dict[str, Any]],
    log_path: Optional[Path] = None,
    log_payload: Optional[Any] = None,
) -> Tuple[Path, Optional[Path]]:
    """Atomically write prepared latest/EMA checkpoints and optional ``train_log.json``."""
    atomic_save_checkpoint(latest_path, latest_payload)
    if ema_path is not None and ema_payload is not None:
        atomic_save_checkpoint(ema_path, ema_payload)
    if log_path is not None and log_payload is not None:
        _atomic_write_json(log_path, log_payload)
    return latest_path, ema_path


def atomic_save_v2_latest(
    out_dir: Path,
    model: UniOMRv2Net,
    cfg: UniOMRv2Config,
    step: int,
    best_val_ser: float = float("inf"),
    gpu_ema: Optional[GPUEmaShadow] = None,
    best_ema_ser: float = float("inf"),
    opt: Optional[HybridOptimizerV2] = None,
    include_rng_state: bool = True,
    preset: str = "",
    online_hpo_state: Optional[Dict[str, Any]] = None,
    visual_group_dro_state: Optional[Dict[str, Any]] = None,
    guardrail_meta: Optional[Mapping[str, Any]] = None,
) -> Tuple[Path, Optional[Path]]:
    """Atomically save BOTH ``uni_omr_v2_latest.pt`` (with resume state) and ``uni_omr_v2_ema_latest.pt``."""
    latest_path, latest_payload, ema_path, ema_payload = prepare_v2_latest_payloads(
        out_dir=out_dir,
        model=model,
        cfg=cfg,
        step=step,
        best_val_ser=best_val_ser,
        gpu_ema=gpu_ema,
        best_ema_ser=best_ema_ser,
        opt=opt,
        include_rng_state=include_rng_state,
        copy_cpu_tensors=False,
        preset=preset,
        online_hpo_state=online_hpo_state,
        visual_group_dro_state=visual_group_dro_state,
        guardrail_meta=guardrail_meta,
    )
    return _write_v2_latest_payloads(latest_path, latest_payload, ema_path, ema_payload)


def compute_ema_decay_for_step(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_decay: float,
    cooldown_decay: float = 0.990,
    schedule: str = "wsd",
    wsd_decay_frac: float = 0.25,
    lr_coupled: bool = False,
    cur_lr: Optional[float] = None,
    max_lr: Optional[float] = None,
) -> float:
    """Return EMA decay at ``step``, linearly annealing ``base_decay -> cooldown_decay`` during WSD cooldown.

    When ``lr_coupled=True`` and ``cur_lr``/``max_lr`` are provided, scales ``1 - d_t``
    proportionally to ``cur_lr / max_lr`` ONLY during warmup (``step < warmup_steps``),
    so WSD cooldown EMA annealing (``base_decay -> cooldown_decay``) is never reversed/frozen.
    """
    base_d = float(max(0.0, min(0.99999, base_decay)))
    cd_d = float(cooldown_decay)
    if str(schedule).lower() != "wsd" or cd_d <= 0.0 or cd_d >= base_d:
        d_out = base_d
    else:
        decay_start, decay_steps = wsd_decay_bounds(total_steps, warmup_steps, wsd_decay_frac)
        if decay_steps <= 0 or step <= decay_start:
            d_out = base_d
        else:
            d_prog = min(1.0, max(0.0, float(step - decay_start) / float(max(1, decay_steps))))
            d_out = base_d + d_prog * (cd_d - base_d)
    if (
        lr_coupled
        and int(step) < int(warmup_steps)
        and cur_lr is not None
        and max_lr is not None
        and float(max_lr) > 0.0
    ):
        lr_ratio = max(0.0, float(cur_lr) / float(max_lr))
        d_out = 1.0 - (1.0 - d_out) * lr_ratio
        d_out = float(max(0.0, min(0.99999, d_out)))
    return float(d_out)


def prepare_v2_pre_cooldown_payload(
    out_dir: Path,
    model: UniOMRv2Net,
    cfg: UniOMRv2Config,
    step: int,
    best_val_ser: float = float("inf"),
    gpu_ema: Optional[GPUEmaShadow] = None,
    best_ema_ser: float = float("inf"),
    opt: Optional[HybridOptimizerV2] = None,
    include_rng_state: bool = True,
    copy_cpu_tensors: bool = False,
    preset: str = "",
    online_hpo_state: Optional[Dict[str, Any]] = None,
    visual_group_dro_state: Optional[Dict[str, Any]] = None,
    guardrail_meta: Optional[Mapping[str, Any]] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Build a single self-contained full-state ``pre_cooldown_step{N}.pt`` snapshot.

    Embeds student weights, optimizer states, RNG state, ``online_hpo_state``,
    ``visual_group_dro_state``, and ``ema_model`` (if ``gpu_ema`` is active) so
    ``--resume .../pre_cooldown_step{N}.pt`` restores the exact plateau state even
    after ``uni_omr_v2_ema_latest.pt`` advances into cooldown.
    """
    _, payload, _, ema_payload = prepare_v2_latest_payloads(
        out_dir=out_dir,
        model=model,
        cfg=cfg,
        step=step,
        best_val_ser=best_val_ser,
        gpu_ema=gpu_ema,
        best_ema_ser=best_ema_ser,
        opt=opt,
        include_rng_state=include_rng_state,
        copy_cpu_tensors=copy_cpu_tensors,
        preset=preset,
        online_hpo_state=online_hpo_state,
        visual_group_dro_state=visual_group_dro_state,
        guardrail_meta=guardrail_meta,
    )
    if ema_payload is not None:
        payload["ema_model"] = ema_payload["model"]
        payload["ema_decay"] = float(ema_payload["ema_decay"])
    payload["pre_cooldown_snapshot"] = True
    snap_path = out_dir / f"pre_cooldown_step{int(step)}.pt"
    return snap_path, payload


def atomic_save_v2_pre_cooldown(
    out_dir: Path,
    model: UniOMRv2Net,
    cfg: UniOMRv2Config,
    step: int,
    best_val_ser: float = float("inf"),
    gpu_ema: Optional[GPUEmaShadow] = None,
    best_ema_ser: float = float("inf"),
    opt: Optional[HybridOptimizerV2] = None,
    include_rng_state: bool = True,
    preset: str = "",
    online_hpo_state: Optional[Dict[str, Any]] = None,
    visual_group_dro_state: Optional[Dict[str, Any]] = None,
    guardrail_meta: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Atomically write ``pre_cooldown_step{N}.pt`` full-state snapshot."""
    snap_path, payload = prepare_v2_pre_cooldown_payload(
        out_dir=out_dir,
        model=model,
        cfg=cfg,
        step=step,
        best_val_ser=best_val_ser,
        gpu_ema=gpu_ema,
        best_ema_ser=best_ema_ser,
        opt=opt,
        include_rng_state=include_rng_state,
        copy_cpu_tensors=False,
        preset=preset,
        online_hpo_state=online_hpo_state,
        visual_group_dro_state=visual_group_dro_state,
        guardrail_meta=guardrail_meta,
    )
    atomic_save_checkpoint(snap_path, payload)
    return snap_path


def prepare_v2_ema_milestone_payload(
    out_dir: Path,
    model: UniOMRv2Net,
    cfg: UniOMRv2Config,
    step: int,
    gpu_ema: Optional[GPUEmaShadow],
    best_ema_ser: float = float("inf"),
    zero_pad_step: bool = False,
    copy_cpu_tensors: bool = False,
    preset: str = "",
    guardrail_meta: Optional[Mapping[str, Any]] = None,
) -> Tuple[Optional[Path], Optional[Dict[str, Any]]]:
    """Build CPU-resident payload for an EMA milestone checkpoint ``uni_omr_v2_ema_step{N}.pt``."""
    if gpu_ema is None:
        return None, None
    fname = f"uni_omr_v2_ema_step{int(step):06d}.pt" if zero_pad_step else f"uni_omr_v2_ema_step{int(step)}.pt"
    milestone_path = out_dir / fname
    payload = build_ema_checkpoint_payload(
        model=model,
        cfg=cfg,
        step=step,
        gpu_ema=gpu_ema,
        best_ema_ser=best_ema_ser,
        copy_cpu_tensors=copy_cpu_tensors,
        preset=preset,
        guardrail_meta=guardrail_meta,
    )
    return milestone_path, payload


def _write_v2_ema_milestone_payload(
    out_dir: Path,
    milestone_path: Path,
    payload: Dict[str, Any],
    keep_last: int = 0,
    protected_steps: Optional[set[int]] = None,
) -> Path:
    """Atomically write a prepared EMA milestone checkpoint and optionally prune older ones."""
    atomic_save_checkpoint(milestone_path, payload)
    if int(keep_last) > 0:
        prot = set(protected_steps) if protected_steps else set()
        existing: List[Tuple[int, Path]] = []
        prefix = "uni_omr_v2_ema_step"
        for p in out_dir.glob(f"{prefix}*.pt"):
            stem = p.stem
            if stem.startswith(prefix):
                tail = stem[len(prefix):]
                if tail.isdigit() and int(tail) not in prot:
                    existing.append((int(tail), p))
        existing.sort(key=lambda pair: pair[0])
        while len(existing) > int(keep_last):
            _, old_p = existing.pop(0)
            try:
                old_p.unlink()
            except OSError:
                pass
    return milestone_path


def atomic_save_v2_ema_milestone(
    out_dir: Path,
    model: UniOMRv2Net,
    cfg: UniOMRv2Config,
    step: int,
    gpu_ema: Optional[GPUEmaShadow],
    best_ema_ser: float = float("inf"),
    keep_last: int = 0,
    zero_pad_step: bool = False,
    protected_steps: Optional[set[int]] = None,
    preset: str = "",
    guardrail_meta: Optional[Mapping[str, Any]] = None,
) -> Optional[Path]:
    """Atomically save a periodic/exact EMA milestone checkpoint ``uni_omr_v2_ema_step{N}.pt``.

    When ``zero_pad_step=True``, uses 6-digit zero-padded filenames ``uni_omr_v2_ema_step{step:06d}.pt``.
    When ``keep_last > 0``, prunes older ``uni_omr_v2_ema_step*.pt`` files beyond the
    newest ``keep_last`` milestones (by step number), skipping any ``protected_steps``.
    ``keep_last <= 0`` keeps all.
    """
    milestone_path, payload = prepare_v2_ema_milestone_payload(
        out_dir=out_dir,
        model=model,
        cfg=cfg,
        step=step,
        gpu_ema=gpu_ema,
        best_ema_ser=best_ema_ser,
        zero_pad_step=zero_pad_step,
        copy_cpu_tensors=False,
        preset=preset,
        guardrail_meta=guardrail_meta,
    )
    if milestone_path is None or payload is None:
        return None
    return _write_v2_ema_milestone_payload(
        out_dir=out_dir,
        milestone_path=milestone_path,
        payload=payload,
        keep_last=keep_last,
        protected_steps=protected_steps,
    )


def ensure_v2_best_checkpoints(
    out_dir: Path,
    model: UniOMRv2Net,
    cfg: UniOMRv2Config,
    step: int,
    best_val_ser: float = float("inf"),
    gpu_ema: Optional[GPUEmaShadow] = None,
    best_ema_ser: float = float("inf"),
    preset: str = "",
    guardrail_meta: Optional[Mapping[str, Any]] = None,
) -> Tuple[Path, Path]:
    """Guarantee ``uni_omr_v2_best.pt`` and ``uni_omr_v2_ema_best.pt`` exist on disk before exit.

    Never overwrites an existing best checkpoint written by an earlier improving eval;
    writes atomic fallback checkpoints from the final weights/EMA if missing so downstream
    stages (e.g. ``--init-from .../uni_omr_v2_ema_best.pt``) can never hit ``FileNotFoundError``.
    """
    cfg_dict = asdict(cfg)
    meta = _extract_guardrail_metadata(guardrail_meta=guardrail_meta)
    best_path = out_dir / "uni_omr_v2_best.pt"
    ema_best_path = out_dir / "uni_omr_v2_ema_best.pt"

    if not best_path.is_file():
        atomic_save_checkpoint(
            best_path,
            _stamp_iteration(
                {
                    "step": int(step),
                    "val_ser": float(best_val_ser),
                    "cfg": cfg_dict,
                    "config": cfg_dict,
                    "vocab": _model_vocab_list(cfg),
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "unsafe_skip_prelaunch_gate": bool(meta["unsafe_skip_prelaunch_gate"]),
                    "unsafe_skip_canary": bool(meta["unsafe_skip_canary"]),
                    "allow_multi_head_bundle": bool(meta["allow_multi_head_bundle"]),
                    "prose_layout_trained": bool(meta["prose_layout_trained"]),
                },
                cfg,
                preset,
            ),
        )
        print(f"  [handoff] saved fallback {best_path.name} at step {step}", flush=True)

    if not ema_best_path.is_file():
        atomic_save_checkpoint(
            ema_best_path,
            build_ema_checkpoint_payload(
                model=model,
                cfg=cfg,
                step=step,
                gpu_ema=gpu_ema,
                best_ema_ser=best_ema_ser,
                copy_cpu_tensors=False,
                preset=preset,
                guardrail_meta=meta,
            ),
        )
        print(f"  [handoff] saved fallback {ema_best_path.name} at step {step}", flush=True)

    return best_path, ema_best_path


# ---------------------------------------------------------------------------
# 5. Single Training Forward + Loss Helper (Used by Train Loop & Tests)
# ---------------------------------------------------------------------------

_HW_SAMPLE_ID_MARKERS: Tuple[str, ...] = (
    "real_hw",
    "debussy",
    "hw_strip",
    "hw-sim",
    "hw_sim",
    "hwsim",
    "rhw_",
    "hw-",
)

_HW_DOMAIN_VALUES: Tuple[str, ...] = (
    "hw",
    "real_hw",
    "synth_hw",
    "real_hw_archival",
    "real_hw_pseudo",
    "real_hw_stitched",
    "rism_pseudo",
    "pseudo_hw",
    "hw_strip",
)

_COMPUTE_LOSS_SCHEMA_KWARGS_CACHE: Dict[type, Tuple[bool, bool, bool]] = {}
_CASS_MS_IDS_CACHE: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}

_STATE_TOKEN_PREFIXES: Tuple[str, ...] = (
    "time-",
    "key",
    "clef-",
    "tuplet-start-",
    "tup-open",
    "tup-close",
    "grace",
    "grace-slash",
    "a0",
    "a-2",
    "a-1",
    "a1",
    "a2",
    "<dir>",
)

_EXPR_TOKEN_PREFIXES: Tuple[str, ...] = (
    "dyn-",
    "hairpin-",
    "slur-",
    "tie-",
    "art-",
    "ottava-",
)

_EXPR_TOKEN_EXACT: Tuple[str, ...] = (
    "fermata",
    "stacc",
    "accent",
    "tenuto",
)

_STATE_TOKEN_WEIGHT_CACHE: Dict[Tuple[int, float, torch.device, torch.dtype], torch.Tensor] = {}
_CE_TOKEN_WEIGHT_CACHE: Dict[Tuple[int, float, float, float, float, torch.device, torch.dtype], torch.Tensor] = {}

# Structural anchor tokens (Iter 16 ordering supervision): system/staff separators + all barlines.
_STRUCT_TOKEN_EXACT: Tuple[str, ...] = ("<sys>", "<staff>", "bar", "<pickup>")
_STRUCT_TOKEN_PREFIXES: Tuple[str, ...] = ("bar-", "voice-")
_STRUCT_TOKEN_EXCLUDE: Tuple[str, ...] = ("bar-rest",)
_PSEUDO_DOMAIN_VALUES = frozenset({"real_hw_pseudo", "rism_pseudo", "pseudo_hw"})
_PSEUDO_STRUCT_RKL_EXACT: Tuple[str, ...] = (
    "<sys>",
    "<staff>",
    "<staff-def>",
    "<part>",
    "bar",
    "=",
    "==",
    "<eos>",
)
_PSEUDO_STRUCT_RKL_PREFIXES: Tuple[str, ...] = ("bar-", "clef-", "key", "time-")
_PSEUDO_STRUCT_MASK_CACHE: Dict[Tuple[int, torch.device], torch.Tensor] = {}
_V2A_TOKEN_ID_CACHE: Dict[Tuple[int, torch.device], torch.Tensor] = {}
_V2A_MASK_CACHE: Dict[Tuple[int, torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}


def _is_pseudo_domain(dom: Optional[str]) -> bool:
    return str(dom or "").strip().lower() in _PSEUDO_DOMAIN_VALUES


def _get_pseudo_struct_token_mask(vocab_size: int, device: torch.device) -> torch.Tensor:
    """Cached 1D bool mask of structural tokens locked by EXP-U05 Reverse-KL."""
    key = (int(vocab_size), device)
    cached = _PSEUDO_STRUCT_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    mask = torch.zeros(int(vocab_size), dtype=torch.bool)
    id2tok: Dict[int, str] = {}
    if bekern_full.is_bekern_full_vocab_size(int(vocab_size)):
        id2tok = {i: t for i, t in bekern_full.FULL_ID_TO_TOKEN.items() if i < int(vocab_size)}
    else:
        id2tok = {i: t for i, t in UNI_ID_TO_TOKEN.items() if i < int(vocab_size)}
    for tid, tok in id2tok.items():
        if tok in _STRUCT_TOKEN_EXCLUDE:
            continue
        if tok in _PSEUDO_STRUCT_RKL_EXACT or any(tok.startswith(p) for p in _PSEUDO_STRUCT_RKL_PREFIXES):
            mask[int(tid)] = True
    # Always include EOS_ID even if vocab mapping omits literal "<eos>"
    if 0 <= EOS_ID < int(vocab_size):
        mask[EOS_ID] = True
    if 0 <= SYS_ID < int(vocab_size):
        mask[SYS_ID] = True
    mask = mask.to(device=device)
    _PSEUDO_STRUCT_MASK_CACHE[key] = mask
    return mask


def _get_v2a_token_ids(vocab_size: int, device: torch.device) -> torch.Tensor:
    """Return cached 1D LongTensor of the 28 ``_BEKERN_V2A_ADD`` token IDs within ``vocab_size``."""
    key = (int(vocab_size), device)
    cached = _V2A_TOKEN_ID_CACHE.get(key)
    if cached is not None:
        return cached
    v2a_list = getattr(data, "_BEKERN_V2A_ADD", ())
    ids = [
        int(data.TOKEN_TO_ID[t])
        for t in v2a_list
        if t in data.TOKEN_TO_ID and int(data.TOKEN_TO_ID[t]) < int(vocab_size)
    ]
    t_ids = torch.tensor(ids, device=device, dtype=torch.long)
    _V2A_TOKEN_ID_CACHE[key] = t_ids
    return t_ids


def _get_v2a_mask_tensors(
    vocab_size: int, device: torch.device, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return cached ``(v2a_col_bool [1, 1, V], mask_val_scalar)`` for v1 schema logit masking."""
    key = (int(vocab_size), device, dtype)
    cached = _V2A_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    v2a_ids = _get_v2a_token_ids(vocab_size, device)
    v2a_col = torch.zeros(int(vocab_size), device=device, dtype=torch.bool)
    if v2a_ids.numel() > 0:
        v2a_col[v2a_ids] = True
    pair = (v2a_col.view(1, 1, -1), torch.tensor(-1e4, device=device, dtype=dtype))
    _V2A_MASK_CACHE[key] = pair
    return pair


def _is_hw_sample_id(sample_id: str) -> bool:
    low = str(sample_id).replace("\\", "/").lower()
    return any(tok in low for tok in _HW_SAMPLE_ID_MARKERS)


def _is_hw_domain(domain: str) -> bool:
    dom = str(domain or "").strip().lower()
    if not dom:
        return False
    return dom in _HW_DOMAIN_VALUES or dom.startswith(("hw_", "hw-", "real_hw", "synth_hw"))


def build_state_token_weights(
    vocab_size: int,
    state_weight: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return a cached 1D ``(vocab_size,)`` per-token CE weight tensor upweighting musical state tokens."""
    w_val = float(state_weight)
    key = (int(vocab_size), w_val, device, dtype)
    cached = _STATE_TOKEN_WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached
    weights = torch.ones((int(vocab_size),), device=device, dtype=dtype)
    if w_val != 1.0:
        state_ids = [
            int(tid)
            for tid, tok in data.ID_TO_TOKEN.items()
            if int(tid) < int(vocab_size) and str(tok).startswith(_STATE_TOKEN_PREFIXES)
        ]
        if state_ids:
            weights[state_ids] = w_val
    _STATE_TOKEN_WEIGHT_CACHE[key] = weights
    return weights


def _is_struct_token(tok: str) -> bool:
    s = str(tok)
    if s in _STRUCT_TOKEN_EXCLUDE:
        return False
    return s in _STRUCT_TOKEN_EXACT or s.startswith(_STRUCT_TOKEN_PREFIXES)


def _is_expr_token(tok: str) -> bool:
    s = str(tok)
    return s.startswith(_EXPR_TOKEN_PREFIXES) or s in _EXPR_TOKEN_EXACT


def get_mask_expressive_ce_token_ids(vocab_size: int) -> List[int]:
    """Return sorted token IDs masked by per-row ``mask_expressive_ce=True`` (dyn/hairpin/wedge/slur)."""
    col = _get_expr_ce_mask_col(int(vocab_size), torch.device("cpu"))
    return [int(i) for i in col.nonzero(as_tuple=False).view(-1).tolist()]


def build_ce_token_weights(
    vocab_size: int,
    state_weight: float = 1.0,
    expr_weight: float = 1.0,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
    struct_weight: float = 1.0,
    eos_weight: float = 1.0,
) -> torch.Tensor:
    """Return a cached 1D ``(vocab_size,)`` per-token CE weight tensor combining state, expressive, structural & EOS weights."""
    st_w = float(state_weight)
    ex_w = float(expr_weight)
    sr_w = float(struct_weight)
    eos_w = float(eos_weight)
    key = (int(vocab_size), st_w, ex_w, sr_w, eos_w, device, dtype)
    cached = _CE_TOKEN_WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached
    weights = torch.ones((int(vocab_size),), device=device, dtype=dtype)
    id_to_tok = (
        bekern_full.FULL_ID_TO_TOKEN
        if int(vocab_size) > bekern_full.LEGACY_VOCAB_SIZE
        else data.ID_TO_TOKEN
    )
    if st_w != 1.0:
        state_ids = [
            int(tid)
            for tid, tok in id_to_tok.items()
            if int(tid) < int(vocab_size) and str(tok).startswith(_STATE_TOKEN_PREFIXES)
        ]
        if state_ids:
            weights[state_ids] *= st_w
    if ex_w != 1.0:
        expr_ids = [
            int(tid)
            for tid, tok in id_to_tok.items()
            if int(tid) < int(vocab_size) and _is_expr_token(tok)
        ]
        if expr_ids:
            weights[expr_ids] *= ex_w
    if sr_w != 1.0:
        struct_set = {
            int(tid)
            for tid, tok in id_to_tok.items()
            if int(tid) < int(vocab_size) and _is_struct_token(tok)
        }
        if int(SYS_ID) < int(vocab_size):  # <sys> is a special id absent from data.ID_TO_TOKEN
            struct_set.add(int(SYS_ID))
        struct_ids = sorted(struct_set)
        if struct_ids:
            weights[struct_ids] *= sr_w
    if eos_w != 1.0 and 0 <= int(EOS_ID) < int(vocab_size):
        # Loss-balance weight on <eos> to prevent EOS CE starvation (~0.07% of page CE at 1.0x).
        weights[int(EOS_ID)] *= eos_w
    _CE_TOKEN_WEIGHT_CACHE[key] = weights
    return weights


def build_inv_freq_token_weights(
    token_counts: Sequence[int] | torch.Tensor,
    *,
    gamma: float = 0.25,
    max_weight: float = 3.5,
    min_weight: float = 1.0,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build power-law inverse-frequency CE token weights ``clamp((p_ref / p_tok)^gamma, min_weight, max_weight)``.

    Zero-count (unseen/dead) tokens stay at ``1.0`` so they are never inflated.
    """
    counts = torch.as_tensor(token_counts, dtype=torch.float64)
    v = int(counts.numel())
    g = float(gamma)
    if v == 0 or g <= 0.0:
        return torch.ones((v,), device=device, dtype=dtype)
    pos = counts > 0
    if not bool(pos.any()):
        return torch.ones((v,), device=device, dtype=dtype)
    probs = counts / counts[pos].sum().clamp(min=1.0)
    p_ref = torch.median(probs[pos]).clamp(min=1e-12)
    raw = torch.pow((p_ref / probs.clamp(min=1e-12)), g)
    raw = raw.clamp(min=float(min_weight), max=float(max_weight))
    weights = torch.where(pos, raw, torch.ones_like(raw))
    return weights.to(device=device, dtype=dtype)


def _estimate_visual_sys_y_centroids(
    images: torch.Tensor,
    n_systems: torch.Tensor,
    *,
    max_systems: int = 32,
    profile_h: int = 128,
    profile_w: int = 64,
    kmeans_iters: int = 8,
    content_hw_px: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Estimate normalized ``[0, 1]`` visual staff-system y-centroids per page (zero GPU syncs).

    Uses an inner horizontal crop (``8%..92%``) + local-paper-brightness border masking
    + 1D smoothed ink profile + CDF-quantile-initialized 1D weighted k-means.

    Args:
        images: ``(B, C, H, W)`` float tensor (``[0, 1]`` or normalized, paper > ink).
        n_systems: ``(B,)`` float/int tensor of system counts per page.
    Returns:
        ``(centroids (B, K_max) float32, valid_mask (B,) bool)`` where ``valid_mask[b]`` is
        False when the page is blank/flat/ambiguous or ``n_systems[b] > max_systems`` (signaling
        clean fallback to uniform ``(sys_idx + 0.5) / n_systems``).
    """
    dev = images.device
    B = int(images.shape[0])
    K_max = int(max_systems)

    with torch.no_grad():
        if images.ndim == 4:
            src_img = images.detach()  # (B, C, H, W) native dtype
        elif images.ndim == 3:
            src_img = images.detach().unsqueeze(1)  # (B, 1, H, W) native dtype
        else:
            return (
                torch.full((B, K_max), 0.5, device=dev, dtype=torch.float32),
                torch.zeros(B, device=dev, dtype=torch.bool),
            )

        H, W = int(src_img.shape[2]), int(src_img.shape[3])
        if H < 8 or W < 8:
            return (
                torch.full((B, K_max), 0.5, device=dev, dtype=torch.float32),
                torch.zeros(B, device=dev, dtype=torch.bool),
            )

        # Crop inner 8%..92% horizontally to ignore left/right dark photo desk borders.
        # When per-sample content_hw_px (B, 2) is provided, crop each sample to its unpadded
        # content region BEFORE pooling so right/bottom canvas padding never skews centroids.
        Hp = min(H, int(profile_h))
        if content_hw_px is not None:
            chw = (
                content_hw_px.detach().cpu()
                if isinstance(content_hw_px, torch.Tensor)
                else torch.as_tensor(content_hw_px, dtype=torch.long)
            )
            Wp_eff = max(1, min(W, int(profile_w)))
            pooled_rows: List[torch.Tensor] = []
            for b_idx in range(B):
                h_c = max(8, min(H, int(chw[b_idx, 0].item())))
                w_c = max(8, min(W, int(chw[b_idx, 1].item())))
                xb0 = int(w_c * 0.08)
                xb1 = max(xb0 + 1, int(w_c * 0.92))
                inner_b = src_img[b_idx : b_idx + 1, :, :h_c, xb0:xb1]
                pooled_rows.append(
                    F.adaptive_avg_pool2d(inner_b, (Hp, Wp_eff)).float().mean(dim=1)
                )
            small = torch.cat(pooled_rows, dim=0)  # (B, Hp, Wp_eff)
        else:
            x0 = int(W * 0.08)
            x1 = max(x0 + 1, int(W * 0.92))
            inner = src_img[:, :, :, x0:x1]
            Wp = min(x1 - x0, int(profile_w))
            small = F.adaptive_avg_pool2d(inner, (Hp, Wp)).float().mean(dim=1)  # (B, Hp, Wp)

        # Estimate per-page paper brightness & dynamic range (works for [0,1] or normalized).
        flat = small.reshape(B, -1)
        paper_bg = torch.quantile(flat, 0.90, dim=1)  # (B,)
        ink_lo = torch.quantile(flat, 0.05, dim=1)    # (B,)
        dyn_range = (paper_bg - ink_lo).clamp(min=0.0)

        # Guard against top/bottom dark photo desk borders AND vertical lighting gradients:
        # row_p90 tracks each row's local paper brightness (uniform dark desk rows have
        # row_p90 << paper_bg AND row_p90 - small == 0, so zero bleed at the desk-paper seam!).
        row_p90 = torch.quantile(small, 0.90, dim=2)  # (B, Hp)
        is_paper_row = row_p90 >= (paper_bg.unsqueeze(1) - 0.35 * dyn_range.unsqueeze(1))

        # Horizontal local-contrast ink density profile along y, masked to paper rows.
        ink = F.relu(row_p90.unsqueeze(2) - small).mean(dim=2)  # (B, Hp)
        profile = ink * is_paper_row.to(torch.float32)

        # Light 1D smoothing + noise-floor suppression (drops faint background grain / sparse headers).
        profile = F.avg_pool1d(profile.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
        p_max = profile.amax(dim=1, keepdim=True)  # (B, 1)
        profile = torch.where(profile >= 0.08 * p_max, profile, torch.zeros_like(profile))

        p_sum = profile.sum(dim=1)  # (B,)
        n_sys_f = n_systems.to(device=dev, dtype=torch.float32)
        valid_visual = (
            (dyn_range > 1.0e-3)
            & (p_max.squeeze(1) > 1.0e-3)
            & (p_sum > 1.0e-4)
            & (n_sys_f >= 1.0)
            & (n_sys_f <= float(K_max))
        )

        # Normalized 1D ink weights & CDF for quantile initialization.
        w = profile / p_sum.clamp(min=1.0e-6).unsqueeze(1)  # (B, Hp)
        cdf = w.cumsum(dim=1)
        cdf[:, -1] = 1.0

        k_idx = torch.arange(K_max, device=dev, dtype=torch.float32).unsqueeze(0)  # (1, K_max)
        k_valid = k_idx < n_sys_f.unsqueeze(1)                                      # (B, K_max)
        q = ((k_idx + 0.5) / n_sys_f.clamp(min=1.0).unsqueeze(1)).clamp(0.0, 1.0)  # (B, K_max)

        # Initialize cluster centroids at equal-ink-mass quantiles.
        init_bin = torch.searchsorted(cdf.contiguous(), q.contiguous()).clamp(0, Hp - 1)
        centroids = (init_bin.to(torch.float32) + 0.5) / float(Hp)  # (B, K_max)
        y_grid = (torch.arange(Hp, device=dev, dtype=torch.float32) + 0.5) / float(Hp)  # (Hp,)

        # Vectorized 1D weighted k-means (8 iterations, ~0.05 ms/batch, zero syncs).
        inf_mask = (~k_valid).unsqueeze(1).to(torch.float32) * 1.0e6  # (B, 1, K_max)
        k_arange = torch.arange(K_max, device=dev).view(1, 1, K_max)
        w_exp = w.unsqueeze(2)  # (B, Hp, 1)
        wy_exp = (w * y_grid.unsqueeze(0)).unsqueeze(2)  # (B, Hp, 1)
        for _ in range(int(kmeans_iters)):
            dist = (y_grid.view(1, Hp, 1) - centroids.unsqueeze(1)).abs() + inf_mask
            assign = dist.argmin(dim=2, keepdim=True)  # (B, Hp, 1)
            mem = (assign == k_arange).to(torch.float32)  # (B, Hp, K_max)
            w_sum = (w_exp * mem).sum(dim=1)              # (B, K_max)
            wy_sum = (wy_exp * mem).sum(dim=1)            # (B, K_max)
            centroids = torch.where(w_sum > 1.0e-6, wy_sum / w_sum.clamp(min=1.0e-6), centroids)

        # Enforce strict monotonic ordering across valid systems & clamp to (0.01, 0.99).
        centroids_masked = torch.where(k_valid, centroids.clamp(0.01, 0.99), torch.full_like(centroids, 2.0))
        centroids_sorted, _ = torch.sort(centroids_masked, dim=1)
        # Collapse guard (zero CPU-GPU sync): if any two adjacent valid system centroids
        # collapse closer than 0.30 / max(n_systems, 2) (e.g. perc_tab / non-MuseScore layouts),
        # mark valid_visual=False so build_sys_y_targets cleanly falls back to y_uniform.
        if K_max >= 2:
            adj_gaps = centroids_sorted[:, 1:] - centroids_sorted[:, :-1]  # (B, K_max - 1)
            pair_valid = k_valid[:, 1:]  # (B, K_max - 1): both k and k+1 are < n_systems
            min_gap = torch.where(pair_valid, adj_gaps, torch.full_like(adj_gaps, 2.0)).amin(dim=1)
            valid_visual = valid_visual & (
                (n_sys_f <= 1.5) | (min_gap >= (0.30 / n_sys_f.clamp(min=2.0)))
            )
        centroids_out = torch.where(k_valid, centroids_sorted, q)
        return centroids_out, valid_visual


def build_sys_y_targets(
    target_ids: torch.Tensor,
    sys_token_id: int = SYS_ID,
    pad_token_id: int = PAD_ID,
    eos_token_id: Optional[int] = None,
    images: Optional[torch.Tensor] = None,
    content_hw_px: Optional[torch.Tensor] = None,
    close_prev_state_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build normalized vertical system-centroid targets in ``(0, 1)``.

    When ``images`` is provided, estimates real visual staff-system y-centroids from each page's
    horizontal ink profile (handling half-pages, title headers, margins, and dark photo borders)
    with zero GPU-CPU syncs. Falls back cleanly to uniform ``(sys_idx + 0.5) / n_systems`` when
    ``images is None`` or the image ink profile is blank/flat/ambiguous.

    Args:
        target_ids: ``(B, T)`` or ``(T,)`` target token IDs (typically ``tgt_out = seq[:, 1:]``).
        sys_token_id: Token ID for ``<sys>`` separator (increments ``sys_idx`` at each occurrence).
        pad_token_id: Token ID for ``<pad>`` (masked out with ``-1.0``).
        eos_token_id: Optional ``<eos>`` token ID; when provided, sequences whose only non-pad
            tokens are ``<eos>`` (e.g. negative-control blank pages) have ``n_systems == 0`` and
            are masked out with ``-1.0``.
        images: Optional ``(B, C, H, W)`` (or ``(C, H, W)`` for 1D ``target_ids``) page image tensor.

    Returns:
        Float32 tensor matching ``target_ids.shape`` with values in ``(0, 1)`` for valid tokens
        and ``-1.0`` for ``<pad>`` positions or sequences with ``n_systems == 0``.
    """
    squeeze_1d = target_ids.ndim == 1
    ids = target_ids.unsqueeze(0) if squeeze_1d else target_ids
    non_pad = ids != int(pad_token_id)
    if close_prev_state_idx is not None and ids.shape[1] > 0:
        cps = (
            close_prev_state_idx.to(device=ids.device, dtype=torch.long)
            if isinstance(close_prev_state_idx, torch.Tensor)
            else torch.as_tensor(close_prev_state_idx, device=ids.device, dtype=torch.long)
        ).view(-1)
        pos_grid = torch.arange(ids.shape[1], device=ids.device, dtype=torch.long).unsqueeze(0)
        post_ps = pos_grid > cps.unsqueeze(1)
        non_pad = non_pad & post_ps
    if eos_token_id is not None:
        has_content = (non_pad & (ids != int(eos_token_id))).any(dim=1)
    else:
        has_content = non_pad.any(dim=1)

    is_sys = (ids == int(sys_token_id)) & non_pad
    sys_idx = is_sys.cumsum(dim=1)
    n_systems = has_content.to(torch.float32) * (is_sys.sum(dim=1).to(torch.float32) + 1.0)

    denom = n_systems.clamp(min=1.0).unsqueeze(1)
    y_uniform = (sys_idx.to(torch.float32) + 0.5) / denom

    y = y_uniform
    if images is not None:
        img_batch = images.unsqueeze(0) if (squeeze_1d and images.ndim == 3) else images
        if img_batch.ndim in (3, 4) and int(img_batch.shape[0]) == int(ids.shape[0]):
            centroids, valid_visual = _estimate_visual_sys_y_centroids(
                img_batch.to(device=ids.device), n_systems, content_hw_px=content_hw_px
            )
            k_cap = int(centroids.shape[1])
            gather_idx = sys_idx.clamp(min=0, max=k_cap - 1)
            y_visual = torch.gather(centroids, 1, gather_idx)
            use_vis = valid_visual.unsqueeze(1) & (sys_idx < k_cap)
            y = torch.where(use_vis, y_visual, y_uniform)

    valid = non_pad & (n_systems.unsqueeze(1) > 0.0)
    out = torch.where(valid, y, torch.full_like(y, -1.0))
    return out.squeeze(0) if squeeze_1d else out


def build_sys_staff_bar_targets(
    seq_ids: torch.Tensor,
    *,
    sys_token_id: int = SYS_ID,
    staff_token_id: int = -1,
    bar_token_ids: Optional[Sequence[int]] = None,
    pad_token_id: int = PAD_ID,
    eos_token_id: int = EOS_ID,
    close_prev_state_idx: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract exact per-system ``(n_staves, n_bars)`` targets from target token streams (EXP-V3-04).

    Zero new manifest fields required! For each system ``s`` (anchored at decoder
    input position ``0`` = ``<bos>`` for system 0, and at each ``<sys>`` input
    position for subsequent systems), computes:
      - ``n_staves`` = ``1 + max(<staff> transitions in any bar of system s)``
      - ``n_bars`` = total barline tokens (``bar*``) inside system ``s``

    Args:
        seq_ids: ``(B, T_in)`` decoder input sequence ``seq[:, :-1]`` (or full ``seq``).
    Returns:
        ``(targets (B, T_in, 2) float32, mask (B, T_in) bool)``.
    """
    device = seq_ids.device
    B, T = int(seq_ids.shape[0]), int(seq_ids.shape[1])
    if B == 0 or T == 0:
        return (
            torch.zeros((B, T, 2), device=device, dtype=torch.float32),
            torch.zeros((B, T), device=device, dtype=torch.bool),
        )

    pos = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0)  # (1, T)
    is_non_trailing = (seq_ids != int(pad_token_id)) & (seq_ids != int(eos_token_id))
    end_idx = torch.where(is_non_trailing, pos + 1, torch.zeros_like(pos)).amax(dim=1)  # (B,)
    if close_prev_state_idx is not None:
        cps = (
            close_prev_state_idx.to(device=device, dtype=torch.long)
            if isinstance(close_prev_state_idx, torch.Tensor)
            else torch.as_tensor(close_prev_state_idx, device=device, dtype=torch.long)
        ).view(-1)
        sys0_pos = torch.where(cps >= 0, (cps + 1).clamp(max=max(0, T - 1)), torch.zeros_like(cps))
    else:
        sys0_pos = torch.zeros(B, device=device, dtype=torch.long)
    valid_row = end_idx > (sys0_pos + 1)  # (B,)
    in_content = (pos >= sys0_pos.unsqueeze(1)) & (pos < end_idx.unsqueeze(1))  # (B, T)

    # System start positions: sys0_pos (<bos> or </prev_state>) + every <sys> position inside content
    is_sys_start = (
        ((pos == sys0_pos.unsqueeze(1)) | ((seq_ids == int(sys_token_id)) & in_content))
        & valid_row.unsqueeze(1)
    )
    mask = is_sys_start  # (B, T)

    # Map every position j to its owning system start anchor st_pos (0 syncs)
    st_pos_map = torch.where(is_sys_start, pos, sys0_pos.unsqueeze(1)).cummax(dim=1).values  # (B, T)

    # Barline indicator inside content (excluding system anchor positions)
    bar_ids_list = sorted(set(int(x) for x in (bar_token_ids or ())))
    if bar_ids_list:
        bar_ids_t = torch.tensor(bar_ids_list, device=device, dtype=seq_ids.dtype)
        in_bar_set = torch.isin(seq_ids, bar_ids_t)
    else:
        in_bar_set = torch.zeros_like(is_sys_start)
    is_bar = in_bar_set & in_content & (~is_sys_start)

    # Count barlines per system at each system's anchor position
    n_bars_at_st = torch.zeros((B, T), device=device, dtype=torch.float32)
    n_bars_at_st.scatter_add_(1, st_pos_map, is_bar.to(torch.float32))

    # Count <staff> transitions per bar segment, then take max across bars within each system
    if int(staff_token_id) >= 0:
        is_staff = (seq_ids == int(staff_token_id)) & in_content & (~is_sys_start)
        is_bar_start = is_sys_start | is_bar
        bar_anchor = torch.where(is_bar_start, pos, torch.zeros_like(pos)).cummax(dim=1).values
        staff_per_bar = torch.zeros((B, T), device=device, dtype=torch.long)
        staff_per_bar.scatter_add_(1, bar_anchor, is_staff.to(torch.long))
        max_staff_trans = torch.zeros((B, T), device=device, dtype=torch.long)
        max_staff_trans.scatter_reduce_(1, st_pos_map, staff_per_bar, reduce="amax", include_self=True)
        max_staves_at_st = (1 + max_staff_trans).to(torch.float32)
    else:
        max_staves_at_st = torch.ones((B, T), device=device, dtype=torch.float32)

    targets = torch.stack([max_staves_at_st, n_bars_at_st], dim=-1) * mask.unsqueeze(-1).to(torch.float32)
    return targets, mask


def build_sys_y_bands_targets(
    n_bins: int = 128,
    *,
    sys_y_bands_target: Optional[torch.Tensor] = None,
    sys_y_target: Optional[torch.Tensor] = None,
    sys_count_target: Optional[torch.Tensor] = None,
    sys_y_norms: Optional[Sequence[Any]] = None,
    batch_size: int = 1,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Optional[torch.Tensor], bool]:
    """Build ``(B, n_bins)`` 3-class vertical layout targets from batch ``sys_y`` GT when present.

    Classes per vertical bin ``0..n_bins-1``:
      - ``0``: background / outer page margin (and entire blank negative-control page)
      - ``1``: inter-system gutter (strictly between consecutive systems)
      - ``2``: system / staff band occupancy
      - ``-100``: ignored (no valid ``sys_y`` GT for that sample)
    """
    bins = max(1, int(n_bins))
    if sys_y_bands_target is not None:
        t = (
            sys_y_bands_target.to(device=device, dtype=torch.long)
            if isinstance(sys_y_bands_target, torch.Tensor)
            else torch.as_tensor(sys_y_bands_target, device=device, dtype=torch.long)
        )
        if t.ndim == 1:
            t = t.unsqueeze(0)
        return t, bool((t != -100).any().item())

    bsz = max(
        int(batch_size),
        int(sys_y_target.shape[0]) if isinstance(sys_y_target, torch.Tensor) and sys_y_target.ndim >= 2 else 0,
        int(sys_count_target.shape[0]) if isinstance(sys_count_target, torch.Tensor) and sys_count_target.ndim >= 1 else 0,
        len(sys_y_norms) if sys_y_norms is not None else 0,
    )
    if bsz <= 0:
        return None, False

    has_norms = sys_y_norms is not None and any(x is not None for x in sys_y_norms)
    has_sys_y_t = sys_y_target is not None
    if (not has_norms) and (not has_sys_y_t):
        return None, False

    out_rows = torch.full((bsz, bins), -100, dtype=torch.long, device=device)
    y_centers = (torch.arange(bins, device=device, dtype=torch.float32) + 0.5) / float(bins)
    sc_cpu: Optional[List[float]] = (
        sys_count_target.detach().float().cpu().tolist()
        if isinstance(sys_count_target, torch.Tensor)
        else None
    )
    sy_cpu: Optional[List[List[float]]] = (
        sys_y_target.detach().float().cpu().tolist()
        if isinstance(sys_y_target, torch.Tensor)
        else None
    )
    any_valid = False

    def _paint_intervals(row_t: torch.Tensor, intervals: Sequence[Tuple[float, float]]) -> None:
        nonlocal any_valid
        row_t.fill_(0)
        if not intervals:
            any_valid = True
            return
        ivs = sorted((max(0.0, min(1.0, float(a))), max(0.0, min(1.0, float(b)))) for a, b in intervals)
        ivs = [(a, max(a + 1.0 / float(bins), b)) for a, b in ivs]
        g_top = ivs[0][0]
        g_bot = ivs[-1][1]
        if len(ivs) >= 2:
            in_span = (y_centers >= g_top) & (y_centers <= g_bot)
            row_t[in_span] = 1
        for y0, y1 in ivs:
            in_sys = (y_centers >= y0) & (y_centers <= y1)
            if not bool(in_sys.any()):
                mid_idx = max(0, min(bins - 1, int(round(0.5 * (y0 + y1) * bins - 0.5))))
                row_t[mid_idx] = 2
            else:
                row_t[in_sys] = 2
        any_valid = True

    for b in range(bsz):
        sc_b = float(sc_cpu[b]) if (sc_cpu is not None and b < len(sc_cpu)) else -1.0
        if sc_cpu is not None and sc_b < -0.5:
            continue
        if sc_cpu is not None and sc_b == 0.0:
            out_rows[b].fill_(0)
            any_valid = True
            continue
        raw_norm = sys_y_norms[b] if (sys_y_norms is not None and b < len(sys_y_norms)) else None
        if isinstance(raw_norm, (list, tuple)) and len(raw_norm) > 0:
            if isinstance(raw_norm[0], (list, tuple)) and len(raw_norm[0]) >= 2:
                ivs_n = [(float(p[0]), float(p[1])) for p in raw_norm if isinstance(p, (list, tuple)) and len(p) >= 2]
                if ivs_n:
                    _paint_intervals(out_rows[b], ivs_n)
                    continue
            else:
                centers_n = sorted(float(c) for c in raw_norm if 0.0 <= float(c) <= 1.0)
                if centers_n:
                    k_n = len(centers_n)
                    ivs_c: List[Tuple[float, float]] = []
                    for idx_c, yc in enumerate(centers_n):
                        if k_n == 1:
                            hh = max(0.04, min(0.22, 0.45 * min(yc, 1.0 - yc, 0.45)))
                        else:
                            g_l = (yc - centers_n[idx_c - 1]) if idx_c > 0 else (centers_n[1] - yc)
                            g_r = (centers_n[idx_c + 1] - yc) if (idx_c + 1 < k_n) else (yc - centers_n[idx_c - 1])
                            hh = max(0.015, min(0.45 / float(k_n), 0.35 * min(g_l, g_r)))
                        ivs_c.append((yc - hh, yc + hh))
                    _paint_intervals(out_rows[b], ivs_c)
                    continue
        if sy_cpu is not None and b < len(sy_cpu):
            seen_c: List[float] = []
            for v in sy_cpu[b]:
                if 0.0 <= v <= 1.0 and (not seen_c or abs(v - seen_c[-1]) > 1e-4):
                    if all(abs(v - u) > 1e-4 for u in seen_c):
                        seen_c.append(v)
            if seen_c:
                seen_c.sort()
                k_s = len(seen_c)
                ivs_s: List[Tuple[float, float]] = []
                for idx_c, yc in enumerate(seen_c):
                    if k_s == 1:
                        hh = max(0.04, min(0.22, 0.45 * min(yc, 1.0 - yc, 0.45)))
                    else:
                        g_l = (yc - seen_c[idx_c - 1]) if idx_c > 0 else (seen_c[1] - yc)
                        g_r = (seen_c[idx_c + 1] - yc) if (idx_c + 1 < k_s) else (yc - seen_c[idx_c - 1])
                        hh = max(0.015, min(0.45 / float(k_s), 0.35 * min(g_l, g_r)))
                    ivs_s.append((yc - hh, yc + hh))
                _paint_intervals(out_rows[b], ivs_s)
    return (out_rows if any_valid else None), any_valid


def compute_vertical_spatial_layout_loss(
    vsl_out: Mapping[str, torch.Tensor],
    seq_ids: torch.Tensor,
    *,
    sys_count_target: Optional[torch.Tensor] = None,
    sys_token_id: int = SYS_ID,
    staff_token_id: int = -1,
    staff_def_id: int = -1,
    bar_token_ids: Optional[Sequence[int]] = None,
    pad_token_id: int = PAD_ID,
    eos_token_id: int = EOS_ID,
    close_prev_state_idx: Optional[torch.Tensor] = None,
    page_valid_sw: Optional[torch.Tensor] = None,
    sys_y_bands_target: Optional[torch.Tensor] = None,
    sys_y_target: Optional[torch.Tensor] = None,
    sys_y_norms: Optional[Sequence[Any]] = None,
    bekern_full_mode: bool = False,
) -> Dict[str, torch.Tensor]:
    """Compute supervised loss for ``VerticalSpatialLayoutHead`` (sys_count, staves_per_sys, sys_y_bands)."""
    sys_pred = vsl_out["sys_count_pred"]
    staves_pred = vsl_out["staves_per_sys_pred"]
    bands_logits = vsl_out["sys_y_bands_logits"]
    dev = sys_pred.device
    bsz = int(seq_ids.shape[0])

    # 1. sys_count target (derive from GT bekern if sys_count_target not supplied)
    if sys_count_target is not None:
        eff_sys_tgt = sys_count_target.to(device=dev, dtype=torch.float32)
    else:
        non_c = (seq_ids == int(pad_token_id)) | (seq_ids == int(eos_token_id))
        if close_prev_state_idx is not None and seq_ids.shape[1] > 0:
            pos_g = torch.arange(seq_ids.shape[1], device=dev, dtype=torch.long).unsqueeze(0)
            post_ps = pos_g > close_prev_state_idx.to(device=dev, dtype=torch.long).view(-1, 1)
            non_c = non_c | (~post_ps)
        else:
            post_ps = None
        if bekern_full_mode:
            for sid in bekern_full.SCHEMA_TOKEN_IDS:
                non_c = non_c | (seq_ids == int(sid))
        has_c = (~non_c).any(dim=1).to(torch.float32)
        is_sys_p = (seq_ids == int(sys_token_id)) & (post_ps if post_ps is not None else True)
        eff_sys_tgt = has_c * (is_sys_p.sum(dim=1).to(torch.float32) + 1.0)
        if page_valid_sw is not None:
            eff_sys_tgt = torch.where(page_valid_sw.to(device=dev), eff_sys_tgt, torch.full_like(eff_sys_tgt, -1.0))

    sys_loss = compute_sys_count_loss(sys_pred, eff_sys_tgt).to(dtype=torch.float32)

    # 2. staves_per_sys target derived directly from GT bekern token IDs
    ssb_tgt, ssb_mask = build_sys_staff_bar_targets(
        seq_ids,
        sys_token_id=sys_token_id,
        staff_token_id=staff_token_id,
        bar_token_ids=bar_token_ids,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        close_prev_state_idx=close_prev_state_idx,
    )
    staves_per_anchor = ssb_tgt[..., 0]  # (B, T)
    n_anchors = ssb_mask.sum(dim=1).to(torch.float32)
    bar_staves = torch.where(
        n_anchors > 0.0,
        (staves_per_anchor * ssb_mask.to(torch.float32)).sum(dim=1) / n_anchors.clamp(min=1.0),
        torch.zeros((bsz,), device=dev, dtype=torch.float32),
    )
    if int(staff_def_id) >= 0 and seq_ids.shape[1] > 0:
        # Count <staff-def> tokens in system 0 (before first post-prefix <sys>)
        is_sys_first = seq_ids == int(sys_token_id)
        if close_prev_state_idx is not None:
            pos_g2 = torch.arange(seq_ids.shape[1], device=dev, dtype=torch.long).unsqueeze(0)
            post_ps2 = pos_g2 > close_prev_state_idx.to(device=dev, dtype=torch.long).view(-1, 1)
            is_sys_first = is_sys_first & post_ps2
        else:
            post_ps2 = None
        seen_sys = is_sys_first.cumsum(dim=1) > 0
        is_sd = (seq_ids == int(staff_def_id)) & (~seen_sys)
        if post_ps2 is not None:
            is_sd = is_sd & post_ps2
        sd_cnt = is_sd.sum(dim=1).to(torch.float32)
        bar_staves = torch.where(sd_cnt > 0.0, torch.maximum(bar_staves, sd_cnt), bar_staves)

    has_c_st = eff_sys_tgt > 0.5
    invalid_st = eff_sys_tgt < -0.5
    staves_tgt = torch.where(has_c_st, bar_staves.clamp(min=1.0), torch.zeros_like(bar_staves))
    staves_tgt = torch.where(invalid_st, torch.full_like(staves_tgt, -1.0), staves_tgt)
    staves_loss = compute_sys_count_loss(staves_pred, staves_tgt).to(dtype=torch.float32)

    # 3. sys_y_bands 3-class loss from batch sys_y GT when present
    n_bins = int(bands_logits.shape[1])
    bands_tgt, has_bands_gt = build_sys_y_bands_targets(
        n_bins=n_bins,
        sys_y_bands_target=sys_y_bands_target,
        sys_y_target=sys_y_target,
        sys_count_target=eff_sys_tgt,
        sys_y_norms=sys_y_norms,
        batch_size=bsz,
        device=dev,
    )
    if has_bands_gt and bands_tgt is not None:
        bands_loss = F.cross_entropy(
            bands_logits.float().reshape(-1, int(bands_logits.shape[-1])),
            bands_tgt.reshape(-1),
            ignore_index=-100,
        )
    else:
        bands_loss = bands_logits.new_zeros((), dtype=torch.float32)

    total_loss = sys_loss + 0.5 * staves_loss + bands_loss
    return {
        "total_loss": total_loss,
        "sys_loss": sys_loss,
        "staves_loss": staves_loss,
        "bands_loss": bands_loss,
    }


@contextlib.contextmanager
def _skip_dead_aux_heads(
    model: nn.Module,
    *,
    skip_sys_y: bool = False,
    skip_sys_count: bool = False,
    skip_staff_seg: bool = False,
    skip_stroke_hog: bool = False,
) -> Iterator[None]:
    """Temporarily bypass unused aux head submodules during forward without mutating state_dict."""
    cfg = getattr(model, "cfg", None)
    if skip_staff_seg and cfg is not None:
        if bool(getattr(cfg, "staff_geometry_field", False)) or bool(
            getattr(cfg, "enable_vprofile_struct_head", False)
        ):
            skip_staff_seg = False
    if skip_sys_count and (
        getattr(model, "band_bias_alpha", None) is not None
        and getattr(model, "vprofile_struct_head", None) is None
    ):
        skip_sys_count = False
    saved: List[Tuple[str, Any]] = []
    mods = getattr(model, "_modules", None)
    if isinstance(mods, dict):
        for attr, should_skip in (
            ("sys_y_head", skip_sys_y),
            ("sys_count_head", skip_sys_count),
            ("staff_seg_head", skip_staff_seg),
            ("stroke_hog_head", skip_stroke_hog),
        ):
            if should_skip and attr in mods and mods[attr] is not None:
                saved.append((attr, mods[attr]))
                mods[attr] = None
    try:
        yield
    finally:
        if isinstance(mods, dict):
            for attr, orig in saved:
                mods[attr] = orig


def compute_cass_prob(
    step_frac: float,
    cass_prob: float,
    cass_prob_end: float = 0.0,
    cass_start_frac: float = 0.0,
) -> float:
    """Compute effective CASS probability at ``step_frac in [0, 1]``.

    - Returns ``0.0`` while ``step_frac < cass_start_frac``.
    - When ``cass_prob_end <= 0.0``, returns constant ``cass_prob`` (backward compat).
    - When ``cass_prob_end > 0.0``, linearly ramps from ``cass_prob`` to
      ``cass_prob_end`` across ``[cass_start_frac, 1.0]``.
    """
    sf = float(step_frac)
    start_f = max(0.0, min(1.0, float(cass_start_frac)))
    if sf < start_f:
        return 0.0
    p0 = max(0.0, float(cass_prob))
    p1 = float(cass_prob_end)
    if p1 <= 0.0:
        return p0
    denom = max(1e-6, 1.0 - start_f)
    t = max(0.0, min(1.0, (sf - start_f) / denom))
    return float(p0 + t * (p1 - p0))


def compute_cross_style_logit_kl(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    *,
    temp: float = 1.0,
    stop_grad: bool = True,
) -> torch.Tensor:
    """Symmetric temperature-scaled KL divergence between paired-style view logits (EXP-V3-08).

    Computed in FP32 for BF16 autocast numerical stability and masked over valid
    non-pad music tokens. Returns exact ``0.0`` on identical logits or empty mask.
    """
    t_val = max(1e-4, float(temp))
    la = logits_a.float() / t_val
    lb = logits_b.float() / t_val
    log_pa = F.log_softmax(la, dim=-1)
    log_pb = F.log_softmax(lb, dim=-1)
    pa = log_pa.exp()
    pb = log_pb.exp()

    if stop_grad:
        kl_ab = (pb.detach() * (log_pb.detach() - log_pa)).sum(dim=-1)
        kl_ba = (pa.detach() * (log_pa.detach() - log_pb)).sum(dim=-1)
    else:
        kl_ab = (pb * (log_pb - log_pa)).sum(dim=-1)
        kl_ba = (pa * (log_pa - log_pb)).sum(dim=-1)
    sym_kl = 0.5 * (kl_ab + kl_ba) * (t_val * t_val)
    sym_kl = sym_kl.clamp_min(0.0)

    if mask is not None:
        m = mask.to(dtype=sym_kl.dtype, device=sym_kl.device)
        denom = m.sum().clamp(min=1.0)
        return (sym_kl * m).sum() / denom
    return sym_kl.mean()


def _chunked_cross_style_logit_kl_from_h(
    h_a: torch.Tensor,
    h_b: torch.Tensor,
    lm_head: nn.Module,
    mask: Optional[torch.Tensor] = None,
    *,
    temp: float = 1.0,
    stop_grad: bool = True,
    chunk_tokens: int = 512,
    delta_eos_a: Optional[torch.Tensor] = None,
    delta_eos_b: Optional[torch.Tensor] = None,
    eos_id: Optional[int] = None,
) -> torch.Tensor:
    """Chunked symmetric KL between ``lm_head(h_a)`` and ``lm_head(h_b)`` without ``[B, T, V]`` allocation."""
    B, T, _ = h_a.shape
    if B == 0 or T == 0:
        return h_a.new_zeros((), dtype=torch.float32)
    t_val = max(1e-4, float(temp))
    eff_chunk = int(chunk_tokens) if int(chunk_tokens) > 0 else max(1, int(T))
    with torch.no_grad():
        if mask is not None:
            m_bt = mask.to(device=h_a.device, dtype=torch.float32)
            denom = m_bt.sum().clamp(min=1.0)
        else:
            m_bt = None
            denom = h_a.new_tensor(float(B * T), dtype=torch.float32)

    lm_head_has_grad = any(p.requires_grad for p in lm_head.parameters())
    need_ckpt = bool(
        torch.is_grad_enabled()
        and (h_a.requires_grad or h_b.requires_grad or lm_head_has_grad)
        and T > eff_chunk
    )
    eos_idx = (
        torch.tensor([int(eos_id)], device=h_a.device, dtype=torch.long)
        if ((delta_eos_a is not None or delta_eos_b is not None) and eos_id is not None)
        else None
    )

    def _kl_chunk(
        ha_c: torch.Tensor,
        hb_c: torch.Tensor,
        m_c: Optional[torch.Tensor],
        da_c: Optional[torch.Tensor],
        db_c: Optional[torch.Tensor],
    ) -> torch.Tensor:
        la_raw = lm_head(ha_c)
        if da_c is not None and eos_idx is not None:
            la_raw = la_raw.index_add(-1, eos_idx, da_c.unsqueeze(-1).to(la_raw.dtype))
        lb_raw = lm_head(hb_c)
        if db_c is not None and eos_idx is not None:
            lb_raw = lb_raw.index_add(-1, eos_idx, db_c.unsqueeze(-1).to(lb_raw.dtype))
        la = la_raw.float() / t_val
        lb = lb_raw.float() / t_val
        log_pa = F.log_softmax(la, dim=-1)
        log_pb = F.log_softmax(lb, dim=-1)
        pa = log_pa.exp()
        pb = log_pb.exp()
        if stop_grad:
            kl_ab = (pb.detach() * (log_pb.detach() - log_pa)).sum(dim=-1)
            kl_ba = (pa.detach() * (log_pa.detach() - log_pb)).sum(dim=-1)
        else:
            kl_ab = (pb * (log_pb - log_pa)).sum(dim=-1)
            kl_ba = (pa * (log_pa - log_pb)).sum(dim=-1)
        sym_kl = (0.5 * (kl_ab + kl_ba) * (t_val * t_val)).clamp_min(0.0)
        if m_c is not None:
            sym_kl = sym_kl * m_c
        return sym_kl.sum() / denom

    total_kl = h_a.new_zeros((), dtype=torch.float32)
    for t0 in range(0, T, eff_chunk):
        t1 = min(T, t0 + eff_chunk)
        ha_c = h_a[:, t0:t1, :]
        hb_c = h_b[:, t0:t1, :]
        m_c = m_bt[:, t0:t1] if m_bt is not None else None
        da_c = delta_eos_a[:, t0:t1] if delta_eos_a is not None else None
        db_c = delta_eos_b[:, t0:t1] if delta_eos_b is not None else None
        if need_ckpt:
            kl_c = _grad_ckpt(
                _kl_chunk,
                ha_c,
                hb_c,
                m_c,
                da_c,
                db_c,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            kl_c = _kl_chunk(ha_c, hb_c, m_c, da_c, db_c)
        total_kl = total_kl + kl_c.float()
    return total_kl


@torch.no_grad()
def _chunked_per_sample_active_ce(
    *,
    targets: torch.Tensor,
    masked_cols: Optional[torch.Tensor] = None,
    dec_h: Optional[torch.Tensor] = None,
    lm_head: Optional[nn.Module] = None,
    logits: Optional[torch.Tensor] = None,
    chunk_tokens: int = 512,
    label_smoothing: float = 0.0,
    pad_id: int = 0,
    weight: Optional[torch.Tensor] = None,
    per_token_weight: Optional[torch.Tensor] = None,
    delta_eos: Optional[torch.Tensor] = None,
    eos_id: Optional[int] = None,
) -> torch.Tensor:
    """Compute exact detached per-sample active-class CE ``(B,)`` in ``chunk_tokens`` slices."""
    if logits is None and (dec_h is None or lm_head is None):
        raise ValueError("_chunked_per_sample_active_ce requires either logits or (dec_h, lm_head)")
    ref = logits if logits is not None else dec_h
    assert ref is not None
    B, T = int(targets.shape[0]), int(targets.shape[1])
    V = (
        int(logits.shape[-1])
        if logits is not None
        else (int(lm_head.weight.shape[0]) if hasattr(lm_head, "weight") else int(getattr(lm_head, "out_features")))
    )
    if B == 0 or T == 0:
        return ref.new_zeros((B,), dtype=torch.float32)

    ls = float(max(0.0, min(0.5, label_smoothing)))
    valid = (targets != int(pad_id)) & (targets >= 0) & (targets < V)
    if per_token_weight is not None:
        w_bt = per_token_weight.detach().to(device=ref.device, dtype=torch.float32) * valid.to(torch.float32)
    elif weight is not None:
        safe_t = targets.clamp(min=0, max=max(0, V - 1))
        w_bt = weight.detach().to(device=ref.device, dtype=torch.float32)[safe_t] * valid.to(torch.float32)
    else:
        w_bt = valid.to(torch.float32)
    den_b = w_bt.sum(dim=1).clamp(min=1e-8)
    num_b = ref.new_zeros((B,), dtype=torch.float32)

    eff_chunk = int(chunk_tokens) if int(chunk_tokens) > 0 else max(1, int(T))
    eos_idx = (
        torch.tensor([int(eos_id)], device=ref.device, dtype=torch.long)
        if (logits is None and delta_eos is not None and eos_id is not None)
        else None
    )
    empty_mc = torch.zeros((1, 1, V), dtype=torch.bool, device=ref.device) if masked_cols is None else None
    for t0 in range(0, T, eff_chunk):
        t1 = min(T, t0 + eff_chunk)
        if logits is not None:
            logits_c = logits[:, t0:t1, :]
        else:
            assert dec_h is not None and lm_head is not None
            logits_c = lm_head(dec_h[:, t0:t1, :])
            if delta_eos is not None and eos_idx is not None:
                logits_c = logits_c.index_add(-1, eos_idx, delta_eos[:, t0:t1].unsqueeze(-1).to(logits_c.dtype))
        tgt_c = targets[:, t0:t1]
        safe_c = tgt_c.clamp(min=0, max=max(0, V - 1))
        mc_c = empty_mc if empty_mc is not None else _slice_masked_cols_chunk(masked_cols, t0, t1, T, V, ref.device)
        has_mc = bool(masked_cols is not None)
        if has_mc:
            buf = logits_c.detach().float().masked_fill(mc_c, -1e30)
            lp = F.log_softmax(buf, dim=-1).masked_fill(mc_c, 0.0)
            nll = -lp.gather(-1, safe_c.unsqueeze(-1)).squeeze(-1)
            if ls > 0.0:
                n_act = (~mc_c).sum(dim=-1).clamp(min=1).float()
                per_tok = (1.0 - ls) * nll + ls * (-lp.sum(dim=-1) / n_act)
            else:
                per_tok = nll
        else:
            per_tok = F.cross_entropy(
                logits_c.detach().float().reshape(-1, V),
                tgt_c.reshape(-1).to(dtype=torch.long),
                ignore_index=int(pad_id),
                label_smoothing=ls,
                reduction="none",
            ).reshape(B, t1 - t0)
        num_b.add_((per_tok * w_bt[:, t0:t1]).sum(dim=1))
    return num_b / den_b


def _get_dead_token_ids(
    vocab_size: int,
    pad_id: int,
    *,
    is_bekern_full: bool = False,
) -> Tuple[int, ...]:
    """Return dead/unemittable token IDs (``pad_id`` plus ``747``/``748`` for bekern-full)."""
    v = int(vocab_size)
    ids: List[int] = []
    if 0 <= int(pad_id) < v:
        ids.append(int(pad_id))
    if is_bekern_full or bekern_full.is_bekern_full_vocab_size(v):
        for tid in (bekern_full.PREV_STATE_OPEN_ID, bekern_full.PREV_STATE_CLOSE_ID):
            if 0 <= int(tid) < v and int(tid) not in ids:
                ids.append(int(tid))
    return tuple(ids)


def compute_logit_z_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    dead_token_ids: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Compute PaLM/ST-MoE logit z-loss ``mean(logsumexp(logits, dim=-1) ** 2)`` over valid positions.

    Computed in FP32 for BF16 autocast stability with zero GPU->CPU syncs.
    Masks dead tokens (``ignore_index`` plus ``747`` ``<prev_state>`` and ``748``
    ``</prev_state>`` for ``bekern_full`` vocabs) to ``-1e30`` before ``logsumexp`` so
    zero-initialized dead logits cannot create a ``ln(2)`` z-loss floor.
    Masks out positions where ``labels == ignore_index`` or ``labels == -100``.
    """
    v_sz = int(logits.shape[-1])
    dead_ids = (
        tuple(int(i) for i in dead_token_ids if 0 <= int(i) < v_sz)
        if dead_token_ids is not None
        else _get_dead_token_ids(v_sz, int(ignore_index))
    )
    logits_f = logits.float()
    if dead_ids:
        dead_col = torch.zeros(v_sz, dtype=torch.bool, device=logits_f.device)
        dead_col[list(dead_ids)] = True
        logits_f = logits_f.masked_fill(dead_col, -1e30)
    lse = torch.logsumexp(logits_f, dim=-1)
    z_sq = lse * lse
    valid = (labels != int(ignore_index)) & (labels != -100)
    mask_f = valid.to(dtype=z_sq.dtype, device=z_sq.device)
    denom = mask_f.sum().clamp(min=1.0)
    return (z_sq * mask_f).sum() / denom


def compute_g11_grl_lambda(
    train_progress: float,
    max_lambda: float = 1.0,
    warmup_frac: float = 0.25,
) -> float:
    """Linear warmup schedule for G11 StyleAdversarialHead GRL ``lambda``."""
    prog = max(0.0, min(1.0, float(train_progress)))
    wf = max(1e-6, float(warmup_frac))
    return float(max(0.0, max_lambda)) * min(1.0, prog / wf)


def _bucket_sp_at_1024(sp_val: Any) -> str:
    try:
        v = float(sp_val)
    except Exception:
        return "unk"
    if not math.isfinite(v) or v <= 0.0:
        return "unk"
    if v < 6.0:
        return "lt6"
    if v < 9.0:
        return "6_9"
    if v < 13.0:
        return "9_13"
    return "ge13"


def extract_visual_group_key(
    meta: Optional[Mapping[str, Any]],
    domain: str = "",
) -> str:
    """Extract canonical ``(engraver_style, capture, contrast, sp@1024)`` key from ``stream_telemetry``."""
    m: Mapping[str, Any] = meta if isinstance(meta, Mapping) else {}
    var10: Mapping[str, Any] = m.get("var10") if isinstance(m.get("var10"), Mapping) else {}
    engraver = str(
        var10.get("engraver_style")
        or var10.get("font")
        or m.get("engraver_style")
        or m.get("renderer")
        or m.get("jit_engine")
        or domain
        or "unknown"
    ).strip().lower() or "unknown"
    capture = str(
        var10.get("capture")
        or m.get("capture_profile")
        or ("photo" if bool(m.get("degrade_applied", False)) else "clean")
    ).strip().lower() or "unknown"
    contrast_raw = var10.get("contrast") or m.get("contrast_bucket") or m.get("contrast")
    if contrast_raw is not None and str(contrast_raw).strip():
        contrast = str(contrast_raw).strip().lower()
    else:
        jq = m.get("jpeg_q")
        try:
            jq_f = float(jq) if jq is not None else None
        except Exception:
            jq_f = None
        contrast = "low" if (jq_f is not None and jq_f < 70.0) else "normal"
    sp_bucket = str(var10.get("sp_bucket") or "").strip().lower()
    if not sp_bucket:
        sp_bucket = _bucket_sp_at_1024(
            var10.get("sp@1024", var10.get("staff_space_px", m.get("staff_space_px")))
        )
    return f"{engraver}|{capture}|{contrast}|{sp_bucket}"


def extract_g11_style_class_ids(
    batch_stream_telemetry: Optional[Sequence[Optional[Mapping[str, Any]]]],
    domains: Optional[Sequence[str]],
    batch_size: int,
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """Deterministically map per-sample visual/style metadata into ``[0, num_classes - 1]``."""
    nc = max(2, int(num_classes))
    ids: List[int] = []
    for i in range(int(batch_size)):
        meta_i = (
            batch_stream_telemetry[i]
            if (batch_stream_telemetry is not None and i < len(batch_stream_telemetry))
            else None
        )
        dom_i = str(domains[i]) if (domains is not None and i < len(domains)) else ""
        key = extract_visual_group_key(meta_i, domain=dom_i)
        ids.append(int(zlib.crc32(key.encode("utf-8")) % nc))
    return torch.tensor(ids, device=device, dtype=torch.long)


def extract_g11_neg_control_and_polarity(
    batch_stream_telemetry: Optional[Sequence[Optional[Mapping[str, Any]]]],
    domains: Optional[Sequence[str]],
    has_content: torch.Tensor,
    batch_size: int,
    device: torch.device,
    *,
    has_content_cpu: Optional[Sequence[bool]] = None,
    return_nc_list: bool = False,
) -> Any:
    """Extract ``(is_neg_control[B], offline_polarity[B])`` tensors for G11 BatchFDA & OnlinePolarityAug.

    When ``has_content_cpu`` is provided, avoids any GPU->CPU sync on ``has_content``.
    When ``return_nc_list=True``, returns ``(nc_tensor, pol_tensor, nc_list)`` so callers
    like ``DirectedRealHWStyleTransfer`` can reuse ``nc_list`` on CPU with zero syncs.
    """
    nc_list: List[bool] = []
    pol_list: List[int] = []
    if has_content_cpu is not None and len(has_content_cpu) >= int(batch_size):
        hc_cpu = [1.0 if bool(x) else 0.0 for x in has_content_cpu]
    else:
        hc_cpu = has_content.detach().cpu().tolist()
    for i in range(int(batch_size)):
        meta_i = (
            batch_stream_telemetry[i]
            if (batch_stream_telemetry is not None and i < len(batch_stream_telemetry))
            else None
        )
        m: Mapping[str, Any] = meta_i if isinstance(meta_i, Mapping) else {}
        var10: Mapping[str, Any] = m.get("var10") if isinstance(m.get("var10"), Mapping) else {}
        dom_i = str(domains[i]).lower() if (domains is not None and i < len(domains)) else ""
        src_i = str(m.get("source") or "").lower()
        cap_i = str(m.get("capture_profile") or "").lower()
        is_nc = (
            ("neg_control" in dom_i)
            or ("neg_control" in src_i)
            or (cap_i == "neg_control")
            or bool(var10.get("is_neg_control", False))
            or (i < len(hc_cpu) and float(hc_cpu[i]) <= 0.0)
        )
        nc_list.append(bool(is_nc))
        raw_pol = var10.get("polarity", m.get("polarity", 1))
        try:
            pol_i = int(raw_pol)
        except Exception:
            pol_i = 1
        pol_list.append(-1 if pol_i == -1 else 1)
    nc_t = torch.tensor(nc_list, device=device, dtype=torch.bool)
    pol_t = torch.tensor(pol_list, device=device, dtype=torch.long)
    if return_nc_list:
        return nc_t, pol_t, nc_list
    return nc_t, pol_t


def generate_gpu_photometric_view(images: torch.Tensor) -> torch.Tensor:
    """Fast pure-PyTorch geometry-preserving photometric second view for G11 dual-view KL."""
    orig_dtype = images.dtype
    device = images.device
    B, C, H, W = images.shape
    with torch.no_grad():
        xf = images.to(torch.float32)
        # Mild contrast + brightness perturbation around per-image mean
        mu = xf.mean(dim=(2, 3), keepdim=True)
        contrast = torch.empty((B, 1, 1, 1), device=device, dtype=torch.float32).uniform_(0.82, 1.18)
        bright = torch.empty((B, 1, 1, 1), device=device, dtype=torch.float32).uniform_(-0.08, 0.08)
        v = (xf - mu) * contrast + mu + bright
        # Mild gamma perturbation
        gamma = torch.empty((B, 1, 1, 1), device=device, dtype=torch.float32).uniform_(0.80, 1.25)
        v = v.clamp(1e-4, 1.0).pow(gamma)
        # Mild channel tint (paper warmth/lighting shift)
        if C == 3:
            tint = torch.empty((B, 3, 1, 1), device=device, dtype=torch.float32).uniform_(-0.04, 0.04)
            v = v + tint
        # Mild smooth illumination gradient across H/W
        gx = torch.empty((B, 1, 1, 1), device=device, dtype=torch.float32).uniform_(-0.06, 0.06)
        gy = torch.empty((B, 1, 1, 1), device=device, dtype=torch.float32).uniform_(-0.06, 0.06)
        rx = torch.linspace(-1.0, 1.0, W, device=device, dtype=torch.float32).view(1, 1, 1, W)
        ry = torch.linspace(-1.0, 1.0, H, device=device, dtype=torch.float32).view(1, 1, H, 1)
        v = v + gx * rx + gy * ry
        # Mild additive sensor noise
        sigma = float(torch.empty((), device=device, dtype=torch.float32).uniform_(0.005, 0.020).item())
        v = (v + torch.randn_like(v) * sigma).clamp(0.0, 1.0)
        return v.to(dtype=orig_dtype)


class DirectedRealHWStyleTransfer:
    """Directed ``real_hw -> multi-staff hw_sim`` G11 style transfer (0 params, <1 MB CPU ring buffer).

    Maintains a lightweight FIFO ring buffer (``maxlen=64`` compact CPU float32 descriptors)
    extracted from ``real_hw_gold`` / ``real_hw_archival`` / ``real_hw_pseudo`` pages seen
    during training. When a multi-staff (``>= 3`` staves) ``hw_sim`` / ``synth_hw`` page is
    drawn, applies staff-notched low-frequency rFFT2 amplitude transfer + mild horizontal
    local-band tone matching from a sampled real-HW archival descriptor — breaking the
    ``real archival texture => 1-staff`` decoder shortcut at $0 labeling cost.

    Strictly BF16/FP32 safe, zero NaN/Inf, zero extra GPU VRAM overhead (<5 MB).
    """

    def __init__(
        self,
        p: float = 0.0,
        *,
        maxlen: int = 64,
        freq_grid: int = 24,
        n_bands: int = 4,
        beta_range: Tuple[float, float] = (0.015, 0.08),
        kx_notch_frac: float = 0.03,
        fda_alpha_range: Tuple[float, float] = (0.55, 0.90),
        band_blend_range: Tuple[float, float] = (0.20, 0.45),
        seed: Optional[int] = None,
    ) -> None:
        self.p = float(max(0.0, min(1.0, p)))
        self.maxlen = max(1, int(maxlen))
        self.freq_grid = max(4, int(freq_grid))
        self.n_bands = max(2, int(n_bands))
        self.beta_min = float(max(0.005, min(0.12, beta_range[0])))
        self.beta_max = float(max(self.beta_min, min(0.12, beta_range[1])))
        self.kx_notch_frac = float(max(0.0, min(0.25, kx_notch_frac)))
        self.fda_alpha_min = float(max(0.0, min(1.0, fda_alpha_range[0])))
        self.fda_alpha_max = float(max(self.fda_alpha_min, min(1.0, fda_alpha_range[1])))
        self.band_blend_min = float(max(0.0, min(1.0, band_blend_range[0])))
        self.band_blend_max = float(max(self.band_blend_min, min(1.0, band_blend_range[1])))
        self._rng = random.Random(seed) if seed is not None else random
        # Each entry: (amp_top [C, K, K], amp_bot [C, K, K], band_mean [C, B], band_std [C, B]) on CPU float32
        self._buffer: deque[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = deque(
            maxlen=self.maxlen
        )
        self.n_observed: int = 0
        self.n_applied: int = 0

    def __len__(self) -> int:
        return len(self._buffer)

    @staticmethod
    def is_real_hw_donor(
        domain: str = "",
        meta: Optional[Mapping[str, Any]] = None,
        is_neg_control: bool = False,
    ) -> bool:
        if is_neg_control:
            return False
        dom = str(domain or "").strip().lower()
        m: Mapping[str, Any] = meta if isinstance(meta, Mapping) else {}
        src = str(m.get("source") or "").strip().lower()
        mdom = str(m.get("domain") or "").strip().lower()
        if "neg_control" in dom or "neg_control" in src or "neg_control" in mdom:
            return False
        if any(tok in dom for tok in ("synth_hw", "hw_sim", "hwsim")):
            return False
        return (
            "real_hw" in dom
            or dom in ("hw_gold", "archival_hw", "real_hw_gold", "real_hw_pseudo", "real_hw_archival")
            or "real_hw" in src
            or "real_hw" in mdom
        )

    @staticmethod
    def is_multistaff_hw_sim_target(
        domain: str = "",
        meta: Optional[Mapping[str, Any]] = None,
        is_neg_control: bool = False,
        n_staves: int = 0,
    ) -> bool:
        if is_neg_control:
            return False
        dom = str(domain or "").strip().lower()
        m: Mapping[str, Any] = meta if isinstance(meta, Mapping) else {}
        src = str(m.get("source") or "").strip().lower()
        mdom = str(m.get("domain") or "").strip().lower()
        rend = str(m.get("renderer") or m.get("jit_renderer") or "").strip().lower()
        if "neg_control" in dom or "neg_control" in src or "neg_control" in mdom:
            return False
        is_hwsim = (
            "synth_hw" in dom
            or "hw_sim" in dom
            or "hwsim" in dom
            or "synth_hw" in mdom
            or "hw_sim" in mdom
            or "hw_sim" in src
            or rend == "hw_sim"
        )
        if not is_hwsim:
            return False
        if "1_2" in dom or "1_2" in mdom:
            return False
        if any(tok in dom or tok in mdom for tok in ("3plus", "8plus")):
            return True
        var10 = m.get("var10") if isinstance(m.get("var10"), Mapping) else {}
        tier = str(m.get("tier") or var10.get("tier") or "").strip().lower()
        if tier in ("t4", "t5", "t6") or tier.startswith(("t4_", "t5_", "t6_")):
            return True
        if tier in ("t1", "t2") or tier.startswith(("t1_", "t2_")):
            return False
        raw_st = n_staves
        if raw_st <= 0:
            for k in ("n_staves", "staves_per_system", "staves", "n_parts"):
                v = m.get(k, var10.get(k))
                if v is not None:
                    try:
                        raw_st = int(v)
                        if raw_st > 0:
                            break
                    except Exception:
                        pass
        return raw_st >= 3

    @staticmethod
    def _infer_staves_from_seq_row(seq_row: torch.Tensor, staff_def_id: int) -> int:
        if staff_def_id < 0 or seq_row.ndim != 1 or seq_row.numel() == 0:
            return 0
        # Guard against hidden GPU->CPU syncs: on CUDA, callers must pass CPU staves_per_sample.
        if seq_row.device.type != "cpu":
            return 0
        head = seq_row[:64]
        return int((head == staff_def_id).sum().item())

    def _extract_descriptor(
        self, img_chw: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        if img_chw.ndim != 3:
            return None
        C, H, W = int(img_chw.shape[0]), int(img_chw.shape[1]), int(img_chw.shape[2])
        if H < 8 or W < 8:
            return None
        with torch.no_grad():
            with torch.amp.autocast(device_type=img_chw.device.type, enabled=False):
                xf = torch.nan_to_num(
                    img_chw.detach().to(torch.float32),
                    nan=0.0,
                    posinf=1.0,
                    neginf=0.0,
                ).clamp(0.0, 1.0)
                fft_x = torch.fft.rfft2(xf, dim=(-2, -1), norm="forward")
                amp = torch.abs(fft_x)
                w_rfft = int(amp.shape[-1])
                bh = max(2, min(self.freq_grid, H // 4))
                bw = max(2, min(self.freq_grid, max(2, w_rfft // 2)))
                top_raw = amp[:, :bh, :bw].unsqueeze(0)
                bot_raw = amp[:, H - bh :, :bw].unsqueeze(0)
                K = self.freq_grid
                amp_top = F.interpolate(top_raw, size=(K, K), mode="bilinear", align_corners=False).squeeze(0)
                amp_bot = F.interpolate(bot_raw, size=(K, K), mode="bilinear", align_corners=False).squeeze(0)
                # Pin exact DC at (0, 0) so mean luminance survives resizing
                amp_top[:, 0, 0] = amp[:, 0, 0]

                nb = min(self.n_bands, H)
                bands = torch.chunk(xf, nb, dim=1)
                b_means = torch.stack([b.mean(dim=(1, 2)) for b in bands], dim=1)  # [C, nb]
                b_stds = torch.stack([b.std(dim=(1, 2), unbiased=False).clamp(min=1e-4) for b in bands], dim=1)
                if nb < self.n_bands:
                    b_means = F.interpolate(b_means.unsqueeze(0), size=self.n_bands, mode="linear", align_corners=False).squeeze(0)
                    b_stds = F.interpolate(b_stds.unsqueeze(0), size=self.n_bands, mode="linear", align_corners=False).squeeze(0)
                return (
                    amp_top.cpu().contiguous(),
                    amp_bot.cpu().contiguous(),
                    b_means.cpu().contiguous(),
                    b_stds.cpu().contiguous(),
                )

    @staticmethod
    def _resolve_nc_flags(
        batch_size: int,
        nc_list: Optional[Sequence[bool]],
        is_neg_control: Optional[Union[torch.Tensor, Sequence[bool]]],
    ) -> List[bool]:
        if nc_list is not None and len(nc_list) == batch_size:
            return [bool(x) for x in nc_list]
        if is_neg_control is not None:
            if isinstance(is_neg_control, torch.Tensor):
                if is_neg_control.numel() == batch_size:
                    return (
                        [bool(x) for x in is_neg_control.detach().tolist()]
                        if is_neg_control.device.type == "cpu"
                        else [bool(x) for x in is_neg_control.detach().cpu().tolist()]
                    )
            elif len(is_neg_control) == batch_size:
                return [bool(x) for x in is_neg_control]
        return [False] * batch_size

    def observe_batch(
        self,
        images: torch.Tensor,
        *,
        domains: Optional[Sequence[str]] = None,
        batch_stream_telemetry: Optional[Sequence[Optional[Mapping[str, Any]]]] = None,
        is_neg_control: Optional[Union[torch.Tensor, Sequence[bool]]] = None,
        nc_list: Optional[Sequence[bool]] = None,
    ) -> int:
        """Extract compact CPU descriptors from any real-HW archival/pseudo images in the batch."""
        if images.ndim != 4:
            return 0
        B = int(images.shape[0])
        nc_flags = self._resolve_nc_flags(B, nc_list, is_neg_control)
        added = 0
        for i in range(B):
            dom_i = str(domains[i]) if (domains is not None and i < len(domains)) else ""
            meta_i = (
                batch_stream_telemetry[i]
                if (batch_stream_telemetry is not None and i < len(batch_stream_telemetry))
                else None
            )
            if self.is_real_hw_donor(dom_i, meta_i, is_neg_control=bool(nc_flags[i])):
                desc = self._extract_descriptor(images[i])
                if desc is not None:
                    self._buffer.append(desc)
                    self.n_observed += 1
                    added += 1
        return added

    def _transfer_single(
        self,
        img_chw: torch.Tensor,
        desc: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        orig_dtype = img_chw.dtype
        device = img_chw.device
        C, H, W = int(img_chw.shape[0]), int(img_chw.shape[1]), int(img_chw.shape[2])
        if H < 8 or W < 8:
            return img_chw
        amp_top_cpu, amp_bot_cpu, b_mean_cpu, b_std_cpu = desc
        if int(amp_top_cpu.shape[0]) != C:
            if int(amp_top_cpu.shape[0]) == 1:
                amp_top_cpu = amp_top_cpu.expand(C, -1, -1)
                amp_bot_cpu = amp_bot_cpu.expand(C, -1, -1)
                b_mean_cpu = b_mean_cpu.expand(C, -1)
                b_std_cpu = b_std_cpu.expand(C, -1)
            elif C == 1:
                amp_top_cpu = amp_top_cpu.mean(dim=0, keepdim=True)
                amp_bot_cpu = amp_bot_cpu.mean(dim=0, keepdim=True)
                b_mean_cpu = b_mean_cpu.mean(dim=0, keepdim=True)
                b_std_cpu = b_std_cpu.mean(dim=0, keepdim=True)
            else:
                return img_chw

        beta = self._rng.uniform(self.beta_min, self.beta_max)
        alpha = self._rng.uniform(self.fda_alpha_min, self.fda_alpha_max)
        band_blend = self._rng.uniform(self.band_blend_min, self.band_blend_max)
        w_rfft = (W // 2) + 1
        bh = max(1, min(H // 2 - 1, int(round(H * beta * 0.5))))
        bw = max(1, min(w_rfft - 1, int(round(W * beta * 0.5))))
        kx_notch = max(1, int(round(W * self.kx_notch_frac)))
        kx_notch = min(kx_notch, max(0, bw - 1))

        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, enabled=False):
                xf = torch.nan_to_num(
                    img_chw.detach().to(torch.float32),
                    nan=0.0,
                    posinf=1.0,
                    neginf=0.0,
                )
                fft_t = torch.fft.rfft2(xf, dim=(-2, -1), norm="forward")
                amp_t = torch.abs(fft_t)
                pha_t = torch.angle(fft_t)

                # Lazily move single compact descriptor (~14 KB) to device
                a_top = amp_top_cpu.to(device=device, dtype=torch.float32)
                a_bot = amp_bot_cpu.to(device=device, dtype=torch.float32)
                ref_top = F.interpolate(a_top.unsqueeze(0), size=(bh, bw), mode="bilinear", align_corners=False).squeeze(0)
                ref_bot = F.interpolate(a_bot.unsqueeze(0), size=(bh, bw), mode="bilinear", align_corners=False).squeeze(0)
                ref_top[:, 0, 0] = a_top[:, 0, 0]

                amp_ref = amp_t.clone()
                amp_ref[:, :bh, :bw] = ref_top
                amp_ref[:, H - bh :, :bw] = ref_bot

                # Staff-notched low-frequency mask: protect horizontal staff-line harmonics along kx ~= 0, preserve DC (0, 0)
                mask = torch.zeros((H, w_rfft), device=device, dtype=torch.float32)
                mask[:bh, :bw] = 1.0
                mask[H - bh :, :bw] = 1.0
                if kx_notch > 0:
                    mask[:, : kx_notch + 1] = 0.0
                mask[0, 0] = 1.0

                m3 = (mask * float(alpha)).unsqueeze(0)
                amp_mix = amp_t * (1.0 - m3) + amp_ref * m3
                rec = torch.fft.irfft2(torch.polar(amp_mix, pha_t), s=(H, W), dim=(-2, -1), norm="forward")

                # Mild horizontal local-band tone matching (paper yellowing / archival contrast)
                if band_blend > 0.0:
                    nb = min(self.n_bands, H)
                    bm_ref = b_mean_cpu.to(device=device, dtype=torch.float32)
                    bs_ref = b_std_cpu.to(device=device, dtype=torch.float32)
                    if nb != int(bm_ref.shape[1]):
                        bm_ref = F.interpolate(bm_ref.unsqueeze(0), size=nb, mode="linear", align_corners=False).squeeze(0)
                        bs_ref = F.interpolate(bs_ref.unsqueeze(0), size=nb, mode="linear", align_corners=False).squeeze(0)
                    chunks = list(torch.chunk(rec, nb, dim=1))
                    out_chunks: List[torch.Tensor] = []
                    for bi_b, ch in enumerate(chunks):
                        mu_c = ch.mean(dim=(1, 2), keepdim=True)
                        sd_c = ch.std(dim=(1, 2), unbiased=False, keepdim=True).clamp(min=1e-4)
                        mu_r = bm_ref[:, bi_b].view(C, 1, 1)
                        sd_r = bs_ref[:, bi_b].view(C, 1, 1).clamp(min=1e-4)
                        mu_mix = mu_c * (1.0 - band_blend) + mu_r * band_blend
                        sd_mix = sd_c * (1.0 - band_blend) + sd_r * band_blend
                        out_chunks.append((ch - mu_c) * (sd_mix / sd_c) + mu_mix)
                    rec = torch.cat(out_chunks, dim=1)

                # Device-side finite guard (zero GPU->CPU .item() sync stall)
                rec = torch.where(torch.isfinite(rec), rec, xf)
                return rec.clamp(0.0, 1.0).to(dtype=orig_dtype)

    def apply_batch(
        self,
        images: torch.Tensor,
        *,
        domains: Optional[Sequence[str]] = None,
        batch_stream_telemetry: Optional[Sequence[Optional[Mapping[str, Any]]]] = None,
        is_neg_control: Optional[Union[torch.Tensor, Sequence[bool]]] = None,
        nc_list: Optional[Sequence[bool]] = None,
        staves_per_sample: Optional[Sequence[int]] = None,
        seq: Optional[torch.Tensor] = None,
        staff_def_id: int = -1,
    ) -> torch.Tensor:
        """Apply directed real-HW archival style transfer to eligible multi-staff ``hw_sim`` rows."""
        if (
            self.p <= 0.0
            or len(self._buffer) == 0
            or images.ndim != 4
            or torch.onnx.is_in_onnx_export()
        ):
            return images
        B = int(images.shape[0])
        nc_flags = self._resolve_nc_flags(B, nc_list, is_neg_control)
        out: Optional[torch.Tensor] = None
        for i in range(B):
            dom_i = str(domains[i]) if (domains is not None and i < len(domains)) else ""
            meta_i = (
                batch_stream_telemetry[i]
                if (batch_stream_telemetry is not None and i < len(batch_stream_telemetry))
                else None
            )
            st_i = int(staves_per_sample[i]) if (staves_per_sample is not None and i < len(staves_per_sample)) else 0
            if st_i <= 0 and seq is not None and i < int(seq.shape[0]) and staff_def_id >= 0:
                st_i = self._infer_staves_from_seq_row(seq[i], staff_def_id)
            if not self.is_multistaff_hw_sim_target(
                dom_i, meta_i, is_neg_control=bool(nc_flags[i]), n_staves=st_i
            ):
                continue
            if self.p < 1.0 and self._rng.random() >= self.p:
                continue
            desc = self._buffer[self._rng.randrange(len(self._buffer))]
            styled = self._transfer_single(images[i], desc)
            if out is None:
                out = images.clone()
            out[i] = styled
            self.n_applied += 1
        return out if out is not None else images


class VisualGroupDRO:
    """Opt-in capped Visual-Group-DRO (``w_g in [0.5, 2.5]``) EMA per-sample loss re-weighting.

    Tracks EMA loss per ``(engraver_style, capture, contrast, sp@1024)`` group using
    0 extra forward passes and ``< 1 MB`` memory.
    """

    def __init__(
        self,
        *,
        w_min: float = 0.5,
        w_max: float = 2.5,
        ema_decay: float = 0.95,
        eta: float = 0.25,
        max_groups: int = 512,
    ) -> None:
        self.w_min = float(w_min)
        self.w_max = float(max(self.w_min, w_max))
        self.ema_decay = float(max(0.0, min(0.9999, ema_decay)))
        self.eta = float(max(0.0, eta))
        self.max_groups = max(16, int(max_groups))
        self.group_loss_ema: Dict[str, float] = {}
        self.group_weights: Dict[str, float] = {}
        self.group_counts: Dict[str, int] = {}
        self._pending_keys: List[str] = []
        self._pending_loss_tensors: List[torch.Tensor] = []

    def buffer_update(
        self,
        group_keys: Sequence[str],
        per_sample_losses_t: torch.Tensor,
    ) -> None:
        """Buffer detached per-sample loss tensor on-device (zero CUDA->CPU sync)."""
        flat = per_sample_losses_t.detach().float().reshape(-1)
        keys = [str(g) for g in group_keys]
        if len(keys) == 0 or flat.numel() == 0:
            return
        self._pending_keys.extend(keys)
        self._pending_loss_tensors.append(flat)

    def clear_buffer(self) -> None:
        """Discard any pending buffered micro-batch losses (e.g. on OOM skip)."""
        self._pending_keys.clear()
        self._pending_loss_tensors.clear()

    def flush(self) -> Dict[str, float]:
        """Flush all buffered micro-batch losses via a single batched ``.cpu().tolist()``."""
        if not self._pending_loss_tensors:
            return dict(self.group_weights)
        keys = list(self._pending_keys)
        losses_cpu = torch.cat(self._pending_loss_tensors, dim=0).cpu().tolist()
        self._pending_keys.clear()
        self._pending_loss_tensors.clear()
        return self.update(keys, losses_cpu)

    def _recompute_weights(self) -> None:
        if not self.group_loss_ema:
            return
        vals = list(self.group_loss_ema.values())
        mean_loss = sum(vals) / float(len(vals))
        raw: Dict[str, float] = {}
        for g, ema_l in self.group_loss_ema.items():
            # Clamp exponent argument for numerical safety
            exponent = max(-10.0, min(10.0, self.eta * (ema_l - mean_loss)))
            raw[g] = math.exp(exponent)
        mean_raw = sum(raw.values()) / float(max(1, len(raw)))
        norm = max(1e-8, mean_raw)
        for g, r in raw.items():
            w = r / norm
            self.group_weights[g] = float(max(self.w_min, min(self.w_max, w)))

    def get_weights(
        self,
        group_keys: Sequence[str],
        *,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        ws = [
            float(max(self.w_min, min(self.w_max, self.group_weights.get(str(g), 1.0))))
            for g in group_keys
        ]
        return torch.tensor(ws, device=device, dtype=dtype)

    def update(
        self,
        group_keys: Sequence[str],
        per_sample_losses: Sequence[float],
    ) -> Dict[str, float]:
        for g_raw, loss_raw in zip(group_keys, per_sample_losses):
            try:
                lv = float(loss_raw)
            except Exception:
                continue
            if not math.isfinite(lv):
                continue
            g = str(g_raw)
            if g not in self.group_loss_ema:
                if len(self.group_loss_ema) >= self.max_groups:
                    # Evict least-frequently-seen group to keep memory strictly bounded (< 1 MB)
                    evict_g = min(self.group_counts, key=lambda k: self.group_counts.get(k, 0))
                    self.group_loss_ema.pop(evict_g, None)
                    self.group_weights.pop(evict_g, None)
                    self.group_counts.pop(evict_g, None)
                self.group_loss_ema[g] = lv
                self.group_counts[g] = 1
            else:
                self.group_loss_ema[g] = (
                    self.ema_decay * self.group_loss_ema[g] + (1.0 - self.ema_decay) * lv
                )
                self.group_counts[g] = self.group_counts.get(g, 0) + 1
        self._recompute_weights()
        return dict(self.group_weights)

    def state_dict(self) -> Dict[str, Any]:
        """Serialize EMA loss / weight / count tables for checkpoint persistence."""
        return {
            "w_min": float(self.w_min),
            "w_max": float(self.w_max),
            "ema_decay": float(self.ema_decay),
            "eta": float(self.eta),
            "max_groups": int(self.max_groups),
            "group_loss_ema": {str(k): float(v) for k, v in self.group_loss_ema.items()},
            "group_weights": {str(k): float(v) for k, v in self.group_weights.items()},
            "group_counts": {str(k): int(v) for k, v in self.group_counts.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore EMA loss / weight / count tables from a checkpoint dict."""
        if not isinstance(state, Mapping):
            return
        if "w_min" in state:
            self.w_min = float(state["w_min"])
        if "w_max" in state:
            self.w_max = float(max(self.w_min, float(state["w_max"])))
        if "ema_decay" in state:
            self.ema_decay = float(max(0.0, min(0.9999, float(state["ema_decay"]))))
        if "eta" in state:
            self.eta = float(max(0.0, float(state["eta"])))
        if "max_groups" in state:
            self.max_groups = max(16, int(state["max_groups"]))
        raw_ema = state.get("group_loss_ema")
        if isinstance(raw_ema, Mapping):
            self.group_loss_ema = {
                str(k): float(v)
                for k, v in raw_ema.items()
                if math.isfinite(float(v))
            }
        raw_counts = state.get("group_counts")
        if isinstance(raw_counts, Mapping):
            self.group_counts = {str(k): int(v) for k, v in raw_counts.items()}
        raw_weights = state.get("group_weights")
        if isinstance(raw_weights, Mapping) and raw_weights:
            self.group_weights = {
                str(k): float(max(self.w_min, min(self.w_max, float(v))))
                for k, v in raw_weights.items()
                if math.isfinite(float(v))
            }
        else:
            self.group_weights = {}
            self._recompute_weights()
        self.clear_buffer()


class AdaptiveRLVRController:
    """Lightweight target-KL dual-ascent controller + reward-std collapse guard for GRPO RLVR."""

    def __init__(
        self,
        *,
        init_kl_beta: float = 0.04,
        init_temp: float = 0.85,
        target_kl: float = 0.03,
        adjust_every: int = 10,
        kl_beta_min: float = 0.005,
        kl_beta_max: float = 0.25,
        reward_std_floor: float = 0.03,
        temp_step: float = 0.05,
        temp_max: float = 1.05,
        ema_decay: float = 0.8,
    ) -> None:
        self.kl_beta_min = float(kl_beta_min)
        self.kl_beta_max = float(max(kl_beta_min, kl_beta_max))
        self.kl_beta = float(max(self.kl_beta_min, min(self.kl_beta_max, init_kl_beta)))
        self.temp_max = float(temp_max)
        self.temp = float(max(0.1, min(self.temp_max, init_temp)))
        self.target_kl = float(max(1e-4, target_kl))
        self.adjust_every = max(1, int(adjust_every))
        self.reward_std_floor = float(reward_std_floor)
        self.temp_step = float(temp_step)
        self.ema_decay = float(max(0.0, min(0.999, ema_decay)))
        self.rlvr_steps: int = 0
        self.ema_kl: Optional[float] = None
        self.ema_reward_std: Optional[float] = None

    def update(self, *, kl_loss: float, reward_std: float) -> Dict[str, float]:
        """Record one RLVR step's KL and reward_std, updating kl_beta & temp when due."""
        self.rlvr_steps += 1
        if math.isfinite(kl_loss):
            if self.ema_kl is None:
                self.ema_kl = float(kl_loss)
            else:
                self.ema_kl = self.ema_decay * self.ema_kl + (1.0 - self.ema_decay) * float(kl_loss)
        if math.isfinite(reward_std):
            if self.ema_reward_std is None:
                self.ema_reward_std = float(reward_std)
            else:
                self.ema_reward_std = (
                    self.ema_decay * self.ema_reward_std + (1.0 - self.ema_decay) * float(reward_std)
                )
        if self.rlvr_steps % self.adjust_every == 0:
            if self.ema_kl is not None:
                if self.ema_kl > 1.5 * self.target_kl:
                    self.kl_beta = min(self.kl_beta_max, self.kl_beta * 1.25)
                elif self.ema_kl < 0.5 * self.target_kl:
                    self.kl_beta = max(self.kl_beta_min, self.kl_beta * 0.80)
                self.kl_beta = float(max(self.kl_beta_min, min(self.kl_beta_max, self.kl_beta)))
            if self.ema_reward_std is not None and self.ema_reward_std < self.reward_std_floor:
                self.temp = float(min(self.temp_max, self.temp + self.temp_step))
        return {
            "kl_beta": self.kl_beta,
            "temp": self.temp,
            "ema_kl": float(self.ema_kl) if self.ema_kl is not None else 0.0,
            "ema_reward_std": float(self.ema_reward_std) if self.ema_reward_std is not None else 0.0,
            "rlvr_steps": float(self.rlvr_steps),
        }


def _compute_unlikelihood_loss(
    logits: Optional[torch.Tensor],
    tgt_in: torch.Tensor,
    tgt_out: torch.Tensor,
    *,
    pad_id: int,
    bar_rest_id: int = 95,
    staff_id: int = 250,
    pitch_id_max: int = 6,
    window: int = 256,
    dead_token_ids: Optional[Sequence[int]] = None,
    dec_h: Optional[torch.Tensor] = None,
    lm_head: Optional[nn.Module] = None,
    chunk_tokens: int = 0,
    delta_eos: Optional[torch.Tensor] = None,
    eos_id: Optional[int] = None,
) -> torch.Tensor:
    """Vectorized token-level unlikelihood loss ``-log(1 - p(c))`` on:
      1. Repeated 4-gram continuations ``c != target`` within a causal sliding window.
      2. False ``bar-rest`` predictions when the ground-truth target is a pitched note
         (``0 <= tgt_out <= pitch_id_max``, i.e. ``A..G``) on multi-staff pages.

    Supports chunked execution (``chunk_tokens > 0`` or deferred ``dec_h + lm_head``)
    so peak VRAM stays ``O(B * chunk_tokens * V)`` instead of ``O(B * T * V)``.
    """
    if logits is None and (dec_h is None or lm_head is None):
        raise ValueError("_compute_unlikelihood_loss requires either logits or (dec_h, lm_head)")
    ref_t = logits if logits is not None else dec_h
    assert ref_t is not None
    bsz, t_len = int(ref_t.shape[0]), int(ref_t.shape[1])
    vocab_sz = (
        int(logits.shape[2])
        if logits is not None
        else (int(lm_head.weight.shape[0]) if hasattr(lm_head, "weight") else int(getattr(lm_head, "out_features")))
    )
    if bsz == 0 or t_len == 0 or vocab_sz == 0:
        return ref_t.new_zeros((), dtype=torch.float32)

    valid_bt = (tgt_out != pad_id) & (tgt_out >= 0) & (tgt_out < vocab_sz)
    if not bool(valid_bt.any()):
        return ref_t.new_zeros((), dtype=torch.float32)

    safe_tgt = tgt_out.clamp(min=0, max=vocab_sz - 1)
    dead_id_set = (
        {int(i) for i in dead_token_ids if 0 <= int(i) < vocab_sz}
        if dead_token_ids is not None
        else set(_get_dead_token_ids(vocab_sz, int(pad_id)))
    )
    if 0 <= int(pad_id) < vocab_sz:
        dead_id_set.add(int(pad_id))
    dead_col: Optional[torch.Tensor] = None
    if dead_id_set:
        dead_col = torch.zeros(vocab_sz, dtype=torch.bool, device=ref_t.device)
        dead_col[sorted(dead_id_set)] = True

    eff_chunk = int(chunk_tokens) if int(chunk_tokens) > 0 else t_len
    use_chunked = (logits is None) or (eff_chunk < t_len)
    if not use_chunked:
        assert logits is not None
        neg_cnt = torch.zeros((bsz, t_len, vocab_sz), device=logits.device, dtype=torch.int32)
        if t_len >= 4:
            w_eff = min(int(window), t_len - 2)
            v_stride = int(vocab_sz) + 1
            g3 = (
                tgt_in[:, :-2].to(torch.int64) * (v_stride * v_stride)
                + tgt_in[:, 1:-1].to(torch.int64) * v_stride
                + tgt_in[:, 2:].to(torch.int64)
            )
            pad_g3 = F.pad(g3, (w_eff, 0), value=-1)
            win_g3 = pad_g3.unfold(1, w_eff, 1)[:, : t_len - 2, :]
            match = (win_g3 == g3.unsqueeze(-1)) & (win_g3 >= 0)

            t_out_tail = tgt_out[:, 2:]
            pad_cand = F.pad(t_out_tail, (w_eff, 0), value=pad_id)
            cand_tok = pad_cand.unfold(1, w_eff, 1)[:, : t_len - 2, :]
            cand_valid = (
                match
                & valid_bt[:, 2:].unsqueeze(-1)
                & (cand_tok != pad_id)
                & (cand_tok >= 0)
                & (cand_tok < vocab_sz)
                & (cand_tok != t_out_tail.unsqueeze(-1))
            )
            neg_cnt[:, 2:, :].scatter_add_(
                -1,
                cand_tok.clamp(min=0, max=vocab_sz - 1),
                cand_valid.to(torch.int32),
            )
        if 0 <= bar_rest_id < vocab_sz and 0 <= staff_id < vocab_sz:
            is_multistaff = (tgt_in == staff_id).any(dim=1) | (tgt_out == staff_id).any(dim=1)
            is_pitched_tgt = valid_bt & (tgt_out >= 0) & (tgt_out <= int(pitch_id_max))
            false_br = is_multistaff.unsqueeze(1) & is_pitched_tgt & (tgt_out != bar_rest_id)
            if bool(false_br.any()):
                neg_cnt[:, :, bar_rest_id] = neg_cnt[:, :, bar_rest_id] + false_br.to(torch.int32)
        neg_mask = neg_cnt > 0
        neg_mask.scatter_(-1, safe_tgt.unsqueeze(-1), False)
        if dead_col is not None:
            neg_mask = neg_mask & (~dead_col.view(1, 1, vocab_sz))
        neg_mask = neg_mask & valid_bt.unsqueeze(-1)
        n_neg = neg_mask.sum()
        if int(n_neg.item()) <= 0:
            return logits.new_zeros((), dtype=torch.float32)
        logits_f = logits.float().clone()
        if dead_col is not None:
            logits_f = logits_f.masked_fill(dead_col, -1e30)
        probs = F.softmax(logits_f, dim=-1)
        ul_terms = -torch.log((1.0 - probs).clamp(min=1e-6)) * neg_mask.to(dtype=probs.dtype)
        return ul_terms.sum() / n_neg.to(dtype=probs.dtype)

    # Chunked path: precompute compact (B, T) metadata once, materialize only (B, chunk, V) per chunk.
    with torch.no_grad():
        pad_g3: Optional[torch.Tensor] = None
        pad_cand: Optional[torch.Tensor] = None
        g3: Optional[torch.Tensor] = None
        t_out_tail: Optional[torch.Tensor] = None
        w_eff = 0
        if t_len >= 4:
            w_eff = min(int(window), t_len - 2)
            v_stride = int(vocab_sz) + 1
            g3 = (
                tgt_in[:, :-2].to(torch.int64) * (v_stride * v_stride)
                + tgt_in[:, 1:-1].to(torch.int64) * v_stride
                + tgt_in[:, 2:].to(torch.int64)
            )
            pad_g3 = F.pad(g3, (w_eff, 0), value=-1)
            t_out_tail = tgt_out[:, 2:]
            pad_cand = F.pad(t_out_tail, (w_eff, 0), value=pad_id)

        false_br_full: Optional[torch.Tensor] = None
        if 0 <= bar_rest_id < vocab_sz and 0 <= staff_id < vocab_sz:
            is_multistaff = (tgt_in == staff_id).any(dim=1) | (tgt_out == staff_id).any(dim=1)
            is_pitched_tgt = valid_bt & (tgt_out >= 0) & (tgt_out <= int(pitch_id_max))
            cand_br = is_multistaff.unsqueeze(1) & is_pitched_tgt & (tgt_out != bar_rest_id)
            if bool(cand_br.any()):
                false_br_full = cand_br

        def _build_neg_mask_chunk(t0: int, t1: int) -> torch.Tensor:
            c_len = t1 - t0
            neg_cnt_c = torch.zeros((bsz, c_len, vocab_sz), device=ref_t.device, dtype=torch.int32)
            if t1 > 2 and g3 is not None and pad_g3 is not None and pad_cand is not None and t_out_tail is not None:
                c_start = max(2, t0)
                idx0 = c_start - 2
                idx1 = t1 - 2
                if idx1 > idx0:
                    off_c = c_start - t0
                    win_g3_c = pad_g3[:, idx0 : idx1 + w_eff - 1].unfold(1, w_eff, 1)
                    match_c = (win_g3_c == g3[:, idx0:idx1].unsqueeze(-1)) & (win_g3_c >= 0)
                    cand_tok_c = pad_cand[:, idx0 : idx1 + w_eff - 1].unfold(1, w_eff, 1)
                    t_tail_c = t_out_tail[:, idx0:idx1]
                    cand_valid_c = (
                        match_c
                        & valid_bt[:, c_start:t1].unsqueeze(-1)
                        & (cand_tok_c != pad_id)
                        & (cand_tok_c >= 0)
                        & (cand_tok_c < vocab_sz)
                        & (cand_tok_c != t_tail_c.unsqueeze(-1))
                    )
                    neg_cnt_c[:, off_c:, :].scatter_add_(
                        -1,
                        cand_tok_c.clamp(min=0, max=vocab_sz - 1),
                        cand_valid_c.to(torch.int32),
                    )
            if false_br_full is not None:
                fbr_c = false_br_full[:, t0:t1]
                if bool(fbr_c.any()):
                    neg_cnt_c[:, :, bar_rest_id] = neg_cnt_c[:, :, bar_rest_id] + fbr_c.to(torch.int32)
            nm_c = neg_cnt_c > 0
            nm_c.scatter_(-1, safe_tgt[:, t0:t1].unsqueeze(-1), False)
            if dead_col is not None:
                nm_c = nm_c & (~dead_col.view(1, 1, vocab_sz))
            return nm_c & valid_bt[:, t0:t1].unsqueeze(-1)

        total_n_neg = 0
        active_chunks: List[Tuple[int, int, int]] = []
        for t0 in range(0, t_len, eff_chunk):
            t1 = min(t_len, t0 + eff_chunk)
            nm_c = _build_neg_mask_chunk(t0, t1)
            cnt_c = int(nm_c.sum().item())
            if cnt_c > 0:
                total_n_neg += cnt_c
                active_chunks.append((t0, t1, cnt_c))

    if total_n_neg <= 0:
        return ref_t.new_zeros((), dtype=torch.float32)

    n_neg_f = float(total_n_neg)
    eos_idx = (
        torch.tensor([int(eos_id)], device=ref_t.device, dtype=torch.long)
        if (logits is None and delta_eos is not None and eos_id is not None)
        else None
    )
    lm_head_has_grad = (
        lm_head is not None and any(p.requires_grad for p in lm_head.parameters())
    )
    need_ckpt = bool(
        logits is None
        and torch.is_grad_enabled()
        and (dec_h is not None and (dec_h.requires_grad or lm_head_has_grad))
        and t_len > eff_chunk
    )

    def _ul_from_h(h_c: torch.Tensor, nm_c: torch.Tensor, deos_c: Optional[torch.Tensor]) -> torch.Tensor:
        assert lm_head is not None
        lg_c = lm_head(h_c)
        if deos_c is not None and eos_idx is not None:
            lg_c = lg_c.index_add(-1, eos_idx, deos_c.unsqueeze(-1).to(lg_c.dtype))
        lg_f = lg_c.float()
        if dead_col is not None:
            lg_f = lg_f.masked_fill(dead_col, -1e30)
        probs_c = F.softmax(lg_f, dim=-1)
        ul_c = -torch.log((1.0 - probs_c).clamp(min=1e-6)) * nm_c.to(dtype=probs_c.dtype)
        return ul_c.sum() / n_neg_f

    total_ul = ref_t.new_zeros((), dtype=torch.float32)
    for t0, t1, _ in active_chunks:
        with torch.no_grad():
            nm_c = _build_neg_mask_chunk(t0, t1)
        if logits is not None:
            lg_f = logits[:, t0:t1, :].float()
            if dead_col is not None:
                lg_f = lg_f.masked_fill(dead_col, -1e30)
            probs_c = F.softmax(lg_f, dim=-1)
            ul_c = -torch.log((1.0 - probs_c).clamp(min=1e-6)) * nm_c.to(dtype=probs_c.dtype)
            total_ul = total_ul + ul_c.sum() / n_neg_f
        else:
            assert dec_h is not None
            h_c = dec_h[:, t0:t1, :]
            deos_c = delta_eos[:, t0:t1] if delta_eos is not None else None
            if need_ckpt:
                ul_c = _grad_ckpt(
                    _ul_from_h,
                    h_c,
                    nm_c,
                    deos_c,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                ul_c = _ul_from_h(h_c, nm_c, deos_c)
            total_ul = total_ul + ul_c.float()
    return total_ul


_GROUNDING_ANCHOR_LUT_CACHE: Dict[Tuple[int, bool, torch.device], torch.Tensor] = {}


def _get_grounding_anchor_lut(
    vocab_size: int,
    is_bekern_full: bool,
    device: torch.device,
) -> torch.Tensor:
    key = (int(vocab_size), bool(is_bekern_full), device)
    lut = _GROUNDING_ANCHOR_LUT_CACHE.get(key)
    if lut is not None:
        return lut
    tok2id = bekern_full.FULL_TOKEN_TO_ID if is_bekern_full else data.TOKEN_TO_ID
    flags = [False] * int(vocab_size)
    for tok, tid in tok2id.items():
        ti = int(tid)
        if not (0 <= ti < int(vocab_size)):
            continue
        if (
            tok == "<sys>"
            or tok == "bar"
            or tok.startswith("bar-")
            or tok == "<part>"
            or tok.startswith("part-")
            or tok == "<dir>"
        ):
            flags[ti] = True
    lut = torch.tensor(flags, dtype=torch.bool, device=device)
    _GROUNDING_ANCHOR_LUT_CACHE[key] = lut
    return lut


def compute_visual_grounding_loss(
    model: UniOMRv2Net,
    out: Dict[str, Any],
    target_ids: torch.Tensor,
    *,
    has_content: Optional[torch.Tensor] = None,
    max_anchors: int = 128,
    grid_bins: int = 16,
) -> torch.Tensor:
    """Training-only Flash-safe foreground-mass + 2D over-coverage loss on the last cross-attention bank.

    Operates strictly on up to ``|S| <= 128`` structural anchor positions (``<sys>``, ``bar*``,
    ``<part>``/``part-*``, ``<dir>``) using ``routed_coords``, with zero inference/ONNX overhead.
    """
    dec_h: Optional[torch.Tensor] = out.get("dec_h")
    router_info: Dict[str, Any] = out.get("router_info") or {}
    routed_coords: Optional[torch.Tensor] = router_info.get("routed_coords")
    if (
        dec_h is None
        or routed_coords is None
        or not hasattr(model, "dec_layers")
        or len(model.dec_layers) == 0
    ):
        ref_t = out["logits"] if "logits" in out else target_ids
        return ref_t.new_zeros((), dtype=torch.float32)

    B, T, D = dec_h.shape
    dev = dec_h.device
    is_bf = bool(getattr(model.cfg, "bekern_full", False))
    vocab_size = int(getattr(model.cfg, "vocab_size", 748 if is_bf else 265))
    pad_id = int(model.cfg.resolved_pad_id())
    anchor_lut = _get_grounding_anchor_lut(vocab_size, is_bf, dev)
    t_len = min(T, int(target_ids.shape[1]))
    tgt_slice = target_ids[:, :t_len].to(device=dev)
    is_anchor = anchor_lut[tgt_slice.clamp(0, vocab_size - 1)] & (tgt_slice != pad_id)
    if has_content is not None:
        is_anchor = is_anchor & (has_content.to(device=dev).view(B, 1) > 0.5)

    max_s = max(1, int(max_anchors))
    pos_lists: List[torch.Tensor] = []
    max_found = 0
    for b in range(B):
        pos_b = torch.nonzero(is_anchor[b], as_tuple=False).squeeze(-1)
        if pos_b.numel() > max_s:
            sub_idx = torch.linspace(0, pos_b.numel() - 1, steps=max_s, device=dev).long()
            pos_b = pos_b[sub_idx]
        pos_lists.append(pos_b)
        if pos_b.numel() > max_found:
            max_found = int(pos_b.numel())
    if max_found == 0:
        return dec_h.new_zeros((), dtype=torch.float32)

    anchor_idx = torch.zeros((B, max_found), dtype=torch.long, device=dev)
    anchor_mask = torch.zeros((B, max_found), dtype=torch.float32, device=dev)
    for b, pos_b in enumerate(pos_lists):
        n_b = int(pos_b.numel())
        if n_b > 0:
            anchor_idx[b, :n_b] = pos_b
            anchor_mask[b, :n_b] = 1.0

    # Gather decoder hidden states at <= 128 structural anchors
    last_layer = model.dec_layers[-1]
    ca = last_layer.cross_attn
    proj_dtype = ca.q_proj.weight.dtype
    h_s = dec_h.gather(1, anchor_idx.unsqueeze(-1).expand(B, max_found, D)).to(dtype=proj_dtype)  # (B, S, D)
    q_in = last_layer.norm2(h_s)
    if getattr(ca, "use_mode_gate", False):
        alpha = torch.sigmoid(ca.mode_gate(q_in)).to(q_in.dtype)
        q_mod = (
            q_in * (1.0 + alpha * ca.film_gamma.to(q_in.dtype))
            + alpha * (ca.film_beta.to(q_in.dtype) + ca.q_up(F.silu(ca.q_down(q_in))))
        )
    else:
        q_mod = q_in

    # Fetch last cross-attention bank keys K (prefer already-computed attached cross_banks)
    k_bank: Optional[torch.Tensor] = None
    mpk = out.get("music_past_kvs")
    if isinstance(mpk, dict):
        cbanks = mpk.get("cross_banks") or []
        for entry in reversed(cbanks):
            if entry is not None and entry[0] is not None:
                k_bank = entry[0]
                break
    elif isinstance(mpk, (list, tuple)):
        for entry in reversed(mpk):
            if entry is not None and len(entry) >= 2 and entry[1] is not None and entry[1][0] is not None:
                k_bank = entry[1][0]
                break
    if k_bank is None:
        mem_final = out.get("mem_final")
        if mem_final is None:
            return dec_h.new_zeros((), dtype=torch.float32)
        owner_layer = last_layer
        for lyr in reversed(model.dec_layers):
            if getattr(lyr, "owns_cross_kv", False):
                owner_layer = lyr
                break
        kv_dtype = owner_layer.cross_attn.k_proj.weight.dtype
        _cf = router_info.get("coord_feat")
        k_bank, _ = owner_layer.cross_attn.project_kv(
            mem_final.to(dtype=kv_dtype),
            coord_feat=_cf.to(dtype=kv_dtype) if isinstance(_cf, torch.Tensor) else _cf,
        )

    if getattr(ca, "use_diff_attn", False):
        q_c_raw = ca.q_proj(q_mod).view(B, max_found, ca.n_heads, 2, ca.half_dim)
        q1 = ca.q1_norm(q_c_raw[:, :, :, 0, :]).transpose(1, 2)
        if getattr(ca, "use_coordkey", False) and ca.q_coord_proj is not None and ca.q_s1_norm is not None:
            q_s_raw = ca.q_coord_proj(q_mod).view(B, max_found, ca.n_heads, 2, ca.half_coord_dim)
            q_s1 = ca.q_s1_norm(q_s_raw[:, :, :, 0, :]).transpose(1, 2)
            ck_scale = ca._get_coordkey_scale(q_s1.dtype)
            if ck_scale is not None:
                q_s1 = q_s1 * ck_scale
            q_s = torch.cat([q1, q_s1], dim=-1)
        else:
            q_s = q1
        k_s = k_bank[:, : ca.n_kv_heads]
    else:
        q_c = ca.q_norm(ca.q_proj(q_mod).view(B, max_found, ca.n_heads, ca.head_dim)).transpose(1, 2)
        if getattr(ca, "use_coordkey", False) and ca.q_coord_proj is not None and ca.q_coord_norm is not None:
            q_sp = ca.q_coord_norm(
                ca.q_coord_proj(q_mod).view(B, max_found, ca.n_heads, ca.coord_dim)
            ).transpose(1, 2)
            ck_scale = ca._get_coordkey_scale(q_sp.dtype)
            if ck_scale is not None:
                q_sp = q_sp * ck_scale
            q_s = torch.cat([q_c, q_sp], dim=-1)
        else:
            q_s = q_c
        k_s = k_bank

    n_kv = int(k_s.shape[1])
    if n_kv != ca.n_heads:
        k_s = k_s.repeat_interleave(max(1, ca.n_heads // max(1, n_kv)), dim=1)

    scale = 1.0 / math.sqrt(float(max(1, int(q_s.shape[-1]))))
    scores = torch.matmul(q_s.float(), k_s.float().transpose(-2, -1)) * scale  # (B, H, S, L_mem)
    evm = router_info.get("enc_valid_mask")
    if isinstance(evm, torch.Tensor) and int(evm.shape[-1]) == int(scores.shape[-1]):
        scores = scores.masked_fill(~evm.to(device=dev, dtype=torch.bool)[:, None, None, :], -1e4)
    attn = torch.softmax(scores, dim=-1).mean(dim=1)  # (B, S, L_mem)

    L_mem = int(attn.shape[-1])
    n_bg = max(0, min(L_mem, int(router_info.get("n_bg_summary", 0))))
    L_fg = L_mem - n_bg
    denom_a = anchor_mask.sum().clamp(min=1.0)
    if n_bg > 0 and L_fg > 0:
        fg_mass = attn[:, :, :L_fg].sum(dim=-1)  # (B, S)
        loss_fg = ((1.0 - fg_mass) * anchor_mask).sum() / denom_a
    else:
        loss_fg = attn.new_zeros(())

    if L_fg > 0 and int(routed_coords.shape[1]) >= L_fg:
        gb = max(2, int(grid_bins))
        rc_fg = routed_coords[:, :L_fg].to(device=dev, dtype=torch.float32)
        grid_hw = router_info.get("grid_hw") or (1, 1)
        gh = max(1, int(grid_hw[0]))
        gw = max(1, int(grid_hw[1]))
        y_bin = (rc_fg[:, :, 0] / float(max(1, gh - 1)) * float(gb - 1)).round().long().clamp(0, gb - 1)
        x_bin = (rc_fg[:, :, 1] / float(max(1, gw - 1)) * float(gb - 1)).round().long().clamp(0, gb - 1)
        cell_idx = y_bin * gb + x_bin  # (B, L_fg)
        tok_cov = (attn[:, :, :L_fg] * anchor_mask.unsqueeze(-1)).sum(dim=1)  # (B, L_fg)
        n_cells = gb * gb
        cell_cov = attn.new_zeros((B, n_cells))
        cell_cov.scatter_add_(1, cell_idx, tok_cov)
        occ = attn.new_zeros((B, n_cells))
        occ.scatter_add_(1, cell_idx, torch.ones_like(tok_cov))
        n_occ = (occ > 0.5).float().sum(dim=1, keepdim=True).clamp(min=1.0)
        n_anch_b = anchor_mask.sum(dim=1, keepdim=True)
        tau = (2.0 * n_anch_b / n_occ).clamp(min=1.5)
        over = F.relu(cell_cov - tau)
        valid_b = (n_anch_b.squeeze(1) > 0.5).float()
        loss_cov = (over.sum(dim=1) / n_anch_b.squeeze(1).clamp(min=1.0) * valid_b).sum() / valid_b.sum().clamp(min=1.0)
    else:
        loss_cov = attn.new_zeros(())

    return (loss_fg + loss_cov).to(dtype=torch.float32)


def maybe_hot_reload_deficit_jit_controller(
    deficit_json_path: str,
    deficit_ctrl: Optional[Any],
    jit_render_pool: Optional[Any],
    last_mtime: Optional[float],
    step: int,
    check_every: int = 1000,
) -> Tuple[Optional[Any], Optional[float], bool]:
    """Check ``deficit_json_path`` mtime every ``check_every`` steps and hot-reload DeficitJitController weights."""
    if not deficit_json_path or step <= 0 or (step % max(1, int(check_every)) != 0):
        return deficit_ctrl, last_mtime, False
    p = Path(deficit_json_path)
    if not p.is_file():
        return deficit_ctrl, last_mtime, False
    try:
        cur_mtime = float(p.stat().st_mtime)
    except OSError:
        return deficit_ctrl, last_mtime, False
    if last_mtime is not None and cur_mtime <= float(last_mtime) + 1e-6:
        return deficit_ctrl, last_mtime, False
    from deficit_jit_controller import DeficitJitController  # type: ignore

    ctrl = deficit_ctrl if deficit_ctrl is not None else DeficitJitController()
    ctrl.update_from_file(p)
    pool_kwargs = ctrl.get_pool_kwargs()
    if jit_render_pool is not None:
        upd_fn = getattr(jit_render_pool, "update_weights", None)
        if callable(upd_fn):
            upd_fn(**pool_kwargs)
        else:
            for k, v in pool_kwargs.items():
                if hasattr(jit_render_pool, k):
                    setattr(jit_render_pool, k, v)
    return ctrl, cur_mtime, True


def forward_and_loss_v2(
    model: UniOMRv2Net,
    images: torch.Tensor,
    seq: torch.Tensor,
    *,
    teacher_v1: Optional[UniOMRNet] = None,
    teacher_cache: Optional[TopKTeacherCache] = None,
    sample_ids: Optional[Sequence[str]] = None,
    domains: Optional[Sequence[str]] = None,
    kd_alpha: float = 0.0,
    kd_beta: float = 0.5,
    kd_temp: float = 2.0,
    kd_teacher_ce_cap: float = 0.0,
    kd_rel_adv_margin: Optional[float] = None,
    kd_hw_scale: float = 1.0,
    kd_prob: float = 1.0,
    teacher_max_dim: int = 0,
    cass_prob: float = 0.0,
    cass_batch_prob: float = 1.0,
    cross_style_kl_weight: float = 0.0,
    cross_style_kl_temp: float = 1.0,
    paired_images: Optional[torch.Tensor] = None,
    g11_style_adv_weight: float = 0.0,
    g11_style_adv_warmup_frac: float = 0.25,
    g11_stage: int = 2,
    g11_train_progress: float = 0.0,
    g11_dual_view_prob: float = 0.0,
    g11_dual_view_weight: float = 0.20,
    g11_visual_group_dro: Optional[VisualGroupDRO] = None,
    g11_visual_group_dro_defer_update: bool = False,
    g11_directed_realhw_style: Optional[DirectedRealHWStyleTransfer] = None,
    batch_stream_telemetry: Optional[Sequence[Optional[Mapping[str, Any]]]] = None,
    kind: str = "fullpage",
    mtp_loss_weight: float = 0.30,
    saliency_loss_weight: float = 0.10,
    sys_y_loss_weight: float = 0.25,
    sys_count_loss_weight: float = 0.15,
    sys_staff_bar_loss_weight: float = 0.15,
    staff_seg_loss_weight: float = 0.20,
    stroke_hog_weight: float = 0.15,
    label_smoothing: float = 0.05,
    state_token_loss_weight: float = 1.0,
    expr_token_loss_weight: float = 1.0,
    struct_token_loss_weight: float = 1.0,
    eos_token_loss_weight: float = 1.0,
    logit_z_loss_weight: float = 0.0,
    text_aux_loss_weight: Optional[float] = None,
    text_gate_loss_weight: float = 0.1,
    ce_inv_freq_weights: Optional[torch.Tensor] = None,
    bd3_repair_weight: float = 0.0,
    bd3_n_views: int = 2,
    is_v1_schema: Optional[torch.Tensor] = None,
    has_v1_schema: Optional[bool] = None,
    schema_mask_v1: bool = True,
    layer_masks: Optional[torch.Tensor] = None,
    text_byte_targets: Optional[torch.Tensor] = None,
    text_byte_inputs: Optional[torch.Tensor] = None,
    l3_packed: Optional[Dict[str, Any]] = None,
    sys_y_target: Optional[torch.Tensor] = None,
    sys_y_mask: Optional[torch.Tensor] = None,
    use_sys_y_aux: bool = False,
    sys_y_bands_target: Optional[torch.Tensor] = None,
    vertical_spatial_loss_weight: float = 0.25,
    staff_seg_target: Optional[torch.Tensor] = None,
    trust_masks: Optional[torch.Tensor] = None,
    mask_expressive_ce: Optional[torch.Tensor] = None,
    pseudo_struct_rkl_weight: float = 0.0,
    pseudo_struct_rkl_temp: float = 1.0,
    pseudo_ref_model: Optional[nn.Module] = None,
    pseudo_ref_ema: Optional[GPUEmaShadow] = None,
    pseudo_rkl_damp_struct_ce: bool = True,
    content_hw_px: Optional[torch.Tensor] = None,
    soft_token_weights: Optional[torch.Tensor] = None,
    close_prev_state_idx: Optional[torch.Tensor] = None,
    prose_gt_boxes: Optional[Sequence[Sequence[Dict[str, Any]]]] = None,
    prose_layout_loss_weight: float = 1.0,
    prose_class_weights: Optional[torch.Tensor] = None,
    train_prose_head_only: bool = False,
    cotrain_prose_head: bool = False,
    prose_photometric_aug: bool = False,
    prefix_corrupt_prob: float = 0.0,
    unlikelihood_weight: float = 0.0,
    visual_grounding_loss_weight: float = 0.0,
    tag_insert_loss_weight: float = 0.0,
    upgear_loss_weight: float = 0.0,
    system_ribbon_loss_weight: float = 0.0,
    upgear_targets: Optional[Dict[str, torch.Tensor]] = None,
    system_ribbon_targets: Optional[Dict[str, torch.Tensor]] = None,
    scale_id: Optional[torch.Tensor] = None,
    y_range_norm: Optional[torch.Tensor] = None,
    chunked_ce_tokens: int = 0,
    amp_dtype: Optional[torch.dtype] = None,
    use_bf16: bool = False,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Run one forward + full loss computation (Supervised + Layout Aux + Sobel-HOG + KD + CASS + EXP-U05 M-PLM/RKL)."""
    dev = device if device is not None else images.device
    eff_scale_id: Optional[torch.Tensor] = scale_id
    if eff_scale_id is None and isinstance(l3_packed, dict):
        sid_cand = l3_packed.get("scale_id")
        if isinstance(sid_cand, torch.Tensor):
            eff_scale_id = sid_cand
    if eff_scale_id is not None:
        eff_scale_id = eff_scale_id.to(device=dev, dtype=torch.long)
    eff_y_range_norm: Optional[torch.Tensor] = y_range_norm
    if eff_y_range_norm is None and isinstance(l3_packed, dict):
        yrn_cand = l3_packed.get("y_range_norm")
        if isinstance(yrn_cand, torch.Tensor):
            eff_y_range_norm = yrn_cand
    if eff_y_range_norm is not None:
        eff_y_range_norm = eff_y_range_norm.to(device=dev, dtype=torch.float32)
    eff_content_hw_px: Optional[torch.Tensor] = content_hw_px
    if eff_content_hw_px is None and isinstance(l3_packed, dict):
        chw_cand = l3_packed.get("content_hw_px")
        if isinstance(chw_cand, torch.Tensor):
            eff_content_hw_px = chw_cand
    # Keep eff_content_hw_px on CPU (zero GPU->CPU syncs in _estimate_visual_sys_y_centroids,
    # DynamicTokenRouter, _compute_ink_and_paper_gate, and build_centernet_targets; consumers
    # that need a device tensor transfer the tiny (B, 2) tensor on demand).
    if eff_content_hw_px is not None and eff_content_hw_px.device.type != "cpu":
        eff_content_hw_px = eff_content_hw_px.detach().cpu()

    # Detached ProseLayoutHead-only training fast-path (--train-prose-head-only):
    # Backbone runs under torch.no_grad(), optimizing ONLY model.encoder.prose_layout_head.
    if train_prose_head_only:
        from amp_utils import resolve_cuda_amp_dtype  # type: ignore
        from prose_layout_head import compute_prose_layout_loss  # type: ignore
        from prose_layout_gt import build_centernet_targets  # type: ignore

        prose_head = getattr(getattr(model, "encoder", None), "prose_layout_head", None)
        if prose_head is None:
            raise RuntimeError("--train-prose-head-only requires model.encoder.prose_layout_head to be initialized")
        # Keep frozen backbone/encoder/decoder strictly in .eval() (disables backbone DropPath)
        # while preserving prose_head.training state.
        was_prose_training = bool(prose_head.training)
        if model.training or (getattr(model, "backbone", None) is not None and model.backbone.training):
            model.eval()
            if was_prose_training:
                prose_head.train()
        eff_amp_dtype = (
            amp_dtype
            if amp_dtype is not None
            else (resolve_cuda_amp_dtype(dev) if (use_bf16 and dev.type == "cuda") else None)
        )
        amp_ctx_pl = (
            torch.autocast(device_type=dev.type, dtype=eff_amp_dtype)
            if (eff_amp_dtype is not None and dev.type == "cuda")
            else contextlib.nullcontext()
        )
        in_imgs = images
        if prose_photometric_aug and prose_head.training:
            # Geometry-preserving photometric jitter (zero pixel shift -> exact prose_gt_boxes alignment)
            with torch.no_grad():
                x_aug = in_imgs.float()
                bsz_a = int(x_aug.shape[0])
                contrast = torch.empty((bsz_a, 1, 1, 1), device=x_aug.device).uniform_(0.80, 1.20)
                bright = torch.empty((bsz_a, 1, 1, 1), device=x_aug.device).uniform_(-0.10, 0.10)
                noise_std = torch.empty((bsz_a, 1, 1, 1), device=x_aug.device).uniform_(0.0, 0.03)
                x_aug = ((x_aug - 0.5) * contrast + 0.5 + bright + torch.randn_like(x_aug) * noise_std).clamp(0.0, 1.0)
                in_imgs = x_aug.to(dtype=in_imgs.dtype)
        with amp_ctx_pl:
            with torch.no_grad():
                _, _, p3 = model.backbone(in_imgs, return_pyramid=True)
            bsz_pl = int(images.shape[0])
            if eff_content_hw_px is None:
                eff_content_hw_px = torch.tensor(
                    [[float(images.shape[-2]), float(images.shape[-1])]],
                    dtype=torch.float32,
                ).expand(bsz_pl, 2)
            prose_out = prose_head(p3.detach(), content_hw_px=eff_content_hw_px)
            eff_gt_boxes = prose_gt_boxes
            if eff_gt_boxes is None and isinstance(l3_packed, dict):
                eff_gt_boxes = l3_packed.get("prose_gt_boxes")
            if eff_gt_boxes is None:
                eff_gt_boxes = [[] for _ in range(bsz_pl)]
            pl_targets = build_centernet_targets(
                eff_gt_boxes,
                h3=int(p3.shape[2]),
                w3=int(p3.shape[3]),
                content_hw_px=eff_content_hw_px,
            )
            pl_losses = compute_prose_layout_loss(prose_out, pl_targets, class_weights=prose_class_weights)
        zero_s = pl_losses["total_loss"].new_zeros(())
        losses_pl: Dict[str, torch.Tensor] = {
            "loss": pl_losses["total_loss"] * float(prose_layout_loss_weight),
            "prose_layout_loss": pl_losses["total_loss"],
            "prose_heatmap_loss": pl_losses["heatmap_loss"],
            "prose_box_loss": pl_losses["box_loss"],
            "prose_giou_loss": pl_losses["giou_loss"],
            "prose_orient_loss": pl_losses["orient_loss"],
            "ce_loss": zero_s,
            "mtp_loss": zero_s,
            "stroke_hog_loss": zero_s,
            "kd_loss": zero_s,
        }
        out_pl: Dict[str, Any] = {
            "prose_layout_out": prose_out,
            "router_info": {"n_in": 0, "n_out": 0},
        }
        return losses_pl, out_pl

    tgt_in = seq[:, :-1]
    tgt_out_raw = seq[:, 1:]

    # Per-row <prev_state>...</prev_state> prefix index (index of </prev_state> in tgt_out_raw, or -1).
    eff_close_ps_idx: Optional[torch.Tensor] = close_prev_state_idx
    post_ps_out: Optional[torch.Tensor] = None
    if bool(getattr(model.cfg, "bekern_full", False)) and tgt_out_raw.shape[1] > 0:
        if eff_close_ps_idx is None and isinstance(l3_packed, dict):
            cps_cand = l3_packed.get("close_prev_state_idx")
            if isinstance(cps_cand, torch.Tensor):
                eff_close_ps_idx = cps_cand
        if eff_close_ps_idx is not None:
            eff_close_ps_idx = (
                eff_close_ps_idx.to(device=tgt_out_raw.device, dtype=torch.long)
                if isinstance(eff_close_ps_idx, torch.Tensor)
                else torch.as_tensor(eff_close_ps_idx, device=tgt_out_raw.device, dtype=torch.long)
            ).view(-1)
        else:
            is_ps_close = tgt_out_raw == bekern_full.PREV_STATE_CLOSE_ID
            has_ps_close = is_ps_close.any(dim=1)
            eff_close_ps_idx = torch.where(
                has_ps_close,
                is_ps_close.to(torch.long).argmax(dim=1),
                torch.full((int(tgt_out_raw.shape[0]),), -1, device=tgt_out_raw.device, dtype=torch.long),
            )
        _pos_out = torch.arange(int(tgt_out_raw.shape[1]), device=tgt_out_raw.device, dtype=torch.long).unsqueeze(0)
        post_ps_out = _pos_out > eff_close_ps_idx.unsqueeze(1)

    # Continuous [0, 1] soft M-PLM per-token weights (Sub-Shift 3C)
    eff_soft_w: Optional[torch.Tensor] = soft_token_weights
    if eff_soft_w is None and isinstance(l3_packed, dict):
        sw_cand = l3_packed.get("soft_token_weights")
        if isinstance(sw_cand, torch.Tensor):
            eff_soft_w = sw_cand
    sw_out: Optional[torch.Tensor] = None
    page_valid_sw: Optional[torch.Tensor] = None
    if eff_soft_w is not None:
        from soft_mplm_weights import page_valid_mask_from_token_weights  # type: ignore

        sw_t = eff_soft_w.to(device=tgt_out_raw.device, dtype=torch.float32)
        if sw_t.shape[1] == seq.shape[1]:
            sw_out = sw_t[:, 1:]
        else:
            sw_out = sw_t[:, : tgt_out_raw.shape[1]]
        if post_ps_out is not None:
            sw_out = sw_out * post_ps_out.to(dtype=torch.float32)
        page_valid_sw = page_valid_mask_from_token_weights(sw_out)

    # EXP-U05 M-PLM: opt-in per-token/measure trust mask. Keeps tgt_in 100% intact for full
    # autoregressive context while masking untrusted tgt_out positions to PAD_ID (0 CE loss).
    eff_trust_masks = trust_masks
    if eff_trust_masks is None and isinstance(l3_packed, dict):
        tm_cand = l3_packed.get("trust_masks")
        if isinstance(tm_cand, torch.Tensor):
            eff_trust_masks = tm_cand
    eff_mask_expr = mask_expressive_ce
    if eff_mask_expr is None and isinstance(l3_packed, dict):
        me_cand = l3_packed.get("mask_expressive_ce")
        if isinstance(me_cand, torch.Tensor):
            eff_mask_expr = me_cand
    pad_tok_eff = bekern_full.PAD_ID if bool(getattr(model.cfg, "bekern_full", False)) else PAD_ID
    orig_tgt_out_raw = tgt_out_raw
    orig_post_ps_out = post_ps_out

    # Structured corrupted-prefix self-correction (--prefix-corrupt-prob > 0, training only).
    # Keeps orig_tgt_out_raw intact for sys_count_target and ANDs loss_valid_mask into eff_trust_masks.
    if float(prefix_corrupt_prob) > 0.0 and model.training and int(seq.shape[1]) >= 2:
        from prefix_corrupt import corrupt_bekern_prefix  # type: ignore

        bsz_pc, t_seq_pc = int(seq.shape[0]), int(seq.shape[1])
        must_keep_len_pc = (
            (eff_soft_w is not None)
            or (text_byte_targets is not None)
            or (isinstance(l3_packed, dict) and bool(l3_packed.get("has_spans", False)))
            or (eff_trust_masks is not None)
            or (teacher_cache is not None)
        )
        new_rows_pc: List[List[int]] = []
        new_masks_pc: List[List[bool]] = []
        any_corrupted_pc = False
        seq_cpu_list = seq.detach().cpu().tolist()
        for bi_pc in range(bsz_pc):
            row_raw = seq_cpu_list[bi_pc]
            # Strip trailing pad tokens while preserving internal structure
            end_pc = len(row_raw)
            while end_pc > 0 and int(row_raw[end_pc - 1]) == pad_tok_eff:
                end_pc -= 1
            if end_pc >= 6 and random.random() < float(prefix_corrupt_prob):
                c_toks, c_mask = corrupt_bekern_prefix(
                    row_raw[:end_pc],
                    rng=random,
                    max_seq_len=t_seq_pc,
                    has_l3_spans=must_keep_len_pc,
                )
                if len(c_toks) < t_seq_pc:
                    pad_n_pc = t_seq_pc - len(c_toks)
                    c_toks = c_toks + [pad_tok_eff] * pad_n_pc
                    c_mask = c_mask + [True] * pad_n_pc
                elif len(c_toks) > t_seq_pc:
                    c_toks = c_toks[:t_seq_pc]
                    c_mask = c_mask[:t_seq_pc]
                new_rows_pc.append(c_toks)
                new_masks_pc.append(c_mask)
                any_corrupted_pc = True
            else:
                new_rows_pc.append(row_raw)
                new_masks_pc.append([True] * t_seq_pc)
        if any_corrupted_pc:
            seq_pc_t = torch.tensor(new_rows_pc, device=seq.device, dtype=seq.dtype)
            pc_valid_t = torch.tensor(new_masks_pc, device=seq.device, dtype=torch.bool)
            tgt_in = seq_pc_t[:, :-1]
            tgt_out_raw = seq_pc_t[:, 1:]
            if eff_trust_masks is None:
                eff_trust_masks = pc_valid_t
            else:
                eff_trust_masks = eff_trust_masks.to(device=seq.device, dtype=torch.bool) & pc_valid_t

    tm_out: Optional[torch.Tensor] = None
    if eff_trust_masks is not None:
        tm_out = eff_trust_masks[:, 1:].to(device=tgt_out_raw.device, dtype=torch.bool)
        tgt_out = torch.where(tm_out, tgt_out_raw, torch.full_like(tgt_out_raw, pad_tok_eff))
    else:
        tgt_out = tgt_out_raw

    # Gate BD3 / ModeGate / aux targets on pages rejected by soft M-PLM prefix-integrity gate
    tgt_out_for_loss = tgt_out
    if page_valid_sw is not None and not bool(page_valid_sw.all()):
        tgt_out_for_loss = torch.where(
            page_valid_sw.unsqueeze(1),
            tgt_out,
            torch.full_like(tgt_out, pad_tok_eff),
        )

    # Derive exact system count target from uncorrupted <sys> separator occurrences after </prev_state> (0 syncs).
    # Empty targets (<bos> [<schema:*>] <eos> only, e.g. neg_control) get sys_count_target = 0.0.
    non_content_sc = (orig_tgt_out_raw == PAD_ID) | (orig_tgt_out_raw == EOS_ID)
    if orig_post_ps_out is not None:
        non_content_sc = non_content_sc | (~orig_post_ps_out)
    if bool(getattr(model.cfg, "bekern_full", False)):
        for _sid in bekern_full.SCHEMA_TOKEN_IDS:
            non_content_sc = non_content_sc | (orig_tgt_out_raw == int(_sid))
    has_content = (~non_content_sc).any(dim=1).to(torch.float32)
    is_sys_post = (orig_tgt_out_raw == SYS_ID) & (orig_post_ps_out if orig_post_ps_out is not None else True)
    sys_count_target = has_content * (is_sys_post.sum(dim=1).to(torch.float32) + 1.0)
    if page_valid_sw is not None:
        sys_count_target = torch.where(
            page_valid_sw,
            sys_count_target,
            torch.full_like(sys_count_target, -1.0),
        )

    # EXP-ARCH-03: opt-in normalized vertical-progress targets for SysYHead on full-page batches.
    if sys_y_target is None and use_sys_y_aux and kind == "fullpage" and sys_y_loss_weight > 0.0:
        sys_y_target = build_sys_y_targets(
            tgt_out_raw,
            sys_token_id=SYS_ID,
            pad_token_id=PAD_ID,
            eos_token_id=EOS_ID,
            images=images,
            content_hw_px=eff_content_hw_px,
            close_prev_state_idx=eff_close_ps_idx,
        )
        if eff_y_range_norm is not None:
            yr_t = eff_y_range_norm.to(device=sys_y_target.device, dtype=torch.float32)
            if yr_t.ndim == 1:
                y0_t, y1_t = yr_t[0], yr_t[1]
            else:
                y0_t = yr_t[:, 0:1]
                y1_t = yr_t[:, 1:2]
            sys_y_target = torch.where(
                sys_y_target >= 0.0,
                (y0_t + sys_y_target * (y1_t - y0_t)).clamp(0.0, 1.0),
                sys_y_target,
            )
        if tm_out is not None:
            sys_y_target = torch.where(tm_out, sys_y_target, torch.full_like(sys_y_target, -1.0))
    if sys_y_target is not None and page_valid_sw is not None:
        sys_y_target = torch.where(
            page_valid_sw.unsqueeze(1),
            sys_y_target,
            torch.full_like(sys_y_target, -1.0),
        )

    # Determine which aux heads actually have active targets & weights so dead heads are skipped.
    need_sys_y = (sys_y_target is not None) and (sys_y_loss_weight > 0.0)
    need_band_sys_count = (
        getattr(model, "band_bias_alpha", None) is not None
        and getattr(model, "vprofile_struct_head", None) is None
    )
    need_sys_count = (sys_count_loss_weight > 0.0) or need_band_sys_count
    need_staff_seg = (staff_seg_target is not None) and (staff_seg_loss_weight > 0.0)
    need_stroke_hog = stroke_hog_weight > 0.0
    need_any_enc_aux = need_sys_count or need_staff_seg or need_stroke_hog
    _raw_m_pl = getattr(model, "_orig_mod", model)
    _prose_head_pl = getattr(getattr(_raw_m_pl, "encoder", None), "prose_layout_head", None)
    eff_cotrain_gt_boxes = prose_gt_boxes
    if eff_cotrain_gt_boxes is None and isinstance(l3_packed, Mapping):
        eff_cotrain_gt_boxes = l3_packed.get("prose_gt_boxes")
    has_cotrain_prose_boxes = (
        bool(cotrain_prose_head)
        and (not train_prose_head_only)
        and (eff_cotrain_gt_boxes is not None)
        and (_prose_head_pl is not None)
    )

    amp_ctx = (
        torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
        if (use_bf16 and dev.type == "cuda")
        else contextlib.nullcontext()
    )

    # G11 GPU Model Visual Invariance pre-forward hooks (0 overhead when all G11 flags are off)
    _g11_has_fda = getattr(model, "batch_fda", None) is not None
    _g11_has_pol = getattr(model, "polarity_aug", None) is not None
    _g11_has_adv = (float(g11_style_adv_weight) > 0.0) and (getattr(model, "style_adv_head", None) is not None)
    if _g11_has_pol:
        model.polarity_aug.set_schedule_state(
            stage=int(g11_stage),
            train_progress=float(g11_train_progress),
        )
    if _g11_has_adv:
        _grl_max_lam = float(getattr(model.cfg, "g11_style_adv_lambda", 1.0))
        _grl_lam = compute_g11_grl_lambda(
            float(g11_train_progress),
            max_lambda=_grl_max_lam,
            warmup_frac=float(g11_style_adv_warmup_frac),
        )
        model.style_adv_head.set_lambda(_grl_lam)
    g11_is_neg_control: Optional[torch.Tensor] = None
    g11_offline_polarity: Optional[torch.Tensor] = None
    g11_nc_list: Optional[List[bool]] = None
    _g11_has_dir_realhw = (
        model.training
        and (g11_directed_realhw_style is not None)
        and (float(getattr(g11_directed_realhw_style, "p", 0.0)) > 0.0)
    )
    if _g11_has_fda or _g11_has_pol or _g11_has_adv or _g11_has_dir_realhw:
        _hc_cpu = (
            l3_packed.get("has_content_cpu")
            if isinstance(l3_packed, Mapping)
            else None
        )
        g11_is_neg_control, g11_offline_polarity, g11_nc_list = extract_g11_neg_control_and_polarity(
            batch_stream_telemetry=batch_stream_telemetry,
            domains=domains,
            has_content=has_content,
            batch_size=int(images.shape[0]),
            device=images.device,
            has_content_cpu=_hc_cpu,
            return_nc_list=True,
        )
    if _g11_has_dir_realhw and g11_directed_realhw_style is not None:
        _is_bf_dir = bool(getattr(model.cfg, "bekern_full", False))
        _sd_tok_id = int(
            (bekern_full.FULL_TOKEN_TO_ID if _is_bf_dir else data.TOKEN_TO_ID).get("<staff-def>", -1)
        )
        _staves_cpu = (
            l3_packed.get("staves_per_sample")
            if isinstance(l3_packed, Mapping)
            else None
        )
        g11_directed_realhw_style.observe_batch(
            images,
            domains=domains,
            batch_stream_telemetry=batch_stream_telemetry,
            nc_list=g11_nc_list,
        )
        images = g11_directed_realhw_style.apply_batch(
            images,
            domains=domains,
            batch_stream_telemetry=batch_stream_telemetry,
            nc_list=g11_nc_list,
            staves_per_sample=_staves_cpu,
            seq=(seq if _staves_cpu is None else None),
            staff_def_id=_sd_tok_id,
        )

    with amp_ctx:
        with _skip_dead_aux_heads(
            model,
            skip_sys_y=not need_sys_y,
            skip_sys_count=not need_sys_count,
            skip_staff_seg=(
                (not need_staff_seg)
                and (not bool(getattr(model.cfg, "staff_geometry_field", False)))
                and (not bool(getattr(model.cfg, "enable_vprofile_struct_head", False)))
            ),
            skip_stroke_hog=not need_stroke_hog,
        ):
            cass_bp = float(max(0.0, min(1.0, cass_batch_prob)))
            run_cass = (
                cass_prob > 0.0
                and kind != "strip"
                and tgt_in.shape[1] > 1
                and (cass_bp >= 1.0 or (cass_bp > 0.0 and random.random() < cass_bp))
            )
            _eff_chunk_ce = int(chunked_ce_tokens)
            _need_full_logits = (
                (float(kd_alpha) > 0.0 and float(kd_prob) > 0.0)
                or (float(pseudo_struct_rkl_weight) > 0.0)
                or (float(cross_style_kl_weight) > 0.0)
                or (paired_images is not None)
            )
            use_defer_lm_head = (_eff_chunk_ce > 0) and (not _need_full_logits) and (not run_cass)
            want_visual_grounding = (float(visual_grounding_loss_weight) > 0.0) and model.training
            if run_cass:
                mem_levels, aux_enc, router_info = model.encode_image(
                    images,
                    return_aux=need_any_enc_aux,
                    scale_id=eff_scale_id,
                    y_range_norm=eff_y_range_norm,
                    content_hw_px=eff_content_hw_px,
                    return_prose=(True if has_cotrain_prose_boxes else None),
                    is_neg_control=g11_is_neg_control,
                    offline_polarity=g11_offline_polarity,
                )
                mem_det = tuple(m.detach() for m in mem_levels)
                coord_feat = router_info.get("coord_feat")
                coord_det = coord_feat.detach() if coord_feat is not None else None
                draft_extra: Dict[str, Any] = {}
                if (
                    aux_enc.get("vprofile_sys_pred") is not None
                    and aux_enc.get("vprofile_staves_pred") is not None
                ):
                    draft_extra["vprofile_struct"] = (
                        aux_enc["vprofile_sys_pred"].detach(),
                        aux_enc["vprofile_staves_pred"].detach(),
                    )
                if aux_enc.get("vprofile_sys_pred") is not None:
                    draft_extra["band_n_sys_est"] = aux_enc["vprofile_sys_pred"].detach()
                elif aux_enc.get("sys_count_pred") is not None:
                    draft_extra["band_n_sys_est"] = aux_enc["sys_count_pred"].detach()
                elif router_info.get("sys_count_pred") is not None:
                    draft_extra["band_n_sys_est"] = router_info["sys_count_pred"].detach()
                if router_info.get("mem_y_norm") is not None:
                    draft_extra["mem_y_norm"] = router_info["mem_y_norm"].detach()
                was_training = model.training
                try:
                    model.eval()
                    with torch.no_grad():
                        draft_logits, _, _, _, _ = model._decode_tokens_impl(
                            tgt_in,
                            mem_det,
                            return_mtp=False,
                            return_aux=False,
                            apply_tok_dropout=False,
                            coord_feat=coord_det,
                            out_extra=draft_extra,
                        )
                        pred_ids = draft_logits.argmax(dim=-1)
                finally:
                    model.train(was_training)
                del draft_logits
                with torch.no_grad():
                    tail_in = tgt_in[:, 1:]
                    c_pad = model.cfg.resolved_pad_id()
                    c_bos = model.cfg.resolved_bos_id()
                    c_eos = model.cfg.resolved_eos_id()
                    c_sys = model.cfg.resolved_sys_id()
                    cass_mask = (
                        (torch.rand_like(tail_in, dtype=torch.float32) < cass_prob)
                        & (tail_in != c_pad)
                        & (tail_in != c_bos)
                        & (tail_in != c_eos)
                        & (tail_in != c_sys)
                        & (pred_ids[:, :-1] != c_eos)
                        & (pred_ids[:, :-1] != c_sys)
                    )
                    if bool(getattr(model.cfg, "bekern_full", False)):
                        _ms_key = (tail_in.device, tail_in.dtype)
                        ms_ids = _CASS_MS_IDS_CACHE.get(_ms_key)
                        if ms_ids is None:
                            _prot_ids = (
                                set(bekern_full.MODE_SWITCH_TOKEN_IDS)
                                | set(bekern_full.SCHEMA_TOKEN_IDS)
                                | {bekern_full.PREV_STATE_OPEN_ID, bekern_full.PREV_STATE_CLOSE_ID}
                            )
                            ms_ids = torch.tensor(
                                sorted(_prot_ids),
                                device=tail_in.device,
                                dtype=tail_in.dtype,
                            )
                            _CASS_MS_IDS_CACHE[_ms_key] = ms_ids
                        cass_mask = (
                            cass_mask
                            & (~torch.isin(tail_in, ms_ids))
                            & (~torch.isin(pred_ids[:, :-1], ms_ids))
                        )
                    if eff_close_ps_idx is not None and tail_in.shape[1] > 0:
                        _tail_pos = torch.arange(
                            int(tail_in.shape[1]), device=tail_in.device, dtype=torch.long
                        ).unsqueeze(0)
                        cass_mask = cass_mask & (_tail_pos > eff_close_ps_idx.unsqueeze(1))
                    dec_in = torch.cat(
                        [tgt_in[:, :1], torch.where(cass_mask, pred_ids[:, :-1], tail_in)],
                        dim=1,
                    )
                cass_extra: Dict[str, Any] = {}
                if want_visual_grounding:
                    cass_extra["want_dec_h"] = True
                if (
                    aux_enc.get("vprofile_sys_pred") is not None
                    and aux_enc.get("vprofile_staves_pred") is not None
                ):
                    cass_extra["vprofile_struct"] = (
                        aux_enc["vprofile_sys_pred"],
                        aux_enc["vprofile_staves_pred"],
                    )
                if aux_enc.get("vprofile_sys_pred") is not None:
                    cass_extra["band_n_sys_est"] = aux_enc["vprofile_sys_pred"].detach()
                elif aux_enc.get("sys_count_pred") is not None:
                    cass_extra["band_n_sys_est"] = aux_enc["sys_count_pred"].detach()
                elif router_info.get("sys_count_pred") is not None:
                    cass_extra["band_n_sys_est"] = router_info["sys_count_pred"].detach()
                if router_info.get("mem_y_norm") is not None:
                    cass_extra["mem_y_norm"] = router_info["mem_y_norm"]
                logits, mtp_logits, sys_y_pred, text_logits, _ = model._decode_tokens_impl(
                    dec_in,
                    mem_levels,
                    return_mtp=(model.cfg.mtp_k > 1),
                    return_aux=(
                        need_sys_y
                        or (model.lm_head_text is not None)
                        or (model.sys_staff_bar_head is not None)
                    ),
                    apply_tok_dropout=False,
                    coord_feat=coord_feat,
                    targets=tgt_out,
                    out_extra=cass_extra,
                )
                out: Dict[str, Any] = {
                    "logits": logits,
                    "mtp_logits": mtp_logits,
                    "sys_y_pred": sys_y_pred,
                    "sys_staff_bar_pred": cass_extra.get("sys_staff_bar_pred"),
                    "sys_count_pred": aux_enc["sys_count_pred"],
                    "staff_seg_logits": aux_enc["staff_seg_logits"],
                    "stroke_hog_pred": aux_enc["stroke_hog_pred"],
                    "router_info": router_info,
                }
                if aux_enc.get("rect_dy") is not None:
                    out["rect_dy"] = aux_enc["rect_dy"]
                if aux_enc.get("style_adv_logits") is not None:
                    out["style_adv_logits"] = aux_enc["style_adv_logits"]
                if aux_enc.get("vprofile_sys_pred") is not None:
                    out["vprofile_sys_pred"] = aux_enc["vprofile_sys_pred"]
                    out["vprofile_staves_pred"] = aux_enc["vprofile_staves_pred"]
                if aux_enc.get("vertical_spatial_layout") is not None:
                    out["vertical_spatial_layout"] = aux_enc["vertical_spatial_layout"]
                if router_info.get("prose_layout_out") is not None:
                    out["prose_layout_out"] = router_info["prose_layout_out"]
                if "mtp_logits_stacked" in cass_extra:
                    out["mtp_logits_stacked"] = cass_extra["mtp_logits_stacked"]
                if text_logits is not None:
                    out["text_logits"] = text_logits
                if "text_gate_logits" in cass_extra:
                    out["text_gate_logits"] = cass_extra["text_gate_logits"]
                if "dec_h" in cass_extra:
                    out["dec_h"] = cass_extra["dec_h"]
                if (
                    model.bd3_repair_head is not None
                    or model.cfg.bekern_full
                    or float(g11_dual_view_prob) > 0.0
                    or want_visual_grounding
                    or getattr(model, "tag_insert_editor", None) is not None
                ):
                    out["mem_final"] = mem_levels[-1]
                if model.cfg.bekern_full:
                    out["mem_levels"] = mem_levels
                    out["tgt_ids"] = dec_in
                    if "music_past_kvs" in cass_extra:
                        out["music_past_kvs"] = cass_extra["music_past_kvs"]
            else:
                out = model(
                    images,
                    tgt_in,
                    return_aux=(
                        need_any_enc_aux
                        or need_sys_y
                        or (model.lm_head_text is not None)
                        or (model.sys_staff_bar_head is not None)
                    ),
                    return_mtp=(model.cfg.mtp_k > 1),
                    targets=tgt_out_for_loss,
                    scale_id=eff_scale_id,
                    y_range_norm=eff_y_range_norm,
                    content_hw_px=eff_content_hw_px,
                    return_prose=(True if has_cotrain_prose_boxes else None),
                    is_neg_control=g11_is_neg_control,
                    offline_polarity=g11_offline_polarity,
                    return_dec_h=want_visual_grounding,
                    defer_lm_head=use_defer_lm_head,
                )

        # Optional per-token CE upweighting on musical state tokens (time-*, key*, clef-*, tuplet-start-*)
        # and/or expressive tokens (dyn-*, hairpin-*, slur-*, tie-*, art-*, fermata, stacc, accent, tenuto, ottava-*).
        # Passed directly into model.compute_loss so F.cross_entropy runs ONCE instead of twice.
        # Default 1.0 leaves ce_token_weights=None (zero overhead & 100% bit-identical to unweighted CE).
        rkl_w = float(pseudo_struct_rkl_weight)
        bsz_rkl = int(tgt_out_raw.shape[0])
        if domains is not None:
            pseudo_idx_list = [i for i, d in enumerate(domains) if _is_pseudo_domain(d)]
        else:
            pseudo_idx_list = list(range(bsz_rkl)) if rkl_w > 0.0 else []
        st_w = float(state_token_loss_weight)
        ex_w = float(expr_token_loss_weight)
        ce_token_weights: Optional[torch.Tensor] = None
        sr_w = float(struct_token_loss_weight)
        eos_w = float(eos_token_loss_weight)
        _damp_pseudo_struct_mixed = False
        if (
            rkl_w > 0.0
            and bool(pseudo_rkl_damp_struct_ce)
            and sr_w > 1.0
            and len(pseudo_idx_list) > 0
            and bsz_rkl > 0
        ):
            # Eliminate gradient tug-of-war on real_hw_pseudo rows where
            # struct_token_loss_weight (e.g. 3.0) pulls toward noisy pseudo structural
            # tokens while EXP-U05 Reverse-KL (e.g. 0.25) locks them to the frozen ref.
            if len(pseudo_idx_list) == bsz_rkl:
                sr_w = 1.0
            else:
                # Mixed batch (e.g. B=2 with 1 clean + 1 pseudo): keep sr_w on clean/GOLD rows
                # and damp structural-token CE per-row on pseudo_idx_list right after compute_loss.
                _damp_pseudo_struct_mixed = True
        ref_out_t: torch.Tensor = out["logits"] if out.get("logits") is not None else out["dec_h"]
        v_out_sz = int(out["logits"].shape[-1]) if out.get("logits") is not None else int(model.cfg.vocab_size)
        if st_w != 1.0 or ex_w != 1.0 or sr_w != 1.0 or eos_w != 1.0:
            ce_token_weights = build_ce_token_weights(
                v_out_sz,
                state_weight=st_w,
                expr_weight=ex_w,
                device=ref_out_t.device,
                dtype=ref_out_t.dtype,
                struct_weight=sr_w,
                eos_weight=eos_w,
            )
        if ce_inv_freq_weights is not None:
            inv_w = ce_inv_freq_weights.to(device=ref_out_t.device, dtype=ref_out_t.dtype)
            if int(inv_w.numel()) == v_out_sz:
                ce_token_weights = inv_w if ce_token_weights is None else (ce_token_weights * inv_w)

        # Derive 4-bit layer_masks for bekern-full models from batch layer_masks or <schema:*> prefix tokens.
        eff_layer_masks: Optional[torch.Tensor] = layer_masks
        if bool(getattr(model.cfg, "bekern_full", False)) and eff_layer_masks is None:
            bsz_lm = int(tgt_out.shape[0])
            default_bits = bekern_full.SCHEMA_LAYER_BITS["v2a"]
            eff_layer_masks = torch.full(
                (bsz_lm,), default_bits, device=tgt_out.device, dtype=torch.long
            )
            if is_v1_schema is not None:
                v1_b = is_v1_schema.to(device=tgt_out.device, dtype=torch.bool)
                eff_layer_masks = torch.where(
                    v1_b,
                    torch.full_like(eff_layer_masks, bekern_full.SCHEMA_LAYER_BITS["v1"]),
                    eff_layer_masks,
                )
            if tgt_out_raw.shape[1] > 0:
                if eff_close_ps_idx is not None:
                    schema_pos = (eff_close_ps_idx + 1).clamp(min=0, max=tgt_out_raw.shape[1] - 1)
                    first_toks = tgt_out_raw.gather(1, schema_pos.unsqueeze(1)).squeeze(1)
                else:
                    first_toks = tgt_out_raw[:, 0]
                for s_tok, s_bits in bekern_full.SCHEMA_TOKEN_TO_BITS.items():
                    s_tid = bekern_full.FULL_TOKEN_TO_ID[s_tok]
                    eff_layer_masks = torch.where(
                        first_toks == s_tid,
                        torch.full_like(eff_layer_masks, s_bits),
                        eff_layer_masks,
                    )

        # Schema conditioning: mask the 28 bekern+v2a-only token logits to -1e4 on v1 rows
        # (disabled when 4-bit layer_masks is active for bekern-full).
        # Preserve s_logits_raw BEFORE mutating out["logits"] so 265-vocab KD never sees -1e4 spikes.
        s_logits_raw: Optional[torch.Tensor] = out.get("logits")
        applied_v1_mask = False
        n_v2a_masked = 0
        v_dim_masked = 0
        v2a_ids: Optional[torch.Tensor] = None
        _do_v1_mask = (
            (eff_layer_masks is None)
            and schema_mask_v1
            and is_v1_schema is not None
            and (bool(has_v1_schema) if has_v1_schema is not None else bool(is_v1_schema.any()))
        )
        if _do_v1_mask:
            v_dim_masked = v_out_sz
            v2a_ids = _get_v2a_token_ids(v_dim_masked, ref_out_t.device)
            if v2a_ids.numel() > 0:
                row_mask = is_v1_schema.to(device=ref_out_t.device, dtype=torch.bool).view(-1, 1, 1)
                v2a_col_11v, mask_val = _get_v2a_mask_tensors(
                    v_dim_masked, ref_out_t.device, ref_out_t.dtype
                )
                mask_btv = row_mask & v2a_col_11v
                if s_logits_raw is not None:
                    out["logits"] = torch.where(mask_btv, mask_val, s_logits_raw)
                out["v1_mask_btv"] = mask_btv  # active-class-only label smoothing (no logit-shift drift)
                # When label_smoothing > 0, _ActiveClassLabelSmoothedCE masks v1_mask_btv in-place,
                # so pre-masking mtp_logits with torch.where would only waste 3-4x (B, T, V) copies.
                if out.get("mtp_logits") and float(label_smoothing) <= 0.0:
                    out["mtp_logits"] = [
                        torch.where(mask_btv, mask_val, ml) for ml in out["mtp_logits"]
                    ]
                applied_v1_mask = True
                n_v2a_masked = int(v2a_ids.numel())

        extra_loss_kwargs: Dict[str, Any] = {}
        if applied_v1_mask and v2a_ids is not None:
            _m_cls = type(model)
            _has_v1_kw = _COMPUTE_LOSS_SCHEMA_KWARGS_CACHE.get(_m_cls)
            if _has_v1_kw is None:
                import inspect
                _cl_params = inspect.signature(model.compute_loss).parameters
                _has_v1_kw = (
                    "is_v1_schema" in _cl_params,
                    "v2a_token_ids" in _cl_params,
                    "has_v1_schema" in _cl_params,
                )
                _COMPUTE_LOSS_SCHEMA_KWARGS_CACHE[_m_cls] = _has_v1_kw
            if _has_v1_kw[0]:
                extra_loss_kwargs["is_v1_schema"] = is_v1_schema
            if _has_v1_kw[1]:
                extra_loss_kwargs["v2a_token_ids"] = v2a_ids
            if _has_v1_kw[2]:
                extra_loss_kwargs["has_v1_schema"] = True

        if eff_layer_masks is not None:
            extra_loss_kwargs["layer_masks"] = eff_layer_masks
        if eff_close_ps_idx is not None:
            extra_loss_kwargs["close_prev_state_idx"] = eff_close_ps_idx
        eff_l3_packed = l3_packed
        eff_tbt = text_byte_targets
        eff_tbi = text_byte_inputs
        eff_text_aux_w_call = text_aux_loss_weight
        eff_bd3_w_call = bd3_repair_weight
        if page_valid_sw is not None and not bool(page_valid_sw.all()):
            if not bool(page_valid_sw.any()):
                eff_text_aux_w_call = 0.0
                eff_bd3_w_call = 0.0
                eff_l3_packed = None
            elif isinstance(l3_packed, dict) and l3_packed.get("indices_list"):
                pv_cpu = page_valid_sw.detach().cpu().tolist()
                orig_idxs = list(l3_packed["indices_list"])
                keep_pos = [ii for ii, b_orig in enumerate(orig_idxs) if b_orig < len(pv_cpu) and pv_cpu[b_orig]]
                if not keep_pos:
                    eff_l3_packed = {**l3_packed, "indices_list": [], "meta": None, "indices": None}
                elif len(keep_pos) < len(orig_idxs):
                    kp_t = torch.tensor(keep_pos, device=dev, dtype=torch.long)
                    meta_old = l3_packed.get("meta")
                    idx_old = l3_packed.get("indices")
                    eff_l3_packed = {
                        **l3_packed,
                        "indices_list": [orig_idxs[ii] for ii in keep_pos],
                        "meta": meta_old.index_select(1, kp_t) if isinstance(meta_old, torch.Tensor) else None,
                        "indices": idx_old.index_select(0, kp_t) if isinstance(idx_old, torch.Tensor) else None,
                    }
        if eff_tbt is not None:
            extra_loss_kwargs["text_byte_targets"] = eff_tbt
        if eff_tbi is not None:
            extra_loss_kwargs["text_byte_inputs"] = eff_tbi
        if eff_l3_packed is not None:
            extra_loss_kwargs["l3_packed"] = eff_l3_packed
        if eff_mask_expr is not None:
            extra_loss_kwargs["mask_expressive_ce"] = eff_mask_expr

        # When soft M-PLM weights (sw_out) or bekern_full dead-token CE masking are active,
        # detach logits in model.compute_loss so CE is NOT computed twice in the autograd graph
        # (prevents 2x CE backward VRAM and +old/-old cancellation noise), while keeping all aux
        # losses (saliency, sys_y, sys_count, staff_seg, stroke_hog, text_aux, text_gate, BD3) intact.
        _is_bf_dead_ce = bool(getattr(model.cfg, "bekern_full", False))
        _g11_dro_std_per_sample = (
            (g11_visual_group_dro is not None)
            and (int(images.shape[0]) > 1)
            and (sw_out is None)
            and (not _is_bf_dead_ce)
        )
        _has_mat_logits = out.get("logits") is not None
        _lz_w_cfg = float(logit_z_loss_weight)
        _chunked_z_already_computed = False
        _dro_already_handled = False
        if not _has_mat_logits:
            out_for_compute_loss = dict(out)
            if sw_out is not None:
                extra_loss_kwargs["skip_ce"] = True
            elif _is_bf_dead_ce or _g11_dro_std_per_sample or (_lz_w_cfg > 0.0):
                extra_loss_kwargs["skip_ce"] = True
        elif sw_out is not None:
            out_for_compute_loss = dict(out)
            out_for_compute_loss["logits"] = out["logits"].detach()
            out_for_compute_loss["mtp_logits"] = []
            out_for_compute_loss.pop("mtp_logits_stacked", None)
        elif _is_bf_dead_ce or _g11_dro_std_per_sample:
            out_for_compute_loss = dict(out)
            out_for_compute_loss["logits"] = out["logits"].detach()
        else:
            out_for_compute_loss = out

        losses = model.compute_loss(
            out_for_compute_loss,
            tgt_out_for_loss,
            sys_y_target=sys_y_target,
            sys_y_mask=sys_y_mask,
            sys_count_target=sys_count_target,
            staff_seg_target=staff_seg_target,
            images=images,
            mtp_loss_weight=(0.0 if sw_out is not None else mtp_loss_weight),
            saliency_loss_weight=saliency_loss_weight,
            sys_y_loss_weight=sys_y_loss_weight,
            sys_count_loss_weight=sys_count_loss_weight,
            staff_seg_loss_weight=staff_seg_loss_weight,
            stroke_hog_loss_weight=stroke_hog_weight,
            label_smoothing=label_smoothing,
            ce_token_weights=ce_token_weights,
            text_aux_loss_weight=eff_text_aux_w_call,
            text_gate_loss_weight=float(text_gate_loss_weight),
            bd3_repair_weight=eff_bd3_w_call,
            bd3_n_views=bd3_n_views,
            chunked_ce_tokens=_eff_chunk_ce,
            **extra_loss_kwargs,
        )
        if sw_out is not None:
            out.pop("music_past_kvs", None)

        def _build_z_specs_for_chunk() -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            pad_id_z_c = model.cfg.resolved_pad_id()
            z_labels_c = tgt_out
            z_sup_c: Optional[torch.Tensor] = None
            if eff_layer_masks is not None:
                z_tm_c, z_ls_c = bekern_full.build_layer_ce_masks(
                    z_labels_c, eff_layer_masks, vocab_size=v_out_sz
                )
                z_sup_c = z_ls_c
                z_labels_c = torch.where(z_tm_c, z_labels_c, torch.full_like(z_labels_c, pad_id_z_c))
            if eff_mask_expr is not None:
                m_expr_z_c = (
                    eff_mask_expr.to(device=ref_out_t.device, dtype=torch.bool)
                    if isinstance(eff_mask_expr, torch.Tensor)
                    else torch.as_tensor(eff_mask_expr, device=ref_out_t.device, dtype=torch.bool)
                ).view(-1)
                expr_col_z_c = _get_expr_ce_mask_col(v_out_sz, ref_out_t.device)
                expr_sup_bv_c = m_expr_z_c.unsqueeze(1) & expr_col_z_c.unsqueeze(0)
                z_sup_c = expr_sup_bv_c if z_sup_c is None else (z_sup_c | expr_sup_bv_c)
                safe_t_z_c = z_labels_c.clamp(min=0, max=max(0, v_out_sz - 1))
                is_expr_z_c = (z_labels_c >= 0) & (z_labels_c < v_out_sz) & expr_col_z_c[safe_t_z_c]
                z_labels_c = torch.where(
                    m_expr_z_c.unsqueeze(1) & is_expr_z_c,
                    torch.full_like(z_labels_c, pad_id_z_c),
                    z_labels_c,
                )
            z_dead_ids_c = _get_dead_token_ids(v_out_sz, int(pad_id_z_c))
            if z_dead_ids_c:
                z_dead_col_c = torch.zeros(v_out_sz, dtype=torch.bool, device=ref_out_t.device)
                z_dead_col_c[list(z_dead_ids_c)] = True
                z_dead_bv_c = z_dead_col_c.unsqueeze(0)
                z_sup_c = z_dead_bv_c if z_sup_c is None else (z_sup_c | z_dead_bv_c)
            z_valid_c = (z_labels_c != int(pad_id_z_c)) & (z_labels_c != -100)
            return z_valid_c, (z_sup_c.unsqueeze(1) if z_sup_c is not None else None)

        # P0 dead-token CE masking for bekern_full (pad_id, 747 <prev_state>, 748 </prev_state> -> -1e30)
        # with active-class-only label smoothing so label_smoothing > 0 never leaks onto dead classes.
        if (sw_out is None) and _is_bf_dead_ce and "ce_loss" in losses:
            pad_id_bf = model.cfg.resolved_pad_id()
            v_bf = v_out_sz
            ls_bf = float(max(0.0, min(0.5, label_smoothing)))
            bf_tgt = tgt_out_for_loss.to(dtype=torch.long)
            safe_t_bf = bf_tgt.clamp(min=0, max=max(0, v_bf - 1))
            dead_ids_bf = _get_dead_token_ids(v_bf, pad_id_bf, is_bekern_full=True)
            dead_col_bf = torch.zeros(v_bf, dtype=torch.bool, device=ref_out_t.device)
            if dead_ids_bf:
                dead_col_bf[list(dead_ids_bf)] = True
            bf_sup_bv: torch.Tensor = dead_col_bf.unsqueeze(0).expand(int(bf_tgt.shape[0]), v_bf)
            if eff_layer_masks is not None:
                bf_valid_bt, bf_l_sup = bekern_full.build_layer_ce_masks(
                    bf_tgt, eff_layer_masks, vocab_size=v_bf
                )
                if post_ps_out is not None:
                    bf_valid_bt = bf_valid_bt & post_ps_out
                bf_sup_bv = bf_sup_bv | bf_l_sup
            else:
                bf_valid_bt = (bf_tgt != pad_id_bf) & (bf_tgt >= 0) & (bf_tgt < v_bf)
                if post_ps_out is not None:
                    bf_valid_bt = bf_valid_bt & post_ps_out
            if eff_mask_expr is not None:
                m_expr_bf = (
                    eff_mask_expr.to(device=ref_out_t.device, dtype=torch.bool)
                    if isinstance(eff_mask_expr, torch.Tensor)
                    else torch.as_tensor(eff_mask_expr, device=ref_out_t.device, dtype=torch.bool)
                ).view(-1)
                expr_col_bf = _get_expr_ce_mask_col(v_bf, ref_out_t.device)
                bf_valid_bt = bf_valid_bt & ~(m_expr_bf.unsqueeze(1) & expr_col_bf[safe_t_bf])
                bf_sup_bv = bf_sup_bv | (m_expr_bf.unsqueeze(1) & expr_col_bf.unsqueeze(0))
            if not _has_mat_logits:
                bf_masked_tgt = torch.where(bf_valid_bt, bf_tgt, torch.full_like(bf_tgt, pad_id_bf))
                _dro_w_bf_tok: Optional[torch.Tensor] = None
                _dro_keys_bf: List[str] = []
                _dro_w_bf: Optional[torch.Tensor] = None
                if g11_visual_group_dro is not None:
                    _dro_b_bf = int(bf_tgt.shape[0])
                    _dro_keys_bf = [
                        extract_visual_group_key(
                            batch_stream_telemetry[i]
                            if (batch_stream_telemetry is not None and i < len(batch_stream_telemetry))
                            else None,
                            domain=(str(domains[i]) if (domains is not None and i < len(domains)) else ""),
                        )
                        for i in range(_dro_b_bf)
                    ]
                    _dro_w_bf = g11_visual_group_dro.get_weights(
                        _dro_keys_bf, device=ref_out_t.device, dtype=torch.float32
                    )
                    _dro_w_bf_tok = _dro_w_bf.unsqueeze(1)
                if _lz_w_cfg > 0.0:
                    zv_c, zsup_c = _build_z_specs_for_chunk()
                    ce_plus_z, ce_bf, z_val_bf = chunked_lm_head_active_ce(
                        out["dec_h"],
                        model.lm_head,
                        bf_masked_tgt,
                        bf_sup_bv.unsqueeze(1),
                        chunk_tokens=_eff_chunk_ce,
                        label_smoothing=ls_bf,
                        pad_id=pad_id_bf,
                        weight=ce_token_weights,
                        token_weights=_dro_w_bf_tok,
                        token_weight_denom_uses_token_weights=False,
                        delta_eos=out.get("delta_eos"),
                        eos_id=pad_id_bf if out.get("delta_eos") is None else model.cfg.resolved_eos_id(),
                        logit_z_loss_weight=_lz_w_cfg,
                        z_masked_cols=zsup_c,
                        z_valid_mask=zv_c,
                        return_z_loss=True,
                    )
                    if g11_visual_group_dro is not None and _dro_w_bf is not None:
                        if int(bf_tgt.shape[0]) == 1:
                            _ce_ps_bf = ce_bf.detach().float().reshape(1) / _dro_w_bf[0].clamp(min=1e-8)
                        else:
                            _ce_ps_bf = _chunked_per_sample_active_ce(
                                targets=bf_masked_tgt,
                                masked_cols=bf_sup_bv.unsqueeze(1),
                                dec_h=out["dec_h"],
                                lm_head=model.lm_head,
                                chunk_tokens=_eff_chunk_ce,
                                label_smoothing=ls_bf,
                                pad_id=pad_id_bf,
                                weight=ce_token_weights,
                                delta_eos=out.get("delta_eos"),
                                eos_id=pad_id_bf if out.get("delta_eos") is None else model.cfg.resolved_eos_id(),
                            )
                        if g11_visual_group_dro_defer_update:
                            g11_visual_group_dro.buffer_update(_dro_keys_bf, _ce_ps_bf)
                        else:
                            g11_visual_group_dro.update(_dro_keys_bf, _ce_ps_bf.cpu().tolist())
                    losses["logit_z_loss"] = z_val_bf
                    losses["loss"] = (losses["loss"] - losses["ce_loss"].detach()) + ce_plus_z.to(dtype=losses["loss"].dtype)
                    losses["ce_loss"] = ce_bf.to(dtype=losses["ce_loss"].dtype)
                    _chunked_z_already_computed = True
                else:
                    ce_bf = chunked_lm_head_active_ce(
                        out["dec_h"],
                        model.lm_head,
                        bf_masked_tgt,
                        bf_sup_bv.unsqueeze(1),
                        chunk_tokens=_eff_chunk_ce,
                        label_smoothing=ls_bf,
                        pad_id=pad_id_bf,
                        weight=ce_token_weights,
                        token_weights=_dro_w_bf_tok,
                        token_weight_denom_uses_token_weights=False,
                        delta_eos=out.get("delta_eos"),
                        eos_id=pad_id_bf if out.get("delta_eos") is None else model.cfg.resolved_eos_id(),
                    ).to(dtype=losses["ce_loss"].dtype)
                    if g11_visual_group_dro is not None and _dro_w_bf is not None:
                        if int(bf_tgt.shape[0]) == 1:
                            _ce_ps_bf = ce_bf.detach().float().reshape(1) / _dro_w_bf[0].clamp(min=1e-8)
                        else:
                            _ce_ps_bf = _chunked_per_sample_active_ce(
                                targets=bf_masked_tgt,
                                masked_cols=bf_sup_bv.unsqueeze(1),
                                dec_h=out["dec_h"],
                                lm_head=model.lm_head,
                                chunk_tokens=_eff_chunk_ce,
                                label_smoothing=ls_bf,
                                pad_id=pad_id_bf,
                                weight=ce_token_weights,
                                delta_eos=out.get("delta_eos"),
                                eos_id=pad_id_bf if out.get("delta_eos") is None else model.cfg.resolved_eos_id(),
                            )
                        if g11_visual_group_dro_defer_update:
                            g11_visual_group_dro.buffer_update(_dro_keys_bf, _ce_ps_bf)
                        else:
                            g11_visual_group_dro.update(_dro_keys_bf, _ce_ps_bf.cpu().tolist())
                    losses["loss"] = (losses["loss"] - losses["ce_loss"].detach()) + ce_bf
                    losses["ce_loss"] = ce_bf
            elif _eff_chunk_ce > 0:
                bf_masked_tgt = torch.where(bf_valid_bt, bf_tgt, torch.full_like(bf_tgt, pad_id_bf))
                _dro_w_bf_tok_m: Optional[torch.Tensor] = None
                _dro_keys_bf_m: List[str] = []
                _dro_w_bf_m: Optional[torch.Tensor] = None
                if g11_visual_group_dro is not None:
                    _dro_b_bf_m = int(bf_tgt.shape[0])
                    _dro_keys_bf_m = [
                        extract_visual_group_key(
                            batch_stream_telemetry[i]
                            if (batch_stream_telemetry is not None and i < len(batch_stream_telemetry))
                            else None,
                            domain=(str(domains[i]) if (domains is not None and i < len(domains)) else ""),
                        )
                        for i in range(_dro_b_bf_m)
                    ]
                    _dro_w_bf_m = g11_visual_group_dro.get_weights(
                        _dro_keys_bf_m, device=out["logits"].device, dtype=torch.float32
                    )
                    _dro_w_bf_tok_m = _dro_w_bf_m.unsqueeze(1)
                ce_bf = chunked_active_ce_from_logits(
                    out["logits"],
                    bf_masked_tgt,
                    bf_sup_bv.unsqueeze(1),
                    chunk_tokens=_eff_chunk_ce,
                    label_smoothing=ls_bf,
                    pad_id=pad_id_bf,
                    weight=ce_token_weights,
                    token_weights=_dro_w_bf_tok_m,
                    token_weight_denom_uses_token_weights=False,
                ).to(dtype=losses["ce_loss"].dtype)
                if g11_visual_group_dro is not None and _dro_w_bf_m is not None:
                    if int(bf_tgt.shape[0]) == 1:
                        _ce_ps_bf_m = ce_bf.detach().float().reshape(1) / _dro_w_bf_m[0].clamp(min=1e-8)
                    else:
                        _ce_ps_bf_m = _chunked_per_sample_active_ce(
                            targets=bf_masked_tgt,
                            masked_cols=bf_sup_bv.unsqueeze(1),
                            logits=out["logits"],
                            chunk_tokens=_eff_chunk_ce,
                            label_smoothing=ls_bf,
                            pad_id=pad_id_bf,
                            weight=ce_token_weights,
                        )
                    if g11_visual_group_dro_defer_update:
                        g11_visual_group_dro.buffer_update(_dro_keys_bf_m, _ce_ps_bf_m)
                    else:
                        g11_visual_group_dro.update(_dro_keys_bf_m, _ce_ps_bf_m.cpu().tolist())
                losses["loss"] = (losses["loss"] - losses["ce_loss"].detach()) + ce_bf
                losses["ce_loss"] = ce_bf
            else:
                bf_sup_btv = bf_sup_bv.unsqueeze(1).expand_as(out["logits"])
                m_logits_bf = out["logits"].float().masked_fill(bf_sup_btv, -1e30)
                lp_bf = F.log_softmax(m_logits_bf, dim=-1).masked_fill(bf_sup_btv, 0.0)
                nll_bf = -lp_bf.gather(-1, safe_t_bf.unsqueeze(-1)).squeeze(-1)
                if ls_bf > 0.0:
                    n_act_bf = (~bf_sup_btv).sum(dim=-1).clamp(min=1).float()
                    per_tok_bf = (1.0 - ls_bf) * nll_bf + ls_bf * (-lp_bf.sum(dim=-1) / n_act_bf)
                else:
                    per_tok_bf = nll_bf
                if ce_token_weights is not None:
                    w_bf = ce_token_weights.detach().float()[safe_t_bf] * bf_valid_bt.float()
                else:
                    w_bf = bf_valid_bt.float()
                if g11_visual_group_dro is not None:
                    _dro_b_bf = int(bf_tgt.shape[0])
                    _dro_keys_bf = [
                        extract_visual_group_key(
                            batch_stream_telemetry[i]
                            if (batch_stream_telemetry is not None and i < len(batch_stream_telemetry))
                            else None,
                            domain=(str(domains[i]) if (domains is not None and i < len(domains)) else ""),
                        )
                        for i in range(_dro_b_bf)
                    ]
                    _dro_w_bf = g11_visual_group_dro.get_weights(
                        _dro_keys_bf, device=out["logits"].device, dtype=torch.float32
                    )
                    _per_sample_bf = (per_tok_bf * w_bf).sum(dim=1) / w_bf.sum(dim=1).clamp(min=1e-8)
                    if g11_visual_group_dro_defer_update:
                        g11_visual_group_dro.buffer_update(_dro_keys_bf, _per_sample_bf)
                    else:
                        g11_visual_group_dro.update(_dro_keys_bf, _per_sample_bf.detach().cpu().tolist())
                    ce_bf = (
                        (per_tok_bf * w_bf * _dro_w_bf.unsqueeze(1)).sum() / w_bf.sum().clamp(min=1e-8)
                    ).to(dtype=losses["ce_loss"].dtype)
                else:
                    ce_bf = ((per_tok_bf * w_bf).sum() / w_bf.sum().clamp(min=1e-8)).to(dtype=losses["ce_loss"].dtype)
                losses["loss"] = (losses["loss"] - losses["ce_loss"].detach()) + ce_bf
                losses["ce_loss"] = ce_bf
        elif (
            (not _has_mat_logits)
            and (sw_out is None)
            and (not _is_bf_dead_ce)
            and (_g11_dro_std_per_sample or (_lz_w_cfg > 0.0))
            and "ce_loss" in losses
        ):
            pad_id_std = model.cfg.resolved_pad_id()
            ls_std = float(max(0.0, min(0.5, label_smoothing)))
            std_tgt = tgt_out_for_loss.to(dtype=torch.long)
            std_mc: Optional[torch.Tensor] = out.get("v1_mask_btv")
            if eff_mask_expr is not None:
                m_expr_s = (
                    eff_mask_expr.to(device=ref_out_t.device, dtype=torch.bool)
                    if isinstance(eff_mask_expr, torch.Tensor)
                    else torch.as_tensor(eff_mask_expr, device=ref_out_t.device, dtype=torch.bool)
                ).view(-1)
                expr_col_s = _get_expr_ce_mask_col(v_out_sz, ref_out_t.device)
                expr_sup_s = (m_expr_s.unsqueeze(1) & expr_col_s.unsqueeze(0)).unsqueeze(1)
                std_mc = (std_mc | expr_sup_s) if std_mc is not None else expr_sup_s
                std_tgt = torch.where(
                    ~(m_expr_s.unsqueeze(1) & expr_col_s[std_tgt.clamp(0, max(0, v_out_sz - 1))]),
                    std_tgt,
                    torch.full_like(std_tgt, pad_id_std),
                )
            _dro_w_std_tok: Optional[torch.Tensor] = None
            _dro_keys_std: List[str] = []
            if _g11_dro_std_per_sample and g11_visual_group_dro is not None:
                _dro_b_std = int(std_tgt.shape[0])
                _dro_keys_std = [
                    extract_visual_group_key(
                        batch_stream_telemetry[i]
                        if (batch_stream_telemetry is not None and i < len(batch_stream_telemetry))
                        else None,
                        domain=(str(domains[i]) if (domains is not None and i < len(domains)) else ""),
                    )
                    for i in range(_dro_b_std)
                ]
                _dro_w_std = g11_visual_group_dro.get_weights(
                    _dro_keys_std, device=ref_out_t.device, dtype=torch.float32
                )
                _dro_w_std_tok = _dro_w_std.unsqueeze(1)
            if _lz_w_cfg > 0.0:
                zv_c, zsup_c = _build_z_specs_for_chunk()
                ce_plus_z, ce_std, z_val_std = chunked_lm_head_active_ce(
                    out["dec_h"],
                    model.lm_head,
                    std_tgt,
                    std_mc,
                    chunk_tokens=_eff_chunk_ce,
                    label_smoothing=ls_std,
                    pad_id=pad_id_std,
                    weight=ce_token_weights,
                    token_weights=_dro_w_std_tok,
                    token_weight_denom_uses_token_weights=False,
                    delta_eos=out.get("delta_eos"),
                    eos_id=model.cfg.resolved_eos_id(),
                    logit_z_loss_weight=_lz_w_cfg,
                    z_masked_cols=zsup_c,
                    z_valid_mask=zv_c,
                    return_z_loss=True,
                )
                losses["logit_z_loss"] = z_val_std
                losses["loss"] = (losses["loss"] - losses["ce_loss"].detach()) + ce_plus_z.to(dtype=losses["loss"].dtype)
                losses["ce_loss"] = ce_std.to(dtype=losses["ce_loss"].dtype)
                _chunked_z_already_computed = True
            else:
                ce_std = chunked_lm_head_active_ce(
                    out["dec_h"],
                    model.lm_head,
                    std_tgt,
                    std_mc,
                    chunk_tokens=_eff_chunk_ce,
                    label_smoothing=ls_std,
                    pad_id=pad_id_std,
                    weight=ce_token_weights,
                    token_weights=_dro_w_std_tok,
                    token_weight_denom_uses_token_weights=False,
                    delta_eos=out.get("delta_eos"),
                    eos_id=model.cfg.resolved_eos_id(),
                ).to(dtype=losses["ce_loss"].dtype)
                losses["loss"] = (losses["loss"] - losses["ce_loss"].detach()) + ce_std
                losses["ce_loss"] = ce_std
            if _g11_dro_std_per_sample and g11_visual_group_dro is not None:
                _ce_ps_std = _chunked_per_sample_active_ce(
                    targets=std_tgt,
                    masked_cols=std_mc,
                    dec_h=out["dec_h"],
                    lm_head=model.lm_head,
                    chunk_tokens=_eff_chunk_ce,
                    label_smoothing=ls_std,
                    pad_id=pad_id_std,
                    weight=ce_token_weights,
                    delta_eos=out.get("delta_eos"),
                    eos_id=model.cfg.resolved_eos_id(),
                )
                if g11_visual_group_dro_defer_update:
                    g11_visual_group_dro.buffer_update(_dro_keys_std, _ce_ps_std)
                else:
                    g11_visual_group_dro.update(_dro_keys_std, _ce_ps_std.cpu().tolist())
                _dro_already_handled = True

        # Sub-Shift 3C: continuous [0, 1] soft M-PLM post-denominator unweighted-N_valid CE & MTP-4.
        # Computed ONCE here with zero duplicate CE/MTP autograd nodes.
        if sw_out is not None and "ce_loss" in losses:
            from soft_mplm_weights import (  # type: ignore
                active_class_soft_weighted_ce,
                mtp_soft_weighted_ce,
                weighted_ce_unweighted_denom,
            )

            pad_id_sw = model.cfg.resolved_pad_id()
            v_sw = v_out_sz
            ls_sw = float(max(0.0, min(0.5, label_smoothing)))
            sw_tgt = tgt_out_for_loss.to(dtype=torch.long)
            safe_t_sw = sw_tgt.clamp(min=0, max=max(0, v_sw - 1))
            sw_suppress_btv: Optional[torch.Tensor] = None
            if eff_layer_masks is not None:
                sw_valid_bt, sw_l_sup = bekern_full.build_layer_ce_masks(
                    sw_tgt, eff_layer_masks, vocab_size=v_sw
                )
                if post_ps_out is not None:
                    sw_valid_bt = sw_valid_bt & post_ps_out
                sw_suppress_btv = sw_l_sup.unsqueeze(1)
            else:
                sw_valid_bt = (sw_tgt != pad_id_sw) & (sw_tgt >= 0) & (sw_tgt < v_sw)
                if post_ps_out is not None:
                    sw_valid_bt = sw_valid_bt & post_ps_out
                v1_m_sw = out.get("v1_mask_btv")
                if v1_m_sw is not None and (ls_sw > 0.0 or (not _has_mat_logits)):
                    sw_suppress_btv = v1_m_sw
            if eff_mask_expr is not None:
                m_expr_sw = (
                    eff_mask_expr.to(device=ref_out_t.device, dtype=torch.bool)
                    if isinstance(eff_mask_expr, torch.Tensor)
                    else torch.as_tensor(eff_mask_expr, device=ref_out_t.device, dtype=torch.bool)
                ).view(-1)
                expr_col_sw = _get_expr_ce_mask_col(v_sw, ref_out_t.device)
                sw_valid_bt = sw_valid_bt & ~(m_expr_sw.unsqueeze(1) & expr_col_sw[safe_t_sw])
                expr_sup_sw = (m_expr_sw.unsqueeze(1) & expr_col_sw.unsqueeze(0)).unsqueeze(1)
                sw_suppress_btv = (
                    (sw_suppress_btv | expr_sup_sw) if sw_suppress_btv is not None else expr_sup_sw
                )
            sw_mtp_suppress_btv = sw_suppress_btv
            if _is_bf_dead_ce:
                dead_ids_sw = _get_dead_token_ids(v_sw, pad_id_sw, is_bekern_full=True)
                if dead_ids_sw:
                    dead_col_sw = torch.zeros(v_sw, dtype=torch.bool, device=ref_out_t.device)
                    dead_col_sw[list(dead_ids_sw)] = True
                    dead_sup_sw = dead_col_sw.view(1, 1, v_sw)
                    sw_suppress_btv = (
                        (sw_suppress_btv | dead_sup_sw) if sw_suppress_btv is not None else dead_sup_sw
                    )
            sw_masked_tgt = torch.where(
                sw_valid_bt, sw_tgt, torch.full_like(sw_tgt, pad_id_sw)
            )
            _cls_w_bt_chunk: Optional[torch.Tensor] = None
            if ce_token_weights is not None:
                cls_w_bt = ce_token_weights.detach().float()[safe_t_sw] * sw_valid_bt.float()
                if _damp_pseudo_struct_mixed and pseudo_idx_list:
                    ce_w_pseudo_sw = build_ce_token_weights(
                        v_sw,
                        state_weight=st_w,
                        expr_weight=ex_w,
                        device=ref_out_t.device,
                        dtype=torch.float32,
                        struct_weight=1.0,
                        eos_weight=eos_w,
                    )
                    p_idx_sw = torch.tensor(pseudo_idx_list, device=ref_out_t.device, dtype=torch.long)
                    cls_w_bt = cls_w_bt.clone()
                    cls_w_bt[p_idx_sw] = (
                        ce_w_pseudo_sw[safe_t_sw.index_select(0, p_idx_sw)]
                        * sw_valid_bt.index_select(0, p_idx_sw).float()
                    )
                _cls_w_bt_chunk = cls_w_bt
            if not _has_mat_logits:
                if _lz_w_cfg > 0.0:
                    zv_c, zsup_c = _build_z_specs_for_chunk()
                    ce_plus_z_sw, ce_soft_raw, z_val_sw = chunked_lm_head_active_ce(
                        out["dec_h"],
                        model.lm_head,
                        sw_masked_tgt,
                        sw_suppress_btv,
                        chunk_tokens=_eff_chunk_ce,
                        label_smoothing=ls_sw,
                        pad_id=pad_id_sw,
                        per_token_weight=_cls_w_bt_chunk,
                        token_weights=sw_out,
                        token_weight_denom_uses_token_weights=False,
                        delta_eos=out.get("delta_eos"),
                        eos_id=model.cfg.resolved_eos_id(),
                        logit_z_loss_weight=_lz_w_cfg,
                        z_masked_cols=zsup_c,
                        z_valid_mask=zv_c,
                        return_z_loss=True,
                    )
                    ce_soft = ce_soft_raw.to(dtype=losses["ce_loss"].dtype)
                    losses["logit_z_loss"] = z_val_sw
                    losses["loss"] = (losses["loss"] - losses["ce_loss"].detach()) + ce_plus_z_sw.to(dtype=losses["loss"].dtype)
                    losses["ce_loss"] = ce_soft
                    _chunked_z_already_computed = True
                else:
                    ce_soft = chunked_lm_head_active_ce(
                        out["dec_h"],
                        model.lm_head,
                        sw_masked_tgt,
                        sw_suppress_btv,
                        chunk_tokens=_eff_chunk_ce,
                        label_smoothing=ls_sw,
                        pad_id=pad_id_sw,
                        per_token_weight=_cls_w_bt_chunk,
                        token_weights=sw_out,
                        token_weight_denom_uses_token_weights=False,
                        delta_eos=out.get("delta_eos"),
                        eos_id=model.cfg.resolved_eos_id(),
                    ).to(dtype=losses["ce_loss"].dtype)
                    losses["loss"] = (losses["loss"] - losses["ce_loss"].detach()) + ce_soft
                    losses["ce_loss"] = ce_soft

                if len(model.mtp_heads) > 0 and float(mtp_loss_weight) > 0.0 and sw_tgt.shape[1] > 1:
                    n_mtp_sw = int(len(model.mtp_heads))
                    t_sw = int(sw_tgt.shape[1])
                    shifted_sw = torch.full(
                        (n_mtp_sw, sw_masked_tgt.shape[0], t_sw),
                        pad_id_sw,
                        device=sw_masked_tgt.device,
                        dtype=sw_masked_tgt.dtype,
                    )
                    for h_idx in range(n_mtp_sw):
                        sh = h_idx + 1
                        if t_sw > sh:
                            shifted_sw[h_idx, :, :-sh] = sw_masked_tgt[:, sh:]
                    mtp_soft = chunked_mtp_active_ce(
                        out["dec_h"],
                        model.mtp_heads,
                        model.lm_head,
                        model.tok_emb,
                        sw_tgt,
                        shifted_sw,
                        sw_mtp_suppress_btv,
                        use_chained_mtp=bool(model.cfg.use_chained_mtp),
                        chunk_tokens=_eff_chunk_ce,
                        label_smoothing=ls_sw,
                        pad_id=pad_id_sw,
                        token_weights=sw_out,
                    ).to(dtype=losses["mtp_loss"].dtype)
                    _tw_sw = getattr(getattr(model, "_orig_mod", model), "task_weights", None)
                    if _tw_sw is not None:
                        losses["loss"] = losses["loss"] + _tw_sw.weight_loss(
                            "mtp", mtp_soft, float(mtp_loss_weight), active=True
                        )
                    else:
                        losses["loss"] = losses["loss"] + float(mtp_loss_weight) * mtp_soft
                    losses["mtp_loss"] = mtp_soft
            else:
                if ce_token_weights is not None:
                    assert _cls_w_bt_chunk is not None
                    cls_w_bt = _cls_w_bt_chunk
                    if sw_suppress_btv is not None:
                        sup_exp = sw_suppress_btv.expand_as(out["logits"])
                        m_logits = out["logits"].float().masked_fill(sup_exp, -1e30)
                        lp_sw = F.log_softmax(m_logits, dim=-1).masked_fill(sup_exp, 0.0)
                        nll_sw = -lp_sw.gather(-1, safe_t_sw.unsqueeze(-1)).squeeze(-1)
                        if ls_sw > 0.0:
                            n_act_sw = (~sup_exp).sum(dim=-1).clamp(min=1).float()
                            per_tok_ce_sw = (1.0 - ls_sw) * nll_sw + ls_sw * (-lp_sw.sum(dim=-1) / n_act_sw)
                        else:
                            per_tok_ce_sw = nll_sw
                    else:
                        per_tok_ce_sw = F.cross_entropy(
                            out["logits"].float().reshape(-1, v_sw),
                            sw_masked_tgt.reshape(-1),
                            ignore_index=pad_id_sw,
                            label_smoothing=ls_sw,
                            reduction="none",
                        ).reshape_as(sw_masked_tgt)
                    # Denominator uses class weights ONLY (never sw_out) -> exact proportional scaling!
                    denom_sw = cls_w_bt.sum().clamp(min=1e-8)
                    ce_soft = (
                        (per_tok_ce_sw * cls_w_bt * sw_out.to(dtype=per_tok_ce_sw.dtype)).sum() / denom_sw
                    ).to(dtype=losses["ce_loss"].dtype)
                elif sw_suppress_btv is not None:
                    ce_soft = active_class_soft_weighted_ce(
                        out["logits"],
                        sw_masked_tgt,
                        sw_suppress_btv.expand_as(out["logits"]),
                        sw_out,
                        label_smoothing=ls_sw,
                        pad_id=pad_id_sw,
                    ).to(dtype=losses["ce_loss"].dtype)
                else:
                    per_tok_ce_sw = F.cross_entropy(
                        out["logits"].float().reshape(-1, v_sw),
                        sw_masked_tgt.reshape(-1),
                        ignore_index=pad_id_sw,
                        label_smoothing=ls_sw,
                        reduction="none",
                    ).reshape_as(sw_masked_tgt)
                    ce_soft = weighted_ce_unweighted_denom(
                        per_tok_ce_sw, sw_out, sw_valid_bt
                    ).to(dtype=losses["ce_loss"].dtype)
                # losses["ce_loss"] was computed on detached logits (no grad), so subtracting it removes
                # its scalar value cleanly without leaving any duplicate CE node in the autograd graph.
                losses["loss"] = (losses["loss"] - losses["ce_loss"].detach()) + ce_soft
                losses["ce_loss"] = ce_soft

                mtp_l_sw = out.get("mtp_logits") or []
                mtp_st_sw = out.get("mtp_logits_stacked")
                if (mtp_st_sw is not None or mtp_l_sw) and float(mtp_loss_weight) > 0.0 and sw_tgt.shape[1] > 1:
                    mtp_stack = mtp_st_sw if mtp_st_sw is not None else torch.stack(mtp_l_sw, dim=0)
                    n_mtp_sw = int(mtp_stack.shape[0])
                    t_sw = int(sw_tgt.shape[1])
                    mtp_head_losses: List[torch.Tensor] = []
                    for h_idx in range(n_mtp_sw):
                        sh = h_idx + 1
                        if t_sw <= sh:
                            continue
                        h_logits = mtp_stack[h_idx, :, :-sh, :].float()
                        h_tgt = sw_masked_tgt[:, sh:]
                        h_valid = h_tgt != pad_id_sw
                        h_w = sw_out[:, sh:]
                        if sw_mtp_suppress_btv is not None:
                            h_sup = sw_mtp_suppress_btv.expand(h_logits.shape[0], h_logits.shape[1], v_sw)
                            h_logits = h_logits.masked_fill(h_sup, -1e30)
                            h_lp = F.log_softmax(h_logits, dim=-1).masked_fill(h_sup, 0.0)
                            h_nll = -h_lp.gather(-1, h_tgt.clamp(0, v_sw - 1).unsqueeze(-1)).squeeze(-1)
                            if ls_sw > 0.0:
                                h_nact = (~h_sup).sum(dim=-1).clamp(min=1).float()
                                h_per_tok = (1.0 - ls_sw) * h_nll + ls_sw * (-h_lp.sum(dim=-1) / h_nact)
                            else:
                                h_per_tok = h_nll
                        else:
                            h_per_tok = F.cross_entropy(
                                h_logits.reshape(-1, v_sw),
                                h_tgt.reshape(-1),
                                ignore_index=pad_id_sw,
                                label_smoothing=ls_sw,
                                reduction="none",
                            ).reshape_as(h_tgt)
                        mtp_head_losses.append(mtp_soft_weighted_ce(h_per_tok, h_w, h_valid))
                    if mtp_head_losses:
                        mtp_soft = (sum(mtp_head_losses) / float(len(mtp_head_losses))).to(
                            dtype=losses["mtp_loss"].dtype
                        )
                        _tw_sw = getattr(getattr(model, "_orig_mod", model), "task_weights", None)
                        if _tw_sw is not None:
                            losses["loss"] = losses["loss"] + _tw_sw.weight_loss(
                                "mtp", mtp_soft, float(mtp_loss_weight), active=True
                            )
                        else:
                            losses["loss"] = losses["loss"] + float(mtp_loss_weight) * mtp_soft
                        losses["mtp_loss"] = mtp_soft
        if (sw_out is None) and _damp_pseudo_struct_mixed and ce_token_weights is not None and "ce_loss" in losses:
            pad_id_ce = model.cfg.resolved_pad_id()
            v_ce = int(out["logits"].shape[-1])
            ce_w_pseudo = build_ce_token_weights(
                v_ce,
                state_weight=st_w,
                expr_weight=ex_w,
                device=out["logits"].device,
                dtype=out["logits"].dtype,
                struct_weight=1.0,
                eos_weight=eos_w,
            )
            dw_v = (ce_token_weights.detach().float() - ce_w_pseudo.detach().float()).clamp(min=0.0)
            eff_tgt_ce = tgt_out.to(dtype=torch.long)
            safe_t_ce = eff_tgt_ce.clamp(min=0, max=max(0, v_ce - 1))
            ce_suppress_btv: Optional[torch.Tensor] = None
            if eff_layer_masks is not None:
                valid_bt_ce, l_sup_ce = bekern_full.build_layer_ce_masks(
                    eff_tgt_ce, eff_layer_masks, vocab_size=v_ce
                )
                ce_suppress_btv = l_sup_ce.unsqueeze(1)
            else:
                valid_bt_ce = (eff_tgt_ce != pad_id_ce) & (eff_tgt_ce >= 0) & (eff_tgt_ce < v_ce)
                v1_m_ce = out.get("v1_mask_btv")
                if v1_m_ce is not None and float(label_smoothing) > 0.0:
                    ce_suppress_btv = v1_m_ce
            if eff_mask_expr is not None:
                m_expr_ce = (
                    eff_mask_expr.to(device=out["logits"].device, dtype=torch.bool)
                    if isinstance(eff_mask_expr, torch.Tensor)
                    else torch.as_tensor(eff_mask_expr, device=out["logits"].device, dtype=torch.bool)
                ).view(-1)
                expr_col_ce = _get_expr_ce_mask_col(v_ce, out["logits"].device)
                expr_sup_bv_ce = m_expr_ce.unsqueeze(1) & expr_col_ce.unsqueeze(0)
                valid_bt_ce = valid_bt_ce & ~(m_expr_ce.unsqueeze(1) & expr_col_ce[safe_t_ce])
                ce_suppress_btv = (
                    (ce_suppress_btv | expr_sup_bv_ce.unsqueeze(1))
                    if ce_suppress_btv is not None
                    else expr_sup_bv_ce.unsqueeze(1)
                )
            w_old_bt = ce_token_weights.detach().float()[safe_t_ce] * valid_bt_ce.float()
            W_old = w_old_bt.sum().clamp(min=1e-8)
            p_idx_ce = torch.tensor(pseudo_idx_list, device=out["logits"].device, dtype=torch.long)
            t_p_ce = safe_t_ce.index_select(0, p_idx_ce)
            v_p_ce = valid_bt_ce.index_select(0, p_idx_ce).float()
            dw_p_ce = dw_v[t_p_ce] * v_p_ce
            dW = dw_p_ce.sum()
            ls_ce = float(max(0.0, min(0.5, label_smoothing)))
            logits_p_ce = out["logits"].index_select(0, p_idx_ce).float()
            if ce_suppress_btv is not None:
                sup_p_ce = (
                    ce_suppress_btv.index_select(0, p_idx_ce)
                    if ce_suppress_btv.shape[0] > 1
                    else ce_suppress_btv
                )
                logits_p_ce = logits_p_ce.masked_fill(sup_p_ce, -1e30)
                lp_p_ce = F.log_softmax(logits_p_ce, dim=-1)
                lp_p_ce = lp_p_ce.masked_fill(sup_p_ce, 0.0)
                n_act_p_ce = (~sup_p_ce).sum(dim=-1).clamp(min=1).float()
                nll_p_ce = -lp_p_ce.gather(-1, t_p_ce.unsqueeze(-1)).squeeze(-1)
                smooth_p_ce = -lp_p_ce.sum(dim=-1) / n_act_p_ce
                per_tok_p_ce = (1.0 - ls_ce) * nll_p_ce + ls_ce * smooth_p_ce
                dN = (per_tok_p_ce * dw_p_ce).sum()
            else:
                lp_p_ce = F.log_softmax(logits_p_ce, dim=-1)
                nll_p_ce = -lp_p_ce.gather(-1, t_p_ce.unsqueeze(-1)).squeeze(-1)
                if ls_ce > 0.0:
                    smooth_dw_ce = -(lp_p_ce * dw_v).mean(dim=-1)
                    dN = ((1.0 - ls_ce) * nll_p_ce * dw_p_ce + ls_ce * smooth_dw_ce * v_p_ce).sum()
                else:
                    dN = (nll_p_ce * dw_p_ce).sum()
            W_new = (W_old - dW).clamp(min=1e-8)
            ce_old = losses["ce_loss"]
            ce_new = ((W_old * ce_old.float() - dN) / W_new).to(dtype=ce_old.dtype)
            losses["loss"] = losses["loss"] + (ce_new - ce_old)
            losses["ce_loss"] = ce_new
        # Logit z-loss (PaLM/ST-MoE): stabilizes lm_head norm & prevents overconfident BOS/token logit spikes.
        lz_w = float(logit_z_loss_weight)
        if lz_w > 0.0 and (not _chunked_z_already_computed) and _has_mat_logits:
            pad_id_z = model.cfg.resolved_pad_id()
            z_logits = out["logits"]
            z_labels = tgt_out
            v_z = int(z_logits.shape[-1])
            z_suppress_bv: Optional[torch.Tensor] = None
            if eff_layer_masks is not None:
                z_tgt_mask, z_layer_sup = bekern_full.build_layer_ce_masks(
                    z_labels, eff_layer_masks, vocab_size=v_z
                )
                z_suppress_bv = z_layer_sup
                z_labels = torch.where(
                    z_tgt_mask,
                    z_labels,
                    torch.full_like(z_labels, pad_id_z),
                )
            if eff_mask_expr is not None:
                m_expr_z = (
                    eff_mask_expr.to(device=z_logits.device, dtype=torch.bool)
                    if isinstance(eff_mask_expr, torch.Tensor)
                    else torch.as_tensor(eff_mask_expr, device=z_logits.device, dtype=torch.bool)
                ).view(-1)
                expr_col_z = _get_expr_ce_mask_col(v_z, z_logits.device)
                expr_sup_bv = m_expr_z.unsqueeze(1) & expr_col_z.unsqueeze(0)
                z_suppress_bv = expr_sup_bv if z_suppress_bv is None else (z_suppress_bv | expr_sup_bv)
                safe_t_z = z_labels.clamp(min=0, max=max(0, v_z - 1))
                is_expr_z = (z_labels >= 0) & (z_labels < v_z) & expr_col_z[safe_t_z]
                z_labels = torch.where(
                    m_expr_z.unsqueeze(1) & is_expr_z,
                    torch.full_like(z_labels, pad_id_z),
                    z_labels,
                )
            if z_suppress_bv is not None:
                z_logits = torch.where(
                    z_suppress_bv.unsqueeze(1),
                    z_logits.new_full((), -1e30, dtype=torch.float32),
                    z_logits.float(),
                )
            z_loss = compute_logit_z_loss(z_logits, z_labels, ignore_index=pad_id_z)
            losses["logit_z_loss"] = z_loss
            losses["loss"] = losses["loss"] + lz_w * z_loss
        # EXP-V3-04: Optional SysStaffBarHead Smooth-L1 loss on <bos>/<sys> positions (0% infer cost)
        ssb_pred = out.get("sys_staff_bar_pred")
        if ssb_pred is not None and float(sys_staff_bar_loss_weight) > 0.0:
            is_bf = bool(getattr(model.cfg, "bekern_full", False))
            tok_map = bekern_full.FULL_TOKEN_TO_ID if is_bf else data.TOKEN_TO_ID
            staff_tid = int(tok_map.get("<staff>", -1))
            bar_tids = [
                int(tid)
                for tok, tid in tok_map.items()
                if (tok in ("bar", "barline") or tok.startswith("bar-")) and tok != "bar-rest"
            ]
            ssb_tgt, ssb_mask = build_sys_staff_bar_targets(
                tgt_in,
                sys_token_id=model.cfg.resolved_sys_id(),
                staff_token_id=staff_tid,
                bar_token_ids=bar_tids,
                pad_token_id=model.cfg.resolved_pad_id(),
                eos_token_id=model.cfg.resolved_eos_id(),
                close_prev_state_idx=eff_close_ps_idx,
            )
            ssb_per_elem = F.smooth_l1_loss(ssb_pred.float(), ssb_tgt.float(), reduction="none")
            ssb_m_f = ssb_mask.unsqueeze(-1).to(dtype=torch.float32)
            ssb_loss = (ssb_per_elem * ssb_m_f).sum() / (ssb_m_f.sum() * 2.0).clamp(min=1.0)
            losses["sys_staff_bar_loss"] = ssb_loss
            losses["loss"] = losses["loss"] + float(sys_staff_bar_loss_weight) * ssb_loss
        # Subtract the exact constant label-smoothing offset introduced by -1e4 masked logits
        # so logged CE/MTP/total loss stays on the true scale (zero effect on gradients).
        ls_eff = float(max(0.0, min(0.5, label_smoothing)))
        # Legacy offset only needed when smoothing ran over masked classes (no v1_mask_btv path).
        if applied_v1_mask and ls_eff > 0.0 and v_dim_masked > 0 and v2a_ids is not None and out.get("v1_mask_btv") is None:
            with torch.no_grad():
                pad_id_m = model.cfg.resolved_pad_id()
                valid_ce = (tgt_out != pad_id_m)
                row_v1_bt = is_v1_schema.to(device=tgt_out.device, dtype=torch.bool).unsqueeze(1).expand_as(tgt_out)
                n_v1_ce = (valid_ce & row_v1_bt).sum().float()
                const_per_tok_unw = ls_eff * (float(n_v2a_masked) / float(v_dim_masked)) * 1e4
                if ce_token_weights is None:
                    n_valid_ce = valid_ce.sum().clamp(min=1).float()
                    ce_off = ((n_v1_ce / n_valid_ce) * const_per_tok_unw).to(losses["ce_loss"].dtype)
                else:
                    w_f = ce_token_weights.float()
                    v2a_w_sum = w_f[v2a_ids].sum()
                    safe_tgt_w = tgt_out.clamp(0, v_dim_masked - 1)
                    tot_w_ce = (w_f[safe_tgt_w] * valid_ce.float()).sum().clamp(min=1e-8)
                    ce_off = (
                        (ls_eff / float(v_dim_masked)) * v2a_w_sum * 1e4 * (n_v1_ce / tot_w_ce)
                    ).to(losses["ce_loss"].dtype)
                mtp_off: Optional[torch.Tensor] = None
                total_off = ce_off
                mtp_l = out.get("mtp_logits") or []
                if mtp_l and tgt_out.shape[1] > 1 and mtp_loss_weight > 0.0:
                    T_m = tgt_out.shape[1]
                    v1_cnt = tgt_out.new_zeros((), dtype=torch.float32)
                    tot_cnt = tgt_out.new_zeros((), dtype=torch.float32)
                    for idx_m in range(len(mtp_l)):
                        sh = idx_m + 1
                        if T_m > sh:
                            v_m = (tgt_out[:, sh:] != pad_id_m)
                            r_m = row_v1_bt[:, sh:]
                            v1_cnt = v1_cnt + (v_m & r_m).sum().float()
                            tot_cnt = tot_cnt + v_m.sum().float()
                    frac_v1_mtp = v1_cnt / tot_cnt.clamp(min=1.0)
                    mtp_off = (frac_v1_mtp * const_per_tok_unw).to(losses["mtp_loss"].dtype)
                    total_off = total_off + float(mtp_loss_weight) * mtp_off
            losses["ce_loss"] = losses["ce_loss"] - ce_off
            if mtp_off is not None:
                losses["mtp_loss"] = losses["mtp_loss"] - mtp_off
            losses["loss"] = losses["loss"] - total_off

        # Hybrid KD: prefer offline Top-K cache hits, otherwise fall back to online frozen v1 teacher.
        # Optionally downweight/skip KD on HW samples (--kd-hw-scale) using both batch domains and
        # sample_ids, and gate per-token KD by teacher cross-entropy (--kd-teacher-ce-cap).
        # Completely skip teacher forward when eff_kd_alpha <= 0.
        eff_kd_alpha = float(kd_alpha)
        hw_scale = float(max(0.0, kd_hw_scale))
        sample_kd_weights: Optional[torch.Tensor] = None
        active_idx_cpu: Optional[List[int]] = None
        if eff_kd_alpha > 0.0 and hw_scale != 1.0:
            B_kd = int(images.shape[0])
            if kind == "hw_strip":
                eff_kd_alpha *= hw_scale
            else:
                per_sample_scales: List[float] = []
                for idx in range(B_kd):
                    dom_i = domains[idx] if (domains is not None and idx < len(domains)) else ""
                    sid_i = sample_ids[idx] if (sample_ids is not None and idx < len(sample_ids)) else ""
                    is_hw_i = _is_hw_domain(dom_i) or _is_hw_sample_id(sid_i)
                    per_sample_scales.append(hw_scale if is_hw_i else 1.0)
                n_hw_batch = sum(1 for s in per_sample_scales if s != 1.0)
                if n_hw_batch == B_kd:
                    eff_kd_alpha *= hw_scale
                elif n_hw_batch > 0:
                    sample_kd_weights = torch.tensor(per_sample_scales, device=dev, dtype=torch.float32)
                    active_idx_cpu = [i for i, s in enumerate(per_sample_scales) if s > 0.0]

        kd_p = float(max(0.0, min(1.0, kd_prob)))
        if eff_kd_alpha > 0.0 and (kd_p <= 0.0 or (kd_p < 1.0 and random.random() >= kd_p)):
            eff_kd_alpha = 0.0

        kd_loss = ref_out_t.new_zeros(())
        kd_gate_frac = ref_out_t.new_zeros((), dtype=torch.float32)
        kd_ran = False
        kd_t_logits_reuse: Optional[torch.Tensor] = None
        ref_m = pseudo_ref_model if pseudo_ref_model is not None else teacher_v1
        use_ema_ref = (pseudo_ref_model is None) and (pseudo_ref_ema is not None)
        can_reuse_kd_for_rkl = (
            rkl_w > 0.0
            and (not use_ema_ref)
            and (ref_m is not None)
            and (ref_m is teacher_v1)
            and int(teacher_max_dim) == 0
            and bool(pseudo_idx_list)
            and (not run_cass)
        )
        if eff_kd_alpha > 0.0:
            used_cache = False
            if teacher_cache is not None and sample_ids is not None:
                c_vals, c_idx, c_mask, n_hits = teacher_cache.get_batch(
                    sample_ids, seq_len=tgt_out.shape[1], device=dev
                )
                if n_hits > 0:
                    kd_loss, kd_gate_frac = compute_sparse_topk_jsd_loss(
                        s_logits_raw,
                        c_vals,
                        c_idx,
                        tgt_out,
                        beta=kd_beta,
                        temp=kd_temp,
                        valid_mask=c_mask,
                        teacher_ce_cap=kd_teacher_ce_cap,
                        return_gate_frac=True,
                        sample_weights=sample_kd_weights,
                        rel_adv_margin=kd_rel_adv_margin,
                    )
                    used_cache = True
                    kd_ran = True
                del c_vals, c_idx, c_mask
            if (not used_cache) and teacher_v1 is not None:
                active_idx: Optional[torch.Tensor] = None
                n_active = int(images.shape[0])
                if active_idx_cpu is not None:
                    n_active = len(active_idx_cpu)
                    if 0 < n_active < int(images.shape[0]):
                        active_idx = torch.tensor(active_idx_cpu, device=dev, dtype=torch.long)
                if n_active == 0:
                    kd_loss = out["logits"].new_zeros(())
                    kd_gate_frac = out["logits"].new_zeros((), dtype=torch.float32)
                else:
                    slice_active = active_idx is not None
                    t_first_param = next(teacher_v1.parameters(), None)
                    t_dtype = t_first_param.dtype if t_first_param is not None else images.dtype
                    with torch.inference_mode():
                        src_imgs = images.index_select(0, active_idx) if slice_active else images
                        src_tgt_in = tgt_in.index_select(0, active_idx) if slice_active else tgt_in
                        t_max_d = int(teacher_max_dim)
                        if t_max_d > 0:
                            th, tw = int(src_imgs.shape[-2]), int(src_imgs.shape[-1])
                            if max(th, tw) > t_max_d:
                                scale = float(t_max_d) / float(max(th, tw))
                                cap_32 = max(32, (t_max_d // 32) * 32)
                                new_h = max(32, min(cap_32, (int(round(th * scale)) // 32) * 32))
                                new_w = max(32, min(cap_32, (int(round(tw * scale)) // 32) * 32))
                                interp_in = src_imgs.float() if src_imgs.dtype == torch.bfloat16 else src_imgs
                                src_imgs = F.interpolate(
                                    interp_in,
                                    size=(new_h, new_w),
                                    mode="bilinear",
                                    align_corners=False,
                                    antialias=True,
                                )
                        t_images = src_imgs.to(dtype=t_dtype) if src_imgs.dtype != t_dtype else src_imgs
                        t_v = int(getattr(teacher_v1.cfg, "vocab_size", out["logits"].shape[-1]))
                        s_v = int(out["logits"].shape[-1])
                        t_vocab_smaller = (t_v < s_v) and (t_v >= 4)
                        is_bf_student = bool(getattr(model.cfg, "bekern_full", False)) or bekern_full.is_bekern_full_vocab_size(s_v)
                        bf_slice_kd = is_bf_student and t_vocab_smaller and (
                            t_v == bekern_full.LEGACY_VOCAB_SIZE or bekern_full.is_bekern_full_vocab_size(t_v)
                        )
                        if bf_slice_kd:
                            # bekern-full keeps specials 261..264 in-place: map tokens >= 265 to PAD_ID
                            # and compute KD strictly on [:265] so Layer-3 logits receive ZERO KD gradient.
                            t_tgt_in = torch.where(
                                src_tgt_in >= t_v,
                                torch.full_like(src_tgt_in, bekern_full.PAD_ID),
                                src_tgt_in,
                            )
                        elif t_vocab_smaller:
                            t_base = t_v - 4
                            s_base = s_v - 4
                            t_pad_id = t_base
                            delta_v = s_v - t_v
                            is_s_special = src_tgt_in >= s_base
                            is_new_tok = (src_tgt_in >= t_base) & (src_tgt_in < s_base)
                            t_tgt_in = torch.where(
                                is_s_special,
                                src_tgt_in - delta_v,
                                torch.where(is_new_tok, torch.full_like(src_tgt_in, t_pad_id), src_tgt_in),
                            )
                        else:
                            t_tgt_in = src_tgt_in
                        if isinstance(teacher_v1, UniOMRv2Net):
                            t_out = teacher_v1(
                                t_images,
                                t_tgt_in,
                                keep_ratio_override=0.45,
                                return_aux=False,
                                return_mtp=False,
                            )
                        else:
                            t_out = teacher_v1(
                                t_images,
                                t_tgt_in,
                                keep_ratio_override=0.45,
                                return_aux=False,
                                return_mtp=False,
                                compute_ink_recall=False,
                            )
                        t_logits_inf = t_out["logits"]
                        if t_vocab_smaller and not bf_slice_kd:
                            t_base = t_v - 4
                            s_base = s_v - 4
                            exp_logits = t_logits_inf.new_full(
                                (t_logits_inf.shape[0], t_logits_inf.shape[1], s_v),
                                -1e4,
                            )
                            exp_logits[..., :t_base] = t_logits_inf[..., :t_base]
                            exp_logits[..., s_base:s_v] = t_logits_inf[..., t_base:t_v]
                            t_logits_inf = exp_logits
                            del exp_logits
                        del t_out, t_images, src_imgs, src_tgt_in, t_tgt_in
                    # _GeneralizedJSDAutograd consumes teacher_logits inside no_grad without saving it,
                    # so no extra (B, T, V) clone is needed. Use unmasked s_logits_raw when teacher
                    # shares full vocab (prevents +5000 * p_t JSD spike on v1 rows).
                    if bf_slice_kd:
                        s_logits_for_kd = s_logits_raw[..., :t_v]
                    else:
                        s_logits_for_kd = out["logits"] if t_vocab_smaller else s_logits_raw
                    if slice_active:
                        s_logits_kd = s_logits_for_kd.index_select(0, active_idx)
                        tgt_out_kd = tgt_out.index_select(0, active_idx)
                        sw_kd = sample_kd_weights.index_select(0, active_idx) if sample_kd_weights is not None else None
                        post_ps_kd = post_ps_out.index_select(0, active_idx) if post_ps_out is not None else None
                    else:
                        s_logits_kd = s_logits_for_kd
                        tgt_out_kd = tgt_out
                        sw_kd = sample_kd_weights
                        post_ps_kd = post_ps_out
                    if post_ps_kd is not None:
                        tgt_out_kd = torch.where(
                            post_ps_kd,
                            tgt_out_kd,
                            torch.full_like(tgt_out_kd, pad_tok_eff),
                        )
                    if bf_slice_kd:
                        tgt_out_kd = torch.where(
                            tgt_out_kd >= t_v,
                            torch.full_like(tgt_out_kd, bekern_full.PAD_ID),
                            tgt_out_kd,
                        )
                    elif t_vocab_smaller:
                        # Mask newly appended student-only tokens (t_base..s_base-1) out of teacher KD (branchless, 0 syncs).
                        t_base = t_v - 4
                        s_base = s_v - 4
                        new_tok_mask = (tgt_out_kd >= t_base) & (tgt_out_kd < s_base)
                        tgt_out_kd = torch.where(
                            new_tok_mask,
                            torch.full_like(tgt_out_kd, PAD_ID),
                            tgt_out_kd,
                        )
                    kd_loss, kd_gate_frac = compute_generalized_jsd_loss(
                        s_logits_kd,
                        t_logits_inf,
                        tgt_out_kd,
                        beta=kd_beta,
                        temp=kd_temp,
                        teacher_ce_cap=kd_teacher_ce_cap,
                        return_gate_frac=True,
                        sample_weights=sw_kd,
                        rel_adv_margin=kd_rel_adv_margin,
                    )
                    kd_ran = True
                    if can_reuse_kd_for_rkl and (not slice_active) and (not t_vocab_smaller):
                        kd_t_logits_reuse = t_logits_inf
                    else:
                        del t_logits_inf

            losses["loss"] = losses["loss"] + eff_kd_alpha * kd_loss

        losses["kd_loss"] = kd_loss
        losses["kd_gate_frac"] = kd_gate_frac
        losses["kd_active"] = ref_out_t.new_tensor(1.0 if kd_ran else 0.0, dtype=torch.float32)

        # EXP-U05 KL-Lock: opt-in Reverse-KL (beta=0.0) against frozen ref (or zero-VRAM EMA shadow)
        # on structural tokens of `real_hw_pseudo` rows so pseudo-label updates cannot drift syntax
        # or inflate CFR_HWM.
        if rkl_w > 0.0 and ref_m is None and not use_ema_ref:
            raise RuntimeError(
                "--pseudo-struct-rkl-weight > 0 requires a frozen reference model "
                "(pseudo_ref_model, pseudo_ref_ema, or teacher_v1), got None! Refusing silent no-op."
            )
        rkl_loss = ref_out_t.new_zeros(())
        if rkl_w > 0.0 and (ref_m is not None or use_ema_ref):
            if pseudo_idx_list:
                p_idx = torch.tensor(pseudo_idx_list, device=dev, dtype=torch.long)
                s_logits_p = s_logits_raw.index_select(0, p_idx)
                tgt_raw_p = tgt_out_raw.index_select(0, p_idx)
                s_v_rkl = int(s_logits_p.shape[-1])
                pad_tok_rkl = bekern_full.PAD_ID if bool(getattr(model.cfg, "bekern_full", False)) else PAD_ID
                struct_v_mask = _get_pseudo_struct_token_mask(s_v_rkl, dev)
                is_struct_tok = struct_v_mask[tgt_raw_p.clamp(0, s_v_rkl - 1)] & (tgt_raw_p != pad_tok_rkl)
                if post_ps_out is not None:
                    is_struct_tok = is_struct_tok & post_ps_out.index_select(0, p_idx)
                if page_valid_sw is not None:
                    is_struct_tok = is_struct_tok & page_valid_sw.index_select(0, p_idx).unsqueeze(1)
                rkl_targets = torch.where(
                    is_struct_tok,
                    tgt_raw_p,
                    torch.full_like(tgt_raw_p, pad_tok_rkl),
                )
                if kd_t_logits_reuse is not None:
                    ref_logits = kd_t_logits_reuse.index_select(0, p_idx)
                    del kd_t_logits_reuse
                else:
                    ref_keep_ratio = float(getattr(model.cfg, "max_keep_ratio", 0.45))
                    with torch.inference_mode():
                        ref_imgs = images.index_select(0, p_idx)
                        eff_tgt_in = dec_in if run_cass else tgt_in
                        ref_tgt_in = eff_tgt_in.index_select(0, p_idx)
                        if use_ema_ref:
                            assert pseudo_ref_ema is not None
                            was_training = model.training
                            model.eval()
                            try:
                                ref_out = torch.func.functional_call(
                                    model,
                                    pseudo_ref_ema.shadow,
                                    args=(ref_imgs, ref_tgt_in),
                                    kwargs={
                                        "keep_ratio_override": ref_keep_ratio,
                                        "return_aux": False,
                                        "return_mtp": False,
                                    },
                                )
                            finally:
                                model.train(was_training)
                        else:
                            assert ref_m is not None
                            # Guard against FP32 input vs BF16 ref weights when autocast is off (e.g. CPU)
                            _ref_param = next(ref_m.parameters(), None)
                            if _ref_param is not None and ref_imgs.dtype != _ref_param.dtype and not use_bf16:
                                ref_imgs = ref_imgs.to(dtype=_ref_param.dtype)
                            # Prevent CUDA OOB embedding assert when student vocab > ref vocab (e.g. bekern-full vs v2a)
                            _ref_v_cfg = getattr(getattr(ref_m, "cfg", None), "vocab_size", None)
                            if _ref_v_cfg is None:
                                _tok_emb = getattr(ref_m, "tok_emb", None)
                                _ref_v_cfg = getattr(_tok_emb, "num_embeddings", s_v_rkl)
                            _ref_v_int = int(_ref_v_cfg)
                            if _ref_v_int < s_v_rkl:
                                ref_tgt_in = torch.where(
                                    ref_tgt_in >= _ref_v_int,
                                    torch.full_like(ref_tgt_in, pad_tok_rkl),
                                    ref_tgt_in,
                                )
                            ref_is_v2 = isinstance(ref_m, UniOMRv2Net)
                            if ref_is_v2:
                                ref_out = ref_m(
                                    ref_imgs,
                                    ref_tgt_in,
                                    keep_ratio_override=ref_keep_ratio,
                                    return_aux=False,
                                    return_mtp=False,
                                )
                            else:
                                ref_out = ref_m(
                                    ref_imgs,
                                    ref_tgt_in,
                                    keep_ratio_override=0.45,
                                    return_aux=False,
                                    return_mtp=False,
                                    compute_ink_recall=False,
                                )
                        ref_logits = ref_out["logits"]
                        del ref_out
                ref_v = int(ref_logits.shape[-1])
                if ref_v < s_v_rkl:
                    s_logits_p = s_logits_p[..., :ref_v]
                    rkl_targets = torch.where(
                        rkl_targets >= ref_v,
                        torch.full_like(rkl_targets, pad_tok_rkl),
                        rkl_targets,
                    )
                elif ref_v > s_v_rkl:
                    ref_logits = ref_logits[..., :s_v_rkl]
                rkl_loss = compute_generalized_jsd_loss(
                    s_logits_p,
                    ref_logits,
                    rkl_targets,
                    beta=0.0,
                    temp=float(pseudo_struct_rkl_temp),
                    ignore_index=pad_tok_rkl,
                    return_gate_frac=False,
                )
                del ref_logits
                losses["loss"] = losses["loss"] + rkl_w * rkl_loss
        losses["pseudo_struct_rkl_loss"] = rkl_loss

    # EXP-V3-08: Optional Cross-Style Logit KL Consistency (0 overhead when weight <= 0 or no paired_images).
    if float(cross_style_kl_weight) > 0.0 and paired_images is not None:
        kl_dec_in = dec_in if run_cass else tgt_in
        with amp_ctx:
            with _skip_dead_aux_heads(
                model,
                skip_sys_y=True,
                skip_sys_count=not need_band_sys_count,
                skip_staff_seg=(
                    (not bool(getattr(model.cfg, "staff_geometry_field", False)))
                    and (not bool(getattr(model.cfg, "enable_vprofile_struct_head", False)))
                ),
                skip_stroke_hog=True,
            ):
                mem_b, aux_enc_b, router_info_b = model.encode_image(
                    paired_images,
                    return_aux=need_band_sys_count,
                )
                extra_b: Dict[str, Any] = {}
                if (
                    aux_enc_b.get("vprofile_sys_pred") is not None
                    and aux_enc_b.get("vprofile_staves_pred") is not None
                ):
                    extra_b["vprofile_struct"] = (
                        aux_enc_b["vprofile_sys_pred"],
                        aux_enc_b["vprofile_staves_pred"],
                    )
                if aux_enc_b.get("vprofile_sys_pred") is not None:
                    extra_b["band_n_sys_est"] = aux_enc_b["vprofile_sys_pred"].detach()
                elif aux_enc_b.get("sys_count_pred") is not None:
                    extra_b["band_n_sys_est"] = aux_enc_b["sys_count_pred"].detach()
                elif router_info_b.get("sys_count_pred") is not None:
                    extra_b["band_n_sys_est"] = router_info_b["sys_count_pred"].detach()
                if router_info_b.get("mem_y_norm") is not None:
                    extra_b["mem_y_norm"] = router_info_b["mem_y_norm"]
                logits_b, _, _, _, _ = model._decode_tokens_impl(
                    kl_dec_in,
                    mem_b,
                    return_mtp=False,
                    return_aux=False,
                    apply_tok_dropout=False,
                    coord_feat=router_info_b.get("coord_feat"),
                    out_extra=extra_b,
                )
        kl_mask = (tgt_out != PAD_ID)
        cs_kl = compute_cross_style_logit_kl(
            s_logits_raw,
            logits_b,
            mask=kl_mask,
            temp=float(cross_style_kl_temp),
            stop_grad=True,
        )
        losses["cross_style_kl_loss"] = cs_kl
        losses["loss"] = losses["loss"] + float(cross_style_kl_weight) * cs_kl

    # Vectorized token-level unlikelihood loss (--unlikelihood-weight > 0; 0% overhead when 0.0).
    if float(unlikelihood_weight) > 0.0 and "ce_loss" in losses and (
        out.get("logits") is not None or out.get("dec_h") is not None
    ):
        _is_bf_ul = bool(getattr(model.cfg, "bekern_full", False))
        _tok2id_ul = bekern_full.FULL_TOKEN_TO_ID if _is_bf_ul else data.TOKEN_TO_ID
        _ul_v = int(out["logits"].shape[-1]) if out.get("logits") is not None else int(model.cfg.vocab_size)
        _ul_dead_ids = _get_dead_token_ids(
            _ul_v,
            pad_tok_eff,
            is_bekern_full=_is_bf_ul,
        )
        _ul_loss = _compute_unlikelihood_loss(
            out.get("logits"),
            tgt_in,
            tgt_out_for_loss,
            pad_id=pad_tok_eff,
            bar_rest_id=int(_tok2id_ul.get("bar-rest", 95)),
            staff_id=int(_tok2id_ul.get("<staff>", 250)),
            dead_token_ids=_ul_dead_ids,
            dec_h=(None if out.get("logits") is not None else out.get("dec_h")),
            lm_head=(None if out.get("logits") is not None else model.lm_head),
            chunk_tokens=_eff_chunk_ce,
            delta_eos=(None if out.get("logits") is not None else out.get("delta_eos")),
            eos_id=model.cfg.resolved_eos_id(),
        ).to(dtype=losses["loss"].dtype)
        losses["unlikelihood_loss"] = _ul_loss
        losses["loss"] = losses["loss"] + float(unlikelihood_weight) * _ul_loss

    # Training-only Flash-safe anchor 2D visual grounding & coverage loss (0% overhead when weight == 0.0).
    if float(visual_grounding_loss_weight) > 0.0 and model.training and "ce_loss" in losses:
        _vg_loss = compute_visual_grounding_loss(
            model,
            out,
            tgt_out_for_loss,
            has_content=has_content,
            max_anchors=128,
            grid_bins=16,
        ).to(dtype=losses["loss"].dtype)
        losses["visual_grounding_loss"] = _vg_loss
        losses["loss"] = losses["loss"] + float(visual_grounding_loss_weight) * _vg_loss

    # Iter37: Optional 1-pass TagInsertEditorHead loss (--tag-insert-loss-weight > 0, default 0.0)
    ti_w = float(tag_insert_loss_weight)
    _raw_m_ti = model._orig_mod if hasattr(model, "_orig_mod") else model
    _ti_head = getattr(_raw_m_ti, "tag_insert_editor", None)
    if (
        ti_w > 0.0
        and _ti_head is not None
        and out.get("mem_final") is not None
        and int(orig_tgt_out_raw.shape[1]) > 0
    ):
        from tag_insert_editor import (  # type: ignore
            build_levenshtein_edit_targets,
            compute_tag_insert_loss,
            corrupt_hyp_for_tag_insert,
        )

        canvas_len_ti = int(getattr(_ti_head, "canvas_len", 48))
        mem_ti = out["mem_final"].detach()
        bsz_ti = int(orig_tgt_out_raw.shape[0])
        v_ti = int(_raw_m_ti.cfg.vocab_size)
        prot_ids_ti: set[int] = {
            int(pad_tok_eff),
            int(_raw_m_ti.cfg.resolved_bos_id()),
            int(_raw_m_ti.cfg.resolved_eos_id()),
            int(_raw_m_ti.cfg.resolved_sys_id()),
        }
        if bool(getattr(_raw_m_ti.cfg, "bekern_full", False)):
            prot_ids_ti.update(int(x) for x in bekern_full.SCHEMA_TOKEN_IDS)
            prot_ids_ti.update(int(x) for x in bekern_full.MODE_SWITCH_TOKEN_IDS)
            prot_ids_ti.add(int(bekern_full.PREV_STATE_OPEN_ID))
            prot_ids_ti.add(int(bekern_full.PREV_STATE_CLOSE_ID))
        prot_tuple_ti = tuple(sorted(prot_ids_ti))

        tgt_cpu_rows = orig_tgt_out_raw.detach().cpu().tolist()
        cps_cpu_ti = eff_close_ps_idx.detach().cpu().tolist() if eff_close_ps_idx is not None else [-1] * bsz_ti
        page_valid_cpu_ti = (
            page_valid_sw.detach().cpu().tolist()
            if page_valid_sw is not None
            else [True] * bsz_ti
        )
        hyp_rows_ti: List[List[int]] = []
        valid_rows_ti: List[List[bool]] = []
        tgt_dicts_ti: List[Dict[str, torch.Tensor]] = []
        for bi_ti in range(bsz_ti):
            if not page_valid_cpu_ti[bi_ti]:
                clean_ids = []
            else:
                row_ids = [int(x) for x in tgt_cpu_rows[bi_ti]]
                start_ti = max(0, int(cps_cpu_ti[bi_ti]) + 1) if cps_cpu_ti[bi_ti] >= 0 else 0
                clean_ids = [x for x in row_ids[start_ti:] if x != pad_tok_eff and 0 <= x < v_ti]
            if len(clean_ids) > canvas_len_ti:
                off_ti = random.randint(0, len(clean_ids) - canvas_len_ti)
                win_gt = clean_ids[off_ti : off_ti + canvas_len_ti]
            else:
                win_gt = clean_ids
            if len(win_gt) >= 3:
                hyp_list = corrupt_hyp_for_tag_insert(
                    win_gt,
                    vocab_size=v_ti,
                    protected_ids=prot_tuple_ti,
                    corrupt_rate=0.14,
                )[:canvas_len_ti]
                tdict = build_levenshtein_edit_targets(
                    hyp_list,
                    win_gt,
                    pad_id=pad_tok_eff,
                    protected_ids=prot_tuple_ti,
                    canvas_len=canvas_len_ti,
                )
            else:
                hyp_list = []
                tdict = build_levenshtein_edit_targets(
                    [],
                    [],
                    pad_id=pad_tok_eff,
                    protected_ids=prot_tuple_ti,
                    canvas_len=canvas_len_ti,
                )
            vlen_ti = len(hyp_list)
            hyp_rows_ti.append(hyp_list + [pad_tok_eff] * (canvas_len_ti - vlen_ti))
            valid_rows_ti.append([idx_c < vlen_ti for idx_c in range(canvas_len_ti)])
            tgt_dicts_ti.append(tdict)

        hyp_t_ti = torch.tensor(hyp_rows_ti, device=mem_ti.device, dtype=torch.long)
        valid_t_ti = torch.tensor(valid_rows_ti, device=mem_ti.device, dtype=torch.bool)
        stacked_targets_ti = {
            k: torch.stack([td[k] for td in tgt_dicts_ti], dim=0).to(device=mem_ti.device)
            for k in ("op_targets", "sub_targets", "ins1_targets", "ins2_targets", "protected_flags")
        }
        mem_valid_ti = out.get("router_info", {}).get("enc_valid_mask")
        with amp_ctx:
            ti_out_dict = compute_tag_insert_loss(
                _ti_head,
                _raw_m_ti.tok_emb,
                _raw_m_ti.lm_head,
                mem_ti,
                hyp_t_ti,
                stacked_targets_ti,
                valid_mask=valid_t_ti,
                mem_valid_mask=mem_valid_ti,
            )
        ti_loss = ti_out_dict["loss"].to(dtype=losses["loss"].dtype)
        losses["tag_insert_loss"] = ti_loss
        losses["loss"] = losses["loss"] + ti_w * ti_loss

    # Iter37: Optional UpgearHead & SystemRibbonHead supervised losses when oracle targets exist
    ug_w = float(upgear_loss_weight)
    eff_ug_tgt = upgear_targets or (l3_packed.get("upgear_targets") if isinstance(l3_packed, Mapping) else None)
    if ug_w > 0.0 and out.get("upgear_pred") is not None and isinstance(eff_ug_tgt, Mapping):
        from upgear_ribbon_head import compute_upgear_loss  # type: ignore

        ug_loss = compute_upgear_loss(out["upgear_pred"], **eff_ug_tgt).to(dtype=losses["loss"].dtype)
        losses["upgear_loss"] = ug_loss
        losses["loss"] = losses["loss"] + ug_w * ug_loss

    sr_head_w = float(system_ribbon_loss_weight)
    eff_sr_tgt = system_ribbon_targets or (
        l3_packed.get("system_ribbon_targets") if isinstance(l3_packed, Mapping) else None
    )
    if sr_head_w > 0.0 and out.get("system_ribbons") is not None and isinstance(eff_sr_tgt, Mapping):
        from upgear_ribbon_head import compute_system_ribbon_loss  # type: ignore

        sr_head_loss = compute_system_ribbon_loss(out["system_ribbons"], **eff_sr_tgt).to(dtype=losses["loss"].dtype)
        losses["system_ribbon_loss"] = sr_head_loss
        losses["loss"] = losses["loss"] + sr_head_w * sr_head_loss

    # Iter 39: Native SFT co-training for 11-class ProseLayoutHead on p3.detach()
    if has_cotrain_prose_boxes:
        _pl_out = out.get("prose_layout_out")
        if _pl_out is None and isinstance(out.get("router_info"), Mapping):
            _pl_out = out["router_info"].get("prose_layout_out")
        if isinstance(_pl_out, Mapping) and "heatmap" in _pl_out:
            from prose_layout_head import compute_prose_layout_loss  # type: ignore
            from prose_layout_gt import build_centernet_targets  # type: ignore

            _bsz_pl = int(images.shape[0])
            _chw_pl = eff_content_hw_px
            if _chw_pl is None:
                _chw_pl = torch.tensor(
                    [[float(images.shape[-2]), float(images.shape[-1])]],
                    dtype=torch.float32,
                ).expand(_bsz_pl, 2)
            _hm_pl = _pl_out["heatmap"]
            _pl_targets = build_centernet_targets(
                eff_cotrain_gt_boxes,
                h3=int(_hm_pl.shape[2]),
                w3=int(_hm_pl.shape[3]),
                content_hw_px=_chw_pl,
            )
            _pl_losses = compute_prose_layout_loss(
                _pl_out,
                _pl_targets,
                class_weights=prose_class_weights,
            )
            _pl_w = float(prose_layout_loss_weight)
            losses["prose_layout_loss"] = _pl_losses["total_loss"]
            losses["prose_heatmap_loss"] = _pl_losses["heatmap_loss"]
            losses["prose_box_loss"] = _pl_losses["box_loss"]
            losses["prose_giou_loss"] = _pl_losses["giou_loss"]
            losses["prose_orient_loss"] = _pl_losses["orient_loss"]
            losses["loss"] = losses["loss"] + (_pl_w * _pl_losses["total_loss"]).to(dtype=losses["loss"].dtype)

    # Iter 39: Supervised VerticalSpatialLayoutHead loss (sys_count, staves_per_sys, sys_y_bands)
    # Zero-cost no-op when VerticalSpatialLayoutHead is disabled or weight <= 0.0.
    _vsl_out = out.get("vertical_spatial_layout")
    if (
        isinstance(_vsl_out, Mapping)
        and float(vertical_spatial_loss_weight) > 0.0
    ):
        _is_bf_vsl = bool(getattr(model.cfg, "bekern_full", False))
        _tok_map_vsl = bekern_full.FULL_TOKEN_TO_ID if _is_bf_vsl else data.TOKEN_TO_ID
        _staff_tid_vsl = int(_tok_map_vsl.get("<staff>", -1))
        _staff_def_vsl = int(_tok_map_vsl.get("<staff-def>", -1)) if _is_bf_vsl else -1
        _bar_tids_vsl = [
            int(tid)
            for tok, tid in _tok_map_vsl.items()
            if (tok in ("bar", "barline") or tok.startswith("bar-")) and tok != "bar-rest"
        ]
        _vsl_bands_tgt = sys_y_bands_target
        if _vsl_bands_tgt is None and isinstance(l3_packed, Mapping):
            _vsl_bands_tgt = l3_packed.get("sys_y_bands_target")
        _vsl_sys_y_norms: Optional[Sequence[Any]] = None
        if isinstance(l3_packed, Mapping) and l3_packed.get("sys_y_norms") is not None:
            _vsl_sys_y_norms = l3_packed.get("sys_y_norms")
        elif batch_stream_telemetry is not None:
            _cands_syn = [
                (t.get("sys_y_norms") if isinstance(t, Mapping) else None)
                for t in batch_stream_telemetry
            ]
            if any(x is not None for x in _cands_syn):
                _vsl_sys_y_norms = _cands_syn
        _vsl_losses = compute_vertical_spatial_layout_loss(
            _vsl_out,
            orig_tgt_out_raw,
            sys_count_target=sys_count_target,
            sys_token_id=model.cfg.resolved_sys_id(),
            staff_token_id=_staff_tid_vsl,
            staff_def_id=_staff_def_vsl,
            bar_token_ids=_bar_tids_vsl,
            pad_token_id=model.cfg.resolved_pad_id(),
            eos_token_id=model.cfg.resolved_eos_id(),
            close_prev_state_idx=eff_close_ps_idx,
            page_valid_sw=page_valid_sw,
            sys_y_bands_target=_vsl_bands_tgt,
            sys_y_target=sys_y_target,
            sys_y_norms=_vsl_sys_y_norms,
            bekern_full_mode=_is_bf_vsl,
        )
        _vsl_w = float(vertical_spatial_loss_weight)
        losses["vertical_spatial_loss"] = _vsl_losses["total_loss"].to(dtype=losses["loss"].dtype)
        losses["vertical_spatial_sys_loss"] = _vsl_losses["sys_loss"].detach()
        losses["vertical_spatial_staves_loss"] = _vsl_losses["staves_loss"].detach()
        losses["vertical_spatial_bands_loss"] = _vsl_losses["bands_loss"].detach()
        losses["loss"] = losses["loss"] + _vsl_w * losses["vertical_spatial_loss"]

    # G11 Visual-Group-DRO per-sample CE re-weighting for non-bekern_full-dead-ce paths (0 extra forward pass)
    if (
        (not _dro_already_handled)
        and g11_visual_group_dro is not None
        and "ce_loss" in losses
        and not ((sw_out is None) and _is_bf_dead_ce)
    ):
        _dro_b = int(tgt_out_for_loss.shape[0])
        _dro_keys = [
            extract_visual_group_key(
                batch_stream_telemetry[i]
                if (batch_stream_telemetry is not None and i < len(batch_stream_telemetry))
                else None,
                domain=(str(domains[i]) if (domains is not None and i < len(domains)) else ""),
            )
            for i in range(_dro_b)
        ]
        _dro_w = g11_visual_group_dro.get_weights(
            _dro_keys, device=ref_out_t.device, dtype=torch.float32
        )
        if _dro_b == 1:
            _ce_raw_1 = losses["ce_loss"].detach().float().reshape(1)
            if g11_visual_group_dro_defer_update:
                g11_visual_group_dro.buffer_update(_dro_keys, _ce_raw_1)
            else:
                g11_visual_group_dro.update(_dro_keys, _ce_raw_1.cpu().tolist())
            _w0_t = _dro_w[0].to(dtype=losses["ce_loss"].dtype)
            losses["loss"] = losses["loss"] + (_w0_t - 1.0) * losses["ce_loss"]
            losses["ce_loss"] = losses["ce_loss"] * _w0_t
        elif _g11_dro_std_per_sample and _eff_chunk_ce > 0 and _has_mat_logits:
            _ls_dro = float(max(0.0, min(0.5, label_smoothing)))
            _tgt_dro = tgt_out_for_loss.to(dtype=torch.long)
            _mc_dro = out.get("v1_mask_btv")
            _per_sample_dro = _chunked_per_sample_active_ce(
                targets=_tgt_dro,
                masked_cols=_mc_dro,
                logits=out["logits"],
                chunk_tokens=_eff_chunk_ce,
                label_smoothing=_ls_dro,
                pad_id=pad_tok_eff,
                weight=ce_token_weights,
            )
            if g11_visual_group_dro_defer_update:
                g11_visual_group_dro.buffer_update(_dro_keys, _per_sample_dro)
            else:
                g11_visual_group_dro.update(_dro_keys, _per_sample_dro.detach().cpu().tolist())
            _ce_dro = chunked_active_ce_from_logits(
                out["logits"],
                _tgt_dro,
                _mc_dro,
                chunk_tokens=_eff_chunk_ce,
                label_smoothing=_ls_dro,
                pad_id=pad_tok_eff,
                weight=ce_token_weights,
                token_weights=_dro_w.unsqueeze(1),
                token_weight_denom_uses_token_weights=False,
            ).to(dtype=losses["ce_loss"].dtype)
            losses["loss"] = (losses["loss"] - losses["ce_loss"].detach()) + _ce_dro
            losses["ce_loss"] = _ce_dro
        elif _g11_dro_std_per_sample:
            _v_dro = int(out["logits"].shape[-1])
            _ls_dro = float(max(0.0, min(0.5, label_smoothing)))
            _tgt_dro = tgt_out_for_loss.to(dtype=torch.long)
            _valid_dro = (_tgt_dro != pad_tok_eff) & (_tgt_dro >= 0) & (_tgt_dro < _v_dro)
            _per_tok_dro = F.cross_entropy(
                out["logits"].float().reshape(-1, _v_dro),
                _tgt_dro.reshape(-1),
                ignore_index=pad_tok_eff,
                label_smoothing=_ls_dro,
                reduction="none",
            ).reshape_as(_tgt_dro)
            _w_tok_dro = _valid_dro.float()
            if ce_token_weights is not None:
                _w_tok_dro = _w_tok_dro * ce_token_weights.detach().float()[_tgt_dro.clamp(0, _v_dro - 1)]
            _per_sample_dro = (_per_tok_dro * _w_tok_dro).sum(dim=1) / _w_tok_dro.sum(dim=1).clamp(min=1e-8)
            if g11_visual_group_dro_defer_update:
                g11_visual_group_dro.buffer_update(_dro_keys, _per_sample_dro)
            else:
                g11_visual_group_dro.update(_dro_keys, _per_sample_dro.detach().cpu().tolist())
            _ce_dro = (
                (_per_tok_dro * _w_tok_dro * _dro_w.unsqueeze(1)).sum()
                / _w_tok_dro.sum().clamp(min=1e-8)
            ).to(dtype=losses["ce_loss"].dtype)
            losses["loss"] = (losses["loss"] - losses["ce_loss"].detach()) + _ce_dro
            losses["ce_loss"] = _ce_dro
        else:
            # sw_out is active with B > 1: update EMA under no_grad and scale CE by batch mean DRO weight
            _tgt_dro = tgt_out_for_loss.to(dtype=torch.long)
            if (not _has_mat_logits) or (_eff_chunk_ce > 0):
                _per_sample_ng = _chunked_per_sample_active_ce(
                    targets=_tgt_dro,
                    masked_cols=None,
                    logits=out.get("logits"),
                    dec_h=(None if _has_mat_logits else out.get("dec_h")),
                    lm_head=(None if _has_mat_logits else model.lm_head),
                    chunk_tokens=max(1, _eff_chunk_ce),
                    label_smoothing=0.0,
                    pad_id=pad_tok_eff,
                    delta_eos=(None if _has_mat_logits else out.get("delta_eos")),
                    eos_id=model.cfg.resolved_eos_id(),
                )
            else:
                with torch.no_grad():
                    _v_dro = int(out["logits"].shape[-1])
                    _valid_dro = (_tgt_dro != pad_tok_eff) & (_tgt_dro >= 0) & (_tgt_dro < _v_dro)
                    _per_tok_ng = F.cross_entropy(
                        out["logits"].detach().float().reshape(-1, _v_dro),
                        _tgt_dro.reshape(-1),
                        ignore_index=pad_tok_eff,
                        reduction="none",
                    ).reshape_as(_tgt_dro)
                    _per_sample_ng = (_per_tok_ng * _valid_dro.float()).sum(dim=1) / _valid_dro.float().sum(dim=1).clamp(min=1e-8)
            if g11_visual_group_dro_defer_update:
                g11_visual_group_dro.buffer_update(_dro_keys, _per_sample_ng)
            else:
                g11_visual_group_dro.update(_dro_keys, _per_sample_ng.cpu().tolist())
            _w_mean_t = _dro_w.mean().to(dtype=losses["ce_loss"].dtype)
            losses["loss"] = losses["loss"] + (_w_mean_t - 1.0) * losses["ce_loss"]
            losses["ce_loss"] = losses["ce_loss"] * _w_mean_t

    # G11 StyleAdversarialHead (GRL + 2-layer MLP on mean-pooled mem_final; 0 overhead when weight <= 0)
    if float(g11_style_adv_weight) > 0.0 and out.get("style_adv_logits") is not None:
        _adv_logits: torch.Tensor = out["style_adv_logits"]
        _adv_targets = extract_g11_style_class_ids(
            batch_stream_telemetry=batch_stream_telemetry,
            domains=domains,
            batch_size=int(_adv_logits.shape[0]),
            num_classes=int(_adv_logits.shape[-1]),
            device=_adv_logits.device,
        )
        _adv_loss = F.cross_entropy(_adv_logits.float(), _adv_targets).to(dtype=losses["loss"].dtype)
        losses["style_adv_loss"] = _adv_loss
        losses["loss"] = losses["loss"] + float(g11_style_adv_weight) * _adv_loss

    # G11 Sub-batch-capped Online GPU Dual-View KL + optional mem_final cosine consistency
    # Strictly capped at 1 sample per call/step when paired_images is absent (RTX 4080S VRAM <= 13.8 GB).
    if (
        float(g11_dual_view_prob) > 0.0
        and paired_images is None
        and int(images.shape[0]) >= 1
        and (float(g11_dual_view_prob) >= 1.0 or random.random() < float(g11_dual_view_prob))
    ):
        _dv_idx = random.randrange(int(images.shape[0]))
        _dv_img = generate_gpu_photometric_view(images[_dv_idx : _dv_idx + 1])
        _dv_dec_in = (dec_in if run_cass else tgt_in)[_dv_idx : _dv_idx + 1]
        _dv_chw = (
            eff_content_hw_px[_dv_idx : _dv_idx + 1]
            if (eff_content_hw_px is not None and int(eff_content_hw_px.shape[0]) > _dv_idx)
            else None
        )
        with amp_ctx:
            with _skip_dead_aux_heads(
                model,
                skip_sys_y=True,
                skip_sys_count=not need_band_sys_count,
                skip_staff_seg=(
                    (not bool(getattr(model.cfg, "staff_geometry_field", False)))
                    and (not bool(getattr(model.cfg, "enable_vprofile_struct_head", False)))
                ),
                skip_stroke_hog=True,
            ):
                _dv_mem, _dv_aux_enc, _dv_rinfo = model.encode_image(
                    _dv_img,
                    return_aux=need_band_sys_count,
                    content_hw_px=_dv_chw,
                )
                _dv_extra: Dict[str, Any] = {}
                if (
                    _dv_aux_enc.get("vprofile_sys_pred") is not None
                    and _dv_aux_enc.get("vprofile_staves_pred") is not None
                ):
                    _dv_extra["vprofile_struct"] = (
                        _dv_aux_enc["vprofile_sys_pred"],
                        _dv_aux_enc["vprofile_staves_pred"],
                    )
                if _dv_aux_enc.get("vprofile_sys_pred") is not None:
                    _dv_extra["band_n_sys_est"] = _dv_aux_enc["vprofile_sys_pred"].detach()
                elif _dv_aux_enc.get("sys_count_pred") is not None:
                    _dv_extra["band_n_sys_est"] = _dv_aux_enc["sys_count_pred"].detach()
                elif _dv_rinfo.get("sys_count_pred") is not None:
                    _dv_extra["band_n_sys_est"] = _dv_rinfo["sys_count_pred"].detach()
                if _dv_rinfo.get("mem_y_norm") is not None:
                    _dv_extra["mem_y_norm"] = _dv_rinfo["mem_y_norm"]
                _dv_chunked = (s_logits_raw is None) and (out.get("dec_h") is not None) and (_eff_chunk_ce > 0)
                if _dv_chunked:
                    _dv_extra["defer_lm_head"] = True
                    _dv_extra["want_dec_h"] = True
                _dv_logits, _, _, _, _ = model._decode_tokens_impl(
                    _dv_dec_in,
                    _dv_mem,
                    return_mtp=False,
                    return_aux=False,
                    apply_tok_dropout=False,
                    coord_feat=_dv_rinfo.get("coord_feat"),
                    out_extra=_dv_extra,
                )
        _dv_mask = tgt_out[_dv_idx : _dv_idx + 1] != pad_tok_eff
        if _dv_chunked:
            _de_a_all = out.get("delta_eos")
            _dv_kl = _chunked_cross_style_logit_kl_from_h(
                out["dec_h"][_dv_idx : _dv_idx + 1],
                _dv_extra["dec_h"],
                model.lm_head,
                mask=_dv_mask,
                temp=float(cross_style_kl_temp),
                stop_grad=True,
                chunk_tokens=_eff_chunk_ce,
                delta_eos_a=(_de_a_all[_dv_idx : _dv_idx + 1] if _de_a_all is not None else None),
                delta_eos_b=_dv_extra.get("delta_eos"),
                eos_id=model.cfg.resolved_eos_id(),
            )
        else:
            _dv_kl = compute_cross_style_logit_kl(
                s_logits_raw[_dv_idx : _dv_idx + 1],
                _dv_logits,
                mask=_dv_mask,
                temp=float(cross_style_kl_temp),
                stop_grad=True,
            )
        _dv_kl_w = float(cross_style_kl_weight) if float(cross_style_kl_weight) > 0.0 else float(g11_dual_view_weight)
        _dv_total = _dv_kl_w * _dv_kl
        _mem_a_all = out.get("mem_final")
        if isinstance(_mem_a_all, torch.Tensor) and int(_mem_a_all.shape[0]) > _dv_idx:
            _pa = _mem_a_all[_dv_idx : _dv_idx + 1].float().mean(dim=1)
            _pb = _dv_mem[-1].float().mean(dim=1)
            _cos_ab = (1.0 - F.cosine_similarity(_pa, _pb.detach(), dim=-1)).mean()
            _cos_ba = (1.0 - F.cosine_similarity(_pb, _pa.detach(), dim=-1)).mean()
            _dv_cos = 0.5 * (_cos_ab + _cos_ba)
            losses["g11_dual_view_cos"] = _dv_cos
            _dv_total = _dv_total + 0.05 * _dv_cos
        losses["g11_dual_view_kl"] = _dv_kl
        losses["g11_dual_view_loss"] = _dv_total.to(dtype=losses["loss"].dtype)
        losses["loss"] = losses["loss"] + losses["g11_dual_view_loss"]

    return losses, out


# ---------------------------------------------------------------------------
# 5a-rlvr. Verifiable-Reward GRPO (EXP-L1, 100% opt-in via --rlvr-grpo)
# ---------------------------------------------------------------------------


def _resolve_id2tok(cfg: UniOMRv2Config) -> Dict[int, str]:
    """Return the exact ``id -> token`` mapping (including specials) for ``cfg``."""
    vsz = int(getattr(cfg, "vocab_size", VOCAB_SIZE))
    if bool(getattr(cfg, "bekern_full", False)) or bekern_full.is_bekern_full_vocab_size(vsz):
        return {i: t for i, t in bekern_full.FULL_ID_TO_TOKEN.items() if i < vsz}
    return dict(UNI_ID_TO_TOKEN)


def _repeat_mem_levels(mem_levels: Any, repeats: int) -> Any:
    if repeats <= 1:
        return mem_levels
    if isinstance(mem_levels, tuple):
        return tuple(m.repeat_interleave(repeats, dim=0) for m in mem_levels)
    if isinstance(mem_levels, list):
        return [m.repeat_interleave(repeats, dim=0) for m in mem_levels]
    return mem_levels.repeat_interleave(repeats, dim=0)


def _repeat_self_kv_entry(skv: Any, repeats: int) -> Any:
    if skv is None:
        return None
    if isinstance(skv, StaticSelfKVCache):
        out = StaticSelfKVCache(
            skv.batch_size * repeats,
            int(skv.k_buf.shape[1]),
            skv.capacity,
            int(skv.k_buf.shape[3]),
            device=skv.k_buf.device,
            dtype=skv.k_buf.dtype,
        )
        if skv.seq_len > 0:
            out.k_buf[:, :, : skv.seq_len, :].copy_(
                skv.k_buf[:, :, : skv.seq_len, :].repeat_interleave(repeats, dim=0)
            )
            out.v_buf[:, :, : skv.seq_len, :].copy_(
                skv.v_buf[:, :, : skv.seq_len, :].repeat_interleave(repeats, dim=0)
            )
            out.seq_len = skv.seq_len
        return out
    return (skv[0].repeat_interleave(repeats, dim=0), skv[1].repeat_interleave(repeats, dim=0))


def _repeat_past_kvs(past_kvs: Any, repeats: int) -> Any:
    if past_kvs is None or repeats <= 1:
        return past_kvs
    if isinstance(past_kvs, dict):
        return {
            "self_banks": [
                _repeat_self_kv_entry(kv, repeats)
                for kv in past_kvs["self_banks"]
            ],
            "cross_banks": [
                (kv[0].repeat_interleave(repeats, dim=0), kv[1].repeat_interleave(repeats, dim=0))
                if kv is not None
                else None
                for kv in past_kvs["cross_banks"]
            ],
        }
    out: List[Any] = []
    for entry in past_kvs:
        if entry is None:
            out.append(None)
        else:
            skv, ckv = entry
            s_out = _repeat_self_kv_entry(skv, repeats)
            c_out = (
                (ckv[0].repeat_interleave(repeats, dim=0), ckv[1].repeat_interleave(repeats, dim=0))
                if ckv is not None
                else None
            )
            out.append((s_out, c_out))
    return out


def _apply_top_p_filtering(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus (top-p) filtering on 2D ``(N, V)`` float logits; always keeps top-1."""
    if top_p >= 1.0 or top_p <= 0.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    sorted_mask = (cumulative_probs - sorted_probs) > float(top_p)
    sorted_mask[..., 0] = False
    filtered = sorted_logits.masked_fill(sorted_mask, float("-inf"))
    out = torch.empty_like(logits)
    out.scatter_(dim=-1, index=sorted_indices, src=filtered)
    return out


def _mask_rlvr_dead_logits_(
    logits: torch.Tensor,
    pad_id: int,
    bos_id: int,
    *,
    is_bekern_full: bool = False,
) -> torch.Tensor:
    """In-place mask pad/bos and bekern-full dead tokens (747/748) to ``-inf``."""
    v_sz = int(logits.shape[-1])
    if 0 <= int(pad_id) < v_sz:
        logits[..., int(pad_id)] = float("-inf")
    if 0 <= int(bos_id) < v_sz:
        logits[..., int(bos_id)] = float("-inf")
    if is_bekern_full or bekern_full.is_bekern_full_vocab_size(v_sz):
        for _dead_tid in (bekern_full.PREV_STATE_OPEN_ID, bekern_full.PREV_STATE_CLOSE_ID):
            if 0 <= int(_dead_tid) < v_sz:
                logits[..., int(_dead_tid)] = float("-inf")
    return logits


def rlvr_grpo_step(
    model: UniOMRv2Net,
    ref_model: UniOMRv2Net,
    images: torch.Tensor,
    seq: torch.Tensor,
    *,
    id2tok: Optional[Dict[int, str]] = None,
    group_size: int = 4,
    temperature: float = 0.85,
    top_p: float = 0.92,
    kl_beta: float = 0.04,
    clip_eps: float = 0.20,
    max_len: Optional[int] = None,
    dense_prm: bool = True,
    dense_prm_alpha: float = 0.35,
    use_bf16: bool = False,
    use_static_kv: bool = True,
    max_consec_same_tok: int = 12,
    max_consec_empty_bars: int = 10,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Run one Verifiable-Reward GRPO step (EXP-L1) with amortized encoder & cross-KV.

    1. Encodes ``images`` once + precomputes cross-KV once under ``torch.no_grad()``,
       then samples ``G = group_size`` autoregressive rollouts per image via KV-cached
       nucleus sampling.
    2. Scores all ``B * G`` rollouts on CPU with ``score_bekern_rollout`` and computes
       group-normalized advantages ``A_i`` (zeros for degenerate ``std < 1e-6`` groups).
    3. Runs one parallel teacher-forced log-prob pass on policy ``model`` (with grad)
       and frozen ``ref_model`` (no grad) over the ``B * G`` sampled rollouts.
    4. Returns GRPO clipped surrogate + unbiased reverse KL ``kl_beta * KL(pi_theta || pi_ref)``.
    """
    dev = device if device is not None else images.device
    G = max(1, int(group_size))
    B = int(images.shape[0])
    tok_map = id2tok if id2tok is not None else _resolve_id2tok(model.cfg)
    pad_id = int(model.cfg.resolved_pad_id())
    bos_id = int(model.cfg.resolved_bos_id())
    eos_id = int(model.cfg.resolved_eos_id())
    max_steps = (
        max(1, int(max_len))
        if max_len is not None
        else min(int(seq.shape[1]) + 128, 1536)
    )
    temp = max(1e-4, float(temperature))
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and dev.type == "cuda")
        else contextlib.nullcontext()
    )

    # --- 1. Amortized KV-cached nucleus rollout sampling (no grad) ---
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), amp_ctx:
            _want_sc_aux = getattr(model, "sys_count_head", None) is not None
            mem_sample, _aux_sample, _rinfo_sample = model.encode_image(images, return_aux=_want_sc_aux)
            _sc_t = _rinfo_sample.get("sys_count_pred")
            if _sc_t is None and isinstance(_aux_sample, dict):
                _sc_t = _aux_sample.get("sys_count_pred")
            if _sc_t is None:
                _sc_t = _rinfo_sample.get("vprofile_sys_pred")
            sys_count_pred_cpu: Optional[List[float]] = (
                [float(x) for x in _sc_t.detach().float().view(-1).cpu().tolist()]
                if _sc_t is not None
                else None
            )
            coord_sample = _rinfo_sample.get("coord_feat")
            base_past_kvs = model.precompute_cross_kv(
                mem_sample,
                coord_feat=coord_sample,
                static_self_kv_capacity=(max_steps + 2 if use_static_kv else None),
            )
            past_kvs = _repeat_past_kvs(base_past_kvs, G)
            del mem_sample, base_past_kvs

            sys_id = int(model.cfg.resolved_sys_id())
            staff_def_id = (
                int(bekern_full.FULL_TOKEN_TO_ID["<staff-def>"])
                if bool(getattr(model.cfg, "bekern_full", False))
                and "<staff-def>" in bekern_full.FULL_TOKEN_TO_ID
                else None
            )
            rollout_extra: Optional[Dict[str, Any]] = None
            sys_emitted_offset: Optional[torch.Tensor] = None
            staves_emitted_offset: Optional[torch.Tensor] = None
            if (
                getattr(model, "eos_progress_gate", None) is not None
                or getattr(model, "band_bias_alpha", None) is not None
                or bool(getattr(model.cfg, "use_query_spatial_bias", False))
            ):
                sys_emitted_offset = torch.zeros(B * G, dtype=torch.float32, device=dev)
                staves_emitted_offset = torch.zeros(B * G, dtype=torch.float32, device=dev)
                rollout_extra = {
                    "sys_emitted_offset": sys_emitted_offset,
                    "staves_emitted_offset": staves_emitted_offset,
                }
                if (
                    _rinfo_sample.get("vprofile_sys_pred") is not None
                    and _rinfo_sample.get("vprofile_staves_pred") is not None
                ):
                    vp_sys = _rinfo_sample["vprofile_sys_pred"].repeat_interleave(G, dim=0)
                    vp_stv = _rinfo_sample["vprofile_staves_pred"].repeat_interleave(G, dim=0)
                    rollout_extra["vprofile_struct"] = (vp_sys, vp_stv)
                    rollout_extra["band_n_sys_est"] = vp_sys.detach()
                elif _rinfo_sample.get("sys_count_pred") is not None:
                    rollout_extra["band_n_sys_est"] = (
                        _rinfo_sample["sys_count_pred"].detach().repeat_interleave(G, dim=0)
                    )
                if _rinfo_sample.get("mem_y_norm") is not None:
                    rollout_extra["mem_y_norm"] = _rinfo_sample["mem_y_norm"].repeat_interleave(G, dim=0)

            cur_ids = torch.full((B * G, 1), bos_id, dtype=torch.long, device=dev)
            finished = torch.zeros(B * G, dtype=torch.bool, device=dev)
            hit_eos = torch.zeros(B * G, dtype=torch.bool, device=dev)
            loop_aborted = torch.zeros(B * G, dtype=torch.bool, device=dev)
            # On-device straggler / runaway-loop detectors (zero per-step GPU-CPU sync).
            _same_thr = int(max_consec_same_tok)
            _empty_bar_thr = int(max_consec_empty_bars)
            _vocab_sz = max(1, int(model.cfg.vocab_size))
            _bar_mask_cpu = [False] * _vocab_sz
            _filler_mask_cpu = [False] * _vocab_sz
            for _tid, _tstr in tok_map.items():
                if not isinstance(_tid, int) or _tid < 0 or _tid >= _vocab_sz:
                    continue
                _ts = str(_tstr)
                if (
                    _ts in ("bar", "barline", "=", "==")
                    or (_ts.startswith("bar-") and _ts != "bar-rest")
                    or _ts.startswith("barline-")
                ):
                    _bar_mask_cpu[_tid] = True
                elif (
                    _ts in ("bar-rest", "rest", "<tab>", "<nl>", "<staff>", "sep", "nl")
                    or _ts.endswith("-rest")
                ):
                    _filler_mask_cpu[_tid] = True
            is_bar_tok = torch.tensor(_bar_mask_cpu, dtype=torch.bool, device=dev)
            is_empty_bar_filler = torch.tensor(_filler_mask_cpu, dtype=torch.bool, device=dev)
            prev_tok = torch.full((B * G,), -1, dtype=torch.long, device=dev)
            consec_same = torch.zeros(B * G, dtype=torch.long, device=dev)
            consec_empty_bars = torch.zeros(B * G, dtype=torch.long, device=dev)
            bar_has_content = torch.zeros(B * G, dtype=torch.bool, device=dev)

            out_tokens: List[torch.Tensor] = [cur_ids]
            old_logp_steps: List[torch.Tensor] = []

            for t_i in range(max_steps):
                logits_step, _, _, _, past_kvs = model._decode_tokens_impl(
                    cur_ids,
                    memory=None,
                    return_mtp=False,
                    return_aux=False,
                    past_kvs=past_kvs,
                    use_cache=True,
                    apply_tok_dropout=False,
                    out_extra=rollout_extra,
                )
                if (
                    rollout_extra is not None
                    and sys_emitted_offset is not None
                    and staves_emitted_offset is not None
                ):
                    cur_1d = cur_ids.squeeze(1)
                    sys_emitted_offset = sys_emitted_offset + (cur_1d == sys_id).to(torch.float32)
                    rollout_extra["sys_emitted_offset"] = sys_emitted_offset
                    if staff_def_id is not None:
                        staves_emitted_offset = staves_emitted_offset + (cur_1d == staff_def_id).to(torch.float32)
                        rollout_extra["staves_emitted_offset"] = staves_emitted_offset
                step_logits = logits_step[:, -1, :].float()
                _mask_rlvr_dead_logits_(
                    step_logits,
                    pad_id,
                    bos_id,
                    is_bekern_full=bool(getattr(model.cfg, "bekern_full", False)),
                )

                raw_log_probs = F.log_softmax(step_logits, dim=-1)
                scaled_logits = _apply_top_p_filtering(step_logits / temp, float(top_p))
                probs = F.softmax(scaled_logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)

                tok_old_logp = raw_log_probs.gather(1, next_tok.unsqueeze(1)).squeeze(1)
                tok_old_logp = torch.where(finished, torch.zeros_like(tok_old_logp), tok_old_logp)
                old_logp_steps.append(tok_old_logp)

                next_tok = torch.where(finished, torch.full_like(next_tok, pad_id), next_tok)
                out_tokens.append(next_tok.unsqueeze(1))

                active = ~finished
                just_eos = active & (next_tok == eos_id)
                hit_eos = hit_eos | just_eos

                # Per-slot runaway identical-token & empty-bar loop detection
                same_as_prev = active & (next_tok == prev_tok)
                consec_same = torch.where(
                    active,
                    torch.where(same_as_prev, consec_same + 1, torch.ones_like(consec_same)),
                    consec_same,
                )
                prev_tok = torch.where(active, next_tok, prev_tok)
                safe_tok = next_tok.clamp(0, _vocab_sz - 1)
                tok_is_bar = is_bar_tok[safe_tok]
                tok_is_filler = is_empty_bar_filler[safe_tok]
                consec_empty_bars = torch.where(
                    active & tok_is_bar,
                    torch.where(bar_has_content, torch.zeros_like(consec_empty_bars), consec_empty_bars + 1),
                    torch.where(
                        active & (~tok_is_bar) & (~tok_is_filler),
                        torch.zeros_like(consec_empty_bars),
                        consec_empty_bars,
                    ),
                )
                bar_has_content = torch.where(
                    active & tok_is_bar,
                    torch.zeros_like(bar_has_content),
                    torch.where(
                        active & (~tok_is_bar) & (~tok_is_filler),
                        torch.ones_like(bar_has_content),
                        bar_has_content,
                    ),
                )
                ident_loop = (
                    (active & (~just_eos) & (consec_same >= _same_thr))
                    if _same_thr > 0
                    else torch.zeros_like(finished)
                )
                empty_bar_loop = (
                    (active & (~just_eos) & (consec_empty_bars >= _empty_bar_thr))
                    if _empty_bar_thr > 0
                    else torch.zeros_like(finished)
                )
                slot_loop_abort = ident_loop | empty_bar_loop
                loop_aborted = loop_aborted | slot_loop_abort
                finished = finished | just_eos | slot_loop_abort
                if (t_i & 7) == 7 and bool(finished.all()):
                    break
                cur_ids = next_tok.unsqueeze(1)

            rollout_ids = torch.cat(out_tokens, dim=1)  # (B*G, 1 + T_gen)
            old_log_probs = torch.stack(old_logp_steps, dim=1)  # (B*G, T_gen)
            hit_eos_cpu: List[bool] = [bool(x) for x in hit_eos.detach().cpu().tolist()]
            loop_abort_rate = float(loop_aborted.float().mean().item())
            del past_kvs
    finally:
        if was_training:
            model.train()

    # --- 2. Pure-CPU verifiable reward scoring & group-normalized advantages ---
    rollout_cpu = rollout_ids.detach().cpu().tolist()
    ref_cpu = seq.detach().cpu().tolist()
    all_rewards: List[float] = []
    all_advs: List[float] = []
    metric_sums: Dict[str, float] = {
        "tok_lcs": 0.0,
        "bar_note_f1": 0.0,
        "sys_completeness": 0.0,
        "r_meter": 0.0,
        "expr_music_f1": 0.0,
        "l3_text_f1": 0.0,
        "expr_l3_f1": 0.0,
        "rbe_penalty": 0.0,
        "staff_drop_penalty": 0.0,
        "tail_bar_loop_penalty": 0.0,
        "multirest_double_emit_penalty": 0.0,
        "sys_count_alignment_penalty": 0.0,
        "span_balance_penalty": 0.0,
        "spine_collapse_penalty": 0.0,
        "staff_count_consistency_penalty": 0.0,
        "transpose_mismatch_penalty": 0.0,
        "header_explosion_penalty": 0.0,
        "ngram_spam_penalty": 0.0,
        "cross_system_dup_penalty": 0.0,
        "hit_eos": 0.0,
    }
    group_stds: List[float] = []
    batch_is_nc: List[bool] = []
    for b in range(B):
        ref_b = ref_cpu[b]
        sc_pred_b = (
            sys_count_pred_cpu[b]
            if (sys_count_pred_cpu is not None and b < len(sys_count_pred_cpu))
            else None
        )
        g_rewards: List[float] = []
        is_nc_b = False
        for g in range(G):
            idx = b * G + g
            r_val, m_dict = score_bekern_rollout(
                rollout_cpu[idx],
                ref_b,
                tok_map,
                sys_count_pred=sc_pred_b,
                hit_eos=hit_eos_cpu[idx],
            )
            if float(m_dict.get("is_neg_control", 0.0)) > 0.5:
                is_nc_b = True
            g_rewards.append(r_val)
            all_rewards.append(r_val)
            for mk in metric_sums:
                metric_sums[mk] += float(m_dict.get(mk, 0.0))
        batch_is_nc.append(is_nc_b)
        g_advs = compute_grpo_advantages(g_rewards)
        all_advs.extend(g_advs)
        g_mean = sum(g_rewards) / float(G)
        g_std = math.sqrt(sum((x - g_mean) ** 2 for x in g_rewards) / float(G))
        group_stds.append(g_std)

    advantages = torch.tensor(all_advs, dtype=torch.float32, device=dev)  # (B*G,)
    tgt_in = rollout_ids[:, :-1]
    tgt_out = rollout_ids[:, 1:]
    valid_mask = (tgt_out != pad_id).to(dtype=torch.float32)  # (B*G, T_gen)

    # --- 2b. Dense PRM localized bar-level token advantages (zero extra forward passes) ---
    T_gen = int(tgt_out.shape[1])
    eff_dense_alpha = float(max(0.0, min(1.0, dense_prm_alpha)))
    use_dense_prm = bool(dense_prm) and (eff_dense_alpha > 0.0) and (T_gen > 0)
    dense_prm_active_rows = 0
    if use_dense_prm:
        adv_bt = advantages.unsqueeze(1).expand(B * G, T_gen).clone()
        for b in range(B):
            if batch_is_nc[b]:
                # Keep pure sequence-level [-1.0, +1.0] advantage on negative controls
                continue
            ref_b = ref_cpu[b]
            sc_pred_b = (
                sys_count_pred_cpu[b]
                if (sys_count_pred_cpu is not None and b < len(sys_count_pred_cpu))
                else None
            )
            r_tok_rows: List[List[float]] = []
            for g in range(G):
                idx = b * G + g
                r_tok_rows.append(
                    compute_dense_prm_token_rewards(
                        rollout_cpu[idx][1:],
                        ref_b,
                        tok_map,
                        seq_len=T_gen,
                        hit_eos=hit_eos_cpu[idx],
                        sys_count_pred=sc_pred_b,
                    )
                )
            r_tok_b = torch.tensor(r_tok_rows, dtype=torch.float32, device=dev)  # (G, T_gen)
            sl = slice(b * G, (b + 1) * G)
            m_b = valid_mask[sl]
            grp_mean = (r_tok_b * m_b).sum() / m_b.sum().clamp(min=1.0)
            a_span_b = (r_tok_b - grp_mean) * m_b
            adv_bt[sl] = (1.0 - eff_dense_alpha) * advantages[sl].unsqueeze(1) + eff_dense_alpha * a_span_b
            dense_prm_active_rows += 1
    else:
        adv_bt = advantages.unsqueeze(1)

    # --- 3. Parallel teacher-forced log-prob pass: policy (with grad) & ref (no grad) ---
    # Compute logits_theta under model.eval() so dropout / MixStyle state matches
    # the rollout pass and ref_model, then restore model.train() afterward.
    def _build_tf_extra(rinfo: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        ex: Dict[str, Any] = {}
        if (
            rinfo.get("vprofile_sys_pred") is not None
            and rinfo.get("vprofile_staves_pred") is not None
        ):
            vp_s = rinfo["vprofile_sys_pred"].repeat_interleave(G, dim=0)
            vp_st = rinfo["vprofile_staves_pred"].repeat_interleave(G, dim=0)
            ex["vprofile_struct"] = (vp_s, vp_st)
            ex["band_n_sys_est"] = vp_s.detach()
        elif rinfo.get("sys_count_pred") is not None:
            ex["band_n_sys_est"] = rinfo["sys_count_pred"].detach().repeat_interleave(G, dim=0)
        if rinfo.get("mem_y_norm") is not None:
            ex["mem_y_norm"] = rinfo["mem_y_norm"].repeat_interleave(G, dim=0)
        return ex if ex else None

    model.eval()
    try:
        with amp_ctx:
            mem_theta, _, router_info = model.encode_image(images, return_aux=False)
            coord_theta = router_info.get("coord_feat")
            mem_theta_rep = _repeat_mem_levels(mem_theta, G)
            coord_theta_rep = (
                coord_theta.repeat_interleave(G, dim=0) if coord_theta is not None else None
            )
            theta_extra = _build_tf_extra(router_info)
            logits_theta, _, _, _, _ = model._decode_tokens_impl(
                tgt_in,
                mem_theta_rep,
                return_mtp=False,
                return_aux=False,
                apply_tok_dropout=False,
                coord_feat=coord_theta_rep,
                out_extra=theta_extra,
            )
    finally:
        if was_training:
            model.train()

    safe_tgt_out = torch.where(tgt_out == pad_id, torch.full_like(tgt_out, eos_id), tgt_out)
    is_bf_vocab = bool(getattr(model.cfg, "bekern_full", False))
    logits_theta_f = logits_theta.float()
    _mask_rlvr_dead_logits_(logits_theta_f, pad_id, bos_id, is_bekern_full=is_bf_vocab)
    logp_theta = (
        F.log_softmax(logits_theta_f, dim=-1)
        .gather(2, safe_tgt_out.unsqueeze(-1))
        .squeeze(-1)
    )
    logp_theta = torch.where(tgt_out != pad_id, logp_theta, torch.zeros_like(logp_theta))

    with torch.no_grad(), amp_ctx:
        mem_ref, _, rinfo_ref = ref_model.encode_image(images, return_aux=False)
        coord_ref = rinfo_ref.get("coord_feat")
        mem_ref_rep = _repeat_mem_levels(mem_ref, G)
        coord_ref_rep = (
            coord_ref.repeat_interleave(G, dim=0) if coord_ref is not None else None
        )
        ref_extra = _build_tf_extra(rinfo_ref)
        logits_ref, _, _, _, _ = ref_model._decode_tokens_impl(
            tgt_in,
            mem_ref_rep,
            return_mtp=False,
            return_aux=False,
            apply_tok_dropout=False,
            coord_feat=coord_ref_rep,
            out_extra=ref_extra,
        )
        logits_ref_f = logits_ref.float()
        _mask_rlvr_dead_logits_(logits_ref_f, pad_id, bos_id, is_bekern_full=is_bf_vocab)
        logp_ref = (
            F.log_softmax(logits_ref_f, dim=-1)
            .gather(2, safe_tgt_out.unsqueeze(-1))
            .squeeze(-1)
        )
        logp_ref = torch.where(tgt_out != pad_id, logp_ref, torch.zeros_like(logp_ref))
        del mem_ref, mem_ref_rep, coord_ref, coord_ref_rep, logits_ref, logits_ref_f

    # --- 4. GRPO clipped surrogate + reverse KL penalty ---
    log_ratio = (logp_theta - old_log_probs.detach()).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    eps = float(max(0.0, clip_eps))
    surr1 = ratio * adv_bt
    surr2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * adv_bt
    pg_loss_tok = -torch.minimum(surr1, surr2)

    log_ref_diff = (logp_ref - logp_theta).clamp(-20.0, 20.0)
    kl_tok = torch.exp(log_ref_diff) - log_ref_diff - 1.0

    denom = valid_mask.sum().clamp(min=1.0)
    pg_loss = (pg_loss_tok * valid_mask).sum() / denom
    kl_loss = (kl_tok * valid_mask).sum() / denom
    total_loss = pg_loss + float(kl_beta) * kl_loss

    n_total = float(max(1, B * G))
    losses: Dict[str, torch.Tensor] = {
        "loss": total_loss,
        "pg_loss": pg_loss,
        "kl_loss": kl_loss,
    }
    stats: Dict[str, Any] = {
        "router_info": router_info,
        "reward_mean": float(sum(all_rewards) / n_total),
        "reward_std": float(sum(group_stds) / float(max(1, B))),
        "tok_lcs_mean": float(metric_sums["tok_lcs"] / n_total),
        "bar_note_f1_mean": float(metric_sums["bar_note_f1"] / n_total),
        "sys_completeness_mean": float(metric_sums["sys_completeness"] / n_total),
        "r_meter_mean": float(metric_sums["r_meter"] / n_total),
        "expr_music_f1_mean": float(metric_sums["expr_music_f1"] / n_total),
        "l3_text_f1_mean": float(metric_sums["l3_text_f1"] / n_total),
        "expr_l3_f1_mean": float(metric_sums["expr_l3_f1"] / n_total),
        "dense_prm_active": float(dense_prm_active_rows > 0),
        "rbe_penalty_mean": float(metric_sums["rbe_penalty"] / n_total),
        "staff_drop_penalty_mean": float(metric_sums["staff_drop_penalty"] / n_total),
        "tail_bar_loop_penalty_mean": float(metric_sums["tail_bar_loop_penalty"] / n_total),
        "multirest_double_emit_penalty_mean": float(metric_sums["multirest_double_emit_penalty"] / n_total),
        "sys_count_alignment_penalty_mean": float(metric_sums["sys_count_alignment_penalty"] / n_total),
        "span_balance_penalty_mean": float(metric_sums["span_balance_penalty"] / n_total),
        "spine_collapse_penalty_mean": float(metric_sums["spine_collapse_penalty"] / n_total),
        "staff_count_consistency_penalty_mean": float(metric_sums["staff_count_consistency_penalty"] / n_total),
        "transpose_mismatch_penalty_mean": float(metric_sums["transpose_mismatch_penalty"] / n_total),
        "header_explosion_penalty_mean": float(metric_sums["header_explosion_penalty"] / n_total),
        "ngram_spam_penalty_mean": float(metric_sums["ngram_spam_penalty"] / n_total),
        "cross_system_dup_penalty_mean": float(metric_sums["cross_system_dup_penalty"] / n_total),
        "hit_eos_rate": float(metric_sums["hit_eos"] / n_total),
        "loop_abort_rate": float(loop_abort_rate),
        "gen_len_mean": float(valid_mask.sum().item() / n_total),
    }
    return losses, stats


DEFAULT_POST_SFT_RLVR_TAR = r"D:\tmp\mega_corpus_200gb\rlvr_megacorp_unlabeled_10k.tar"
FALLBACK_POST_SFT_RLVR_TAR = r"D:\tmp\rlvr_megacorp_unlabeled_10k.tar"


def should_run_auto_post_sft_rlvr(args: argparse.Namespace) -> bool:
    """Return True iff the automatic in-process post-SFT RLVR stage should run.

    Hard safety guards (always False):
      - Already inside an RLVR run (``args.rlvr_grpo``) -> prevents recursion.
      - ``args.train_prose_head_only``, ``args.perf_gate``, or ``args.dry_run``.
      - ``args.post_sft_rlvr_steps <= 0``.

    Tri-state ``args.auto_post_sft_rlvr``:
      - ``False`` (``--no-auto-post-sft-rlvr``): explicitly disabled.
      - ``True``  (``--auto-post-sft-rlvr``): explicitly forced (even on tiny runs).
      - ``None``  (default): auto-enabled on flagship ``v3_rebalanced_140m`` runs
        with ``steps >= 4000``.
    """
    if bool(getattr(args, "rlvr_grpo", False)):
        return False
    if bool(getattr(args, "train_prose_head_only", False)):
        return False
    if bool(getattr(args, "perf_gate", False)):
        return False
    if bool(getattr(args, "dry_run", False)):
        return False
    rlvr_steps = int(getattr(args, "post_sft_rlvr_steps", 400) or 0)
    if rlvr_steps <= 0:
        return False

    flag = getattr(args, "auto_post_sft_rlvr", None)
    if flag is False:
        return False
    if flag is True:
        return True
    # Tri-state default (None): auto-enable on flagship >= 4k-step v3_rebalanced_140m runs.
    return (
        int(getattr(args, "steps", 0) or 0) >= 4000
        and str(getattr(args, "preset", "") or "") == "v3_rebalanced_140m"
    )


def _is_usable_labeled_rlvr_manifest(path: Path, sample_lines: int = 50) -> bool:
    """Return True iff ``path`` is a JSONL manifest containing at least 1 labeled row
    (non-empty ``bekerns``) whose referenced image file exists on disk.

    Guards against unlabeled tar-index JSONL files (e.g. ``rlvr_megacorp_unlabeled_10k.jsonl``
    with 0 ``bekerns`` and relative ``pages/`` archive members) overwriting a valid
    ``--fullpage-manifest`` during automatic post-SFT RLVR.
    """
    if not path.is_file():
        return False
    checked = 0
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                checked += 1
                try:
                    row = json.loads(line)
                except Exception:
                    if checked >= sample_lines:
                        break
                    continue
                if isinstance(row, Mapping):
                    bek = row.get("bekerns")
                    has_bek = (
                        (isinstance(bek, str) and bool(bek.strip()))
                        or (isinstance(bek, (list, tuple)) and any(str(x).strip() for x in bek))
                    )
                    if has_bek:
                        img_raw = row.get("image") or row.get("image_path") or row.get("img") or row.get("path")
                        if isinstance(img_raw, str) and img_raw.strip():
                            img_p = Path(img_raw.strip())
                            if img_p.is_file() or (path.parent / img_p).is_file():
                                return True
                if checked >= sample_lines:
                    break
    except OSError:
        return False
    return False


def build_post_sft_rlvr_args(
    args: argparse.Namespace,
    sft_ema_ckpt: Union[str, Path],
) -> argparse.Namespace:
    """Derive an in-process RLVR-GRPO ``Namespace`` from the completed SFT ``args``."""
    rlvr_args = copy.deepcopy(args)
    ckpt_str = str(sft_ema_ckpt)
    rlvr_steps = max(1, int(getattr(args, "post_sft_rlvr_steps", 400) or 400))
    rlvr_lr = float(getattr(args, "post_sft_rlvr_lr", 1.5e-5))

    rlvr_args.rlvr_grpo = True
    rlvr_args.auto_post_sft_rlvr = False  # Hard recursion guard
    rlvr_args.init_from = ckpt_str
    rlvr_args.rlvr_ref_ckpt = ckpt_str
    rlvr_args.resume = None
    rlvr_args.steps = rlvr_steps
    rlvr_args.lr = rlvr_lr
    rlvr_args.muon_lr = rlvr_lr
    rlvr_args.out_dir = (
        os.path.join(str(args.out_dir), "rlvr")
        if getattr(args, "out_dir", None)
        else None
    )

    # Disable SFT-only KD teacher, online HPO, online JIT render, prefix corruption,
    # JEPA auxiliary head, and SFT cooldown regularization decay during post-SFT RLVR
    # (rlvr_ref_model already anchors reverse KL to the exact SFT EMA checkpoint, and
    # online JIT render collapses rollout variance & grad norms ~4x on short RLVR horizons).
    rlvr_args.teacher_ckpt = None
    rlvr_args.kd_prob = 0.0
    rlvr_args.online_hpo_every = 0
    rlvr_args.online_jit_render = False
    rlvr_args.prefix_corrupt_prob = 0.0
    rlvr_args.jepa_prob = 0.0
    rlvr_args.reg_cooldown_decay = False
    rlvr_args.ema_milestone_steps = ""
    if float(getattr(rlvr_args, "rlvr_temp", 0.0) or 0.0) < 0.85:
        rlvr_args.rlvr_temp = 0.85
    rlvr_args.save_every_minutes = max(float(getattr(args, "save_every_minutes", 0.0) or 0.0), 15.0)
    rlvr_args.rlvr_micros_per_step = 2
    rlvr_args.rlvr_max_len = 1536

    # Scale warmup / eval / best_min_step safely to the shorter RLVR horizon.
    cur_warmup = int(getattr(args, "warmup_steps", 25) or 0)
    rlvr_args.warmup_steps = min(cur_warmup, max(1, rlvr_steps // 10)) if cur_warmup > 0 else 0
    cur_eval = int(getattr(args, "eval_every", 0) or 0)
    if cur_eval > 0:
        rlvr_args.eval_every = min(cur_eval, max(1, rlvr_steps // 2))
    cur_best_min = int(getattr(args, "best_min_step", 0) or 0)
    if cur_best_min > 0:
        rlvr_args.best_min_step = min(cur_best_min, max(1, rlvr_steps // 4))

    # Resolve manifest: explicit --post-sft-rlvr-manifest, else companion JSONL for
    # DEFAULT_POST_SFT_RLVR_TAR if usable (labeled with existing images), cleanly
    # falling back to --fullpage-manifest.
    explicit_manifest = getattr(args, "post_sft_rlvr_manifest", None)
    if explicit_manifest:
        exp_p = Path(str(explicit_manifest))
        if exp_p.suffix.lower() == ".tar":
            sib_jsonl = exp_p.with_suffix(".jsonl")
            if _is_usable_labeled_rlvr_manifest(sib_jsonl):
                rlvr_args.fullpage_manifest = str(sib_jsonl)
        else:
            rlvr_args.fullpage_manifest = str(explicit_manifest)
    else:
        for _cand_tar in (DEFAULT_POST_SFT_RLVR_TAR, FALLBACK_POST_SFT_RLVR_TAR):
            default_jsonl = Path(_cand_tar).with_suffix(".jsonl")
            if _is_usable_labeled_rlvr_manifest(default_jsonl):
                rlvr_args.fullpage_manifest = str(default_jsonl)
                break

    return rlvr_args


# ---------------------------------------------------------------------------
# 5b. Fast Exact Self-Speculative MTP-K Decoding & In-Training Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_mtp_speculative_v2(
    model: UniOMRv2Net,
    images: torch.Tensor,
    max_len: int = 256,
    keep_ratio_override: Optional[float] = None,
    return_info: bool = False,
) -> Any:
    """Exact self-speculative MTP-K greedy decoding for ``UniOMRv2Net``.

    Produces output bit-identical to ``model.generate()`` while verifying up to
    ``mtp_k`` tokens per decoder pass (1 GPU-CPU sync per block), yielding ~2.5-3x
    faster validation decoding on full pages. Falls back cleanly to ``model.generate()``
    when ``mtp_k <= 1`` or ``max_len <= 1``.
    """
    mtp_heads = getattr(model, "mtp_heads", None)
    n_extra = len(mtp_heads) if mtp_heads is not None else 0
    if (
        n_extra <= 0
        or max_len <= 1
        or not hasattr(model, "precompute_cross_kv")
        or bool(getattr(model.cfg, "bekern_full", False))
        or getattr(model, "eos_progress_gate", None) is not None
        or getattr(model, "band_bias_alpha", None) is not None
    ):
        return model.generate(
            images,
            max_len=max_len,
            keep_ratio_override=keep_ratio_override,
            return_info=return_info,
        )

    mem, _, router_info = model.encode_image(
        images, keep_ratio_override=keep_ratio_override, return_aux=False
    )
    coord_feat = router_info.get("coord_feat")
    B = images.shape[0]
    device = images.device
    pad_id = model.cfg.resolved_pad_id()
    bos_id = model.cfg.resolved_bos_id()
    eos_id = model.cfg.resolved_eos_id()
    bos = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
    past_kvs: Any = model.precompute_cross_kv(mem, coord_feat=coord_feat)
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    pad_tok = torch.full((B,), pad_id, dtype=torch.long, device=device)
    out_tokens: List[torch.Tensor] = [bos]

    # Step 0 (prefill BOS): get exact y_1 + (K-1) draft tokens for y_2..y_K.
    logits, mtp_logits, past_kvs = model.decode_tokens(
        bos,
        memory=None,
        return_mtp=True,
        return_aux=False,
        past_kvs=past_kvs,
        use_cache=True,
    )
    tok0 = logits[:, -1, :].argmax(dim=-1)
    out_tokens.append(tok0.unsqueeze(1))
    finished = finished | (tok0 == eos_id)
    emitted = 1

    if emitted < max_len and not bool(finished.all()):
        drafts = [h[:, -1, :].argmax(dim=-1) for h in mtp_logits]
        verify_ids = torch.stack([tok0, *drafts], dim=1)  # (B, K)

        while emitted < max_len:
            rem = max_len - emitted
            if verify_ids.shape[1] > rem:
                verify_ids = verify_ids[:, :rem]
            m = int(verify_ids.shape[1])
            if isinstance(past_kvs, dict):
                first_sb = next((sb for sb in past_kvs["self_banks"] if sb is not None), None)
                past_len = int(first_sb[0].shape[2]) if first_sb is not None else 0
            else:
                past_len = int(past_kvs[0][0][0].shape[2])

            logits, mtp_logits, new_past_kvs = model.decode_tokens(
                verify_ids,
                memory=None,
                return_mtp=True,
                return_aux=False,
                past_kvs=past_kvs,
                use_cache=True,
            )
            preds = logits.argmax(dim=-1)  # (B, m)

            # Determine consecutive accepted draft count across all unfinished items (1 sync).
            fin_cum = finished.unsqueeze(1) | ((preds == eos_id).cumsum(dim=1) > 0)
            all_fin = fin_cum.all(dim=0)  # (m,)
            if m > 1:
                step_ok = (preds[:, :-1] == verify_ids[:, 1:]) | fin_cum[:, :-1]
                all_ok = step_ok.all(dim=0) & (~all_fin[:-1])
                n_accept = int(all_ok.cumprod(dim=0).sum().item())
            else:
                n_accept = 0

            n_emit = min(n_accept + 1, rem)
            for j in range(n_emit):
                tok_j = torch.where(finished, pad_tok, preds[:, j])
                out_tokens.append(tok_j.unsqueeze(1))
                finished = finished | (tok_j == eos_id)
            emitted += n_emit

            if emitted >= max_len or bool(finished.all()):
                break

            keep_len = past_len + n_emit
            if keep_len < past_len + m:
                if isinstance(new_past_kvs, dict):
                    past_kvs = {
                        "self_banks": [
                            (sb[0][:, :, :keep_len, :], sb[1][:, :, :keep_len, :]) if sb is not None else None
                            for sb in new_past_kvs["self_banks"]
                        ],
                        "cross_banks": new_past_kvs["cross_banks"],
                    }
                else:
                    past_kvs = [
                        ((sk[:, :, :keep_len, :], sv[:, :, :keep_len, :]), cross_kv)
                        for (sk, sv), cross_kv in new_past_kvs
                    ]
            else:
                past_kvs = new_past_kvs

            last_pos = n_emit - 1
            last_tok = out_tokens[-1].squeeze(1)
            next_drafts = [h[:, last_pos, :].argmax(dim=-1) for h in mtp_logits]
            verify_ids = torch.stack([last_tok, *next_drafts], dim=1)

    seq = torch.cat(out_tokens, dim=1)
    if return_info:
        return seq, router_info
    return seq


@torch.no_grad()
def eval_dataset_v2(
    model: UniOMRv2Net,
    val_samples: Any,
    device: torch.device,
    max_len: int = 256,
    batch_size: int = 4,
    use_bf16: bool = False,
) -> Dict[str, Any]:
    """Evaluate ``UniOMRv2Net`` using exact MTP-K speculative decoding (schema-identical to ``eval_dataset``)."""
    was_training = model.training
    model.eval()

    if isinstance(val_samples, Dataset):
        eval_ds: Dataset = val_samples
        if batch_size > 1 and hasattr(val_samples, "pairs") and len(val_samples) > 1:  # type: ignore[arg-type]
            sort_keys: List[Tuple[int, int, int]] = []
            for idx, entry in enumerate(val_samples.pairs):  # type: ignore[attr-defined]
                img_p = entry["image"] if isinstance(entry, dict) else entry[0]
                is_land = 1 if _fast_image_is_landscape(img_p) else 0
                bek_part = entry.get("bekerns", ()) if isinstance(entry, dict) else entry[1]
                try:
                    if isinstance(bek_part, (list, tuple)):
                        seq_len_est = sum(len(data.load_bekern(p)) for p in bek_part)
                    else:
                        seq_len_est = len(data.load_bekern(bek_part))
                except Exception:
                    seq_len_est = 0
                sort_keys.append((is_land, seq_len_est, idx))
            sort_keys.sort()
            eval_ds = Subset(val_samples, [idx for _, _, idx in sort_keys])
        loader: Any = DataLoader(
            eval_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_uni_batch,
            pin_memory=(device.type == "cuda" and sys.platform != "win32"),
        )
    elif isinstance(val_samples, DataLoader):
        loader = val_samples
    else:
        sample_list = list(val_samples)
        if not sample_list:
            if was_training:
                model.train()
            return {
                "n_samples": 0,
                "ser": 0.0,
                "mean_sample_ser": 0.0,
                "token_f1": 0.0,
                "token_precision": 0.0,
                "token_recall": 0.0,
                "sys_count_exact": 0.0,
                "tokens_per_sec": 0.0,
                "mean_compression_x": 0.0,
                "ink_recall": 0.0,
            }
        if batch_size > 1 and len(sample_list) > 1:
            sample_list = sorted(
                sample_list,
                key=lambda s: (
                    1 if int(s["image"].shape[2]) > int(s["image"].shape[1]) else 0,
                    int(s["seq"].shape[0]),
                ),
            )
        loader = [
            collate_uni_batch(sample_list[i : i + batch_size])
            for i in range(0, len(sample_list), batch_size)
        ]

    total_edits = 0
    total_ref_toks = 0
    total_pred_toks = 0
    total_gen_steps = 0
    sample_sers: List[float] = []
    f1s: List[float] = []
    precs: List[float] = []
    recs: List[float] = []
    sys_exact_hits = 0
    n_samples = 0
    compressions: List[float] = []
    ink_recalls: List[float] = []

    use_cuda_bf16 = bool(use_bf16 and device.type == "cuda")
    t_start = time.perf_counter()
    for batch in loader:
        images = _images_to_device_float(
            batch["images"], device, non_blocking=(device.type == "cuda")
        )
        seqs = batch["seq"]
        if use_cuda_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_ids, rinfo = generate_mtp_speculative_v2(
                    model, images, max_len=max_len, return_info=True
                )
        else:
            pred_ids, rinfo = generate_mtp_speculative_v2(
                model, images, max_len=max_len, return_info=True
            )

        n_in = int(rinfo["n_in"])
        n_out = int(rinfo["n_out"])
        comp = n_in / max(1, n_out)
        ink_rec = float(rinfo.get("ink_recall", 1.0))

        pred_cpu = pred_ids.detach().cpu().tolist()
        ref_cpu = seqs.detach().cpu().tolist()
        _use_bf_dec = (
            bool(getattr(model.cfg, "bekern_full", False))
            or bekern_full.is_bekern_full_vocab_size(int(getattr(model.cfg, "vocab_size", VOCAB_SIZE)))
        )
        _decode_fn = bekern_full.decode_full if _use_bf_dec else decode_uni
        for p_row, r_row in zip(pred_cpu, ref_cpu):
            pred_toks = _decode_fn(p_row, skip_special=True)
            ref_toks = _decode_fn(r_row, skip_special=True)
            edits = levenshtein_distance(ref_toks, pred_toks)
            total_edits += edits
            total_ref_toks += len(ref_toks)
            total_pred_toks += len(pred_toks)
            total_gen_steps += max(1, len(pred_toks) + 1)
            sample_sers.append(edits / max(1, len(ref_toks)))

            p, r, f1 = compute_token_f1(ref_toks, pred_toks)
            precs.append(p)
            recs.append(r)
            f1s.append(f1)

            if pred_toks.count(SYS_TOKEN) == ref_toks.count(SYS_TOKEN):
                sys_exact_hits += 1
            compressions.append(comp)
            ink_recalls.append(ink_rec)
            n_samples += 1

    elapsed = max(1e-6, time.perf_counter() - t_start)
    if was_training:
        model.train()

    return {
        "n_samples": n_samples,
        "ser": round(total_edits / max(1, total_ref_toks), 6),
        "mean_sample_ser": round(float(np.mean(sample_sers)) if sample_sers else 0.0, 6),
        "token_f1": round(float(np.mean(f1s)) if f1s else 0.0, 6),
        "token_precision": round(float(np.mean(precs)) if precs else 0.0, 6),
        "token_recall": round(float(np.mean(recs)) if recs else 0.0, 6),
        "sys_count_exact": round(sys_exact_hits / max(1, n_samples), 6),
        "tokens_per_sec": round(total_gen_steps / elapsed, 2),
        "mean_compression_x": round(float(np.mean(compressions)) if compressions else 0.0, 3),
        "ink_recall": round(float(np.mean(ink_recalls)) if ink_recalls else 0.0, 4),
        "total_edits": total_edits,
        "total_ref_tokens": total_ref_toks,
        "total_pred_tokens": total_pred_toks,
    }


# ---------------------------------------------------------------------------
# 6. Full Training Loop + Archival HW Stratification & Val Split
# ---------------------------------------------------------------------------

STRATIFIED_FULLPAGE_WEIGHTS_V2: Dict[str, float] = {
    "legacy_printed": 0.30,
    "multi_renderer_printed": 0.26,
    "rare_printed": 0.06,
    "synth_hw": 0.22,
    "real_hw_stitched": 0.06,
    "real_hw_archival": 0.10,
}

STRATIFIED_FULLPAGE_WEIGHTS_V3: Dict[str, float] = {
    "legacy_printed": 0.22,
    "multi_renderer_printed": 0.22,
    "rare_printed": 0.06,
    "synth_hw": 0.195,
    "real_hw_archival": 0.120,
    "real_hw_pseudo": 0.120,
    "real_hw_stitched": 0.060,
    "neg_control": 0.005,
}

# Promoted Iter 15 i15-09 arm1_hw_heavy_30_70 (30% Printed / 69.5% HW / 0.5% Neg):
STRATIFIED_FULLPAGE_WEIGHTS_V4_HW70: Dict[str, float] = {
    "legacy_printed": 0.132,
    "multi_renderer_printed": 0.132,
    "rare_printed": 0.036,
    "synth_hw": 0.250,
    "real_hw_archival": 0.180,
    "real_hw_pseudo": 0.200,
    "real_hw_stitched": 0.065,
    "neg_control": 0.005,
}

# Iter 16a 24k-step warm-start (384k presentations), post-audit 100%-clean real-HW data
# (22.0% clean Real HW + 38.0% Synth HW = 60.0% HW / 39.5% Printed / 0.5% Neg; real_hw_pseudo purged):
STRATIFIED_FULLPAGE_WEIGHTS_V5_ITER16_24K: Dict[str, float] = {
    "real_hw_archival": 0.080,
    "real_hw_pseudo": 0.000,
    "real_hw_stitched": 0.140,
    "synth_hw": 0.380,
    "legacy_printed": 0.180,
    "multi_renderer_printed": 0.175,
    "rare_printed": 0.040,
    "neg_control": 0.005,
}

# Iter 16b 24k-step warm-start (+4,599 hw-score-sim v0.9/v0.91 compact-scale/SQ/archival + 12 real-HW archival):
# (23.0% clean Real HW + 42.0% Synth HW = 65.0% HW / 34.5% Printed / 0.5% Neg; real_hw_pseudo purged):
STRATIFIED_FULLPAGE_WEIGHTS_V5_ITER16B_24K: Dict[str, float] = {
    "real_hw_archival": 0.090,
    "real_hw_pseudo": 0.000,
    "real_hw_stitched": 0.140,
    "synth_hw": 0.420,
    "legacy_printed": 0.155,
    "multi_renderer_printed": 0.155,
    "rare_printed": 0.035,
    "neg_control": 0.005,
}

# Iter 18 HW-dominant (85% HW / 14.5% Printed / 0.5% Neg; real_hw_pseudo purged):
# 30.0% clean Real HW (14% archival + 16% stitched) + 55.0% Synth HW (incl. EXP-D2/D3) = 85.0% HW;
# 15.0% Printed+NC anchor to hold PR >= 0.94 while driving HW toward >= 0.85.
STRATIFIED_FULLPAGE_WEIGHTS_V6_HW85: Dict[str, float] = {
    "real_hw_archival": 0.140,
    "real_hw_pseudo": 0.000,
    "real_hw_stitched": 0.160,
    "synth_hw": 0.550,
    "legacy_printed": 0.060,
    "multi_renderer_printed": 0.060,
    "rare_printed": 0.025,
    "neg_control": 0.005,
}

# Iter 19 bekern-full HW-dominant anti-drift (83.5% HW / 14.5% Printed / 2.0% Neg; legacy_printed folded into multi_renderer_printed):
# 36.0% Real HW (14.0% archival + 16.0% stitched + 6.0% real_hw_pseudo) + 47.5% Synth HW = 83.5% HW;
# 14.5% Printed (12.0% multi_renderer_printed + 2.5% rare_printed -> 17.2% rare share, zero weight collapse when legacy_printed is empty);
# 2.0% neg_control (4x stronger NC anchor vs 0.5% to prevent >4k blank-staff hallucination).
STRATIFIED_FULLPAGE_WEIGHTS_V7_HW85_FULL: Dict[str, float] = {
    "real_hw_archival": 0.140,
    "real_hw_pseudo": 0.060,
    "real_hw_stitched": 0.160,
    "synth_hw": 0.475,
    "legacy_printed": 0.000,
    "multi_renderer_printed": 0.120,
    "rare_printed": 0.025,
    "neg_control": 0.020,
}

# Iter 20+: 100% pure bekern-full self-contained tar shards (generic sXX/pXXXXX.png paths
# where domain="printed" classifies into legacy_printed). Guarantees printed rows are
# actively sampled (~25-30% printed, ~65-70% HW, ~3% neg_control) alongside real-HW & synth-HW.
STRATIFIED_FULLPAGE_WEIGHTS_V8_ITER20_PURE: Dict[str, float] = {
    "real_hw_archival": 0.100,
    "real_hw_pseudo": 0.100,
    "real_hw_stitched": 0.050,
    "synth_hw": 0.450,
    "legacy_printed": 0.220,
    "multi_renderer_printed": 0.040,
    "rare_printed": 0.010,
    "neg_control": 0.030,
}

# Iter 23: 6-bucket staff-stratified mix (sum == 1.000, zero dead buckets on Colab tar shards).
# Splits synth_hw into 3+-staff ensembles (37%) vs 1-2-staff solo/piano (16%), folds all printed
# into legacy_printed (26%) and stitched HW into real_hw_archival (4.5%), and boosts neg_control (6%).
STRATIFIED_FULLPAGE_WEIGHTS_V9_ITER23: Dict[str, float] = {
    "real_hw_archival": 0.045,
    "real_hw_pseudo": 0.105,
    "synth_hw_3plus": 0.370,
    "synth_hw_1_2": 0.160,
    "legacy_printed": 0.260,
    "neg_control": 0.060,
}

# Iter 24 (Learn23-4k6k-06 + 02): 8-bucket staff/orchestral/printed-tail mix (sum == 1.000, zero dead buckets on Colab).
# Learn24-03 note: keep V10_ITER24 unchanged for iter24 parity; target orchestral_8plus in [0.04, 0.05] for iter25
# once n_staves >= 8 and bars_per_sys >= 3 filtering is applied in build_iter24_orchestral_boost.py.
STRATIFIED_FULLPAGE_WEIGHTS_V10_ITER24: Dict[str, float] = {
    "real_hw_archival": 0.045,
    "real_hw_pseudo": 0.065,
    "synth_hw_3plus": 0.290,
    "synth_hw_1_2": 0.180,
    "orchestral_8plus": 0.080,
    "printed_tails": 0.030,
    "legacy_printed": 0.240,
    "neg_control": 0.070,
}

# Iter 26 preset (Learn25 + expanded real_hw_gold/pseudo + pre_engraved + FontWave-7k + EXP-D14..D16):
# +2pp real_hw_archival (6.5%), +3pp real_hw_pseudo (9.5%), orchestral_8plus tightened to 5.0% (Learn24-03 target),
# keeping 29% synth_hw_3plus, 24% legacy_printed (62x115 fonts), and 7% neg_control (24/24 NC lock).
STRATIFIED_FULLPAGE_WEIGHTS_V11_ITER26: Dict[str, float] = {
    "real_hw_archival": 0.065,
    "real_hw_pseudo": 0.095,
    "synth_hw_3plus": 0.290,
    "synth_hw_1_2": 0.160,
    "orchestral_8plus": 0.050,
    "printed_tails": 0.030,
    "legacy_printed": 0.240,
    "neg_control": 0.070,
}

# Iter 28 preset (100% exact-GT SFT: zero real_hw_pseudo; dedicated pre_engraved with HW-like
# ~7x augmented sampling + dedicated non_musescore_engraved bucket to crush delta_engraver=+33.06):
STRATIFIED_FULLPAGE_WEIGHTS_V12_ITER28: Dict[str, float] = {
    "real_hw_archival": 0.080,
    "pre_engraved": 0.050,
    "non_musescore_engraved": 0.130,
    "legacy_printed": 0.170,
    "orchestral_8plus": 0.050,
    "synth_hw_3plus": 0.290,
    "synth_hw_1_2": 0.160,
    "neg_control": 0.070,
}

# Iter 29 preset (10-bucket mix, sum == 1.000): revives printed_tails_perc_tab (3%) via metadata
# & bekern clef-perc/clef-TAB header routing (immune to Colab path rewriting), keeps orchestral_8plus
# strictly printed-only, restores 3% real_hw_pseudo, and balances 21% legacy_printed / 11% non_musescore_engraved.
STRATIFIED_FULLPAGE_WEIGHTS_V13_ITER29: Dict[str, float] = {
    "legacy_printed": 0.210,
    "non_musescore_engraved": 0.110,
    "orchestral_8plus": 0.050,
    "printed_tails_perc_tab": 0.030,
    "pre_engraved": 0.040,
    "real_hw_archival": 0.070,
    "real_hw_pseudo": 0.030,
    "synth_hw_3plus": 0.260,
    "synth_hw_1_2": 0.130,
    "neg_control": 0.070,
}

# Iter 30 preset (11-bucket micro-epoch cyclic deck, sum == 1.000): splits synth_hw_8plus (6%)
# out of synth_hw_3plus, cuts easy/NC share from 42.3% -> 29.0% (neg_control 3% <= VARIANCE.md
# §1.1 [P0] 4% cap, synth_hw_1_2 8%, legacy_printed 18%), boosts & unclips real_hw_archival (9%),
# and defaults to a 4,096-draw micro-epoch cyclic deck (0 unseen rows, max-min <= 1 per bucket).
DEFAULT_MICRO_EPOCH_SIZE_V14: int = 4096
STRATIFIED_FULLPAGE_WEIGHTS_V14_ITER30: Dict[str, float] = {
    "legacy_printed": 0.180,
    "non_musescore_engraved": 0.130,
    "orchestral_8plus": 0.060,
    "printed_tails_perc_tab": 0.040,
    "pre_engraved": 0.050,
    "real_hw_archival": 0.090,
    "real_hw_pseudo": 0.040,
    "synth_hw_8plus": 0.060,
    "synth_hw_3plus": 0.240,
    "synth_hw_1_2": 0.080,
    "neg_control": 0.030,
}

# Iter 38 preset (12-bucket micro-epoch cyclic deck, sum == 1.000): splits real_hw_archival
# into staff-stratified real_hw_3plus (6%, protected multi-staff real HW) and real_hw_1_2 (4%,
# 1-2 staff folk/lead sheets) so 1-staff archival tunes never drown out multi-staff real HW
# in decoder gradients, while preserving v14_iter30 100% untouched.
STRATIFIED_FULLPAGE_WEIGHTS_V15_ITER38: Dict[str, float] = {
    "legacy_printed": 0.180,
    "non_musescore_engraved": 0.130,
    "orchestral_8plus": 0.060,
    "printed_tails_perc_tab": 0.040,
    "pre_engraved": 0.050,
    "real_hw_3plus": 0.060,
    "real_hw_1_2": 0.040,
    "real_hw_pseudo": 0.040,
    "synth_hw_8plus": 0.060,
    "synth_hw_3plus": 0.240,
    "synth_hw_1_2": 0.070,
    "neg_control": 0.030,
}

_NON_MUSESCORE_ENGRAVED_MARKERS: Tuple[str, ...] = (
    "verovio",
    "lilypond",
    "mutopia",
    "dorico",
    "sibelius",
    "finale",
    "osmd",
)


def _has_non_musescore_engraver_meta(rec: Dict[str, Any]) -> bool:
    """Return True if a manifest row's metadata indicates a non-MuseScore engraver
    even after Colab delta-shard path rewriting (e.g. /content/data/iter28_delta/pages/s00/...).
    """
    eng = str(rec.get("engraver") or "").strip().lower()
    if eng and eng not in ("musescore", "musescore4", "unknown"):
        return True
    meta_blob = " ".join(
        str(rec.get(k) or "").strip().lower()
        for k in ("iter28_source", "source", "source_id", "engraver")
    )
    return any(tok in meta_blob for tok in _NON_MUSESCORE_ENGRAVED_MARKERS)


def _has_printed_tails_meta(rec: Dict[str, Any]) -> bool:
    """Return True if a manifest row's metadata indicates a printed_tails / perc / TAB / cutaway row
    even after Colab delta-shard path rewriting.
    """
    meta_blob = " ".join(
        str(rec.get(k) or "").strip().lower()
        for k in ("iter27_source", "iter28_source", "iter29_source", "source", "source_id", "domain", "clefs", "clef")
    )
    return (
        "printed_tails" in meta_blob
        or "clef-perc" in meta_blob
        or "clef-tab" in meta_blob
        or "cutaway" in meta_blob
    )

_STITCHED_HW_MARKERS: Tuple[str, ...] = (
    "1s2s",
    "stitched",
    "concat",
    "synth_page",
    "composed",
)

_PSEUDO_HW_MARKERS: Tuple[str, ...] = (
    "real_hw_pseudo",
    "pseudo_hw",
    "rism_pseudo",
    "pseudolabel",
    "pseudo-label",
)

_NEG_CONTROL_MARKERS: Tuple[str, ...] = (
    "neg_control",
    "neg-control",
    "negative_control",
)


def _is_neg_control_row(img_path: Any, domain: str = "") -> bool:
    dom = str(domain or "").strip().lower()
    p_str = str(img_path).replace("\\", "/").lower()
    return dom in _NEG_CONTROL_MARKERS or any(tok in p_str or tok in dom for tok in _NEG_CONTROL_MARKERS)


def _is_pseudo_hw_row(img_path: Any, domain: str = "") -> bool:
    dom = str(domain or "").strip().lower()
    p_str = str(img_path).replace("\\", "/").lower()
    return dom in _PSEUDO_HW_MARKERS or any(tok in p_str or tok in dom for tok in _PSEUDO_HW_MARKERS)


_BEKERN_HEADER_STAFF_COUNT_CACHE: Dict[str, int] = {}
_BEKERN_HEADER_INFO_CACHE: Dict[str, Tuple[int, bool]] = {}


def _bekern_header_info(beks: Any) -> Tuple[int, bool]:
    """Fast header-only inspection of ``beks[0]``: returns ``(staff_count, has_perc_or_tab)``."""
    if not beks:
        return 0, False
    first = beks[0] if isinstance(beks, (list, tuple)) else beks
    cache_key: Optional[str] = None
    head = ""
    if isinstance(first, Path):
        cache_key = str(first)
        cached = _BEKERN_HEADER_INFO_CACHE.get(cache_key)
        if cached is not None:
            return cached
        try:
            with first.open("rb") as fh:
                head = fh.read(2048).decode("utf-8", errors="replace")
        except Exception:
            return 0, False
    elif isinstance(first, str):
        s = first.strip()
        if not s:
            return 0, False
        cached = _BEKERN_HEADER_INFO_CACHE.get(s)
        if cached is not None:
            return cached
        if os.path.isfile(s):
            cache_key = s
            try:
                with open(s, "rb") as fh:
                    head = fh.read(2048).decode("utf-8", errors="replace")
            except Exception:
                return 0, False
        else:
            head = s[:2048]
    else:
        return 0, False

    toks = head.split()
    n_sd = 0
    n_clef = 0
    has_perc_tab = False
    in_header = True
    for tok in toks:
        if in_header and (
            tok == "<sys>"
            or tok == "<staff>"
            or tok.startswith("=")
            or tok in ("bar", "barline")
            or tok.startswith("bar-")
        ):
            if has_perc_tab:
                break
            in_header = False
            continue
        tok_lo = tok.lower()
        if in_header:
            if tok == "<staff-def>":
                n_sd += 1
            elif tok_lo.startswith("clef-"):
                n_clef += 1
                if (
                    tok_lo.startswith("clef-p-")
                    or tok_lo.startswith("clef-t-")
                    or tok_lo.startswith("clef-perc")
                    or tok_lo.startswith("clef-tab")
                ):
                    has_perc_tab = True
            elif tok_lo.startswith("fret-"):
                has_perc_tab = True
        else:
            if tok_lo.startswith("fret-"):
                has_perc_tab = True
                break
    res = (n_sd if n_sd > 0 else n_clef, has_perc_tab)
    if cache_key is not None:
        if len(_BEKERN_HEADER_INFO_CACHE) >= 131072:
            _BEKERN_HEADER_INFO_CACHE.clear()
        _BEKERN_HEADER_INFO_CACHE[cache_key] = res
    return res


def _bekern_header_staff_count(beks: Any) -> int:
    """Fast header-only staff count from ``beks[0]`` (counts ``<staff-def>`` or ``clef-*`` before first bar/sys)."""
    return _bekern_header_info(beks)[0]


def classify_fullpage_bucket_v2(
    img_path: Any,
    domain: str = "",
    split_archival_hw: bool = False,
    support_v3_buckets: bool = False,
    split_synth_hw_staves: bool = False,
    fold_printed_to_legacy: bool = False,
    fold_stitched_to_archival: bool = False,
    beks: Any = None,
    split_iter24_buckets: bool = False,
    split_iter28_buckets: bool = False,
    split_iter29_buckets: bool = False,
    split_iter30_buckets: bool = False,
    split_real_hw_staves: bool = False,
    engraver: str = "",
    tier: str = "",
    n_staves: int = 0,
) -> str:
    """Classify a full-page sample, optionally splitting archival/stitched/pseudo HW, real_hw staff tiers (1-2 vs 3+), synth_hw staff tiers (incl. synth_hw_8plus), pre_engraved, non_musescore_engraved, orchestral/printed_tails & neg_control."""
    dom = str(domain or "").strip().lower()
    p_str = str(img_path).replace("\\", "/").lower()
    eng = str(engraver or "").strip().lower()
    tier_lo = str(tier or "").strip().lower()
    if support_v3_buckets:
        if _is_neg_control_row(img_path, domain):
            return "neg_control"
        if _is_pseudo_hw_row(img_path, domain):
            return "real_hw_pseudo"
    if split_iter28_buckets:
        if dom == "pre_engraved" and (eng == "lilypond" or "lilypond" in eng or "lilypond" in p_str):
            return "non_musescore_engraved"
        if dom == "pre_engraved" or "pre_engraved" in p_str or "nifc_engraved" in p_str:
            return "pre_engraved"
    base = classify_fullpage_bucket(img_path, domain)
    _hdr_info_cache: Optional[Tuple[int, bool]] = None

    def _get_hdr_info() -> Tuple[int, bool]:
        nonlocal _hdr_info_cache
        if _hdr_info_cache is None:
            _hdr_info_cache = _bekern_header_info(beks)
        return _hdr_info_cache

    def _get_hdr_staves() -> int:
        return _get_hdr_info()[0]

    def _get_hdr_perc_tab() -> bool:
        return _get_hdr_info()[1]

    if split_iter24_buckets and base not in ("real_hw", "synth_hw"):
        if split_iter29_buckets and (
            dom in ("printed_tails", "printed_tails_perc_tab")
            or "iter24_printed_tails" in p_str
            or "printed_tails" in p_str
            or "cutaway" in p_str
        ):
            return "printed_tails_perc_tab"
        if (
            dom == "orchestral_8plus"
            or "iter24_orchestral_boost" in p_str
            or "orchestral_8plus" in p_str
            or _get_hdr_staves() >= 8
        ):
            return "orchestral_8plus"
        if split_iter29_buckets:
            if _get_hdr_perc_tab():
                return "printed_tails_perc_tab"
        elif (
            not split_iter28_buckets
            and (
                dom == "printed_tails"
                or "iter24_printed_tails" in p_str
                or "printed_tails" in p_str
            )
        ):
            return "printed_tails"
    if split_synth_hw_staves:
        if split_iter30_buckets and base == "synth_hw" and (
            dom == "synth_hw_8plus"
            or "synth_hw_8plus" in p_str
            or "t6_large_band_orch" in p_str
            or tier_lo == "t6_large_band_orch"
            or _get_hdr_staves() >= 8
        ):
            return "synth_hw_8plus"
        if dom == "synth_hw_3plus" or "synth_hw_3plus" in p_str:
            return "synth_hw_3plus"
        if dom == "synth_hw_1_2" or "synth_hw_1_2" in p_str:
            return "synth_hw_1_2"
    if split_real_hw_staves:
        if dom == "real_hw_3plus" or "real_hw_3plus" in p_str:
            return "real_hw_3plus"
        if dom == "real_hw_1_2" or "real_hw_1_2" in p_str:
            return "real_hw_1_2"
    if split_archival_hw and base == "real_hw":
        if not fold_stitched_to_archival and any(tok in p_str or tok in dom for tok in _STITCHED_HW_MARKERS):
            return "real_hw_stitched"
        if split_real_hw_staves:
            _eff_rhw_staves = int(n_staves or 0)
            if _eff_rhw_staves <= 0:
                _eff_rhw_staves = _get_hdr_staves()
            if (
                "3plus" in dom
                or "3plus" in p_str
                or tier_lo in ("t4", "t5", "t6")
                or tier_lo.startswith(("t4_", "t5_", "t6_"))
                or _eff_rhw_staves >= 3
            ):
                return "real_hw_3plus"
            return "real_hw_1_2"
        return "real_hw_archival"
    if split_synth_hw_staves and base == "synth_hw":
        if split_iter30_buckets and (
            "8plus" in p_str
            or "8plus" in dom
            or "t6_large_band_orch" in p_str
            or tier_lo == "t6_large_band_orch"
            or _get_hdr_staves() >= 8
        ):
            return "synth_hw_8plus"
        if "3plus" in p_str or "3plus" in dom or _get_hdr_staves() >= 3:
            return "synth_hw_3plus"
        return "synth_hw_1_2"
    if split_iter28_buckets and base not in ("real_hw", "synth_hw"):
        if (
            dom == "non_musescore_engraved"
            or (eng and eng not in ("musescore", "musescore4", "unknown"))
            or any(tok in p_str for tok in _NON_MUSESCORE_ENGRAVED_MARKERS)
        ):
            return "non_musescore_engraved"
    if fold_printed_to_legacy and base in ("multi_renderer_printed", "rare_printed"):
        return "legacy_printed"
    return base


def parse_max_run_epochs_per_bucket(spec: Any) -> Dict[str, float]:
    """Parse ``--max-run-epochs-per-bucket`` spec into ``{bucket_name: max_epochs}``.

    Accepts ``""`` / ``"0"`` / ``"0.0"`` (disabled -> ``{}``), a single positive float
    (``"4.0"`` -> ``{"default": 4.0}``), or comma-separated ``bucket:cap`` pairs
    (e.g. ``"real_hw_archival:6.0,real_hw_pseudo:2.0,default:4.0"``).
    """
    if spec is None:
        return {}
    if isinstance(spec, dict):
        return {str(k).strip().lower(): float(v) for k, v in spec.items() if float(v) > 0.0}
    raw = str(spec).strip()
    if not raw or raw in ("0", "0.0", "none", "off", "false"):
        return {}
    if ":" not in raw and "," not in raw:
        val = float(raw)
        return {"default": val} if val > 0.0 else {}
    out: Dict[str, float] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            val = float(item)
            if val > 0.0:
                out["default"] = val
            continue
        k_str, v_str = item.split(":", 1)
        k_norm = k_str.strip().lower()
        v_f = float(v_str.strip())
        if k_norm and v_f > 0.0:
            out[k_norm] = v_f
    return out


class ArchivalStratifiedFullPageSampler(StratifiedFullPageSampler):
    """Stratified full-page sampler supporting v2..v15_iter38 presets."""

    def __init__(
        self,
        pairs: Sequence[Tuple[Any, ...]],
        weights: Optional[Dict[str, float]] = None,
        epoch_size: Optional[int] = None,
        preset: str = "v2",
        max_image_repeats: int = 0,
        repeat_cap_exempt_buckets: Optional[Sequence[str]] = None,
        max_run_epochs_per_bucket: Optional[Any] = None,
        planned_total_samples: int = 0,
        work_freq_alpha: float = 0.5,
    ) -> None:
        self.num_samples = len(pairs)
        preset_norm = str(preset or "v2").strip().lower()
        if epoch_size is not None:
            self.raw_epoch_size = int(epoch_size)
        elif preset_norm in ("v14_iter30", "v15_iter38") and self.num_samples > DEFAULT_MICRO_EPOCH_SIZE_V14:
            self.raw_epoch_size = DEFAULT_MICRO_EPOCH_SIZE_V14
        else:
            self.raw_epoch_size = self.num_samples
        self.max_image_repeats = max(0, int(max_image_repeats))
        if repeat_cap_exempt_buckets is not None:
            self.repeat_cap_exempt_buckets = frozenset(repeat_cap_exempt_buckets)
        else:
            self.repeat_cap_exempt_buckets = frozenset()
        self.max_run_epochs_per_bucket: Dict[str, float] = parse_max_run_epochs_per_bucket(
            max_run_epochs_per_bucket
        )
        self.planned_total_samples: int = max(0, int(planned_total_samples))
        self.work_freq_alpha: float = max(0.0, float(work_freq_alpha))
        self.run_epoch_capped_buckets: Dict[str, Tuple[float, float]] = {}
        self._bucket_decks: Dict[str, List[int]] = {}
        self._bucket_cursors: Dict[str, int] = {}
        if weights is not None:
            raw_weights = dict(weights)
        elif preset_norm == "v15_iter38":
            raw_weights = dict(STRATIFIED_FULLPAGE_WEIGHTS_V15_ITER38)
        elif preset_norm == "v14_iter30":
            raw_weights = dict(STRATIFIED_FULLPAGE_WEIGHTS_V14_ITER30)
        elif preset_norm == "v13_iter29":
            raw_weights = dict(STRATIFIED_FULLPAGE_WEIGHTS_V13_ITER29)
        elif preset_norm == "v12_iter28":
            raw_weights = dict(STRATIFIED_FULLPAGE_WEIGHTS_V12_ITER28)
        elif preset_norm == "v11_iter26":
            raw_weights = dict(STRATIFIED_FULLPAGE_WEIGHTS_V11_ITER26)
        elif preset_norm == "v10_iter24":
            raw_weights = dict(STRATIFIED_FULLPAGE_WEIGHTS_V10_ITER24)
        elif preset_norm == "v9_iter23":
            raw_weights = dict(STRATIFIED_FULLPAGE_WEIGHTS_V9_ITER23)
        elif preset_norm == "v8_iter20_pure":
            raw_weights = dict(STRATIFIED_FULLPAGE_WEIGHTS_V8_ITER20_PURE)
        elif preset_norm == "v7_hw85_full":
            raw_weights = dict(STRATIFIED_FULLPAGE_WEIGHTS_V7_HW85_FULL)
        elif preset_norm == "v6_hw85":
            raw_weights = dict(STRATIFIED_FULLPAGE_WEIGHTS_V6_HW85)
        elif preset_norm == "v5_iter16b_24k":
            raw_weights = dict(STRATIFIED_FULLPAGE_WEIGHTS_V5_ITER16B_24K)
        elif preset_norm == "v5_iter16_24k":
            raw_weights = dict(STRATIFIED_FULLPAGE_WEIGHTS_V5_ITER16_24K)
        elif preset_norm == "v4_hw70":
            raw_weights = dict(STRATIFIED_FULLPAGE_WEIGHTS_V4_HW70)
        elif preset_norm == "v3":
            raw_weights = dict(STRATIFIED_FULLPAGE_WEIGHTS_V3)
        else:
            raw_weights = dict(STRATIFIED_FULLPAGE_WEIGHTS_V2)
        support_v3 = (
            preset_norm in (
                "v3", "v4_hw70", "v5_iter16_24k", "v5_iter16b_24k",
                "v6_hw85", "v7_hw85_full", "v8_iter20_pure", "v9_iter23",
                "v10_iter24", "v11_iter26", "v12_iter28", "v13_iter29", "v14_iter30", "v15_iter38",
            )
            or "real_hw_pseudo" in raw_weights
            or "neg_control" in raw_weights
        )
        split_synth_staves = (
            preset_norm in ("v9_iter23", "v10_iter24", "v11_iter26", "v12_iter28", "v13_iter29", "v14_iter30", "v15_iter38")
            or "synth_hw_8plus" in raw_weights
            or "synth_hw_3plus" in raw_weights
            or "synth_hw_1_2" in raw_weights
        )
        split_iter24 = (
            preset_norm in ("v10_iter24", "v11_iter26", "v12_iter28", "v13_iter29", "v14_iter30", "v15_iter38")
            or "orchestral_8plus" in raw_weights
            or "printed_tails" in raw_weights
            or "printed_tails_perc_tab" in raw_weights
        )
        split_iter28 = (
            preset_norm in ("v12_iter28", "v13_iter29", "v14_iter30", "v15_iter38")
            or "pre_engraved" in raw_weights
            or "non_musescore_engraved" in raw_weights
        )
        split_iter29 = (
            preset_norm in ("v13_iter29", "v14_iter30", "v15_iter38")
            or "printed_tails_perc_tab" in raw_weights
        )
        split_iter30 = (
            preset_norm in ("v14_iter30", "v15_iter38")
            or "synth_hw_8plus" in raw_weights
        )
        split_real_hw_staves = (
            preset_norm == "v15_iter38"
            or "real_hw_3plus" in raw_weights
            or "real_hw_1_2" in raw_weights
        )
        fold_printed = split_synth_staves and (
            "multi_renderer_printed" not in raw_weights and "rare_printed" not in raw_weights
        )
        fold_stitched = split_synth_staves and ("real_hw_stitched" not in raw_weights)
        self.preset = preset_norm
        self.split_iter30_buckets = bool(split_iter30)
        self.split_real_hw_staves = bool(split_real_hw_staves)
        self.raw_weights: Dict[str, float] = dict(raw_weights)
        self.buckets: Dict[str, List[int]] = {k: [] for k in raw_weights}
        self._row_work_keys: List[str] = []
        work_counts: Dict[str, int] = {}
        for idx, entry in enumerate(pairs):
            if isinstance(entry, dict):
                img_p = entry.get("image", "")
                dom = str(entry.get("domain") or "")
                beks = entry.get("bekerns")
                eng = str(entry.get("engraver") or "")
                tier = str(entry.get("tier") or "")
                n_st = 0
                for _sk in ("n_staves", "staves_per_system", "staves"):
                    if entry.get(_sk) is not None:
                        try:
                            n_st = int(entry.get(_sk))
                            break
                        except Exception:
                            pass
                if not eng and _has_non_musescore_engraver_meta(entry):
                    eng = str(entry.get("iter28_source") or entry.get("source") or "non_musescore")
                if dom.strip().lower() in ("", "printed", "legacy_printed", "multi_renderer_printed", "rare_printed", "non_musescore_engraved"):
                    if _has_printed_tails_meta(entry):
                        dom = "printed_tails"
            else:
                img_p, dom, beks, eng, tier, n_st, _ = _fullpage_entry_fields(entry)
            bname = classify_fullpage_bucket_v2(
                img_p,
                dom,
                split_archival_hw=True,
                support_v3_buckets=support_v3,
                split_synth_hw_staves=split_synth_staves,
                fold_printed_to_legacy=fold_printed,
                fold_stitched_to_archival=fold_stitched,
                beks=beks,
                split_iter24_buckets=split_iter24,
                split_iter28_buckets=split_iter28,
                split_iter29_buckets=split_iter29,
                split_iter30_buckets=split_iter30,
                split_real_hw_staves=split_real_hw_staves,
                engraver=eng,
                tier=tier,
                n_staves=n_st,
            )
            self.buckets.setdefault(bname, []).append(idx)
            wkey = _extract_work_key(entry)
            self._row_work_keys.append(wkey)
            work_counts[wkey] = work_counts.get(wkey, 0) + 1
        if self.work_freq_alpha > 0.0:
            self._row_weights: List[float] = [
                float(work_counts[wkey]) ** (-self.work_freq_alpha)
                for wkey in self._row_work_keys
            ]
        else:
            self._row_weights = [1.0] * len(pairs)
        active = {
            k: raw_weights.get(k, 0.0)
            for k, idxs in self.buckets.items()
            if idxs and raw_weights.get(k, 0.0) > 0.0
        }
        w_sum = sum(active.values())
        if w_sum <= 0.0:
            non_empty = [k for k, idxs in self.buckets.items() if idxs]
            self.active_weights: Dict[str, float] = {k: 1.0 / max(1, len(non_empty)) for k in non_empty}
        else:
            self.active_weights = {k: v / w_sum for k, v in active.items()}
        if self.max_run_epochs_per_bucket and self.planned_total_samples > 0 and self.active_weights:
            self._apply_run_epoch_caps()
        self._finalize_epoch_size()

    def _apply_run_epoch_caps(self) -> None:
        """Water-fill cap bucket weights so no bucket exceeds its run-level epoch budget."""
        total_draws = float(self.planned_total_samples)
        if total_draws <= 0.0:
            return
        caps: Dict[str, float] = {}
        for k in self.active_weights:
            ep_cap = self.max_run_epochs_per_bucket.get(
                k, self.max_run_epochs_per_bucket.get("default", 0.0)
            )
            if ep_cap > 0.0:
                n_pool = len(self.buckets.get(k, ()))
                if n_pool > 0:
                    caps[k] = min(1.0, (float(ep_cap) * float(n_pool)) / total_draws)
        if not caps:
            return
        orig_w = dict(self.active_weights)
        cur_w = dict(self.active_weights)
        locked: set[str] = set()
        for _ in range(len(cur_w) + 2):
            excess = 0.0
            newly_locked = False
            for k, w in list(cur_w.items()):
                if k in locked:
                    continue
                c = caps.get(k)
                if c is not None and w > c + 1e-12:
                    excess += w - c
                    cur_w[k] = c
                    locked.add(k)
                    newly_locked = True
            if not newly_locked or excess <= 1e-12:
                break
            free_keys = [k for k in cur_w if k not in locked]
            free_sum = sum(cur_w[k] for k in free_keys)
            if free_sum <= 1e-12:
                break
            for k in free_keys:
                cur_w[k] += excess * (cur_w[k] / free_sum)
        tot = sum(cur_w.values())
        if tot > 0.0 and abs(tot - 1.0) > 1e-9:
            cur_w = {k: v / tot for k, v in cur_w.items()}
        for k, new_v in cur_w.items():
            if new_v < orig_w[k] - 1e-9:
                self.run_epoch_capped_buckets[k] = (orig_w[k], new_v)
        self.active_weights = cur_w


def _fullpage_entry_fields(entry: Any) -> Tuple[Any, str, Any, str, str, int, Optional[Dict[str, Any]]]:
    """Extract ``(img_p, domain, beks, engraver, tier, n_staves, meta)`` from a dict or tuple entry."""
    if isinstance(entry, dict):
        img_p = entry.get("image", "")
        dom = str(entry.get("domain") or "")
        beks = entry.get("bekerns")
        eng = str(entry.get("engraver") or "")
        tier = str(entry.get("tier") or "")
        n_st = 0
        for _sk in ("n_staves", "staves_per_system", "staves", "n_parts"):
            if entry.get(_sk) is not None:
                try:
                    n_st = int(entry.get(_sk))
                    break
                except (TypeError, ValueError):
                    pass
        return img_p, dom, beks, eng, tier, n_st, entry
    img_p = entry[0] if len(entry) > 0 else ""
    beks = entry[1] if len(entry) > 1 else None
    dom = str(entry[2]) if len(entry) > 2 else ""
    meta = entry[5] if (len(entry) > 5 and isinstance(entry[5], dict)) else None
    eng = str(meta.get("engraver") or "") if meta is not None else ""
    tier = str(meta.get("tier") or "") if meta is not None else ""
    n_st = 0
    if meta is not None:
        for _sk in ("n_staves", "staves_per_system", "staves", "n_parts"):
            if meta.get(_sk) is not None:
                try:
                    n_st = int(meta.get(_sk))
                    break
                except (TypeError, ValueError):
                    pass
    return img_p, dom, beks, eng, tier, n_st, meta


def _fullpage_work_group_key(entry: Any) -> str:
    """Group full-page rows strictly by ``work_id``, falling back to ``piece_key(stem)`` when absent."""
    img_p, _, _, _, _, _, meta = _fullpage_entry_fields(entry)
    if meta is not None:
        wid = str(meta.get("work_id") or "").strip()
        if wid:
            return f"work_id:{wid}"
    stem = img_p.stem if isinstance(img_p, Path) else Path(str(img_p)).stem
    return data.piece_key(stem)


def _is_fullpage_strip_entry(entry: Any) -> bool:
    """Return True if a full-page entry is a single-system strip or has height < 400px."""
    img_p, dom, _, _, _, _, meta = _fullpage_entry_fields(entry)
    dom_lo = str(dom or "").strip().lower()
    if dom_lo in ("strip", "single_system", "single_system_strip", "system_strip"):
        return True
    stem_lo = (img_p.stem if isinstance(img_p, Path) else Path(str(img_p)).stem).lower()
    if (
        stem_lo.endswith("_strip")
        or "_strip_" in stem_lo
        or "single_system" in stem_lo
        or "system_strip" in stem_lo
    ):
        return True
    h_px: Optional[int] = None
    if meta is not None:
        if bool(meta.get("is_strip", False)) or bool(meta.get("strip", False)):
            return True
        kind_s = str(meta.get("kind") or meta.get("capture") or "").strip().lower()
        if kind_s in ("strip", "single_system", "single_system_strip"):
            return True
        for _hk in ("height", "orig_h", "img_h"):
            if meta.get(_hk) is not None:
                try:
                    h_px = int(meta.get(_hk))
                    break
                except (TypeError, ValueError):
                    pass
    if h_px is None and img_p:
        try:
            p_obj = img_p if isinstance(img_p, Path) else Path(str(img_p))
            if p_obj.is_file():
                from PIL import Image  # lazy import

                with Image.open(p_obj) as _im:
                    h_px = int(_im.size[1])
        except Exception:
            h_px = None
    if h_px is not None and 0 < h_px < 400:
        return True
    return False


def split_fullpage_train_val_with_hw(
    fp_pairs: Sequence[Tuple[Any, ...]],
    val_count: int = 16,
    val_real_hw_count: int = 0,
    seed: int = 42,
) -> Tuple[List[Tuple[Any, ...]], List[Tuple[Any, ...]], List[Tuple[Any, ...]]]:
    """Split full-page pairs into ``(train, val, real_hw_val)`` grouped strictly by ``work_id``.

    Groups by ``work_id`` (falling back to ``piece_key(stem)`` only when ``work_id`` is absent)
    so sibling pages of the same work never leak across train and val. When ``val_real_hw_count > 0``,
    stratifies ``real_hw_val`` so at least 50% of selected ``real_hw`` val pages are full-page
    ``real_hw_3plus`` (>= 3 staves, height >= 400px, excluding single-system strips) and <= 50%
    are ``real_hw_1_2`` (falling back gracefully when no ``real_hw_3plus`` pages exist).
    """
    if not fp_pairs:
        return [], [], []
    if int(val_real_hw_count) <= 0:
        fp_tr, fp_va = split_train_val(
            fp_pairs,
            key_fn=_fullpage_work_group_key,
            val_count=val_count,
            seed=seed,
        )
        return fp_tr, fp_va, []

    real_hw_rows: List[Tuple[Any, ...]] = []
    other_rows: List[Tuple[Any, ...]] = []
    for entry in fp_pairs:
        img_p, dom, _, _, _, _, _ = _fullpage_entry_fields(entry)
        if (
            (not _is_pseudo_hw_row(img_p, dom))
            and (not _is_neg_control_row(img_p, dom))
            and classify_fullpage_bucket(img_p, dom) == "real_hw"
        ):
            real_hw_rows.append(entry)
        else:
            other_rows.append(entry)

    other_tr, other_va = split_train_val(
        other_rows,
        key_fn=_fullpage_work_group_key,
        val_count=val_count,
        seed=seed,
    ) if other_rows else ([], [])

    # Deduplicate real_hw_rows by resolved image path (mirrors split_train_val),
    # then group strictly by work_id (fallback piece_key) and stratify >=50% real_hw_3plus.
    dedup_hw: List[Any] = []
    seen_hw_paths: set[str] = set()
    for item in real_hw_rows:
        img_p, _, _, _, _, _, _ = _fullpage_entry_fields(item)
        if isinstance(img_p, Path):
            try:
                norm_p = str(img_p.resolve()).lower()
            except OSError:
                norm_p = str(img_p).lower()
            if norm_p in seen_hw_paths:
                continue
            seen_hw_paths.add(norm_p)
        dedup_hw.append(item)

    if len(dedup_hw) <= 1:
        hw_tr, hw_va = list(dedup_hw), []
    else:
        target_hw_val = min(int(val_real_hw_count), max(1, len(dedup_hw) // 5))
        hw_groups: Dict[str, List[Any]] = {}
        row_flags: Dict[int, Tuple[bool, bool]] = {}  # id(item) -> (is_3plus_fullpage, is_strip)
        for item in dedup_hw:
            wk = _fullpage_work_group_key(item)
            hw_groups.setdefault(wk, []).append(item)
            img_p, dom, beks, eng, tier, n_st, _ = _fullpage_entry_fields(item)
            is_strip = _is_fullpage_strip_entry(item)
            bname = classify_fullpage_bucket_v2(
                img_p,
                dom,
                split_archival_hw=True,
                support_v3_buckets=True,
                split_real_hw_staves=True,
                beks=beks,
                engraver=eng,
                tier=tier,
                n_staves=n_st,
            )
            is_3plus = (not is_strip) and (bname == "real_hw_3plus")
            row_flags[id(item)] = (is_3plus, is_strip)

        groups_3plus: List[str] = []
        groups_1_2: List[str] = []
        groups_strip_only: List[str] = []
        for wk in sorted(hw_groups.keys()):
            grp = hw_groups[wk]
            has_3plus = any(row_flags[id(it)][0] for it in grp)
            all_strip = all(row_flags[id(it)][1] for it in grp)
            if has_3plus:
                groups_3plus.append(wk)
            elif all_strip:
                groups_strip_only.append(wk)
            else:
                groups_1_2.append(wk)

        random.Random(seed + 17).shuffle(groups_3plus)
        random.Random(seed + 31).shuffle(groups_1_2)
        random.Random(seed + 47).shuffle(groups_strip_only)

        selected_wks: set[str] = set()
        hw_va_list: List[Any] = []
        va_3plus_count = 0
        va_1_2_count = 0
        min_3plus_target = math.ceil(0.5 * float(target_hw_val))
        n_hw_total = len(dedup_hw)

        def _grp_counts(grp_items: Sequence[Any]) -> Tuple[int, int]:
            c3 = sum(1 for it in grp_items if row_flags[id(it)][0])
            c12 = len(grp_items) - c3
            return c3, c12

        # 1. Pick real_hw_3plus work-groups until >= 50% of target_hw_val (leave >= 1 3plus work in train if >= 2).
        max_3plus_groups = max(0, len(groups_3plus) - 1) if len(groups_3plus) >= 2 else len(groups_3plus)
        picked_3plus_groups = 0
        for wk in groups_3plus:
            if va_3plus_count >= min_3plus_target or len(hw_va_list) >= target_hw_val:
                break
            if picked_3plus_groups >= max_3plus_groups:
                break
            grp = hw_groups[wk]
            if len(hw_va_list) + len(grp) > n_hw_total - 1:
                continue
            if hw_va_list and len(hw_va_list) + len(grp) > target_hw_val:
                continue
            selected_wks.add(wk)
            hw_va_list.extend(grp)
            c3, c12 = _grp_counts(grp)
            va_3plus_count += c3
            va_1_2_count += c12
            picked_3plus_groups += 1

        # 2. Pick real_hw_1_2 work-groups while keeping real_hw_1_2 <= 50% whenever 3plus is available.
        for wk in groups_1_2:
            if len(hw_va_list) >= target_hw_val:
                break
            grp = hw_groups[wk]
            if len(hw_va_list) + len(grp) > n_hw_total - 1:
                continue
            if hw_va_list and len(hw_va_list) + len(grp) > target_hw_val:
                continue
            c3, c12 = _grp_counts(grp)
            if va_3plus_count > 0 and (va_1_2_count + c12) > va_3plus_count:
                continue
            selected_wks.add(wk)
            hw_va_list.extend(grp)
            va_3plus_count += c3
            va_1_2_count += c12

        # 3. Top up with remaining real_hw_3plus work-groups if still under target_hw_val.
        for wk in groups_3plus:
            if len(hw_va_list) >= target_hw_val:
                break
            if wk in selected_wks or picked_3plus_groups >= max_3plus_groups:
                continue
            grp = hw_groups[wk]
            if len(hw_va_list) + len(grp) > n_hw_total - 1:
                continue
            if hw_va_list and len(hw_va_list) + len(grp) > target_hw_val:
                continue
            selected_wks.add(wk)
            hw_va_list.extend(grp)
            c3, c12 = _grp_counts(grp)
            va_3plus_count += c3
            va_1_2_count += c12
            picked_3plus_groups += 1

        # 4. Graceful fallback only when zero non-strip pages were selected (e.g., all strips or 1 group).
        if not hw_va_list:
            for pool in (groups_1_2, groups_3plus, groups_strip_only):
                for wk in pool:
                    if len(hw_va_list) >= target_hw_val:
                        break
                    if wk in selected_wks:
                        continue
                    grp = hw_groups[wk]
                    if len(hw_va_list) + len(grp) > n_hw_total - 1:
                        continue
                    selected_wks.add(wk)
                    hw_va_list.extend(grp)

        hw_va = hw_va_list
        hw_tr = [
            it
            for wk in sorted(hw_groups.keys())
            if wk not in selected_wks
            for it in hw_groups[wk]
        ]

    # Guard against any same-work_id overlap between other_rows and real_hw_rows.
    all_val_wks = {_fullpage_work_group_key(p) for p in other_va} | {
        _fullpage_work_group_key(p) for p in hw_va
    }
    if all_val_wks:
        f_other_tr = [p for p in other_tr if _fullpage_work_group_key(p) not in all_val_wks]
        f_hw_tr = [p for p in hw_tr if _fullpage_work_group_key(p) not in all_val_wks]
        if f_other_tr or f_hw_tr:
            other_tr, hw_tr = f_other_tr, f_hw_tr

    return other_tr + hw_tr, other_va, hw_va


class _StratifiedEpochSampler(torch.utils.data.Sampler[int]):
    """PyTorch Sampler adapter for ``StratifiedFullPageSampler`` when ``--no-multi-scale`` is used."""

    def __init__(self, strat_sampler: StratifiedFullPageSampler, seed: int = 42) -> None:
        self._strat = strat_sampler
        self._rng = random.Random(int(seed))

    def __iter__(self) -> Iterator[int]:
        return iter(self._strat.sample_epoch(self._rng))

    def __len__(self) -> int:
        return int(self._strat.epoch_size)


def _check_startup_eval_leakage(fp_pairs: Sequence[Tuple[Any, ...]]) -> None:
    """Fast O(N) startup check verifying zero overlap with suite31_hw / NorthStar / v03_eval_blocklist / Vault-60 / gate20."""
    if not fp_pairs:
        return
    repo_root = Path(__file__).resolve().parent.parent.parent
    suite31_manifest = repo_root / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"
    gate20_manifest = repo_root / "data-gen" / "score-corpus" / "gate20" / "gate_manifest.json"
    northstar_candidates = [
        Path(r"D:\tmp\northstar-eval-pack-v0.3\manifest.json"),
        Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json"),
        Path(r"D:\tmp\northstar-vault-60\manifest.json"),
        Path(r"D:\tmp\northstar-eval-pack\manifest.json"),
        repo_root.parent / "omr-northstar" / "manifest.json",
        repo_root / "omr-northstar" / "manifest.json",
    ]
    env_eval_dirs = os.environ.get("OMR_EVAL_MANIFEST_DIRS", "").strip()
    if env_eval_dirs:
        raw_parts = env_eval_dirs.split(os.pathsep)
        extra_dirs: List[str] = []
        for part in raw_parts:
            if os.name != "nt" and ";" in part:
                extra_dirs.extend(part.split(";"))
            else:
                extra_dirs.append(part)
        seen_cands = {os.path.normcase(os.path.normpath(str(c))) for c in northstar_candidates}
        for d_str in extra_dirs:
            d_clean = d_str.strip()
            if not d_clean:
                continue
            cand_p = Path(d_clean)
            if cand_p.suffix.lower() != ".json":
                cand_p = cand_p / "manifest.json"
            norm_c = os.path.normcase(os.path.normpath(str(cand_p)))
            if norm_c not in seen_cands:
                seen_cands.add(norm_c)
                northstar_candidates.append(cand_p)

    eval_slugs: set[str] = set()
    eval_paths: set[str] = set()
    eval_sha256s: set[str] = set()
    eval_sha16s: set[str] = set()
    eval_source_ids: set[str] = set()
    eval_lcsq_ids: set[str] = {
        "lc4999602", "lc4976769", "lc30707789", "lc5016466", "lc5051346",
        "lc6491478", "lc5000459", "lc6024601", "lc6034442", "lc7374512",
        "sq12397213", "sq7103818", "sq7294793", "sq7075297", "sq7078259",
        "sq7093885", "sq7397765", "sq10502527", "sq8071278", "sq10372717",
        "sq12113164", "sq7353137", "sq9010547",
        "sq8075304", "sq8088531", "sq8455808", "sq8509238", "sq8796660", "sq8807040",
    }
    n_manifests = 0

    _non_alnum_re = re.compile(r"[^a-z0-9]+")
    _alnum_tok_re = re.compile(r"[a-z0-9]+")
    _hex16_re = re.compile(r"(?<![0-9a-f])[0-9a-f]{16}(?![0-9a-f])")
    _lcsq_any_re = re.compile(r"(?<![a-z0-9])(?:lc|sq)\d+(?![0-9])")

    def _norm_slug(s: str) -> str:
        return _non_alnum_re.sub("-", str(s).lower()).strip("-")

    def _norm_win_path(p_str: str) -> str:
        return os.path.normcase(os.path.normpath(p_str))

    if suite31_manifest.is_file():
        try:
            d = json.loads(suite31_manifest.read_text(encoding="utf-8"))
            for p in d.get("pieces", []):
                slug = _norm_slug(str(p.get("slug", "")))
                if len(slug) >= 5:
                    eval_slugs.add(slug)
                    if slug.startswith("hw-"):
                        eval_slugs.add(slug[3:])
                ms_id = _norm_slug(str(p.get("manuscript_id", "")))
                if len(ms_id) >= 5:
                    eval_slugs.add(ms_id)
                sha = str(p.get("image_sha256", "")).strip().lower()
                if sha:
                    eval_sha256s.add(sha)
                src_id = str(p.get("source_id", "")).strip().lower()
                if src_id:
                    eval_source_ids.add(src_id)
            eval_slugs.add("mozart-k458")
            n_manifests += 1
        except Exception:
            pass

    if gate20_manifest.is_file():
        try:
            gd = json.loads(gate20_manifest.read_text(encoding="utf-8"))
            for pg in gd.get("pages", []):
                for m_id in re.findall(r"(?:lc|sq)\d+", str(pg.get("source", "")).lower()):
                    eval_lcsq_ids.add(m_id)
            n_manifests += 1
        except Exception:
            pass

    for ns_path in northstar_candidates:
        if ns_path.is_file():
            try:
                d = json.loads(ns_path.read_text(encoding="utf-8"))
                for p in d.get("pages", []):
                    ip = str(p.get("image_path", "")).strip()
                    if ip:
                        eval_paths.add(_norm_win_path(ip))
                        ip_stem = _norm_slug(Path(ip).stem)
                        for pfx in ("gt-p1-", "cdr-", "als-", "rwp-", "hwm-", "als03-", "rwp03-", "clean-", "photo-"):
                            if ip_stem.startswith(pfx):
                                ip_stem = ip_stem[len(pfx):]
                        if ip_stem.startswith("hw-") and len(ip_stem[3:]) >= 6:
                            eval_slugs.add(ip_stem[3:])
                        elif len(ip_stem) >= 6:
                            eval_slugs.add(ip_stem)
                    for fld in ("page_id", "work_id", "paired_anchor_id", "manuscript_id"):
                        val = _norm_slug(str(p.get(fld, "")))
                        for pfx in ("cdr-", "als-", "rwp-", "hwm-", "als03-", "rwp03-", "work-", "anchor-", "clean-", "photo-"):
                            if val.startswith(pfx):
                                val = val[len(pfx):]
                        if len(val) >= 5:
                            eval_slugs.add(val)
                            if val.startswith("hw-"):
                                eval_slugs.add(val[3:])
                    prov = p.get("provenance") if isinstance(p.get("provenance"), dict) else {}
                    sp = str(p.get("source_path") or prov.get("source_path") or "").strip()
                    if sp:
                        eval_paths.add(_norm_win_path(sp))
                        for m_id in re.findall(r"(?:lc|sq)\d+", sp.lower()):
                            eval_lcsq_ids.add(m_id)
                    sha = str(p.get("image_sha256") or prov.get("image_sha256") or "").strip().lower()
                    if sha:
                        eval_sha256s.add(sha)
                    src_id = str(p.get("source_id") or prov.get("source_id") or "").strip().lower()
                    if src_id:
                        eval_source_ids.add(src_id)
                n_manifests += 1
            except Exception:
                pass

    # Load v03_eval_blocklist.json (source_paths, source_sha256s[:16], lc*/sq* IDs, work_ids)
    v03_candidates: List[Path] = []
    env_v03 = os.environ.get("OMR_V03_BLOCKLIST_PATH", "").strip()
    if env_v03:
        v03_candidates.append(Path(env_v03))
    v03_candidates.extend([
        Path(r"D:\tmp\northstar-eval-pack-v0.3\v03_eval_blocklist.json"),
        repo_root / "tmp-train" / "mvd" / "v03_eval_blocklist.json",
    ])
    for ns_path in northstar_candidates:
        v03_candidates.append(ns_path.parent / "v03_eval_blocklist.json")
    for v03_p in v03_candidates:
        if not v03_p.is_file():
            continue
        try:
            v03 = json.loads(v03_p.read_text(encoding="utf-8"))
            for fk in ("source_sha256s", "image_sha256s", "gt_sha256s"):
                for h in v03.get(fk, []):
                    hs = str(h or "").strip().lower()
                    if len(hs) == 64:
                        eval_sha256s.add(hs)
                    if fk == "source_sha256s" and len(hs) >= 16:
                        eval_sha16s.add(hs[:16])
            for sp in v03.get("source_paths", []):
                sp_s = str(sp or "").strip()
                if not sp_s:
                    continue
                eval_paths.add(_norm_win_path(sp_s))
                sp_stem = _norm_slug(Path(sp_s).stem)
                if len(sp_stem) >= 6:
                    eval_slugs.add(sp_stem)
                for m_id in re.findall(r"(?:lc|sq)\d+", sp_s.lower()):
                    eval_lcsq_ids.add(m_id)
            _ambig = {"krakowiak", "vocalise", "melody-chain", "sonata-b-minor", "sonata-g-minor", "first-grand-trio", "sonate-pour-piano-et-violoncelle"}
            for wid in v03.get("work_ids", []):
                ws = _norm_slug(str(wid or ""))
                if not ws or "nc03" in ws:
                    continue
                if len(ws) >= 6:
                    eval_slugs.add(ws)
                if ws.startswith("work-") and len(ws[5:]) >= 8 and ws[5:] not in _ambig:
                    eval_slugs.add(ws[5:])
            n_manifests += 1
            break
        except Exception:
            pass

    # Load vault60_blocklist.json (SHA-256 + source_sha256s[:16] + work/manuscript IDs)
    env_v60 = os.environ.get("OMR_VAULT60_BLOCKLIST_PATH", "").strip()
    v60_path = Path(env_v60) if env_v60 else (repo_root / "tmp-train" / "mvd" / "vault60_blocklist.json")
    if v60_path.is_file():
        try:
            v60 = json.loads(v60_path.read_text(encoding="utf-8"))
            for fk in ("image_sha256s", "source_sha256s", "gt_sha256s"):
                for h in v60.get(fk, []):
                    hs = str(h or "").strip().lower()
                    if len(hs) == 64:
                        eval_sha256s.add(hs)
                    if fk == "source_sha256s" and len(hs) >= 16:
                        eval_sha16s.add(hs[:16])
            for fk in ("work_ids", "page_ids", "manuscript_ids"):
                for raw in v60.get(fk, []):
                    tok = _norm_slug(str(raw or ""))
                    if len(tok) >= 8:
                        eval_slugs.add(tok)
            n_manifests += 1
        except Exception:
            pass

    if n_manifests == 0 or (
        not eval_slugs and not eval_paths and not eval_sha256s and not eval_sha16s and not eval_source_ids and not eval_lcsq_ids
    ):
        return

    # Prune redundant super-slugs (e.g. if "mozart-k421" is present, drop "gt-p1-hw-mozart-k421")
    # and keep long/exact stems in O(1) exact set rather than the NFA regex.
    eval_slugs_exact: set[str] = set(eval_slugs)
    short_slugs = [s for s in sorted(eval_slugs, key=len) if len(s) <= 40]
    pruned_slugs: List[str] = []
    for sl in short_slugs:
        padded_sl = f"-{sl}-"
        if not any(f"-{prev}-" in padded_sl for prev in pruned_slugs):
            pruned_slugs.append(sl)
    slug_list = sorted(pruned_slugs, key=len, reverse=True)
    slug_re = (
        re.compile(r"-(?:" + "|".join(re.escape(sl) for sl in slug_list) + r")-")
        if slug_list
        else None
    )
    # Mathematically exact O(1) necessary-condition anchor index:
    # For any slug "a-b-c" to match "-(?:a-b-c)-" in norm_str, EVERY token of that slug must appear in norm_str.split("-").
    # Pick the longest (rarest) token of each slug as its required anchor token.
    _tok_freq: Dict[str, int] = {}
    for sl in slug_list:
        for t in sl.split("-"):
            if t:
                _tok_freq[t] = _tok_freq.get(t, 0) + 1
    slug_anchor_tokens: set[str] = set()
    for sl in eval_slugs_exact:
        parts = [t for t in sl.split("-") if t]
        if parts:
            best_t = min(parts, key=lambda t: (_tok_freq.get(t, 0), -len(t)))
            slug_anchor_tokens.add(best_t)
    nifc_re = re.compile(r"(?<![a-z0-9])(?:008-1b|014-1-|014-1a-|065-1-|074-1-|074-1c-)", re.I)

    hits: List[str] = []
    has_eval_paths = bool(eval_paths)
    has_sha256s = bool(eval_sha256s)
    has_sha16s = bool(eval_sha16s)
    has_src_ids = bool(eval_source_ids)
    has_lcsq = bool(eval_lcsq_ids)
    is_nt = os.name == "nt"
    find_alnum = _alnum_tok_re.findall
    find_hex16 = _hex16_re.findall
    find_lcsq = _lcsq_any_re.findall
    _wid_pfxs = ("pdmx_", "xml_", "openscore_lieder_", "openscore_sq_", "ossq_omr_")
    src_cache: Dict[str, Optional[str]] = {}
    wid_cache: Dict[str, Optional[str]] = {}

    def _check_text_leak(txt_low: str, label: str) -> Optional[str]:
        if has_lcsq and ("lc" in txt_low or "sq" in txt_low):
            for m_lc in find_lcsq(txt_low):
                if m_lc in eval_lcsq_ids:
                    return f"lcsq:{m_lc} in {label}"
        if "-1" in txt_low and nifc_re.search(txt_low):
            return f"nifc_eval in {label}"
        toks = find_alnum(txt_low)
        if has_sha16s:
            for t in toks:
                if len(t) == 16:
                    if t in eval_sha16s:
                        return f"sha16_match:{t} in {label}"
                elif len(t) > 16:
                    if t[:16] in eval_sha16s:
                        return f"sha16_match:{t[:16]} in {label}"
                    for h in find_hex16(t):
                        if h in eval_sha16s:
                            return f"sha16_match:{h} in {label}"
        if toks and not slug_anchor_tokens.isdisjoint(toks):
            norm_s = "-".join(toks)
            if norm_s in eval_slugs_exact:
                return f"slug:{norm_s} in {label}"
            if slug_re is not None:
                m_sl = slug_re.search(f"-{norm_s}-")
                if m_sl is not None:
                    return f"slug:{m_sl.group(0)[1:-1]} in {label}"
        return None

    for entry in fp_pairs:
        is_dict = isinstance(entry, dict)
        img_str = str(entry["image"] if is_dict else entry[0])
        img_low = img_str.lower()
        if has_eval_paths:
            img_norm_p = (img_low.replace("/", "\\") if "/" in img_low else img_low) if is_nt else img_str
            if img_norm_p in eval_paths:
                hits.append(f"path:{img_str}")
                if len(hits) >= 5:
                    break
                continue
        if is_dict:
            if has_sha256s or has_sha16s:
                sha_hit = False
                for sha_k in ("image_sha256", "source_sha256", "xml_sha256"):
                    row_sha = entry.get(sha_k)
                    if not row_sha:
                        continue
                    row_sha_low = str(row_sha).strip().lower()
                    if has_sha256s and row_sha_low in eval_sha256s:
                        hits.append(f"sha256:{row_sha_low[:12]} in {img_str}")
                        sha_hit = True
                        break
                    if has_sha16s and len(row_sha_low) >= 16 and row_sha_low[:16] in eval_sha16s:
                        hits.append(f"sha16:{row_sha_low[:16]} in {img_str}")
                        sha_hit = True
                        break
                if sha_hit:
                    if len(hits) >= 5:
                        break
                    continue

            row_wid = entry.get("work_id")
            if row_wid:
                wid_key = str(row_wid).strip()
                if wid_key:
                    wid_res = wid_cache.get(wid_key, "")
                    if wid_res == "":
                        wid_low = wid_key.lower()
                        wid_res = None
                        if has_sha16s:
                            wid_trimmed = wid_low
                            for pfx in _wid_pfxs:
                                if wid_trimmed.startswith(pfx):
                                    wid_trimmed = wid_trimmed[len(pfx):]
                                    break
                            if len(wid_trimmed) >= 16 and wid_trimmed[:16] in eval_sha16s:
                                wid_res = f"wid_sha16:{wid_trimmed[:16]} in {wid_key}"
                        if wid_res is None:
                            wid_res = _check_text_leak(wid_low, wid_key)
                        wid_cache[wid_key] = wid_res
                    if wid_res is not None:
                        hits.append(wid_res)
                        if len(hits) >= 5:
                            break
                        continue

            row_src = entry.get("source_id")
            if row_src:
                src_key = str(row_src).strip()
                if src_key:
                    src_res = src_cache.get(src_key, "")
                    if src_res == "":
                        src_low = src_key.lower()
                        src_res = None
                        if has_src_ids and src_low in eval_source_ids:
                            src_res = f"source_id:{src_key}"
                        else:
                            src_toks = find_alnum(src_low)
                            if src_toks and not slug_anchor_tokens.isdisjoint(src_toks):
                                src_slug = "-".join(src_toks)
                                if src_slug in eval_slugs_exact:
                                    src_res = f"source_slug:{src_slug} in {src_key}"
                                elif slug_re is not None:
                                    m_src = slug_re.search(f"-{src_slug}-")
                                    if m_src is not None:
                                        src_res = f"source_slug:{m_src.group(0)[1:-1]} in {src_key}"
                        src_cache[src_key] = src_res
                    if src_res is not None:
                        hits.append(f"{src_res} ({img_str})")
                        if len(hits) >= 5:
                            break
                        continue

            row_xml = entry.get("xml_entry")
            row_grp = entry.get("group")
            row_slug = entry.get("slug")
            row_wt = entry.get("winning_title")
            row_ss = entry.get("source_score")
            if row_xml or row_grp or row_slug or row_wt or row_ss:
                extra_low = f"{row_xml or ''} {row_grp or ''} {row_slug or ''} {row_wt or ''} {row_ss or ''}".lower()
                extra_hit = _check_text_leak(extra_low, img_str)
                if extra_hit is not None:
                    hits.append(extra_hit)
                    if len(hits) >= 5:
                        break
                    continue

        img_hit = _check_text_leak(img_low, img_str)
        if img_hit is not None:
            hits.append(img_hit)
            if len(hits) >= 5:
                break

    if hits:
        raise RuntimeError(
            f"[UniOMRv2 data] EVAL LEAKAGE DETECTED ({len(hits)}+ matches against local eval manifests): "
            + "; ".join(hits[:5])
        )
    print(
        f"[UniOMRv2 data] startup eval leakage check PASSED "
        f"({len(fp_pairs)} rows vs {len(slug_list)} eval slugs, {len(eval_paths)} eval paths, {len(eval_sha16s)} sha16s)",
        flush=True,
    )


def _is_bekern_barline_or_sys(tok: str) -> bool:
    return (
        tok == "<sys>"
        or tok.startswith("=")
        or tok in ("bar", "barline")
        or tok.startswith("bar-")
    )


def validate_bekern_full_tokens(toks: Sequence[str]) -> Optional[str]:
    """Strictly validate a bekern-full notation token sequence.

    Returns ``None`` if valid (including empty sequences for ``neg_control``), or a short
    machine-readable violation reason string:
      - ``missing_schema_full_prefix``: ``toks[0] != "<schema:full>"``
      - ``secondary_schema_token``: any secondary ``<schema:*>`` token anywhere after index 0
      - ``missing_staff_def_in_header``: ``<staff-def>`` absent before first ``<sys>`` or barline
      - ``multi_clef_missing_staff_delimiter``: header has >= 2 ``clef-*`` tokens but body has zero ``<staff>``
    """
    if not toks:
        return None
    if toks[0] != "<schema:full>":
        return "missing_schema_full_prefix"
    for t in toks[1:]:
        if t.startswith("<schema:"):
            return "secondary_schema_token"
    header_end = len(toks)
    for i, t in enumerate(toks):
        if _is_bekern_barline_or_sys(t):
            header_end = i
            break
    header_toks = toks[:header_end]
    if "<staff-def>" not in header_toks:
        return "missing_staff_def_in_header"
    n_header_clefs = sum(1 for t in header_toks if t.startswith("clef-"))
    if n_header_clefs >= 2 and "<staff>" not in toks[1:]:
        return "multi_clef_missing_staff_delimiter"
    return None


def _read_bekern_entries_tokens(beks: Any) -> List[str]:
    """Read one or more bekern file paths / inline strings into a single token list (joining systems with ``<sys>``)."""
    if not beks:
        return []
    items = beks if isinstance(beks, (list, tuple)) else [beks]
    all_toks: List[str] = []
    for idx, entry in enumerate(items):
        if isinstance(entry, Path):
            text = entry.read_text(encoding="utf-8", errors="replace")
        elif isinstance(entry, str):
            s = entry.strip()
            if os.path.isfile(s):
                text = Path(s).read_text(encoding="utf-8", errors="replace")
            else:
                text = s
        else:
            continue
        sys_toks = text.split()
        if not sys_toks:
            continue
        if idx > 0 and all_toks:
            # Per-system files may each start with <schema:full>; strip only the repeated file-level prefix on sys >= 1
            if sys_toks[0] == "<schema:full>":
                sys_toks = sys_toks[1:]
            all_toks.append("<sys>")
        all_toks.extend(sys_toks)
    return all_toks


def validate_bekern_full_gt_rows(
    fp_pairs: Sequence[Tuple[Any, ...]],
    *,
    context: str = "--require-bekern-full-gt",
    max_examples: int = 5,
) -> None:
    """Fail-fast validator enforcing genuine ``bekern-full`` GT across all non-empty notation rows.

    Allows empty / ``neg_control`` rows with empty GT. Raises ``ValueError`` with a clear summary
    of offending counts per violation reason and example paths if any row fails.
    """
    counts_by_reason: Dict[str, int] = {}
    examples_by_reason: Dict[str, List[str]] = {}
    total_bad = 0

    def _check_row(entry: Tuple[Any, ...]) -> Optional[Tuple[str, str]]:
        img_p = entry[0]
        beks = entry[1] if len(entry) > 1 else []
        dom = str(entry[2]).strip().lower() if len(entry) > 2 else ""
        bek_ver = str(entry[3]).strip().lower() if len(entry) > 3 else ""
        is_nc = _is_neg_control_row(img_p, dom)
        if (not beks) and is_nc:
            return None
        toks = _read_bekern_entries_tokens(beks)
        if not toks:
            if is_nc:
                return None
            reason: Optional[str] = "empty_bekern_non_nc"
        elif bek_ver and bek_ver not in ("full", "bekern-full"):
            reason = f"invalid_bekern_version:{bek_ver}"
        else:
            reason = validate_bekern_full_tokens(toks)
        if reason is not None:
            return (reason, str(img_p))
        return None

    if len(fp_pairs) >= 64:
        with ThreadPoolExecutor(
            max_workers=min(16, max(1, os.cpu_count() or 4), len(fp_pairs))
        ) as pool:
            row_results = list(pool.map(_check_row, fp_pairs))
    else:
        row_results = [_check_row(entry) for entry in fp_pairs]

    for res in row_results:
        if res is not None:
            reason, img_s = res
            total_bad += 1
            counts_by_reason[reason] = counts_by_reason.get(reason, 0) + 1
            ex_list = examples_by_reason.setdefault(reason, [])
            if len(ex_list) < max_examples:
                ex_list.append(img_s)

    if total_bad > 0:
        detail_parts = [
            f"{r}={c} (examples: {', '.join(examples_by_reason[r])})"
            for r, c in sorted(counts_by_reason.items())
        ]
        raise ValueError(
            f"[v2-data] {context} FAILED: {total_bad} offending non-bekern-full row(s) detected: "
            + "; ".join(detail_parts)
        )


def load_fullpage_manifest_rows(
    manifest_path: Path,
    *,
    require_bekern_full_gt: bool = False,
    fail_fast: bool = False,
) -> List[Tuple[Any, ...]]:
    """Load full-page manifest JSONL rows, resolving relative paths against ``manifest_path.parent``.

    When ``require_bekern_full_gt=True`` and ``fail_fast=True``, strictly validates every
    non-empty notation row (``<schema:full>`` prefix, zero secondary ``<schema:*>`` tokens,
    ``<staff-def>`` in header, and ``<staff>`` in body when header has >= 2 ``clef-*`` tokens)
    and raises ``ValueError`` with offending counts and example paths if any row fails.
    When ``fail_fast=False`` (legacy drop mode), drops pre-bekern-full rows and logs by source.
    """
    mp = Path(manifest_path)
    if not mp.is_file():
        return []
    base_dir = mp.resolve().parent
    rows: List[Tuple[Any, ...]] = []
    raw_recs: List[Dict[str, Any]] = []
    dropped_by_source: Dict[str, int] = {}
    for raw_line in mp.read_text(encoding="utf-8").splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        rec = json.loads(raw_line)
        img_p = Path(rec["image"])
        if not img_p.is_absolute():
            img_p = base_dir / img_p
        beks: List[Path] = []
        for b in rec.get("bekerns", []):
            bp = Path(b)
            if not bp.is_absolute():
                bp = base_dir / bp
            beks.append(bp)
        domain = str(rec.get("domain", "")).strip().lower()
        if (
            domain in ("", "printed", "legacy_printed", "multi_renderer_printed", "rare_printed", "non_musescore_engraved")
            and _has_printed_tails_meta(rec)
        ):
            domain = "printed_tails"
        elif (
            domain in ("", "printed", "legacy_printed", "multi_renderer_printed", "rare_printed")
            and _has_non_musescore_engraver_meta(rec)
        ):
            domain = "non_musescore_engraved"
        bekern_version = str(rec.get("bekern_version", "v2a")).strip().lower()
        has_valid_beks = bool(beks) and all(b.is_file() for b in beks)
        is_neg = (not beks) and _is_neg_control_row(img_p, domain)
        if img_p.is_file() and (has_valid_beks or is_neg):
            if require_bekern_full_gt and (not fail_fast) and (not is_neg):
                is_full_ver = bekern_version in ("full", "bekern-full")
                has_s0_full = bool(beks) and _bekern_entry_starts_with_schema_full(beks[0])
                if not (is_full_ver and has_s0_full):
                    src_k = str(rec.get("source_id") or "").strip() or f"{domain or 'unknown'}:{img_p.parent.name}"
                    dropped_by_source[src_k] = dropped_by_source.get(src_k, 0) + 1
                    continue
            row_lm = int(rec["layer_mask"]) if rec.get("layer_mask") is not None else None
            row_mask_expr = bool(rec.get("mask_expressive_ce", False))
            row_prose_boxes = rec.get("prose_gt_boxes")
            row_soft_tw = rec.get("soft_token_weights")
            if row_soft_tw is None:
                row_soft_tw = rec.get("token_weights")
            row_soft_mw = rec.get("soft_measure_weights")
            if row_soft_mw is None:
                row_soft_mw = rec.get("measure_scores")
            row_tok_lp = rec.get("token_logprobs")
            row_clean_img = rec.get("clean_image")
            if row_clean_img:
                _cp = Path(str(row_clean_img))
                if not _cp.is_absolute():
                    _cp = base_dir / _cp
                row_clean_img = str(_cp)
            row_orig_path = rec.get("orig_path")
            if row_orig_path:
                _op = Path(str(row_orig_path))
                if not _op.is_absolute():
                    _op = base_dir / _op
                row_orig_path = str(_op)
            row_substrate_mode = rec.get("substrate_mode")
            if row_substrate_mode is None and isinstance(rec.get("hw_meta"), dict):
                row_substrate_mode = rec["hw_meta"].get("substrate_mode")
            row_work_id = str(rec.get("work_id") or "").strip()
            row_tier = str(rec.get("tier") or "").strip()
            row_n_staves: Optional[int] = None
            for _sk in ("n_staves", "staves_per_system", "staves", "n_parts"):
                if rec.get(_sk) is not None:
                    try:
                        row_n_staves = int(rec.get(_sk))
                        break
                    except (TypeError, ValueError):
                        pass
            row_height: Optional[int] = None
            for _hk in ("height", "orig_h", "img_h"):
                if rec.get(_hk) is not None:
                    try:
                        row_height = int(rec.get(_hk))
                        break
                    except (TypeError, ValueError):
                        pass
            has_extra_meta = (
                (rec.get("trust_mask") is not None)
                or (rec.get("trusted_measures") is not None)
                or (row_soft_tw is not None)
                or (row_soft_mw is not None)
                or (row_tok_lp is not None)
                or row_mask_expr
                or (row_prose_boxes is not None)
                or bool(row_clean_img)
                or bool(row_orig_path)
                or (row_substrate_mode is not None)
                or (rec.get("is_already_aged") is not None)
                or (rec.get("jit_eligible") is not None)
                or (rec.get("photo_degraded") is not None)
                or (rec.get("is_photo") is not None)
                or (rec.get("capture") is not None)
                or bool(rec.get("bekern_sha256"))
                or bool(row_work_id)
                or bool(row_tier)
                or (row_n_staves is not None)
                or (row_height is not None)
            )
            if has_extra_meta:
                row_meta: Dict[str, Any] = {}
                if rec.get("trust_mask") is not None:
                    row_meta["trust_mask"] = rec["trust_mask"]
                if rec.get("trusted_measures") is not None:
                    row_meta["trusted_measures"] = rec["trusted_measures"]
                if row_soft_tw is not None:
                    row_meta["soft_token_weights"] = row_soft_tw
                if row_soft_mw is not None:
                    row_meta["soft_measure_weights"] = row_soft_mw
                if row_tok_lp is not None:
                    row_meta["token_logprobs"] = row_tok_lp
                if rec.get("prefix_ok") is not None:
                    row_meta["prefix_ok"] = bool(rec["prefix_ok"])
                if row_mask_expr:
                    row_meta["mask_expressive_ce"] = True
                if row_prose_boxes is not None:
                    row_meta["prose_gt_boxes"] = row_prose_boxes
                if row_clean_img:
                    row_meta["clean_image"] = row_clean_img
                if row_orig_path:
                    row_meta["orig_path"] = row_orig_path
                if row_substrate_mode is not None:
                    row_meta["substrate_mode"] = str(row_substrate_mode)
                if rec.get("is_already_aged") is not None:
                    row_meta["is_already_aged"] = bool(rec["is_already_aged"])
                if rec.get("jit_eligible") is not None:
                    row_meta["jit_eligible"] = bool(rec["jit_eligible"])
                if rec.get("photo_degraded") is not None:
                    row_meta["photo_degraded"] = bool(rec["photo_degraded"])
                if rec.get("is_photo") is not None:
                    row_meta["is_photo"] = bool(rec["is_photo"])
                if rec.get("capture") is not None:
                    row_meta["capture"] = str(rec["capture"])
                if rec.get("bekern_sha256"):
                    row_meta["bekern_sha256"] = str(rec["bekern_sha256"])
                if row_work_id:
                    row_meta["work_id"] = row_work_id
                if row_tier:
                    row_meta["tier"] = row_tier
                if row_n_staves is not None:
                    row_meta["n_staves"] = row_n_staves
                if row_height is not None:
                    row_meta["height"] = row_height
                rows.append((img_p, beks, domain, bekern_version, row_lm, row_meta))
            elif row_lm is not None:
                rows.append((img_p, beks, domain, bekern_version, row_lm))
            else:
                rows.append((img_p, beks, domain, bekern_version))
            xr_obj = rec.get("xml_ref")
            raw_recs.append(
                {
                    "image": str(img_p),
                    "image_sha256": rec.get("image_sha256", ""),
                    "source_sha256": rec.get("source_sha256", ""),
                    "xml_sha256": xr_obj.get("sha256", "") if isinstance(xr_obj, dict) else "",
                    "xml_entry": xr_obj.get("xml_entry", "") if isinstance(xr_obj, dict) else (xr_obj if isinstance(xr_obj, str) else ""),
                    "work_id": rec.get("work_id", ""),
                    "source_id": rec.get("source_id", ""),
                    "group": rec.get("group", ""),
                    "slug": rec.get("slug", ""),
                    "winning_title": rec.get("winning_title", ""),
                    "source_score": rec.get("source_score", ""),
                }
            )
    if raw_recs:
        _check_startup_eval_leakage(raw_recs)
    if require_bekern_full_gt and fail_fast:
        validate_bekern_full_gt_rows(rows, context=f"--require-bekern-full-gt ({mp.name})")
    if dropped_by_source:
        print(
            f"[WARN] [v2-data] --require-bekern-full-gt dropped {sum(dropped_by_source.values())} "
            f"pre-bekern-full rows from {mp.name} ({len(rows)} kept); dropped_by_source={dropped_by_source}",
            flush=True,
        )
    return rows


class Dynamic2DBatchPrefetcher(AsyncThreadPrefetcher):
    """Dynamic-BS 2D (aspect, length) prefetcher (B in 1..max_batch_size) with exact eff_bs packing.

    Activates 2D aspect+bekern_bytes bucketing even when ``--batch-size 1`` so short/medium
    full-page rows pack to B=2..4 while dense/long pages stay at B=1..2 within 16 GB WDDM VRAM.
    Micro-batches are bin-packed into exact ``target_eff_bs`` step-groups (with <= 1 neg_control
    per micro-batch) so optimizer step effective batch size stays constant.
    """

    def __init__(
        self,
        dataset: Dataset,
        *,
        max_batch_size: int = 4,
        target_eff_bs: int = 8,
        max_batch_bytes: int = 14000,
        shuffle: bool = True,
        pin_memory: bool = False,
        max_workers: int = 4,
        prefetch_batches: int = 3,
        collate_fn: Any = collate_uni_batch,
        seed: Optional[int] = None,
        stratified_sampler: Optional[StratifiedFullPageSampler] = None,
        length_window: int = 64,
        fixed_hw_buckets: bool = False,
    ) -> None:
        self.max_batch_size = max(1, min(int(max_batch_size), max(1, int(target_eff_bs))))
        self.target_eff_bs = max(1, int(target_eff_bs))
        self.max_batch_bytes = max(1, int(max_batch_bytes))
        super().__init__(
            dataset=dataset,
            batch_size=max(2, self.max_batch_size),
            shuffle=shuffle,
            pin_memory=pin_memory,
            max_workers=max_workers,
            prefetch_batches=prefetch_batches,
            collate_fn=collate_fn,
            seed=seed,
            stratified_sampler=stratified_sampler,
            length_window=max(64, int(length_window)),
            fixed_hw_buckets=fixed_hw_buckets,
        )

    def _pack_exact_eff_bs_groups(self, batches: List[List[int]]) -> List[List[int]]:
        """Order micro-batches into consecutive groups summing to ``target_eff_bs``."""
        eff = self.target_eff_bs
        if eff <= 1 or not batches:
            return batches
        by_sz: Dict[int, List[List[int]]] = {}
        for b in batches:
            by_sz.setdefault(len(b), []).append(b)
        if self.shuffle:
            for lst in by_sz.values():
                self._rng.shuffle(lst)
        sizes_desc = sorted(by_sz.keys(), reverse=True)
        out: List[List[int]] = []
        while True:
            rem = eff
            group: List[List[int]] = []
            while rem > 0:
                picked: Optional[List[int]] = None
                for sz in sizes_desc:
                    if sz <= rem and by_sz.get(sz):
                        picked = by_sz[sz].pop()
                        break
                if picked is None:
                    # Split one larger batch if available to complete exact eff_bs group.
                    for sz in reversed(sizes_desc):
                        if sz > rem and by_sz.get(sz):
                            big = by_sz[sz].pop()
                            picked = big[:rem]
                            leftover = big[rem:]
                            if leftover:
                                by_sz.setdefault(len(leftover), []).append(leftover)
                                if len(leftover) not in sizes_desc:
                                    sizes_desc = sorted(by_sz.keys(), reverse=True)
                            break
                if picked is None:
                    break
                group.append(picked)
                rem -= len(picked)
            if not group:
                break
            out.extend(group)
        return out

    def _build_2d_batches(self, epoch_indices: List[int]) -> List[List[int]]:
        r = self._rng
        nb = max(1, int(self._n_buckets))
        cap_bs = self.max_batch_size
        mega_w = max(cap_bs * 16, int(self._length_window))
        max_b = self.max_batch_bytes

        pos_per_bucket: List[List[int]] = [[] for _ in range(nb)]
        neg_per_bucket: List[List[int]] = [[] for _ in range(nb)]
        for idx in epoch_indices:
            bid = int(self._sample_bucket_id[idx])
            if bid < 0 or bid >= nb:
                bid = 0
            if int(self._sample_bytes[idx]) <= 0:
                neg_per_bucket[bid].append(idx)
            else:
                pos_per_bucket[bid].append(idx)

        batches: List[List[int]] = []
        overflow_neg: List[int] = []
        for b in range(nb):
            pos_b = pos_per_bucket[b]
            neg_b = neg_per_bucket[b]
            if self.shuffle:
                r.shuffle(pos_b)
                r.shuffle(neg_b)
            sorted_pos: List[int] = []
            for start in range(0, len(pos_b), mega_w):
                chunk = pos_b[start : start + mega_w]
                chunk.sort(key=lambda i: self._sample_bytes[i])
                sorted_pos.extend(chunk)

            # Greedily pack length-sorted positive items under (cap_bs, max_batch_bytes).
            b_batches: List[List[int]] = []
            cur: List[int] = []
            cur_max_bytes = 0
            for idx in sorted_pos:
                sb = max(1, int(self._sample_bytes[idx]))
                cand_max = max(cur_max_bytes, sb)
                if cur and (len(cur) >= cap_bs or (len(cur) + 1) * cand_max > max_b):
                    b_batches.append(cur)
                    cur = [idx]
                    cur_max_bytes = sb
                else:
                    cur.append(idx)
                    cur_max_bytes = cand_max
            if cur:
                b_batches.append(cur)

            # Spread <= 1 neg_control row onto shortest micro-batches with spare slot.
            if neg_b:
                # Shortest batches are at the front of sorted_pos; prefer batches with len < cap_bs.
                placed = 0
                for bb in b_batches:
                    if placed >= len(neg_b):
                        break
                    if len(bb) < cap_bs:
                        bb.append(neg_b[placed])
                        placed += 1
                if placed < len(neg_b):
                    overflow_neg.extend(neg_b[placed:])
            batches.extend(b_batches)

        # Attach any remaining neg_control rows to single-item or spare batches, else singletons.
        if overflow_neg:
            if self.shuffle:
                r.shuffle(overflow_neg)
            for n_idx in overflow_neg:
                batches.append([n_idx])

        return self._pack_exact_eff_bs_groups(batches)


def _apply_selective_grad_checkpoint(
    model: UniOMRv2Net,
    images: torch.Tensor,
    seq: torch.Tensor,
    *,
    px_thr: int,
    full_px_thr: int,
    bt_thr: int,
) -> int:
    """Dynamically toggle backbone/encoder/decoder grad_checkpoint per micro-batch.

    Returns tier:
      - 0: no checkpointing (fastest; B*H*W <= px_thr and B*T <= bt_thr)
      - 1: backbone-only checkpointing (px_thr < B*H*W <= full_px_thr and B*T <= bt_thr)
      - 2: full selective checkpointing (B*T > bt_thr or B*H*W > full_px_thr)
    """
    b_cur = int(images.shape[0])
    px_cur = b_cur * int(images.shape[2]) * int(images.shape[3])
    bt_cur = b_cur * int(seq.shape[1])
    if bt_cur > int(bt_thr) or px_cur > int(full_px_thr):
        model.cfg.grad_checkpoint = True
        if hasattr(model, "backbone") and hasattr(model.backbone, "grad_checkpoint"):
            model.backbone.grad_checkpoint = True
        return 2
    if px_cur > int(px_thr):
        model.cfg.grad_checkpoint = False
        if hasattr(model, "backbone") and hasattr(model.backbone, "grad_checkpoint"):
            model.backbone.grad_checkpoint = True
        return 1
    model.cfg.grad_checkpoint = False
    if hasattr(model, "backbone") and hasattr(model.backbone, "grad_checkpoint"):
        model.backbone.grad_checkpoint = False
    return 0


def _build_datasets_and_iters(
    args: argparse.Namespace,
    cfg: UniOMRv2Config,
    device: torch.device,
    strip_batch_size: int,
    prefetch_threads: int,
    start_step: int = 0,
    init_step_frac: float = 0.0,
) -> Dict[str, Any]:
    """Discover and construct train/val datasets & iterators reusing ``uni_omr.py``."""
    st_tr: List[Tuple[Path, Path]] = []
    st_va: List[Tuple[Path, Path]] = []
    hw_tr: List[Tuple[Path, Path]] = []
    hw_va: List[Tuple[Path, Path]] = []
    fp_tr: List[Tuple[Any, ...]] = []
    fp_va: List[Tuple[Any, ...]] = []
    fp_hw_va: List[Tuple[Any, ...]] = []

    if args.strip_dirs:
        strip_pairs = discover_strip_pairs(args.strip_dirs)
        if strip_pairs:
            _check_startup_eval_leakage(strip_pairs)
            st_tr, st_va = split_train_val(
                strip_pairs,
                key_fn=lambda p: _strip_group_key(p[0].stem),
                val_count=args.val_count,
                seed=args.seed,
            )

    if args.hw_strip_dirs:
        hw_pairs = discover_strip_pairs(args.hw_strip_dirs)
        if hw_pairs:
            _check_startup_eval_leakage(hw_pairs)
            hw_tr, hw_va = split_train_val(
                hw_pairs,
                key_fn=lambda p: _strip_group_key(p[0].stem),
                val_count=args.val_count,
                seed=args.seed,
            )

    _req_bf_arg = getattr(args, "require_bekern_full_gt", None)
    require_bekern_full_gt = (
        bool(getattr(cfg, "bekern_full", False))
        if _req_bf_arg is None
        else bool(_req_bf_arg)
    )
    if args.fullpage_dirs or args.fullpage_manifest:
        fp_pairs: List[Tuple[Any, ...]] = []
        if args.fullpage_dirs:
            dir_pairs = discover_fullpage_pairs(args.fullpage_dirs)
            if require_bekern_full_gt and dir_pairs:
                validate_bekern_full_gt_rows(dir_pairs, context="--require-bekern-full-gt (fullpage_dirs)")
            fp_pairs.extend(dir_pairs)
        if args.fullpage_manifest:
            fp_pairs.extend(
                load_fullpage_manifest_rows(
                    Path(args.fullpage_manifest),
                    require_bekern_full_gt=require_bekern_full_gt,
                    fail_fast=require_bekern_full_gt,
                )
            )
        max_sys_cap = int(getattr(args, "max_systems_per_page", 16))
        if fp_pairs and max_sys_cap > 0:
            fp_pairs, n_dropped_sys = filter_fullpage_pairs_by_systems(
                fp_pairs, max_systems_per_page=max_sys_cap
            )
            if n_dropped_sys > 0:
                print(
                    f"[v2-data] filtered {n_dropped_sys} full-page rows with > {max_sys_cap} systems "
                    f"({len(fp_pairs)} kept)",
                    flush=True,
                )
        if fp_pairs:
            _check_startup_eval_leakage(fp_pairs)
            fp_tr, fp_va, fp_hw_va = split_fullpage_train_val_with_hw(
                fp_pairs,
                val_count=args.val_count,
                val_real_hw_count=int(getattr(args, "val_real_hw_count", 0)),
                seed=args.seed,
            )

    # Shared piece-level / work-level val split prevents cross-modality train/val leaks.
    shared_val_keys: set[str] = set()
    shared_val_work_keys: set[str] = set()
    for p in st_va:
        shared_val_keys.add(_strip_group_key(p[0].stem))
    for p in hw_va:
        shared_val_keys.add(_strip_group_key(p[0].stem))
    for p in fp_va:
        img_p_v = _fullpage_entry_fields(p)[0]
        stem_v = img_p_v.stem if isinstance(img_p_v, Path) else Path(str(img_p_v)).stem
        shared_val_keys.add(data.piece_key(stem_v))
        shared_val_work_keys.add(_fullpage_work_group_key(p))
    for p in fp_hw_va:
        img_p_v = _fullpage_entry_fields(p)[0]
        stem_v = img_p_v.stem if isinstance(img_p_v, Path) else Path(str(img_p_v)).stem
        shared_val_keys.add(data.piece_key(stem_v))
        shared_val_work_keys.add(_fullpage_work_group_key(p))

    if shared_val_keys or shared_val_work_keys:
        if st_tr:
            f_st = [p for p in st_tr if _strip_group_key(p[0].stem) not in shared_val_keys]
            if f_st:
                st_tr = f_st
        if hw_tr:
            f_hw = [p for p in hw_tr if _strip_group_key(p[0].stem) not in shared_val_keys]
            if f_hw:
                hw_tr = f_hw
        if fp_tr:
            f_fp = [
                p
                for p in fp_tr
                if data.piece_key(
                    (lambda _ip: _ip.stem if isinstance(_ip, Path) else Path(str(_ip)).stem)(
                        _fullpage_entry_fields(p)[0]
                    )
                )
                not in shared_val_keys
                and _fullpage_work_group_key(p) not in shared_val_work_keys
            ]
            if f_fp:
                fp_tr = f_fp

    prefetchers: List[AsyncThreadPrefetcher] = []
    strip_train_iter = None
    hw_strip_train_iter = None
    fullpage_train_iter = None
    strip_val_ds = None
    hw_strip_val_ds = None
    fullpage_val_ds = None
    fullpage_hw_val_ds = None
    clean_datasets_for_cache: List[Tuple[str, Any]] = []

    rism_style_dir = str(getattr(args, "rism_style_dir", "") or "").strip()
    rism_fda_prob = float(getattr(args, "rism_fda_prob", 0.0) or 0.0)
    rism_adain_prob = float(getattr(args, "rism_adain_prob", 0.0) or 0.0)
    rism_fda_beta = float(getattr(args, "rism_fda_beta", 0.02) or 0.02)
    rism_style_max_cached = int(getattr(args, "rism_style_max_cached", 256) or 256)
    rism_style_pool: Optional[RismStylePool] = None
    if rism_style_dir and (rism_fda_prob > 0.0 or rism_adain_prob > 0.0):
        rism_style_pool = RismStylePool(rism_style_dir, max_cached=rism_style_max_cached, seed=args.seed)
        print(
            f"[UniOMRv2 data] RismStylePool: {len(rism_style_pool)} cached refs from {rism_style_dir} "
            f"(fda_p={rism_fda_prob:.2f}, beta={rism_fda_beta:.3f}, adain_p={rism_adain_prob:.2f})",
            flush=True,
        )

    canonicalize_strips = bool(getattr(args, "canonicalize_strips", False))
    aug_curriculum_ramp = bool(getattr(args, "aug_curriculum_ramp", False))
    max_image_repeats = max(0, int(getattr(args, "max_image_repeats", 0)))
    fixed_hw_buckets = bool(getattr(args, "fixed_hw_buckets", False))
    bucketed_collate_fn: Any = (
        functools.partial(collate_uni_batch, fixed_hw_buckets=True, max_seq_len=args.max_seq_len)
        if fixed_hw_buckets
        else collate_uni_batch
    )
    st_train_ds: Optional[UniStripDataset] = None
    hw_train_ds: Optional[UniStripDataset] = None
    if st_tr or st_va:
        st_train_ds = UniStripDataset(
            st_tr,
            strip_height=args.strip_height,
            max_strip_width=args.max_strip_width,
            max_seq_len=args.max_seq_len,
            augment=args.augment,
            aug_prob=args.aug_prob,
            kind="strip",
            return_uint8=True,
            rism_style_pool=rism_style_pool,
            rism_fda_prob=rism_fda_prob,
            rism_adain_prob=rism_adain_prob,
            rism_fda_beta=rism_fda_beta,
            canonicalize_strips=canonicalize_strips,
            aug_curriculum_ramp=aug_curriculum_ramp,
            require_bekern_full_gt=require_bekern_full_gt,
        )
        if aug_curriculum_ramp:
            st_train_ds.set_aug_curriculum_step(float(init_step_frac))
        if st_tr:
            clean_datasets_for_cache.append((
                "printed_strips",
                UniStripDataset(
                    st_tr,
                    strip_height=args.strip_height,
                    max_strip_width=args.max_strip_width,
                    max_seq_len=args.max_seq_len,
                    augment=False,
                    kind="strip",
                    return_uint8=True,
                    canonicalize_strips=canonicalize_strips,
                ),
            ))
        strip_val_ds = UniStripDataset(
            st_va,
            strip_height=args.strip_height,
            max_strip_width=args.max_strip_width,
            max_seq_len=args.max_seq_len,
            augment=False,
            kind="strip",
            return_uint8=True,
            canonicalize_strips=canonicalize_strips,
        ) if st_va else None
        if prefetch_threads > 0 and args.num_workers == 0 and len(st_tr) > 0:
            pf = AsyncThreadPrefetcher(
                st_train_ds,
                batch_size=strip_batch_size,
                shuffle=True,
                pin_memory=False,  # Never pin_memory inside background threads on Windows WDDM
                max_workers=prefetch_threads,
                prefetch_batches=3,
                collate_fn=collate_uni_batch,
                seed=args.seed + 101 + int(start_step),
                fixed_hw_buckets=fixed_hw_buckets,
            )
            prefetchers.append(pf)
            strip_train_iter = pf
        elif len(st_tr) > 0:
            _st_nw = _strip_dl_num_workers(args.num_workers, args.curriculum)
            strip_train_iter = _infinite_loader(
                DataLoader(
                    st_train_ds,
                    batch_size=strip_batch_size,
                    shuffle=True,
                    collate_fn=bucketed_collate_fn,
                    **_linux_dl_kwargs(_st_nw, device, base_seed=args.seed + 101 + int(start_step)),
                )
            )
        print(f"[UniOMRv2 data] printed_strips: {len(st_tr)} train / {len(st_va)} val", flush=True)

    if hw_tr or hw_va:
        hw_train_ds = UniStripDataset(
            hw_tr,
            strip_height=args.strip_height,
            max_strip_width=args.max_strip_width,
            max_seq_len=args.max_seq_len,
            augment=args.augment,
            aug_prob=args.aug_prob,
            kind="hw_strip",
            return_uint8=True,
            rism_style_pool=rism_style_pool,
            rism_fda_prob=rism_fda_prob,
            rism_adain_prob=rism_adain_prob,
            rism_fda_beta=rism_fda_beta,
            canonicalize_strips=canonicalize_strips,
            aug_curriculum_ramp=aug_curriculum_ramp,
            require_bekern_full_gt=require_bekern_full_gt,
        )
        if aug_curriculum_ramp:
            hw_train_ds.set_aug_curriculum_step(float(init_step_frac))
        if hw_tr:
            clean_datasets_for_cache.append((
                "hw_strips",
                UniStripDataset(
                    hw_tr,
                    strip_height=args.strip_height,
                    max_strip_width=args.max_strip_width,
                    max_seq_len=args.max_seq_len,
                    augment=False,
                    kind="hw_strip",
                    return_uint8=True,
                    canonicalize_strips=canonicalize_strips,
                ),
            ))
        hw_strip_val_ds = UniStripDataset(
            hw_va,
            strip_height=args.strip_height,
            max_strip_width=args.max_strip_width,
            max_seq_len=args.max_seq_len,
            augment=False,
            kind="hw_strip",
            return_uint8=True,
            canonicalize_strips=canonicalize_strips,
        ) if hw_va else None
        if prefetch_threads > 0 and args.num_workers == 0 and len(hw_tr) > 0:
            pf = AsyncThreadPrefetcher(
                hw_train_ds,
                batch_size=strip_batch_size,
                shuffle=True,
                pin_memory=False,
                max_workers=prefetch_threads,
                prefetch_batches=3,
                collate_fn=collate_uni_batch,
                seed=args.seed + 202 + int(start_step),
                fixed_hw_buckets=fixed_hw_buckets,
            )
            prefetchers.append(pf)
            hw_strip_train_iter = pf
        elif len(hw_tr) > 0:
            _hw_nw = _strip_dl_num_workers(args.num_workers, args.curriculum)
            hw_strip_train_iter = _infinite_loader(
                DataLoader(
                    hw_train_ds,
                    batch_size=strip_batch_size,
                    shuffle=True,
                    collate_fn=bucketed_collate_fn,
                    **_linux_dl_kwargs(_hw_nw, device, base_seed=args.seed + 202 + int(start_step)),
                )
            )
        print(f"[UniOMRv2 data] hw_strips: {len(hw_tr)} train / {len(hw_va)} val", flush=True)

    fp_train_ds: Optional[UniFullPageDataset] = None
    fp_batch_sampler: Optional[MultiScaleBatchSampler] = None
    fp_strat_sampler: Optional[StratifiedFullPageSampler] = None
    jit_render_pool: Optional[Any] = None
    deficit_ctrl: Optional[Any] = None
    deficit_json_mtime: Optional[float] = None
    if fp_tr or fp_va or fp_hw_va:
        if bool(getattr(args, "dedup_offline_photos", False)) and len(fp_tr) > 0:
            fp_tr, _, _dedup_st = dedup_offline_photo_pairs(fp_tr)
            print(
                f"[UniOMRv2 dedup-offline-photos] rows={_dedup_st['rows_before']}->{_dedup_st['rows_after']} "
                f"dropped_photo_dups={_dedup_st['offline_photo_duplicates_dropped']} "
                f"reverted_to_clean={_dedup_st['offline_photo_rows_reverted_to_clean']} "
                f"orphan_kept={_dedup_st['orphan_offline_photo_rows_kept']} "
                f"neg_control={_dedup_st['neg_control_rows']}",
                flush=True,
            )
        prog_res_sched = parse_prog_res_schedule(getattr(args, "prog_res_schedule", ""))
        init_fp_max_dim = resolve_prog_res_dim(prog_res_sched, float(init_step_frac)) or int(args.fullpage_max_dim)
        if args.stratified_fullpage and len(fp_tr) > 0:
            strat_preset = getattr(args, "stratified_preset", None)
            if strat_preset is None:
                strat_preset = "v2" if bool(getattr(args, "split_archival_hw", False)) else "v1"
            strat_preset = str(strat_preset).strip().lower()
            if strat_preset in ("v2", "v3", "v4_hw70", "v5_iter16_24k", "v5_iter16b_24k", "v6_hw85", "v7_hw85_full", "v8_iter20_pure", "v9_iter23", "v10_iter24", "v11_iter26", "v12_iter28", "v13_iter29", "v14_iter30", "v15_iter38"):
                _planned_total_fp = int(getattr(args, "steps", 0)) * max(1, int(getattr(args, "batch_size", 1))) * max(1, int(getattr(args, "grad_accum", 1)))
                fp_strat_sampler: Optional[StratifiedFullPageSampler] = ArchivalStratifiedFullPageSampler(
                    fp_tr,
                    preset=strat_preset,
                    max_image_repeats=max_image_repeats,
                    max_run_epochs_per_bucket=getattr(args, "max_run_epochs_per_bucket", "0.0"),
                    planned_total_samples=_planned_total_fp,
                )
                if getattr(fp_strat_sampler, "run_epoch_capped_buckets", None):
                    _rec_str = {
                        k: f"{v[0]:.3f}->{v[1]:.3f}"
                        for k, v in fp_strat_sampler.run_epoch_capped_buckets.items()
                    }
                    print(
                        f"[UniOMRv2 data] max_run_epochs_per_bucket applied "
                        f"(planned_samples={_planned_total_fp}): {_rec_str}",
                        flush=True,
                    )
            else:
                fp_strat_sampler = StratifiedFullPageSampler(fp_tr, max_image_repeats=max_image_repeats)
            b_counts = fp_strat_sampler.bucket_counts()
            print(
                f"[UniOMRv2 data] fullpage_strata ({strat_preset})={b_counts} "
                f"weights={ {k: round(v, 3) for k, v in fp_strat_sampler.active_weights.items()} }",
                flush=True,
            )
            rep_stats = fp_strat_sampler.compute_repeat_stats()
            per_b_max = {
                k: f"{v['effective_max_repeats']}x"
                for k, v in rep_stats["per_bucket"].items()
            }
            print(
                f"[UniOMRv2 data] fullpage_repeat_stats: cap={rep_stats['max_image_repeats_cap']} "
                f"epoch={rep_stats['effective_epoch_size']}/{rep_stats['raw_epoch_size']} "
                f"max_repeats={rep_stats['effective_max_repeats']}x "
                f"(uncapped={rep_stats['uncapped_max_repeats']}x) per_bucket={per_b_max}",
                flush=True,
            )
            if rep_stats["capped_buckets"]:
                capped_summary = {
                    k: f"{v['uncapped_quota']}->{v['effective_quota']} ({v['uncapped_max_repeats']}x->{v['effective_max_repeats']}x)"
                    for k, v in rep_stats["capped_buckets"].items()
                }
                print(
                    f"[UniOMRv2 data] fullpage_repeat_cap applied (--max-image-repeats={max_image_repeats}): {capped_summary}",
                    flush=True,
                )
            elif max_image_repeats == 0 and int(rep_stats["uncapped_max_repeats"]) > 4:
                high_rep = {
                    k: f"{v['uncapped_max_repeats']}x"
                    for k, v in rep_stats["per_bucket"].items()
                    if int(v["uncapped_max_repeats"]) > 4
                }
                print(
                    f"[WARN] fullpage sampler has buckets exceeding VARIANCE.md §5.1 4x repeat cap: {high_rep} "
                    f"(pass --max-image-repeats 4 to enforce cap)",
                    flush=True,
                )
            cfg_weights = getattr(fp_strat_sampler, "raw_weights", {})
            for b_name, b_w in cfg_weights.items():
                if float(b_w) > 0.0 and int(b_counts.get(b_name, 0)) == 0:
                    print(
                        f"[WARN] stratified preset '{strat_preset}' bucket '{b_name}' has 0 samples "
                        f"(configured weight={float(b_w):.3f}); effective weights were renormalized!",
                        flush=True,
                    )
        else:
            fp_strat_sampler = None
        use_bekern_full_ds = bool(getattr(cfg, "bekern_full", False))
        _prose_only_ds = bool(getattr(args, "train_prose_head_only", False))
        _fp_ds_augment = False if _prose_only_ds else bool(args.augment)
        if _prose_only_ds and bool(args.augment):
            print(
                f"[UniOMRv2 prose-head-only] disabled geometric image warps on fp_train_ds "
                f"(multi_scale={bool(args.multi_scale)}, photometric_aug=True) to preserve exact prose_gt_boxes alignment",
                flush=True,
            )
        if bool(getattr(args, "online_jit_render", False)) and len(fp_tr) > 0 and not _prose_only_ds:
            from async_jit_renderer import AsyncJitRenderPool  # type: ignore

            _jit_cat = str(getattr(args, "online_jit_render_catalog", r"D:\tmp\symbolic_score_catalog_iter33.jsonl") or "")
            _jit_workers = int(getattr(args, "online_jit_render_workers", 2))
            _jit_qsize = int(getattr(args, "online_jit_render_queue_size", 48))
            _jit_prob = float(getattr(args, "online_jit_render_prob", 0.50))
            _jit_timeout_sec = float(getattr(args, "online_jit_render_timeout_sec", 40.0) or 40.0)
            _jit_v64_perturb = bool(getattr(args, "online_jit_v64_perturb", False))
            _jit_sym_perturb_prob = float(getattr(args, "online_jit_sym_perturb_prob", 0.0) or 0.0)
            _jit_cutmix_prob = float(getattr(args, "online_jit_cutmix_prob", 0.0) or 0.0)
            _jit_deficit_json = str(getattr(args, "online_jit_deficit_json", "") or "").strip()
            _deficit_pool_kwargs: Dict[str, Any] = {}
            if _jit_deficit_json and Path(_jit_deficit_json).is_file():
                from deficit_jit_controller import DeficitJitController  # type: ignore

                deficit_ctrl = DeficitJitController()
                deficit_ctrl.update_from_file(_jit_deficit_json)
                _deficit_pool_kwargs = deficit_ctrl.get_pool_kwargs()
                try:
                    deficit_json_mtime = float(Path(_jit_deficit_json).stat().st_mtime)
                except OSError:
                    deficit_json_mtime = None
            _jit_hwsim_sc_prob = float(getattr(args, "online_jit_hwsim_scorestroke_prob", 0.0) or 0.0)
            _jit_hwsim_sc_blend_raw = float(getattr(args, "online_jit_hwsim_scorestroke_blend", 0.0) or 0.0)
            _jit_hwsim_sc_blend = _jit_hwsim_sc_blend_raw if _jit_hwsim_sc_blend_raw > 0.0 else 0.35
            _jit_hwsim_jazz_prob = float(getattr(args, "online_jit_hwsim_jazz_prob", 0.0) or 0.0)
            _jit_hwsim_max_parts = int(getattr(args, "online_jit_hwsim_max_parts", 52) or 52)
            _jit_symbol_soup_prob = float(max(0.0, min(1.0, float(getattr(args, "online_jit_symbol_soup_prob", 0.0) or 0.0))))
            _jit_pool_extra: Dict[str, Any] = dict(_deficit_pool_kwargs)
            try:
                import inspect as _inspect_jit

                _ajr_params = _inspect_jit.signature(AsyncJitRenderPool.__init__).parameters
                if "hwsim_max_parts" in _ajr_params or any(
                    _p.kind == _inspect_jit.Parameter.VAR_KEYWORD for _p in _ajr_params.values()
                ):
                    _jit_pool_extra["hwsim_max_parts"] = _jit_hwsim_max_parts
                if "symbol_soup_prob" in _ajr_params or any(
                    _p.kind == _inspect_jit.Parameter.VAR_KEYWORD for _p in _ajr_params.values()
                ):
                    _jit_pool_extra["symbol_soup_prob"] = _jit_symbol_soup_prob
            except Exception:
                _jit_pool_extra["hwsim_max_parts"] = _jit_hwsim_max_parts
                _jit_pool_extra["symbol_soup_prob"] = _jit_symbol_soup_prob
            jit_render_pool = AsyncJitRenderPool(
                catalog_path=_jit_cat,
                n_workers=_jit_workers,
                max_queue_size=_jit_qsize,
                seed=int(args.seed),
                timeout_sec=_jit_timeout_sec,
                enable_v64_perturb=_jit_v64_perturb,
                sym_perturb_prob=_jit_sym_perturb_prob,
                cutmix_prob=_jit_cutmix_prob,
                hwsim_scorestroke_prob=_jit_hwsim_sc_prob,
                hwsim_scorestroke_blend=_jit_hwsim_sc_blend,
                hwsim_jazz_leadsheet_prob=_jit_hwsim_jazz_prob,
                **_jit_pool_extra,
            ).start()
            print(
                f"[UniOMRv2 online-jit-render] enabled: workers={_jit_workers} queue_size={_jit_qsize} "
                f"prob={_jit_prob:.2f} timeout_sec={_jit_timeout_sec:.1f} v64_perturb={_jit_v64_perturb} sym_perturb={_jit_sym_perturb_prob:.2f} "
                f"cutmix={_jit_cutmix_prob:.2f} hwsim_sc={_jit_hwsim_sc_prob:.2f}/{_jit_hwsim_sc_blend:.2f} "
                f"hwsim_jazz={_jit_hwsim_jazz_prob:.2f} hwsim_max_parts={_jit_hwsim_max_parts} symbol_soup={_jit_symbol_soup_prob:.3f} deficit_json={_jit_deficit_json or 'none'} "
                f"deficit_loaded={bool(_deficit_pool_kwargs)} catalog={_jit_cat}",
                flush=True,
            )
        fp_train_ds = UniFullPageDataset(
            fp_tr,
            fullpage_max_dim=init_fp_max_dim,
            max_seq_len=args.max_seq_len,
            augment=_fp_ds_augment,
            aug_prob=args.aug_prob,
            multi_scale=args.multi_scale,
            return_uint8=True,
            rism_style_pool=rism_style_pool,
            rism_fda_prob=rism_fda_prob,
            rism_adain_prob=rism_adain_prob,
            rism_fda_beta=rism_fda_beta,
            bekern_full=use_bekern_full_ds,
            real_hw_photo_aug_prob=getattr(args, "real_hw_photo_aug_prob", None),
            aug_curriculum_ramp=aug_curriculum_ramp,
            # fp_pairs was already strictly filtered above; skip duplicate 16.8k disk re-scan
            require_bekern_full_gt=False,
            real_substrate_dir=str(getattr(args, "real_substrate_dir", "") or "") or None,
            real_substrate_prob=float(getattr(args, "real_substrate_prob", 0.0) or 0.0),
            auto_photo_balance=bool(getattr(args, "auto_photo_balance", True)),
            online_rust_degrade=bool(getattr(args, "online_rust_degrade", False)),
            online_rust_degrade_prob=float(getattr(args, "online_rust_degrade_prob", 0.65)),
            online_rust_degrade_real_prob=float(getattr(args, "online_rust_degrade_real_prob", 0.50)),
            online_rust_degrade_bin=str(getattr(args, "online_rust_degrade_bin", "") or "") or None,
            online_rust_degrade_seed=int(getattr(args, "seed", 42)),
            online_rust_degrade_profile_mix=str(getattr(args, "online_rust_degrade_profile_mix", "variance_v4") or ""),
            real_sheet_jit_mode=str(getattr(args, "real_sheet_jit_mode", "camera_only") or "camera_only"),
            real_sheet_jit_strength=float(getattr(args, "real_sheet_jit_strength", 0.40)),
            dedup_offline_photos=bool(getattr(args, "dedup_offline_photos", False)),
            online_jit_render_pool=jit_render_pool,
            online_jit_render_prob=float(getattr(args, "online_jit_render_prob", 0.50)),
            enable_g6_visual_aug=bool(getattr(args, "enable_g6_visual_aug", False)),
            enable_g9_loader_parity=bool(getattr(args, "enable_g9_loader_parity", False)),
            load_paired_images=bool(getattr(args, "load_paired_images", False)),
            gear2_cotrain_prob=float(getattr(args, "gear2_cotrain_prob", 0.0) or 0.0),
        )
        if fp_train_ds.online_rust_degrade:
            _rd_pool = fp_train_ds._get_rust_degrade_pool()
            if hasattr(_rd_pool, "_build_cmd"):
                _rd_cmd = list(_rd_pool._build_cmd(profile_mix=fp_train_ds.online_rust_degrade_profile_mix or None))
                if "--cpu" not in _rd_cmd or "--gpu" in _rd_cmd:
                    raise RuntimeError(
                        f"[Gate 1.5 online-rust-degrade] RustPhotoDegradeWorkerPool MUST pass --cpu and never --gpu "
                        f"(got cmd={_rd_cmd})"
                    )
            print(
                f"[UniOMRv2 online-rust-degrade] enabled: prob={fp_train_ds.online_rust_degrade_prob:.2f} "
                f"real_prob={fp_train_ds.online_rust_degrade_real_prob:.2f} "
                f"profile_mix={fp_train_ds.online_rust_degrade_profile_mix or 'single'} "
                f"real_mode={fp_train_ds.real_sheet_jit_mode} "
                f"real_strength={fp_train_ds.real_sheet_jit_strength:.2f} "
                f"seed={fp_train_ds.online_rust_degrade_seed} bin={fp_train_ds.online_rust_degrade_bin}",
                flush=True,
            )
        print(
            f"[UniOMRv2 photo-balance] auto={fp_train_ds.auto_photo_balance} "
            f"target_aug_prob={args.aug_prob:.3f} offline_photo_frac={fp_train_ds.offline_photo_frac:.3f} "
            f"per_domain={ {k: round(v, 3) for k, v in sorted(fp_train_ds.domain_offline_photo_frac.items())} }",
            flush=True,
        )
        if aug_curriculum_ramp:
            init_aug_st = fp_train_ds.set_aug_curriculum_step(float(init_step_frac))
            print(
                f"[UniOMRv2 aug-ramp] enabled (VARIANCE.md §4.4): init step_frac={init_aug_st['step_frac']:.3f} "
                f"severity={init_aug_st['severity']:.3f} aug_prob={init_aug_st['aug_prob']:.3f} "
                f"clean_frac={init_aug_st['clean_frac']:.3f}",
                flush=True,
            )
        if fp_tr:
            clean_datasets_for_cache.append((
                "fullpage",
                UniFullPageDataset(
                    fp_tr,
                    fullpage_max_dim=args.fullpage_max_dim,
                    max_seq_len=args.max_seq_len,
                    augment=False,
                    return_uint8=True,
                    bekern_full=use_bekern_full_ds,
                ),
            ))
        fullpage_val_ds = UniFullPageDataset(
            fp_va,
            fullpage_max_dim=args.fullpage_max_dim,
            max_seq_len=args.max_seq_len,
            augment=False,
            return_uint8=True,
            bekern_full=use_bekern_full_ds,
        ) if fp_va else None
        fullpage_hw_val_ds = UniFullPageDataset(
            fp_hw_va,
            fullpage_max_dim=args.fullpage_max_dim,
            max_seq_len=args.max_seq_len,
            augment=False,
            return_uint8=True,
            bekern_full=use_bekern_full_ds,
        ) if fp_hw_va else None
        fp_collate_fn: Any = bucketed_collate_fn
        dyn_bs_max = int(getattr(args, "dynamic_bs_max", 0) or 0)
        if prefetch_threads > 0 and args.num_workers == 0 and len(fp_tr) > 0:
            if dyn_bs_max > 1:
                eff_fp_bs = max(1, int(args.batch_size)) * max(1, int(args.grad_accum))
                pf: AsyncThreadPrefetcher = Dynamic2DBatchPrefetcher(
                    fp_train_ds,
                    max_batch_size=dyn_bs_max,
                    target_eff_bs=eff_fp_bs,
                    max_batch_bytes=int(getattr(args, "dynamic_bs_max_bytes", 14000) or 14000),
                    shuffle=True,
                    pin_memory=False,
                    max_workers=prefetch_threads,
                    prefetch_batches=3,
                    collate_fn=collate_uni_batch,
                    seed=args.seed + 303 + int(start_step),
                    stratified_sampler=fp_strat_sampler,
                    fixed_hw_buckets=fixed_hw_buckets,
                )
                print(
                    f"[UniOMRv2 data] Dynamic2DBatchPrefetcher enabled: B in 1..{dyn_bs_max}, "
                    f"target_eff_bs={eff_fp_bs}, max_batch_bytes={int(getattr(args, 'dynamic_bs_max_bytes', 14000) or 14000)}",
                    flush=True,
                )
            else:
                pf = AsyncThreadPrefetcher(
                    fp_train_ds,
                    batch_size=args.batch_size,
                    shuffle=True,
                    pin_memory=False,
                    max_workers=prefetch_threads,
                    prefetch_batches=3,
                    collate_fn=collate_uni_batch,
                    seed=args.seed + 303 + int(start_step),
                    stratified_sampler=fp_strat_sampler,
                    fixed_hw_buckets=fixed_hw_buckets,
                )
            prefetchers.append(pf)
            fullpage_train_iter = pf
        elif args.multi_scale and len(fp_tr) > 0:
            fp_batch_sampler = MultiScaleBatchSampler(
                num_samples=len(fp_train_ds),
                batch_size=args.batch_size,
                base_dim=init_fp_max_dim,
                shuffle=True,
                seed=args.seed + 303 + int(start_step),
                stratified_sampler=fp_strat_sampler,
                aspect_len_buckets=fp_train_ds,
                fixed_hw_buckets=fixed_hw_buckets,
            )
            fullpage_train_iter = _infinite_loader(
                DataLoader(
                    fp_train_ds,
                    batch_sampler=fp_batch_sampler,
                    collate_fn=fp_collate_fn,
                    **_linux_dl_kwargs(args.num_workers, device, base_seed=args.seed + 303 + int(start_step)),
                )
            )
        elif len(fp_tr) > 0:
            if fp_strat_sampler is not None:
                fullpage_train_iter = _infinite_loader(
                    DataLoader(
                        fp_train_ds,
                        batch_size=args.batch_size,
                        sampler=_StratifiedEpochSampler(fp_strat_sampler, seed=args.seed + 303 + int(start_step)),
                        shuffle=False,
                        collate_fn=fp_collate_fn,
                        **_linux_dl_kwargs(args.num_workers, device, base_seed=args.seed + 303 + int(start_step)),
                    )
                )
            else:
                fullpage_train_iter = _infinite_loader(
                    DataLoader(
                        fp_train_ds,
                        batch_size=args.batch_size,
                        shuffle=True,
                        collate_fn=fp_collate_fn,
                        **_linux_dl_kwargs(args.num_workers, device, base_seed=args.seed + 303 + int(start_step)),
                    )
                )
        hw_val_note = f" / {len(fp_hw_va)} real_hw_val" if fp_hw_va else ""
        print(f"[UniOMRv2 data] fullpage: {len(fp_tr)} train / {len(fp_va)} val{hw_val_note}", flush=True)

    return {
        "strip_train_iter": strip_train_iter,
        "hw_strip_train_iter": hw_strip_train_iter,
        "fullpage_train_iter": fullpage_train_iter,
        "st_train_ds": st_train_ds,
        "hw_train_ds": hw_train_ds,
        "fp_train_ds": fp_train_ds,
        "fp_batch_sampler": fp_batch_sampler,
        "fp_strat_sampler": fp_strat_sampler,
        "strip_val_ds": strip_val_ds,
        "hw_strip_val_ds": hw_strip_val_ds,
        "fullpage_val_ds": fullpage_val_ds,
        "fullpage_hw_val_ds": fullpage_hw_val_ds,
        "prefetchers": prefetchers,
        "jit_render_pool": jit_render_pool,
        "deficit_ctrl": deficit_ctrl,
        "deficit_json_mtime": deficit_json_mtime,
        "clean_datasets_for_cache": clean_datasets_for_cache,
    }


def _compute_empty_cache_threshold_bytes(
    device: torch.device,
    platform: Optional[str] = None,
    total_memory_bytes: Optional[int] = None,
) -> int:
    """Return periodic ``torch.cuda.empty_cache()`` threshold (Windows WDDM only; 0 on Linux)."""
    plat = sys.platform if platform is None else str(platform)
    if device.type != "cuda" or plat != "win32":
        return 0
    if total_memory_bytes is None:
        total_memory_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    return int(0.86 * int(total_memory_bytes))


def _fullpage_eval_batch_cap(
    device: torch.device,
    eval_batch_size: int,
    total_memory_bytes: Optional[int] = None,
) -> int:
    """Scale full-page eval batch cap by GPU VRAM (8 on >=70GB, 4 on >=32GB, 2 on <32GB)."""
    cap = 2
    if device.type == "cuda":
        if total_memory_bytes is None:
            total_memory_bytes = int(torch.cuda.get_device_properties(device).total_memory)
        vram_gb = float(total_memory_bytes) / float(1024 ** 3)
        if vram_gb >= 70.0:
            cap = 8
        elif vram_gb >= 32.0:
            cap = 4
    return min(max(1, int(eval_batch_size)), cap)


def _maybe_compile_v2_model(
    model: UniOMRv2Net,
    *,
    enabled: bool,
    mode: str,
    device: torch.device,
    fixed_hw_buckets: bool = True,
) -> int:
    """Opt-in in-place submodule ``torch.compile`` for Linux CUDA (Colab A100/H100).

    Uses ``nn.Module.compile(...)`` on backbone + encoder/decoder/head submodules so
    ``model.state_dict()`` keys keep zero ``_orig_mod.`` prefix and ``GPUEmaShadow`` /
    ``QATInt4ControllerV2`` / checkpoint save+resume stay 100% unchanged.
    Safely no-ops on Windows (no Triton) and CPU.
    """
    if not enabled:
        return 0
    if device.type != "cuda":
        print("[UniOMRv2 compile] skipped (--torch-compile requires CUDA device)", flush=True)
        return 0
    if sys.platform.startswith("win"):
        print("[UniOMRv2 compile] skipped on Windows (Linux CUDA A100/H100 only)", flush=True)
        return 0
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        torch._dynamo.config.recompile_limit = max(int(torch._dynamo.config.recompile_limit), 96)
        if hasattr(torch._dynamo.config, "cache_size_limit"):
            torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 96)
        if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
            torch._dynamo.config.accumulated_recompile_limit = max(
                int(torch._dynamo.config.accumulated_recompile_limit), 512
            )
    compiled = 0
    backbone_dynamic = not bool(fixed_hw_buckets)
    if model.backbone is not None:
        model.backbone.compile(dynamic=backbone_dynamic, mode=str(mode))
        compiled += 1
    targets: List[nn.Module] = []
    if getattr(model.encoder, "axial_layers", None) is not None:
        targets.extend(list(model.encoder.axial_layers))
    if getattr(model.encoder, "global_layers", None) is not None:
        targets.extend(list(model.encoder.global_layers))
    targets.extend(list(model.dec_layers))
    if getattr(model.encoder, "patch_merger", None) is not None:
        targets.append(model.encoder.patch_merger)
    if getattr(model, "stroke_hog_head", None) is not None:
        targets.append(model.stroke_hog_head)
    if getattr(model, "staff_seg_head", None) is not None:
        targets.append(model.staff_seg_head)
    if getattr(model, "deepstack_fusions", None) is not None:
        targets.extend(list(model.deepstack_fusions))
    if getattr(model, "mtp_heads", None) is not None:
        targets.extend(list(model.mtp_heads))
    bd3_head = getattr(model, "bd3_repair_head", None)
    if bd3_head is not None and getattr(bd3_head, "layers", None) is not None:
        targets.extend(list(bd3_head.layers))
    for sub in targets:
        sub.compile(dynamic=True, mode=str(mode))
        compiled += 1
    print(
        f"[UniOMRv2 compile] enabled in-place torch.compile("
        f"backbone_dynamic={backbone_dynamic}, others_dynamic=True, mode={mode!r}) "
        f"on {compiled} submodules",
        flush=True,
    )
    return compiled


def _configure_cuda_sdp_backends(
    device: torch.device,
    *,
    no_cudnn: bool = False,
    platform: Optional[str] = None,
    cc_major: Optional[int] = None,
) -> Dict[str, Any]:
    """Configure CUDA SDPA backend enablement and Hopper global priority order."""
    plat = sys.platform if platform is None else str(platform)
    if cc_major is None:
        cc_major, _ = torch.cuda.get_device_capability(device)
    _is_linux_hopper = (plat != "win32") and (int(cc_major) >= 9) and (not bool(no_cudnn))
    _is_linux_ampere_plus = (plat != "win32") and (int(cc_major) >= 8)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(_is_linux_hopper)
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(_is_linux_ampere_plus)
    if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    new_order: Optional[List[int]] = None
    if (
        _is_linux_hopper
        and hasattr(torch._C, "_set_sdp_priority_order")
        and hasattr(torch._C, "_get_sdp_priority_order")
    ):
        from torch.nn.attention import SDPBackend

        cur_order = list(torch._C._get_sdp_priority_order())
        preferred = [
            int(SDPBackend.CUDNN_ATTENTION.value),
            int(SDPBackend.FLASH_ATTENTION.value),
            int(SDPBackend.EFFICIENT_ATTENTION.value),
            int(SDPBackend.MATH.value),
        ]
        new_order = [v for v in preferred if v in cur_order] + [x for x in cur_order if x not in preferred]
        torch._C._set_sdp_priority_order(new_order)
    return {
        "is_linux_hopper": _is_linux_hopper,
        "is_linux_ampere_plus": _is_linux_ampere_plus,
        "priority_order": new_order,
    }


def _resolve_hpo_split_iter30(
    fp_strat_sampler: Optional[Any],
    stratified_preset: Optional[str] = None,
) -> bool:
    """Derive ``split_iter30_buckets`` from the active stratified sampler or ``--stratified-preset``."""
    if fp_strat_sampler is not None:
        if hasattr(fp_strat_sampler, "split_iter30_buckets"):
            return bool(fp_strat_sampler.split_iter30_buckets)
        preset_s = str(getattr(fp_strat_sampler, "preset", "") or "").strip().lower()
        if preset_s:
            return preset_s == "v14_iter30" or (
                preset_s.startswith("v")
                and len(preset_s) >= 3
                and preset_s[1:3].isdigit()
                and int(preset_s[1:3]) >= 14
            )
        rw = getattr(fp_strat_sampler, "raw_weights", None) or getattr(fp_strat_sampler, "active_weights", None) or {}
        return "synth_hw_8plus" in rw
    preset_arg = str(stratified_preset or "").strip().lower()
    if preset_arg:
        return preset_arg == "v14_iter30" or (
            preset_arg.startswith("v")
            and len(preset_arg) >= 3
            and preset_arg[1:3].isdigit()
            and int(preset_arg[1:3]) >= 14
        )
    return True


def _build_online_hpo_val_slice(
    fullpage_val_ds: Optional[UniFullPageDataset],
    fullpage_hw_val_ds: Optional[UniFullPageDataset] = None,
    max_pages: int = 64,
    *,
    split_iter30_buckets: bool = True,
    split_real_hw_staves: bool = False,
) -> List[Tuple[UniFullPageDataset, int, str]]:
    """Build a deterministic fixed stratified quarantined val slice (<= 64 pages, zero NorthStar leakage)."""
    cap = max(1, int(max_pages))
    by_bucket: Dict[str, List[Tuple[UniFullPageDataset, int, str]]] = {}
    for ds in (fullpage_val_ds, fullpage_hw_val_ds):
        if ds is None:
            continue
        pairs = getattr(ds, "pairs", None) or []
        for idx, entry in enumerate(pairs):
            img_p, dom, beks, eng, tier, n_st, _ = _fullpage_entry_fields(entry)
            bname = classify_fullpage_bucket_v2(
                img_p,
                dom,
                split_archival_hw=True,
                support_v3_buckets=True,
                split_synth_hw_staves=True,
                fold_printed_to_legacy=True,
                fold_stitched_to_archival=True,
                beks=beks,
                split_iter24_buckets=True,
                split_iter28_buckets=True,
                split_iter29_buckets=True,
                split_iter30_buckets=bool(split_iter30_buckets),
                split_real_hw_staves=bool(split_real_hw_staves),
                engraver=eng,
                tier=tier,
                n_staves=n_st,
            )
            by_bucket.setdefault(bname, []).append((ds, idx, bname))

    selected: List[Tuple[UniFullPageDataset, int, str]] = []
    bucket_order = sorted(by_bucket.keys())
    cursors = {b: 0 for b in bucket_order}
    while len(selected) < cap and bucket_order:
        progressed = False
        for b in bucket_order:
            items = by_bucket[b]
            c = cursors[b]
            if c < len(items):
                selected.append(items[c])
                cursors[b] = c + 1
                progressed = True
                if len(selected) >= cap:
                    break
        if not progressed:
            break
    return selected


def _eval_online_hpo_val_losses(
    model: UniOMRv2Net,
    val_slice: Sequence[Tuple[UniFullPageDataset, int, str]],
    *,
    device: torch.device,
    use_bf16: bool = False,
    return_photo_split: bool = False,
    return_bucket_counts: bool = False,
) -> Any:
    """Compute fast teacher-forced CE val loss overall and per bucket on a fixed <=64p val slice."""
    if not val_slice:
        if return_photo_split and return_bucket_counts:
            return (float("nan"), {}, None, None, {})
        if return_photo_split:
            return (float("nan"), {}, None, None)
        if return_bucket_counts:
            return (float("nan"), {}, {})
        return (float("nan"), {})
    was_training = model.training
    pad_id = int(model.cfg.resolved_pad_id())
    is_bekern_full = bool(getattr(model.cfg, "bekern_full", False))
    bucket_sums: Dict[str, float] = {}
    bucket_counts: Dict[str, int] = {}
    clean_sum = 0.0
    clean_n = 0
    photo_sum = 0.0
    photo_n = 0
    total_loss = 0.0
    total_n = 0
    _photo_markers = ("photo", "degrad", "camera", "phone", "rwp", "als", "hwm", "archival", "scan", "cam_")
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else contextlib.nullcontext()
    )
    try:
        model.eval()
        with torch.no_grad():
            for ds, idx, bname in val_slice:
                item = ds[idx]
                img_t = item["image"]
                seq_t = item["seq"]
                if not isinstance(img_t, torch.Tensor) or not isinstance(seq_t, torch.Tensor):
                    continue
                if int(seq_t.numel()) < 2:
                    continue
                images = _images_to_device_float(img_t.unsqueeze(0), device)
                seq = seq_t.unsqueeze(0).to(device=device, dtype=torch.long)
                tgt_in = seq[:, :-1]
                tgt_out = seq[:, 1:]
                with amp_ctx:
                    out = model(images, tgt_in, return_aux=False, return_mtp=False)
                    logits = out["logits"]
                v_sz = int(logits.shape[-1])
                if v_sz <= 0:
                    continue
                dead_ids = _get_dead_token_ids(v_sz, pad_id, is_bekern_full=is_bekern_full)
                dead_col = torch.zeros(v_sz, dtype=torch.bool, device=logits.device)
                if dead_ids:
                    dead_col[list(dead_ids)] = True
                sup_bv = dead_col.unsqueeze(0)
                safe_t = tgt_out.clamp(min=0, max=max(0, v_sz - 1))

                use_layer_ce = is_bekern_full or (
                    item.get("layer_mask") is not None and bekern_full.is_bekern_full_vocab_size(v_sz)
                )
                if use_layer_ce:
                    post_ps_out: Optional[torch.Tensor] = None
                    eff_close_ps_idx: Optional[torch.Tensor] = None
                    if tgt_out.shape[1] > 0:
                        is_ps_close = tgt_out == bekern_full.PREV_STATE_CLOSE_ID
                        has_ps_close = is_ps_close.any(dim=1)
                        eff_close_ps_idx = torch.where(
                            has_ps_close,
                            is_ps_close.to(torch.long).argmax(dim=1),
                            torch.full((int(tgt_out.shape[0]),), -1, device=tgt_out.device, dtype=torch.long),
                        )
                        pos_out = torch.arange(
                            int(tgt_out.shape[1]), device=tgt_out.device, dtype=torch.long
                        ).unsqueeze(0)
                        post_ps_out = pos_out > eff_close_ps_idx.unsqueeze(1)
                    if item.get("layer_mask") is not None:
                        eff_layer_masks = torch.tensor(
                            [int(item["layer_mask"])], device=tgt_out.device, dtype=torch.long
                        )
                    else:
                        bv = str(item.get("bekern_version", "") or "").strip().lower()
                        default_bits = bekern_full.SCHEMA_LAYER_BITS.get(
                            bv, bekern_full.SCHEMA_LAYER_BITS["v2a"]
                        )
                        eff_layer_masks = torch.tensor(
                            [int(default_bits)], device=tgt_out.device, dtype=torch.long
                        )
                        if tgt_out.shape[1] > 0:
                            if eff_close_ps_idx is not None:
                                schema_pos = (eff_close_ps_idx + 1).clamp(min=0, max=tgt_out.shape[1] - 1)
                                first_toks = tgt_out.gather(1, schema_pos.unsqueeze(1)).squeeze(1)
                            else:
                                first_toks = tgt_out[:, 0]
                            for s_tok, s_bits in bekern_full.SCHEMA_TOKEN_TO_BITS.items():
                                s_tid = bekern_full.FULL_TOKEN_TO_ID[s_tok]
                                eff_layer_masks = torch.where(
                                    first_toks == s_tid,
                                    torch.full_like(eff_layer_masks, s_bits),
                                    eff_layer_masks,
                                )
                    valid_bt, l_sup = bekern_full.build_layer_ce_masks(
                        tgt_out, eff_layer_masks, vocab_size=v_sz
                    )
                    if post_ps_out is not None:
                        valid_bt = valid_bt & post_ps_out
                    sup_bv = sup_bv | l_sup
                else:
                    valid_bt = (tgt_out != pad_id) & (tgt_out >= 0) & (tgt_out < v_sz)

                if bool(item.get("mask_expressive_ce", False)):
                    expr_col = _get_expr_ce_mask_col(v_sz, logits.device)
                    valid_bt = valid_bt & (~expr_col[safe_t])
                    sup_bv = sup_bv | expr_col.unsqueeze(0)

                valid_bt = valid_bt & (~dead_col[safe_t])
                if not bool(valid_bt.any()):
                    continue
                masked_logits = logits.float().masked_fill(sup_bv.unsqueeze(1), -1e30)
                masked_tgt = torch.where(valid_bt, tgt_out, torch.full_like(tgt_out, pad_id))
                ce = F.cross_entropy(
                    masked_logits.reshape(-1, v_sz),
                    masked_tgt.reshape(-1),
                    ignore_index=pad_id,
                )
                ce_val = float(ce.item())
                if math.isfinite(ce_val):
                    total_loss += ce_val
                    total_n += 1
                    bucket_sums[bname] = bucket_sums.get(bname, 0.0) + ce_val
                    bucket_counts[bname] = bucket_counts.get(bname, 0) + 1
                    if return_photo_split:
                        pairs = getattr(ds, "pairs", None) or []
                        ent = pairs[idx] if 0 <= idx < len(pairs) else None
                        is_photo = False
                        if isinstance(ent, dict):
                            cap_s = str(ent.get("capture", "")).lower()
                            if (
                                cap_s in ("photo", "camera", "phone", "degraded", "scan", "mobile")
                                or bool(ent.get("degraded", False))
                                or bool(ent.get("photo", False))
                            ):
                                is_photo = True
                            else:
                                meta_s = f"{ent.get('image', '')} {ent.get('domain', '')} {bname}".lower()
                                is_photo = any(m in meta_s for m in _photo_markers)
                        else:
                            img_s = str(ent[0]) if (isinstance(ent, (list, tuple)) and len(ent) > 0) else ""
                            dom_s = str(ent[2]) if (isinstance(ent, (list, tuple)) and len(ent) > 2) else ""
                            meta_s = f"{img_s} {dom_s} {bname}".lower()
                            is_photo = any(m in meta_s for m in _photo_markers)
                        if is_photo:
                            photo_sum += ce_val
                            photo_n += 1
                        else:
                            clean_sum += ce_val
                            clean_n += 1
    finally:
        model.train(was_training)
    if total_n <= 0:
        if return_photo_split and return_bucket_counts:
            return (float("nan"), {}, None, None, {})
        if return_photo_split:
            return (float("nan"), {}, None, None)
        if return_bucket_counts:
            return (float("nan"), {}, {})
        return (float("nan"), {})
    per_bucket = {
        b: float(bucket_sums[b] / max(1, bucket_counts[b]))
        for b in bucket_sums
    }
    overall = float(total_loss / total_n)
    if return_photo_split:
        clean_vl = float(clean_sum / clean_n) if clean_n > 0 else None
        photo_vl = float(photo_sum / photo_n) if photo_n > 0 else None
        if return_bucket_counts:
            return overall, per_bucket, clean_vl, photo_vl, dict(bucket_counts)
        return overall, per_bucket, clean_vl, photo_vl
    if return_bucket_counts:
        return overall, per_bucket, dict(bucket_counts)
    return overall, per_bucket


def resolve_stream_telemetry_path(
    stream_telemetry_path: Optional[str],
    out_dir: Optional[Union[str, Path]],
    *,
    dry_run: bool = False,
) -> Optional[Path]:
    """Resolve G10 live stream telemetry JSONL output path.

    - Explicit `"none"` / `""` (or `"off"`/`"false"`/`"null"`) disables telemetry.
    - Explicit non-empty path is always respected.
    - Default (`None`): `<out_dir>/stream_variance_telemetry.jsonl` when `out_dir` is set and not `dry_run`.
    """
    if stream_telemetry_path is not None:
        raw = str(stream_telemetry_path).strip()
        if raw == "" or raw.lower() in ("none", "off", "false", "null"):
            return None
        return Path(raw)
    if out_dir is not None and not dry_run:
        return Path(out_dir) / "stream_variance_telemetry.jsonl"
    return None


def record_batch_stream_telemetry(
    telemetry: Optional[StreamVarianceTelemetry],
    *,
    step: int,
    sample_ids: Sequence[str],
    domains: Sequence[str],
    batch_meta: Optional[Sequence[Optional[Mapping[str, Any]]]] = None,
) -> int:
    """Record every sample in a training batch into `StreamVarianceTelemetry` (<0.1 ms/sample)."""
    if telemetry is None:
        return 0
    n = max(
        len(sample_ids),
        len(domains),
        len(batch_meta) if batch_meta is not None else 0,
    )
    _clean_profiles = {"", "clean", "none", "identity", "raw", "clean_anchor", "clean_for_degrade"}
    step_i = int(step)
    for i in range(n):
        sid = str(sample_ids[i]) if i < len(sample_ids) else ""
        dom = str(domains[i]) if i < len(domains) else ""
        meta = (
            batch_meta[i]
            if (batch_meta is not None and i < len(batch_meta) and isinstance(batch_meta[i], Mapping))
            else None
        )
        if meta is not None:
            degrade_applied = meta.get("degrade_applied")
            is_photo: Optional[bool] = (
                bool(degrade_applied)
                if degrade_applied is not None
                else (bool(meta["is_photo"]) if meta.get("is_photo") is not None else None)
            )
            cap_prof = meta.get("capture_profile")
            if is_photo is True and (
                cap_prof is None or str(cap_prof).strip().lower() in _clean_profiles
            ):
                cap_prof = "degraded"
            elif cap_prof is None:
                cap_prof = "degraded" if is_photo else "clean"
            uid = str(sid or meta.get("work_id") or meta.get("source_stem") or "")
            renderer = str(meta.get("jit_engine") or meta.get("renderer") or "disk")
            source = str(meta.get("source") or dom or "")
            telemetry.record(
                step=step_i,
                source=source,
                renderer=renderer,
                jit_fallback=bool(meta.get("jit_fallback", False)),
                var10=meta.get("var10"),
                micro_v6=meta.get("micro_v6"),
                capture_profile=str(cap_prof),
                jpeg_q=meta.get("jpeg_q"),
                staff_space_px=meta.get("staff_space_px"),
                sample_uid=uid,
                is_photo=is_photo,
            )
        else:
            telemetry.record(
                step=step_i,
                source=dom or "unknown",
                renderer="disk",
                jit_fallback=False,
                capture_profile="clean",
                sample_uid=sid,
                is_photo=False,
            )
    return n


def resolve_stream_telemetry_epoch_size(
    fp_strat_sampler: Optional[Any],
    fp_train_ds: Optional[Any] = None,
) -> int:
    """Return the full-page micro-epoch sample count at which G10 per-epoch repeat counters reset."""
    if fp_strat_sampler is not None:
        es = int(
            getattr(fp_strat_sampler, "epoch_size", 0)
            or getattr(fp_strat_sampler, "raw_epoch_size", 0)
            or 0
        )
        if es > 0:
            return es
    if fp_train_ds is not None:
        try:
            n = int(len(fp_train_ds))
            if n > 0:
                return n
        except Exception:
            pass
    return 0


def format_stream_telemetry_summary(summary: Mapping[str, Any], *, step: int) -> str:
    """Format a concise G10 live stream telemetry summary log line."""
    tot = int(summary.get("total_samples", 0))
    win = int(summary.get("window_samples", 0))
    emitted = int(summary.get("emitted_samples", 0))
    fb_rate = float(summary.get("jit_fallback_rate", 0.0))
    p_eff = float(summary.get("p_eff", 0.0))
    rep_viol = int(summary.get("repeat_cap_violations", 0))
    max_rep = int(summary.get("max_repeat_count", 0))
    dead = list(summary.get("dead_knobs", []) or [])
    knob_h = summary.get("knob_entropy") or {}
    gates = summary.get("gates") or {}
    g10_pass = bool(gates.get("g10_pass", True))
    if dead:
        dead_str = ",".join(f"{k}(H={float(knob_h.get(k, 0.0)):.3f})" for k in dead)
    else:
        dead_str = "none"
    return (
        f"[UniOMRv2 stream-telemetry @ step {int(step)}] g10={'PASS' if g10_pass else 'FAIL'} | "
        f"samples={tot} (win={win}, emitted={emitted}) | "
        f"jit_fallback_rate={fb_rate:.4f} | p_eff={p_eff:.4f} | "
        f"repeat_cap_violations={rep_viol} (max_repeat={max_rep}) | "
        f"dead_knobs={dead_str}"
    )


def maybe_log_stream_telemetry(
    telemetry: Optional[StreamVarianceTelemetry],
    *,
    step: int,
    interval: int,
    force: bool = False,
) -> Optional[Dict[str, Any]]:
    """Flush and log live G10 stream telemetry summary every `interval` steps (or when `force=True`)."""
    if telemetry is None:
        return None
    if force or (interval > 0 and step > 0 and (step % interval == 0)):
        telemetry.flush()
        snap = telemetry.summary()
        print(format_stream_telemetry_summary(snap, step=step), flush=True)
        return snap
    return None


def run_train_v2(args: argparse.Namespace) -> Dict[str, Any]:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        if (
            sys.platform == "win32"
            and (bool(getattr(args, "channels_last", False)) or bool(getattr(args, "multi_scale", False)))
            and not bool(getattr(args, "no_cudnn", False))
        ):
            print(
                "[WARN Windows cuDNN 9.10 trap] variable (H, W) multi-scale or --channels-last with cuDNN "
                "enabled on Windows causes ~33.3x plan-recompilation stalls; "
                "forcing torch.backends.cudnn.enabled = False (--no-cudnn).",
                flush=True,
            )
            args.no_cudnn = True
        if bool(getattr(args, "no_cudnn", False)):
            torch.backends.cudnn.enabled = False
        elif sys.platform != "win32" and bool(getattr(args, "fixed_hw_buckets", False)):
            torch.backends.cudnn.benchmark = True
        # On Linux Hopper (H100, cc >= 9.0, unless --no-cudnn), prioritize cuDNN SDPA
        # (WGMMA+TMA FMHA) ahead of Flash + CUTLASS EFFICIENT_ATTENTION.
        # On Linux Ampere/Ada (cc >= 8.0), enable FlashAttention-2 + CUTLASS EFFICIENT_ATTENTION
        # (keep cuDNN SDPA disabled for cc < 9 to avoid cuDNN 9.10 CPU plan recompilation).
        # On Windows (and pre-Ampere GPUs), force CUTLASS EFFICIENT_ATTENTION globally.
        _configure_cuda_sdp_backends(device, no_cudnn=bool(getattr(args, "no_cudnn", False)))

    prefetch_threads = (
        (6 if (device.type == "cuda" and not args.dry_run) else 0)
        if args.prefetch_threads is None
        else max(0, int(args.prefetch_threads))
    )
    cpu_threads_req = getattr(args, "cpu_threads", None)
    if cpu_threads_req is not None:
        torch.set_num_threads(max(1, int(cpu_threads_req)))
    elif prefetch_threads > 0:
        torch.set_num_threads(1)
    if prefetch_threads > 0 or cpu_threads_req is not None:
        # Disable OpenCV internal thread pool (0) when using multi-threaded prefetchers/workers
        # so worker threads don't spawn nested OpenCV thread pools fighting over CPU cores.
        try:
            import cv2 as _cv2_mod  # type: ignore[import-not-found]
            _cv2_mod.setNumThreads(0)
        except Exception:
            pass

    resume_ckpt: Optional[Dict[str, Any]] = None
    resume_path: Optional[Path] = None
    if getattr(args, "resume", None):
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"--resume checkpoint not found: {resume_path}")
        try:
            resume_ckpt = torch.load(str(resume_path), map_location="cpu", weights_only=True)
        except Exception:
            resume_ckpt = torch.load(str(resume_path), map_location="cpu", weights_only=False)

    cfg = _build_cfg_from_args(args, resume_ckpt=resume_ckpt)

    use_bf16 = bool(args.bf16 and device.type == "cuda")
    strip_batch_size = (
        max(1, int(args.strip_batch_size))
        if args.strip_batch_size is not None
        else max(1, int(args.batch_size))
    )

    use_real_data = (not args.dry_run) and (
        bool(args.strip_dirs)
        or bool(args.hw_strip_dirs)
        or bool(args.fullpage_dirs)
        or bool(args.fullpage_manifest)
    )

    # Precompute-only mode: build TopKTeacherCache on clean datasets and exit.
    if args.precompute_teacher_cache:
        if not args.teacher_ckpt:
            raise ValueError("--precompute-teacher-cache requires --teacher-ckpt")
        if not args.teacher_cache_dir:
            raise ValueError("--precompute-teacher-cache requires --teacher-cache-dir")
        teacher_v1 = load_v1_teacher(args.teacher_ckpt, device=device, use_bf16=use_bf16)
        ds_bundle = _build_datasets_and_iters(
            args, cfg, device, strip_batch_size=strip_batch_size, prefetch_threads=0
        )
        try:
            cache_bs = max(1, int(args.batch_size))
            if device.type == "cuda":
                vram_gb = float(torch.cuda.get_device_properties(device).total_memory) / float(1024 ** 3)
                if vram_gb >= 40.0:
                    cache_bs = max(cache_bs, 32)
            cache = precompute_teacher_cache(
                teacher=teacher_v1,
                datasets=ds_bundle["clean_datasets_for_cache"],
                cache_dir=args.teacher_cache_dir,
                device=device,
                k=int(args.teacher_cache_k),
                batch_size=cache_bs,
                use_bf16=use_bf16,
                teacher_ckpt=str(args.teacher_ckpt),
                skip_hw=(float(getattr(args, "kd_hw_scale", 1.0)) <= 0.0),
                keep_ratio_override=0.45,
                compute_ink_recall=False,
                teacher_max_dim=int(getattr(args, "teacher_max_dim", 0)),
            )
            n_cached = len(cache)
            cache.close()
        finally:
            for pf in ds_bundle["prefetchers"]:
                pf.close()
            if ds_bundle.get("jit_render_pool") is not None:
                ds_bundle["jit_render_pool"].close()
        return {"precomputed_samples": n_cached, "cache_dir": str(args.teacher_cache_dir)}

    model = UniOMRv2Net(cfg).to(device)
    guardrail_meta = _extract_guardrail_metadata(args=args)
    if (
        isinstance(resume_ckpt, Mapping)
        and bool(resume_ckpt.get("prose_layout_trained", False))
        and bool(getattr(cfg, "use_prose_layout_head", False))
    ):
        guardrail_meta["prose_layout_trained"] = True
    parent_ckpt_cfg: Optional[Any] = None
    parent_ckpt_vocab: Optional[Sequence[str]] = None
    ckpt_load_missing_keys: List[str] = []
    ckpt_load_unexpected_keys: List[str] = []
    ckpt_load_shape_skipped: List[str] = []
    if resume_ckpt is not None and resume_path is not None:
        check_iteration_compatible(resume_ckpt, cfg, context="--resume")
        check_preset_compatible(
            resume_ckpt, str(getattr(args, "preset", "") or ""), context="--resume"
        )
        if isinstance(resume_ckpt, dict):
            parent_ckpt_cfg = resume_ckpt.get("cfg") or resume_ckpt.get("config")
            parent_ckpt_vocab = resume_ckpt.get("vocab")
        _res_sd = _extract_state_dict(resume_ckpt)
        try:
            model.load_state_dict(_res_sd, strict=True)
        except RuntimeError as _res_exc:
            if not bool(getattr(args, "train_prose_head_only", False)):
                _cur_sd = model.state_dict()
                _filt_sd = {}
                _skipped_prose = []
                for _k, _v in _res_sd.items():
                    if _k.startswith("encoder.prose_layout_head.") and (
                        _k not in _cur_sd or tuple(_v.shape) != tuple(_cur_sd[_k].shape)
                    ):
                        _skipped_prose.append(_k)
                        continue
                    _filt_sd[_k] = _v
                _incomp = model.load_state_dict(_filt_sd, strict=False)
                _bad_missing = [
                    k for k in _incomp.missing_keys
                    if (not k.startswith("encoder.prose_layout_head.")) and (not is_diff_hparam_key(k))
                ]
                _bad_unexp = [k for k in _incomp.unexpected_keys if not k.startswith("encoder.prose_layout_head.")]
                if _bad_missing or _bad_unexp:
                    raise _res_exc
                ckpt_load_missing_keys = list(_incomp.missing_keys)
                ckpt_load_unexpected_keys = list(_incomp.unexpected_keys)
                ckpt_load_shape_skipped = list(_skipped_prose)
                _diff_missing = [k for k in _incomp.missing_keys if is_diff_hparam_key(k)]
                print(
                    f"[UniOMRv2 resume] strict-matched all OMR weights "
                    f"(skipped_prose={len(_skipped_prose)}, fresh_diff_hparams={len(_diff_missing)})",
                    flush=True,
                )
            else:
                raise
        if isinstance(resume_ckpt, dict) and resume_ckpt.get("warm_start_old_registers") is not None:
            model._warm_start_old_registers = int(resume_ckpt["warm_start_old_registers"])
        print(
            f"[UniOMRv2 resume] loaded model weights from {resume_path} "
            f"(step={int(resume_ckpt.get('step', 0))})",
            flush=True,
        )
    else:
        if args.init_encoder_from:
            _enc_meta = load_v2_checkpoint(model, args.init_encoder_from, encoder_only=True)
            if isinstance(_enc_meta, dict):
                check_iteration_compatible(
                    {"iteration": _enc_meta.get("src_iteration", 0)},
                    cfg,
                    context="--init-encoder-from",
                    warm_start=True,
                )
        if args.init_from:
            _init_meta = load_v2_checkpoint(model, args.init_from, encoder_only=False)
            if isinstance(_init_meta, dict):
                parent_ckpt_cfg = _init_meta.get("src_cfg")
                parent_ckpt_vocab = _init_meta.get("src_vocab")
                ckpt_load_missing_keys = list(_init_meta.get("missing_keys") or [])
                ckpt_load_unexpected_keys = list(_init_meta.get("unexpected_keys") or [])
                ckpt_load_shape_skipped = list(_init_meta.get("shape_skipped") or [])
                check_iteration_compatible(
                    {"iteration": _init_meta.get("src_iteration", 0)},
                    cfg,
                    context="--init-from",
                    warm_start=True,
                )
    bekern_stage = int(getattr(args, "bekern_full_stage", 0))
    if bekern_stage in (1, 2):
        stage_info = set_bekern_full_stage(model, bekern_stage)
        print(
            f"[UniOMRv2 bekern-full] stage={stage_info['stage']} | "
            f"trainable_params={stage_info['trainable_params']:,} | "
            f"frozen_params={stage_info['frozen_params']:,} | "
            f"grad_hooks={stage_info['n_hooks']}",
            flush=True,
        )
    train_prose_head_only = bool(getattr(args, "train_prose_head_only", False))
    prose_amp_dtype: Optional[torch.dtype] = None
    prose_grad_scaler: Optional[torch.amp.GradScaler] = None
    prose_class_weights_mode = str(getattr(args, "prose_class_weights", "none") or "none")
    prose_class_weights_t: Optional[torch.Tensor] = None
    if prose_class_weights_mode == "sqrt_inv":
        from prose_layout_head import DEFAULT_PROSE_CLASS_WEIGHTS  # type: ignore

        prose_class_weights_t = torch.tensor(DEFAULT_PROSE_CLASS_WEIGHTS, dtype=torch.float32, device=device)
    if train_prose_head_only:
        from amp_utils import resolve_cuda_amp_dtype  # type: ignore

        prose_head = getattr(getattr(model, "encoder", None), "prose_layout_head", None)
        if prose_head is None:
            from prose_layout_head import ProseLayoutHead  # type: ignore
            prose_head = ProseLayoutHead(int(cfg.backbone_channels[2])).to(device)
            model.encoder.prose_layout_head = prose_head
        for p in model.parameters():
            p.requires_grad_(False)
        for p in prose_head.parameters():
            p.requires_grad_(True)
        if args.bf16 and device.type == "cuda":
            prose_amp_dtype = resolve_cuda_amp_dtype(device)
        prose_grad_scaler = torch.amp.GradScaler(
            "cuda",
            enabled=bool(prose_amp_dtype == torch.float16 and device.type == "cuda"),
        )
        n_pl_train = sum(p.numel() for p in prose_head.parameters() if p.requires_grad)
        n_pl_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        print(
            f"[UniOMRv2 prose-head-only] frozen backbone/encoder/decoder ({n_pl_frozen:,} params, eval=True); "
            f"optimizing ONLY prose_layout_head ({n_pl_train:,} params) | "
            f"amp_dtype={prose_amp_dtype} grad_scaler={prose_grad_scaler.is_enabled()} "
            f"class_weights={prose_class_weights_mode}",
            flush=True,
        )
    if args.channels_last:
        if model.backbone is not None:
            model.backbone.to(memory_format=torch.channels_last)
        if device.type == "cuda":
            if getattr(model, "staff_seg_head", None) is not None:
                model.staff_seg_head.to(memory_format=torch.channels_last)
            if getattr(model, "stroke_hog_head", None) is not None:
                model.stroke_hog_head.to(memory_format=torch.channels_last)
            _enc = getattr(model, "encoder", None)
            _rtr = getattr(_enc, "router", None) if _enc is not None else None
            _sal = getattr(_rtr, "saliency_net", None) if _rtr is not None else None
            if _sal is not None:
                _sal.to(memory_format=torch.channels_last)
    if train_prose_head_only:
        model.eval()
        model.encoder.prose_layout_head.train()
    else:
        model.train()
    # Note: _maybe_compile_v2_model is deferred until AFTER opt, GPUEmaShadow,
    # _build_datasets_and_iters, and Tier B run_prelaunch_gate() (Meta-Guardrails v17).

    # Optional online frozen v1 teacher & offline Top-K cache
    teacher_v1: Optional[UniOMRNet] = (
        load_v1_teacher(args.teacher_ckpt, device=device, use_bf16=use_bf16)
        if (args.teacher_ckpt and float(args.kd_alpha) > 0.0)
        else None
    )
    teacher_cache: Optional[TopKTeacherCache] = (
        TopKTeacherCache(args.teacher_cache_dir) if args.teacher_cache_dir else None
    )
    if teacher_cache is not None:
        print(
            f"[UniOMRv2 teacher-cache] opened {args.teacher_cache_dir} "
            f"(samples={len(teacher_cache)}, K={teacher_cache.k})",
            flush=True,
        )

    # Optional frozen reference policy pi_ref for EXP-L1 Verifiable-Reward GRPO (--rlvr-grpo)
    rlvr_enabled = bool(getattr(args, "rlvr_grpo", False))
    rlvr_ref_model: Optional[UniOMRv2Net] = None
    rlvr_id2tok: Optional[Dict[int, str]] = None
    rlvr_adaptive_ctrl: Optional[AdaptiveRLVRController] = None
    if rlvr_enabled:
        rlvr_adaptive_ctrl = AdaptiveRLVRController(
            init_kl_beta=float(getattr(args, "rlvr_kl_beta", 0.04)),
            init_temp=float(getattr(args, "rlvr_temp", 0.85)),
        )
        rlvr_ref_ckpt = getattr(args, "rlvr_ref_ckpt", None) or getattr(args, "init_from", None)
        if getattr(args, "resume", None) and not rlvr_ref_ckpt:
            raise ValueError(
                "[UniOMRv2 RLVR-GRPO] --rlvr-grpo with --resume requires --rlvr-ref-ckpt "
                "(or --init-from) to anchor the frozen KL reference policy pi_ref; "
                "otherwise pi_ref would silently drift to the resumed checkpoint."
            )
        rlvr_ref_model = UniOMRv2Net(cfg)
        if rlvr_ref_ckpt:
            load_v2_checkpoint(rlvr_ref_model, rlvr_ref_ckpt, encoder_only=False)
        else:
            rlvr_ref_model.load_state_dict(
                {k: v.detach().cpu() for k, v in model.state_dict().items()},
                strict=True,
            )
        rlvr_ref_model.strip_aux_heads(strip_mtp=True)
        if use_bf16 and device.type == "cuda":
            rlvr_ref_model = rlvr_ref_model.to(device=device, dtype=torch.bfloat16)
        else:
            rlvr_ref_model = rlvr_ref_model.to(device=device)
        rlvr_ref_model.eval()
        for p_ref in rlvr_ref_model.parameters():
            p_ref.requires_grad_(False)
        rlvr_id2tok = _resolve_id2tok(cfg)
        print(
            f"[UniOMRv2 RLVR-GRPO] enabled (group_size={int(args.rlvr_group_size)}, "
            f"temp={float(args.rlvr_temp):.2f}, top_p={float(args.rlvr_top_p):.2f}, "
            f"kl_beta={float(args.rlvr_kl_beta):.3f}, clip_eps={float(args.rlvr_clip_eps):.2f}, "
            f"every={int(args.rlvr_every)})",
            flush=True,
        )

    muon_weight_decay = getattr(args, "muon_weight_decay", 0.03)
    muon_cooldown_wd = float(getattr(args, "muon_cooldown_weight_decay", 0.005))
    lm_head_weight_decay = getattr(args, "lm_head_weight_decay", 0.05)
    lm_head_max_sigma = float(getattr(args, "lm_head_max_sigma", 25.0))
    cautious_muon = bool(getattr(args, "cautious_muon", True))
    adamw_beta2 = float(getattr(args, "adamw_beta2", 0.98))
    opt = build_optimizer_v2(
        model,
        optimizer_name=args.optimizer,
        lr=float(args.lr),
        muon_lr=args.muon_lr,
        weight_decay=float(args.weight_decay),
        muon_weight_decay=muon_weight_decay,
        adamw_beta2=adamw_beta2,
        device_type=device.type,
        no_decay_1d=bool(getattr(args, "no_decay_1d", True)),
        compile_muon_ns=bool(
            getattr(args, "torch_compile", False)
            and device.type == "cuda"
            and (not sys.platform.startswith("win"))
        ),
        pos2d_lr_scale=float(getattr(args, "pos2d_lr_scale", 1.0)),
        cautious_muon=cautious_muon,
        lm_head_weight_decay=lm_head_weight_decay,
        backbone_lr_scale=float(getattr(args, "backbone_lr_scale", 1.0)),
        encoder_lr_scale=float(getattr(args, "encoder_lr_scale", 1.0)),
        early_dec_lr_scale=float(getattr(args, "early_dec_lr_scale", 1.0)),
        backbone_weight_decay=getattr(args, "backbone_weight_decay", None),
    )

    steps = min(args.steps, 2) if args.dry_run else int(args.steps)
    grad_accum = max(1, int(args.grad_accum))
    req_strip_ga = int(getattr(args, "strip_grad_accum", 0))
    if req_strip_ga > 0:
        strip_grad_accum = req_strip_ga
    else:
        strip_grad_accum = max(1, (max(1, int(args.batch_size)) * grad_accum) // strip_batch_size)
    grad_clip = float(getattr(args, "grad_clip", 2.0))
    muon_grad_clip = float(getattr(args, "muon_grad_clip", 1.0))
    kd_teacher_ce_cap = float(getattr(args, "kd_teacher_ce_cap", 0.0))
    _req_rel_adv = getattr(args, "kd_rel_adv_margin", None)
    kd_rel_adv_margin: Optional[float] = None if _req_rel_adv is None else float(_req_rel_adv)
    kd_hw_scale = float(getattr(args, "kd_hw_scale", 1.0))
    state_token_loss_weight = float(getattr(args, "state_token_loss_weight", 1.0))
    expr_token_loss_weight = float(getattr(args, "expr_token_loss_weight", 1.0))
    struct_token_loss_weight = float(getattr(args, "struct_token_loss_weight", 1.0))
    eos_token_loss_weight = float(getattr(args, "eos_token_loss_weight", 5.0))
    if eos_token_loss_weight < 1.0:
        raise ValueError(f"--eos-token-loss-weight must be >= 1.0, got {eos_token_loss_weight}")
    _muon_lr_note = f" | muon_lr={opt.muon_base_lr:.2e}" if opt.muon_base_lr is not None else ""
    _eff_muon_wd = float(args.weight_decay) if muon_weight_decay is None else float(muon_weight_decay)
    print(
        f"[UniOMRv2 opt] mode={opt.mode} | muon_params={len(opt.muon_param_names)} | "
        f"adamw_params={len(opt.adamw_param_names)} | no_decay_params={len(opt.no_decay_param_names)} | "
        f"lr={args.lr:.2e}{_muon_lr_note} | wd={float(args.weight_decay):g}/{_eff_muon_wd:g} | "
        f"beta2={adamw_beta2:.3f} | schedule={args.lr_schedule} | "
        f"grad_clip={grad_clip:.2f}/{muon_grad_clip:.2f} | "
        f"grad_accum={grad_accum} | strip_grad_accum={strip_grad_accum} (strip_bs={strip_batch_size})",
        flush=True,
    )
    log_every = max(1, int(args.log_every))
    eval_batch_size = (
        (8 if (device.type == "cuda" and not args.dry_run) else max(1, int(args.batch_size)))
        if args.eval_batch_size is None
        else max(1, int(args.eval_batch_size))
    )

    # QAT-INT4 controller (explicit --qat-int4-start-frac > 0.0 or legacy --qat-int4 + --qat-int4-last-frac)
    qat_start_frac = float(getattr(args, "qat_int4_start_frac", 0.0))
    qat_enabled_req = bool(args.qat_int4) or (qat_start_frac > 0.0)
    qat_ctrl: Optional[QATInt4ControllerV2] = (
        QATInt4ControllerV2(model, block_size=int(args.qat_int4_block_size), enabled=False)
        if qat_enabled_req
        else None
    )
    if qat_start_frac > 0.0:
        qat_start_step = (
            steps + 1
            if qat_start_frac >= 1.0
            else max(1, int(steps * qat_start_frac))
        )
    else:
        qat_start_step = (
            steps + 1
            if args.qat_int4_last_frac <= 0.0
            else max(1, int(steps * (1.0 - float(args.qat_int4_last_frac))))
        )

    # Device-resident EMA shadow
    gpu_ema_decay = float(max(0.0, min(0.99999, args.gpu_ema_decay)))
    gpu_ema_cooldown_decay = float(getattr(args, "gpu_ema_cooldown_decay", 0.990))
    gpu_ema_warmup = bool(getattr(args, "gpu_ema_warmup", True))
    gpu_ema: Optional[GPUEmaShadow] = (
        GPUEmaShadow(
            model,
            decay=gpu_ema_decay,
            update_every=int(args.gpu_ema_every),
            use_warmup=gpu_ema_warmup,
        )
        if gpu_ema_decay > 0.0
        else None
    )

    start_step = 0
    resumed_best_val_ser = float("inf")
    resumed_best_ema_ser = float("inf")
    had_resume = resume_ckpt is not None
    saved_rng_state: Any = None
    saved_online_hpo_state: Optional[Dict[str, Any]] = None
    saved_visual_group_dro_state: Optional[Dict[str, Any]] = None
    if resume_ckpt is not None and resume_path is not None:
        start_step = int(resume_ckpt.get("step", 0))
        resumed_best_val_ser = float(resume_ckpt.get("best_val_ser", float("inf")))
        resumed_best_ema_ser = float(resume_ckpt.get("best_ema_ser", float("inf")))
        if gpu_ema is not None:
            ema_sd: Optional[Dict[str, torch.Tensor]] = None
            sib_ema_path = resume_path.parent / "uni_omr_v2_ema_latest.pt"
            if sib_ema_path.is_file():
                try:
                    ema_ck = torch.load(str(sib_ema_path), map_location="cpu", weights_only=True)
                except Exception:
                    ema_ck = torch.load(str(sib_ema_path), map_location="cpu", weights_only=False)
                ema_step = int(ema_ck.get("step", -1)) if isinstance(ema_ck, dict) else -1
                if ema_step == start_step:
                    ema_sd = _extract_state_dict(ema_ck)
                    if math.isinf(resumed_best_ema_ser) and isinstance(ema_ck, dict) and "best_val_ser" in ema_ck:
                        resumed_best_ema_ser = float(ema_ck["best_val_ser"])
                    print(f"[UniOMRv2 resume] restored GPUEmaShadow from {sib_ema_path} (step={ema_step})", flush=True)
                else:
                    print(
                        f"[WARN] [UniOMRv2 resume] skipping sibling {sib_ema_path} "
                        f"(step={ema_step} != resume start_step={start_step}); falling back to checkpoint ema_model",
                        flush=True,
                    )
                del ema_ck
            if ema_sd is None and isinstance(resume_ckpt.get("ema_model"), dict):
                ema_sd = resume_ckpt["ema_model"]
                print("[UniOMRv2 resume] restored GPUEmaShadow from checkpoint ema_model", flush=True)
            if ema_sd is not None:
                _cur_ema_sd = model.state_dict()
                _filt_ema_sd = {
                    k: v for k, v in ema_sd.items()
                    if (not k.startswith("encoder.prose_layout_head."))
                    or (k in _cur_ema_sd and tuple(v.shape) == tuple(_cur_ema_sd[k].shape))
                }
                gpu_ema.load_state_dict(_filt_ema_sd, step=start_step)
                del ema_sd, _filt_ema_sd
        saved_opt_states = resume_ckpt.get("optimizer_states")
        if isinstance(saved_opt_states, list) and len(saved_opt_states) == len(opt.optimizers):
            try:
                _restore_optimizer_states_preserving_lr_scale(opt.optimizers, saved_opt_states)
                print(
                    f"[UniOMRv2 resume] restored {len(saved_opt_states)} optimizer state(s) "
                    f"(mode={resume_ckpt.get('optimizer_mode', opt.mode)})",
                    flush=True,
                )
            except ValueError as exc:
                print(
                    f"[WARN] --resume optimizer state mismatch (e.g. --bekern-full-stage changed): "
                    f"{exc}; continuing with fresh optimizer state",
                    flush=True,
                )
        elif saved_opt_states is not None:
            print(
                f"[WARN] --resume optimizer count mismatch "
                f"(saved={len(saved_opt_states)} vs current={len(opt.optimizers)}); skipping optimizer restore",
                flush=True,
            )
        saved_rng_state = resume_ckpt.get("rng_state")
        _raw_hpo_st = resume_ckpt.get("online_hpo_state")
        if isinstance(_raw_hpo_st, Mapping):
            saved_online_hpo_state = dict(_raw_hpo_st)
        _raw_dro_st = resume_ckpt.get("visual_group_dro_state")
        if isinstance(_raw_dro_st, Mapping):
            saved_visual_group_dro_state = dict(_raw_dro_st)
        print(
            f"[UniOMRv2 resume] resuming from global step {start_step}/{steps} "
            f"(best_val_ser={resumed_best_val_ser:.4f}, best_ema_ser={resumed_best_ema_ser:.4f})",
            flush=True,
        )
        # Release loaded CPU resume payload immediately after restoring model/EMA/optimizer states.
        del resume_ckpt
        resume_ckpt = None

    # Frozen reference model (or zero-VRAM GPUEmaShadow) for EXP-U05 KL-Lock (--pseudo-struct-rkl-weight > 0).
    # Initialized AFTER gpu_ema creation & --resume EMA restore so --pseudo-rkl-use-ema and
    # --resume EMA fallback have the restored shadow, and AFTER build_optimizer_v2(model) so
    # pseudo_ref_model has 0 optimizer params.
    pseudo_rkl_w = float(getattr(args, "pseudo_struct_rkl_weight", 0.0) or 0.0)
    pseudo_rkl_damp_struct_ce = not bool(getattr(args, "no_pseudo_rkl_damp_struct_ce", False))
    pseudo_ref_model, pseudo_ref_ema, _pseudo_rkl_src = build_pseudo_ref_model(
        cfg=cfg,
        model=model,
        device=device,
        use_bf16=use_bf16,
        pseudo_rkl_w=pseudo_rkl_w,
        use_ema=bool(getattr(args, "pseudo_rkl_use_ema", False)),
        gpu_ema=gpu_ema,
        ref_ckpt=getattr(args, "pseudo_rkl_ref_ckpt", None),
        teacher_v1=teacher_v1,
        rlvr_ref_model=rlvr_ref_model,
        init_from=getattr(args, "init_from", None),
        is_resume=had_resume,
    )
    if pseudo_rkl_w > 0.0:
        _ref_p0 = next(pseudo_ref_model.parameters(), None) if pseudo_ref_model is not None else None
        _ref_dtype = str(_ref_p0.dtype) if _ref_p0 is not None else "ema_shadow(0_extra_vram)"
        _ref_n = sum(p.numel() for p in pseudo_ref_model.parameters()) if pseudo_ref_model is not None else 0
        print(
            f"[UniOMRv2 EXP-U05 KL-Lock] active (weight={pseudo_rkl_w:.3f}, "
            f"temp={float(getattr(args, 'pseudo_struct_rkl_temp', 1.0)):.2f}, "
            f"src={_pseudo_rkl_src}, ref_params={_ref_n:,}, ref_dtype={_ref_dtype}, "
            f"damp_struct_ce={pseudo_rkl_damp_struct_ce})",
            flush=True,
        )

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir is not None and not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Iter37 opt-in Joint-SFT + EMA-Anchored HW JEPA SSL (external to UniOMRv2Net; 0 overhead when off)
    jepa_prob = float(getattr(args, "jepa_prob", 0.0) or 0.0)
    jepa_manifest_str = str(getattr(args, "jepa_unlabeled_manifest", "") or "").strip()
    jepa_head: Optional[Any] = None
    jepa_opt: Optional[torch.optim.Optimizer] = None
    jepa_loader: Optional[Any] = None
    if jepa_prob > 0.0 and jepa_manifest_str and not args.dry_run:
        from jepa_hw_ssl import (  # type: ignore
            JointSFTJEPAHead,
            UnlabeledRealHWManifestLoader,
            build_jepa_optimizer,
            load_jepa_checkpoint,
        )

        jepa_head = JointSFTJEPAHead(d_model=int(cfg.d_model)).to(device)
        jepa_opt = build_jepa_optimizer(
            jepa_head,
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
        )
        if had_resume and resume_path is not None:
            sib_jepa_path = resume_path.parent / "jepa_head_latest.pt"
            if sib_jepa_path.is_file():
                load_jepa_checkpoint(sib_jepa_path, jepa_head=jepa_head, optimizer=jepa_opt, map_location=device)
                print(f"[UniOMRv2 JEPA-HW-SSL] restored JointSFTJEPAHead from {sib_jepa_path}", flush=True)
        jepa_loader = UnlabeledRealHWManifestLoader(
            jepa_manifest_str,
            max_dim=int(getattr(args, "fullpage_max_dim", 1280) or 1280),
            seed=int(args.seed),
        )
        print(
            f"[UniOMRv2 JEPA-HW-SSL] enabled: prob={jepa_prob:.3f}, records={len(jepa_loader)}, "
            f"manifest={jepa_manifest_str}",
            flush=True,
        )

    ds_bundle: Dict[str, Any] = {
        "strip_train_iter": None,
        "hw_strip_train_iter": None,
        "fullpage_train_iter": None,
        "strip_val_ds": None,
        "hw_strip_val_ds": None,
        "fullpage_val_ds": None,
        "fullpage_hw_val_ds": None,
        "prefetchers": [],
        "jit_render_pool": None,
        "deficit_ctrl": None,
        "deficit_json_mtime": None,
    }
    if use_real_data:
        init_step_frac = float(start_step) / float(max(1, steps))
        ds_bundle = _build_datasets_and_iters(
            args,
            cfg,
            device,
            strip_batch_size=strip_batch_size,
            prefetch_threads=prefetch_threads,
            start_step=start_step,
            init_step_frac=init_step_frac,
        )
    if saved_rng_state is not None:
        _restore_rng_state(saved_rng_state)
        saved_rng_state = None

    # -----------------------------------------------------------------------
    # Meta-Guardrails Tier B Startup Gate + Canary Verification + Circuit Breaker
    # (runs on the uncompiled live model AFTER opt, GPUEmaShadow, and ds_bundle,
    # and BEFORE _maybe_compile_v2_model).
    # -----------------------------------------------------------------------
    _perf_gate_req = bool(getattr(args, "perf_gate", False))
    _unsafe_skip_gate = bool(getattr(args, "unsafe_skip_prelaunch_gate", False))
    _unsafe_skip_canary = bool(getattr(args, "unsafe_skip_canary", False))
    _allow_multi_head_bundle = bool(getattr(args, "allow_multi_head_bundle", False))
    _is_sft_gated_run = (
        int(steps) >= 1000
        and (not train_prose_head_only)
        and (not rlvr_enabled)
        and (not _perf_gate_req)
        and (not bool(args.dry_run))
    )
    _canary_manifest_arg = str(getattr(args, "canary_manifest", "tmp-train/mvd/internal_canary12.jsonl") or "").strip()
    _canary_root_arg = getattr(args, "canary_root", None)
    _canary_cache_dir_arg = str(getattr(args, "canary_cache_dir", "tmp-train/mvd/.canary_cache") or "").strip()
    _canary_steps_set: set[int] = set()
    _canary_enabled = bool(_is_sft_gated_run and (not _unsafe_skip_canary) and _canary_manifest_arg)
    if _canary_enabled:
        _canary_steps_set = parse_ema_milestone_steps(str(getattr(args, "canary_steps", "500,1000,5000") or ""))
        _canary_steps_set.add(int(steps))
    _run_post_rlvr_canary = bool(getattr(args, "_run_post_rlvr_canary", False)) and (not _unsafe_skip_canary)
    _post_rlvr_canary_baseline: Optional[Dict[str, Any]] = getattr(args, "_post_sft_rlvr_canary_baseline", None)
    _sft_final_canary_result: Optional[Dict[str, Any]] = None
    _canary_step0_baseline: Optional[Dict[str, Any]] = None

    _pg_mod = _lazy_import_prelaunch_gates()
    circuit_breaker: Optional[Any] = None
    if _is_sft_gated_run:
        if _unsafe_skip_gate:
            print(
                "[WARN Meta-Guardrails] --unsafe-skip-prelaunch-gate active; skipping Tier B startup gate "
                "and InLoopCircuitBreaker (permanently logged in checkpoint metadata).",
                flush=True,
            )
            if _canary_enabled and _pg_mod is not None and hasattr(_pg_mod, "verify_canary_manifest_at_startup"):
                _pg_mod.verify_canary_manifest_at_startup(
                    _canary_manifest_arg,
                    canary_root=_canary_root_arg,
                )
        elif _pg_mod is not None:
            _ckpt_vocab_dict = {"vocab": parent_ckpt_vocab} if parent_ckpt_vocab is not None else None
            _pg_report = _pg_mod.run_prelaunch_gate(
                model=model,
                opt=opt,
                gpu_ema=gpu_ema,
                steps=int(steps),
                args=args,
                train_prose_head_only=train_prose_head_only,
                rlvr_grpo=rlvr_enabled,
                perf_gate=_perf_gate_req,
                dry_run=bool(args.dry_run),
                unsafe_skip_prelaunch_gate=_unsafe_skip_gate,
                unsafe_skip_canary=_unsafe_skip_canary,
                allow_multi_head_bundle=_allow_multi_head_bundle,
                parent_cfg=parent_ckpt_cfg,
                ckpt=_ckpt_vocab_dict,
                live_vocab=_model_vocab_list(cfg),
                missing_keys=ckpt_load_missing_keys,
                unexpected_keys=ckpt_load_unexpected_keys,
                shape_skipped=ckpt_load_shape_skipped,
                is_resume=had_resume,
                is_warm_start=bool(args.init_from),
                canary_manifest_path=(_canary_manifest_arg if _canary_enabled else None),
                canary_root=_canary_root_arg,
                device=device,
            )
            print(
                f"[Meta-Guardrails Tier B] startup gate PASSED in {_pg_report.get('elapsed_s', 0.0):.3f}s",
                flush=True,
            )
            if teacher_cache is not None and hasattr(_pg_mod, "check_teacher_cache_vocab"):
                _pg_mod.check_teacher_cache_vocab(teacher_cache, _model_vocab_list(cfg))
            if should_run_auto_post_sft_rlvr(args):
                _rlvr_man = getattr(args, "post_sft_rlvr_manifest", None)
                if _rlvr_man:
                    if not Path(str(_rlvr_man)).is_file():
                        raise FileNotFoundError(
                            f"[Gate 1.5 RLVR Startup] --post-sft-rlvr-manifest not found: {_rlvr_man}"
                        )
                else:
                    if not any(Path(c).is_file() for c in (DEFAULT_POST_SFT_RLVR_TAR, FALLBACK_POST_SFT_RLVR_TAR)):
                        print(
                            "[WARN Gate 1.5 RLVR Startup] Default post-SFT RLVR tar not found locally; "
                            "post-SFT RLVR will fall back to --fullpage-manifest.",
                            flush=True,
                        )
            # Construct zero-per-step-sync InLoopCircuitBreaker
            _missing_set = set(ckpt_load_missing_keys)
            _hb_configs: List[Any] = []
            _HBC = _pg_mod.HeadBreakerConfig
            if bool(getattr(cfg, "use_chained_mtp", False)) and float(getattr(args, "mtp_weight", 0.0) or 0.0) > 0.0:
                _hb_configs.append(
                    _HBC(
                        name="mtp",
                        trigger_prob=1.0,
                        detached=False,
                        is_new_head=any(k.startswith("mtp_") for k in _missing_set),
                    )
                )
            if bool(getattr(cfg, "use_stroke_hog_head", False)) and float(getattr(args, "stroke_hog_weight", 0.0) or 0.0) > 0.0:
                _hb_configs.append(
                    _HBC(
                        name="stroke_hog",
                        trigger_prob=1.0,
                        detached=False,
                        is_new_head=any(k.startswith("stroke_hog_head.") for k in _missing_set),
                    )
                )
            if bool(getattr(cfg, "use_sys_y_aux", False)) and float(getattr(args, "sys_y_weight", 0.0) or 0.0) > 0.0:
                _hb_configs.append(
                    _HBC(
                        name="sys_y",
                        trigger_prob=1.0,
                        detached=False,
                        is_new_head=any(k.startswith("sys_y_head.") for k in _missing_set),
                    )
                )
            if bool(getattr(cfg, "use_sys_count_aux", False)) and float(getattr(args, "sys_count_weight", 0.0) or 0.0) > 0.0:
                _hb_configs.append(
                    _HBC(
                        name="sys_count",
                        trigger_prob=1.0,
                        detached=False,
                        is_new_head=any(k.startswith("sys_count_head.") for k in _missing_set),
                    )
                )
            if bool(getattr(cfg, "use_text_aux_head", False)) and float(getattr(args, "text_aux_weight", 0.0) or 0.0) > 0.0:
                _hb_configs.append(
                    _HBC(
                        name="text_aux",
                        trigger_prob=1.0,
                        detached=False,
                        is_new_head=any(k.startswith("text_aux_head.") for k in _missing_set),
                    )
                )
            if bool(getattr(cfg, "use_bd3_repair_head", False)) and float(getattr(args, "bd3_repair_weight", 0.0) or 0.0) > 0.0:
                _hb_configs.append(
                    _HBC(
                        name="bd3_repair",
                        trigger_prob=1.0,
                        detached=False,
                        is_new_head=any(k.startswith("bd3_repair_head.") for k in _missing_set),
                    )
                )
            if bool(getattr(cfg, "g11_enable_style_adv_head", False)) and float(getattr(args, "g11_style_adv_weight", 0.0) or 0.0) > 0.0:
                _hb_configs.append(
                    _HBC(
                        name="style_adv",
                        trigger_prob=1.0,
                        detached=False,
                        is_new_head=any(k.startswith("g11_style_adv_head.") for k in _missing_set),
                    )
                )
            if bool(getattr(cfg, "use_tag_insert_editor", False)) and float(getattr(args, "tag_insert_loss_weight", 0.0) or 0.0) > 0.0:
                _hb_configs.append(
                    _HBC(
                        name="tag_insert",
                        trigger_prob=1.0,
                        detached=True,
                        is_new_head=any(k.startswith("tag_insert_editor.") for k in _missing_set),
                    )
                )
            if jepa_prob > 0.0 and jepa_loader is not None:
                _hb_configs.append(
                    _HBC(
                        name="jepa",
                        trigger_prob=float(jepa_prob),
                        detached=False,
                        is_new_head=True,
                    )
                )
            circuit_breaker = _pg_mod.InLoopCircuitBreaker(
                _hb_configs,
                device=device,
                resume_step=int(start_step),
                warmup_steps=int(getattr(args, "warmup_steps", 0) or 0),
                is_warm_start=bool(had_resume or bool(args.init_from)),
            )

    _maybe_compile_v2_model(
        model,
        enabled=bool(getattr(args, "torch_compile", False)),
        mode=str(getattr(args, "torch_compile_mode", "default")),
        device=device,
        fixed_hw_buckets=bool(getattr(args, "fixed_hw_buckets", False)),
    )

    strip_train_iter = ds_bundle["strip_train_iter"]
    hw_strip_train_iter = ds_bundle["hw_strip_train_iter"]
    fullpage_train_iter = ds_bundle["fullpage_train_iter"]
    st_train_ds = ds_bundle.get("st_train_ds")
    hw_train_ds = ds_bundle.get("hw_train_ds")
    fp_train_ds = ds_bundle.get("fp_train_ds")
    fp_batch_sampler = ds_bundle.get("fp_batch_sampler")
    fp_strat_sampler = ds_bundle.get("fp_strat_sampler")
    aug_curriculum_ramp = bool(getattr(args, "aug_curriculum_ramp", False))
    _aug_ramp_last_phase: Optional[str] = None
    strip_val_ds = ds_bundle["strip_val_ds"]
    hw_strip_val_ds = ds_bundle["hw_strip_val_ds"]
    fullpage_val_ds = ds_bundle["fullpage_val_ds"]
    fullpage_hw_val_ds = ds_bundle.get("fullpage_hw_val_ds")
    prefetchers: List[AsyncThreadPrefetcher] = ds_bundle["prefetchers"]
    jit_render_pool: Optional[Any] = ds_bundle.get("jit_render_pool")
    deficit_ctrl: Optional[Any] = ds_bundle.get("deficit_ctrl")
    deficit_json_mtime: Optional[float] = ds_bundle.get("deficit_json_mtime")
    deficit_json_path: str = str(getattr(args, "online_jit_deficit_json", "") or "").strip()
    prog_res_sched = parse_prog_res_schedule(getattr(args, "prog_res_schedule", ""))
    cass_start_frac = float(getattr(args, "cass_start_frac", 0.0))
    eval_ema_only = bool(getattr(args, "eval_ema_only", True))
    empty_cache_threshold_bytes = _compute_empty_cache_threshold_bytes(device)

    strip_mixer = StripDomainMixer(hw_frac=float(args.hw_frac))
    stream_telemetry_interval = max(0, int(getattr(args, "stream_telemetry_interval", 500) or 0))
    stream_telemetry_path = resolve_stream_telemetry_path(
        getattr(args, "stream_telemetry_path", None),
        out_dir,
        dry_run=bool(args.dry_run),
    )
    stream_telemetry: Optional[StreamVarianceTelemetry] = None
    stream_telemetry_final_summary: Optional[Dict[str, Any]] = None
    last_stream_telemetry_step = int(start_step)
    last_stream_telemetry_logged_step = -1
    stream_telemetry_fp_epoch_samples = 0
    has_any_strip = (strip_train_iter is not None) or (hw_strip_train_iter is not None)
    mix_strip_domains = (
        strip_train_iter is not None
        and hw_strip_train_iter is not None
        and strip_batch_size >= 2
        and cfg.mixstyle_prob > 0.0
    )
    pr_strip_pool: deque[Dict[str, Any]] = deque()
    hw_strip_pool: deque[Dict[str, Any]] = deque()

    def _pop_strip(pool: deque[Dict[str, Any]], it: Any, fallback_kind: str) -> Dict[str, Any]:
        if not pool:
            b = next(it)
            for item in unpack_collated_batch(b, fallback_kind):
                pool.append(item)
        return pool.popleft()

    def _step_is_fullpage(step_idx: int) -> bool:
        if not use_real_data:
            return args.curriculum == "fullpage" or (args.curriculum == "mixed" and (step_idx % 2 == 1))
        if args.curriculum == "fullpage":
            return fullpage_train_iter is not None
        if args.curriculum == "strip":
            return not has_any_strip
        if has_any_strip and fullpage_train_iter is not None:
            return (
                int(math.floor(step_idx * args.fullpage_frac + 1e-9))
                > int(math.floor((step_idx - 1) * args.fullpage_frac + 1e-9))
            )
        return fullpage_train_iter is not None

    def _next_batch(
        step_idx: int,
        micro_idx: int,
        want_fp: bool,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        List[str],
        str,
        List[str],
        Optional[torch.Tensor],
        bool,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[Dict[str, Any]],
        Optional[torch.Tensor],
        Optional[Sequence[Optional[Mapping[str, Any]]]],
    ]:
        nonlocal stream_telemetry_fp_epoch_samples
        if not use_real_data:
            bs_syn = args.batch_size if want_fp else strip_batch_size
            imgs, sq, _ = _make_synthetic_batch(
                curriculum="fullpage" if want_fp else "strip",
                batch_size=bs_syn,
                seq_len=args.seq_len,
                device=device,
                step=step_idx * grad_accum + micro_idx,
                with_uv=False,
            )
            sids = [f"syn_{step_idx}_{micro_idx}_{i}" for i in range(bs_syn)]
            syn_doms = [""] * bs_syn
            if stream_telemetry is not None:
                record_batch_stream_telemetry(
                    stream_telemetry,
                    step=step_idx,
                    sample_ids=sids,
                    domains=syn_doms,
                    batch_meta=None,
                )
            return imgs, sq, sids, ("fullpage" if want_fp else "strip"), syn_doms, None, False, None, None, None, None, None, None

        def _extract_paired_images(batch_dict: Dict[str, Any]) -> Optional[torch.Tensor]:
            p_raw = batch_dict.get("paired_images")
            if p_raw is None:
                return None
            p_imgs = _images_to_device_float(
                p_raw, device, non_blocking=(device.type == "cuda"), dtype=img_dtype
            )
            if args.channels_last:
                p_imgs = p_imgs.to(memory_format=torch.channels_last)
            return p_imgs

        def _extract_bekern_extras(
            batch_dict: Dict[str, Any],
        ) -> Tuple[
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[Dict[str, Any]],
        ]:
            nb = device.type == "cuda"
            lm = batch_dict.get("layer_masks")
            tbi = batch_dict.get("text_byte_inputs")
            tbt = batch_dict.get("text_byte_targets")
            l3_packed: Optional[Dict[str, Any]] = None
            if "l3_packed_indices_list" in batch_dict:
                l3_meta = batch_dict.get("l3_packed_meta")
                l3_idx = batch_dict.get("l3_packed_indices")
                l3_packed = {
                    "meta": l3_meta.to(device, non_blocking=nb) if isinstance(l3_meta, torch.Tensor) else None,
                    "indices": l3_idx.to(device, non_blocking=nb) if isinstance(l3_idx, torch.Tensor) else None,
                    "indices_list": list(batch_dict["l3_packed_indices_list"]),
                    "max_rope_pos": int(batch_dict.get("l3_max_rope_pos", 0)),
                }
            tm = batch_dict.get("trust_masks")
            if isinstance(tm, torch.Tensor):
                if l3_packed is None:
                    l3_packed = {}
                l3_packed["trust_masks"] = tm.to(device, non_blocking=nb)
            me = batch_dict.get("mask_expressive_ce")
            if isinstance(me, torch.Tensor):
                if l3_packed is None:
                    l3_packed = {}
                l3_packed["mask_expressive_ce"] = me.to(device, non_blocking=nb)
            chw = batch_dict.get("content_hw_px")
            if isinstance(chw, torch.Tensor):
                if l3_packed is None:
                    l3_packed = {}
                # Keep tiny (B, 2) content_hw_px on CPU to avoid GPU->CPU .item() sync stalls.
                l3_packed["content_hw_px"] = chw.detach().cpu() if chw.device.type != "cpu" else chw
            stw = batch_dict.get("soft_token_weights")
            if stw is None:
                stw = batch_dict.get("token_weights")
            if isinstance(stw, torch.Tensor):
                if l3_packed is None:
                    l3_packed = {}
                l3_packed["soft_token_weights"] = stw.to(device, non_blocking=nb)
            cps = batch_dict.get("close_prev_state_idx")
            if isinstance(cps, torch.Tensor):
                if l3_packed is None:
                    l3_packed = {}
                l3_packed["close_prev_state_idx"] = cps.to(device, non_blocking=nb)
            pgb = batch_dict.get("prose_gt_boxes")
            if pgb is not None:
                if l3_packed is None:
                    l3_packed = {}
                l3_packed["prose_gt_boxes"] = pgb
            sid = batch_dict.get("scale_id")
            if isinstance(sid, torch.Tensor):
                if l3_packed is None:
                    l3_packed = {}
                l3_packed["scale_id"] = sid.to(device, non_blocking=nb)
            yrn = batch_dict.get("y_range_norm")
            if isinstance(yrn, torch.Tensor):
                if l3_packed is None:
                    l3_packed = {}
                l3_packed["y_range_norm"] = yrn.to(device, non_blocking=nb)
            # Precompute tiny per-sample CPU metadata from CPU seq before GPU transfer (zero GPU->CPU syncs)
            seq_cpu = batch_dict.get("seq")
            if isinstance(seq_cpu, torch.Tensor) and seq_cpu.device.type == "cpu" and seq_cpu.ndim == 2:
                _is_bf_ext = bool(getattr(model.cfg, "bekern_full", False))
                _sd_id = int(
                    (bekern_full.FULL_TOKEN_TO_ID if _is_bf_ext else data.TOKEN_TO_ID).get("<staff-def>", -1)
                )
                if l3_packed is None:
                    l3_packed = {}
                if _sd_id >= 0:
                    l3_packed["staves_per_sample"] = [int(x) for x in (seq_cpu[:, :64] == _sd_id).sum(dim=1).tolist()]
                if seq_cpu.shape[1] > 1:
                    _tgt_cpu = seq_cpu[:, 1:]
                    _non_c = (_tgt_cpu == PAD_ID) | (_tgt_cpu == EOS_ID)
                    if _is_bf_ext:
                        if isinstance(cps, torch.Tensor) and cps.device.type == "cpu" and cps.numel() == int(seq_cpu.shape[0]):
                            _pos_cpu = torch.arange(int(_tgt_cpu.shape[1]), dtype=torch.long).unsqueeze(0)
                            _non_c = _non_c | (_pos_cpu <= cps.view(-1, 1))
                        else:
                            _is_psc = _tgt_cpu == bekern_full.PREV_STATE_CLOSE_ID
                            _has_psc = _is_psc.any(dim=1)
                            if bool(_has_psc.any()):
                                _cps_inf = torch.where(
                                    _has_psc,
                                    _is_psc.to(torch.long).argmax(dim=1),
                                    torch.full((int(seq_cpu.shape[0]),), -1, dtype=torch.long),
                                )
                                _pos_cpu = torch.arange(int(_tgt_cpu.shape[1]), dtype=torch.long).unsqueeze(0)
                                _non_c = _non_c | (_pos_cpu <= _cps_inf.view(-1, 1))
                        for _sid in bekern_full.SCHEMA_TOKEN_IDS:
                            _non_c = _non_c | (_tgt_cpu == int(_sid))
                    l3_packed["has_content_cpu"] = [bool(x) for x in (~_non_c).any(dim=1).tolist()]
            return (
                lm.to(device, non_blocking=nb) if isinstance(lm, torch.Tensor) else None,
                tbi.to(device, non_blocking=nb) if isinstance(tbi, torch.Tensor) else None,
                tbt.to(device, non_blocking=nb) if isinstance(tbt, torch.Tensor) else None,
                l3_packed,
            )

        img_dtype = (
            torch.float32
            if (train_prose_head_only and prose_amp_dtype == torch.float16)
            else (torch.bfloat16 if use_bf16 else torch.float32)
        )
        if want_fp and fullpage_train_iter is not None:
            b = next(fullpage_train_iter)
            imgs = _images_to_device_float(
                b["images"], device, non_blocking=(device.type == "cuda"), dtype=img_dtype
            )
            if args.channels_last:
                imgs = imgs.to(memory_format=torch.channels_last)
            is_v1 = b.get("is_v1_schema")
            has_v1 = False
            if isinstance(is_v1, torch.Tensor):
                has_v1 = bool(is_v1.any())
                is_v1 = is_v1.to(device, non_blocking=(device.type == "cuda"))
            lm, tbi, tbt, l3_packed = _extract_bekern_extras(b)
            fp_sids = list(b.get("sample_ids", []))
            fp_doms = list(b.get("domains", []))
            if stream_telemetry is not None:
                fp_epoch_size = resolve_stream_telemetry_epoch_size(fp_strat_sampler, fp_train_ds)
                if fp_epoch_size > 0 and stream_telemetry_fp_epoch_samples >= fp_epoch_size:
                    stream_telemetry.reset_epoch()
                    stream_telemetry_fp_epoch_samples %= fp_epoch_size
                n_rec = record_batch_stream_telemetry(
                    stream_telemetry,
                    step=step_idx,
                    sample_ids=fp_sids,
                    domains=fp_doms,
                    batch_meta=b.get("stream_telemetry"),
                )
                stream_telemetry_fp_epoch_samples += n_rec
            return (
                imgs,
                b["seq"].to(device, non_blocking=(device.type == "cuda")),
                fp_sids,
                "fullpage",
                fp_doms,
                is_v1,
                has_v1,
                lm,
                tbi,
                tbt,
                l3_packed,
                _extract_paired_images(b),
                b.get("stream_telemetry"),
            )

        if mix_strip_domains:
            picked: List[Dict[str, Any]] = []
            picked_domains: List[str] = []
            n_hw = 0
            for _ in range(strip_batch_size):
                if strip_mixer.next_is_hw():
                    picked.append(_pop_strip(hw_strip_pool, hw_strip_train_iter, "hw_strip"))
                    picked_domains.append("hw_strip")
                    n_hw += 1
                else:
                    picked.append(_pop_strip(pr_strip_pool, strip_train_iter, "strip"))
                    picked_domains.append("printed")
            b = collate_uni_batch(
                picked,
                fixed_hw_buckets=bool(getattr(args, "fixed_hw_buckets", False)),
                max_seq_len=args.max_seq_len,
            )
            kind = "mixed_strip" if (0 < n_hw < strip_batch_size) else ("hw_strip" if n_hw > 0 else "strip")
            raw_doms = list(b.get("domains", []))
            doms = [
                (raw_doms[i] if (i < len(raw_doms) and raw_doms[i]) else picked_domains[i])
                for i in range(len(picked_domains))
            ]
            imgs = _images_to_device_float(
                b["images"], device, non_blocking=(device.type == "cuda"), dtype=img_dtype
            )
            if args.channels_last:
                imgs = imgs.to(memory_format=torch.channels_last)
            is_v1 = b.get("is_v1_schema")
            has_v1 = False
            if isinstance(is_v1, torch.Tensor):
                has_v1 = bool(is_v1.any())
                is_v1 = is_v1.to(device, non_blocking=(device.type == "cuda"))
            lm, tbi, tbt, l3_packed = _extract_bekern_extras(b)
            ms_sids = list(b.get("sample_ids", []))
            if stream_telemetry is not None:
                record_batch_stream_telemetry(
                    stream_telemetry,
                    step=step_idx,
                    sample_ids=ms_sids,
                    domains=doms,
                    batch_meta=b.get("stream_telemetry"),
                )
            return (
                imgs,
                b["seq"].to(device, non_blocking=(device.type == "cuda")),
                ms_sids,
                kind,
                doms,
                is_v1,
                has_v1,
                lm,
                tbi,
                tbt,
                l3_packed,
                _extract_paired_images(b),
                b.get("stream_telemetry"),
            )

        if strip_train_iter is not None and hw_strip_train_iter is not None:
            if strip_mixer.next_is_hw():
                b = next(hw_strip_train_iter)
                kind = "hw_strip"
            else:
                b = next(strip_train_iter)
                kind = "strip"
            imgs = _images_to_device_float(
                b["images"], device, non_blocking=(device.type == "cuda"), dtype=img_dtype
            )
            if args.channels_last:
                imgs = imgs.to(memory_format=torch.channels_last)
            is_v1 = b.get("is_v1_schema")
            has_v1 = False
            if isinstance(is_v1, torch.Tensor):
                has_v1 = bool(is_v1.any())
                is_v1 = is_v1.to(device, non_blocking=(device.type == "cuda"))
            lm, tbi, tbt, l3_packed = _extract_bekern_extras(b)
            st_sids = list(b.get("sample_ids", []))
            st_doms = list(b.get("domains", []))
            if stream_telemetry is not None:
                record_batch_stream_telemetry(
                    stream_telemetry,
                    step=step_idx,
                    sample_ids=st_sids,
                    domains=st_doms,
                    batch_meta=b.get("stream_telemetry"),
                )
            return (
                imgs,
                b["seq"].to(device, non_blocking=(device.type == "cuda")),
                st_sids,
                kind,
                st_doms,
                is_v1,
                has_v1,
                lm,
                tbi,
                tbt,
                l3_packed,
                _extract_paired_images(b),
                b.get("stream_telemetry"),
            )
        it = hw_strip_train_iter if hw_strip_train_iter is not None else strip_train_iter
        kind = "hw_strip" if hw_strip_train_iter is not None else "strip"
        assert it is not None
        b = next(it)
        imgs = _images_to_device_float(
            b["images"], device, non_blocking=(device.type == "cuda"), dtype=img_dtype
        )
        if args.channels_last:
            imgs = imgs.to(memory_format=torch.channels_last)
        is_v1 = b.get("is_v1_schema")
        has_v1 = False
        if isinstance(is_v1, torch.Tensor):
            has_v1 = bool(is_v1.any())
            is_v1 = is_v1.to(device, non_blocking=(device.type == "cuda"))
        lm, tbi, tbt, l3_packed = _extract_bekern_extras(b)
        st2_sids = list(b.get("sample_ids", []))
        st2_doms = list(b.get("domains", []))
        if stream_telemetry is not None:
            record_batch_stream_telemetry(
                stream_telemetry,
                step=step_idx,
                sample_ids=st2_sids,
                domains=st2_doms,
                batch_meta=b.get("stream_telemetry"),
            )
        return (
            imgs,
            b["seq"].to(device, non_blocking=(device.type == "cuda")),
            st2_sids,
            kind,
            st2_doms,
            is_v1,
            has_v1,
            lm,
            tbi,
            tbt,
            l3_packed,
            _extract_paired_images(b),
            b.get("stream_telemetry"),
        )

    def _eval_prose_head_val(val_ds: Dataset, bs: int, step_label: Any) -> Dict[str, Any]:
        from prose_layout_head import (  # type: ignore
            compute_prose_layout_loss,
            compute_prose_recall_metrics,
            decode_prose_boxes,
        )
        from prose_layout_gt import build_centernet_targets  # type: ignore

        prose_head = getattr(getattr(model, "encoder", None), "prose_layout_head", None)
        if prose_head is None:
            raise RuntimeError("prose_layout_head is None during prose validation")
        was_training = model.training
        was_prose_training = bool(prose_head.training)
        model.eval()
        loader = DataLoader(val_ds, batch_size=max(1, int(bs)), shuffle=False, num_workers=0, collate_fn=collate_uni_batch)
        all_preds: List[List[Dict[str, Any]]] = []
        all_gts: List[List[Dict[str, Any]]] = []
        loss_sums = {"total": 0.0, "hm": 0.0, "box": 0.0, "giou": 0.0, "orient": 0.0}
        n_batches = 0
        eval_img_dtype = (
            torch.float32
            if prose_amp_dtype == torch.float16
            else (torch.bfloat16 if (prose_amp_dtype == torch.bfloat16) else torch.float32)
        )
        amp_ctx_ev = (
            torch.autocast(device_type=device.type, dtype=prose_amp_dtype)
            if (prose_amp_dtype is not None and device.type == "cuda")
            else contextlib.nullcontext()
        )
        try:
            with torch.no_grad():
                for batch in loader:
                    imgs = _images_to_device_float(
                        batch["images"], device, non_blocking=(device.type == "cuda"), dtype=eval_img_dtype
                    )
                    chw = batch.get("content_hw_px")
                    if not isinstance(chw, torch.Tensor):
                        chw = torch.tensor(
                            [[float(imgs.shape[-2]), float(imgs.shape[-1])]], dtype=torch.float32
                        ).expand(int(imgs.shape[0]), 2)
                    elif chw.device.type != "cpu":
                        chw = chw.detach().cpu()
                    gt_boxes = batch.get("prose_gt_boxes") or [[] for _ in range(int(imgs.shape[0]))]
                    with amp_ctx_ev:
                        _, _, p3 = model.backbone(imgs, return_pyramid=True)
                        p_out = prose_head(p3.detach(), content_hw_px=chw)
                        p_tgt = build_centernet_targets(
                            gt_boxes, h3=int(p3.shape[2]), w3=int(p3.shape[3]), content_hw_px=chw
                        )
                        p_loss = compute_prose_layout_loss(p_out, p_tgt, class_weights=prose_class_weights_t)
                    loss_sums["total"] += float(p_loss["total_loss"].item())
                    loss_sums["hm"] += float(p_loss["heatmap_loss"].item())
                    loss_sums["box"] += float(p_loss["box_loss"].item())
                    loss_sums["giou"] += float(p_loss["giou_loss"].item())
                    loss_sums["orient"] += float(p_loss["orient_loss"].item())
                    n_batches += 1
                    decoded = decode_prose_boxes(
                        p_out["heatmap"], p_out["boxes_norm"], p_out["orient_logits"], score_thresh=0.35, topk=64
                    )
                    all_preds.extend(decoded)
                    all_gts.extend(list(gt_boxes))
        finally:
            if train_prose_head_only:
                model.eval()
                if was_prose_training:
                    prose_head.train()
            elif was_training:
                model.train()
        metrics = compute_prose_recall_metrics(all_preds, all_gts, iou_thresh=0.5)
        nb = max(1, n_batches)
        metrics["val_loss"] = round(loss_sums["total"] / nb, 4)
        metrics["val_hm_loss"] = round(loss_sums["hm"] / nb, 4)
        metrics["val_box_loss"] = round(loss_sums["box"] / nb, 4)
        metrics["val_giou_loss"] = round(loss_sums["giou"] / nb, 4)
        metrics["val_orient_loss"] = round(loss_sums["orient"] / nb, 4)
        per_cls_str = " ".join(
            f"{k}:{v:.2f}" for k, v in sorted(metrics["per_class_recall"].items())  # type: ignore[union-attr]
        )
        print(
            f"  [eval prose @ {step_label}] loss={metrics['val_loss']:.4f} "
            f"(hm={metrics['val_hm_loss']:.3f} giou={metrics['val_giou_loss']:.3f} orient={metrics['val_orient_loss']:.3f}) | "
            f"clsR@0.5={metrics['class_aware_recall']:.4f} agnR@0.5={metrics['class_agnostic_recall']:.4f} "
            f"P@0.5={metrics['precision']:.4f} orient={metrics['orient_acc']:.4f} "
            f"pn->comp={metrics['pn_to_comp']}/{metrics['pn_gt']} "
            f"nc_fp={metrics['nc_fp_pages']}/{metrics['nc_pages']} ({metrics['nc_fp_boxes']} boxes)",
            flush=True,
        )
        if per_cls_str:
            print(f"  [eval prose per-class R@0.5 @ {step_label}] {per_cls_str}", flush=True)
        return metrics

    def _run_eval_suite(step_label: Any) -> Dict[str, Any]:
        eval_rec: Dict[str, Any] = {"step": step_label}
        if train_prose_head_only and fullpage_val_ds is not None:
            fp_eval_bs = _fullpage_eval_batch_cap(device, eval_batch_size)
            pm = _eval_prose_head_val(fullpage_val_ds, fp_eval_bs, step_label)
            miss_rate = round(1.0 - float(pm["class_agnostic_recall"]), 6)
            eval_rec["prose_val"] = pm
            eval_rec["mean_val_ser"] = miss_rate
            eval_rec["mean_val_f1"] = float(pm["class_aware_recall"])
            eval_rec["composite_val_ser"] = miss_rate
            eval_rec["fullpage_val_ser"] = miss_rate
            eval_rec["fullpage_hw_val_ser"] = None
            return eval_rec
        val_sers: List[float] = []
        val_f1s: List[float] = []
        strip_sers: List[float] = []
        fp_eval_bs = _fullpage_eval_batch_cap(device, eval_batch_size)
        prev_cudnn_benchmark = bool(torch.backends.cudnn.benchmark)
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = False
        try:
            with torch.no_grad():
                for tag, val_ds, bs in (
                    ("strip_val", strip_val_ds, eval_batch_size),
                    ("hw_strip_val", hw_strip_val_ds, eval_batch_size),
                    ("fullpage_val", fullpage_val_ds, fp_eval_bs),
                    ("fullpage_hw_val", fullpage_hw_val_ds, fp_eval_bs),
                ):
                    if val_ds is None:
                        continue
                    m = eval_dataset_v2(
                        model,
                        val_ds,
                        device=device,
                        max_len=args.eval_max_len,
                        batch_size=bs,
                        use_bf16=use_bf16,
                    )
                    eval_rec[tag] = m
                    ser_v = float(m["ser"])
                    f1_v = float(m["token_f1"])
                    val_sers.append(ser_v)
                    val_f1s.append(f1_v)
                    if tag in ("strip_val", "hw_strip_val"):
                        strip_sers.append(ser_v)
                    print(
                        f"  [eval {tag} @ {step_label}] SER={ser_v:.4f} F1={f1_v:.4f} "
                        f"sys_exact={m['sys_count_exact']:.3f} comp={m['mean_compression_x']:.2f}x",
                        flush=True,
                    )
        finally:
            if device.type == "cuda":
                torch.backends.cudnn.benchmark = prev_cudnn_benchmark
        mean_ser = round(float(np.mean(val_sers)) if val_sers else float("inf"), 6)
        mean_f1 = round(float(np.mean(val_f1s)) if val_f1s else 0.0, 6)
        fp_ser = float(eval_rec["fullpage_val"]["ser"]) if "fullpage_val" in eval_rec else None
        fp_hw_ser = float(eval_rec["fullpage_hw_val"]["ser"]) if "fullpage_hw_val" in eval_rec else None
        if fp_ser is not None and fp_hw_ser is not None:
            if strip_sers:
                comp_ser = 0.45 * fp_ser + 0.35 * fp_hw_ser + 0.20 * float(np.mean(strip_sers))
            else:
                comp_ser = 0.55 * fp_ser + 0.45 * fp_hw_ser
            composite_ser = round(float(comp_ser), 6)
        else:
            composite_ser = mean_ser
        eval_rec["mean_val_ser"] = mean_ser
        eval_rec["mean_val_f1"] = mean_f1
        eval_rec["composite_val_ser"] = composite_ser
        eval_rec["fullpage_val_ser"] = round(fp_ser, 6) if fp_ser is not None else None
        eval_rec["fullpage_hw_val_ser"] = round(fp_hw_ser, 6) if fp_hw_ser is not None else None
        fp_s = f"{fp_ser:.4f}" if fp_ser is not None else "n/a"
        fp_hw_s = f"{fp_hw_ser:.4f}" if fp_hw_ser is not None else "n/a"
        print(
            f"  [eval summary @ {step_label}] composite_ser={composite_ser:.4f} "
            f"(mean_ser={mean_ser:.4f}, fp={fp_s}, fp_hw={fp_hw_s}, mean_f1={mean_f1:.4f})",
            flush=True,
        )
        return eval_rec

    history: List[Dict[str, Any]] = []
    train_log_jsonl_path: Optional[Path] = (
        (out_dir / "train_log.jsonl") if (out_dir is not None and not args.dry_run) else None
    )
    if had_resume and out_dir is not None:
        history = _load_train_log_history(out_dir, max_step=start_step)
        if train_log_jsonl_path is not None and history:
            # Rewrite truncated prefix once on resume so train_log.jsonl stays monotonic.
            tmp_jsonl = train_log_jsonl_path.with_name(train_log_jsonl_path.name + ".tmp")
            tmp_jsonl.parent.mkdir(parents=True, exist_ok=True)
            tmp_jsonl.write_text(
                "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in history),
                encoding="utf-8",
            )
            os.replace(tmp_jsonl, train_log_jsonl_path)
    eval_history: List[Dict[str, Any]] = []
    best_val_ser = resumed_best_val_ser
    best_ema_ser = resumed_best_ema_ser
    save_every_sec = max(0.0, float(args.save_every_minutes) * 60.0)
    save_ema_milestones = max(0, int(getattr(args, "save_ema_milestones", 4000)))
    ema_milestone_steps = parse_ema_milestone_steps(getattr(args, "ema_milestone_steps", ""))
    keep_ema_milestones = max(0, int(getattr(args, "keep_ema_milestones", 0)))
    best_min_step = max(0, int(getattr(args, "best_min_step", 0)))
    schema_mask_v1 = bool(getattr(args, "schema_mask_v1", True))
    text_aux_loss_weight = getattr(args, "text_aux_loss_weight", None)
    last_time_save = time.perf_counter()
    last_empty_cache_step = -25
    last_logged_hist_idx = len(history)
    zero_gn_scalar_t = torch.zeros((), device=device, dtype=torch.float32)
    zero_gn_pair_t = torch.zeros(2, device=device, dtype=torch.float32)

    _acc_keys: Tuple[str, ...] = (
        "loss",
        "ce_loss",
        "mtp_loss",
        "saliency_loss",
        "train_ink_recall",
        "sys_y_loss",
        "sys_count_loss",
        "stroke_hog_loss",
        "text_aux_loss",
        "text_gate_loss",
        "bd3_repair_loss",
        "kd_loss",
        "kd_gate_frac",
        "pseudo_struct_rkl_loss",
        "sys_staff_bar_loss",
        "cross_style_kl_loss",
        "logit_z_loss",
        "style_adv_loss",
        "g11_dual_view_loss",
        "tag_insert_loss",
        "jepa_loss",
        "prose_layout_loss",
        "vertical_spatial_loss",
    )
    _kd_gate_acc_idx = _acc_keys.index("kd_gate_frac")
    _acc_idx = {k: i for i, k in enumerate(_acc_keys)}

    def _run_inprocess_canary_step(
        cur_step: int,
        *,
        baseline: Optional[Dict[str, Any]] = None,
        tag: str = "sft",
    ) -> Optional[Dict[str, Any]]:
        """Run OMR-only EMA in-process canary under force_eager + inference_mode (Gate 3)."""
        del baseline  # reserved for future relative-delta checks
        _amp_dt: Optional[torch.dtype] = None
        if use_bf16 and device.type == "cuda":
            try:
                from amp_utils import resolve_cuda_amp_dtype  # type: ignore

                _amp_dt = resolve_cuda_amp_dtype(device)
            except Exception:
                _amp_dt = torch.bfloat16
        return _run_inprocess_canary_hook(
            model=model,
            cfg=cfg,
            manifest_path=_canary_manifest_arg,
            device=device,
            step=int(cur_step),
            tag=tag,
            canary_root=_canary_root_arg,
            out_dir=out_dir,
            dry_run=bool(args.dry_run),
            amp_dtype=_amp_dt,
            max_dim=int(getattr(args, "fullpage_max_dim", 1280) or 1280),
            max_new_tokens=min(
                2560,
                int(getattr(args, "max_seq_len", 0) or getattr(cfg, "max_dec_len", 0) or 2560),
            ),
            gpu_ema=gpu_ema,
            qat_ctrl=qat_ctrl,
            opt=opt,
            pg_mod=_pg_mod,
        )
    g11_style_adv_weight = float(getattr(args, "g11_style_adv_weight", 0.0) or 0.0)
    g11_dual_view_prob = float(getattr(args, "g11_dual_view_prob", 0.0) or 0.0)
    g11_visual_group_dro: Optional[VisualGroupDRO] = (
        VisualGroupDRO() if bool(getattr(args, "g11_visual_group_dro", False)) else None
    )
    g11_directed_realhw_style_prob = float(getattr(args, "g11_directed_realhw_style_prob", 0.0) or 0.0)
    g11_directed_realhw_style: Optional[DirectedRealHWStyleTransfer] = (
        DirectedRealHWStyleTransfer(p=g11_directed_realhw_style_prob, maxlen=64)
        if g11_directed_realhw_style_prob > 0.0
        else None
    )
    if g11_visual_group_dro is not None and saved_visual_group_dro_state is not None:
        g11_visual_group_dro.load_state_dict(saved_visual_group_dro_state)
        print(
            f"[UniOMRv2 g11-dro] restored VisualGroupDRO state from resume ckpt "
            f"(groups={len(g11_visual_group_dro.group_weights)})",
            flush=True,
        )
    g11_stage = 1 if bekern_stage == 1 else 2
    aux_cooldown_decay = bool(getattr(args, "aux_cooldown_decay", True))
    ce_inv_freq_gamma = float(getattr(args, "ce_inv_freq_gamma", 0.0) or 0.0)
    ce_inv_freq_weights: Optional[torch.Tensor] = None
    if ce_inv_freq_gamma > 0.0 and fp_train_ds is not None and len(fp_train_ds) > 0:
        _v_if = int(getattr(cfg, "vocab_size", VOCAB_SIZE))
        _tok_counts = torch.zeros(_v_if, dtype=torch.long)
        _is_bf_if = bool(getattr(cfg, "bekern_full", False))
        _tok2id_if = bekern_full.FULL_TOKEN_TO_ID if _is_bf_if else data.TOKEN_TO_ID
        _pairs_if = getattr(fp_train_ds, "pairs", ()) or ()
        _n_scan = min(len(_pairs_if), 4000)
        _step_scan = max(1, len(_pairs_if) // max(1, _n_scan))
        for _pi in range(0, len(_pairs_if), _step_scan):
            _ent = _pairs_if[_pi]
            _bks = _ent.get("bekerns") if isinstance(_ent, dict) else (_ent[1] if len(_ent) > 1 else None)
            if not _bks:
                continue
            for _bk_item in (_bks if isinstance(_bks, (list, tuple)) else [_bks]):
                _txt = ""
                if isinstance(_bk_item, Path) and _bk_item.is_file():
                    try:
                        _txt = _bk_item.read_text(encoding="utf-8", errors="replace")
                    except Exception:
                        _txt = ""
                elif isinstance(_bk_item, str):
                    if os.path.isfile(_bk_item):
                        try:
                            _txt = Path(_bk_item).read_text(encoding="utf-8", errors="replace")
                        except Exception:
                            _txt = ""
                    else:
                        _txt = _bk_item
                for _t in _txt.split():
                    _tid = _tok2id_if.get(_t)
                    if _tid is not None and 0 <= int(_tid) < _v_if:
                        _tok_counts[int(_tid)] += 1
        ce_inv_freq_weights = build_inv_freq_token_weights(
            _tok_counts, gamma=ce_inv_freq_gamma, max_weight=3.5, device=device, dtype=torch.float32
        )
        print(
            f"[UniOMRv2 data] ce_inv_freq_weights enabled (gamma={ce_inv_freq_gamma:.2f}, "
            f"active_vocab={int((_tok_counts > 0).sum().item())}/{_v_if}, "
            f"min={float(ce_inv_freq_weights.min().item()):.2f}, max={float(ce_inv_freq_weights.max().item()):.2f})",
            flush=True,
        )
    pending_history_meta: List[Tuple[int, str, float, float, int, int]] = []
    pending_history_vals: List[torch.Tensor] = []
    pending_history_gn: List[torch.Tensor] = []
    pending_history_rlvr: List[Optional[Dict[str, float]]] = []

    def _flush_pending_history() -> None:
        if not pending_history_vals:
            return
        # Single batched D2H transfer for all steps accumulated since the last log.
        vals_cpu = torch.stack(pending_history_vals, dim=0).cpu().tolist()
        gn_cpu = torch.stack(pending_history_gn, dim=0).cpu().tolist()
        new_rows: List[Dict[str, Any]] = []
        for meta, row_vals, gn_vals, rlvr_extra in zip(
            pending_history_meta, vals_cpu, gn_cpu, pending_history_rlvr
        ):
            s_idx, s_kind, s_lr, s_kd, s_nin, s_nout = meta
            row: Dict[str, Any] = {
                "step": s_idx,
                "kind": s_kind,
                "lr": s_lr,
                "kd_alpha": s_kd,
                "n_in": s_nin,
                "n_out": s_nout,
                "grad_norm_muon": float(gn_vals[0]),
                "grad_norm_adamw": float(gn_vals[1]),
            }
            for k_name, v in zip(_acc_keys, row_vals):
                row[k_name] = float(v)
            if rlvr_extra is not None:
                row.update(rlvr_extra)
            history.append(row)
            new_rows.append(row)
        if train_log_jsonl_path is not None and new_rows:
            _append_jsonl_rows(train_log_jsonl_path, new_rows)
        pending_history_meta.clear()
        pending_history_vals.clear()
        pending_history_gn.clear()
        pending_history_rlvr.clear()

    ckpt_executor: Optional[ThreadPoolExecutor] = (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="ckpt-save")
        if (out_dir is not None and not args.dry_run)
        else None
    )
    pending_ckpt_future: Optional[Future[Any]] = None

    def _wait_pending_ckpt() -> None:
        nonlocal pending_ckpt_future
        if pending_ckpt_future is not None:
            fut = pending_ckpt_future
            pending_ckpt_future = None
            fut.result()

    nonfinite_grad_skips = 0
    perf_gate_enabled = bool(getattr(args, "perf_gate", False))
    perf_step_times: List[float] = []
    perf_data_times: List[float] = []
    perf_grad_norms: List[float] = []
    perf_peak_vram_mib: float = 0.0
    if perf_gate_enabled and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _req_drop_step = getattr(args, "teacher_drop_step", None)
    eff_teacher_drop_step = (
        int(_req_drop_step)
        if _req_drop_step is not None
        else (6000 if str(getattr(args, "preset", "") or "").strip().lower() == "v3_rebalanced_140m" else 0)
    )
    wsd_decay_shape = str(getattr(args, "wsd_decay_shape", "1-sqrt"))
    wsd_decay_start, wsd_decay_steps = (
        wsd_decay_bounds(steps, int(args.warmup_steps), float(args.wsd_decay_frac))
        if str(args.lr_schedule).lower() == "wsd"
        else (steps, 0)
    )
    save_pre_cooldown = bool(getattr(args, "save_pre_cooldown", True))
    pre_cooldown_saved = False
    _base_symbol_soup_prob = float(max(0.0, min(1.0, float(getattr(args, "online_jit_symbol_soup_prob", 0.0) or 0.0))))
    _symbol_soup_cooldown_decayed = False
    dyn_bs_max = int(getattr(args, "dynamic_bs_max", 0) or 0)
    target_fp_eff_bs = max(1, int(args.batch_size)) * grad_accum
    selective_ckpt_req = bool(getattr(args, "selective_grad_checkpoint", False)) and bool(args.grad_checkpoint)
    selective_ckpt_px_thr = int(getattr(args, "selective_ckpt_px_thr", 2_800_000) or 2_800_000)
    selective_ckpt_full_px_thr = int(getattr(args, "selective_ckpt_full_px_thr", 4_200_000) or 4_200_000)
    selective_ckpt_bt_thr = int(getattr(args, "selective_ckpt_bt_thr", 2560) or 2560)
    selective_ckpt_oom_tripped = False
    orig_cfg_grad_ckpt = bool(model.cfg.grad_checkpoint)
    orig_bb_grad_ckpt = bool(getattr(getattr(model, "backbone", None), "grad_checkpoint", orig_cfg_grad_ckpt))
    if selective_ckpt_req:
        print(
            f"[UniOMRv2 perf] selective_grad_checkpoint enabled: "
            f"px_thr={selective_ckpt_px_thr:,}, full_px_thr={selective_ckpt_full_px_thr:,}, "
            f"bt_thr={selective_ckpt_bt_thr}",
            flush=True,
        )
    _reg_cooldown_decay = bool(getattr(args, "reg_cooldown_decay", False))
    _raw_m_reg = model._orig_mod if hasattr(model, "_orig_mod") else model
    _reg_dropout_modules: List[Tuple[nn.Dropout, float]] = (
        [(_m, float(_m.p)) for _m in _raw_m_reg.modules() if isinstance(_m, nn.Dropout) and _m.p > 0.0]
        if _reg_cooldown_decay
        else []
    )
    _reg_base_rope_jitter = float(getattr(cfg, "rope_jitter", 0.0))

    # Opt-in Online HPO Controller (--online-hpo-every N, default 0 = off -> bit-identical)
    online_hpo_every = max(0, int(getattr(args, "online_hpo_every", 0) or 0))
    online_hpo: Optional[OnlineHPOController] = None
    online_hpo_val_slice: List[Tuple[UniFullPageDataset, int, str]] = []

    def _apply_online_hpo_state(ctrl: OnlineHPOController) -> None:
        if ctrl.enable_buckets and fp_strat_sampler is not None:
            apply_bucket_weights_to_sampler(fp_strat_sampler, ctrl.bucket_weights)
        if "aug_prob" in ctrl.continuous_arms:
            new_ap = float(ctrl.knobs["aug_prob"])
            for _ds_a in (fp_train_ds, st_train_ds, hw_train_ds):
                if _ds_a is not None:
                    _ds_a.aug_prob = new_ap
                    if hasattr(_ds_a, "_base_aug_prob"):
                        _ds_a._base_aug_prob = new_ap
        if "tok_dropout" in ctrl.continuous_arms and hasattr(_raw_m_reg, "cfg"):
            _raw_m_reg.cfg.tok_dropout = float(ctrl.knobs["tok_dropout"])
        if "online_rust_degrade_prob" in ctrl.continuous_arms and "online_rust_degrade_prob" in ctrl.knobs:
            new_dp = float(ctrl.knobs["online_rust_degrade_prob"])
            for _ds_d in (fp_train_ds, st_train_ds, hw_train_ds):
                if _ds_d is not None and hasattr(_ds_d, "online_rust_degrade_prob"):
                    _ds_d.online_rust_degrade_prob = new_dp
                    if hasattr(_ds_d, "_base_online_rust_degrade_prob"):
                        _ds_d._base_online_rust_degrade_prob = new_dp

    if online_hpo_every > 0:
        _init_hpo_weights = (
            dict(getattr(fp_strat_sampler, "raw_weights", {}) or fp_strat_sampler.active_weights)
            if fp_strat_sampler is not None
            else dict(STRATIFIED_FULLPAGE_WEIGHTS_V14_ITER30)
        )
        _hpo_log_path = (
            (out_dir / "online_hpo_log.jsonl")
            if (out_dir is not None and not args.dry_run)
            else None
        )
        online_hpo = OnlineHPOController(
            bucket_weights=_init_hpo_weights,
            initial_knobs={
                "kd_alpha": float(args.kd_alpha),
                "kd_prob": float(getattr(args, "kd_prob", 1.0)),
                "aug_prob": float(args.aug_prob),
                "tok_dropout": float(args.tok_dropout),
                "lr_mult": 1.0,
                "online_rust_degrade_prob": float(getattr(args, "online_rust_degrade_prob", 0.65)),
            },
            arms=str(getattr(args, "online_hpo_arms", "buckets,kd_alpha,aug_prob,tok_dropout,lr_mult")),
            eta=float(getattr(args, "online_hpo_eta", 0.35)),
            log_path=_hpo_log_path,
        )
        if saved_online_hpo_state is not None:
            online_hpo.load_state_dict(saved_online_hpo_state)
            _apply_online_hpo_state(online_hpo)
            print(
                f"[UniOMRv2 online-hpo] restored state from resume ckpt "
                f"(step_count={online_hpo.step_count}, knobs={online_hpo.knobs})",
                flush=True,
            )
        _hpo_split_iter30 = _resolve_hpo_split_iter30(
            fp_strat_sampler,
            getattr(args, "stratified_preset", None),
        )
        _hpo_split_real_hw_staves = bool(
            getattr(fp_strat_sampler, "split_real_hw_staves", False)
            or str(getattr(args, "stratified_preset", "") or "").strip().lower() == "v15_iter38"
        )
        online_hpo_val_slice = _build_online_hpo_val_slice(
            fullpage_val_ds,
            fullpage_hw_val_ds,
            max_pages=64,
            split_iter30_buckets=_hpo_split_iter30,
            split_real_hw_staves=_hpo_split_real_hw_staves,
        )
        print(
            f"[UniOMRv2 online-hpo] enabled every={online_hpo_every} eta={online_hpo.eta:.2f} "
            f"arms={','.join(online_hpo.arms)} val_slice={len(online_hpo_val_slice)}p",
            flush=True,
        )

    if stream_telemetry_path is not None:
        stream_telemetry = StreamVarianceTelemetry(
            out_path=stream_telemetry_path,
            sample_rate=0.10,
            seed=int(args.seed),
            flush_every=4096,
            append=bool(had_resume),
        )
        print(
            f"[UniOMRv2 stream-telemetry] enabled: path={stream_telemetry_path} "
            f"interval={stream_telemetry_interval} sample_rate=0.10",
            flush=True,
        )

    try:
        for step in range(start_step + 1, steps + 1):
            last_stream_telemetry_step = step
            t_step_start = time.perf_counter()
            step_data_wait_s = 0.0
            step_frac = float(step) / float(max(1, steps))
            if aug_curriculum_ramp:
                aug_st: Optional[Dict[str, float]] = None
                if fp_train_ds is not None:
                    aug_st = fp_train_ds.set_aug_curriculum_step(step_frac)
                if st_train_ds is not None:
                    st_train_ds.set_aug_curriculum_step(step_frac)
                if hw_train_ds is not None:
                    hw_train_ds.set_aug_curriculum_step(step_frac)
                if aug_st is not None:
                    cur_phase = (
                        "warmup"
                        if step_frac <= 0.20
                        else ("ramp" if step_frac <= 0.85 else "cooldown")
                    )
                    if cur_phase != _aug_ramp_last_phase:
                        _aug_ramp_last_phase = cur_phase
                        print(
                            f"[UniOMRv2 aug-ramp] step {step}/{steps} ({step_frac:.2%}) phase={cur_phase} "
                            f"severity={aug_st['severity']:.3f} aug_prob={aug_st['aug_prob']:.3f} "
                            f"clean_frac={aug_st['clean_frac']:.3f}",
                            flush=True,
                        )
            if _reg_cooldown_decay and step_frac > 0.85:
                _reg_scale = max(0.0, 1.0 - (step_frac - 0.85) / 0.15)
                for _mod, _orig_p in _reg_dropout_modules:
                    _mod.p = _orig_p * _reg_scale
                if hasattr(_raw_m_reg, "cfg"):
                    _base_td = (
                        float(online_hpo.knobs["tok_dropout"])
                        if (online_hpo is not None and "tok_dropout" in online_hpo.continuous_arms)
                        else float(args.tok_dropout)
                    )
                    _raw_m_reg.cfg.tok_dropout = _base_td * _reg_scale
                if hasattr(_raw_m_reg, "encoder"):
                    if hasattr(_raw_m_reg.encoder, "axial_rope"):
                        _raw_m_reg.encoder.axial_rope.rope_jitter = _reg_base_rope_jitter * _reg_scale
                    if hasattr(_raw_m_reg.encoder, "rope2d"):
                        _raw_m_reg.encoder.rope2d.rope_jitter = _reg_base_rope_jitter * _reg_scale
            if prog_res_sched and fp_train_ds is not None:
                target_fp_dim = resolve_prog_res_dim(prog_res_sched, step_frac)
                if target_fp_dim is not None and int(fp_train_ds.fullpage_max_dim) != int(target_fp_dim):
                    prev_dim = int(fp_train_ds.fullpage_max_dim)
                    fp_train_ds.fullpage_max_dim = int(target_fp_dim)
                    if fp_batch_sampler is not None:
                        fp_batch_sampler.base_dim = int(target_fp_dim)
                    print(
                        f"[UniOMRv2 prog-res] step {step}/{steps}: fullpage_max_dim {prev_dim} -> {target_fp_dim}",
                        flush=True,
                    )
            cur_cass_prob = compute_cass_prob(
                step_frac,
                float(args.cass_prob),
                float(getattr(args, "cass_prob_end", 0.0)),
                cass_start_frac,
            )

            if qat_ctrl is not None and (not qat_ctrl.enabled) and step >= qat_start_step:
                qat_ctrl.enable()
                print(
                    f"[UniOMRv2 QAT-INT4] enabled on {qat_ctrl.num_layers} Linear layers "
                    f"(block_size={qat_ctrl.block_size}) at step {step}/{steps}",
                    flush=True,
                )

            cur_lr = _lr_for_step(
                step,
                steps,
                float(args.lr),
                int(args.warmup_steps),
                min_lr_ratio=float(args.min_lr_ratio),
                schedule=str(args.lr_schedule),
                wsd_decay_frac=float(args.wsd_decay_frac),
                wsd_decay_shape=wsd_decay_shape,
            )
            if online_hpo is not None and "lr_mult" in online_hpo.continuous_arms:
                cur_lr = cur_lr * float(online_hpo.knobs["lr_mult"])
            lr_scale = cur_lr / max(1e-12, float(args.lr))
            opt.set_lr(lr_scale)
            if opt.mode == "muon+adamw" and muon_cooldown_wd >= 0.0:
                cur_muon_wd = compute_muon_wd_for_step(
                    step=step,
                    total_steps=steps,
                    warmup_steps=int(args.warmup_steps),
                    base_wd=_eff_muon_wd,
                    cooldown_wd=muon_cooldown_wd,
                    schedule=str(args.lr_schedule),
                    wsd_decay_frac=float(args.wsd_decay_frac),
                )
                opt.set_muon_weight_decay(cur_muon_wd)
            cur_sys_aux_scale, cur_text_aux_scale = compute_aux_cooldown_scales(
                step=step,
                total_steps=steps,
                warmup_steps=int(args.warmup_steps),
                schedule=str(args.lr_schedule),
                wsd_decay_frac=float(args.wsd_decay_frac),
                enabled=aux_cooldown_decay,
            )
            if (
                jit_render_pool is not None
                and _base_symbol_soup_prob > 0.0
                and (not _symbol_soup_cooldown_decayed)
                and wsd_decay_steps > 0
                and wsd_decay_start > 0
                and step >= wsd_decay_start
            ):
                _decayed_soup = round(_base_symbol_soup_prob / 4.0, 6)
                _upd_soup = getattr(jit_render_pool, "update_weights", None)
                if callable(_upd_soup):
                    _upd_soup(symbol_soup_prob=_decayed_soup)
                _symbol_soup_cooldown_decayed = True
                print(
                    f"  [UniOMRv2 symbol-soup cooldown @ step {step}] decayed online_jit_symbol_soup_prob "
                    f"{_base_symbol_soup_prob:.4f} -> {_decayed_soup:.4f} (4x WSD cooldown calibration)",
                    flush=True,
                )

            kd_stop_frac = float(getattr(args, "kd_stop_frac", 1.0))
            stop_frac_step = (
                max(1, int(math.ceil(kd_stop_frac * float(steps) - 1e-12)))
                if kd_stop_frac < 1.0
                else 0
            )
            eff_kd_drop_step = (
                min(eff_teacher_drop_step, stop_frac_step)
                if (eff_teacher_drop_step > 0 and stop_frac_step > 0)
                else (eff_teacher_drop_step if eff_teacher_drop_step > 0 else stop_frac_step)
            )
            hit_drop_step = eff_teacher_drop_step > 0 and step >= eff_teacher_drop_step
            hit_stop_frac = kd_stop_frac < 1.0 and (float(step) / float(max(1, steps))) >= kd_stop_frac
            if hit_drop_step or hit_stop_frac:
                if teacher_v1 is not None:
                    del teacher_v1
                    teacher_v1 = None
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    print(
                        f"[UniOMRv2 KD] stopped and freed frozen v1 teacher at step {step}/{steps} "
                        f"(teacher_drop_step={eff_teacher_drop_step}, kd_stop_frac={kd_stop_frac:.2f})",
                        flush=True,
                    )
                cur_kd_alpha = 0.0
            else:
                _base_kd_alpha = (
                    float(online_hpo.knobs["kd_alpha"])
                    if (online_hpo is not None and "kd_alpha" in online_hpo.continuous_arms)
                    else float(args.kd_alpha)
                )
                cur_kd_alpha = kd_alpha_for_step(
                    step,
                    steps,
                    _base_kd_alpha,
                    anneal_last_frac=0.25,
                    teacher_drop_step=eff_kd_drop_step,
                ) if (teacher_v1 is not None or teacher_cache is not None) else 0.0

            step_is_fp = _step_is_fullpage(step)
            use_dyn_step = bool(step_is_fp and dyn_bs_max > 1 and use_real_data)
            step_ga = grad_accum if step_is_fp else strip_grad_accum
            inv_ga = 1.0 / float(step_ga)
            is_rlvr_step = bool(
                rlvr_enabled
                and (rlvr_ref_model is not None)
                and (step % max(1, int(getattr(args, "rlvr_every", 2))) == 0)
            )
            _rlvr_mps_raw = getattr(args, "rlvr_micros_per_step", 2)
            _rlvr_mps_cap = 2 if _rlvr_mps_raw is None else max(0, int(_rlvr_mps_raw))
            rlvr_capped_step = bool(is_rlvr_step and _rlvr_mps_cap > 0)
            eff_rlvr_micros = (
                max(1, _rlvr_mps_cap if use_dyn_step else min(step_ga, _rlvr_mps_cap))
                if rlvr_capped_step
                else step_ga
            )

            opt.zero_grad(set_to_none=True)
            # Accumulate loss scalars on-device to avoid per-micro-batch GPU-CPU sync stalls.
            acc_t = torch.zeros(len(_acc_keys), device=device, dtype=torch.float32)
            kd_gate_num = torch.zeros((), device=device, dtype=torch.float32)
            kd_gate_den = torch.zeros((), device=device, dtype=torch.float32)
            last_n_in = 0
            last_n_out = 0
            last_kind = args.curriculum
            oom_hit = False
            accum_samples = 0
            micro = 0
            step_dual_view_used = False
            if g11_visual_group_dro is not None:
                g11_visual_group_dro.clear_buffer()
            step_rlvr_acc: Optional[Dict[str, float]] = None
            step_rlvr_w_sum: float = 0.0
            jepa_step_ran = False
            if jepa_opt is not None:
                jepa_opt.zero_grad(set_to_none=True)

            while (
                (micro < eff_rlvr_micros)
                if rlvr_capped_step
                else ((accum_samples < target_fp_eff_bs) if use_dyn_step else (micro < step_ga))
            ):
                use_jepa_micro = (
                    step_is_fp
                    and (not is_rlvr_step)
                    and micro > 0
                    and jepa_head is not None
                    and jepa_loader is not None
                    and jepa_prob > 0.0
                    and random.random() < jepa_prob
                )
                if use_jepa_micro:
                    from jepa_hw_ssl import (  # type: ignore
                        anisotropic_staff_measure_mask,
                        compute_jepa_hw_ssl_loss,
                    )

                    assert jepa_head is not None and jepa_loader is not None
                    _t_jd0 = time.perf_counter()
                    jepa_bs = max(1, int(args.batch_size))
                    jepa_imgs = jepa_loader.sample_batch(jepa_bs).to(device=device, non_blocking=(device.type == "cuda"))
                    step_data_wait_s += time.perf_counter() - _t_jd0
                    micro_bs = max(1, int(jepa_imgs.shape[0]))
                    micro_w = (float(micro_bs) / float(target_fp_eff_bs)) if use_dyn_step else inv_ga
                    try:
                        _raw_m_j = model._orig_mod if hasattr(model, "_orig_mod") else model
                        _need_band_sc_j = (
                            getattr(_raw_m_j, "band_bias_alpha", None) is not None
                            and getattr(_raw_m_j, "vprofile_struct_head", None) is None
                        )
                        _eff_hog_w_j = float(args.stroke_hog_weight)
                        _need_hog_j = _eff_hog_w_j > 0.0 and getattr(_raw_m_j, "stroke_hog_head", None) is not None
                        _amp_ctx_j = (
                            torch.autocast(device_type=device.type, dtype=torch.bfloat16)
                            if (use_bf16 and device.type == "cuda")
                            else contextlib.nullcontext()
                        )
                        was_tr_j = model.training
                        model.eval()
                        try:
                            with torch.no_grad(), _amp_ctx_j:
                                if gpu_ema is not None:
                                    ema_out_j = torch.func.functional_call(
                                        model,
                                        gpu_ema.shadow,
                                        args=(jepa_imgs,),
                                        kwargs={"tgt_ids": None, "encode_only": True, "return_aux": False},
                                    )
                                else:
                                    ema_out_j = model(
                                        jepa_imgs,
                                        tgt_ids=None,
                                        encode_only=True,
                                        return_aux=False,
                                    )
                        finally:
                            model.train(was_tr_j)

                        ema_rinfo_j = ema_out_j["router_info"]
                        mem_ema_j = ema_out_j["mem_final"].detach()
                        _m_min_raw = float(getattr(args, "jepa_mask_min", 0.0) or 0.0)
                        _m_max_raw = float(getattr(args, "jepa_mask_max", 0.0) or 0.0)
                        _m_min = _m_min_raw if _m_min_raw > 0.0 else 0.30
                        _m_max = _m_max_raw if _m_max_raw > 0.0 else 0.50
                        fg_mask_j = anisotropic_staff_measure_mask(
                            ema_rinfo_j["grid_hw"],
                            ema_rinfo_j["kept_idx"],
                            mask_min=_m_min,
                            mask_max=_m_max,
                        )
                        with _amp_ctx_j:
                            with _skip_dead_aux_heads(
                                model,
                                skip_sys_y=True,
                                skip_sys_count=not _need_band_sc_j,
                                skip_staff_seg=True,
                                skip_stroke_hog=not _need_hog_j,
                            ):
                                stu_mem_levels_j, stu_aux_j, stu_rinfo_j = _raw_m_j.encode_image(
                                    jepa_imgs,
                                    return_aux=_need_hog_j,
                                    forced_router_state=ema_rinfo_j,
                                    jepa_fg_mask=fg_mask_j,
                                    jepa_mask_token=jepa_head.mask_token,
                                )
                            jepa_losses = compute_jepa_hw_ssl_loss(
                                jepa_head,
                                stu_mem_levels_j[-1],
                                mem_ema_j,
                                fg_mask_j,
                                vis_anchor_weight=float(getattr(args, "jepa_vis_anchor_weight", 0.0) or 0.0),
                                vicreg_var_weight=float(getattr(args, "jepa_vicreg_var_weight", 0.0) or 0.0),
                                vicreg_cov_weight=float(getattr(args, "jepa_vicreg_cov_weight", 0.0) or 0.0),
                                stroke_hog_pred=stu_aux_j.get("stroke_hog_pred"),
                                images=jepa_imgs,
                                stroke_hog_weight=_eff_hog_w_j,
                            )
                        _j_w_raw = float(getattr(args, "jepa_loss_weight", 0.0) or 0.0)
                        _eff_j_w = _j_w_raw if _j_w_raw > 0.0 else 1.0
                        _j_total = jepa_losses["loss"] * _eff_j_w
                        (_j_total * micro_w).backward()
                        with torch.no_grad():
                            zero_s_j = _j_total.new_zeros((), dtype=torch.float32)
                            acc_t.add_(
                                torch.stack(
                                    [
                                        _j_total.detach().float()
                                        if k_name in ("loss", "jepa_loss")
                                        else (
                                            jepa_losses["stroke_hog_loss"].detach().float()
                                            if k_name == "stroke_hog_loss"
                                            else zero_s_j
                                        )
                                        for k_name in _acc_keys
                                    ]
                                ),
                                alpha=micro_w,
                            )
                        jepa_step_ran = True
                        last_n_in = int(stu_rinfo_j["n_in"])
                        last_n_out = int(stu_rinfo_j["n_out"])
                        last_kind = "jepa_hw_ssl"
                        accum_samples += micro_bs
                        micro += 1
                        del ema_out_j, mem_ema_j, stu_mem_levels_j, stu_aux_j, jepa_losses, jepa_imgs
                        continue
                    except Exception as e:
                        if device.type == "cuda" and "out of memory" in str(e).lower():
                            print(f"  [WARN OOM skip] step {step} micro {micro} kind=jepa_hw_ssl", flush=True)
                            oom_hit = True
                            opt.zero_grad(set_to_none=True)
                            if jepa_opt is not None:
                                jepa_opt.zero_grad(set_to_none=True)
                            torch.cuda.empty_cache()
                            break
                        raise

                _t_d0 = time.perf_counter()
                (
                    images,
                    seq,
                    sample_ids,
                    kind,
                    domains,
                    is_v1_schema,
                    has_v1_schema,
                    batch_layer_masks,
                    batch_text_byte_inputs,
                    batch_text_byte_targets,
                    batch_l3_packed,
                    batch_paired_images,
                    batch_stream_telemetry,
                ) = _next_batch(
                    step, micro, want_fp=step_is_fp
                )
                step_data_wait_s += time.perf_counter() - _t_d0
                micro_bs = max(1, int(images.shape[0]))
                if rlvr_capped_step:
                    micro_w = 1.0 / float(eff_rlvr_micros)
                else:
                    micro_w = (float(micro_bs) / float(target_fp_eff_bs)) if use_dyn_step else inv_ga
                cs_kl_w = float(getattr(args, "cross_style_kl_weight", 0.0) or 0.0)
                if cs_kl_w > 0.0 and batch_paired_images is None:
                    raise ValueError(
                        "--cross-style-kl-weight > 0 requires paired-view batches "
                        "('paired_images' key in batch), got None! Refusing silent no-op."
                    )
                if selective_ckpt_req and (not selective_ckpt_oom_tripped):
                    _apply_selective_grad_checkpoint(
                        model,
                        images,
                        seq,
                        px_thr=selective_ckpt_px_thr,
                        full_px_thr=selective_ckpt_full_px_thr,
                        bt_thr=selective_ckpt_bt_thr,
                    )
                try:
                    use_rlvr_step = is_rlvr_step
                    if use_rlvr_step:
                        _cur_rlvr_temp = (
                            rlvr_adaptive_ctrl.temp
                            if rlvr_adaptive_ctrl is not None
                            else float(getattr(args, "rlvr_temp", 0.85))
                        )
                        _cur_rlvr_kl_beta = (
                            rlvr_adaptive_ctrl.kl_beta
                            if rlvr_adaptive_ctrl is not None
                            else float(getattr(args, "rlvr_kl_beta", 0.04))
                        )
                        _rlvr_max_len_cap = max(1, int(getattr(args, "rlvr_max_len", 1536) or 1536))
                        rlvr_losses, rlvr_stats = rlvr_grpo_step(
                            model,
                            rlvr_ref_model,
                            images,
                            seq,
                            id2tok=rlvr_id2tok,
                            group_size=int(getattr(args, "rlvr_group_size", 4)),
                            temperature=_cur_rlvr_temp,
                            top_p=float(getattr(args, "rlvr_top_p", 0.92)),
                            kl_beta=_cur_rlvr_kl_beta,
                            clip_eps=float(getattr(args, "rlvr_clip_eps", 0.20)),
                            max_len=(
                                min(int(args.seq_len), 32)
                                if args.dry_run
                                else min(int(seq.shape[1]) + 128, _rlvr_max_len_cap)
                            ),
                            dense_prm=bool(getattr(args, "rlvr_dense_prm", True)),
                            dense_prm_alpha=float(getattr(args, "rlvr_dense_prm_alpha", 0.35)),
                            use_bf16=use_bf16,
                            device=device,
                        )
                        (rlvr_losses["loss"] * micro_w).backward()
                        with torch.no_grad():
                            zero_s = rlvr_losses["loss"].new_zeros((), dtype=torch.float32)
                            acc_t.add_(
                                torch.stack(
                                    [
                                        rlvr_losses["loss"].detach().float()
                                        if k_name == "loss"
                                        else zero_s
                                        for k_name in _acc_keys
                                    ]
                                ),
                                alpha=micro_w,
                            )
                        if step_rlvr_acc is None:
                            step_rlvr_acc = {}
                        _rlvr_log_fields: Dict[str, float] = {
                            "rlvr_pg_loss": float(rlvr_losses["pg_loss"].detach().item()),
                            "rlvr_kl_loss": float(rlvr_losses["kl_loss"].detach().item()),
                            "rlvr_reward_mean": float(rlvr_stats["reward_mean"]),
                            "rlvr_reward_std": float(rlvr_stats["reward_std"]),
                            "rlvr_tok_lcs_mean": float(rlvr_stats["tok_lcs_mean"]),
                            "rlvr_bar_note_f1_mean": float(rlvr_stats["bar_note_f1_mean"]),
                            "rlvr_sys_completeness_mean": float(rlvr_stats["sys_completeness_mean"]),
                            "rlvr_r_meter_mean": float(rlvr_stats["r_meter_mean"]),
                            "rlvr_expr_music_f1_mean": float(rlvr_stats["expr_music_f1_mean"]),
                            "rlvr_l3_text_f1_mean": float(rlvr_stats["l3_text_f1_mean"]),
                            "rlvr_expr_l3_f1_mean": float(rlvr_stats["expr_l3_f1_mean"]),
                            "rlvr_dense_prm_active": float(rlvr_stats["dense_prm_active"]),
                            "rlvr_rbe_penalty_mean": float(rlvr_stats["rbe_penalty_mean"]),
                            "rlvr_staff_drop_penalty_mean": float(rlvr_stats["staff_drop_penalty_mean"]),
                            "rlvr_tail_bar_loop_penalty_mean": float(rlvr_stats["tail_bar_loop_penalty_mean"]),
                            "rlvr_multirest_double_emit_penalty_mean": float(rlvr_stats["multirest_double_emit_penalty_mean"]),
                            "rlvr_sys_count_alignment_penalty_mean": float(rlvr_stats["sys_count_alignment_penalty_mean"]),
                            "rlvr_span_balance_penalty_mean": float(rlvr_stats["span_balance_penalty_mean"]),
                            "rlvr_spine_collapse_penalty_mean": float(rlvr_stats["spine_collapse_penalty_mean"]),
                            "rlvr_staff_count_consistency_penalty_mean": float(rlvr_stats["staff_count_consistency_penalty_mean"]),
                            "rlvr_transpose_mismatch_penalty_mean": float(rlvr_stats["transpose_mismatch_penalty_mean"]),
                            "rlvr_header_explosion_penalty_mean": float(rlvr_stats["header_explosion_penalty_mean"]),
                            "rlvr_ngram_spam_penalty_mean": float(rlvr_stats["ngram_spam_penalty_mean"]),
                            "rlvr_cross_system_dup_penalty_mean": float(rlvr_stats["cross_system_dup_penalty_mean"]),
                            "rlvr_hit_eos_rate": float(rlvr_stats["hit_eos_rate"]),
                            "rlvr_gen_len_mean": float(rlvr_stats["gen_len_mean"]),
                            "rlvr_kl_beta": float(_cur_rlvr_kl_beta),
                            "rlvr_temp": float(_cur_rlvr_temp),
                        }
                        for _rk, _rv in _rlvr_log_fields.items():
                            step_rlvr_acc[_rk] = step_rlvr_acc.get(_rk, 0.0) + _rv * float(micro_w)
                        step_rlvr_w_sum += float(micro_w)
                        rinfo = rlvr_stats["router_info"]
                        last_n_in = int(rinfo["n_in"])
                        last_n_out = int(rinfo["n_out"])
                        last_kind = f"{kind}+rlvr"
                        accum_samples += micro_bs
                        micro += 1
                        del rlvr_losses, rlvr_stats, images, seq
                        continue
                    _pc_prob_base = float(getattr(args, "prefix_corrupt_prob", 0.0) or 0.0)
                    _pc_start = float(getattr(args, "prefix_corrupt_start_frac", 0.15))
                    _pc_end = float(getattr(args, "prefix_corrupt_end_frac", 0.90))
                    _cur_pc_prob = (
                        _pc_prob_base
                        if (_pc_prob_base > 0.0 and _pc_start <= step_frac <= _pc_end)
                        else 0.0
                    )
                    eff_kd_prob = (
                        float(online_hpo.knobs["kd_prob"])
                        if (online_hpo is not None and "kd_prob" in online_hpo.continuous_arms)
                        else float(getattr(args, "kd_prob", 1.0))
                    )
                    losses, out = forward_and_loss_v2(
                        model,
                        images,
                        seq,
                        teacher_v1=teacher_v1,
                        teacher_cache=teacher_cache,
                        sample_ids=sample_ids,
                        domains=domains,
                        kd_alpha=cur_kd_alpha,
                        kd_beta=float(args.kd_beta),
                        kd_temp=float(args.kd_temp),
                        kd_teacher_ce_cap=kd_teacher_ce_cap,
                        kd_rel_adv_margin=kd_rel_adv_margin,
                        kd_hw_scale=kd_hw_scale,
                        kd_prob=eff_kd_prob,
                        teacher_max_dim=int(getattr(args, "teacher_max_dim", 0)),
                        cass_prob=cur_cass_prob,
                        cass_batch_prob=float(getattr(args, "cass_batch_prob", 1.0)),
                        cross_style_kl_weight=cs_kl_w,
                        cross_style_kl_temp=float(getattr(args, "cross_style_kl_temp", 1.0)),
                        paired_images=batch_paired_images,
                        g11_style_adv_weight=g11_style_adv_weight,
                        g11_stage=g11_stage,
                        g11_train_progress=step_frac,
                        g11_dual_view_prob=(0.0 if step_dual_view_used else g11_dual_view_prob),
                        g11_visual_group_dro=g11_visual_group_dro,
                        g11_visual_group_dro_defer_update=(g11_visual_group_dro is not None),
                        g11_directed_realhw_style=g11_directed_realhw_style,
                        batch_stream_telemetry=batch_stream_telemetry,
                        kind=kind,
                        mtp_loss_weight=float(args.mtp_loss_weight),
                        saliency_loss_weight=float(args.saliency_loss_weight),
                        sys_y_loss_weight=float(args.sys_y_loss_weight) * cur_sys_aux_scale,
                        use_sys_y_aux=bool(args.use_sys_y_aux),
                        vertical_spatial_loss_weight=float(getattr(args, "vertical_spatial_loss_weight", 0.25)),
                        sys_count_loss_weight=float(args.sys_count_loss_weight) * cur_sys_aux_scale,
                        sys_staff_bar_loss_weight=float(getattr(args, "sys_staff_bar_weight", 0.15)),
                        staff_seg_loss_weight=float(args.staff_seg_loss_weight),
                        stroke_hog_weight=float(args.stroke_hog_weight),
                        label_smoothing=float(args.label_smoothing),
                        state_token_loss_weight=state_token_loss_weight,
                        expr_token_loss_weight=expr_token_loss_weight,
                        struct_token_loss_weight=struct_token_loss_weight,
                        eos_token_loss_weight=eos_token_loss_weight,
                        logit_z_loss_weight=float(getattr(args, "logit_z_loss_weight", 0.0)),
                        prefix_corrupt_prob=_cur_pc_prob,
                        unlikelihood_weight=float(getattr(args, "unlikelihood_weight", 0.0) or 0.0),
                        visual_grounding_loss_weight=float(getattr(args, "visual_grounding_loss_weight", 0.0) or 0.0),
                        tag_insert_loss_weight=float(getattr(args, "tag_insert_loss_weight", 0.0) or 0.0),
                        upgear_loss_weight=float(getattr(args, "upgear_loss_weight", 0.0) or 0.0),
                        system_ribbon_loss_weight=float(getattr(args, "system_ribbon_loss_weight", 0.0) or 0.0),
                        text_aux_loss_weight=(
                            float(text_aux_loss_weight) * cur_text_aux_scale
                            if text_aux_loss_weight is not None
                            else None
                        ),
                        text_gate_loss_weight=float(getattr(args, "text_gate_loss_weight", 0.1)),
                        ce_inv_freq_weights=ce_inv_freq_weights,
                        bd3_repair_weight=float(getattr(args, "bd3_repair_weight", 0.0)),
                        bd3_n_views=int(getattr(args, "bd3_n_views", 2)),
                        layer_masks=batch_layer_masks,
                        text_byte_inputs=batch_text_byte_inputs,
                        text_byte_targets=batch_text_byte_targets,
                        l3_packed=batch_l3_packed,
                        is_v1_schema=is_v1_schema,
                        has_v1_schema=has_v1_schema,
                        schema_mask_v1=schema_mask_v1,
                        pseudo_struct_rkl_weight=float(getattr(args, "pseudo_struct_rkl_weight", 0.0)),
                        pseudo_struct_rkl_temp=float(getattr(args, "pseudo_struct_rkl_temp", 1.0)),
                        pseudo_ref_model=pseudo_ref_model,
                        pseudo_ref_ema=pseudo_ref_ema,
                        pseudo_rkl_damp_struct_ce=pseudo_rkl_damp_struct_ce,
                        prose_layout_loss_weight=float(getattr(args, "prose_layout_loss_weight", 1.0)),
                        prose_class_weights=prose_class_weights_t,
                        train_prose_head_only=train_prose_head_only,
                        cotrain_prose_head=bool(getattr(args, "cotrain_prose_head", False)),
                        prose_photometric_aug=bool(train_prose_head_only and args.augment),
                        chunked_ce_tokens=int(getattr(args, "chunked_ce_tokens", 0) or 0),
                        amp_dtype=prose_amp_dtype,
                        use_bf16=use_bf16,
                        device=device,
                    )
                    if prose_grad_scaler is not None and prose_grad_scaler.is_enabled():
                        prose_grad_scaler.scale(losses["loss"] * micro_w).backward()
                    else:
                        (losses["loss"] * micro_w).backward()
                    with torch.no_grad():
                        zero_s = losses["loss"].new_zeros((), dtype=torch.float32)
                        acc_t.add_(
                            torch.stack(
                                [
                                    losses[k_name].detach().float() if k_name in losses else zero_s
                                    for k_name in _acc_keys
                                ]
                            ),
                            alpha=micro_w,
                        )
                        kd_act_t = losses.get("kd_active", zero_s).detach().float()
                        kd_gate_num.add_(losses.get("kd_gate_frac", zero_s).detach().float() * kd_act_t, alpha=micro_w)
                        kd_gate_den.add_(kd_act_t, alpha=micro_w)
                    if "g11_dual_view_loss" in losses:
                        step_dual_view_used = True
                    rinfo = out["router_info"]
                    last_n_in = int(rinfo["n_in"])
                    last_n_out = int(rinfo["n_out"])
                    last_kind = kind
                    accum_samples += micro_bs
                    micro += 1
                    del losses, out, images, seq, batch_paired_images
                except Exception as e:
                    if device.type == "cuda" and "out of memory" in str(e).lower():
                        print(f"  [WARN OOM skip] step {step} micro {micro} kind={kind}", flush=True)
                        if selective_ckpt_req and not selective_ckpt_oom_tripped:
                            selective_ckpt_oom_tripped = True
                            print(
                                "  [WARN selective_grad_checkpoint] OOM detected; permanently ratcheting "
                                "back to full grad_checkpoint=True for remaining steps.",
                                flush=True,
                            )
                        oom_hit = True
                        if g11_visual_group_dro is not None:
                            g11_visual_group_dro.clear_buffer()
                        opt.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        break
                    raise
                finally:
                    if selective_ckpt_req:
                        model.cfg.grad_checkpoint = orig_cfg_grad_ckpt
                        if hasattr(model, "backbone") and hasattr(model.backbone, "grad_checkpoint"):
                            model.backbone.grad_checkpoint = orig_bb_grad_ckpt

            if (not oom_hit) and use_dyn_step and (not rlvr_capped_step) and accum_samples > 0 and accum_samples != target_fp_eff_bs:
                # Exact gradient & loss renormalization on rare epoch-tail remainder steps.
                _renorm = float(target_fp_eff_bs) / float(accum_samples)
                _g_list = [p.grad for p in model.parameters() if p.grad is not None]
                if _g_list:
                    torch._foreach_mul_(_g_list, _renorm)
                acc_t.mul_(_renorm)
            with torch.no_grad():
                acc_t[_kd_gate_acc_idx] = torch.where(
                    kd_gate_den > 0.0,
                    kd_gate_num / kd_gate_den.clamp(min=1e-8),
                    zero_gn_scalar_t,
                )

            skipped_step = oom_hit
            gn_step_t = zero_gn_pair_t
            if not skipped_step:
                if g11_visual_group_dro is not None:
                    g11_visual_group_dro.flush()
                if prose_grad_scaler is not None and prose_grad_scaler.is_enabled():
                    for _sub_opt, _ in opt._opts:
                        prose_grad_scaler.unscale_(_sub_opt)
                if grad_clip > 0.0 or muon_grad_clip > 0.0:
                    gn_tensors = opt.clip_grad_norm_tensors_(grad_clip, muon_max_norm=muon_grad_clip)
                    gn_step_t = torch.stack(
                        [
                            gn_tensors.get("grad_norm_muon", zero_gn_scalar_t).float(),
                            gn_tensors.get("grad_norm_adamw", zero_gn_scalar_t).float(),
                        ]
                    )
                else:
                    gn_tensors = opt.clip_grad_norm_tensors_(float("inf"), muon_max_norm=float("inf"))
                    gn_step_t = torch.stack(
                        [
                            gn_tensors.get("grad_norm_muon", zero_gn_scalar_t).float(),
                            gn_tensors.get("grad_norm_adamw", zero_gn_scalar_t).float(),
                        ]
                    )

                # Check gradient finiteness every optimizer step (< 0.05 ms D2H bool sync)
                # to prevent irreversible weight/optimizer/EMA NaN corruption in CUDA BF16.
                if not bool(torch.isfinite(gn_step_t).all().item()):
                    grad_norm = float(gn_step_t.sum().item())
                    nonfinite_grad_skips += 1
                    print(
                        f"  [WARN non-finite grad skip #{nonfinite_grad_skips}] "
                        f"step {step} kind={last_kind} grad_norm={grad_norm}; skipping opt.step()",
                        flush=True,
                    )
                    opt.zero_grad(set_to_none=True)
                    if jepa_opt is not None:
                        jepa_opt.zero_grad(set_to_none=True)
                    if prose_grad_scaler is not None and prose_grad_scaler.is_enabled():
                        prose_grad_scaler.update()
                    skipped_step = True

            if not skipped_step:
                if prose_grad_scaler is not None and prose_grad_scaler.is_enabled():
                    for _sub_opt, _ in opt._opts:
                        prose_grad_scaler.step(_sub_opt)
                    prose_grad_scaler.update()
                else:
                    opt.step()
                if jepa_head is not None and jepa_opt is not None and jepa_step_ran:
                    for _pg_j in jepa_opt.param_groups:
                        _pg_j["lr"] = cur_lr
                    if grad_clip > 0.0:
                        _j_gn = torch.nn.utils.clip_grad_norm_(jepa_head.parameters(), grad_clip)
                    else:
                        _j_gn = torch.zeros((), device=device)
                    if bool(torch.isfinite(_j_gn).item()):
                        jepa_opt.step()
                    jepa_opt.zero_grad(set_to_none=True)
                if lm_head_max_sigma > 0.0:
                    clamp_lm_head_spectral_norm_(model, max_sigma=lm_head_max_sigma, n_iters=1)
                opt.zero_grad(set_to_none=True)
                if bekern_stage == 1:
                    restore_bekern_full_stage1_frozen_slices(model)
                if qat_ctrl is not None and qat_ctrl.enabled:
                    qat_ctrl.refresh_cache()
                if (
                    device.type == "cuda"
                    and empty_cache_threshold_bytes > 0
                    and (step - last_empty_cache_step) >= 25
                    and torch.cuda.memory_reserved(device) > empty_cache_threshold_bytes
                ):
                    torch.cuda.empty_cache()
                    last_empty_cache_step = step

                if gpu_ema is not None:
                    cur_ema_decay = compute_ema_decay_for_step(
                        step=step,
                        total_steps=steps,
                        warmup_steps=int(args.warmup_steps),
                        base_decay=gpu_ema_decay,
                        cooldown_decay=gpu_ema_cooldown_decay,
                        schedule=str(args.lr_schedule),
                        wsd_decay_frac=float(args.wsd_decay_frac),
                        lr_coupled=bool(getattr(args, "lr_coupled_ema", False)),
                        cur_lr=cur_lr,
                        max_lr=float(args.lr),
                    )
                    gpu_ema.update(model, step, decay=cur_ema_decay)

                if perf_gate_enabled:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                        cur_peak_mib = float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 2)
                    else:
                        cur_peak_mib = 0.0
                    perf_peak_vram_mib = max(perf_peak_vram_mib, cur_peak_mib)
                    step_s = max(1e-9, time.perf_counter() - t_step_start)
                    dw_pct = 100.0 * step_data_wait_s / step_s
                    gn_val = float(gn_step_t.sum().item())
                    perf_step_times.append(step_s)
                    perf_data_times.append(step_data_wait_s)
                    perf_grad_norms.append(gn_val)
                    print(
                        f"[UniOMRv2 perf-gate] step {step}/{steps} | step_s={step_s:.3f}s | "
                        f"data_wait={dw_pct:.1f}% | peak_vram={cur_peak_mib:.1f} MiB ({cur_peak_mib / 1024.0:.2f} GiB) | "
                        f"grad_norm={gn_val:.3f} | nonfinite_skips={nonfinite_grad_skips}",
                        flush=True,
                    )

                step_rlvr_row: Optional[Dict[str, float]] = (
                    {k: float(v / max(step_rlvr_w_sum, 1e-12)) for k, v in step_rlvr_acc.items()}
                    if (step_rlvr_acc is not None and step_rlvr_w_sum > 0.0)
                    else None
                )
                if rlvr_adaptive_ctrl is not None and step_rlvr_row is not None:
                    rlvr_adaptive_ctrl.update(
                        kl_loss=float(step_rlvr_row["rlvr_kl_loss"]),
                        reward_std=float(step_rlvr_row["rlvr_reward_std"]),
                    )
                pending_history_meta.append((step, last_kind, cur_lr, cur_kd_alpha, last_n_in, last_n_out))
                pending_history_vals.append(acc_t)
                pending_history_gn.append(gn_step_t)
                pending_history_rlvr.append(step_rlvr_row)
                if circuit_breaker is not None:
                    _cb_jepa_w = float(getattr(args, "jepa_loss_weight", 0.0) or 0.0)
                    if _cb_jepa_w <= 0.0 and float(getattr(args, "jepa_prob", 0.0) or 0.0) > 0.0:
                        _cb_jepa_w = 1.0
                    _cb_hwl: Dict[str, Optional[torch.Tensor]] = {
                        "mtp": acc_t[_acc_idx["mtp_loss"]] * float(getattr(args, "mtp_loss_weight", 0.0) or 0.0),
                        "stroke_hog": acc_t[_acc_idx["stroke_hog_loss"]] * float(getattr(args, "stroke_hog_weight", 0.0) or 0.0),
                        "sys_y": acc_t[_acc_idx["sys_y_loss"]] * float(getattr(args, "sys_y_loss_weight", 0.0) or 0.0),
                        "sys_count": acc_t[_acc_idx["sys_count_loss"]] * float(getattr(args, "sys_count_loss_weight", 0.0) or 0.0),
                        "text_aux": acc_t[_acc_idx["text_aux_loss"]] * float(getattr(args, "text_aux_loss_weight", 0.0) or 0.0),
                        "bd3_repair": acc_t[_acc_idx["bd3_repair_loss"]] * float(getattr(args, "bd3_repair_weight", 0.0) or 0.0),
                        "style_adv": acc_t[_acc_idx["style_adv_loss"]] * float(getattr(args, "g11_style_adv_weight", 0.0) or 0.0),
                        "tag_insert": acc_t[_acc_idx["tag_insert_loss"]] * float(getattr(args, "tag_insert_loss_weight", 0.0) or 0.0),
                        "jepa": (acc_t[_acc_idx["jepa_loss"]] * _cb_jepa_w) if jepa_step_ran else None,
                    }
                    circuit_breaker.record_step(
                        ce_loss=acc_t[_acc_idx["ce_loss"]],
                        head_weighted_losses=_cb_hwl,
                        is_nonfinite_loss=(~torch.isfinite(acc_t[_acc_idx["loss"]])),
                        is_nonfinite_grad=(~torch.isfinite(gn_step_t).all()),
                        grad_scaler=prose_grad_scaler,
                    )
                if step == 1 or (step % log_every == 0) or step == steps:
                    _flush_pending_history()
                    if circuit_breaker is not None:
                        circuit_breaker.check_at_log(
                            step,
                            model=model,
                            gpu_ema=gpu_ema,
                        )
                    recent_rows = history[last_logged_hist_idx:]
                    last_logged_hist_idx = len(history)
                    last_row = history[-1]
                    strip_rows = [
                        r for r in recent_rows
                        if r.get("kind") in ("strip", "hw_strip", "mixed_strip")
                    ]
                    strip_note = ""
                    if strip_rows:
                        mean_strip_loss = sum(float(r["loss"]) for r in strip_rows) / len(strip_rows)
                        strip_note = f" | strip_loss={mean_strip_loss:.4f} (n={len(strip_rows)})"
                    kd_gate_note = (
                        f", kd_gate={last_row['kd_gate_frac']:.2f}"
                        if (kd_teacher_ce_cap > 0.0 or kd_rel_adv_margin is not None)
                        else ""
                    )
                    sys_y_note = (
                        f", sys_y={last_row['sys_y_loss']:.4f}"
                        if (bool(getattr(args, "use_sys_y_aux", False)) or last_row.get("sys_y_loss", 0.0) > 0.0)
                        else ""
                    )
                    txt_note = (
                        f", txt={last_row['text_aux_loss']:.4f}"
                        if (last_row.get("text_aux_loss", 0.0) > 0.0 or (text_aux_loss_weight is not None and float(text_aux_loss_weight) > 0.0))
                        else ""
                    )
                    bd3_note = (
                        f", bd3={last_row['bd3_repair_loss']:.4f}"
                        if (float(getattr(args, "bd3_repair_weight", 0.0)) > 0.0 or last_row.get("bd3_repair_loss", 0.0) > 0.0)
                        else ""
                    )
                    ti_note = (
                        f", ti={last_row['tag_insert_loss']:.4f}"
                        if (float(getattr(args, "tag_insert_loss_weight", 0.0)) > 0.0 or last_row.get("tag_insert_loss", 0.0) > 0.0)
                        else ""
                    )
                    jepa_note = (
                        f", jepa={last_row['jepa_loss']:.4f}"
                        if last_row.get("jepa_loss", 0.0) > 0.0
                        else ""
                    )
                    gn_note = (
                        f" | gn_m={last_row['grad_norm_muon']:.2f} gn_a={last_row['grad_norm_adamw']:.2f}"
                        if opt.mode == "muon+adamw"
                        else f" | gn_a={last_row['grad_norm_adamw']:.2f}"
                    )
                    diff_note = _format_diff_hparams_log(model)
                    rlvr_note = (
                        f" | rlvr(r={last_row['rlvr_reward_mean']:.3f}±{last_row['rlvr_reward_std']:.3f}, "
                        f"eos={last_row['rlvr_hit_eos_rate']:.2f}, "
                        f"loop={last_row['rlvr_tail_bar_loop_penalty_mean']:.3f}, "
                        f"mr={last_row['rlvr_multirest_double_emit_penalty_mean']:.3f}, "
                        f"sc={last_row['rlvr_sys_count_alignment_penalty_mean']:.3f}, "
                        f"span={last_row.get('rlvr_span_balance_penalty_mean', 0.0):.3f}, "
                        f"spine={last_row.get('rlvr_spine_collapse_penalty_mean', 0.0):.3f}, "
                        f"stf={last_row.get('rlvr_staff_count_consistency_penalty_mean', 0.0):.3f}, "
                        f"tr={last_row.get('rlvr_transpose_mismatch_penalty_mean', 0.0):.3f}, "
                        f"hdr={last_row.get('rlvr_header_explosion_penalty_mean', 0.0):.3f}, "
                        f"ng={last_row.get('rlvr_ngram_spam_penalty_mean', 0.0):.3f}, "
                        f"dup={last_row.get('rlvr_cross_system_dup_penalty_mean', 0.0):.3f})"
                        if "rlvr_reward_mean" in last_row
                        else ""
                    )
                    print(
                        f"[UniOMRv2 {'dry-run' if args.dry_run else 'train'} | {last_kind}] "
                        f"step {step}/{steps} | lr={cur_lr:.2e} | loss={last_row['loss']:.4f} "
                        f"(ce={last_row['ce_loss']:.4f}, mtp={last_row['mtp_loss']:.4f}, "
                        f"hog={last_row['stroke_hog_loss']:.4f}{sys_y_note}{txt_note}{bd3_note}{ti_note}{jepa_note}, "
                        f"kd={last_row['kd_loss']:.4f}{kd_gate_note})"
                        f"{gn_note}{diff_note}{rlvr_note}{strip_note} | tokens {last_n_in}->{last_n_out} "
                        f"(ink_rec={last_row['train_ink_recall']:.3f})",
                        flush=True,
                    )

            # Periodic DeficitJitController hot-reload every 1000 steps if --online-jit-deficit-json mtime changed
            if deficit_json_path and jit_render_pool is not None and (step % 1000 == 0):
                deficit_ctrl, deficit_json_mtime, _reloaded_def = maybe_hot_reload_deficit_jit_controller(
                    deficit_json_path=deficit_json_path,
                    deficit_ctrl=deficit_ctrl,
                    jit_render_pool=jit_render_pool,
                    last_mtime=deficit_json_mtime,
                    step=step,
                    check_every=1000,
                )
                if _reloaded_def and deficit_ctrl is not None:
                    print(
                        f"[UniOMRv2 deficit-jit] hot-reloaded weights at step {step} from {deficit_json_path}: "
                        f"hw_sim_prob={deficit_ctrl.hw_sim_prob:.3f}, printed={deficit_ctrl.printed_weights}",
                        flush=True,
                    )

            # Periodic G10 live stream variance telemetry flush & summary log
            if (
                stream_telemetry is not None
                and stream_telemetry_interval > 0
                and (step % stream_telemetry_interval == 0)
            ):
                maybe_log_stream_telemetry(
                    stream_telemetry,
                    step=step,
                    interval=stream_telemetry_interval,
                    force=True,
                )
                last_stream_telemetry_logged_step = step

            # Online HPO step (--online-hpo-every N, default 0 = off)
            if (
                online_hpo is not None
                and online_hpo_every > 0
                and (step % online_hpo_every == 0)
            ):
                _flush_pending_history()
                if online_hpo_val_slice:
                    (
                        hpo_val_loss,
                        hpo_bucket_losses,
                        hpo_clean_val_loss,
                        hpo_photo_val_loss,
                        hpo_bucket_counts_raw,
                    ) = _eval_online_hpo_val_losses(
                        model,
                        online_hpo_val_slice,
                        device=device,
                        use_bf16=use_bf16,
                        return_photo_split=True,
                        return_bucket_counts=True,
                    )
                    hpo_bucket_counts: Optional[Dict[str, int]] = {
                        str(k): int(hpo_bucket_counts_raw.get(k, 0))
                        for k in online_hpo.bucket_weights
                    }
                else:
                    hpo_val_loss = float(acc_t[0].item())
                    hpo_bucket_losses = {}
                    hpo_clean_val_loss = None
                    hpo_photo_val_loss = None
                    hpo_bucket_counts = None
                _hpo_win = history[-max(1, min(len(history), online_hpo_every)) :] if history else []
                _hpo_losses = [
                    float(r.get("ce_loss", r.get("loss", float("nan"))))
                    for r in _hpo_win
                    if ("ce_loss" in r or "loss" in r)
                    and math.isfinite(float(r.get("ce_loss", r.get("loss", float("nan")))))
                ]
                if _hpo_losses:
                    hpo_train_loss: Optional[float] = float(sum(_hpo_losses) / len(_hpo_losses))
                    if len(_hpo_losses) >= 2:
                        _m_l = hpo_train_loss
                        hpo_loss_std: Optional[float] = float(
                            math.sqrt(sum((x - _m_l) ** 2 for x in _hpo_losses) / len(_hpo_losses))
                        )
                    else:
                        hpo_loss_std = 0.0
                else:
                    hpo_train_loss = float(acc_t[1].item())
                    hpo_loss_std = 0.0
                _hpo_gns = [
                    float(r.get("grad_norm_muon", 0.0)) + float(r.get("grad_norm_adamw", 0.0))
                    for r in _hpo_win
                    if math.isfinite(
                        float(r.get("grad_norm_muon", 0.0)) + float(r.get("grad_norm_adamw", 0.0))
                    )
                ]
                hpo_grad_norm: Optional[float] = (
                    float(sum(_hpo_gns) / len(_hpo_gns))
                    if _hpo_gns
                    else float(gn_step_t.sum().item())
                )
                if math.isfinite(hpo_val_loss):
                    _hpo_in_cooldown = bool(wsd_decay_steps > 0 and step >= wsd_decay_start)
                    _hpo_kd_active = bool(teacher_v1 is not None or teacher_cache is not None)
                    hpo_res = online_hpo.step(
                        step=step,
                        val_loss=hpo_val_loss,
                        bucket_val_losses=hpo_bucket_losses,
                        bucket_val_counts=hpo_bucket_counts,
                        train_loss=hpo_train_loss,
                        clean_val_loss=hpo_clean_val_loss,
                        photo_val_loss=hpo_photo_val_loss,
                        loss_std=hpo_loss_std,
                        grad_norm=hpo_grad_norm,
                        in_cooldown=_hpo_in_cooldown,
                        kd_active=_hpo_kd_active,
                    )
                    _apply_online_hpo_state(online_hpo)
                    _nt = hpo_res.get("next_trial")
                    _nt_str = (
                        f"{_nt['arm']}:{_nt['pre_value']:.4f}->{_nt['trial_value']:.4f}"
                        if isinstance(_nt, Mapping)
                        else "none"
                    )
                    print(
                        f"  [UniOMRv2 online-hpo @ step {step}] val_loss={hpo_val_loss:.4f} "
                        f"verdict={hpo_res['prev_trial_verdict']} next={_nt_str} "
                        f"cooldown={_hpo_in_cooldown} compliant={hpo_res['bucket_compliance']}",
                        flush=True,
                    )

            # Time-based atomic rolling checkpoint save (default every 20.0 min, async background write)
            if (
                out_dir is not None
                and save_every_sec > 0.0
                and (not args.dry_run)
                and (time.perf_counter() - last_time_save) >= save_every_sec
            ):
                last_time_save = time.perf_counter()
                _wait_pending_ckpt()
                _flush_pending_history()
                if ckpt_executor is not None:
                    lp, lp_payload, ep, ep_payload = prepare_v2_latest_payloads(
                        out_dir,
                        model,
                        cfg,
                        step=step,
                        best_val_ser=best_val_ser,
                        gpu_ema=gpu_ema,
                        best_ema_ser=best_ema_ser,
                        opt=opt,
                        copy_cpu_tensors=True,
                        preset=str(getattr(args, "preset", "") or ""),
                        online_hpo_state=(online_hpo.state_dict() if online_hpo is not None else None),
                        visual_group_dro_state=(
                            g11_visual_group_dro.state_dict()
                            if g11_visual_group_dro is not None
                            else None
                        ),
                        guardrail_meta=guardrail_meta,
                    )
                    pending_ckpt_future = ckpt_executor.submit(
                        _write_v2_latest_payloads,
                        lp,
                        lp_payload,
                        ep,
                        ep_payload,
                        None,
                        None,
                    )
                    ema_note = f" + {ep.name}" if ep is not None else ""
                    print(f"  [autosave @ step {step}] queued async {lp.name}{ema_note} (train_log.jsonl)", flush=True)
                else:
                    lp, ep = atomic_save_v2_latest(
                        out_dir,
                        model,
                        cfg,
                        step=step,
                        best_val_ser=best_val_ser,
                        gpu_ema=gpu_ema,
                        best_ema_ser=best_ema_ser,
                        opt=opt,
                        preset=str(getattr(args, "preset", "") or ""),
                        online_hpo_state=(online_hpo.state_dict() if online_hpo is not None else None),
                        visual_group_dro_state=(
                            g11_visual_group_dro.state_dict()
                            if g11_visual_group_dro is not None
                            else None
                        ),
                        guardrail_meta=guardrail_meta,
                    )
                    ema_note = f" + {ep.name}" if ep is not None else ""
                    print(f"  [autosave @ step {step}] saved {lp.name}{ema_note} (train_log.jsonl)", flush=True)

            # Auto-save self-contained full-state pre-cooldown snapshot at WSD decay boundary
            if (
                out_dir is not None
                and (not args.dry_run)
                and save_pre_cooldown
                and (not pre_cooldown_saved)
                and wsd_decay_steps > 0
                and wsd_decay_start > 0
                and step == wsd_decay_start
            ):
                pre_cooldown_saved = True
                if ckpt_executor is not None:
                    _wait_pending_ckpt()
                    pc_path, pc_payload = prepare_v2_pre_cooldown_payload(
                        out_dir,
                        model,
                        cfg,
                        step=step,
                        best_val_ser=best_val_ser,
                        gpu_ema=gpu_ema,
                        best_ema_ser=best_ema_ser,
                        opt=opt,
                        copy_cpu_tensors=True,
                        preset=str(getattr(args, "preset", "") or ""),
                        online_hpo_state=(online_hpo.state_dict() if online_hpo is not None else None),
                        visual_group_dro_state=(
                            g11_visual_group_dro.state_dict()
                            if g11_visual_group_dro is not None
                            else None
                        ),
                        guardrail_meta=guardrail_meta,
                    )
                    pending_ckpt_future = ckpt_executor.submit(
                        atomic_save_checkpoint,
                        pc_path,
                        pc_payload,
                    )
                    print(f"  [pre-cooldown @ step {step}] queued async {pc_path.name} (full state + EMA)", flush=True)
                else:
                    pc_path = atomic_save_v2_pre_cooldown(
                        out_dir,
                        model,
                        cfg,
                        step=step,
                        best_val_ser=best_val_ser,
                        gpu_ema=gpu_ema,
                        best_ema_ser=best_ema_ser,
                        opt=opt,
                        preset=str(getattr(args, "preset", "") or ""),
                        online_hpo_state=(online_hpo.state_dict() if online_hpo is not None else None),
                        visual_group_dro_state=(
                            g11_visual_group_dro.state_dict()
                            if g11_visual_group_dro is not None
                            else None
                        ),
                        guardrail_meta=guardrail_meta,
                    )
                    print(f"  [pre-cooldown @ step {step}] saved {pc_path.name} (full state + EMA)", flush=True)

            # Exact global-step permanent EMA milestones (--ema-milestone-steps)
            if (
                out_dir is not None
                and (not args.dry_run)
                and gpu_ema is not None
                and step in ema_milestone_steps
            ):
                if ckpt_executor is not None:
                    _wait_pending_ckpt()
                    mp, mp_payload = prepare_v2_ema_milestone_payload(
                        out_dir,
                        model,
                        cfg,
                        step=step,
                        gpu_ema=gpu_ema,
                        best_ema_ser=best_ema_ser,
                        zero_pad_step=True,
                        copy_cpu_tensors=True,
                        preset=str(getattr(args, "preset", "") or ""),
                        guardrail_meta=guardrail_meta,
                    )
                    if mp is not None and mp_payload is not None:
                        pending_ckpt_future = ckpt_executor.submit(
                            _write_v2_ema_milestone_payload,
                            out_dir,
                            mp,
                            mp_payload,
                            0,
                            None,
                        )
                        print(f"  [milestone-exact @ step {step}] queued async {mp.name}", flush=True)
                else:
                    mp = atomic_save_v2_ema_milestone(
                        out_dir,
                        model,
                        cfg,
                        step=step,
                        gpu_ema=gpu_ema,
                        best_ema_ser=best_ema_ser,
                        keep_last=0,
                        zero_pad_step=True,
                        preset=str(getattr(args, "preset", "") or ""),
                        guardrail_meta=guardrail_meta,
                    )
                    if mp is not None:
                        print(f"  [milestone-exact @ step {step}] saved {mp.name}", flush=True)

            # Periodic milestone EMA snapshots (default every 4,000 steps)
            if (
                out_dir is not None
                and (not args.dry_run)
                and gpu_ema is not None
                and save_ema_milestones > 0
                and (step % save_ema_milestones == 0)
                and (step not in ema_milestone_steps)
            ):
                if ckpt_executor is not None:
                    _wait_pending_ckpt()
                    mp, mp_payload = prepare_v2_ema_milestone_payload(
                        out_dir,
                        model,
                        cfg,
                        step=step,
                        gpu_ema=gpu_ema,
                        best_ema_ser=best_ema_ser,
                        zero_pad_step=False,
                        copy_cpu_tensors=True,
                        preset=str(getattr(args, "preset", "") or ""),
                        guardrail_meta=guardrail_meta,
                    )
                    if mp is not None and mp_payload is not None:
                        pending_ckpt_future = ckpt_executor.submit(
                            _write_v2_ema_milestone_payload,
                            out_dir,
                            mp,
                            mp_payload,
                            keep_ema_milestones,
                            set(ema_milestone_steps),
                        )
                        print(f"  [milestone @ step {step}] queued async {mp.name}", flush=True)
                else:
                    mp = atomic_save_v2_ema_milestone(
                        out_dir,
                        model,
                        cfg,
                        step=step,
                        gpu_ema=gpu_ema,
                        best_ema_ser=best_ema_ser,
                        keep_last=keep_ema_milestones,
                        protected_steps=ema_milestone_steps,
                        preset=str(getattr(args, "preset", "") or ""),
                        guardrail_meta=guardrail_meta,
                    )
                    if mp is not None:
                        print(f"  [milestone @ step {step}] saved {mp.name}", flush=True)

            # Periodic validation
            should_eval = (
                use_real_data
                and args.eval_every > 0
                and (step % args.eval_every == 0 or step == steps)
                and (
                    strip_val_ds is not None
                    or hw_strip_val_ds is not None
                    or fullpage_val_ds is not None
                    or fullpage_hw_val_ds is not None
                )
            )
            if should_eval:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                skip_raw_eval = eval_ema_only and (gpu_ema is not None)
                can_update_best = (step >= best_min_step) or (step == steps)
                if skip_raw_eval:
                    eval_rec: Dict[str, Any] = {"step": step, "raw_eval_skipped": True}
                else:
                    eval_rec = _run_eval_suite(step)
                    sel_ser = float(eval_rec["composite_val_ser"])
                    if out_dir is not None and can_update_best and sel_ser < best_val_ser:
                        best_val_ser = sel_ser
                        best_path = out_dir / "uni_omr_v2_best.pt"
                        if ckpt_executor is not None:
                            _wait_pending_ckpt()
                        best_payload = _stamp_iteration(
                            {
                                "step": step,
                                "val_ser": best_val_ser,
                                "mean_val_ser": float(eval_rec["mean_val_ser"]),
                                "composite_val_ser": best_val_ser,
                                "fullpage_val_ser": eval_rec.get("fullpage_val_ser"),
                                "fullpage_hw_val_ser": eval_rec.get("fullpage_hw_val_ser"),
                                "cfg": asdict(cfg),
                                "config": asdict(cfg),
                                "vocab": _model_vocab_list(cfg),
                                "prose_layout_trained": bool(guardrail_meta.get("prose_layout_trained", False)),
                                "unsafe_skip_prelaunch_gate": bool(guardrail_meta.get("unsafe_skip_prelaunch_gate", False)),
                                "unsafe_skip_canary": bool(guardrail_meta.get("unsafe_skip_canary", False)),
                                "allow_multi_head_bundle": bool(guardrail_meta.get("allow_multi_head_bundle", False)),
                                "model": (
                                    _snapshot_to_cpu(model.state_dict())
                                    if ckpt_executor is not None
                                    else {k: v.detach().cpu() for k, v in model.state_dict().items()}
                                ),
                            },
                            cfg,
                            str(getattr(args, "preset", "") or ""),
                        )
                        if ckpt_executor is not None:
                            pending_ckpt_future = ckpt_executor.submit(
                                atomic_save_checkpoint,
                                best_path,
                                best_payload,
                            )
                            print(
                                f"  [best @ step {step}] queued async uni_omr_v2_best.pt (composite_ser={best_val_ser:.4f})",
                                flush=True,
                            )
                        else:
                            atomic_save_checkpoint(best_path, best_payload)
                            print(
                                f"  [best @ step {step}] updated uni_omr_v2_best.pt (composite_ser={best_val_ser:.4f})",
                                flush=True,
                            )
                if gpu_ema is not None:
                    with gpu_ema.swap_into(model, qat_ctrl=qat_ctrl):
                        ema_eval = _run_eval_suite(f"{step} EMA")
                    eval_rec["ema_eval"] = ema_eval
                    if skip_raw_eval:
                        eval_rec["composite_val_ser"] = ema_eval["composite_val_ser"]
                        eval_rec["mean_val_ser"] = ema_eval["mean_val_ser"]
                        eval_rec["mean_val_f1"] = ema_eval["mean_val_f1"]
                        eval_rec["fullpage_val_ser"] = ema_eval.get("fullpage_val_ser")
                        eval_rec["fullpage_hw_val_ser"] = ema_eval.get("fullpage_hw_val_ser")
                    ema_ser = float(ema_eval["composite_val_ser"])
                    if out_dir is not None and can_update_best and ema_ser < best_ema_ser:
                        best_ema_ser = ema_ser
                        ema_best_path = out_dir / "uni_omr_v2_ema_best.pt"
                        if ckpt_executor is not None:
                            _wait_pending_ckpt()
                        ema_best_payload = build_ema_checkpoint_payload(
                            model=model,
                            cfg=cfg,
                            step=step,
                            gpu_ema=gpu_ema,
                            best_ema_ser=best_ema_ser,
                            ema_decay=gpu_ema_decay,
                            copy_cpu_tensors=(ckpt_executor is not None),
                            preset=str(getattr(args, "preset", "") or ""),
                            extra_fields={
                                "mean_val_ser": float(ema_eval["mean_val_ser"]),
                                "composite_val_ser": best_ema_ser,
                                "fullpage_val_ser": ema_eval.get("fullpage_val_ser"),
                                "fullpage_hw_val_ser": ema_eval.get("fullpage_hw_val_ser"),
                            },
                            guardrail_meta=guardrail_meta,
                        )
                        if ckpt_executor is not None:
                            pending_ckpt_future = ckpt_executor.submit(
                                atomic_save_checkpoint,
                                ema_best_path,
                                ema_best_payload,
                            )
                            print(
                                f"  [ema_best @ step {step}] queued async uni_omr_v2_ema_best.pt (composite_ser={best_ema_ser:.4f})",
                                flush=True,
                            )
                        else:
                            atomic_save_checkpoint(ema_best_path, ema_best_payload)
                            print(
                                f"  [ema_best @ step {step}] updated uni_omr_v2_ema_best.pt (composite_ser={best_ema_ser:.4f})",
                                flush=True,
                            )
                    elif out_dir is not None and not can_update_best:
                        print(
                            f"  [ema_best @ step {step}] skipped update (step < best_min_step={best_min_step}, "
                            f"composite_ser={ema_ser:.4f})",
                            flush=True,
                        )
                eval_history.append(eval_rec)

            # Gate 3: In-process OMR-only EMA canary at --canary-steps + total_steps (and post-RLVR)
            if _canary_enabled and step in _canary_steps_set:
                _c_res = _run_inprocess_canary_step(
                    step,
                    baseline=_canary_step0_baseline,
                    tag="sft",
                )
                if _canary_step0_baseline is None and isinstance(_c_res, dict) and _c_res.get("baseline") is not None:
                    _canary_step0_baseline = _c_res.get("baseline")
                if step == steps:
                    _sft_final_canary_result = _c_res
            elif _run_post_rlvr_canary and rlvr_enabled and step == steps:
                _run_inprocess_canary_step(
                    step,
                    baseline=_post_rlvr_canary_baseline,
                    tag="post-rlvr",
                )
    finally:
        primary_exc = sys.exc_info()[0]
        ckpt_err: Optional[Exception] = None
        try:
            _wait_pending_ckpt()
        except Exception as e:
            ckpt_err = e
        finally:
            if ckpt_executor is not None:
                ckpt_executor.shutdown(wait=True)
            _flush_pending_history()
            for pf in prefetchers:
                pf.close()
            if jit_render_pool is not None:
                try:
                    print(f"[UniOMRv2 online-jit-render] final stats: {jit_render_pool.stats()}", flush=True)
                except Exception:
                    pass
                jit_render_pool.close()
            if stream_telemetry is not None:
                try:
                    if last_stream_telemetry_logged_step != last_stream_telemetry_step:
                        stream_telemetry_final_summary = maybe_log_stream_telemetry(
                            stream_telemetry,
                            step=last_stream_telemetry_step,
                            interval=stream_telemetry_interval,
                            force=True,
                        )
                    else:
                        stream_telemetry.flush()
                        stream_telemetry_final_summary = stream_telemetry.summary()
                except Exception:
                    pass
                stream_telemetry.close()
            if teacher_cache is not None:
                teacher_cache.close()
        if ckpt_err is not None:
            if primary_exc is None:
                raise ckpt_err
            print(f"[WARN] Async checkpoint save failed during unwind: {ckpt_err}", flush=True)

    saved_latest_path: Optional[Path] = None
    saved_ema_latest_path: Optional[Path] = None
    saved_final_ema_step_path: Optional[Path] = None
    if out_dir is not None and not args.dry_run:
        saved_latest_path, saved_ema_latest_path = atomic_save_v2_latest(
            out_dir,
            model,
            cfg,
            step=steps,
            best_val_ser=best_val_ser,
            gpu_ema=gpu_ema,
            best_ema_ser=best_ema_ser,
            opt=opt,
            preset=str(getattr(args, "preset", "") or ""),
            online_hpo_state=(online_hpo.state_dict() if online_hpo is not None else None),
            visual_group_dro_state=(
                g11_visual_group_dro.state_dict()
                if g11_visual_group_dro is not None
                else None
            ),
            guardrail_meta=guardrail_meta,
        )
        ensure_v2_best_checkpoints(
            out_dir,
            model,
            cfg,
            step=steps,
            best_val_ser=best_val_ser,
            gpu_ema=gpu_ema,
            best_ema_ser=best_ema_ser,
            preset=str(getattr(args, "preset", "") or ""),
            guardrail_meta=guardrail_meta,
        )
        if jepa_head is not None:
            jepa_head.save_checkpoint(out_dir / "jepa_head_latest.pt", optimizer=jepa_opt, step=steps)
        _atomic_write_json(out_dir / "train_log.json", history)
        for _cand in (
            out_dir / f"uni_omr_v2_ema_step{int(steps):06d}.pt",
            out_dir / f"uni_omr_v2_ema_step{int(steps)}.pt",
        ):
            if _cand.is_file():
                saved_final_ema_step_path = _cand
                break

    if qat_ctrl is not None:
        qat_ctrl.detach()

    perf_gate_summary: Optional[Dict[str, Any]] = None
    if perf_gate_enabled:
        measured_steps = perf_step_times[1:] if len(perf_step_times) >= 2 else perf_step_times
        measured_data = perf_data_times[1:] if len(perf_data_times) >= 2 else perf_data_times
        mean_step_s = sum(measured_steps) / max(1, len(measured_steps))
        mean_dw_pct = 100.0 * sum(measured_data) / max(1e-9, sum(measured_steps)) if measured_steps else 0.0
        peak_gib = perf_peak_vram_mib / 1024.0
        max_gn = max(perf_grad_norms) if perf_grad_norms else 0.0
        gate_ok = (nonfinite_grad_skips == 0) and (peak_gib <= 13.8)
        perf_gate_summary = {
            "steps_measured": len(perf_step_times),
            "mean_step_s": mean_step_s,
            "data_wait_pct": mean_dw_pct,
            "peak_vram_mib": perf_peak_vram_mib,
            "peak_vram_gib": peak_gib,
            "max_grad_norm": max_gn,
            "nonfinite_grad_skips": nonfinite_grad_skips,
            "passed": gate_ok,
        }
        print(
            f"[UniOMRv2 perf-gate SUMMARY] status={'PASS' if gate_ok else 'FAIL'} | "
            f"mean_step_s={mean_step_s:.3f}s | data_wait={mean_dw_pct:.1f}% | "
            f"peak_vram={perf_peak_vram_mib:.1f} MiB ({peak_gib:.2f} GiB) | "
            f"max_grad_norm={max_gn:.3f} | nonfinite_skips={nonfinite_grad_skips}",
            flush=True,
        )

    opt_mode = opt.mode
    param_summary = model.param_summary()
    post_sft_rlvr_result: Optional[Dict[str, Any]] = None
    if should_run_auto_post_sft_rlvr(args) and out_dir is not None:
        sft_ema_ckpt_path = (
            saved_final_ema_step_path
            or saved_ema_latest_path
            or saved_latest_path
        )
        if sft_ema_ckpt_path is not None:
            sft_ema_ckpt = str(sft_ema_ckpt_path)
            rlvr_args = build_post_sft_rlvr_args(args, sft_ema_ckpt)
            rlvr_args._run_post_rlvr_canary = bool(_canary_enabled)
            rlvr_args._post_sft_rlvr_canary_baseline = _sft_final_canary_result
            print(
                f"[UniOMRv2 post-SFT RLVR] starting hardcoded automatic RLVR stage "
                f"(steps={int(rlvr_args.steps)}, ref={sft_ema_ckpt}, out_dir={rlvr_args.out_dir})",
                flush=True,
            )
            del opt
            if gpu_ema is not None:
                del gpu_ema
            if teacher_v1 is not None:
                del teacher_v1
            if pseudo_ref_model is not None:
                del pseudo_ref_model
            if rlvr_ref_model is not None:
                del rlvr_ref_model
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            post_sft_rlvr_result = run_train_v2(rlvr_args)

    return {
        "steps": steps,
        "history": history,
        "eval_history": eval_history,
        "best_val_ser": best_val_ser if eval_history else None,
        "best_ema_ser": best_ema_ser if eval_history else None,
        "optimizer_mode": opt_mode,
        "strip_grad_accum": strip_grad_accum,
        "params": param_summary,
        "perf_gate": perf_gate_summary,
        "post_sft_rlvr": post_sft_rlvr_result,
        "stream_telemetry": stream_telemetry_final_summary,
    }


# ---------------------------------------------------------------------------
# 7. CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="UniOMR v2 — Iter-11 Training & Hybrid v1->v2 Distillation")

    # Model preset & warm-start
    p.add_argument(
        "--preset",
        "--arch-preset",
        dest="preset",
        choices=[
            "small_45m",
            "edge85m",
            "pro200m",
            "iter15_pro200m",
            "iter16_pro200m",
            "iter16_edge85m",
            "v3_rebalanced_140m",
            "tiny",
        ],
        default="small_45m",
    )
    p.add_argument(
        "--bekern-full",
        action="store_true",
        default=False,
        help="Enable bekern-full 746-vocab + Layer 3 UTF-8 text head + 4-bit layer CE masking on any preset",
    )
    p.add_argument(
        "--bekern-full-stage",
        type=int,
        choices=[0, 1, 2],
        default=0,
        help="Iter 16/19 bekern-full 2-stage freeze/unfreeze: 0=off/standard, 1=freeze core (new tokens+registers+ModeGate+text head only), 2=joint unfreeze",
    )
    p.add_argument("--init-from", type=str, default=None, help="Warm-start full UniOMRv2 weights (strict=False, step resets to 0)")
    p.add_argument(
        "--resume",
        type=str,
        default=None,
        help="True resume from uni_omr_v2_latest.pt (restores model, EMA, optimizer states, global step, best SER, and RNG)",
    )
    p.add_argument("--init-encoder-from", type=str, default=None, help="Load I-JEPA v2 encoder weights (strict=False)")
    p.add_argument(
        "--vision-backbone",
        choices=["aniso_hybrid", "siglip2_naflex"],
        default="aniso_hybrid",
        help="Vision encoder backbone: 'aniso_hybrid' (default UniOMR v2) or 'siglip2_naflex' (EXP-Z0 Option C2 SigLIP2-SO400M-NaFlex ViT, zero InkTokenRouter)",
    )
    p.add_argument(
        "--siglip2-model-id",
        type=str,
        default="google/siglip2-so400m-patch16-naflex",
        help="Hugging Face model id for --vision-backbone siglip2_naflex",
    )
    p.add_argument(
        "--siglip2-max-patches",
        type=int,
        default=1536,
        help="Maximum NaFlex 16px patches per page for --vision-backbone siglip2_naflex (default: 1536)",
    )
    p.add_argument(
        "--no-siglip2-pretrained",
        dest="siglip2_pretrained",
        action="store_false",
        default=True,
        help="Initialize SigLIP2 vision model from config instead of downloading pretrained weights",
    )
    p.add_argument("--grad-checkpoint", action="store_true", help="Enable axial-only selective checkpointing")
    p.add_argument(
        "--selective-grad-checkpoint",
        action="store_true",
        default=False,
        help="Idea 13: dynamically skip/restrict grad_checkpoint on small/medium micro-batches (requires --grad-checkpoint; ratchets to full on OOM)",
    )
    p.add_argument(
        "--selective-ckpt-px-thr",
        type=int,
        default=2_800_000,
        help="Idea 13: B*H*W pixel threshold below which backbone+encoder+decoder skip checkpointing (default: 2800000)",
    )
    p.add_argument(
        "--selective-ckpt-full-px-thr",
        type=int,
        default=4_200_000,
        help="Idea 13: B*H*W pixel threshold above which full selective checkpointing is forced (default: 4200000)",
    )
    p.add_argument(
        "--selective-ckpt-bt-thr",
        type=int,
        default=2560,
        help="Idea 13: B*T decoder token threshold above which full selective checkpointing is forced (default: 2560)",
    )
    p.add_argument("--channels-last", action="store_true", help="Use channels_last on backbone")
    p.add_argument("--no-cudnn", action="store_true", help="Disable cuDNN (avoids cuDNN 9.10 33x conv plan recompilation stall on variable HxW shapes on Windows)")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--mixstyle-prob", type=float, default=0.30)
    p.add_argument("--tok-dropout", type=float, default=0.12)
    p.add_argument(
        "--reg-cooldown-decay",
        action="store_true",
        default=False,
        help="Opt-in: linearly decay residual dropout, tok_dropout, and rope_jitter to 0.0 during final 15%% cooldown (step_frac > 0.85)",
    )
    p.add_argument("--keep-ratio", type=float, default=0.40)
    p.add_argument("--dynamic-routing", action="store_true", default=True)
    p.add_argument("--no-dynamic-routing", dest="dynamic_routing", action="store_false")
    p.add_argument(
        "--adaptive-ink-target",
        action="store_true",
        default=True,
        help="Use per-page adaptive router ink threshold (default: True)",
    )
    p.add_argument("--no-adaptive-ink-target", dest="adaptive_ink_target", action="store_false")
    p.add_argument(
        "--adaptive-k-train",
        dest="adaptive_k_train",
        action="store_true",
        default=None,
        help="EXP-U04: use content-adaptive jittered k_train matching eval dynamic routing",
    )
    p.add_argument("--no-adaptive-k-train", dest="adaptive_k_train", action="store_false")
    p.add_argument(
        "--router-ink-max-weight",
        type=float,
        default=None,
        help="EXP-U04: ink_max weight in local_ink_grid = w*max + (1-w)*avg (default: None -> 0.5; Idea 15: 0.75)",
    )
    p.add_argument(
        "--router-bg-percentile",
        type=float,
        default=None,
        help="EXP-U04: background percentile for dynamic routing floor (default: None -> 0.10; Idea 15: 0.15)",
    )
    p.add_argument(
        "--max-mem-tokens",
        type=int,
        default=None,
        help="Override preset max_mem_tokens (default: None = use preset value, e.g. 4096 for v3_rebalanced_140m)",
    )
    p.add_argument(
        "--max-dec-len",
        type=int,
        default=None,
        help="Override preset UniOMRv2Config.max_dec_len (default: None = preset default 4096; use 12288 for iter39+)",
    )
    p.add_argument(
        "--dec-rope-base",
        type=float,
        default=None,
        help="Override preset decoder NTK RoPE base (default: None = preset default 10000.0; use 100000.0 for max_dec_len=12288)",
    )
    p.add_argument(
        "--chunked-ce-tokens",
        type=int,
        default=0,
        help="Compute lm_head + active-class CE in N-token chunks (default: 0 = off; e.g. 512 slashes peak logit VRAM 8-16x on T=8192-12288)",
    )
    p.add_argument(
        "--n-axial-layers",
        type=int,
        default=None,
        help="Override preset encoder n_axial_layers (default: None = preset default, e.g. 2; use 1 for ax1_gl5)",
    )
    p.add_argument(
        "--n-global-layers",
        type=int,
        default=None,
        help="Override preset encoder n_global_layers (default: None = preset default, e.g. 4; use 5 for ax1_gl5)",
    )
    p.add_argument(
        "--vrfm-band-alpha",
        type=float,
        default=None,
        help="Override router 3-row staff-band saliency smoothing alpha (default: None = config default 0.30)",
    )
    p.add_argument(
        "--n-register-tokens",
        type=int,
        default=None,
        help="Override preset encoder n_register_tokens (default: None = preset default; ov-17 promoted 8 for iter15_pro200m)",
    )
    p.add_argument(
        "--rope-jitter",
        type=float,
        default=None,
        help="Override preset encoder V2PE rope_jitter (default: None = preset default 0.08)",
    )
    p.add_argument(
        "--aniso-patch-merger",
        action="store_true",
        default=False,
        help="EXP-ARCH-02: use anisotropic PatchMerger1x2 (/8 vertical x /16 horizontal) instead of 2x2 (/16 x /16)",
    )
    p.add_argument("--mtp-k", type=int, default=4)
    p.add_argument(
        "--use-sys-y-aux",
        action="store_true",
        default=True,
        help="EXP-ARCH-03: enable SysYHead vertical-progress supervision on full-page batches (default: True)",
    )
    p.add_argument("--no-use-sys-y-aux", dest="use_sys_y_aux", action="store_false")
    p.add_argument("--use-sys-count-aux", action="store_true", default=True)
    p.add_argument("--no-use-sys-count-aux", dest="use_sys_count_aux", action="store_false")
    p.add_argument("--use-staff-seg-aux", action="store_true", default=True)
    p.add_argument("--no-use-staff-seg-aux", dest="use_staff_seg_aux", action="store_false")

    # Hybrid v1 -> v2 distillation
    p.add_argument("--teacher-ckpt", type=str, default=None, help="Frozen v1 UniOMRNet teacher checkpoint")
    p.add_argument("--precompute-teacher-cache", action="store_true", help="Precompute offline Top-K teacher cache and exit")
    p.add_argument("--teacher-cache-dir", type=str, default=None, help="Offline TopKTeacherCache directory")
    p.add_argument("--teacher-cache-k", type=int, default=8, help="Top-K logits stored in cache (default 8)")
    p.add_argument("--kd-beta", type=float, default=0.5, help="Generalized JSD beta in [0, 1]")
    p.add_argument("--kd-alpha", type=float, default=0.35, help="KD loss weight (cosine-annealed over last 25%%)")
    p.add_argument("--kd-temp", type=float, default=2.0, help="KD softmax temperature")
    p.add_argument(
        "--kd-teacher-ce-cap",
        type=float,
        default=0.0,
        help="Mask per-token KD to tokens where teacher CE <= cap (0.0 = disabled)",
    )
    p.add_argument(
        "--kd-rel-adv-margin",
        type=float,
        default=None,
        help="Optional relative-advantage KD gate: keep tokens where teacher_ce <= student_ce - margin (default None = disabled)",
    )
    p.add_argument(
        "--kd-hw-scale",
        type=float,
        default=1.0,
        help="Optional multiplier for kd_alpha on handwritten batches (default 1.0)",
    )
    p.add_argument(
        "--kd-prob",
        type=float,
        default=1.0,
        help="Probability of running frozen teacher KD on eligible microbatches (default 1.0)",
    )
    p.add_argument(
        "--teacher-max-dim",
        type=int,
        default=0,
        help="Optional max(H, W) downscale for frozen v1 teacher input (multiple of 32; 0 = disabled)",
    )
    p.add_argument(
        "--kd-stop-frac",
        type=float,
        default=1.0,
        help="Stop teacher KD and free teacher weights once step / total_steps >= kd_stop_frac (default 1.0)",
    )
    p.add_argument(
        "--pseudo-struct-rkl-weight",
        type=float,
        default=0.0,
        help="EXP-U05 KL-Lock: opt-in Reverse-KL (beta=0.0) weight against frozen teacher on structural tokens of real_hw_pseudo rows (default 0.0 = disabled)",
    )
    p.add_argument(
        "--pseudo-struct-rkl-temp",
        type=float,
        default=1.0,
        help="EXP-U05 KL-Lock: softmax temperature for structural Reverse-KL (default 1.0)",
    )
    p.add_argument(
        "--pseudo-rkl-ref-ckpt",
        type=str,
        default=None,
        help="EXP-U05 KL-Lock: explicit frozen reference checkpoint path (survives --resume; overrides init-from/model clone)",
    )
    p.add_argument(
        "--pseudo-rkl-use-ema",
        action="store_true",
        default=False,
        help="EXP-U05 KL-Lock: use device-resident GPUEmaShadow via functional_call as reference (0 extra model VRAM; requires --gpu-ema-decay > 0)",
    )
    p.add_argument(
        "--no-pseudo-rkl-damp-struct-ce",
        action="store_true",
        default=False,
        help="EXP-U05 KL-Lock: disable automatic damping of --struct-token-loss-weight to 1.0 on batches containing real_hw_pseudo rows",
    )
    # Wave-A EXP-A01 & EXP-A12 opt-in zero-init architectural modules (ALL default False)
    p.add_argument(
        "--enable-staff-rectifier",
        action="store_true",
        default=False,
        help="EXP-A01: enable zero-init ColumnarStaffRectifier (+0.08M) at /8 inside AnisotropicMusicBackbone (default False)",
    )
    p.add_argument(
        "--rectifier-max-disp",
        type=float,
        default=0.06,
        help="EXP-A01: max vertical normalized grid displacement for ColumnarStaffRectifier (default 0.06)",
    )
    p.add_argument(
        "--rectifier-smooth-weight",
        type=float,
        default=0.05,
        help="EXP-A01: smoothness regularization weight for ColumnarStaffRectifier (default 0.05)",
    )
    p.add_argument(
        "--enable-vprofile-struct-head",
        action="store_true",
        default=False,
        help="EXP-A12: enable Vertical-Profile StructureVerifyHead + zero-init EosProgressGate (+0.55M, default False)",
    )
    p.add_argument(
        "--vprofile-struct-loss-weight",
        type=float,
        default=0.20,
        help="EXP-A12: auxiliary loss weight for StructureVerifyHead (default 0.20)",
    )

    # Optimizer & WSD schedule
    p.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--muon-lr", type=float, default=None, help="Optional separate LR for Muon 2D weights")
    p.add_argument(
        "--pos2d-lr-scale",
        type=float,
        default=1.0,
        help="LR multiplier for encoder.pos2d_proj parameters (default 1.0 = unchanged; e.g. 0.25)",
    )
    p.add_argument(
        "--backbone-lr-scale",
        type=float,
        default=1.0,
        help="Discriminative LR multiplier for backbone.* parameters (default 1.0; recommended 0.25 for warm-start SFT)",
    )
    p.add_argument(
        "--encoder-lr-scale",
        type=float,
        default=1.0,
        help="Discriminative LR multiplier for encoder.* / deepstack_fusions.* parameters (default 1.0; recommended 0.35 for warm-start SFT)",
    )
    p.add_argument(
        "--early-dec-lr-scale",
        type=float,
        default=1.0,
        help="Discriminative LR multiplier for early half of dec_layers.* parameters (default 1.0; recommended 0.60 for warm-start SFT)",
    )
    p.add_argument("--weight-decay", type=float, default=0.04)
    p.add_argument(
        "--lm-head-weight-decay",
        type=float,
        default=0.05,
        help="Dedicated AdamW weight decay for lm_head.weight (default 0.05)",
    )
    p.add_argument(
        "--lm-head-max-sigma",
        type=float,
        default=25.0,
        help="1-step power-iteration spectral-norm clamp on lm_head.weight after opt.step() (default 25.0; <= 0 disables)",
    )
    p.add_argument(
        "--backbone-weight-decay",
        type=float,
        default=None,
        help="Optional dedicated AdamW weight decay for backbone.* parameters (default None = use --weight-decay; recommended 0.03)",
    )
    p.add_argument(
        "--muon-weight-decay",
        type=float,
        default=0.03,
        help="Decoupled weight decay for Muon 2D Transformer matrices (default 0.03)",
    )
    p.add_argument(
        "--muon-cooldown-weight-decay",
        type=float,
        default=0.005,
        help="Target Muon weight decay at end of WSD cooldown (linear anneal from --muon-weight-decay; < 0 disables; default 0.005)",
    )
    p.add_argument(
        "--cautious-muon",
        action="store_true",
        default=True,
        help="Enable Cautious Muon sign-agreement update masking (default: True)",
    )
    p.add_argument(
        "--no-cautious-muon",
        dest="cautious_muon",
        action="store_false",
        help="Disable Cautious Muon masking (use raw Newton-Schulz orthogonalized updates)",
    )
    p.add_argument(
        "--adamw-beta2",
        type=float,
        default=0.98,
        help="AdamW beta2 second-moment decay (default 0.98)",
    )
    p.add_argument(
        "--no-decay-1d",
        action="store_true",
        default=True,
        help="Exclude 1D/0D params (norms, biases, scalar gates) and embeddings from AdamW weight decay (default True)",
    )
    p.add_argument(
        "--decay-1d",
        dest="no_decay_1d",
        action="store_false",
        help="Opt out of --no-decay-1d and apply weight decay to 1D/0D params and embeddings",
    )
    p.add_argument(
        "--grad-clip",
        type=float,
        default=2.0,
        help="Max gradient norm for AdamW clip_grad_norm_ (default 2.0; <= 0 disables AdamW clipping)",
    )
    p.add_argument(
        "--muon-grad-clip",
        type=float,
        default=1.0,
        help="Max gradient norm for Muon 2D clip_grad_norm_ (default 1.0; <= 0 disables Muon clipping)",
    )
    p.add_argument("--lr-schedule", choices=["wsd", "cosine"], default="wsd")
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--wsd-decay-frac", type=float, default=0.25)
    p.add_argument(
        "--wsd-decay-shape",
        choices=["1-sqrt", "cosine", "linear"],
        default="1-sqrt",
        help="Cooldown decay shape for --lr-schedule wsd (default: '1-sqrt' per EPFL WSD scaling laws)",
    )
    p.add_argument("--min-lr-ratio", type=float, default=0.05)

    # Losses, CASS, QAT, EMA, Autosave
    p.add_argument("--mtp-loss-weight", type=float, default=0.05)
    p.add_argument("--saliency-loss-weight", type=float, default=0.10)
    p.add_argument("--sys-y-loss-weight", type=float, default=0.25)
    p.add_argument(
        "--sys-staff-bar-head",
        "--use-sys-staff-bar-head",
        dest="sys_staff_bar_head",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-04 training-only SysStaffBarHead predicting (n_staves, n_bars) per <sys> (0%% infer cost)",
    )
    p.add_argument(
        "--sys-staff-bar-weight",
        dest="sys_staff_bar_weight",
        type=float,
        default=0.15,
        help="Smooth-L1 loss weight for --sys-staff-bar-head (EXP-V3-04 default: 0.15)",
    )
    p.add_argument(
        "--vertical-conv-sys-count",
        dest="vertical_conv_sys_count",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-04 1D vertical Conv1d + attention SysCountHead over row-pooled encoder features",
    )
    p.add_argument(
        "--soft-band-cross-attn",
        "--use-coordkey-2d-band-bias",
        dest="soft_band_cross_attn",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-04 zero-init soft Gaussian vertical band bias in cross-attention (+n_dec_layers*n_heads params)",
    )
    p.add_argument(
        "--visual-gated-xattn",
        "--use-visual-evidence-gate",
        dest="visual_gated_xattn",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-05 zero-init SDPA-safe Visual-Evidence-Gated Cross-Attention residual (6 params/layer)",
    )
    p.add_argument(
        "--rope-coord-scale-y",
        dest="rope_coord_scale_y",
        type=float,
        default=None,
        help="Opt-in EXP-V3-03 anisotropic Y-axis RoPE coord_scale (e.g. 256.0 while X stays 128.0; 0 extra params)",
    )
    p.add_argument(
        "--staff-geometry-field",
        "--use-staff-geom-field",
        dest="staff_geometry_field",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-03 inference-active ~0.33M StaffGeometryField + zero-init FiLM into encoder tokens",
    )
    p.add_argument("--sys-count-loss-weight", type=float, default=0.25)
    p.add_argument("--staff-seg-loss-weight", type=float, default=0.20)
    p.add_argument("--stroke-hog-weight", type=float, default=0.0)
    p.add_argument(
        "--text-aux-loss-weight",
        type=float,
        default=0.10,
        help="Override for text-aux head CE loss weight (default: 0.10; 0.05..0.12 prevents L3 dominating music CE)",
    )
    p.add_argument(
        "--text-gate-loss-weight",
        type=float,
        default=0.10,
        help="Loss weight for text_mode_gate BCE (kept constant during WSD cooldown; default: 0.10)",
    )
    p.add_argument(
        "--schema-mask-v1",
        action="store_true",
        default=True,
        help="Mask the 28 bekern+v2a-only logits to -1e4 on v1 rows during CE/MTP loss (default: True)",
    )
    p.add_argument("--no-schema-mask-v1", dest="schema_mask_v1", action="store_false")
    p.add_argument(
        "--bd3-repair-weight",
        type=float,
        default=0.0,
        help="Loss weight for BD3-LM + ReMDM-conf complementary masked-diffusion repair head (0.0 = disabled)",
    )
    p.add_argument(
        "--bd3-n-views",
        type=int,
        default=2,
        help="Number of complementary masked views per step for BD3 repair loss (default: 2)",
    )
    p.add_argument("--label-smoothing", type=float, default=0.03)
    p.add_argument(
        "--ce-inv-freq-gamma",
        type=float,
        default=0.0,
        help="Opt-in power-law inverse-frequency CE token weights (p_ref/p_tok)^gamma capped at 3.5x (default 0.0 = off; recommended 0.25 for iter32)",
    )
    p.add_argument(
        "--aux-cooldown-decay",
        action="store_true",
        default=True,
        help="Linearly decay sys_y/sys_count to 0.1x during WSD cooldown while keeping text_aux/text_gate constant at 1.0x (default: True)",
    )
    p.add_argument(
        "--no-aux-cooldown-decay",
        dest="aux_cooldown_decay",
        action="store_false",
        help="Disable WSD cooldown decay of auxiliary loss weights",
    )
    p.add_argument(
        "--state-token-loss-weight",
        type=float,
        default=2.5,
        help="Per-token CE loss weight for musical state tokens (time-*, key*, clef-*, tuplet-start-*); default 2.5 (iter29)",
    )
    p.add_argument(
        "--struct-token-loss-weight",
        type=float,
        default=3.0,
        help="Per-token CE loss weight for structural anchors (<sys>, <staff>, bar*); default 3.0 (iter29 / goal.md §6.2 #3)",
    )
    p.add_argument(
        "--eos-token-loss-weight",
        type=float,
        default=5.0,
        help=(
            "Loss-balance hyperparameter: per-token CE loss weight for EOS_ID (<eos>) "
            "(default 5.0, must be >= 1.0). Counteracts EOS CE starvation (~0.07%% of "
            "per-page CE at 1.0x vs 3.0x structural anchors) so the decoder learns crisp "
            "page termination; exposed cleanly for HPO/recipes."
        ),
    )
    p.add_argument(
        "--expr-token-loss-weight",
        type=float,
        default=1.5,
        help="Per-token CE loss weight for expressive tokens (dyn-*, hairpin-*, slur-*, tie-*, art-*, fermata, stacc, accent, tenuto, ottava-*); default 1.5 (iter29)",
    )
    p.add_argument(
        "--logit-z-loss-weight",
        type=float,
        default=1e-5,
        help="PaLM/ST-MoE logit z-loss weight over valid LM target positions (default 1e-5; 0.0 = disabled)",
    )
    p.add_argument("--cass-prob", "--cass-prob-start", dest="cass_prob", type=float, default=0.0)
    p.add_argument(
        "--cass-prob-end",
        type=float,
        default=0.0,
        help="EXP-V3-08: linear ramp end value for cass_prob over [cass_start_frac, 1.0] (default: 0.0 = constant --cass-prob)",
    )
    p.add_argument(
        "--cross-style-kl-weight",
        type=float,
        default=0.0,
        help="EXP-V3-08: symmetric cross-style logit KL consistency weight when paired views are present (default: 0.0 = off)",
    )
    p.add_argument(
        "--cross-style-kl-temp",
        type=float,
        default=1.0,
        help="EXP-V3-08: softmax temperature for cross-style logit KL consistency (default: 1.0)",
    )
    p.add_argument(
        "--cass-batch-prob",
        type=float,
        default=1.0,
        help="Probability of running the CASS draft decoder pass on a microbatch (default 1.0)",
    )
    p.add_argument(
        "--cass-start-frac",
        type=float,
        default=0.0,
        help="Skip CASS draft passes until step / total_steps >= cass_start_frac (default: 0.0)",
    )
    p.add_argument("--qat-int4", action="store_true")
    p.add_argument(
        "--qat-int4-start-frac",
        type=float,
        default=0.0,
        help="Enable late-stage QATInt4ControllerV2 starting at this fraction of total steps "
        "(default: 0.0 = off; e.g. 0.85 activates QAT in the final 15%% of steps)",
    )
    p.add_argument("--qat-int4-last-frac", type=float, default=0.15)
    p.add_argument("--qat-int4-block-size", type=int, default=32)
    p.add_argument("--gpu-ema-decay", type=float, default=0.9985)
    p.add_argument(
        "--gpu-ema-cooldown-decay",
        type=float,
        default=0.0,
        help="Target EMA decay at end of WSD cooldown (linear anneal from --gpu-ema-decay; <= 0 disables; default 0.0)",
    )
    p.add_argument(
        "--gpu-ema-warmup",
        action="store_true",
        default=True,
        help="Enable d_step = min(decay, (1+step)/(10+step)) EMA warmup (default: True)",
    )
    p.add_argument(
        "--no-gpu-ema-warmup",
        dest="gpu_ema_warmup",
        action="store_false",
        help="Disable EMA decay warmup (use fixed decay from step 1)",
    )
    p.add_argument("--gpu-ema-every", type=int, default=5)
    p.add_argument(
        "--lr-coupled-ema",
        action="store_true",
        default=False,
        help="Scale (1 - d_t) proportionally to cur_lr / max_lr so EMA half-life tracks actual LR (default: False)",
    )
    p.add_argument(
        "--gear2-cotrain-prob",
        type=float,
        default=0.0,
        help="Probability of Two-Gear scale_id=1 system-subset crop co-training on >=3-system fullpage samples (default: 0.0 = off)",
    )
    p.add_argument(
        "--visual-grounding-loss-weight",
        type=float,
        default=0.0,
        help="Weight for training-only Flash-safe anchor 2D visual grounding & coverage loss on last cross-attn bank (default: 0.0 = off)",
    )
    p.add_argument(
        "--save-pre-cooldown",
        action="store_true",
        default=True,
        help="Auto-save full-state pre_cooldown_step{N}.pt at the last WSD plateau step (default: True)",
    )
    p.add_argument(
        "--no-save-pre-cooldown",
        dest="save_pre_cooldown",
        action="store_false",
        help="Disable automatic pre-cooldown full-state snapshot",
    )
    p.add_argument("--save-every-minutes", type=float, default=20.0)
    p.add_argument(
        "--save-ema-milestones",
        type=int,
        default=4000,
        help="Save periodic EMA milestone uni_omr_v2_ema_step{N}.pt every N steps (default: 4000; 0 disables)",
    )
    p.add_argument(
        "--ema-milestone-steps",
        type=str,
        default="",
        help="Comma-separated exact global steps to save permanent uni_omr_v2_ema_step{step:06d}.pt snapshots (never pruned)",
    )
    p.add_argument(
        "--keep-ema-milestones",
        type=int,
        default=0,
        help="Max periodic EMA milestone checkpoints to retain on disk (0 = keep all; >0 = keep last K)",
    )
    p.add_argument(
        "--best-min-step",
        type=int,
        default=0,
        help="Defer updating uni_omr_v2_best.pt / uni_omr_v2_ema_best.pt until step >= N (default: 0)",
    )

    # Data & training loop
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="bf16", action="store_false")
    p.add_argument(
        "--torch-compile",
        action="store_true",
        default=False,
        help="Opt-in in-place submodule torch.compile(dynamic=True) on Linux CUDA (A100/H100); safely ignored on Windows/CPU",
    )
    p.add_argument(
        "--torch-compile-mode",
        choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs"],
        default="default",
        help="Mode passed to submodule torch.compile when --torch-compile is enabled (default: 'default')",
    )
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--strip-batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument(
        "--dynamic-bs-max",
        type=int,
        default=0,
        help="Idea 13: enable Dynamic2DBatchPrefetcher packing B in 1..N into exact (batch_size*grad_accum) step-groups (0 = disabled; 4 recommended on 4080S)",
    )
    p.add_argument(
        "--dynamic-bs-max-bytes",
        type=int,
        default=14000,
        help="Idea 13: per-micro-batch B*max_bekern_bytes budget for Dynamic2DBatchPrefetcher (default: 14000)",
    )
    p.add_argument(
        "--strip-grad-accum",
        type=int,
        default=0,
        help="Explicit grad accumulation steps for strip batches (0 = auto legacy formula)",
    )
    p.add_argument("--curriculum", choices=["strip", "fullpage", "mixed"], default="mixed")
    p.add_argument("--fullpage-frac", type=float, default=0.65)
    p.add_argument("--hw-frac", type=float, default=0.30)
    p.add_argument("--strip-dirs", nargs="*", default=[])
    p.add_argument("--hw-strip-dirs", nargs="*", default=[])
    p.add_argument(
        "--canonicalize-strips",
        action="store_true",
        default=False,
        help=(
            "Opt-in D1-02: apply bekern_canon.canonicalize_bekern() to UniStripDataset "
            "labels on load (cached, idempotent; default False for backward compat)."
        ),
    )
    p.add_argument("--fullpage-dirs", nargs="*", default=[])
    p.add_argument("--fullpage-manifest", type=str, default=None)
    p.add_argument(
        "--require-bekern-full-gt",
        action="store_true",
        default=None,
        help="Strictly require <schema:full> bekern_version='full' GT on non-neg_control rows (default: True when --bekern-full is enabled, else False).",
    )
    p.add_argument(
        "--no-require-bekern-full-gt",
        dest="require_bekern_full_gt",
        action="store_false",
        help="Disable strict bekern-full GT validation even when --bekern-full is enabled.",
    )
    p.add_argument("--max-systems-per-page", type=int, default=16, help="Drop full-page rows with more than this many systems (default: 16; 0 disables)")
    p.add_argument("--strip-height", type=int, default=192)
    p.add_argument("--max-strip-width", type=int, default=1024)
    p.add_argument("--fullpage-max-dim", type=int, default=1280)
    p.add_argument(
        "--prog-res-schedule",
        type=str,
        default="",
        help="Optional progressive full-page resolution schedule 'frac:dim,...' (e.g. '0.0:896,0.35:1152,0.65:1408'; '' = off)",
    )
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--seq-len", type=int, default=64, help="Synthetic dry-run seq length")
    p.add_argument("--augment", action="store_true", default=True)
    p.add_argument("--no-augment", dest="augment", action="store_false")
    p.add_argument(
        "--aug-prob",
        type=float,
        default=0.65,
        help="Target total photo-augmented fraction (VARIANCE.md v5 65/35 parity; auto-balanced against offline *_photo.jpg share unless --no-auto-photo-balance)",
    )
    p.add_argument(
        "--no-auto-photo-balance",
        dest="auto_photo_balance",
        action="store_false",
        default=True,
        help="Disable per-domain offline *_photo.jpg compensation (legacy raw conditional aug_prob)",
    )
    _default_rust_degrade_bin = str(
        Path(__file__).resolve().parents[2]
        / "data-gen"
        / "photo-degrade"
        / "target"
        / "release"
        / ("photo-degrade.exe" if os.name == "nt" else "photo-degrade")
    )
    p.add_argument(
        "--online-rust-degrade",
        action="store_true",
        default=False,
        help="Enable live per-draw Rust photo-degrade --stdin-worker on clean source sheets (fresh deterministic seed every draw)",
    )
    p.add_argument(
        "--online-rust-degrade-prob",
        type=float,
        default=0.65,
        help="Probability of applying live Rust photo-degrade per draw on clean printed & clean_for_degrade hw_sim sheets (default: 0.65; remaining ~35%% untouched clean scan/render)",
    )
    p.add_argument(
        "--online-rust-degrade-real-prob",
        type=float,
        default=0.50,
        help="Probability of applying live Rust camera-only JIT phone-photo degradation per draw on real HW archival scans & legacy already-aged hw_sim sheets (default: 0.50)",
    )
    p.add_argument(
        "--real-sheet-jit-mode",
        type=str,
        choices=("camera_only", "full", "off"),
        default="camera_only",
        help="JIT degradation mode for real HW archival scans & legacy already-aged hw_sim sheets: camera_only (phone-photo --reduced --fast-banks, default), full, or off",
    )
    p.add_argument(
        "--real-sheet-jit-strength",
        type=float,
        default=0.40,
        help="Strength override [0..1] for camera_only JIT phone-photo degradation on already-aged real/HW sheets (default: 0.40)",
    )
    p.add_argument(
        "--online-rust-degrade-profile-mix",
        type=str,
        default="variance_v4",
        help="doc-photo-degrade --profile-mix used for clean printed & clean_for_degrade hw_sim masters (default: variance_v4)",
    )
    p.add_argument(
        "--dedup-offline-photos",
        action="store_true",
        default=False,
        help="Collapse offline pre-degraded *_photo.jpg duplicate rows back to their clean source sheets in memory before sampler/dataset setup",
    )
    p.add_argument(
        "--online-rust-degrade-bin",
        type=str,
        default=_default_rust_degrade_bin,
        help=f"Path to photo-degrade release binary supporting --stdin-worker (default: {_default_rust_degrade_bin})",
    )
    p.add_argument(
        "--online-jit-render",
        dest="online_jit_render",
        action="store_true",
        default=False,
        help="Opt-in (iter33+) non-blocking async JIT renderer for printed & hw_sim training slots (default: False)",
    )
    p.add_argument(
        "--no-online-jit-render",
        dest="online_jit_render",
        action="store_false",
        help="Explicitly disable --online-jit-render (used automatically in post-SFT RLVR)",
    )
    p.add_argument(
        "--online-jit-render-catalog",
        type=str,
        default=r"D:\tmp\symbolic_score_catalog_iter33.jsonl",
        help="Path to commercial-clean symbolic score catalog JSONL for --online-jit-render",
    )
    p.add_argument(
        "--online-jit-render-workers",
        type=int,
        default=2,
        help="Number of low-priority background CPU worker processes for --online-jit-render (default: 2)",
    )
    p.add_argument(
        "--online-jit-render-prob",
        type=float,
        default=0.50,
        help="Probability of popping a fresh async JIT render for printed/hw_sim slots (default: 0.50)",
    )
    p.add_argument(
        "--online-jit-render-queue-size",
        type=int,
        default=48,
        help="Total bounded async ring-buffer queue capacity across printed & hw_sim buckets (default: 48)",
    )
    p.add_argument(
        "--online-jit-render-timeout-sec",
        type=float,
        default=40.0,
        help="Base per-score timeout in seconds for AsyncJitRenderPool background workers (default: 40.0; LilyPond >=35s, MuseScore batch >=45s, Verovio >=25s, hw_sim >=30s)",
    )
    p.add_argument(
        "--online-jit-v64-perturb",
        action="store_true",
        default=False,
        help="Enable VARIANCE.md v6.4 Verovio SVG perturbations (G2/G3/M2-M10/G5/E9/V2) inside --online-jit-render (default: False)",
    )
    p.add_argument(
        "--online-jit-sym-perturb-prob",
        type=float,
        default=0.0,
        help="Probability of applying VARIANCE.md v6.4 symbolic MusicXML perturbations inside --online-jit-render (default: 0.0)",
    )
    p.add_argument(
        "--online-jit-cutmix-prob",
        type=float,
        default=0.0,
        help="Probability of applying G4 system-level CutMix inside --online-jit-render (default: 0.0)",
    )
    p.add_argument(
        "--online-jit-deficit-json",
        type=str,
        default="",
        help="Optional path to deficits.json loaded via DeficitJitController to set AsyncJitRenderPool printed_weights & hw_sim_prob (default: '')",
    )
    p.add_argument(
        "--online-jit-symbol-soup-prob",
        type=float,
        default=0.0,
        help="Probability of generating a grammar-valid uniform-coverage symbol_soup score (routed across hw_sim ~45%%, Verovio ~35%%, MuseScore ~20%%) inside --online-jit-render; auto-decays 4x during WSD cooldown (default: 0.0)",
    )
    p.add_argument(
        "--real-hw-photo-aug-prob",
        type=float,
        default=None,
        help="Optional explicit phone-photo aug prob override for clean real-HW/archival domains (default: None = use effective aug_prob)",
    )
    p.add_argument(
        "--aug-curriculum-ramp",
        action="store_true",
        default=False,
        help="Opt-in VARIANCE.md §4.4 step-based augmentation curriculum ramp (Stage 1 mild; Stage 2 linear ramp 20%%->85%%, 0.5x cooldown 85%%->100%%, clean >= 35%%)",
    )
    p.add_argument(
        "--max-image-repeats",
        type=int,
        default=0,
        help="Opt-in VARIANCE.md §5.1 post-sampler per-epoch unique-image repeat cap (0 = off; 4 for VARIANCE.md v3)",
    )
    p.add_argument(
        "--max-run-epochs-per-bucket",
        type=str,
        default="0.0",
        help="Opt-in run-level epoch cap per bucket scaling bucket quotas (default '0.0' = off; e.g. 'real_hw_archival:6.0,real_hw_pseudo:2.0,default:4.0')",
    )
    p.add_argument(
        "--rism-style-dir",
        type=str,
        default="",
        help="Optional directory of unpaired archival RISM images for online FDA / Color-AdaIN transfer",
    )
    p.add_argument(
        "--rism-style-max-cached",
        type=int,
        default=256,
        help="Max number of style reference images cached in RAM by RismStylePool (default: 256; use 4096 for All-Centuries pool)",
    )
    p.add_argument(
        "--rism-fda-prob",
        type=float,
        default=0.0,
        help="Probability of applying RISM 2D-FFT FDA transfer during online augmentation (default 0.0)",
    )
    p.add_argument(
        "--rism-adain-prob",
        type=float,
        default=0.0,
        help="Probability of applying RISM Color-AdaIN transfer during online augmentation (default 0.0)",
    )
    p.add_argument(
        "--rism-fda-beta",
        type=float,
        default=0.02,
        help="Low-frequency amplitude swap bandwidth beta for RISM FDA transfer (default 0.02)",
    )
    p.add_argument("--multi-scale", action="store_true", default=True)
    p.add_argument(
        "--fixed-hw-buckets",
        action="store_true",
        default=False,
        help="Snap full-page batch (H, W) up to 6 canonical buckets (never crops; falls back to mult-64)",
    )
    p.add_argument("--stratified-fullpage", action="store_true", default=True)
    p.add_argument(
        "--stratified-preset",
        choices=["v1", "v2", "v3", "v4_hw70", "v5_iter16_24k", "v5_iter16b_24k", "v6_hw85", "v7_hw85_full", "v8_iter20_pure", "v9_iter23", "v10_iter24", "v11_iter26", "v12_iter28", "v13_iter29", "v14_iter30", "v15_iter38"],
        default=None,
        help="Stratified full-page weight preset: v1..v13_iter29, v14_iter30 (11-bucket Iter 30 micro-epoch cyclic deck), v15_iter38 (12-bucket Iter 38 staff-stratified real_hw_3plus 6%% / real_hw_1_2 4%% deck)",
    )
    p.add_argument(
        "--real-substrate-dir",
        type=str,
        default="",
        help="EXP-U02: optional directory of real-archival blank substrate JPEGs for online Beer-Lambert transplanting on clean hw_sim",
    )
    p.add_argument(
        "--real-substrate-prob",
        type=float,
        default=0.0,
        help="EXP-U02: probability of online Beer-Lambert real-substrate transplanting on clean hw_sim rows (default 0.0 = disabled)",
    )
    p.add_argument(
        "--split-archival-hw",
        action="store_true",
        default=False,
        help="Split real_hw into real_hw_archival (10%%) vs real_hw_stitched (6%%) in stratified full-page sampler",
    )
    p.add_argument("--val-count", type=int, default=16)
    p.add_argument(
        "--val-real-hw-count",
        type=int,
        default=0,
        help="Deterministic count of real_hw full-page items reserved for fullpage_hw_val (0 = disabled)",
    )
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument(
        "--eval-ema-only",
        action="store_true",
        default=True,
        help="When gpu_ema is active, skip redundant raw-model eval decode during training (default: True)",
    )
    p.add_argument(
        "--no-eval-ema-only",
        dest="eval_ema_only",
        action="store_false",
        help="Run both raw-model and EMA eval decodes during training",
    )
    p.add_argument("--eval-max-len", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--prefetch-threads", type=int, default=None)
    p.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help="PyTorch intra-op CPU thread count (default: 1 when prefetch_threads > 0, else unchanged)",
    )
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument(
        "--stream-telemetry-path",
        type=str,
        default=None,
        help="G10 live stream variance telemetry JSONL path (default: <out_dir>/stream_variance_telemetry.jsonl when --out-dir is set; set to 'none' or '' to disable)",
    )
    p.add_argument(
        "--stream-telemetry-interval",
        type=int,
        default=500,
        help="Flush and log G10 live stream variance telemetry summary every N steps (default: 500; 0 = final summary only)",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--train-prose-head-only",
        action="store_true",
        default=False,
        help="Freeze backbone/encoder/decoder and optimize ONLY model.encoder.prose_layout_head",
    )
    p.add_argument(
        "--cotrain-prose-head",
        action="store_true",
        default=False,
        help="Native SFT co-training for 11-class ProseLayoutHead on p3.detach() when prose_gt_boxes are present (default: False)",
    )
    p.add_argument(
        "--use-vertical-spatial-layout-head",
        action="store_true",
        default=False,
        help="Opt-in JEPA-shielded VerticalSpatialLayoutHead (n_bins=128) on p3.detach() (default: False)",
    )
    p.add_argument(
        "--vertical-spatial-loss-weight",
        type=float,
        default=0.25,
        help="Loss weight for VerticalSpatialLayoutHead (sys_count + 0.5*staves_per_sys + sys_y_bands; default: 0.25)",
    )
    p.add_argument(
        "--prose-layout-loss-weight",
        type=float,
        default=1.0,
        help="Loss weight for 11-class ProseLayoutHead (default: 1.0)",
    )
    p.add_argument(
        "--prose-class-weights",
        type=str,
        choices=("none", "sqrt_inv"),
        default="none",
        help="Per-class focal positive loss weights for ProseLayoutHead ('none'=uniform 1.0, 'sqrt_inv'=DEFAULT_PROSE_CLASS_WEIGHTS)",
    )
    p.add_argument(
        "--teacher-drop-step",
        type=int,
        default=None,
        help="Exact global step to free frozen teacher_v1 and stop KD (default: 6000 for v3_rebalanced_140m, else 0=disabled)",
    )
    p.add_argument(
        "--perf-gate",
        action="store_true",
        default=False,
        help="Log per-step timing, data-wait %%, peak CUDA VRAM (MiB/GiB), and NaN/grad-norm checks",
    )
    # EXP-L1: Verifiable-Reward GRPO (100% opt-in, default False)
    p.add_argument(
        "--rlvr-grpo",
        action="store_true",
        default=False,
        help="Opt-in EXP-L1 Verifiable-Reward GRPO interleaved with SFT (default False)",
    )
    p.add_argument("--rlvr-group-size", type=int, default=4, help="GRPO rollouts G per image (default 4)")
    p.add_argument("--rlvr-temp", type=float, default=0.85, help="GRPO rollout sampling temperature (default 0.85)")
    p.add_argument("--rlvr-top-p", type=float, default=0.92, help="GRPO rollout nucleus top-p (default 0.92)")
    p.add_argument("--rlvr-kl-beta", type=float, default=0.04, help="GRPO reverse KL penalty weight vs frozen pi_ref (default 0.04)")
    p.add_argument("--rlvr-clip-eps", type=float, default=0.20, help="GRPO PPO-style clip epsilon (default 0.20)")
    p.add_argument("--rlvr-every", type=int, default=2, help="Run a GRPO step every N training steps (default 2)")
    p.add_argument(
        "--rlvr-micros-per-step",
        type=int,
        default=2,
        help="Max GRPO micro-steps per RLVR optimizer step (default 2; 0 = legacy all grad_accum micros)",
    )
    p.add_argument(
        "--rlvr-max-len",
        type=int,
        default=1536,
        help="Max rollout generation length for RLVR-GRPO (default 1536; capped at min(seq_len + 128, rlvr_max_len))",
    )
    p.add_argument(
        "--rlvr-dense-prm",
        dest="rlvr_dense_prm",
        action="store_true",
        default=True,
        help="Enable bar-level Dense PRM token advantage shaping inside rlvr_grpo_step (default True)",
    )
    p.add_argument(
        "--no-rlvr-dense-prm",
        dest="rlvr_dense_prm",
        action="store_false",
        help="Disable bar-level Dense PRM token advantage shaping inside rlvr_grpo_step",
    )
    p.add_argument(
        "--rlvr-dense-prm-alpha",
        type=float,
        default=0.35,
        help="Blending weight alpha for bar-level Dense PRM token advantages (default 0.35)",
    )
    p.add_argument(
        "--rlvr-ref-ckpt",
        type=str,
        default=None,
        help="Frozen reference checkpoint path for RLVR-GRPO KL anchor (defaults to --init-from; required with --rlvr-grpo --resume)",
    )
    # Corrupted-prefix self-correction & token-level unlikelihood loss (100% opt-in, default 0.0)
    p.add_argument(
        "--prefix-corrupt-prob",
        type=float,
        default=0.0,
        help="Probability of applying structured bekern prefix corruption per training row (default 0.0 = off)",
    )
    p.add_argument(
        "--prefix-corrupt-start-frac",
        type=float,
        default=0.15,
        help="Training step fraction at which prefix corruption activates (default 0.15)",
    )
    p.add_argument(
        "--prefix-corrupt-end-frac",
        type=float,
        default=0.90,
        help="Training step fraction at which prefix corruption stops (default 0.90)",
    )
    p.add_argument(
        "--unlikelihood-weight",
        type=float,
        default=0.0,
        help="Weight for vectorized token-level unlikelihood loss on repeated 4-grams and false multi-staff bar-rest (default 0.0 = off)",
    )
    # Hardcoded automatic in-process post-SFT RLVR (iter33+; tri-state default=None)
    p.add_argument(
        "--auto-post-sft-rlvr",
        dest="auto_post_sft_rlvr",
        action="store_true",
        default=None,
        help="Force automatic in-process post-SFT RLVR-GRPO stage after SFT finishes (default None: auto-enabled on >=4k-step v3_rebalanced_140m runs)",
    )
    p.add_argument(
        "--no-auto-post-sft-rlvr",
        dest="auto_post_sft_rlvr",
        action="store_false",
        help="Disable automatic in-process post-SFT RLVR-GRPO stage",
    )
    p.add_argument(
        "--post-sft-rlvr-steps",
        type=int,
        default=400,
        help="Number of steps for the automatic post-SFT RLVR stage (default: 400)",
    )
    p.add_argument(
        "--post-sft-rlvr-lr",
        type=float,
        default=1.5e-5,
        help="Learning rate (and Muon LR) for the automatic post-SFT RLVR stage (default: 1.5e-5)",
    )
    p.add_argument(
        "--post-sft-rlvr-manifest",
        type=str,
        default=None,
        help="Optional manifest path for the automatic post-SFT RLVR stage (default None: companion JSONL of D:\\tmp\\mega_corpus_200gb\\rlvr_megacorp_unlabeled_10k.tar, falling back to D:\\tmp\\rlvr_megacorp_unlabeled_10k.tar, else reuse --fullpage-manifest)",
    )
    # Online HPO Controller (100% opt-in, default 0 = off -> bit-identical)
    p.add_argument(
        "--online-hpo-every",
        type=int,
        default=0,
        help="Opt-in Online HPO step interval inside training loop (0 = off; e.g. 1000)",
    )
    p.add_argument(
        "--online-hpo-eta",
        type=float,
        default=0.35,
        help="Online HPO DoReMi/EXP3 bucket-reweighting step size eta (default: 0.35)",
    )
    p.add_argument(
        "--online-hpo-arms",
        type=str,
        default="buckets,kd_alpha,aug_prob,tok_dropout,lr_mult",
        help="Comma-separated Online HPO arms to enable (default: buckets,kd_alpha,aug_prob,tok_dropout,lr_mult)",
    )
    # EXP-DIFF-01..03: Live differentiable hyperparameters (100% opt-in, default False)
    p.add_argument(
        "--learnable-task-weights",
        action="store_true",
        default=False,
        help="EXP-DIFF-01: Clamped Kendall homoscedastic aux task-loss weights (log_var in [-0.5, 1.5], step-0 identical)",
    )
    p.add_argument(
        "--learnable-coordkey-scale",
        action="store_true",
        default=False,
        help="EXP-DIFF-02: Per-layer learnable CoordKey spatial cross-attention scale (exp(log_scale) in [0.1, 4.0])",
    )
    p.add_argument(
        "--learnable-router-temp",
        action="store_true",
        default=False,
        help="EXP-DIFF-03: Learnable InkTokenRouterV2 temperature tau in [0.25, 4.0] and thresh_bias in [-0.5, 0.5]",
    )
    p.add_argument(
        "--learnable-router-blend",
        action="store_true",
        default=False,
        help="EXP-DIFF-04: Learnable InkTokenRouterV2 bounded sigmoid vrfm_band_alpha and ink_max_weight blend scalars (step-0 identical)",
    )
    p.add_argument(
        "--part-name-drop-prob",
        type=float,
        default=0.0,
        help="Probability of dropping part-name tokens during SFT training to prevent part-name hallucination (default: 0.0)",
    )
    # G6/G9 Loader flags & G11 GPU Model Visual Invariance (ALL strictly opt-in, default False / 0.0)
    p.add_argument(
        "--enable-g6-visual-aug",
        action="store_true",
        default=False,
        help="Opt-in G6 online visual augmentation in UniFullPageDataset (default: False)",
    )
    p.add_argument(
        "--enable-g9-loader-parity",
        action="store_true",
        default=False,
        help="Opt-in G9 loader anti-fingerprint parity augmentation in UniFullPageDataset (default: False)",
    )
    p.add_argument(
        "--load-paired-images",
        action="store_true",
        default=False,
        help="Opt-in paired_image loading in UniFullPageDataset (default: False)",
    )
    p.add_argument(
        "--g11-batch-fda-prob",
        type=float,
        default=0.0,
        help="Opt-in G11 GPU BatchFDA2d probability (default: 0.0 = off)",
    )
    p.add_argument(
        "--g11-local-band-mixstyle-prob",
        type=float,
        default=0.0,
        help="Opt-in G11 LocalBandMixStyle probability (default: 0.0 = off)",
    )
    p.add_argument(
        "--g11-style-norm-drop-prob",
        type=float,
        default=0.0,
        help="Opt-in G11 StochasticStyleNormDrop2d probability (default: 0.0 = off)",
    )
    p.add_argument(
        "--g11-online-polarity-prob",
        type=float,
        default=0.0,
        help="Opt-in G11 OnlinePolarityAug probability (capped at 0.02; 0%% in Stage 1 & final 10%% cooldown; default: 0.0 = off)",
    )
    p.add_argument(
        "--g11-enc-patch-drop-prob",
        type=float,
        default=0.0,
        help="Opt-in G11 EncPatchDrop routed encoder token drop probability (default: 0.0 = off)",
    )
    p.add_argument(
        "--g11-style-adv-weight",
        type=float,
        default=0.0,
        help="Opt-in G11 StyleAdversarialHead GRL cross-entropy loss weight with linear lambda warmup (default: 0.0 = off)",
    )
    p.add_argument(
        "--g11-dual-view-prob",
        type=float,
        default=0.0,
        help="Opt-in G11 online GPU geometry-preserving second-view KL + optional mem_final cosine consistency probability, strictly capped at 1 sample/step (default: 0.0 = off)",
    )
    p.add_argument(
        "--g11-visual-group-dro",
        action="store_true",
        default=False,
        help="Opt-in G11 capped Visual-Group-DRO (w_g in [0.5, 2.5]) EMA per-sample CE re-weighting over (engraver_style, capture, contrast, sp@1024) (default: False)",
    )
    p.add_argument(
        "--g11-directed-realhw-style-prob",
        type=float,
        default=0.0,
        help="Opt-in G11 directed real_hw -> multi-staff (>=3 staves) hw_sim staff-notched FDA + local-band style transfer probability using a 64-slot CPU ring buffer (default: 0.0 = off)",
    )
    # Iter37 opt-in heads, spatial bias, Joint-SFT HW JEPA SSL, and hwsim JIT flags (ALL default False / 0.0 / '')
    p.add_argument(
        "--use-upgear-head",
        action="store_true",
        default=False,
        help="Opt-in UpgearHead (sp_px, gear_logit, tilt_rad, music_conf) on UniOMRv2Net (default: False)",
    )
    p.add_argument(
        "--upgear-loss-weight",
        type=float,
        default=0.0,
        help="Weight for supervised UpgearHead oracle loss when targets exist (default: 0.0 = off)",
    )
    p.add_argument(
        "--use-system-ribbon-head",
        action="store_true",
        default=False,
        help="Opt-in SystemRibbonHead (16-slot 6-DOF system geometry) on UniOMRv2Net (default: False)",
    )
    p.add_argument(
        "--system-ribbon-loss-weight",
        type=float,
        default=0.0,
        help="Weight for supervised SystemRibbonHead oracle loss when targets exist (default: 0.0 = off)",
    )
    p.add_argument(
        "--query-spatial-bias",
        action="store_true",
        default=False,
        help="Opt-in QueryBoundedSpatialBias [-0.357, 0.0] on decoder cross-attention (default: False)",
    )
    p.add_argument(
        "--use-tag-insert-editor",
        action="store_true",
        default=False,
        help="Opt-in <=5M shared-vocab 1-pass TagInsertEditorHead on UniOMRv2Net (default: False)",
    )
    p.add_argument(
        "--tag-insert-loss-weight",
        type=float,
        default=0.0,
        help="Loss weight for TagInsertEditorHead 5-op edit CE + token CE (default: 0.0 = off)",
    )
    p.add_argument(
        "--jepa-unlabeled-manifest",
        type=str,
        default="",
        help="JSONL manifest of commercial-clean unlabeled real-HW pages for Joint-SFT HW JEPA SSL (default: '')",
    )
    p.add_argument(
        "--jepa-prob",
        type=float,
        default=0.0,
        help="Micro-batch probability (on micro > 0 full-page batches) of running Joint-SFT EMA-anchored HW JEPA SSL (default: 0.0 = off)",
    )
    p.add_argument(
        "--jepa-loss-weight",
        type=float,
        default=0.0,
        help="Multiplier for Joint-SFT HW JEPA SSL loss (0.0 uses effective 1.0 when --jepa-prob > 0; default: 0.0)",
    )
    p.add_argument(
        "--jepa-vis-anchor-weight",
        type=float,
        default=0.0,
        help="Visible foreground token L2 anchor weight against EMA teacher during HW JEPA SSL (default: 0.0)",
    )
    p.add_argument(
        "--jepa-vicreg-var-weight",
        type=float,
        default=0.0,
        help="VICReg variance hinge weight during HW JEPA SSL (default: 0.0)",
    )
    p.add_argument(
        "--jepa-vicreg-cov-weight",
        type=float,
        default=0.0,
        help="VICReg off-diagonal covariance weight during HW JEPA SSL (default: 0.0)",
    )
    p.add_argument(
        "--jepa-mask-min",
        type=float,
        default=0.0,
        help="Minimum anisotropic staff/measure mask ratio in JEPA SSL (0.0 uses 0.30 default; default: 0.0)",
    )
    p.add_argument(
        "--jepa-mask-max",
        type=float,
        default=0.0,
        help="Maximum anisotropic staff/measure mask ratio in JEPA SSL (0.0 uses 0.50 default; default: 0.0)",
    )
    p.add_argument(
        "--online-jit-hwsim-scorestroke-prob",
        type=float,
        default=0.0,
        help="Probability of hw-score-sim ScoreStroke Ink Synthesizer inside AsyncJitRenderPool (default: 0.0 = off)",
    )
    p.add_argument(
        "--online-jit-hwsim-scorestroke-blend",
        type=float,
        default=0.0,
        help="ScoreStroke blend factor inside AsyncJitRenderPool (0.0 uses 0.35 when scorestroke active; default: 0.0)",
    )
    p.add_argument(
        "--online-jit-hwsim-jazz-prob",
        type=float,
        default=0.0,
        help="Probability of jazz leadsheet style inside AsyncJitRenderPool hw_sim synthesis (default: 0.0 = off)",
    )
    p.add_argument(
        "--online-jit-hwsim-max-parts",
        type=int,
        default=52,
        help="Maximum instrument parts for hw-score-sim synthesis inside AsyncJitRenderPool (default: 52)",
    )
    # Meta-Guardrails v17 escape hatches & Gate 3 in-process canary configuration
    p.add_argument(
        "--unsafe-skip-prelaunch-gate",
        action="store_true",
        help="Escape hatch: skip Tier B startup prelaunch gate & InLoopCircuitBreaker (permanently logged in checkpoint metadata)",
    )
    p.add_argument(
        "--unsafe-skip-canary",
        action="store_true",
        help="Escape hatch: skip Gate 3 startup canary verification & in-process canary runs (permanently logged in checkpoint metadata)",
    )
    p.add_argument(
        "--allow-multi-head-bundle",
        action="store_true",
        help="Escape hatch: allow >=4k-step warm-start/resume runs enabling >1 new backbone-attached head (permanently logged in checkpoint metadata)",
    )
    p.add_argument(
        "--canary-manifest",
        type=str,
        default="tmp-train/mvd/internal_canary12.jsonl",
        help="Path to the 12-page internal-val OMR-only canary JSONL manifest (default: tmp-train/mvd/internal_canary12.jsonl)",
    )
    p.add_argument(
        "--canary-root",
        type=str,
        default=None,
        help="Root directory for resolving relative canary image paths (default: manifest parent directory)",
    )
    p.add_argument(
        "--canary-cache-dir",
        type=str,
        default="tmp-train/mvd/.canary_cache",
        help="Shared cache directory for step-0 canary baselines (default: tmp-train/mvd/.canary_cache)",
    )
    p.add_argument(
        "--canary-steps",
        type=str,
        default="500,1000,5000",
        help="Comma-separated training steps at which to run the in-process EMA canary (in addition to total_steps; default: 500,1000,5000)",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_train_v2(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""WiSE-FT / Model-Soup checkpoint averaging for UniOMR v2 checkpoints.

Averages common same-shape floating-point tensors across two or more checkpoints
with configurable weights, while preserving all ``--base``-exclusive keys and
shape-mismatched head weights (e.g. ``sys_y_head``, ``prose_layout_head``) and
non-floating-point buffers verbatim.

Example:
    python tmp-train/mvd/soup_checkpoints.py ^
        --ckpts D:\\tmp\\uniomr-144m-v3-run1\\uni_omr_v2_ema_step12000.pt ^
                D:\\tmp\\uniomr-144m-iter31\\uni_omr_v2_ema_step16000.pt ^
        --weights 0.5 0.5 ^
        --base D:\\tmp\\uniomr-144m-iter31\\uni_omr_v2_ema_step16000.pt ^
        --out D:\\tmp\\uniomr-144m-iter31\\soup_iter30_12k_iter31_16k_0p5.pt
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))


def _extract_model_state_dict(ckpt: Any) -> Tuple[Dict[str, torch.Tensor], str]:
    """Return ``(state_dict, key_name)`` from a raw or wrapped checkpoint dict."""
    if not isinstance(ckpt, dict):
        raise TypeError(f"Expected checkpoint dict, got {type(ckpt).__name__}")
    for key in ("model", "ema_model", "state_dict"):
        val = ckpt.get(key)
        if isinstance(val, dict) and val and all(isinstance(v, torch.Tensor) for v in val.values()):
            return val, key
    if ckpt and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        return ckpt, ""
    raise ValueError("Could not locate a tensor state_dict in checkpoint")


def soup_checkpoints(
    ckpt_paths: Sequence[str | Path],
    weights: Optional[Sequence[float]] = None,
    *,
    base_path: Optional[str | Path] = None,
    out_path: Optional[str | Path] = None,
    normalize_weights: bool = True,
) -> Dict[str, Any]:
    """Average common same-shape float tensors across checkpoints, preserving ``base`` heads verbatim.

    Returns a summary dict containing counts, preserved key names, and the output path.
    """
    paths = [Path(p) for p in ckpt_paths]
    if len(paths) < 2:
        raise ValueError(f"Need at least 2 checkpoints to soup, got {len(paths)}")

    if weights is None:
        w_list = [1.0 / float(len(paths))] * len(paths)
    else:
        w_list = [float(w) for w in weights]
        if len(w_list) != len(paths):
            raise ValueError(
                f"len(weights)={len(w_list)} does not match len(ckpts)={len(paths)}"
            )
    if any(w < 0.0 for w in w_list):
        raise ValueError(f"Weights must be non-negative, got {w_list}")
    w_sum = sum(w_list)
    if w_sum <= 0.0:
        raise ValueError(f"Sum of weights must be > 0, got {w_sum}")
    if normalize_weights:
        w_list = [w / w_sum for w in w_list]

    resolved_base = Path(base_path) if base_path is not None else paths[-1]
    base_ckpt = torch.load(str(resolved_base), map_location="cpu", weights_only=False)
    base_sd, base_sd_key = _extract_model_state_dict(base_ckpt)

    loaded_sds: List[Dict[str, torch.Tensor]] = []
    for p in paths:
        if p.resolve() == resolved_base.resolve():
            loaded_sds.append(base_sd)
        else:
            ck = torch.load(str(p), map_location="cpu", weights_only=False)
            sd, _ = _extract_model_state_dict(ck)
            loaded_sds.append(sd)

    souped_sd: Dict[str, torch.Tensor] = {}
    averaged_keys: List[str] = []
    preserved_exclusive_keys: List[str] = []
    preserved_shape_mismatch_keys: List[str] = []
    preserved_nonfloat_keys: List[str] = []

    for k, base_t in base_sd.items():
        if not base_t.is_floating_point():
            souped_sd[k] = base_t.clone()
            preserved_nonfloat_keys.append(k)
            continue

        missing = False
        shape_mismatch = False
        for sd in loaded_sds:
            if k not in sd:
                missing = True
                break
            if sd[k].shape != base_t.shape:
                shape_mismatch = True
                break

        if missing:
            souped_sd[k] = base_t.clone()
            preserved_exclusive_keys.append(k)
            continue
        if shape_mismatch:
            souped_sd[k] = base_t.clone()
            preserved_shape_mismatch_keys.append(k)
            continue

        acc = torch.zeros_like(base_t, dtype=torch.float64)
        for w, sd in zip(w_list, loaded_sds):
            acc.add_(sd[k].to(dtype=torch.float64), alpha=float(w))
        souped_sd[k] = acc.to(dtype=base_t.dtype)
        averaged_keys.append(k)

    preserved_all = preserved_exclusive_keys + preserved_shape_mismatch_keys + preserved_nonfloat_keys

    if base_sd_key:
        out_payload = dict(base_ckpt)
        out_payload[base_sd_key] = souped_sd
        out_payload["soup_meta"] = {
            "ckpts": [str(p) for p in paths],
            "weights": list(w_list),
            "base": str(resolved_base),
            "n_averaged_keys": len(averaged_keys),
            "n_preserved_keys": len(preserved_all),
            "n_preserved_exclusive": len(preserved_exclusive_keys),
            "n_preserved_shape_mismatch": len(preserved_shape_mismatch_keys),
            "n_preserved_nonfloat": len(preserved_nonfloat_keys),
        }
    else:
        out_payload = souped_sd

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_name(out_p.name + ".tmp")
        torch.save(out_payload, str(tmp_p))
        os.replace(tmp_p, out_p)

    return {
        "out_path": str(out_path) if out_path is not None else None,
        "base_path": str(resolved_base),
        "weights": list(w_list),
        "n_total_base_keys": len(base_sd),
        "n_averaged_keys": len(averaged_keys),
        "n_preserved_keys": len(preserved_all),
        "n_preserved_exclusive": len(preserved_exclusive_keys),
        "n_preserved_shape_mismatch": len(preserved_shape_mismatch_keys),
        "n_preserved_nonfloat": len(preserved_nonfloat_keys),
        "averaged_keys": averaged_keys,
        "preserved_exclusive_keys": preserved_exclusive_keys,
        "preserved_shape_mismatch_keys": preserved_shape_mismatch_keys,
        "preserved_nonfloat_keys": preserved_nonfloat_keys,
        "payload": out_payload,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="WiSE-FT / Model-Soup checkpoint averager for UniOMR v2")
    p.add_argument(
        "--ckpts",
        nargs="+",
        required=True,
        help="Two or more checkpoint paths to average",
    )
    p.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional per-checkpoint weights (normalized to sum to 1.0; default equal weights)",
    )
    p.add_argument(
        "--base",
        type=str,
        default=None,
        help="Base checkpoint whose metadata and exclusive/shape-mismatched heads are preserved verbatim (default: last --ckpts entry)",
    )
    p.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output checkpoint path (written atomically via .tmp -> os.replace)",
    )
    p.add_argument(
        "--verify-load",
        action="store_true",
        default=False,
        help="Verify loading the souped checkpoint via train_uni_v2.load_v2_checkpoint on CPU",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    res = soup_checkpoints(
        args.ckpts,
        args.weights,
        base_path=args.base,
        out_path=args.out,
    )
    print(
        f"[soup_checkpoints] wrote {res['out_path']} | "
        f"base={res['base_path']} | weights={res['weights']} | "
        f"total_base_keys={res['n_total_base_keys']} | "
        f"averaged_common_float={res['n_averaged_keys']} | "
        f"preserved_total={res['n_preserved_keys']} "
        f"(exclusive={res['n_preserved_exclusive']}, "
        f"shape_mismatch={res['n_preserved_shape_mismatch']}, "
        f"nonfloat={res['n_preserved_nonfloat']})",
        flush=True,
    )
    if args.verify_load:
        import train_uni_v2 as tv2  # noqa: E402
        import uni_omr_v2 as v2  # noqa: E402

        ck = torch.load(str(args.out), map_location="cpu", weights_only=False)
        raw_cfg = ck.get("cfg") or {}
        cfg_fields = set(v2.UniOMRv2Config.__dataclass_fields__.keys())
        cfg = v2.UniOMRv2Config(**{k: v for k, v in raw_cfg.items() if k in cfg_fields})
        model = v2.UniOMRv2Net(cfg)
        info = tv2.load_v2_checkpoint(model, args.out)
        print(
            f"[soup_checkpoints] verify load_v2_checkpoint OK | "
            f"loaded={info.get('loaded', 0)} | "
            f"missing={len(info.get('missing', info.get('missing_keys', [])))} | "
            f"unexpected={len(info.get('unexpected', info.get('unexpected_keys', [])))} | "
            f"skipped={len(info.get('skipped', []))}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

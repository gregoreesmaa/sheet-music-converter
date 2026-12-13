"""Hardware-safe CUDA AMP dtype selection for UniOMR training & inference.

CRITICAL (Kaggle / Turing T4 gotcha):
PyTorch 2.11+ on CUDA 13 reports ``torch.cuda.is_bf16_supported() == True`` on
Turing T4 (SM 7.5) via slow software emulation. Always gate BF16 strictly on
compute capability ``major >= 8`` (Ampere / Ada / Hopper / Blackwell) and fall
back to native ``torch.float16`` tensor cores on SM < 8 (T4, V100, P100).
"""

from __future__ import annotations

import contextlib
from typing import ContextManager, Optional, Union

import torch

DeviceLike = Optional[Union[torch.device, str, int]]


def _is_cuda_device(device: DeviceLike) -> bool:
    if device is None:
        return True
    if isinstance(device, int):
        return True
    if isinstance(device, torch.device):
        return device.type == "cuda"
    return str(device).strip().lower().startswith("cuda")


def resolve_cuda_amp_dtype(device: DeviceLike = None) -> Optional[torch.dtype]:
    """Return the safe native CUDA autocast dtype for ``device``, or ``None`` on CPU.

    - Returns ``None`` when ``device`` is non-CUDA (e.g. ``"cpu"``) or CUDA is
      unavailable.
    - Returns ``torch.bfloat16`` when ``get_device_capability(device)[0] >= 8``
      (Ampere SM 8.0+, Ada SM 8.9, Hopper SM 9.0, Blackwell SM 10.0+).
    - Returns ``torch.float16`` for pre-Ampere GPUs (e.g. Turing T4 SM 7.5,
      Volta V100 SM 7.0) without ever consulting ``torch.cuda.is_bf16_supported()``.
    """
    if not _is_cuda_device(device):
        return None
    if not torch.cuda.is_available():
        return None
    cap_arg = None if device is None else device
    major, _minor = torch.cuda.get_device_capability(cap_arg)
    return torch.bfloat16 if int(major) >= 8 else torch.float16


def cuda_autocast(
    device: DeviceLike = None,
    amp_dtype: Optional[torch.dtype] = None,
) -> ContextManager[object]:
    """Return ``torch.autocast('cuda', dtype=...)`` or ``nullcontext()`` for CPU."""
    dtype = amp_dtype if amp_dtype is not None else resolve_cuda_amp_dtype(device)
    if dtype is None or not _is_cuda_device(device):
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)

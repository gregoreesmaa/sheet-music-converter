"""Fast CPU unit tests for Turing T4 FP16 AMP resolution and NorthStar sharding."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Tuple

import pytest
import torch
from PIL import Image

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import amp_utils
import eval_uni_northstar_infer as nsi


@pytest.mark.parametrize(
    "capability,expected",
    [
        ((6, 0), torch.float16),  # Pascal P100
        ((7, 0), torch.float16),  # Volta V100
        ((7, 5), torch.float16),  # Turing T4 (Kaggle 2xT4)
        ((8, 0), torch.bfloat16),  # Ampere A100
        ((8, 6), torch.bfloat16),  # Ampere A10G / RTX 30xx
        ((8, 9), torch.bfloat16),  # Ada L4 / RTX 4080 SUPER
        ((9, 0), torch.bfloat16),  # Hopper H100
        ((10, 0), torch.bfloat16),  # Blackwell
    ],
)
def test_resolve_cuda_amp_dtype_by_compute_capability(
    monkeypatch: pytest.MonkeyPatch,
    capability: Tuple[int, int],
    expected: torch.dtype,
) -> None:
    def _forbid_is_bf16_supported(*_args: Any, **_kwargs: Any) -> bool:
        raise AssertionError("resolve_cuda_amp_dtype must NEVER consult torch.cuda.is_bf16_supported()")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: capability)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", _forbid_is_bf16_supported)

    assert amp_utils.resolve_cuda_amp_dtype(torch.device("cuda")) is expected
    assert amp_utils.resolve_cuda_amp_dtype("cuda:0") is expected
    assert amp_utils.resolve_cuda_amp_dtype(0) is expected
    assert amp_utils.resolve_cuda_amp_dtype(None) is expected


def test_resolve_cuda_amp_dtype_cpu_and_no_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (8, 9))
    assert amp_utils.resolve_cuda_amp_dtype("cpu") is None
    assert amp_utils.resolve_cuda_amp_dtype(torch.device("cpu")) is None

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert amp_utils.resolve_cuda_amp_dtype("cuda") is None
    assert amp_utils.resolve_cuda_amp_dtype(None) is None


@pytest.mark.parametrize("num_shards", [1, 2, 3, 4, 7])
def test_shard_pages_covers_261_pages_no_overlap_no_drops(num_shards: int) -> None:
    pages = [{"page_id": f"ns_v03_p{i:03d}"} for i in range(261)]
    shards = [nsi.shard_pages(pages, s, num_shards) for s in range(num_shards)]

    lengths = [len(sh) for sh in shards]
    assert sum(lengths) == 261
    assert max(lengths) - min(lengths) <= 1

    seen: List[str] = []
    seen_set = set()
    for sh in shards:
        for rec in sh:
            pid = rec["page_id"]
            assert pid not in seen_set, f"Duplicate page_id {pid} across shards"
            seen_set.add(pid)
            seen.append(pid)

    assert seen_set == {r["page_id"] for r in pages}
    assert len(seen) == 261


def test_shard_pages_balances_grouped_domains_for_2x_t4() -> None:
    # Simulate domain-grouped manifest (e.g. CDR, RWP, ALS, HWM, NC)
    pages = (
        [{"page_id": f"cdr_{i}", "domain": "CDR"} for i in range(60)]
        + [{"page_id": f"rwp_{i}", "domain": "RWP"} for i in range(60)]
        + [{"page_id": f"als_{i}", "domain": "ALS"} for i in range(57)]
        + [{"page_id": f"hwm_{i}", "domain": "HWM"} for i in range(60)]
        + [{"page_id": f"nc_{i}", "domain": "NC"} for i in range(24)]
    )
    assert len(pages) == 261
    s0 = nsi.shard_pages(pages, 0, 2)
    s1 = nsi.shard_pages(pages, 1, 2)
    assert len(s0) == 131
    assert len(s1) == 130
    for dom in ("CDR", "RWP", "ALS", "HWM", "NC"):
        c0 = sum(1 for r in s0 if r["domain"] == dom)
        c1 = sum(1 for r in s1 if r["domain"] == dom)
        assert abs(c0 - c1) <= 1


@pytest.mark.parametrize(
    "shard_idx,num_shards",
    [
        (0, 0),
        (0, -1),
        (-1, 2),
        (2, 2),
        (5, 2),
    ],
)
def test_shard_pages_rejects_invalid_args(shard_idx: int, num_shards: int) -> None:
    with pytest.raises(ValueError):
        nsi.shard_pages([{"page_id": "p0"}], shard_idx, num_shards)


def test_flags_json_path_single_vs_sharded(tmp_path: Path) -> None:
    assert nsi.flags_json_path(tmp_path, 0, 1) == tmp_path / "ns_infer_flags.json"
    p0 = nsi.flags_json_path(tmp_path, 0, 2)
    p1 = nsi.flags_json_path(tmp_path, 1, 2)
    assert p0 == tmp_path / "ns_infer_flags.shard0_of_2.json"
    assert p1 == tmp_path / "ns_infer_flags.shard1_of_2.json"
    assert p0 != p1


def test_build_args_shard_defaults_and_overrides() -> None:
    a0 = nsi.build_args(["--ckpt", "c.pt", "--manifest", "m.json", "--pred-dir", "out"])
    assert a0.shard_idx == 0
    assert a0.num_shards == 1

    a1 = nsi.build_args(
        ["--ckpt", "c.pt", "--manifest", "m.json", "--pred-dir", "out", "--shard-idx", "1", "--num-shards", "2"]
    )
    assert a1.shard_idx == 1
    assert a1.num_shards == 2


def test_decode_view_candidate_fp16_vs_bf16_autocast_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[Tuple[bool, Any]] = []
    active_autocast: List[Any] = []

    @contextlib.contextmanager
    def _fake_autocast(device_type: str, dtype: Any = None):
        active_autocast.append((device_type, dtype))
        try:
            yield
        finally:
            active_autocast.pop()

    def _fake_decode_single_view(**kwargs: Any):
        calls.append((bool(kwargs["use_bf16"]), list(active_autocast)))
        return torch.tensor([[1, 2]], dtype=torch.long), None, 0.01, -0.1

    monkeypatch.setattr(torch, "autocast", _fake_autocast)
    monkeypatch.setattr(nsi.E, "_decode_single_view", _fake_decode_single_view)
    monkeypatch.setattr(nsi.E, "decode_uni_compat", lambda *_a, **_k: [])
    monkeypatch.setattr(nsi.E, "truncate_duplicate_trailing_systems", lambda t: list(t))
    monkeypatch.setattr(nsi.E, "stitch_uni_tokens", lambda t, **_k: (list(t), {}))
    monkeypatch.setattr(
        nsi.uni_omr,
        "_pil_to_chw_tensor",
        lambda _im: SimpleNamespace(unsqueeze=lambda _d: SimpleNamespace(to=lambda _dev: torch.zeros(1, 3, 8, 8))),
    )

    pil_im = Image.new("RGB", (8, 8), (255, 255, 255))
    cfg = SimpleNamespace(vocab_size=256)
    dec_args = SimpleNamespace(raw_decode=False)

    # Simulated T4 (FP16): use_bf16=False, outer torch.autocast("cuda", torch.float16) active
    nsi._decode_view_candidate(
        view_name="orig",
        pil_im=pil_im,
        model=None,
        cfg=cfg,
        dec_args=dec_args,
        device=torch.device("cuda"),
        eos_id=2,
        all_rest_gate=False,
        compute_logprob=False,
        amp_dtype=torch.float16,
    )
    # Simulated Ampere/Ada (BF16): use_bf16=True, no redundant outer autocast
    nsi._decode_view_candidate(
        view_name="orig",
        pil_im=pil_im,
        model=None,
        cfg=cfg,
        dec_args=dec_args,
        device=torch.device("cuda"),
        eos_id=2,
        all_rest_gate=False,
        compute_logprob=False,
        amp_dtype=torch.bfloat16,
    )
    # CPU: use_bf16=False, no autocast
    nsi._decode_view_candidate(
        view_name="orig",
        pil_im=pil_im,
        model=None,
        cfg=cfg,
        dec_args=dec_args,
        device=torch.device("cpu"),
        eos_id=2,
        all_rest_gate=False,
        compute_logprob=False,
        amp_dtype=None,
    )

    assert calls == [
        (False, [("cuda", torch.float16)]),
        (True, []),
        (False, []),
    ]

#!/usr/bin/env python3
"""Compact CPU-only regression tests for the 5-reviewer SMC audit P0/P1 fixes."""
from __future__ import annotations

import pathlib
import sys
import zlib

import pytest
import torch

MVD_DIR = pathlib.Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import audit_hw_variance as ahv
import build_iter20_manifest as bim
import harvest_real_hw_pseudolabels as hrp
import uni_omr
import uni_omr_v2


def test_rope1d_cache_not_poisoned_by_inference_mode() -> None:
    rope = uni_omr_v2.AspectNormalizedRoPE1D(head_dim=16)
    rope.eval()
    with torch.inference_mode():
        cos_inf, sin_inf = rope(12, torch.device("cpu"), torch.float32)
        assert cos_inf.shape == (1, 1, 12, 16)
        assert sin_inf.shape == (1, 1, 12, 16)
    assert len(rope._pos_cache) == 0
    assert len(rope._cos_sin_cache) == 0

    # Subsequent autograd forward + backward must succeed and populate cache normally.
    rope.train()
    x = torch.randn(1, 1, 12, 16, requires_grad=True)
    cos, sin = rope(12, torch.device("cpu"), torch.float32)
    assert len(rope._pos_cache) == 1
    assert len(rope._cos_sin_cache) == 1
    loss = (x * cos + x * sin).sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_rope2d_grid_cache_not_poisoned_by_inference_mode() -> None:
    rope2d = uni_omr_v2.AspectNormalizedRoPE2D(head_dim=16)
    with torch.inference_mode():
        cos_ext, sin_ext = rope2d._get_grid_cos_sin(4, 6, torch.device("cpu"), torch.float32)
        assert cos_ext.shape[0] == 4 * 6 + 1
        assert sin_ext.shape[0] == 4 * 6 + 1
    assert len(rope2d._grid_cache) == 0

    cos_ext2, sin_ext2 = rope2d._get_grid_cos_sin(4, 6, torch.device("cpu"), torch.float32)
    assert len(rope2d._grid_cache) == 1
    x = torch.randn_like(cos_ext2, requires_grad=True)
    (x * cos_ext2 + x * sin_ext2).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_v1_router_grid_cache_not_poisoned_by_inference_mode() -> None:
    router = uni_omr.InkTokenRouter(d_model=16)
    router.eval()
    feat = torch.randn(1, 16, 4, 6)
    with torch.inference_mode():
        _ = router(feat)
    assert len(router._grid_cache) == 0

    router.train()
    feat_g = torch.randn(1, 16, 4, 6, requires_grad=True)
    out = router(feat_g)
    assert len(router._grid_cache) == 1
    out[0].sum().backward()
    assert feat_g.grad is not None and torch.isfinite(feat_g.grad).all()


def test_build_iter20_infer_license_rejects_unknown() -> None:
    lic = bim.infer_license({"source_id": "mystery_unverified_dump"})
    assert lic == "UNKNOWN"
    assert lic not in bim.ALLOWED_LICENSES


@pytest.mark.parametrize(
    "bad_token",
    ["suite31_hw", "northstar", "gate20", "btv1b", "deb_"],
)
def test_build_iter20_quarantine_blocklist_catches_eval_and_nc(bad_token: str) -> None:
    empty_bl = {"images": set(), "stems": set(), "page_ids": set(), "sha256s": set(), "source_paths": set(), "work_ids": set()}
    reason = bim.is_blocked_or_quarantined(
        {"image": f"/data/{bad_token}/page_01.png", "source_id": "misc"},
        empty_bl,
    )
    assert reason is not None and reason.startswith("quarantine:")


def test_build_iter20_crc32_seed_determinism() -> None:
    src = (MVD_DIR / "build_iter20_manifest.py").read_text(encoding="utf-8")
    assert "abs(hash(dom))" not in src
    assert 'zlib.crc32(dom.encode("utf-8"))' in src
    assert zlib.crc32(b"printed") % 10000 == zlib.crc32(b"printed") % 10000


def test_audit_hw_variance_v4_constants() -> None:
    assert ahv.HARM_RATE_MIN == 0.08
    assert "T5_ensemble" in ahv.CANONICAL_TIERS
    assert "T6_large_band_orch" in ahv.CANONICAL_TIERS
    assert "early_20c_1900_1959" in ahv.CANONICAL_ERAS
    assert "contemporary_1960_2026" in ahv.CANONICAL_ERAS


def test_harvest_pseudolabels_no_silent_pdm_and_forbidden_substrings() -> None:
    cand = hrp.parse_index_row({"image_path": "D:/tmp/foo.png", "archive": "misc"})
    assert cand is not None
    assert cand.license == "UNKNOWN"
    for tok in ("doremi", "btv1b", "cc-by-3.0"):
        assert tok in hrp._FORBIDDEN_SUBSTRINGS

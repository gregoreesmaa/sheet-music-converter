"""Unit tests for EXP-U02 Real-Substrate Transplanting Bank & Beer-Lambert blending."""
from __future__ import annotations

import pathlib
import sys

import cv2
import numpy as np
import pytest

MVD_DIR = pathlib.Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import build_real_substrate_bank as brsb  # type: ignore


def _make_synthetic_archival_page(h: int = 640, w: int = 480) -> np.ndarray:
    """Create a yellowed/textured archival page with dark stafflines & noteheads."""
    rng = np.random.default_rng(123)
    # Warm aged paper with subtle vertical lighting gradient & grain
    grad = np.linspace(215.0, 232.0, h, dtype=np.float32)[:, None]
    paper = np.stack([grad + 6.0, grad - 2.0, grad - 18.0], axis=2)
    paper = np.broadcast_to(paper, (h, w, 3)).copy()
    paper += rng.normal(0.0, 3.0, size=(h, w, 3)).astype(np.float32)
    img = np.clip(paper, 0, 255).astype(np.uint8)

    # Draw dark foreground stafflines and noteheads
    for sy in (140, 320, 500):
        for li in range(5):
            cv2.line(img, (40, sy + li * 12), (w - 40, sy + li * 12), (35, 30, 28), 2)
        for nx in range(80, w - 60, 48):
            cv2.ellipse(img, (nx, sy + 24), (7, 5), -20, 0, 360, (25, 22, 20), -1)
            cv2.line(img, (nx + 6, sy + 24), (nx + 6, sy - 10), (30, 26, 24), 2)
    return img


def test_extract_real_substrate_removes_foreground_ink_and_preserves_paper() -> None:
    page = _make_synthetic_archival_page()
    sub, meta = brsb.extract_real_substrate(page, max_dim=640)
    assert sub is not None
    assert meta["ok"] is True
    assert meta["residual_ink_frac"] <= 0.015
    assert meta["mean_paper_luma"] >= 180.0
    # Warm aged paper color tone preserved (R > G > B)
    assert float(sub[:, :, 0].mean()) > float(sub[:, :, 2].mean()) + 10.0


def test_extract_real_substrate_rejects_dark_non_paper() -> None:
    dark = np.full((400, 400, 3), 40, dtype=np.uint8)
    sub, meta = brsb.extract_real_substrate(dark)
    assert sub is None
    assert meta["ok"] is False
    assert meta["error"] == "dark_non_paper"


def test_beer_lambert_blending_crisp_contrast_zero_ghosting() -> None:
    page = _make_synthetic_archival_page()
    sub, _ = brsb.extract_real_substrate(page, max_dim=640)
    assert sub is not None

    # Clean white page with crisp synthetic ink
    clean = np.full((640, 480, 3), 255, dtype=np.uint8)
    for li in range(5):
        cv2.line(clean, (40, 200 + li * 14), (440, 200 + li * 14), (15, 15, 15), 2)
    cv2.circle(clean, (200, 228), 8, (10, 10, 10), -1)

    comp, stats = brsb.blend_ink_on_real_substrate(clean, sub, alpha=1.0, gamma=1.0, min_ink_snr=3.5)
    assert comp.shape == clean.shape
    assert comp.dtype == np.uint8
    assert stats["ink_snr"] >= 3.5
    assert stats["ghost_ink_frac"] <= 0.015
    # Verify synthetic ink region is visibly dark while paper region matches warm substrate
    assert float(comp[228, 200].mean()) < 60.0
    assert float(comp[50, 50].mean()) > 170.0


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("PDM 1.0", "PDM-1.0"),
        ("PDM-1.0", "PDM-1.0"),
        ("PDM 1.0 (ONB verified death<=1945)", "PDM-1.0"),
        ("CC0 1.0", "CC0-1.0"),
        ("CC0-1.0", "CC0-1.0"),
        ("CC-BY-4.0", None),
        ("CC-BY-NC-4.0", None),
        ("CC-BY-3.0", None),
        ("unknown", None),
        ("", None),
    ],
)
def test_license_allowlist_pdm_cc0_only(raw: str, expected: str | None) -> None:
    assert brsb._normalize_license_pdm_cc0(raw) == expected

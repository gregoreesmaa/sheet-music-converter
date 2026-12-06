"""CPU unit tests for EXP-V3-07 Asymmetric Zoomed-Anchor MVSC in train_grpo_rlvr.py."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest
import torch

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import train_grpo_rlvr as rlvr  # noqa: E402


def _make_sample_score_tensor(h: int = 160, w: int = 128) -> torch.Tensor:
    """Create a synthetic (3, H, W) white page with dark music ink in the central 50%."""
    img = torch.ones((3, h, w), dtype=torch.float32)
    y0, y1 = h // 4, (3 * h) // 4
    x0, x1 = w // 4, (3 * w) // 4
    # Draw 5 horizontal staff lines + vertical note stems in the interior region.
    for k in range(5):
        yy = y0 + 6 + k * 8
        img[:, yy : yy + 1, x0:x1] = 0.1
    for xx in range(x0 + 8, x1 - 4, 12):
        img[:, y0 + 4 : y1 - 4, xx : xx + 2] = 0.05
    return img


def _make_bar_tokens(notes: list[tuple[str, ...]]) -> list[str]:
    """Build a valid multi-bar bekern token stream that passes MVSC anti-collapse floors."""
    toks = ["clef-G-2", "key+0", "time-4-4"]
    for i, note_toks in enumerate(notes):
        toks.extend(note_toks)
        if (i + 1) % 4 == 0:
            toks.append("bar")
    if toks[-1] != "bar":
        toks.append("bar")
    return toks


def test_make_multiview_zoomed_anchor_shapes_determinism_and_bounds():
    """View 0 is a deterministic ink-cropped zoomed anchor (tier 2) while Views 1..G-1 stay global."""
    img_unlab = _make_sample_score_tensor(160, 128)
    img_lab = _make_sample_score_tensor(160, 128) * 0.9
    batch = torch.stack([img_unlab, img_lab], dim=0)  # (B=2, 3, 160, 128)

    views_a, tiers_a = rlvr.make_multiview_image_batch(
        batch,
        group_size=4,
        unlabeled_flags=[True, False],
        rng=random.Random(123),
        mvsc_zoomed_anchor=True,
        mvsc_zoom_scale=2.0,
        max_dim_zoom=2048,
    )
    views_b, tiers_b = rlvr.make_multiview_image_batch(
        batch,
        group_size=4,
        unlabeled_flags=[True, False],
        rng=random.Random(999),  # different seed; View 0 must still be deterministic!
        mvsc_zoomed_anchor=True,
        mvsc_zoom_scale=2.0,
        max_dim_zoom=2048,
    )

    assert views_a.shape == (8, 3, 160, 128)
    assert tiers_a == [2, 0, 1, 1]
    assert tiers_b == [2, 0, 1, 1]
    assert float(views_a.min()) >= 0.0 and float(views_a.max()) <= 1.0
    assert torch.isfinite(views_a).all()

    # View 0 (zoomed anchor) is 100% deterministic across RNG seeds.
    assert torch.allclose(views_a[0], views_b[0], atol=1e-6)

    # View 0 trimmed the blank white top/bottom margins, so its outer rows contain
    # significantly more ink (lower mean brightness) than the uncropped original.
    orig_border_mean = float(img_unlab[:, :20, :].mean())
    zoom_border_mean = float(views_a[0, :, :20, :].mean())
    assert zoom_border_mean < orig_border_mean - 0.01

    # Labeled row (b=1 -> indices 4..7) repeats img_lab identically.
    for g in range(4):
        assert torch.allclose(views_a[4 + g], img_lab, atol=1e-6)


def test_asymmetric_anchor_rewards_penalize_disagreeing_global_rollouts():
    """Global rollout matching high-res View 0 outscores rollouts sharing a global accidental error."""
    anchor_notes = [
        ("quarter", "C", "4", "sharp"), ("quarter", "D", "4"), ("quarter", "E", "4"), ("quarter", "F", "4", "sharp"),
        ("eighth", "G", "4", "sharp"), ("eighth", "A", "4"), ("quarter", "B", "4"), ("half", "C", "5", "sharp"),
        ("quarter", "D", "5", "sharp"), ("quarter", "E", "5"), ("quarter", "F", "5", "sharp"), ("quarter", "G", "5", "sharp"),
    ]
    # Shared global-page hallucination (all sharps dropped + 2 shifted pitches).
    wrong_global_notes = [
        ("quarter", "C", "4"), ("quarter", "D", "4"), ("quarter", "E", "4"), ("quarter", "F", "4"),
        ("eighth", "G", "4"), ("eighth", "A", "4"), ("quarter", "B", "4"), ("half", "C", "5"),
        ("quarter", "D", "5"), ("quarter", "F", "5"), ("quarter", "G", "5"), ("quarter", "A", "5"),
    ]

    v0_anchor = _make_bar_tokens(anchor_notes)
    v1_agree = _make_bar_tokens(anchor_notes)
    v2_wrong = _make_bar_tokens(wrong_global_notes)
    v3_wrong = _make_bar_tokens(wrong_global_notes)
    group = [v0_anchor, v1_agree, v2_wrong, v3_wrong]
    tiers = [2, 0, 1, 1]

    out_asym = rlvr.compute_mvsc_group_rewards(
        group,
        tiers,
        use_compile_gate=True,
        compile_fn=lambda _toks: True,
        mvsc_zoomed_anchor=True,
        mvsc_anchor_weight=2.5,
    )
    out_stronger = rlvr.compute_mvsc_group_rewards(
        group,
        tiers,
        use_compile_gate=True,
        compile_fn=lambda _toks: True,
        mvsc_zoomed_anchor=True,
        mvsc_anchor_weight=5.0,
    )

    assert out_asym["group_collapsed"] is False
    assert out_asym["anchor_active"] is True
    r = out_asym["rewards"]
    # View 1 (agrees with high-res anchor) MUST strictly beat Views 2 & 3 (global hallucinations),
    # even though Views 2 & 3 agree with each other!
    assert r[1] > r[2] + 0.03, f"Expected anchor-aligned rollout r[1]={r[1]:.4f} > r[2]={r[2]:.4f}"
    assert r[1] > r[3] + 0.03, f"Expected anchor-aligned rollout r[1]={r[1]:.4f} > r[3]={r[3]:.4f}"

    # Stronger anchor weight further widens the reward gap in favor of View 1.
    gap_25 = out_asym["rewards"][1] - out_asym["rewards"][2]
    gap_50 = out_stronger["rewards"][1] - out_stronger["rewards"][2]
    assert gap_50 > gap_25, f"Expected stronger anchor weight to widen gap ({gap_50:.4f} vs {gap_25:.4f})"


def test_broken_anchor_falls_back_to_symmetric_mvsc():
    """Uncompilable or collapsed View 0 safely disables asymmetric anchor boost."""
    good_notes = [
        ("quarter", "C", "4"), ("quarter", "D", "4"), ("quarter", "E", "4"), ("quarter", "F", "4"),
        ("eighth", "G", "4"), ("eighth", "A", "4"), ("quarter", "B", "4"), ("half", "C", "5"),
        ("quarter", "D", "5"), ("quarter", "E", "5"), ("quarter", "F", "5"), ("quarter", "G", "5"),
    ]
    alt_notes = [
        ("quarter", "C", "4"), ("quarter", "D", "4"), ("quarter", "E", "4"), ("quarter", "G", "4"),
        ("eighth", "A", "4"), ("eighth", "B", "4"), ("quarter", "C", "5"), ("half", "D", "5"),
        ("quarter", "E", "5"), ("quarter", "F", "5"), ("quarter", "G", "5"), ("quarter", "A", "5"),
    ]
    v0_bad = _make_bar_tokens(alt_notes) + ["<BAD_ANCHOR>"]
    group = [v0_bad, _make_bar_tokens(good_notes), _make_bar_tokens(good_notes), _make_bar_tokens(alt_notes)]
    tiers = [2, 0, 1, 1]

    # View 0 fails Rust compile gate -> must fall back cleanly to symmetric MVSC!
    compile_fn = lambda toks: "<BAD_ANCHOR>" not in toks
    out_zoom = rlvr.compute_mvsc_group_rewards(
        group,
        tiers,
        use_compile_gate=True,
        compile_fn=compile_fn,
        mvsc_zoomed_anchor=True,
        mvsc_anchor_weight=2.5,
    )
    out_sym = rlvr.compute_mvsc_group_rewards(
        group,
        tiers,
        use_compile_gate=True,
        compile_fn=compile_fn,
        mvsc_zoomed_anchor=False,
    )

    assert out_zoom["anchor_active"] is False
    assert out_zoom["rewards"] == pytest.approx(out_sym["rewards"], abs=1e-7)


def test_backward_compat_default_false_and_edge_images():
    """mvsc_zoomed_anchor=False is bit-identical to legacy EXP-L6-MVSC; blank/tiny images safe."""
    batch = _make_sample_score_tensor(96, 80).unsqueeze(0)
    v_default, t_default = rlvr.make_multiview_image_batch(
        batch, 4, [True], rng=random.Random(42)
    )
    v_explicit, t_explicit = rlvr.make_multiview_image_batch(
        batch, 4, [True], rng=random.Random(42), mvsc_zoomed_anchor=False
    )
    assert t_default == [0, 0, 1, 1]
    assert t_explicit == t_default
    assert torch.equal(v_default, v_explicit)

    # Blank white page and tiny tensor never crash or produce NaN.
    for edge in [torch.ones((3, 64, 64)), torch.zeros((3, 12, 12))]:
        z = rlvr._make_zoomed_anchor_view(edge, zoom_scale=2.0, max_dim_zoom=2048)
        assert z.shape == edge.shape
        assert torch.isfinite(z).all()

    cfg = rlvr.GRPOTrainerConfig()
    assert cfg.mvsc_zoomed_anchor is False
    assert cfg.mvsc_zoom_scale == pytest.approx(2.0)
    assert cfg.mvsc_anchor_weight == pytest.approx(2.5)

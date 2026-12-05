"""Fast CPU unit tests for EXP-RM-02 DiscriminativeMusicRM."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import torch

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import music_lm as mlm
import music_rm_disc as rm2


def _sample_ids() -> list[int]:
    toks = (
        "<part> <staff-def> clef-G-2 key+2 time-4-4 "
        "voice-1 quarter C 4 a1 quarter D 4 quarter E 4 quarter F 4 a1 bar "
        "voice-1 quarter G 4 quarter A 4 quarter B 4 quarter C 5 a1 bar "
        "voice-1 half D 5 half E 5 bar "
        "voice-1 whole F 5 a1 bar "
        "voice-1 quarter G 4 quarter F 4 a1 quarter E 4 quarter D 4 bar"
    ).split()
    return mlm.filter_pure_musical_ids(toks)


def test_all_6_corruptions_modify_sequence_and_emit_valid_bar_labels() -> None:
    ids = _sample_ids()
    rng = random.Random(7)
    for kind in rm2.CORRUPTION_KINDS:
        c_ids, bar_labels = rm2.corrupt_musical_ids(ids, kind, rng)
        assert len(c_ids) > 0, f"{kind} produced empty sequence"
        assert all(0 <= i <= 470 for i in c_ids)
        assert len(bar_labels) >= 1
        assert all(v in (0.0, 1.0) for v in bar_labels)
        assert any(v == 0.0 for v in bar_labels), f"{kind} did not mark any bar as corrupted"


def test_discriminative_rm_forward_backward_and_loss() -> None:
    small_bb = mlm.SymbolicMusicLM(mlm.MusicLMConfig(n_layers=2, d_model=64, n_heads=4, d_ff=128, max_len=128, dropout=0.0))
    model = rm2.DiscriminativeMusicRM(small_bb)
    ids = _sample_ids()
    rng = random.Random(11)
    c1, lab1 = rm2.corrupt_musical_ids(ids, "simplify_drop", rng)
    c2, lab2 = rm2.corrupt_musical_ids(ids, "local_diatonic_drift", rng)

    all_scores, all_bars = model.forward_batch([ids, ids, c1, c2], device=torch.device("cpu"), use_bf16=False)
    assert all_scores.shape == (4,)
    assert len(all_bars) == 4
    loss, stats = rm2.compute_pairwise_rm_loss(
        all_scores[:2], all_scores[2:], all_bars[:2], all_bars[2:], [lab1, lab2]
    )
    assert torch.isfinite(loss)
    loss.backward()
    # Verify gradients reach BOTH heads AND backbone
    assert model.global_head[0].weight.grad is not None
    assert model.bar_head[0].weight.grad is not None
    assert model.backbone.tok_emb.weight.grad is not None
    assert 0.0 <= stats["pair_acc"] <= 1.0


def test_disc_rm_reward_neg_control_and_struct_gate_safety() -> None:
    assert rm2.compute_disc_rm_reward(-10.0, is_neg_control=True) == 0.0
    assert rm2.compute_disc_rm_reward(-10.0, struct_gate_ok=False) == 0.0
    assert rm2.compute_disc_rm_reward(5.0, anchor_score=5.0) == 0.0
    assert -1.0 <= rm2.compute_disc_rm_reward(1.0, anchor_score=5.0) < 0.0
    assert -1.0 <= rm2.compute_disc_rm_reward(-2.0) <= 0.0

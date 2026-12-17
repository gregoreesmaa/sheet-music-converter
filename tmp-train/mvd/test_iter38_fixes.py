"""CPU unit tests for Iter38 dead-token masking fixes in train_uni_v2.py."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_full  # noqa: E402
import train_uni_v2 as tv2  # noqa: E402
import uni_omr_v2  # noqa: E402


def test_unlikelihood_loss_masks_dead_tokens_zero_grad_and_no_mass_leak() -> None:
    """Dead tokens (pad=261, <prev_state>=747, </prev_state>=748) get 0 grad and 0 softmax mass."""
    v_sz = bekern_full.FULL_VOCAB_SIZE
    pad_id = bekern_full.PAD_ID
    dead_ids = (
        pad_id,
        bekern_full.PREV_STATE_OPEN_ID,
        bekern_full.PREV_STATE_CLOSE_ID,
    )
    assert dead_ids == (261, 747, 748)

    staff_id = bekern_full.FULL_TOKEN_TO_ID["<staff>"]
    bar_rest_id = bekern_full.FULL_TOKEN_TO_ID["bar-rest"]
    c_pitch_id = bekern_full.FULL_TOKEN_TO_ID["C"]

    # Repeated 3-gram (10, 11, 12) -> 13 earlier, then target C (pitched note on multi-staff)
    tgt_in = torch.tensor([[staff_id, 10, 11, 12, 13, 10, 11, 12]], dtype=torch.long)
    tgt_out = torch.tensor([[10, 11, 12, 13, 10, 11, 12, c_pitch_id]], dtype=torch.long)

    # Case A: dead-token logits set to +10.0 (would steal >99% softmax mass if unmasked!)
    logits_hot_dead = torch.zeros((1, 8, v_sz), dtype=torch.float32)
    logits_hot_dead[0, 7, 13] = 2.5
    logits_hot_dead[0, 7, bar_rest_id] = 2.5
    for did in dead_ids:
        logits_hot_dead[:, :, did] = 10.0
    logits_hot_dead.requires_grad_(True)

    loss_hot = tv2._compute_unlikelihood_loss(
        logits_hot_dead,
        tgt_in,
        tgt_out,
        pad_id=pad_id,
        bar_rest_id=bar_rest_id,
        staff_id=staff_id,
        dead_token_ids=dead_ids,
    )
    # Input logits must NOT be mutated in-place
    for did in dead_ids:
        assert torch.all(logits_hot_dead[:, :, did].detach() == 10.0)

    loss_hot.backward()
    assert logits_hot_dead.grad is not None
    for did in dead_ids:
        assert torch.all(logits_hot_dead.grad[:, :, did] == 0.0), f"Non-zero grad on dead token {did}"

    # Active negative candidates must still receive positive gradient pushing logits down
    assert float(logits_hot_dead.grad[0, 7, 13].item()) > 0.0
    assert float(logits_hot_dead.grad[0, 7, bar_rest_id].item()) > 0.0

    # Case B: dead-token logits set to -1e9 -> must match Case A loss & active gradients exactly
    logits_cold_dead = torch.zeros((1, 8, v_sz), dtype=torch.float32)
    logits_cold_dead[0, 7, 13] = 2.5
    logits_cold_dead[0, 7, bar_rest_id] = 2.5
    for did in dead_ids:
        logits_cold_dead[:, :, did] = -1e9
    logits_cold_dead.requires_grad_(True)

    loss_cold = tv2._compute_unlikelihood_loss(
        logits_cold_dead,
        tgt_in,
        tgt_out,
        pad_id=pad_id,
        bar_rest_id=bar_rest_id,
        staff_id=staff_id,
        dead_token_ids=dead_ids,
    )
    loss_cold.backward()
    assert logits_cold_dead.grad is not None

    assert float(loss_hot.item()) == pytest.approx(float(loss_cold.item()), abs=1e-6)
    assert torch.allclose(logits_hot_dead.grad, logits_cold_dead.grad, atol=1e-6)

    # Default dead_token_ids=None on bekern_full vocab AND explicit dead_token_ids without pad_id
    # must still include pad_id + (747, 748).
    loss_default = tv2._compute_unlikelihood_loss(
        logits_hot_dead.detach(),
        tgt_in,
        tgt_out,
        pad_id=pad_id,
        bar_rest_id=bar_rest_id,
        staff_id=staff_id,
    )
    assert float(loss_default.item()) == pytest.approx(float(loss_cold.item()), abs=1e-6)

    loss_no_pad_arg = tv2._compute_unlikelihood_loss(
        logits_hot_dead.detach(),
        tgt_in,
        tgt_out,
        pad_id=pad_id,
        bar_rest_id=bar_rest_id,
        staff_id=staff_id,
        dead_token_ids=(bekern_full.PREV_STATE_OPEN_ID, bekern_full.PREV_STATE_CLOSE_ID),
    )
    assert float(loss_no_pad_arg.item()) == pytest.approx(float(loss_cold.item()), abs=1e-6)


class _StubEvalDataset:
    def __init__(self, items: List[Dict[str, Any]]) -> None:
        self._items = items
        self.pairs = [{"image": f"p{i}.png", "domain": "printed"} for i in range(len(items))]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self._items[idx]


class _StubEvalModel(nn.Module):
    def __init__(self, cfg: uni_omr_v2.UniOMRv2Config, fixed_logits: torch.Tensor) -> None:
        super().__init__()
        self.cfg = cfg
        self._fixed_logits = fixed_logits

    def forward(
        self,
        images: torch.Tensor,
        tgt_in: torch.Tensor,
        *,
        return_aux: bool = False,
        return_mtp: bool = False,
    ) -> Dict[str, torch.Tensor]:
        bsz, t_len = int(tgt_in.shape[0]), int(tgt_in.shape[1])
        return {"logits": self._fixed_logits[:bsz, :t_len, :]}


def test_eval_online_hpo_val_losses_masks_dead_and_unannotated_layer_logits() -> None:
    """_eval_online_hpo_val_losses must mask dead tokens & unannotated-layer logits before CE."""
    v_sz = bekern_full.FULL_VOCAB_SIZE
    pad_id = bekern_full.PAD_ID
    t2i = bekern_full.FULL_TOKEN_TO_ID
    cfg = uni_omr_v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=1,
        vocab_size=v_sz,
        pad_id=pad_id,
        bos_id=bekern_full.BOS_ID,
        eos_id=bekern_full.EOS_ID,
        sys_id=bekern_full.SYS_ID,
        bekern_full=True,
    )

    # Sequence with <prev_state>...</prev_state> prefix + <schema:v2a> (L1+L2 only, L3 masked) + music + pad
    seq_list = [
        bekern_full.BOS_ID,
        bekern_full.PREV_STATE_OPEN_ID,
        t2i["clef-G-2"],
        bekern_full.PREV_STATE_CLOSE_ID,
        t2i["<schema:v2a>"],
        t2i["C"],
        t2i["4"],
        t2i["quarter"],
        t2i["bar"],
        bekern_full.EOS_ID,
        pad_id,
    ]
    seq_t = torch.tensor(seq_list, dtype=torch.long)
    t_out_len = len(seq_list) - 1

    # Construct logits with +10.0 spikes on dead tokens (261, 747, 748) AND on L3 unannotated tokens.
    logits = torch.zeros((1, t_out_len, v_sz), dtype=torch.float32)
    tgt_out = seq_t[1:].unsqueeze(0)
    # Give true targets modest +1.5 logits
    for pos in range(t_out_len):
        tid = int(tgt_out[0, pos].item())
        if tid != pad_id:
            logits[0, pos, tid] = 1.5

    dead_ids = (pad_id, bekern_full.PREV_STATE_OPEN_ID, bekern_full.PREV_STATE_CLOSE_ID)
    for did in dead_ids:
        logits[:, :, did] = 10.0

    # Also spike an L3-only token (e.g. <txt> / LAYER3_TOKENS[0]) to +10.0 under schema:v2a (L1+L2)
    l3_tid = t2i[bekern_full.LAYER3_TOKENS[0]]
    logits[:, :, l3_tid] = 10.0

    ds = _StubEvalDataset(
        [
            {
                "image": torch.zeros((3, 64, 64), dtype=torch.float32),
                "seq": seq_t,
                "layer_mask": bekern_full.SCHEMA_LAYER_BITS["v2a"],
            }
        ]
    )
    model = _StubEvalModel(cfg, logits).train()

    overall, per_bucket, clean_vl, photo_vl = tv2._eval_online_hpo_val_losses(
        model,
        [(ds, 0, "printed")],  # type: ignore[list-item]
        device=torch.device("cpu"),
        use_bf16=False,
        return_photo_split=True,
    )
    assert model.training is True

    # Expected CE: only post-</prev_state> non-pad positions and only active vocab (no dead or L3 tokens)
    lm_t = torch.tensor([bekern_full.SCHEMA_LAYER_BITS["v2a"]], dtype=torch.long)
    valid_bt, l_sup = bekern_full.build_layer_ce_masks(tgt_out, lm_t, vocab_size=v_sz)
    close_idx = seq_list[1:].index(bekern_full.PREV_STATE_CLOSE_ID)
    post_ps = torch.arange(t_out_len).unsqueeze(0) > close_idx
    valid_bt = valid_bt & post_ps
    sup_bv = l_sup.clone()
    for did in dead_ids:
        sup_bv[:, did] = True
    exp_logits = logits.masked_fill(sup_bv.unsqueeze(1), -1e30)
    exp_tgt = torch.where(valid_bt, tgt_out, torch.full_like(tgt_out, pad_id))
    expected_ce = float(
        F.cross_entropy(exp_logits.reshape(-1, v_sz), exp_tgt.reshape(-1), ignore_index=pad_id).item()
    )

    # Without masking, +10.0 spikes on 4 tokens would inflate CE above ~9.8; masked CE is ~5.x
    unmasked_ce = float(
        F.cross_entropy(logits.reshape(-1, v_sz), tgt_out.reshape(-1), ignore_index=pad_id).item()
    )
    assert overall < unmasked_ce - 2.0
    assert overall == pytest.approx(expected_ce, abs=1e-6)
    assert per_bucket["printed"] == pytest.approx(expected_ce, abs=1e-6)
    assert clean_vl == pytest.approx(expected_ce, abs=1e-6)
    assert photo_vl is None

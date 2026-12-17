#!/usr/bin/env python3
"""CPU unit tests for TagInsertEditorHead, Levenshtein targets, compaction, and static ONNX export."""

from __future__ import annotations

import os
from pathlib import Path
import random
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from tag_insert_editor import (  # noqa: E402
    EDIT_OPS,
    OP_DEL,
    OP_INS_1,
    OP_INS_2,
    OP_KEEP,
    OP_SUB,
    TagInsertEditorHead,
    apply_tag_insert_edits,
    build_levenshtein_edit_targets,
    compute_tag_insert_loss,
    corrupt_hyp_for_tag_insert,
    export_tag_insert_editor_onnx,
)


def _oracle_logits_from_targets(
    targets: dict[str, torch.Tensor],
    vocab_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic oracle logits from build_levenshtein_edit_targets output."""
    cap = int(targets["op_targets"].shape[0])
    op_logits = np.full((cap, len(EDIT_OPS)), -20.0, dtype=np.float32)
    sub_logits = np.full((cap, vocab_size), -20.0, dtype=np.float32)
    ins1_logits = np.full((cap, vocab_size), -20.0, dtype=np.float32)
    ins2_logits = np.full((cap, vocab_size), -20.0, dtype=np.float32)

    for i in range(cap):
        op = int(targets["op_targets"][i].item())
        if op >= 0:
            op_logits[i, op] = 20.0
        else:
            op_logits[i, OP_KEEP] = 20.0
        s = int(targets["sub_targets"][i].item())
        i1 = int(targets["ins1_targets"][i].item())
        i2 = int(targets["ins2_targets"][i].item())
        if s >= 0:
            sub_logits[i, s] = 20.0
        if i1 >= 0:
            ins1_logits[i, i1] = 20.0
        if i2 >= 0:
            ins2_logits[i, i2] = 20.0
    return op_logits, sub_logits, ins1_logits, ins2_logits


def test_param_count_and_zero_init_identity() -> None:
    torch.manual_seed(7)
    head = TagInsertEditorHead(
        d_model=768,
        d_ed=256,
        n_heads=4,
        d_ff=768,
        n_layers=3,
        canvas_len=48,
    ).eval()

    n_params = sum(p.numel() for p in head.parameters())
    assert 4_000_000 <= n_params <= 5_000_000, f"Expected ~4.33M <= 5.0M params, got {n_params}"

    # Verify strict zero-init on all output heads.
    assert torch.count_nonzero(head.op_head.weight).item() == 0
    assert torch.allclose(
        head.op_head.bias,
        torch.tensor([4.0, -4.0, -4.0, -4.0, -4.0]),
    )
    assert torch.count_nonzero(head.sub_proj.weight).item() == 0
    assert torch.count_nonzero(head.ins1_proj.weight).item() == 0
    assert torch.count_nonzero(head.ins2_proj.weight).item() == 0

    vocab_size = 128
    tok_emb = nn.Embedding(vocab_size, 768)
    lm_head = nn.Linear(768, vocab_size, bias=False)

    tokens = [2, 11, 23, 37, 45, 59, 64, 71, 88, 95, 3]
    valid_len = len(tokens)
    padded = tokens + [0] * (48 - valid_len)
    hyp_t = torch.tensor([padded], dtype=torch.long)
    valid_mask = torch.zeros(1, 48, dtype=torch.bool)
    valid_mask[:, :valid_len] = True
    mem_final = torch.randn(1, 32, 768)

    with torch.no_grad():
        tok_embeds = tok_emb(hyp_t)
        hidden_out = head(tok_embeds, mem_final, valid_mask=valid_mask, lm_head=None)
        assert set(hidden_out.keys()) == {"op_logits", "sub_hidden", "ins1_hidden", "ins2_hidden"}
        assert torch.count_nonzero(hidden_out["sub_hidden"]).item() == 0
        assert torch.count_nonzero(hidden_out["ins1_hidden"]).item() == 0
        assert torch.count_nonzero(hidden_out["ins2_hidden"]).item() == 0

        out = head(tok_embeds, mem_final, valid_mask=valid_mask, lm_head=lm_head)
        assert set(out.keys()) == {"op_logits", "sub_logits", "ins1_logits", "ins2_logits"}
        assert out["op_logits"].shape == (1, 48, 5)
        assert out["sub_logits"].shape == (1, 48, vocab_size)

    edited, stats = apply_tag_insert_edits(
        padded,
        out["op_logits"][0],
        out["sub_logits"][0],
        out["ins1_logits"][0],
        out["ins2_logits"][0],
        valid_len=valid_len,
    )
    assert edited == tokens
    assert stats["edits_applied"] == 0
    assert stats["KEEP"] == valid_len


def test_levenshtein_roundtrip_exact_across_all_ops() -> None:
    vocab_size = 200
    pad_id = 0
    protected_ids = (2, 3)

    # 1. Deterministic multi-op scenario containing KEEP, DEL, SUB, INS_1, and INS_2.
    # gt:  [2, 10, 11, 12, 13, 14, 15, 16, 17, 18, 3]
    # hyp: [2, 10, 99, 12, 77, 13, 16, 17, 18, 3]
    #   - 2, 10: KEEP
    #   - 99 -> 11: SUB
    #   - 12: KEEP
    #   - 77: DEL
    #   - 13 -> [13, 14, 15]: INS_2
    #   - 16, 17, 18, 3: KEEP
    gt_exact = [2, 10, 11, 12, 13, 14, 15, 16, 17, 18, 3]
    hyp_exact = [2, 10, 99, 12, 77, 13, 16, 17, 18, 3]

    targets = build_levenshtein_edit_targets(
        hyp_exact,
        gt_exact,
        pad_id=pad_id,
        protected_ids=protected_ids,
        canvas_len=48,
    )
    op_list = targets["op_targets"][: len(hyp_exact)].tolist()
    assert OP_SUB in op_list
    assert OP_DEL in op_list
    assert OP_INS_2 in op_list

    # Also verify INS_1 explicitly.
    gt_ins1 = [2, 20, 21, 22, 3]
    hyp_ins1 = [2, 20, 22, 3]
    targets_ins1 = build_levenshtein_edit_targets(
        hyp_ins1, gt_ins1, pad_id=pad_id, protected_ids=protected_ids, canvas_len=48
    )
    assert OP_INS_1 in targets_ins1["op_targets"][: len(hyp_ins1)].tolist()

    for hyp, gt, tgt in ((hyp_exact, gt_exact, targets), (hyp_ins1, gt_ins1, targets_ins1)):
        op_l, sub_l, i1_l, i2_l = _oracle_logits_from_targets(tgt, vocab_size)
        rec, _ = apply_tag_insert_edits(
            hyp + [pad_id] * (48 - len(hyp)),
            op_l,
            sub_l,
            i1_l,
            i2_l,
            valid_len=len(hyp),
            protected_mask=tgt["protected_flags"],
        )
        assert rec == gt

    # 2. Randomized stress test across 25 corrupted sequences.
    rng = random.Random(2026)
    for _ in range(25):
        gt_rand = [2] + [rng.randint(10, vocab_size - 1) for _ in range(24)] + [3]
        hyp_rand = corrupt_hyp_for_tag_insert(
            gt_rand,
            vocab_size=vocab_size,
            protected_ids=protected_ids,
            rng=rng,
            corrupt_rate=0.22,
        )
        assert hyp_rand[0] == 2 and hyp_rand[-1] == 3
        tgt = build_levenshtein_edit_targets(
            hyp_rand,
            gt_rand,
            pad_id=pad_id,
            protected_ids=protected_ids,
            canvas_len=48,
        )
        op_l, sub_l, i1_l, i2_l = _oracle_logits_from_targets(tgt, vocab_size)
        rec, _ = apply_tag_insert_edits(
            hyp_rand + [pad_id] * (48 - len(hyp_rand)),
            op_l,
            sub_l,
            i1_l,
            i2_l,
            valid_len=len(hyp_rand),
            protected_mask=tgt["protected_flags"],
        )
        assert rec == gt_rand


def test_errata_spans_and_protected_ids_never_modified() -> None:
    vocab_size = 64
    tokens = [2, 10, 11, 12, 13, 14, 15, 16, 17, 3]
    errata_spans = [(3, 6)]  # indices 3, 4, 5 -> tokens [12, 13, 14]
    protected_ids = (2, 3)

    # 1. Corruptor must never touch protected_ids or errata_spans.
    rng = random.Random(99)
    for _ in range(10):
        corrupted = corrupt_hyp_for_tag_insert(
            tokens,
            vocab_size=vocab_size,
            protected_ids=protected_ids,
            errata_spans=errata_spans,
            rng=rng,
            corrupt_rate=0.95,
        )
        assert corrupted[3:6] == [12, 13, 14]
        assert corrupted[0] == 2
        assert 3 in corrupted

    # 2. Target builder must pin errata_spans and protected_ids to KEEP (0) and targets=-100.
    gt_altered = [9, 10, 22, 30, 31, 32, 15, 16, 17, 8]
    tgt = build_levenshtein_edit_targets(
        tokens,
        gt_altered,
        pad_id=0,
        protected_ids=protected_ids,
        errata_spans=errata_spans,
        canvas_len=48,
    )
    for idx in (0, 3, 4, 5, 9):
        assert int(tgt["protected_flags"][idx].item()) == 1
        assert int(tgt["op_targets"][idx].item()) == OP_KEEP
        assert int(tgt["sub_targets"][idx].item()) == -100
        assert int(tgt["ins1_targets"][idx].item()) == -100
        assert int(tgt["ins2_targets"][idx].item()) == -100

    # 3. Host compaction must ignore adversarial DEL/SUB/INS_2 logits inside errata_spans.
    adv_op_logits = np.full((48, 5), -20.0, dtype=np.float32)
    adv_op_logits[:, OP_KEEP] = 20.0
    # Adversarial predictions on errata_spans (3, 4, 5) and protected token 0:
    adv_op_logits[0, :] = [-20.0, 20.0, -20.0, -20.0, -20.0]  # DEL on protected_id
    adv_op_logits[3, :] = [-20.0, 20.0, -20.0, -20.0, -20.0]  # DEL inside errata
    adv_op_logits[4, :] = [-20.0, -20.0, 20.0, -20.0, -20.0]  # SUB inside errata
    adv_op_logits[5, :] = [-20.0, -20.0, -20.0, -20.0, 20.0]  # INS_2 inside errata
    # Low-confidence edit on index 1 (below min_op_prob=0.80 -> must revert to KEEP):
    adv_op_logits[1, :] = [0.5, 0.7, 0.0, 0.0, 0.0]  # softmax(0.7) < 0.80
    # High-confidence SUB on unprotected index 2:
    adv_op_logits[2, :] = [-20.0, -20.0, 20.0, -20.0, -20.0]

    sub_logits = np.zeros((48, vocab_size), dtype=np.float32)
    sub_logits[2, 55] = 20.0
    sub_logits[4, 56] = 20.0
    ins1_logits = np.zeros((48, vocab_size), dtype=np.float32)
    ins1_logits[5, 57] = 20.0
    ins2_logits = np.zeros((48, vocab_size), dtype=np.float32)
    ins2_logits[5, 58] = 20.0

    prot_mask = [i in (0, 9) for i in range(48)]
    edited, stats = apply_tag_insert_edits(
        tokens + [0] * (48 - len(tokens)),
        adv_op_logits,
        sub_logits,
        ins1_logits,
        ins2_logits,
        valid_len=len(tokens),
        protected_mask=prot_mask,
        errata_spans=errata_spans,
        min_op_prob=0.80,
    )
    assert edited == [2, 10, 55, 12, 13, 14, 15, 16, 17, 3]
    assert stats["edits_applied"] == 1
    assert stats["SUB"] == 1
    assert stats["protected_kept"] == 5  # indices 0, 3, 4, 5, 9
    assert stats["low_conf_kept"] == 1


def test_loss_finiteness_and_nonzero_gradients_all_params() -> None:
    torch.manual_seed(123)
    vocab_size = 96
    d_model = 64
    canvas_len = 48

    editor = TagInsertEditorHead(
        d_model=d_model,
        d_ed=32,
        n_heads=4,
        d_ff=96,
        n_layers=3,
        canvas_len=canvas_len,
    )
    tok_emb = nn.Embedding(vocab_size, d_model)
    lm_head = nn.Linear(d_model, vocab_size, bias=False)

    gt = [2, 10, 11, 12, 13, 14, 15, 16, 17, 3]
    hyp = [2, 10, 80, 12, 90, 13, 16, 17, 18, 3]  # includes SUB, DEL, INS_2, KEEP
    gt_2 = [2, 20, 21, 22, 3]
    hyp_2 = [2, 20, 22, 3]  # includes INS_1

    tgt1 = build_levenshtein_edit_targets(hyp, gt, protected_ids=(2, 3), canvas_len=canvas_len)
    tgt2 = build_levenshtein_edit_targets(hyp_2, gt_2, protected_ids=(2, 3), canvas_len=canvas_len)

    hyp_batch = torch.tensor(
        [hyp + [0] * (canvas_len - len(hyp)), hyp_2 + [0] * (canvas_len - len(hyp_2))],
        dtype=torch.long,
    )
    targets_batch = {
        k: torch.stack([tgt1[k], tgt2[k]], dim=0)
        for k in ("op_targets", "sub_targets", "ins1_targets", "ins2_targets", "protected_flags")
    }
    valid_mask = torch.zeros(2, canvas_len, dtype=torch.bool)
    valid_mask[0, : len(hyp)] = True
    valid_mask[1, : len(hyp_2)] = True
    mem_final = torch.randn(2, 20, d_model)
    mem_valid_mask = torch.ones(2, 20, dtype=torch.bool)
    mem_valid_mask[1, 12:] = False

    opt = torch.optim.SGD(editor.parameters(), lr=0.1)

    # Step 0: zero-init output heads must receive finite, non-zero gradients.
    opt.zero_grad()
    loss_dict_0 = compute_tag_insert_loss(
        editor,
        tok_emb,
        lm_head,
        mem_final,
        hyp_batch,
        targets_batch,
        valid_mask=valid_mask,
        mem_valid_mask=mem_valid_mask,
    )
    for k, val in loss_dict_0.items():
        assert torch.isfinite(val), f"Step 0 {k} is not finite: {val}"
    loss_dict_0["loss"].backward()
    for name in ("op_head.weight", "op_head.bias", "sub_proj.weight", "ins1_proj.weight", "ins2_proj.weight"):
        p = dict(editor.named_parameters())[name]
        assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0, name
    opt.step()

    # Step 1: after output heads become non-zero, EVERY parameter in TagInsertEditorHead must get non-zero grads.
    opt.zero_grad()
    loss_dict_1 = compute_tag_insert_loss(
        editor,
        tok_emb,
        lm_head,
        mem_final,
        hyp_batch,
        targets_batch,
        valid_mask=valid_mask,
        mem_valid_mask=mem_valid_mask,
    )
    for k, val in loss_dict_1.items():
        assert torch.isfinite(val), f"Step 1 {k} is not finite: {val}"
    loss_dict_1["loss"].backward()
    for name, p in editor.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
        assert float(p.grad.abs().sum().item()) > 0.0, f"Zero grad for {name}"


def test_compute_tag_insert_loss_detaches_backbone_and_normalizes_loss() -> None:
    torch.manual_seed(321)
    vocab_size = 96
    d_model = 64
    canvas_len = 48

    editor = TagInsertEditorHead(
        d_model=d_model,
        d_ed=32,
        n_heads=4,
        d_ff=96,
        n_layers=3,
        canvas_len=canvas_len,
    )
    # Perturb zero-init heads so all editor parameters receive non-zero grads on step 0.
    with torch.no_grad():
        editor.op_head.weight.normal_(0.0, 0.05)
        editor.sub_proj.weight.normal_(0.0, 0.05)
        editor.ins1_proj.weight.normal_(0.0, 0.05)
        editor.ins2_proj.weight.normal_(0.0, 0.05)

    tok_emb = nn.Embedding(vocab_size, d_model)
    lm_head = nn.Linear(d_model, vocab_size, bias=True)

    gt = [2, 10, 11, 12, 13, 14, 15, 16, 17, 3]
    hyp = [2, 10, 80, 12, 90, 13, 16, 17, 18, 3]  # SUB, DEL, INS_2, KEEP
    gt_2 = [2, 20, 21, 22, 3]
    hyp_2 = [2, 20, 22, 3]  # INS_1

    tgt1 = build_levenshtein_edit_targets(hyp, gt, protected_ids=(2, 3), canvas_len=canvas_len)
    tgt2 = build_levenshtein_edit_targets(hyp_2, gt_2, protected_ids=(2, 3), canvas_len=canvas_len)

    hyp_batch = torch.tensor(
        [hyp + [0] * (canvas_len - len(hyp)), hyp_2 + [0] * (canvas_len - len(hyp_2))],
        dtype=torch.long,
    )
    targets_batch = {
        k: torch.stack([tgt1[k], tgt2[k]], dim=0)
        for k in ("op_targets", "sub_targets", "ins1_targets", "ins2_targets", "protected_flags")
    }
    valid_mask = torch.zeros(2, canvas_len, dtype=torch.bool)
    valid_mask[0, : len(hyp)] = True
    valid_mask[1, : len(hyp_2)] = True
    enc_mem = torch.randn(2, 20, d_model, requires_grad=True)
    mem_valid_mask = torch.ones(2, 20, dtype=torch.bool)

    editor.zero_grad(set_to_none=True)
    tok_emb.zero_grad(set_to_none=True)
    lm_head.zero_grad(set_to_none=True)

    loss_dict = compute_tag_insert_loss(
        editor,
        tok_emb,
        lm_head,
        enc_mem,
        hyp_batch,
        targets_batch,
        valid_mask=valid_mask,
        mem_valid_mask=mem_valid_mask,
    )
    expected_total = loss_dict["op_loss"] + 0.25 * (
        loss_dict["sub_loss"] + loss_dict["ins1_loss"] + loss_dict["ins2_loss"]
    )
    assert torch.allclose(loss_dict["loss"], expected_total, atol=1e-6)

    loss_dict["loss"].backward()

    # Shared Vision Encoder memory, tok_emb, and lm_head MUST receive ZERO gradient.
    assert enc_mem.grad is None, f"Expected enc_mem.grad to be None, got norm={enc_mem.grad.abs().sum().item()}"
    assert tok_emb.weight.grad is None, (
        f"Expected tok_emb.weight.grad to be None, got norm={tok_emb.weight.grad.abs().sum().item()}"
    )
    assert lm_head.weight.grad is None, (
        f"Expected lm_head.weight.grad to be None, got norm={lm_head.weight.grad.abs().sum().item()}"
    )
    assert lm_head.bias is not None and lm_head.bias.grad is None, (
        f"Expected lm_head.bias.grad to be None, got norm={lm_head.bias.grad.abs().sum().item()}"
    )

    # TagInsertEditorHead parameters MUST receive finite non-zero gradients.
    for name, p in editor.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
        assert float(p.grad.abs().sum().item()) > 0.0, f"Zero grad for {name}"


@pytest.mark.parametrize("opset", [17, 19])
def test_static_onnx_export_hygiene_and_ort_parity(tmp_path: Path, opset: int) -> None:
    torch.manual_seed(404)
    vocab_size = 128
    d_model = 128
    canvas_len = 48
    k_mem = 64

    editor = TagInsertEditorHead(
        d_model=d_model,
        d_ed=64,
        n_heads=4,
        d_ff=192,
        n_layers=3,
        canvas_len=canvas_len,
    )
    # Perturb zero-init heads so all output branches produce non-trivial logits during parity check.
    with torch.no_grad():
        editor.op_head.weight.normal_(0.0, 0.05)
        editor.sub_proj.weight.normal_(0.0, 0.05)
        editor.ins1_proj.weight.normal_(0.0, 0.05)
        editor.ins2_proj.weight.normal_(0.0, 0.05)

    tok_emb = nn.Embedding(vocab_size, d_model)
    lm_head = nn.Linear(d_model, vocab_size, bias=False)

    out_path = tmp_path / f"tag_insert_editor_opset{opset}.onnx"
    info = export_tag_insert_editor_onnx(
        editor,
        tok_emb,
        lm_head,
        out_path,
        static_k_mem=k_mem,
        opset=opset,
        verify_parity=True,
        atol=1e-4,
    )

    assert out_path.is_file()
    assert info["forbidden_ops"] == []
    assert info["max_rank"] <= 4
    assert info["max_abs_diff"] is not None
    assert info["max_abs_diff"] < 1e-4

    # Verify strictly static shapes (no dynamic dims) on all graph inputs and outputs.
    proto = onnx.load(str(out_path))
    for vi in list(proto.graph.input) + list(proto.graph.output):
        tt = vi.type.tensor_type
        assert tt.HasField("shape")
        for dim in tt.shape.dim:
            assert not dim.dim_param
            assert dim.dim_value > 0
    for node in proto.graph.node:
        assert node.op_type not in {"TopK", "Loop", "NonZero"}

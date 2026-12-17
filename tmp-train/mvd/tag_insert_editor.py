"""1-Pass Vision-Grounded Bidirectional Tag-Insert Editor (<= 5M params).

Provides a lightweight non-autoregressive post-AR edit head
(``TagInsertEditorHead``) that operates over a static ``(B, 48)`` token
canvas, attends bidirectionally across the canvas and cross-attends to encoder
visual memory ``mem_final``, and predicts per-token edit operations
``KEEP / DEL / SUB / INS_1 / INS_2`` using the shared ``tok_emb`` and
``lm_head`` without duplicating any vocabulary embedding table.

Also provides:
  - ``build_levenshtein_edit_targets``: deterministic minimum-edit 5-op DP
    alignment with strict ``protected_ids`` & ``errata_spans`` pinning.
  - ``corrupt_hyp_for_tag_insert``: synthetic AR error generator strictly
    outside ``protected_ids`` and ``errata_spans``.
  - ``compute_tag_insert_loss``: weighted op CE + conditional token CE loss.
  - ``apply_tag_insert_edits``: pure-Python host compaction with confidence
    gating and protected/errata immutability guards.
  - ``TagInsertEditorONNX`` & ``export_tag_insert_editor_onnx``: static
    ``(1, 48)`` opset-17/19 ONNX export wrapper (rank <= 4, zero
    ``TopK``/``Loop``/``NonZero`` ops) with ORT parity verification.
"""

from __future__ import annotations

import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EDIT_OPS: Tuple[str, ...] = ("KEEP", "DEL", "SUB", "INS_1", "INS_2")
OP_KEEP: int = 0
OP_DEL: int = 1
OP_SUB: int = 2
OP_INS_1: int = 3
OP_INS_2: int = 4

_FORBIDDEN_ONNX_OPS = frozenset({"TopK", "Loop", "NonZero", "If", "Scan"})


class _RMSNorm(nn.Module):
    """ONNX-safe RMSNorm (explicit ops during ONNX trace, fused when available)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(dim)))
        self._normalized_shape: Tuple[int, ...] = (int(dim),)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm") and not torch.onnx.is_in_onnx_export():
            if x.dtype in (torch.bfloat16, torch.float16):
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    return F.rms_norm(x, self._normalized_shape, self.weight.to(x.dtype), self.eps)
            return F.rms_norm(x, self._normalized_shape, self.weight, self.eps)
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class _SwiGLU(nn.Module):
    """SwiGLU FFN block (rank <= 4 ONNX-safe)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(int(d_model), int(d_ff) * 2, bias=False)
        self.w_down = nn.Linear(int(d_ff), int(d_model), bias=False)
        self.drop = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


class _TagInsertEditorLayer(nn.Module):
    """Bidirectional Self-Attention + Visual Cross-Attention + SwiGLU FFN."""

    def __init__(
        self,
        d_ed: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_ed % n_heads != 0:
            raise ValueError(f"d_ed ({d_ed}) must be divisible by n_heads ({n_heads})")
        self.d_ed = int(d_ed)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_ed // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        # 1. Full bidirectional self-attention with QK-RMSNorm
        self.norm1 = _RMSNorm(self.d_ed)
        self.sa_qkv_proj = nn.Linear(self.d_ed, 3 * self.d_ed, bias=False)
        self.sa_q_norm = _RMSNorm(self.head_dim)
        self.sa_k_norm = _RMSNorm(self.head_dim)
        self.sa_o_proj = nn.Linear(self.d_ed, self.d_ed, bias=False)

        # 2. Visual cross-attention to projected encoder memory with QK-RMSNorm
        self.norm2 = _RMSNorm(self.d_ed)
        self.ca_q_proj = nn.Linear(self.d_ed, self.d_ed, bias=False)
        self.ca_kv_proj = nn.Linear(self.d_ed, 2 * self.d_ed, bias=False)
        self.ca_q_norm = _RMSNorm(self.head_dim)
        self.ca_k_norm = _RMSNorm(self.head_dim)
        self.ca_o_proj = nn.Linear(self.d_ed, self.d_ed, bias=False)

        # 3. SwiGLU FFN
        self.norm3 = _RMSNorm(self.d_ed)
        self.ffn = _SwiGLU(self.d_ed, d_ff, dropout=0.0)
        self.drop = nn.Dropout(float(dropout))

    def _attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # q: (B, H, L_q, D_h), k/v: (B, H, L_k, D_h), attn_bias: (B, 1, 1, L_k)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if attn_bias is not None:
            scores = scores + attn_bias.to(dtype=scores.dtype)
        probs = torch.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
        if self.training and self.drop.p > 0.0:
            probs = self.drop(probs)
        return torch.matmul(probs, v)

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor,
        *,
        sa_attn_bias: Optional[torch.Tensor] = None,
        ca_attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        mem_len = mem.shape[1]

        # 1. Bidirectional self-attention
        h1 = self.norm1(x)
        q, k, v = self.sa_qkv_proj(h1).chunk(3, dim=-1)
        q = self.sa_q_norm(q.view(bsz, seq_len, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.sa_k_norm(k.view(bsz, seq_len, self.n_heads, self.head_dim)).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        sa_out = self._attend(q, k, v, attn_bias=sa_attn_bias)
        sa_out = sa_out.transpose(1, 2).reshape(bsz, seq_len, self.d_ed)
        x = x + self.drop(self.sa_o_proj(sa_out))

        # 2. Visual cross-attention
        h2 = self.norm2(x)
        cq = self.ca_q_norm(
            self.ca_q_proj(h2).view(bsz, seq_len, self.n_heads, self.head_dim)
        ).transpose(1, 2)
        ck, cv = self.ca_kv_proj(mem).chunk(2, dim=-1)
        ck = self.ca_k_norm(ck.view(bsz, mem_len, self.n_heads, self.head_dim)).transpose(1, 2)
        cv = cv.view(bsz, mem_len, self.n_heads, self.head_dim).transpose(1, 2)
        ca_out = self._attend(cq, ck, cv, attn_bias=ca_attn_bias)
        ca_out = ca_out.transpose(1, 2).reshape(bsz, seq_len, self.d_ed)
        x = x + self.drop(self.ca_o_proj(ca_out))

        # 3. SwiGLU FFN
        x = x + self.drop(self.ffn(self.norm3(x)))
        return x


class TagInsertEditorHead(nn.Module):
    """<= 5M shared-vocab 1-Pass Vision-Grounded Bidirectional Tag-Insert Editor.

    Shares ``tok_emb`` and ``lm_head`` externally (zero vocab table duplication).
    Default ``(d_model=768, d_ed=256, n_heads=4, d_ff=768, n_layers=3, canvas_len=48)``
    uses ~4.34M parameters.

    Heads are zero-initialized so step-0 behavior is strictly ``KEEP``:
      - ``op_head``: weight=0, bias=[+4.0, -4.0, -4.0, -4.0, -4.0]
      - ``sub_proj``, ``ins1_proj``, ``ins2_proj``: weight=0
    """

    def __init__(
        self,
        d_model: int = 768,
        d_ed: int = 256,
        n_heads: int = 4,
        d_ff: int = 768,
        n_layers: int = 3,
        canvas_len: int = 48,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_ed = int(d_ed)
        self.n_heads = int(n_heads)
        self.d_ff = int(d_ff)
        self.n_layers = int(n_layers)
        self.canvas_len = int(canvas_len)

        if self.d_ed % self.n_heads != 0:
            raise ValueError(f"d_ed ({self.d_ed}) must be divisible by n_heads ({self.n_heads})")

        self.in_proj = nn.Linear(self.d_model, self.d_ed, bias=False)
        self.mem_proj = nn.Linear(self.d_model, self.d_ed, bias=False)
        self.pos_emb = nn.Parameter(torch.randn(1, self.canvas_len, self.d_ed) * 0.02)
        self.protected_emb = nn.Embedding(2, self.d_ed)

        self.layers = nn.ModuleList(
            [
                _TagInsertEditorLayer(
                    d_ed=self.d_ed,
                    n_heads=self.n_heads,
                    d_ff=self.d_ff,
                    dropout=dropout,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.out_norm = _RMSNorm(self.d_ed)

        # Zero-init output heads so step-0 predictions are purely KEEP.
        self.op_head = nn.Linear(self.d_ed, len(EDIT_OPS), bias=True)
        nn.init.zeros_(self.op_head.weight)
        with torch.no_grad():
            self.op_head.bias.copy_(
                torch.tensor([4.0, -4.0, -4.0, -4.0, -4.0], dtype=self.op_head.bias.dtype)
            )

        self.sub_proj = nn.Linear(self.d_ed, self.d_model, bias=False)
        self.ins1_proj = nn.Linear(self.d_ed, self.d_model, bias=False)
        self.ins2_proj = nn.Linear(self.d_ed, self.d_model, bias=False)
        nn.init.zeros_(self.sub_proj.weight)
        nn.init.zeros_(self.ins1_proj.weight)
        nn.init.zeros_(self.ins2_proj.weight)

    def forward(
        self,
        tok_embeds: torch.Tensor,
        mem_final: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        protected_flags: Optional[torch.Tensor] = None,
        mem_valid_mask: Optional[torch.Tensor] = None,
        lm_head: Optional[nn.Module] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz, seq_len, _ = tok_embeds.shape
        if not torch.onnx.is_in_onnx_export() and seq_len > self.canvas_len:
            raise ValueError(f"Input sequence length {seq_len} exceeds canvas_len {self.canvas_len}")

        pos = self.pos_emb if (torch.onnx.is_in_onnx_export() and seq_len == self.canvas_len) else self.pos_emb[:, :seq_len, :]
        x = self.in_proj(tok_embeds) + pos.to(
            dtype=tok_embeds.dtype, device=tok_embeds.device
        )

        if protected_flags is not None:
            prot_idx = protected_flags.to(device=tok_embeds.device, dtype=torch.long).clamp(0, 1)
            x = x + self.protected_emb(prot_idx).to(dtype=x.dtype)
        else:
            x = x + self.protected_emb.weight[0].to(dtype=x.dtype).view(1, 1, self.d_ed)

        mem = self.mem_proj(mem_final.to(dtype=x.dtype))
        mem_len = mem.shape[1]

        sa_attn_bias: Optional[torch.Tensor] = None
        if valid_mask is not None:
            vm = valid_mask.to(device=x.device, dtype=x.dtype)
            sa_attn_bias = (1.0 - vm).view(bsz, 1, 1, seq_len) * (-1e4)

        ca_attn_bias: Optional[torch.Tensor] = None
        if mem_valid_mask is not None:
            mvm = mem_valid_mask.to(device=x.device, dtype=x.dtype)
            ca_attn_bias = (1.0 - mvm).view(bsz, 1, 1, mem_len) * (-1e4)

        for layer in self.layers:
            x = layer(x, mem, sa_attn_bias=sa_attn_bias, ca_attn_bias=ca_attn_bias)

        h = self.out_norm(x)
        op_logits = self.op_head(h)
        sub_hidden = self.sub_proj(h)
        ins1_hidden = self.ins1_proj(h)
        ins2_hidden = self.ins2_proj(h)

        if lm_head is not None:
            return {
                "op_logits": op_logits,
                "sub_logits": lm_head(sub_hidden),
                "ins1_logits": lm_head(ins1_hidden),
                "ins2_logits": lm_head(ins2_hidden),
            }
        return {
            "op_logits": op_logits,
            "sub_hidden": sub_hidden,
            "ins1_hidden": ins1_hidden,
            "ins2_hidden": ins2_hidden,
        }


def _to_id_list(seq: Union[Sequence[int], torch.Tensor, np.ndarray]) -> List[int]:
    if isinstance(seq, torch.Tensor):
        return [int(v) for v in seq.detach().cpu().reshape(-1).tolist()]
    if isinstance(seq, np.ndarray):
        return [int(v) for v in seq.reshape(-1).tolist()]
    return [int(v) for v in seq]


def _strip_trailing_pad(ids: List[int], pad_id: int) -> List[int]:
    end = len(ids)
    while end > 0 and ids[end - 1] == pad_id:
        end -= 1
    return ids[:end]


def _build_protected_index_flags(
    length: int,
    tokens: Sequence[int],
    protected_ids: Sequence[int] = (),
    errata_spans: Optional[Sequence[Tuple[int, int]]] = None,
) -> List[bool]:
    prot_set = {int(t) for t in protected_ids}
    flags = [int(tokens[i]) in prot_set for i in range(length)]
    if errata_spans is not None:
        for span in errata_spans:
            start = max(0, int(span[0]))
            end = min(length, int(span[1]))
            for idx in range(start, end):
                flags[idx] = True
    return flags


def _dp_5op_align(
    hyp: List[int],
    gt: List[int],
    prot: List[bool],
) -> Optional[Tuple[List[int], List[int], List[int], List[int]]]:
    """Exact 5-op DP aligning ``hyp`` -> ``gt`` under ``KEEP/DEL/SUB/INS_1/INS_2``.

    Returns ``None`` if ``gt`` is unreachable under strict 1-pass 5-op grammar
    (e.g., >2 consecutive insertions or protected-slot mismatch).
    """
    m = len(hyp)
    n = len(gt)
    inf = 1e18
    dp = [[inf] * (n + 1) for _ in range(m + 1)]
    back: List[List[Optional[Tuple[int, int, int, int, int]]]] = [
        [None] * (n + 1) for _ in range(m + 1)
    ]
    dp[0][0] = 0.0

    for i in range(m):
        row_cur = dp[i]
        row_nxt = dp[i + 1]
        back_nxt = back[i + 1]
        h_tok = hyp[i]
        is_prot = prot[i]

        for j in range(n + 1):
            cost = row_cur[j]
            if cost >= inf * 0.5:
                continue

            # 1. KEEP (cost 0.0)
            if j < n and h_tok == gt[j]:
                cand = cost
                if cand < row_nxt[j + 1]:
                    row_nxt[j + 1] = cand
                    back_nxt[j + 1] = (j, OP_KEEP, -100, -100, -100)

            if is_prot:
                continue

            # 2. INS_1: emit [hyp[i], gt[j+1]] (cost 1.0)
            if j + 1 < n and h_tok == gt[j]:
                cand = cost + 1.0
                if cand < row_nxt[j + 2]:
                    row_nxt[j + 2] = cand
                    back_nxt[j + 2] = (j, OP_INS_1, -100, gt[j + 1], -100)

            # 3. INS_2: emit [hyp[i], gt[j+1], gt[j+2]] (cost 1.05 < 2.0)
            if j + 2 < n and h_tok == gt[j]:
                cand = cost + 1.05
                if cand < row_nxt[j + 3]:
                    row_nxt[j + 3] = cand
                    back_nxt[j + 3] = (j, OP_INS_2, -100, gt[j + 1], gt[j + 2])

            # 4. SUB: emit [gt[j]] (cost 1.0)
            if j < n:
                cand = cost + 1.0
                if cand < row_nxt[j + 1]:
                    row_nxt[j + 1] = cand
                    back_nxt[j + 1] = (j, OP_SUB, gt[j], -100, -100)

            # 5. DEL: emit [] (cost 1.0)
            cand_del = cost + 1.0
            if cand_del < row_nxt[j]:
                row_nxt[j] = cand_del
                back_nxt[j] = (j, OP_DEL, -100, -100, -100)

    if dp[m][n] >= inf * 0.5:
        return None

    ops = [OP_KEEP] * m
    subs = [-100] * m
    ins1s = [-100] * m
    ins2s = [-100] * m
    cur_j = n
    for i in range(m, 0, -1):
        entry = back[i][cur_j]
        if entry is None:
            return None
        prev_j, op, sub_v, ins1_v, ins2_v = entry
        ops[i - 1] = op
        subs[i - 1] = sub_v
        ins1s[i - 1] = ins1_v
        ins2s[i - 1] = ins2_v
        cur_j = prev_j
    return ops, subs, ins1s, ins2s


def _fallback_levenshtein_align(
    hyp: List[int],
    gt: List[int],
    prot: List[bool],
) -> Tuple[List[int], List[int], List[int], List[int]]:
    """Standard Levenshtein alignment fallback packed into 5-op per-slot targets."""
    m = len(hyp)
    n = len(gt)
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    back: List[List[Tuple[int, int, str]]] = [[(0, 0, "")] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        step_cost = 1e6 if prot[i - 1] else 1.0
        dp[i][0] = dp[i - 1][0] + step_cost
        back[i][0] = (i - 1, 0, "DEL")
    for j in range(1, n + 1):
        dp[0][j] = float(j)
        back[0][j] = (0, j - 1, "INS")

    for i in range(1, m + 1):
        is_prot = prot[i - 1]
        h_tok = hyp[i - 1]
        for j in range(1, n + 1):
            match_cost = 0.0 if h_tok == gt[j - 1] else (1e6 if is_prot else 1.0)
            match_op = "KEEP" if h_tok == gt[j - 1] else "SUB"
            best_cost = dp[i - 1][j - 1] + match_cost
            best_step = (i - 1, j - 1, match_op)

            del_cost = dp[i - 1][j] + (1e6 if is_prot else 1.0)
            if del_cost < best_cost:
                best_cost = del_cost
                best_step = (i - 1, j, "DEL")

            ins_cost = dp[i][j - 1] + 1.0
            if ins_cost < best_cost:
                best_cost = ins_cost
                best_step = (i, j - 1, "INS")

            dp[i][j] = best_cost
            back[i][j] = best_step

    events: List[Tuple[str, int, int]] = []
    i, j = m, n
    while i > 0 or j > 0:
        pi, pj, op = back[i][j]
        events.append((op, pi, pj))
        i, j = pi, pj
    events.reverse()

    ops = [OP_KEEP] * m
    subs = [-100] * m
    ins1s = [-100] * m
    ins2s = [-100] * m

    last_unprot_keep: Optional[int] = None
    pending_ins: List[int] = []

    def _flush_ins() -> None:
        nonlocal pending_ins
        if pending_ins and last_unprot_keep is not None:
            idx = last_unprot_keep
            if len(pending_ins) == 1:
                ops[idx] = OP_INS_1
                ins1s[idx] = pending_ins[0]
            else:
                ops[idx] = OP_INS_2
                ins1s[idx] = pending_ins[0]
                ins2s[idx] = pending_ins[1]
        pending_ins = []

    for op, pi, pj in events:
        if op == "INS":
            pending_ins.append(gt[pj])
            continue
        _flush_ins()
        if prot[pi]:
            ops[pi] = OP_KEEP
            last_unprot_keep = None
        elif op == "KEEP":
            ops[pi] = OP_KEEP
            last_unprot_keep = pi
        elif op == "SUB":
            ops[pi] = OP_SUB
            subs[pi] = gt[pj]
            last_unprot_keep = None
        elif op == "DEL":
            ops[pi] = OP_DEL
            last_unprot_keep = None
    _flush_ins()
    return ops, subs, ins1s, ins2s


def build_levenshtein_edit_targets(
    hyp_ids: Union[Sequence[int], torch.Tensor],
    gt_ids: Union[Sequence[int], torch.Tensor],
    *,
    pad_id: int = 0,
    protected_ids: Sequence[int] = (),
    errata_spans: Optional[Sequence[Tuple[int, int]]] = None,
    canvas_len: int = 48,
) -> Dict[str, torch.Tensor]:
    """Align ``hyp_ids`` to ``gt_ids`` via minimum-edit DP on a static ``canvas_len`` canvas.

    Strict Errata Guard:
      Any index in ``errata_spans`` (half-open ``(start, end)``) OR whose token ID
      is in ``protected_ids`` is pinned to ``protected_flags=1``, ``op_targets=KEEP (0)``,
      and ``sub_targets = ins1_targets = ins2_targets = -100``.
    """
    cap = int(canvas_len)
    hyp = _strip_trailing_pad(_to_id_list(hyp_ids), int(pad_id))[:cap]
    gt = _strip_trailing_pad(_to_id_list(gt_ids), int(pad_id))
    m = len(hyp)

    op_targets = torch.full((cap,), -100, dtype=torch.long)
    sub_targets = torch.full((cap,), -100, dtype=torch.long)
    ins1_targets = torch.full((cap,), -100, dtype=torch.long)
    ins2_targets = torch.full((cap,), -100, dtype=torch.long)
    protected_flags = torch.zeros((cap,), dtype=torch.long)

    if m == 0:
        return {
            "op_targets": op_targets,
            "sub_targets": sub_targets,
            "ins1_targets": ins1_targets,
            "ins2_targets": ins2_targets,
            "protected_flags": protected_flags,
        }

    prot = _build_protected_index_flags(
        m, hyp, protected_ids=protected_ids, errata_spans=errata_spans
    )

    aligned = _dp_5op_align(hyp, gt, prot)
    if aligned is None:
        ops, subs, ins1s, ins2s = _fallback_levenshtein_align(hyp, gt, prot)
    else:
        ops, subs, ins1s, ins2s = aligned

    for i in range(m):
        if prot[i]:
            protected_flags[i] = 1
            op_targets[i] = OP_KEEP
            sub_targets[i] = -100
            ins1_targets[i] = -100
            ins2_targets[i] = -100
        else:
            protected_flags[i] = 0
            op_targets[i] = int(ops[i])
            sub_targets[i] = int(subs[i])
            ins1_targets[i] = int(ins1s[i])
            ins2_targets[i] = int(ins2s[i])

    return {
        "op_targets": op_targets,
        "sub_targets": sub_targets,
        "ins1_targets": ins1_targets,
        "ins2_targets": ins2_targets,
        "protected_flags": protected_flags,
    }


def corrupt_hyp_for_tag_insert(
    gt_ids: Union[Sequence[int], torch.Tensor],
    *,
    vocab_size: int,
    protected_ids: Sequence[int] = (),
    errata_spans: Optional[Sequence[Tuple[int, int]]] = None,
    rng: Optional[random.Random] = None,
    corrupt_rate: float = 0.12,
) -> List[int]:
    """Synthesize realistic AR DEL/SUB/INS errors strictly outside ``protected_ids`` and ``errata_spans``."""
    gen = rng if rng is not None else random.Random()
    gt = _to_id_list(gt_ids)
    n = len(gt)
    if n == 0 or vocab_size <= 1 or corrupt_rate <= 0.0:
        return list(gt)

    prot_set = {int(t) for t in protected_ids}
    errata_indices: set[int] = set()
    max_errata_end = -1
    if errata_spans is not None:
        for span in errata_spans:
            s = max(0, int(span[0]))
            e = min(n, int(span[1]))
            if e > s:
                max_errata_end = max(max_errata_end, e)
                errata_indices.update(range(s, e))

    candidate_pool = [t for t in range(1, int(vocab_size)) if t not in prot_set]
    if not candidate_pool:
        candidate_pool = [t for t in range(int(vocab_size)) if t not in prot_set]
    if not candidate_pool:
        return list(gt)

    def _sample_other(avoid: int) -> int:
        if len(candidate_pool) == 1:
            return candidate_pool[0]
        for _ in range(8):
            pick = gen.choice(candidate_pool)
            if pick != avoid:
                return pick
        for pick in candidate_pool:
            if pick != avoid:
                return pick
        return candidate_pool[0]

    out: List[int] = []
    last_anchor_ready = False
    consec_del = 0

    for i, tok in enumerate(gt):
        is_prot = (i in errata_indices) or (tok in prot_set)
        if is_prot:
            out.append(tok)
            last_anchor_ready = False
            consec_del = 0
            continue

        if gen.random() >= float(corrupt_rate):
            out.append(tok)
            last_anchor_ready = True
            consec_del = 0
            continue

        # Preserve index alignment of any downstream errata span by avoiding
        # length-changing edits (DEL/INS) before max_errata_end.
        # DEL is only allowed when preceded by an uncorrupted, unprotected KEEP
        # anchor (up to 2 consecutive deletions per anchor for 1-pass INS_1/INS_2).
        allow_len_change = i >= max_errata_end
        can_del = allow_len_change and last_anchor_ready and (consec_del < 2)

        choices = ["SUB"]
        if allow_len_change:
            choices.append("INS")
        if can_del:
            choices.append("DEL")

        kind = gen.choice(choices)
        if kind == "DEL":
            consec_del += 1
        elif kind == "SUB":
            out.append(_sample_other(tok))
            last_anchor_ready = False
            consec_del = 0
        else:  # INS (extra hallucinated token in hyp -> editor must DEL it)
            out.append(tok)
            out.append(_sample_other(tok))
            last_anchor_ready = False
            consec_del = 0

    return out


def compute_tag_insert_loss(
    editor_head: TagInsertEditorHead,
    tok_emb: nn.Embedding,
    lm_head: nn.Module,
    mem_final: torch.Tensor,
    hyp_48: torch.Tensor,
    targets_dict: Dict[str, torch.Tensor],
    *,
    valid_mask: Optional[torch.Tensor] = None,
    mem_valid_mask: Optional[torch.Tensor] = None,
    op_class_weights: Sequence[float] = (0.25, 1.5, 1.5, 1.5, 1.5),
) -> Dict[str, torch.Tensor]:
    """Compute weighted edit-operation CE + conditional SUB/INS_1/INS_2 token CE."""
    hyp_ids = hyp_48.long()
    if hyp_ids.ndim == 1:
        hyp_ids = hyp_ids.unsqueeze(0)

    def _batch2d(t: torch.Tensor) -> torch.Tensor:
        t = t.to(device=hyp_ids.device, dtype=torch.long)
        return t.unsqueeze(0) if t.ndim == 1 else t

    op_targets = _batch2d(targets_dict["op_targets"])
    sub_targets = _batch2d(targets_dict["sub_targets"])
    ins1_targets = _batch2d(targets_dict["ins1_targets"])
    ins2_targets = _batch2d(targets_dict["ins2_targets"])
    protected_flags = _batch2d(targets_dict["protected_flags"])

    if valid_mask is None:
        valid_mask_eff = op_targets != -100
    else:
        valid_mask_eff = valid_mask.to(device=hyp_ids.device, dtype=torch.bool)
        if valid_mask_eff.ndim == 1:
            valid_mask_eff = valid_mask_eff.unsqueeze(0)
        op_targets = torch.where(valid_mask_eff, op_targets, torch.full_like(op_targets, -100))

    # Strictly detach shared encoder memory, token embeddings, and lm_head weights
    # so TagInsertEditorHead never backpropagates into the shared backbone or vocab tables.
    tok_embeds = tok_emb(hyp_ids).detach()
    preds = editor_head(
        tok_embeds,
        mem_final.detach(),
        valid_mask=valid_mask_eff,
        protected_flags=protected_flags,
        mem_valid_mask=mem_valid_mask,
        lm_head=None,
    )

    op_logits = preds["op_logits"]
    if hasattr(lm_head, "weight") and isinstance(lm_head.weight, torch.Tensor):
        lm_w = lm_head.weight.detach()
        lm_b_raw = getattr(lm_head, "bias", None)
        lm_b = lm_b_raw.detach() if isinstance(lm_b_raw, torch.Tensor) else None
        sub_logits = F.linear(preds["sub_hidden"], lm_w, lm_b)
        ins1_logits = F.linear(preds["ins1_hidden"], lm_w, lm_b)
        ins2_logits = F.linear(preds["ins2_hidden"], lm_w, lm_b)
    else:
        sub_logits = lm_head(preds["sub_hidden"])
        ins1_logits = lm_head(preds["ins1_hidden"])
        ins2_logits = lm_head(preds["ins2_hidden"])
    vocab_size = int(sub_logits.shape[-1])

    weight_t = torch.tensor(
        list(op_class_weights), device=op_logits.device, dtype=torch.float32
    )
    flat_op_tgt = op_targets.reshape(-1)
    if (flat_op_tgt != -100).any():
        op_loss = F.cross_entropy(
            op_logits.float().reshape(-1, len(EDIT_OPS)),
            flat_op_tgt,
            weight=weight_t,
            ignore_index=-100,
        )
    else:
        op_loss = op_logits.sum() * 0.0

    def _masked_tok_ce(logits: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        flat_tgt = tgt.reshape(-1)
        mask = flat_tgt != -100
        if bool(mask.any()):
            return F.cross_entropy(logits.float().reshape(-1, vocab_size)[mask], flat_tgt[mask])
        return logits.sum() * 0.0

    sub_loss = _masked_tok_ce(sub_logits, sub_targets)
    ins1_loss = _masked_tok_ce(ins1_logits, ins1_targets)
    ins2_loss = _masked_tok_ce(ins2_logits, ins2_targets)

    total_loss = op_loss + 0.25 * (sub_loss + ins1_loss + ins2_loss)
    return {
        "loss": total_loss,
        "op_loss": op_loss,
        "sub_loss": sub_loss,
        "ins1_loss": ins1_loss,
        "ins2_loss": ins2_loss,
    }


def _to_2d_numpy(arr: Union[torch.Tensor, np.ndarray, Sequence[Any]]) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        out = arr.detach().cpu().numpy()
    elif isinstance(arr, np.ndarray):
        out = arr
    else:
        out = np.asarray(arr)
    if out.ndim == 3 and out.shape[0] == 1:
        out = out[0]
    return out


def _softmax_probs_1d(logits: np.ndarray) -> Tuple[int, float]:
    shifted = logits.astype(np.float64) - float(np.max(logits))
    exps = np.exp(shifted)
    probs = exps / float(np.sum(exps))
    best_idx = int(np.argmax(probs))
    return best_idx, float(probs[best_idx])


def apply_tag_insert_edits(
    tokens: Union[Sequence[int], torch.Tensor, np.ndarray],
    op_logits: Union[Sequence[Sequence[float]], torch.Tensor, np.ndarray],
    sub_logits: Union[Sequence[Sequence[float]], torch.Tensor, np.ndarray],
    ins1_logits: Union[Sequence[Sequence[float]], torch.Tensor, np.ndarray],
    ins2_logits: Union[Sequence[Sequence[float]], torch.Tensor, np.ndarray],
    *,
    valid_len: int,
    protected_mask: Optional[Union[Sequence[Union[bool, int]], torch.Tensor, np.ndarray]] = None,
    errata_spans: Optional[Sequence[Tuple[int, int]]] = None,
    min_op_prob: float = 0.80,
) -> Tuple[List[int], Dict[str, int]]:
    """Apply predicted KEEP/DEL/SUB/INS_1/INS_2 edits on host CPU in pure Python/NumPy.

    Edits are applied strictly when ``max_prob >= min_op_prob`` AND the index is
    neither marked in ``protected_mask`` nor inside ``errata_spans``.
    """
    tok_list = _to_id_list(tokens)
    n_valid = max(0, min(int(valid_len), len(tok_list)))

    op_arr = _to_2d_numpy(op_logits)
    sub_arr = _to_2d_numpy(sub_logits)
    ins1_arr = _to_2d_numpy(ins1_logits)
    ins2_arr = _to_2d_numpy(ins2_logits)

    prot_flags = [False] * n_valid
    if protected_mask is not None:
        pm_list = _to_id_list(protected_mask)
        for i in range(min(n_valid, len(pm_list))):
            if pm_list[i] != 0:
                prot_flags[i] = True
    if errata_spans is not None:
        for span in errata_spans:
            s = max(0, int(span[0]))
            e = min(n_valid, int(span[1]))
            for i in range(s, e):
                prot_flags[i] = True

    stats: Dict[str, int] = {
        "KEEP": 0,
        "DEL": 0,
        "SUB": 0,
        "INS_1": 0,
        "INS_2": 0,
        "edits_applied": 0,
        "protected_kept": 0,
        "low_conf_kept": 0,
    }
    out: List[int] = []
    thr = float(min_op_prob)

    for i in range(n_valid):
        tok = tok_list[i]
        if prot_flags[i]:
            out.append(tok)
            stats["KEEP"] += 1
            stats["protected_kept"] += 1
            continue

        pred_op, max_prob = _softmax_probs_1d(op_arr[i])
        if pred_op != OP_KEEP and max_prob < thr:
            out.append(tok)
            stats["KEEP"] += 1
            stats["low_conf_kept"] += 1
            continue

        if pred_op == OP_KEEP:
            out.append(tok)
            stats["KEEP"] += 1
        elif pred_op == OP_DEL:
            stats["DEL"] += 1
            stats["edits_applied"] += 1
        elif pred_op == OP_SUB:
            out.append(int(np.argmax(sub_arr[i])))
            stats["SUB"] += 1
            stats["edits_applied"] += 1
        elif pred_op == OP_INS_1:
            out.append(tok)
            out.append(int(np.argmax(ins1_arr[i])))
            stats["INS_1"] += 1
            stats["edits_applied"] += 1
        elif pred_op == OP_INS_2:
            out.append(tok)
            out.append(int(np.argmax(ins1_arr[i])))
            out.append(int(np.argmax(ins2_arr[i])))
            stats["INS_2"] += 1
            stats["edits_applied"] += 1
        else:
            out.append(tok)
            stats["KEEP"] += 1

    return out, stats


class TagInsertEditorONNX(nn.Module):
    """Static ``(1, canvas_len)`` ONNX wrapper for ``TagInsertEditorHead`` (rank <= 4)."""

    def __init__(
        self,
        editor_head: TagInsertEditorHead,
        tok_emb: nn.Embedding,
        lm_head: nn.Module,
    ) -> None:
        super().__init__()
        self.editor_head = editor_head
        self.tok_emb = tok_emb
        self.lm_head = lm_head

    def forward(
        self,
        hyp_ids: torch.Tensor,
        mem_final: torch.Tensor,
        valid_mask: torch.Tensor,
        protected_flags: torch.Tensor,
        mem_valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tok_embeds = self.tok_emb(hyp_ids)
        out = self.editor_head(
            tok_embeds,
            mem_final,
            valid_mask=valid_mask,
            protected_flags=protected_flags,
            mem_valid_mask=mem_valid_mask,
            lm_head=self.lm_head,
        )
        return (
            out["op_logits"],
            out["sub_logits"],
            out["ins1_logits"],
            out["ins2_logits"],
        )


def _inspect_onnx_hygiene(onnx_path: Path) -> Tuple[List[str], int]:
    """Verify ONNX graph contains zero forbidden ops and all ValueInfo ranks <= 4."""
    import onnx

    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)

    forbidden_found: List[str] = []
    for node in proto.graph.node:
        if node.op_type in _FORBIDDEN_ONNX_OPS:
            forbidden_found.append(node.op_type)

    max_rank = 0
    for vi in (
        list(proto.graph.input)
        + list(proto.graph.output)
        + list(proto.graph.value_info)
    ):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            max_rank = max(max_rank, len(vi.type.tensor_type.shape.dim))

    return forbidden_found, max_rank


def verify_tag_insert_editor_onnx_parity(
    onnx_path: Union[str, Path],
    wrapper: TagInsertEditorONNX,
    *,
    static_k_mem: int = 256,
    atol: float = 1e-4,
    seed: int = 42,
) -> float:
    """Verify static ``(1, canvas_len)`` ONNX Runtime CPU parity against PyTorch."""
    import onnxruntime as ort

    canvas_len = int(wrapper.editor_head.canvas_len)
    d_model = int(wrapper.editor_head.d_model)
    vocab_size = int(wrapper.tok_emb.num_embeddings)

    gen = torch.Generator().manual_seed(int(seed))
    hyp_ids = torch.randint(0, vocab_size, (1, canvas_len), generator=gen, dtype=torch.long)
    mem_final = torch.randn(1, int(static_k_mem), d_model, generator=gen, dtype=torch.float32)
    valid_mask = torch.zeros(1, canvas_len, dtype=torch.float32)
    valid_mask[:, : max(1, canvas_len - 8)] = 1.0
    protected_flags = torch.zeros(1, canvas_len, dtype=torch.long)
    protected_flags[:, 0] = 1
    protected_flags[:, 5:8] = 1
    mem_valid_mask = torch.zeros(1, int(static_k_mem), dtype=torch.float32)
    mem_valid_mask[:, : max(1, int(static_k_mem) // 2)] = 1.0

    was_training = wrapper.training
    wrapper.eval()
    try:
        with torch.no_grad():
            pt_outs = wrapper(hyp_ids, mem_final, valid_mask, protected_flags, mem_valid_mask)
    finally:
        wrapper.train(was_training)

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    ort_outs = sess.run(
        None,
        {
            "hyp_ids": hyp_ids.numpy(),
            "mem_final": mem_final.numpy(),
            "valid_mask": valid_mask.numpy(),
            "protected_flags": protected_flags.numpy(),
            "mem_valid_mask": mem_valid_mask.numpy(),
        },
    )

    max_diff = 0.0
    for pt_t, ort_arr in zip(pt_outs, ort_outs):
        diff = float(np.max(np.abs(pt_t.detach().cpu().numpy() - ort_arr)))
        if diff > max_diff:
            max_diff = diff

    if max_diff >= float(atol):
        raise AssertionError(
            f"ONNX parity failed: max_abs_diff={max_diff:.6e} >= atol={atol:.6e}"
        )
    return max_diff


def export_tag_insert_editor_onnx(
    editor_head: TagInsertEditorHead,
    tok_emb: nn.Embedding,
    lm_head: nn.Module,
    out_path: Union[str, Path],
    *,
    static_k_mem: int = 256,
    opset: int = 17,
    verify_parity: bool = True,
    atol: float = 1e-4,
) -> Dict[str, Any]:
    """Export static ``(1, canvas_len)`` ``TagInsertEditorHead`` to ONNX and verify hygiene/parity."""
    target_path = Path(out_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    canvas_len = int(editor_head.canvas_len)
    d_model = int(editor_head.d_model)
    k_mem = int(static_k_mem)

    wrapper = TagInsertEditorONNX(editor_head=editor_head, tok_emb=tok_emb, lm_head=lm_head)
    prev_states = (editor_head.training, tok_emb.training, lm_head.training)
    wrapper.eval()

    dummy_hyp = torch.zeros(1, canvas_len, dtype=torch.long)
    dummy_mem = torch.zeros(1, k_mem, d_model, dtype=torch.float32)
    dummy_valid = torch.ones(1, canvas_len, dtype=torch.float32)
    dummy_prot = torch.zeros(1, canvas_len, dtype=torch.long)
    dummy_mem_valid = torch.ones(1, k_mem, dtype=torch.float32)

    input_names = ["hyp_ids", "mem_final", "valid_mask", "protected_flags", "mem_valid_mask"]
    output_names = ["op_logits", "sub_logits", "ins1_logits", "ins2_logits"]

    try:
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (dummy_hyp, dummy_mem, dummy_valid, dummy_prot, dummy_mem_valid),
                str(target_path),
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=None,
                opset_version=int(opset),
                do_constant_folding=True,
                dynamo=False,
            )

        forbidden_ops, max_rank = _inspect_onnx_hygiene(target_path)
        if forbidden_ops:
            raise AssertionError(f"Forbidden ONNX ops detected: {forbidden_ops}")
        if max_rank > 4:
            raise AssertionError(f"ONNX graph tensor rank {max_rank} exceeds 4")

        max_abs_diff: Optional[float] = None
        if verify_parity:
            max_abs_diff = verify_tag_insert_editor_onnx_parity(
                target_path, wrapper, static_k_mem=k_mem, atol=atol
            )
    finally:
        editor_head.train(prev_states[0])
        tok_emb.train(prev_states[1])
        lm_head.train(prev_states[2])

    return {
        "out_path": str(target_path),
        "opset": int(opset),
        "canvas_len": canvas_len,
        "static_k_mem": k_mem,
        "input_names": input_names,
        "output_names": output_names,
        "forbidden_ops": forbidden_ops,
        "max_rank": max_rank,
        "max_abs_diff": max_abs_diff,
    }


__all__ = [
    "EDIT_OPS",
    "OP_KEEP",
    "OP_DEL",
    "OP_SUB",
    "OP_INS_1",
    "OP_INS_2",
    "TagInsertEditorHead",
    "TagInsertEditorONNX",
    "build_levenshtein_edit_targets",
    "corrupt_hyp_for_tag_insert",
    "compute_tag_insert_loss",
    "apply_tag_insert_edits",
    "verify_tag_insert_editor_onnx_parity",
    "export_tag_insert_editor_onnx",
]

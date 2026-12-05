"""EXP-RM-02: Bidirectional Discriminative / Contrastive OMR-Error Reward Model (`DiscriminativeMusicRM`).

Warm-starts from EXP-RM-01 (`SymbolicMusicLM`, 14.3M params) and replaces generative NLL
(which suffered from LM simplicity bias on real HWM candidates) with a discriminative
pairwise Bradley-Terry + per-bar OMR-error reward head trained on 6 realistic OMR corruptions
including explicit simplification/dropped-voice/rest-padding anti-bias pairs.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import bekern_full as bf
import music_lm as mlm

_STEPS = ["C", "D", "E", "F", "G", "A", "B"]
_OCTAVES = {"0", "1", "2", "3", "4", "5", "6", "7", "8"}
_CLEFS = ["clef-G-2", "clef-F-4", "clef-C-3", "clef-C-4"]
_ACCIDS = ["a-1", "a1"]
_SHARP_ORDER = ["F", "C", "G", "D", "A", "E", "B"]
_FLAT_ORDER = ["B", "E", "A", "D", "G", "C", "F"]

CORRUPTION_KINDS: Tuple[str, ...] = (
    "simplify_drop",
    "wrong_accidental",
    "wrong_clef_omr",
    "wrong_key_omr",
    "local_diatonic_drift",
    "bar_loop_or_trunc",
)


def _split_bars_tokens(tokens: Sequence[str]) -> List[List[str]]:
    bars: List[List[str]] = []
    cur: List[str] = []
    for t in tokens:
        cur.append(t)
        if t == "bar" or (t.startswith("bar-") and t != "bar-rest"):
            bars.append(cur)
            cur = []
    if cur:
        bars.append(cur)
    return bars


def _shift_step_oct(step: str, oct_s: str, delta: int) -> Tuple[str, str]:
    idx = _STEPS.index(step) + delta
    oct_i = int(oct_s)
    while idx < 0:
        idx += 7
        oct_i = max(0, oct_i - 1)
    while idx >= 7:
        idx -= 7
        oct_i = min(8, oct_i + 1)
    return _STEPS[idx], str(oct_i)


def corrupt_musical_ids(
    ids: Sequence[int],
    kind: str,
    rng: random.Random,
) -> Tuple[List[int], List[float]]:
    """Apply one of 6 realistic OMR corruptions to pure-musical IDs.

    Returns ``(corrupt_ids, per_bar_clean_labels)`` where ``1.0`` = clean bar, ``0.0`` = corrupted bar.
    """
    toks = [bf.FULL_ID_TO_TOKEN[i] for i in ids if i in bf.FULL_ID_TO_TOKEN]
    bars = _split_bars_tokens(toks)
    if not bars:
        return list(ids), [0.0]

    new_bars: List[List[str]] = []
    bar_labels: List[float] = []

    if kind == "simplify_drop":
        # Destroy LM simplicity bias: drop 35-65% of notes/chords or replace 25-45% of bars with bar-rest
        mode = rng.choice(["drop_notes", "rest_pad", "drop_accidentals_and_chords"])
        for b_idx, bar in enumerate(bars):
            if mode == "rest_pad" and b_idx > 0 and rng.random() < 0.40:
                end_bar = bar[-1] if (bar and (bar[-1] == "bar" or bar[-1].startswith("bar-"))) else "bar"
                new_bars.append(["voice-1", "bar-rest", end_bar])
                bar_labels.append(0.0)
            elif mode == "drop_notes":
                out_b: List[str] = []
                dropped_any = False
                i = 0
                while i < len(bar):
                    t = bar[i]
                    if t in _STEPS and (i + 1) < len(bar) and bar[i + 1] in _OCTAVES and rng.random() < 0.45:
                        dropped_any = True
                        i += 2
                        if i < len(bar) and bar[i] in _ACCIDS:
                            i += 1
                        continue
                    out_b.append(t)
                    i += 1
                new_bars.append(out_b)
                bar_labels.append(0.0 if dropped_any else 1.0)
            else:
                # Flatten chromatic accidentals & chord notes (classic diatonic simplification hack)
                out_b = []
                dropped_any = False
                for t in bar:
                    if t in {"a-2", "a-1", "a1", "a2", "chord", "<chord>"} and rng.random() < 0.75:
                        dropped_any = True
                        continue
                    out_b.append(t)
                new_bars.append(out_b)
                bar_labels.append(0.0 if dropped_any else 1.0)

    elif kind == "wrong_accidental":
        for bar in bars:
            out_b = []
            changed = False
            i = 0
            while i < len(bar):
                t = bar[i]
                if t in _ACCIDS and rng.random() < 0.40:
                    changed = True
                    i += 1
                    continue
                out_b.append(t)
                if t in _STEPS and (i + 1) < len(bar) and bar[i + 1] in _OCTAVES:
                    out_b.append(bar[i + 1])
                    i += 2
                    if i < len(bar) and bar[i] not in _ACCIDS and rng.random() < 0.18:
                        out_b.append(rng.choice(_ACCIDS))
                        changed = True
                    continue
                i += 1
            new_bars.append(out_b)
            bar_labels.append(0.0 if changed else 1.0)

    elif kind == "wrong_clef_omr":
        delta = rng.choice([-2, 2])
        clef_swapped = False
        for bar in bars:
            out_b = list(bar)
            if not clef_swapped:
                for i, t in enumerate(out_b):
                    if t.startswith("clef-"):
                        out_b[i] = rng.choice([c for c in _CLEFS if c != t])
                        clef_swapped = True
                        break
            cur_staff = 1
            i = 0
            shifted_any = False
            while i < len(out_b):
                t = out_b[i]
                if t == "<staff>":
                    cur_staff += 1
                elif cur_staff == 1 and t in _STEPS and (i + 1) < len(out_b) and out_b[i + 1] in _OCTAVES:
                    ns, no = _shift_step_oct(t, out_b[i + 1], delta)
                    out_b[i], out_b[i + 1] = ns, no
                    shifted_any = True
                    i += 2
                    continue
                i += 1
            new_bars.append(out_b)
            bar_labels.append(0.0 if (shifted_any or clef_swapped) else 1.0)

    elif kind == "wrong_key_omr":
        new_k = rng.choice([-3, -2, 2, 3])
        key_swapped = False
        affected = set(_SHARP_ORDER[: abs(new_k)] if new_k > 0 else _FLAT_ORDER[: abs(new_k)])
        add_acc = "a1" if new_k > 0 else "a-1"
        for bar in bars:
            out_b = []
            changed = False
            i = 0
            while i < len(bar):
                t = bar[i]
                if not key_swapped and t.startswith("key"):
                    try:
                        old_k = int(t[3:])
                    except ValueError:
                        old_k = 0
                    nk = max(-5, min(5, old_k + new_k))
                    if nk == old_k:
                        nk = 2 if old_k <= 0 else -2
                    affected = set(_SHARP_ORDER[: abs(nk)] if nk > 0 else _FLAT_ORDER[: abs(nk)])
                    add_acc = "a1" if nk > 0 else "a-1"
                    out_b.append(f"key{'+' if nk >= 0 else ''}{nk}")
                    key_swapped = True
                    changed = True
                    i += 1
                    continue
                if t in _STEPS and (i + 1) < len(bar) and bar[i + 1] in _OCTAVES:
                    out_b.append(t)
                    out_b.append(bar[i + 1])
                    i += 2
                    if i < len(bar) and bar[i] in _ACCIDS:
                        if t in affected:
                            changed = True
                            i += 1
                        else:
                            out_b.append(bar[i])
                            i += 1
                    elif t in affected:
                        out_b.append(add_acc)
                        changed = True
                    continue
                out_b.append(t)
                i += 1
            new_bars.append(out_b)
            bar_labels.append(0.0 if changed else 1.0)

    elif kind == "local_diatonic_drift":
        n_b = len(bars)
        span = min(n_b, rng.randint(1, 3))
        start_b = rng.randint(0, max(0, n_b - span))
        target_set = set(range(start_b, start_b + span))
        shift = rng.choice([-1, 1])
        for b_idx, bar in enumerate(bars):
            if b_idx not in target_set:
                new_bars.append(list(bar))
                bar_labels.append(1.0)
                continue
            out_b = list(bar)
            cur_v = "voice-1"
            shifted_any = False
            i = 0
            while i < len(out_b):
                t = out_b[i]
                if t.startswith("voice-"):
                    cur_v = t
                elif cur_v == "voice-1" and t in _STEPS and (i + 1) < len(out_b) and out_b[i + 1] in _OCTAVES:
                    ns, no = _shift_step_oct(t, out_b[i + 1], shift)
                    out_b[i], out_b[i + 1] = ns, no
                    shifted_any = True
                    i += 2
                    continue
                i += 1
            new_bars.append(out_b)
            bar_labels.append(0.0 if shifted_any else 1.0)

    elif kind == "bar_loop_or_trunc":
        if len(bars) >= 4 and rng.random() < 0.50:
            # Premature truncation: drop last 25-40% of bars
            keep = max(2, int(round(len(bars) * rng.uniform(0.60, 0.75))))
            for b_idx in range(keep):
                new_bars.append(list(bars[b_idx]))
                bar_labels.append(0.0 if b_idx == keep - 1 else 1.0)
        else:
            # Repeat a bar 2-3x consecutively
            rep_idx = rng.randint(0, len(bars) - 1)
            reps = rng.randint(2, 3)
            for b_idx, bar in enumerate(bars):
                new_bars.append(list(bar))
                bar_labels.append(1.0)
                if b_idx == rep_idx:
                    for _ in range(reps):
                        new_bars.append(list(bar))
                        bar_labels.append(0.0)
    else:
        return list(ids), [1.0] * len(bars)

    flat_toks = [t for b in new_bars for t in b]
    out_ids = mlm.filter_pure_musical_ids(flat_toks)
    if not out_ids:
        return list(ids), [0.0]
    if all(v > 0.5 for v in bar_labels):
        bar_labels[-1] = 0.0
    return out_ids, bar_labels


class DiscriminativeMusicRM(nn.Module):
    """Bidirectional Discriminative OMR-Error Reward Model built on SymbolicMusicLM."""

    def __init__(self, backbone: mlm.SymbolicMusicLM) -> None:
        super().__init__()
        self.backbone = backbone
        d_bi = 2 * int(backbone.cfg.d_model)  # 768
        self.bar_head = nn.Sequential(
            nn.Linear(d_bi, 256),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
        )
        self.bar_attn_q = nn.Linear(d_bi, 1, bias=False)
        self.global_head = nn.Sequential(
            nn.Linear(d_bi + 3, 256),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
        )

    def _encode_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run SymbolicMusicLM transformer blocks and return final RMSNorm hidden states (B, T, d)."""
        B, T = input_ids.shape
        cos, sin = self.backbone._get_rope(T, input_ids.device)
        x = self.backbone.emb_drop(self.backbone.tok_emb(input_ids))
        for blk in self.backbone.blocks:
            x = blk(x, cos, sin)
        return self.backbone.norm_f(x)

    def forward_batch(
        self,
        token_ids_batch: Sequence[Sequence[int]],
        *,
        device: Optional[torch.device] = None,
        use_bf16: bool = True,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Run 1 batched 2*N (<fwd> + <rev>) forward pass and return (global_scores [N], per_bar_logits_list)."""
        dev = device or next(self.parameters()).device
        max_body = int(self.backbone.cfg.max_len) - 2
        N = len(token_ids_batch)
        trimmed = [list(seq[:max_body]) for seq in token_ids_batch]
        max_L = max((len(s) for s in trimmed), default=0)
        if max_L == 0:
            z = torch.zeros(N, device=dev, dtype=torch.float32)
            return z, [torch.zeros(1, device=dev, dtype=torch.float32) for _ in range(N)]

        seq_len = max_L + 2
        inp = torch.full((2 * N, seq_len), mlm.PAD_ID, dtype=torch.long, device=dev)
        for i, body in enumerate(trimmed):
            L = len(body)
            inp[i, 0] = mlm.FWD_ID
            inp[N + i, 0] = mlm.REV_ID
            if L > 0:
                inp[i, 1 : 1 + L] = torch.tensor(body, dtype=torch.long, device=dev)
                inp[N + i, 1 : 1 + L] = torch.tensor(list(reversed(body)), dtype=torch.long, device=dev)
            inp[i, 1 + L] = mlm.EOS_ID
            inp[N + i, 1 + L] = mlm.EOS_ID

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if (use_bf16 and dev.type == "cuda")
            else torch.enable_grad() if torch.is_grad_enabled() else torch.no_grad()
        )
        with amp_ctx:
            h_all = self._encode_hidden(inp)  # (2N, seq_len, d)

        h_all_f = h_all.float()
        global_scores: List[torch.Tensor] = []
        bar_logits_list: List[torch.Tensor] = []

        for i, body in enumerate(trimmed):
            L = len(body)
            if L == 0:
                global_scores.append(torch.zeros((), device=dev, dtype=torch.float32))
                bar_logits_list.append(torch.zeros(1, device=dev, dtype=torch.float32))
                continue
            # h_fwd at positions 1..L corresponds to body[0..L-1]
            h_fwd = h_all_f[i, 1 : 1 + L, :]  # (L, d)
            # h_rev at positions 1..L corresponds to reversed(body)[0..L-1] -> flip along time!
            h_rev = torch.flip(h_all_f[N + i, 1 : 1 + L, :], dims=[0])  # (L, d)
            h_bi = torch.cat([h_fwd, h_rev], dim=-1)  # (L, 2d)

            # Pool per bar using mlm._BAR_IDS
            bar_spans: List[Tuple[int, int]] = []
            st = 0
            for t_idx, tid in enumerate(body):
                if tid in mlm._BAR_IDS:
                    bar_spans.append((st, t_idx + 1))
                    st = t_idx + 1
            if st < L:
                bar_spans.append((st, L))
            if not bar_spans:
                bar_spans = [(0, L)]

            bar_embs = torch.stack([h_bi[a:b].mean(dim=0) for a, b in bar_spans], dim=0)  # (M, 2d)
            bar_logits = self.bar_head(bar_embs).squeeze(-1)  # (M,)
            bar_logits_list.append(bar_logits)

            # Attention pool over bars + [mean, min, p05] bar-logit summary
            attn_w = F.softmax(self.bar_attn_q(bar_embs).squeeze(-1), dim=0)  # (M,)
            pooled_emb = (attn_w.unsqueeze(-1) * bar_embs).sum(dim=0)  # (2d,)

            mean_bl = bar_logits.mean()
            min_bl = bar_logits.min()
            k05 = max(1, int(math.ceil(0.05 * bar_logits.numel())))
            p05_bl = torch.kthvalue(bar_logits, k05).values
            glob_feat = torch.cat([pooled_emb, torch.stack([mean_bl, min_bl, p05_bl])], dim=0)
            g_score = self.global_head(glob_feat).squeeze(-1)
            global_scores.append(g_score)

        return torch.stack(global_scores, dim=0), bar_logits_list


def compute_pairwise_rm_loss(
    clean_scores: torch.Tensor,
    corrupt_scores: torch.Tensor,
    clean_bar_logits: Sequence[torch.Tensor],
    corrupt_bar_logits: Sequence[torch.Tensor],
    corrupt_bar_labels: Sequence[Sequence[float]],
    *,
    bar_bce_weight: float = 0.50,
    margin: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Bradley-Terry pairwise ranking loss + per-bar clean/corrupt BCE."""
    bt_loss = F.softplus(-(clean_scores - corrupt_scores - float(margin))).mean()
    pair_acc = float((clean_scores > corrupt_scores).float().mean().item())

    bce_terms: List[torch.Tensor] = []
    for c_bl in clean_bar_logits:
        bce_terms.append(F.binary_cross_entropy_with_logits(c_bl, torch.ones_like(c_bl)))
    for k_bl, k_lab in zip(corrupt_bar_logits, corrupt_bar_labels):
        m = min(int(k_bl.numel()), len(k_lab))
        if m > 0:
            tgt = torch.tensor(k_lab[:m], dtype=k_bl.dtype, device=k_bl.device)
            bce_terms.append(F.binary_cross_entropy_with_logits(k_bl[:m], tgt))
    bar_bce = torch.stack(bce_terms).mean() if bce_terms else torch.zeros((), device=clean_scores.device)

    total = bt_loss + float(bar_bce_weight) * bar_bce
    return total, {
        "loss": float(total.item()),
        "bt_loss": float(bt_loss.item()),
        "bar_bce": float(bar_bce.item()),
        "pair_acc": pair_acc,
    }


def compute_disc_rm_reward(
    score: float,
    *,
    anchor_score: Optional[float] = None,
    is_neg_control: bool = False,
    struct_gate_ok: bool = True,
) -> float:
    """One-sided bounded reward adjustment in ``[-1.0, 0.0]`` with strict NC & structural-gate bypass."""
    if is_neg_control or not struct_gate_ok:
        return 0.0
    if anchor_score is not None and math.isfinite(float(anchor_score)):
        # Penalize only if candidate drops below anchor - 0.25
        drop = max(0.0, (float(anchor_score) - 0.25) - float(score))
        return -min(1.0, drop / 2.0)
    # Absolute sigmoid-bounded plausibility deficit in [-1, 0]
    p_clean = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(score)))))
    return -(1.0 - p_clean)


def load_disc_music_rm_checkpoint(
    ckpt_path: str | Path,
    device: Optional[torch.device] = None,
) -> Tuple[DiscriminativeMusicRM, Dict[str, Any]]:
    dev = device or torch.device("cpu")
    blob = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
    cfg_dict = blob.get("backbone_config") or {}
    cfg = mlm.MusicLMConfig(**{k: v for k, v in cfg_dict.items() if k in mlm.MusicLMConfig.__dataclass_fields__})
    backbone = mlm.SymbolicMusicLM(cfg)
    model = DiscriminativeMusicRM(backbone).to(dev)
    model.load_state_dict(blob["model_state_dict"], strict=True)
    model.eval()
    meta = {k: v for k, v in blob.items() if k != "model_state_dict"}
    return model, meta

"""EXP-RM-01: Unified Bidirectional Symbolic `bekern-full` Music-LM ("Musical Plausibility" Reward Model).

Pure-musical token filter (V=480: bekern_full IDs 0..470 + 471=<fwd>, 472=<rev>),
~14.3M-param Llama-style causal decoder (RMSNorm, SwiGLU, RoPE1D, tied emb/head,
CUTLASS EFFICIENT_ATTENTION SDPA), single-pass 2*N bidirectional NLL scorer with
per-measure aggregation & s_p95, and unhackable one-sided penalty in [-1, 0].
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import bekern_full as bf

VOCAB_SIZE: int = 480
PAD_ID: int = 261
BOS_ID: int = 262
EOS_ID: int = 263
FWD_ID: int = 471
REV_ID: int = 472

_TEXT_OPEN_TOKENS: frozenset[str] = frozenset(
    {bf.FULL_ID_TO_TOKEN[i] for i in bf.TEXT_SPAN_OPEN_TOKEN_IDS} | {"<text_span>"}
)
_TEXT_CLOSE_TOKENS: frozenset[str] = frozenset(
    {bf.FULL_ID_TO_TOKEN[bf.TEXT_SPAN_CLOSE_TOKEN_ID], "<text_end>"}
)

# Tokens stripped by the pure-musical filter (Layer-3 text/UTF-8, <schema:*>, <sys>,
# engraving-only stem-*/beam-*, and Layer-2 expressives/dynamics/slurs/articulations/fingerings).
_STRIP_EXACT_TOKENS: frozenset[str] = frozenset(
    {
        "<pad>", "<bos>", "<eos>", "<sys>",
        "<schema:v1>", "<schema:v2a>", "<schema:full>",
        "stacc", "accent", "tenuto", "fermata",
        "breath", "caesura", "harmonics", "cue",
        "D.C.", "D.S.",
    }
)
_STRIP_PREFIXES: Tuple[str, ...] = (
    "stem-",
    "beam-",
    "slur-",
    "dyn-",
    "hairpin-",
    "art-",
    "orn-",
    "pedal-",
    "fing-",
    "tempo-",
    "lyr-",
)

# Precompute pure-musical token->id allowlist strictly within 0..470
PURE_MUSICAL_TOKEN_TO_ID: Dict[str, int] = {}
for _tid in range(0, 471):
    _tok = bf.FULL_ID_TO_TOKEN.get(_tid)
    if not _tok:
        continue
    if _tok in _STRIP_EXACT_TOKENS or _tok.startswith(_STRIP_PREFIXES):
        continue
    # Strip any remaining Layer-2 expressive tokens in 380..470 (pedal/hairpin/slur-N/etc.)
    if _tid >= 380 and not _tok.startswith(("xstaff-", "str-", "fret-", "bar", "time-", "key", "clef-", "tuplet-")):
        continue
    PURE_MUSICAL_TOKEN_TO_ID[_tok] = _tid

# Pitch, octave, accidental, and duration IDs for per-measure musical NLL aggregation
_BAR_IDS: frozenset[int] = frozenset(
    {tid for tok, tid in PURE_MUSICAL_TOKEN_TO_ID.items() if tok == "bar" or (tok.startswith("bar-") and tok != "bar-rest")}
)
_REST_IDS: frozenset[int] = frozenset(
    {tid for tok, tid in PURE_MUSICAL_TOKEN_TO_ID.items() if tok in {"rest", "bar-rest", "<multirest>"}}
)
_PITCH_DUR_IDS: frozenset[int] = frozenset(
    {
        tid
        for tok, tid in PURE_MUSICAL_TOKEN_TO_ID.items()
        if tok in {
            "A", "B", "C", "D", "E", "F", "G",
            "-1", "0", "1", "2", "3", "4", "5", "6", "7", "8",
            "breve", "whole", "half", "quarter", "eighth", "16th", "32nd", "64th", "128th",
            "dot", "a-2", "a-1", "a1", "a2", "tie-start", "tie-stop", "chord", "<chord>",
        }
        or tok.startswith(("clef-", "key", "time-"))
    }
)


def filter_pure_musical_ids(tokens: Sequence[str]) -> List[int]:
    """Convert raw `bekern-full` (or legacy) tokens to pure-musical IDs in `0..470`.

    Strips Layer-3 UTF-8 text spans (`TEXT_SPAN_OPEN_TOKEN_IDS .. </text_span>`),
    `<schema:*>`, `<sys>`, engraving-only `stem-*`/`beam-*`, and Layer-2 expressives.
    """
    out: List[int] = []
    in_text = False
    for raw in tokens:
        tok = str(raw).strip()
        if not tok:
            continue
        if in_text:
            if tok in _TEXT_CLOSE_TOKENS:
                in_text = False
            continue
        if tok in _TEXT_OPEN_TOKENS:
            in_text = True
            continue
        tid = PURE_MUSICAL_TOKEN_TO_ID.get(tok)
        if tid is not None:
            out.append(tid)
    return out


# ---------------------------------------------------------------------------
# ~14.3M Llama-style Causal Decoder (RMSNorm + SwiGLU + RoPE1D + Tied Head)
# ---------------------------------------------------------------------------


@dataclass
class MusicLMConfig:
    vocab_size: int = VOCAB_SIZE
    n_layers: int = 8
    d_model: int = 384
    n_heads: int = 6
    d_ff: int = 1024
    max_len: int = 4096
    dropout: float = 0.05
    rope_base: float = 10000.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def _build_rope_cache(seq_len: int, head_dim: int, base: float, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (float(base) ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / float(head_dim)))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (T, head_dim/2)
    cos = freqs.cos().unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
    sin = freqs.sin().unsqueeze(0).unsqueeze(0)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    x_f = x.float()
    x1 = x_f[..., 0::2]
    x2 = x_f[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2).to(x.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: MusicLMConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = int(cfg.n_heads)
        self.head_dim = int(cfg.d_model // cfg.n_heads)
        self.dropout = float(cfg.dropout)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rope(q.transpose(1, 2), cos, sin)
        k = _apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)

        drop_p = self.dropout if self.training else 0.0
        if x.is_cuda and hasattr(torch.nn.attention, "sdpa_kernel"):
            # Windows RTX 4080 SUPER guardrail: CUTLASS EFFICIENT_ATTENTION (never CUDNN_ATTENTION)
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop_p)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop_p)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: MusicLMConfig) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: MusicLMConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLUMLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x), cos, sin))
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x


class SymbolicMusicLM(nn.Module):
    """~14.3M-parameter bidirectional-capable causal Music-LM over pure-musical bekern IDs."""

    def __init__(self, cfg: Optional[MusicLMConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or MusicLMConfig()
        self.tok_emb = nn.Embedding(self.cfg.vocab_size, self.cfg.d_model)
        self.emb_drop = nn.Dropout(self.cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(self.cfg) for _ in range(self.cfg.n_layers)])
        self.norm_f = RMSNorm(self.cfg.d_model)
        self.lm_head = nn.Linear(self.cfg.d_model, self.cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying
        self._rope_cos: Optional[torch.Tensor] = None
        self._rope_sin: Optional[torch.Tensor] = None
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        # Depth-scaled residual projections
        scale = 1.0 / math.sqrt(2.0 * max(1, self.cfg.n_layers))
        for blk in self.blocks:
            blk.attn.proj.weight.data.mul_(scale)
            blk.mlp.w_down.weight.data.mul_(scale)

    def _get_rope(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if (
            self._rope_cos is None
            or self._rope_sin is None
            or self._rope_cos.device != device
            or self._rope_cos.shape[2] < seq_len
        ):
            cache_len = max(seq_len, min(self.cfg.max_len, max(512, seq_len)))
            head_dim = self.cfg.d_model // self.cfg.n_heads
            self._rope_cos, self._rope_sin = _build_rope_cache(cache_len, head_dim, self.cfg.rope_base, device)
        return self._rope_cos[:, :, :seq_len, :], self._rope_sin[:, :, :seq_len, :]

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        cos, sin = self._get_rope(T, input_ids.device)
        x = self.emb_drop(self.tok_emb(input_ids))
        for blk in self.blocks:
            x = blk(x, cos, sin)
        x = self.norm_f(x)
        return self.lm_head(x)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Bidirectional NLL Scoring, Per-Measure Aggregation, and One-Sided Penalty
# ---------------------------------------------------------------------------


def aggregate_per_measure_nll(
    token_ids: Sequence[int],
    token_nlls: Sequence[float],
    *,
    max_consec_rest_bars: int = 2,
) -> Tuple[List[float], float, float]:
    """Aggregate per-token bidirectional NLLs into per-measure NLLs + s_p95 + mean_nll.

    Uses pitch+duration+clef/key/time tokens only and caps consecutive rest-only
    measure contributions to prevent rest-bar gaming.
    """
    if not token_ids or not token_nlls:
        return [], 0.0, 0.0

    n = min(len(token_ids), len(token_nlls))
    measures: List[Tuple[List[float], bool]] = []
    cur_vals: List[float] = []
    cur_has_pitch = False
    cur_has_rest = False

    for i in range(n):
        tid = int(token_ids[i])
        nll = float(token_nlls[i])
        if tid in _BAR_IDS:
            if cur_vals:
                measures.append((cur_vals, cur_has_rest and not cur_has_pitch))
            cur_vals = []
            cur_has_pitch = False
            cur_has_rest = False
            continue
        if tid in _PITCH_DUR_IDS:
            cur_vals.append(nll)
            if tid <= 6:  # A..G
                cur_has_pitch = True
        elif tid in _REST_IDS:
            cur_vals.append(nll)
            cur_has_rest = True

    if cur_vals:
        measures.append((cur_vals, cur_has_rest and not cur_has_pitch))

    # Cap consecutive pure-rest bars
    meas_nlls: List[float] = []
    consec_rest = 0
    for vals, is_rest_only in measures:
        if is_rest_only:
            consec_rest += 1
            if consec_rest > max_consec_rest_bars:
                continue
        else:
            consec_rest = 0
        meas_nlls.append(sum(vals) / float(len(vals)))

    if not meas_nlls:
        mean_all = sum(float(x) for x in token_nlls[:n]) / float(max(1, n))
        return [mean_all], mean_all, mean_all

    s_sorted = sorted(meas_nlls)
    p95_idx = min(len(s_sorted) - 1, int(math.ceil(0.95 * len(s_sorted))) - 1)
    s_p95 = float(s_sorted[max(0, p95_idx)])
    mean_nll = float(sum(meas_nlls) / float(len(meas_nlls)))
    return meas_nlls, s_p95, mean_nll


@torch.no_grad()
def score_bidirectional_nll(
    model: SymbolicMusicLM,
    token_ids_batch: Sequence[Sequence[int]],
    *,
    device: Optional[torch.device] = None,
    use_bf16: bool = True,
) -> List[Dict[str, Any]]:
    """Single batched forward pass of 2*N (<fwd> x_1..x_L <eos> + <rev> x_L..x_1 <eos>).

    Aligns reversed positions back to original indices so s_t = 0.5*(nll_fwd[t] + nll_bwd[t]).
    """
    if not token_ids_batch:
        return []
    dev = device or next(model.parameters()).device
    max_body = int(model.cfg.max_len) - 2
    N = len(token_ids_batch)

    trimmed: List[List[int]] = [list(seq[:max_body]) for seq in token_ids_batch]
    lengths = [len(s) for s in trimmed]
    max_L = max(lengths) if lengths else 0
    if max_L == 0:
        return [{"token_nlls": [], "measure_nlls": [], "s_p95": 0.0, "mean_nll": 0.0} for _ in range(N)]

    seq_len = max_L + 2  # [<fwd>/<rev>, x_1..x_L, <eos>, <pad>...]
    inp = torch.full((2 * N, seq_len), PAD_ID, dtype=torch.long, device=dev)
    for i, body in enumerate(trimmed):
        L = len(body)
        # Forward row i: [<fwd>, x_1..x_L, <eos>]
        inp[i, 0] = FWD_ID
        if L > 0:
            inp[i, 1 : 1 + L] = torch.tensor(body, dtype=torch.long, device=dev)
        inp[i, 1 + L] = EOS_ID
        # Reverse row N+i: [<rev>, x_L..x_1, <eos>]
        inp[N + i, 0] = REV_ID
        if L > 0:
            inp[N + i, 1 : 1 + L] = torch.tensor(list(reversed(body)), dtype=torch.long, device=dev)
        inp[N + i, 1 + L] = EOS_ID

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_bf16 and dev.type == "cuda")
        else torch.no_grad()
    )
    was_training = model.training
    model.eval()
    try:
        with amp_ctx:
            logits = model(inp[:, :-1])  # (2N, seq_len-1, V)
        targets = inp[:, 1:]  # (2N, seq_len-1)
        per_tok_nll = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        ).view(2 * N, seq_len - 1)
    finally:
        if was_training:
            model.train()

    results: List[Dict[str, Any]] = []
    for i, body in enumerate(trimmed):
        L = len(body)
        if L == 0:
            results.append({"token_nlls": [], "measure_nlls": [], "s_p95": 0.0, "mean_nll": 0.0})
            continue
        # nll_fwd[t] is at position t (predicting body[t] from [<fwd>, body[0..t-1]])
        nll_fwd = per_tok_nll[i, :L].cpu().tolist()
        # In reverse row N+i, position k predicts reversed(body)[k] = body[L-1-k]
        # So body[t] is predicted at k = L - 1 - t!
        nll_bwd_rev = per_tok_nll[N + i, :L].cpu().tolist()
        nll_bwd = list(reversed(nll_bwd_rev))
        bi_nlls = [0.5 * (f + b) for f, b in zip(nll_fwd, nll_bwd)]
        meas_nlls, s_p95, mean_nll = aggregate_per_measure_nll(body, bi_nlls)
        results.append(
            {
                "token_nlls": bi_nlls,
                "measure_nlls": meas_nlls,
                "s_p95": s_p95,
                "mean_nll": mean_nll,
            }
        )
    return results


def compute_music_lm_penalty(
    s_p95: float,
    *,
    anchor_nll: Optional[float] = None,
    tau_floor: float = 4.5,
    is_neg_control: bool = False,
    struct_gate_ok: bool = True,
) -> float:
    """Unhackable one-sided musical plausibility penalty in ``[-1.0, 0.0]``.

    ``r_lm = -clip(max(0, s_p95 - tau) / 2.0, 0, 1)`` where
    ``tau = max(anchor_nll + 0.35, tau_floor)`` (if anchor provided, else ``tau_floor``).
    Strictly 0.0 on negative controls and when structural gate fails; never gives a positive bonus.
    """
    if is_neg_control or not struct_gate_ok:
        return 0.0
    tau = float(tau_floor)
    if anchor_nll is not None and math.isfinite(float(anchor_nll)):
        tau = max(float(anchor_nll) + 0.35, float(tau_floor))
    excess = max(0.0, float(s_p95) - tau)
    return -min(1.0, max(0.0, excess / 2.0))


def compute_music_lm_per_measure_penalties(
    measure_nlls: Sequence[float],
    *,
    anchor_nll: Optional[float] = None,
    tau_floor: float = 4.5,
    is_neg_control: bool = False,
) -> List[float]:
    """Per-measure one-sided penalties in ``[-1.0, 0.0]`` for DensePRM bar-level credit."""
    if is_neg_control or not measure_nlls:
        return [0.0 for _ in measure_nlls]
    tau = float(tau_floor)
    if anchor_nll is not None and math.isfinite(float(anchor_nll)):
        tau = max(float(anchor_nll) + 0.35, float(tau_floor))
    return [-min(1.0, max(0.0, max(0.0, float(m) - tau) / 2.0)) for m in measure_nlls]


def load_music_lm_checkpoint(
    ckpt_path: str | Path,
    device: Optional[torch.device] = None,
) -> Tuple[SymbolicMusicLM, Dict[str, Any]]:
    """Load a trained SymbolicMusicLM checkpoint + metadata dict (including calibrated tau_floor)."""
    dev = device or torch.device("cpu")
    blob = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
    cfg_dict = blob.get("config") or {}
    cfg = MusicLMConfig(**{k: v for k, v in cfg_dict.items() if k in MusicLMConfig.__dataclass_fields__})
    model = SymbolicMusicLM(cfg).to(dev)
    model.load_state_dict(blob["model_state_dict"], strict=True)
    model.eval()
    meta = {k: v for k, v in blob.items() if k != "model_state_dict"}
    return model, meta

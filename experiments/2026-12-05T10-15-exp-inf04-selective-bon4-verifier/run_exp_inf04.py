#!/usr/bin/env python3
"""EXP-INF-04: Hard-Failure-Only Selective Same-Image BoN-4 (T=0.70) + Rust Verifier.

Local RTX 4080 SUPER (BF16, --no-cudnn, 0 CU) evaluation runner for OMR-NorthStar v0.3.
Encodes each page ONCE for Pass-1 greedy decoding; ONLY when Pass-1 hits a hard
structural failure (no_eos, Rust compile/parse fail, loop, r_meter < 0.80, or
|emitted_sys - round(sys_count_pred)| >= 1.0) and is NOT a clean NC abstention,
samples N=4 same-image stochastic candidates (T=0.70, top_p=0.92, reusing cached
encoder memory) plus an optional gated-dewarp toggle candidate, then reranks with
Rust `assembly-serialize` compile/meter/staff-count verification, an
anti-simplification floor, and 0.05 swap hysteresis.

Usage:
    # CPU dry-run (validates config, manifest, Rust binary, and verifier logic):
    python -u experiments/2026-12-05T10-15-exp-inf04-selective-bon4-verifier/run_exp_inf04.py --dry-run

    # Full local RTX 4080 SUPER run:
    python -u experiments/2026-12-05T10-15-exp-inf04-selective-bon4-verifier/run_exp_inf04.py --resume
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

DEFAULT_CONFIG_PATH = THIS_DIR / "config.json"


# ---------------------------------------------------------------------------
# Structured telemetry & verifier helpers (pure CPU, unit-testable in dry-run)
# ---------------------------------------------------------------------------


@dataclass
class CandidateEval:
    name: str
    toks: List[str]
    hyp_toks: List[str]
    hit_eos: bool
    mean_logprob: float
    emitted_sys: int
    sys_count_pred: Optional[float]
    parse_ok: bool
    rust_compile_ok: bool
    n_notes: int
    r_meter: float
    n_interior_bars: int
    repeat_ratio: float
    consec_rest_bars: int
    rest_bar_frac: float
    loop_detected: bool
    decode_warnings_total: int
    is_empty_abstention: bool
    used_dewarp: bool
    score: float = 0.0
    anti_simplification_penalized: bool = False
    music_lm_s_p95: Optional[float] = None
    music_lm_penalty: float = 0.0
    xml_text: Optional[str] = None
    reasons: List[str] = field(default_factory=list)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def load_config(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


_BEKERN_BAR_TOKENS = frozenset(
    {
        "=", "==", "=|", "=||",
        "bar", "bar-double", "bar-final", "bar-end",
        "bar-repeat-start", "bar-repeat-end", "bar-repeat-both",
        "<sys>",
    }
)
_BEKERN_TEXT_OPEN_TOKENS = frozenset(
    {"<sys_lyr>", "<harm>", "<tempo>", "<dir>", "<reh>", "<fb>", "<part_name>", "<text_span>"}
)
_BEKERN_TEXT_CLOSE_TOKENS = frozenset({"</text_span>", "<text_end>"})
_BEKERN_PITCH_STEPS = frozenset({"C", "D", "E", "F", "G", "A", "B"})


def is_bekern_full_sequence(tokens: Sequence[str]) -> bool:
    """Return True if ``tokens`` uses bekern-full schema tokens."""
    head = tokens[:24]
    return any(
        t in {"<schema:full>", "<part>", "<part_name>", "<staff-def>", "<group>", "<bracket>"}
        for t in head
    )


def walk_parse_and_meter_compat(
    tokens: Sequence[str],
    tol: float = 1e-3,
) -> Tuple[bool, int, int, int]:
    """Parse & measure-meter walker supporting BOTH bekern-full and legacy v1/v2a."""
    import rlvr_grpo

    if not tokens:
        return False, 0, 0, 0
    if not is_bekern_full_sequence(tokens):
        return rlvr_grpo._walk_parse_and_meter(tokens, tol=tol)

    import bekern_full as bf
    import grammar
    import rlvr_clean_verifier as rcv

    open_toks = {bf.FULL_ID_TO_TOKEN[i] for i in bf.TEXT_SPAN_OPEN_TOKEN_IDS}
    close_tok = bf.FULL_ID_TO_TOKEN[bf.TEXT_SPAN_CLOSE_TOKEN_ID]

    st = bf.BekernFullGrammarState(strict=False, vocab_size=bf.FULL_VOCAB_SIZE)
    in_txt = False
    parse_ok = True
    system_bars: List[List[Optional[bool]]] = [[]]
    last_tsig: Optional[float] = None

    for tok in tokens:
        if in_txt:
            if tok == close_tok or tok == "<text_end>":
                try:
                    st.step(close_tok)
                except ValueError:
                    parse_ok = False
                    break
                in_txt = False
            continue

        if tok in {"<bos>", "<eos>", "<pad>"}:
            continue

        if tok == "<sys>":
            tail_valid = rlvr_grpo._check_measure_valid(st, tol=tol)
            if tail_valid is not None:
                system_bars[-1].append(tail_valid)
            if st.tsig is not None:
                last_tsig = st.tsig
            st.reset_system()
            if last_tsig is not None and hasattr(st, "_inner"):
                st._inner.tsig = last_tsig
            system_bars.append([])
            continue

        if tok in grammar.BAR_LIKES:
            bar_valid = rlvr_grpo._check_measure_valid(st, tol=tol)
            if bar_valid is not None:
                system_bars[-1].append(bar_valid)

        try:
            st.step(tok)
        except ValueError:
            parse_ok = False
            break

        if tok in open_toks:
            in_txt = True
        if st.tsig is not None:
            last_tsig = st.tsig

    if parse_ok and in_txt:
        parse_ok = False

    if parse_ok:
        tail_valid = rlvr_grpo._check_measure_valid(st, tol=tol)
        if tail_valid is not None:
            system_bars[-1].append(tail_valid)

    measures = rcv.parse_measure_notes(tokens)
    n_notes = int(sum(sum(c.values()) for c in measures))

    if not parse_ok:
        return False, n_notes, 0, 0

    all_bars: List[bool] = [b for sb in system_bars for b in sb if b is not None]
    checked = all_bars[1:-1] if len(all_bars) >= 3 else all_bars
    n_interior = len(checked)
    n_valid = sum(1 for ok in checked if ok)
    return True, n_notes, n_valid, n_interior


def compute_repeat_and_rest_stats(tokens: Sequence[str]) -> Tuple[float, int, float]:
    """Compute (max_measure_repeat_ratio, max_consec_rest_bars, rest_bar_frac) for bekern-full & legacy."""
    is_full = is_bekern_full_sequence(tokens)
    measures: List[Tuple[str, ...]] = []
    cur: List[str] = []
    in_txt = False
    for tok in tokens:
        t = str(tok).strip()
        if not t or t in {"<bos>", "<eos>", "<pad>", "<schema:v1>", "<schema:v2a>", "<schema:full>"}:
            continue
        if in_txt:
            if t in _BEKERN_TEXT_CLOSE_TOKENS:
                in_txt = False
            continue
        if t in _BEKERN_TEXT_OPEN_TOKENS:
            in_txt = True
            continue
        if t in _BEKERN_BAR_TOKENS:
            if cur:
                measures.append(tuple(cur))
                cur = []
        else:
            cur.append(t)
    if cur:
        measures.append(tuple(cur))
    if not measures:
        return 0.0, 0, 0.0

    # Measure-level repetition ratio (fraction of measures matching an immediately preceding 1-bar or 2-bar block).
    dup_count = 0
    for idx in range(1, len(measures)):
        if measures[idx] == measures[idx - 1]:
            dup_count += 1
        elif idx >= 2 and measures[idx] == measures[idx - 2]:
            dup_count += 1
    repeat_ratio = float(dup_count) / float(len(measures))

    def _is_pure_rest_bar(m: Tuple[str, ...]) -> bool:
        saw_rest = False
        for tk in m:
            if is_full:
                if tk in {"rest", "bar-rest", "<bar-rest>"} or tk.startswith("mmr-"):
                    saw_rest = True
                elif tk in _BEKERN_PITCH_STEPS:
                    return False
            else:
                if tk in {"<bar-rest>", "r", "1r", "2r", "4r", "8r", "16r"} or tk.endswith("r"):
                    saw_rest = True
                elif any(ch in tk for ch in "abcdefgABCDEFG"):
                    return False
        return saw_rest

    max_consec = 0
    cur_consec = 0
    n_rest_bars = 0
    for m in measures:
        if _is_pure_rest_bar(m):
            n_rest_bars += 1
            cur_consec += 1
            if cur_consec > max_consec:
                max_consec = cur_consec
        else:
            cur_consec = 0
    rest_bar_frac = float(n_rest_bars) / float(len(measures))
    return repeat_ratio, max_consec, rest_bar_frac


def is_clean_nc_abstention(cand: CandidateEval, cfg: Mapping[str, Any]) -> bool:
    """Return True if Pass-1 is a high-confidence empty abstention on an NC page."""
    guard = cfg.get("nc_abstention_guard", {})
    if not guard.get("enabled", True) or not guard.get("never_override_clean_abstention", True):
        return False
    if not cand.is_empty_abstention:
        return False
    lp_ok = cand.mean_logprob >= float(guard.get("abstain_min_logprob", -0.05))
    sys_ok = cand.sys_count_pred is None or float(cand.sys_count_pred) <= float(
        guard.get("abstain_max_sys_pred", 0.50)
    )
    return bool(lp_ok and sys_ok)


def check_hard_failure_triggers(cand: CandidateEval, cfg: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    """Return (should_trigger, list_of_trigger_reasons) for Pass-1."""
    if is_clean_nc_abstention(cand, cfg):
        return False, ["nc_clean_abstention_guard"]

    trig = cfg.get("triggers", {})
    reasons: List[str] = []
    if trig.get("trigger_on_no_eos", True) and not cand.hit_eos:
        reasons.append("no_eos")
    if trig.get("trigger_on_parse_or_compile_fail", True) and (
        (not cand.parse_ok) or (not cand.rust_compile_ok)
    ):
        reasons.append("parse_or_compile_fail")
    if trig.get("trigger_on_loop", True) and cand.loop_detected:
        reasons.append("loop_detected")
    r_min = float(trig.get("r_meter_min", 0.80))
    r_min_bars = int(trig.get("r_meter_min_bars", 2))
    if cand.n_interior_bars >= r_min_bars and cand.r_meter < r_min:
        reasons.append(f"r_meter<{r_min:.2f}({cand.r_meter:.3f})")
    sys_pred_min = float(trig.get("sys_pred_min", 1.5))
    sys_diff_min = float(trig.get("sys_diff_min", 1.0))
    if cand.sys_count_pred is not None and float(cand.sys_count_pred) >= sys_pred_min:
        diff = abs(float(cand.emitted_sys) - float(round(float(cand.sys_count_pred))))
        if diff >= sys_diff_min:
            reasons.append(f"sys_diff>={sys_diff_min:.1f}({cand.emitted_sys}vs{cand.sys_count_pred:.2f})")
    return bool(reasons), reasons


def score_candidate(
    cand: CandidateEval,
    pass1: CandidateEval,
    cfg: Mapping[str, Any],
) -> float:
    """Compute deterministic Rust-verifier rerank score with anti-simplification floor."""
    rr = cfg["reranker"]
    w = rr["weights"]
    score = 0.0
    score += float(w["rust_compile_ok"]) * (1.0 if cand.rust_compile_ok else 0.0)
    score += float(w["eos_ok"]) * (1.0 if cand.hit_eos else 0.0)
    score += float(w["no_loop"]) * (0.0 if cand.loop_detected else 1.0)
    score += float(w["r_meter"]) * float(max(0.0, min(1.0, cand.r_meter)))

    # Staff / system-count agreement
    if cand.sys_count_pred is not None and float(cand.sys_count_pred) >= 1.0:
        denom = max(1.0, float(round(float(cand.sys_count_pred))))
        sys_err = abs(float(cand.emitted_sys) - denom) / denom
        sys_match = max(0.0, 1.0 - min(1.0, sys_err))
    else:
        sys_match = 1.0 if cand.emitted_sys >= 1 or cand.is_empty_abstention else 0.0
    score += float(w["staff_sys_match"]) * sys_match

    # Bounded mean logprob contribution
    clamped_lp = max(-2.0, min(0.0, float(cand.mean_logprob)))
    score += float(w["mean_logprob"]) * clamped_lp

    # Gated-dewarp tie-breaker only if candidate toggled dewarp and compiled cleanly
    if (cand.used_dewarp != pass1.used_dewarp) and cand.rust_compile_ok and cand.hit_eos:
        score += float(w.get("gated_dewarp_bonus", 0.05))

    # Decode warnings & excess rest-bar penalties
    warn_cap = max(1, int(rr.get("decode_warnings_cap", 5)))
    warn_frac = min(1.0, float(cand.decode_warnings_total) / float(warn_cap))
    score += float(w.get("decode_warnings_penalty", -0.10)) * warn_frac

    free_cap = float(rr.get("rest_bar_frac_free_cap", 0.35))
    excess_rest = max(0.0, float(cand.rest_bar_frac) - free_cap)
    score += float(w.get("rest_bar_excess_penalty", -0.25)) * excess_rest

    # Anti-simplification floor: prevent empty/short-output verifier hacks
    floor_cfg = cfg.get("anti_simplification_floor", {})
    cand.anti_simplification_penalized = False
    if floor_cfg.get("enabled", True) and cand.name != pass1.name:
        min_notes = int(floor_cfg.get("min_notes_for_floor", 8))
        min_note_ratio = float(floor_cfg.get("min_note_ratio_vs_pass1", 0.65))
        min_sys_ratio = float(floor_cfg.get("min_sys_ratio_vs_pred", 0.70))
        pen = float(floor_cfg.get("simplification_penalty", -1.50))
        note_drop = (
            pass1.n_notes >= min_notes
            and (not pass1.loop_detected)
            and cand.n_notes < int(math.floor(min_note_ratio * pass1.n_notes))
        )
        sys_drop = (
            cand.sys_count_pred is not None
            and float(cand.sys_count_pred) >= 2.0
            and cand.emitted_sys < int(math.floor(min_sys_ratio * float(cand.sys_count_pred)))
        )
        if note_drop or sys_drop:
            score += pen
            cand.anti_simplification_penalized = True

    # EXP-RM-01 opt-in one-sided musical plausibility penalty (default 0.0 = OFF; strict NC & compile gate)
    lm_w = float(cfg.get("music_lm", {}).get("weight", 0.0))
    if lm_w > 0.0 and cand.music_lm_s_p95 is not None:
        import music_lm as mlm

        tau_floor = float(cfg.get("music_lm", {}).get("tau_floor", 4.5))
        cand.music_lm_penalty = mlm.compute_music_lm_penalty(
            cand.music_lm_s_p95,
            anchor_nll=pass1.music_lm_s_p95,
            tau_floor=tau_floor,
            is_neg_control=cand.is_empty_abstention,
            struct_gate_ok=bool(cand.rust_compile_ok and cand.parse_ok),
        )
        score += lm_w * cand.music_lm_penalty

    cand.score = round(score, 6)
    return cand.score


def select_winner(
    pass1: CandidateEval,
    candidates: Sequence[CandidateEval],
    cfg: Mapping[str, Any],
) -> Tuple[CandidateEval, bool]:
    """Select highest-scoring candidate subject to hysteresis_margin over Pass-1."""
    score_candidate(pass1, pass1, cfg)
    best = pass1
    for cand in candidates:
        score_candidate(cand, pass1, cfg)
        if cand.score > best.score:
            best = cand
    margin = float(cfg["reranker"].get("hysteresis_margin", 0.05))
    if best.name != pass1.name and (best.score - pass1.score) >= margin:
        return best, True
    return pass1, False


# ---------------------------------------------------------------------------
# GPU stochastic same-image rollout (reuses cached encoder memory)
# ---------------------------------------------------------------------------


def _sample_constrained_token(
    step_logits_1d: Any,
    allowed_ids: Optional[Sequence[int]],
    *,
    temperature: float,
    top_p: float,
    generator: Any,
) -> int:
    """Sample one token strictly from ``allowed_ids`` with temperature + top_p nucleus sampling."""
    import torch
    import torch.nn.functional as F

    logits_f = step_logits_1d.float()
    if allowed_ids:
        idx_t = torch.tensor(list(allowed_ids), dtype=torch.long, device=logits_f.device)
        sub_logits = logits_f.index_select(0, idx_t)
        if not bool(torch.isfinite(sub_logits).any()):
            return int(allowed_ids[0])
    else:
        idx_t = None
        sub_logits = logits_f

    temp = max(1e-4, float(temperature))
    scaled = sub_logits / temp
    if 0.0 < float(top_p) < 1.0 and scaled.numel() > 1:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = cum_probs > float(top_p)
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        sampled_rel = torch.multinomial(probs, num_samples=1, generator=generator)
        chosen_pos = int(sorted_idx.gather(-1, sampled_rel).item())
    else:
        probs = F.softmax(scaled, dim=-1)
        chosen_pos = int(torch.multinomial(probs, num_samples=1, generator=generator).item())

    if idx_t is not None:
        return int(idx_t[chosen_pos].item())
    return chosen_pos


def _sample_from_memory(
    model: Any,
    mem: Any,
    *,
    max_len: int,
    temperature: float,
    top_p: float,
    seed: int,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    vocab_size: int,
    use_bf16: bool,
    coord_feat: Any = None,
    use_grammar: bool = True,
    strict_grammar: bool = False,
    dec_args: Any = None,
    sys_count_pred: Optional[float] = None,
) -> Tuple[List[int], float, List[List[int]]]:
    """Run one KV-cached, grammar + text-span + decode-guard constrained stochastic rollout."""
    import torch
    import torch.nn.functional as F

    import bekern_full
    import eval_uni_suite31 as E

    device = mem[0].device if isinstance(mem, (tuple, list)) else mem.device
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    is_full = E._is_bekern_full_vocab(int(vocab_size))
    can_decode_text = (
        is_full
        and bool(getattr(model.cfg, "bekern_full", False))
        and hasattr(model, "_decode_utf8_text_span")
    )
    has_text_gate = (
        can_decode_text
        and getattr(model, "text_mode_gate", None) is not None
    )
    text_open_ids_list: List[int] = (
        [tid for tid in sorted(bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS) if tid < int(vocab_size)]
        if has_text_gate
        else []
    )
    mode_gate_conf_thresh = float(getattr(model.cfg, "mode_gate_conf_thresh", 0.70))

    state = (
        E._make_grammar_state(strict=bool(strict_grammar), vocab_size=int(vocab_size))
        if use_grammar
        else None
    )
    _, _, _, _, sys_id, id_to_tok = E._vocab_spec(int(vocab_size))
    tok_to_id = {v: k for k, v in id_to_tok.items()}
    rest_ids = [tok_to_id[t] for t in ("rest", "bar-rest") if t in tok_to_id]
    bar_rest_id = tok_to_id.get("bar-rest")
    staff_id = tok_to_id.get("<staff>")

    guard = None
    if dec_args is not None and hasattr(E, "DecodeGuardState"):
        try:
            guard = E.DecodeGuardState(
                sys_count_pred=sys_count_pred,
                suppress_early_eos=bool(getattr(dec_args, "suppress_early_eos", False)),
                eos_penalty=float(getattr(dec_args, "eos_penalty", 0.0)),
                eos_min_sys_gap=int(getattr(dec_args, "eos_min_sys_gap", 1)),
                eos_min_tokens_per_sys=int(getattr(dec_args, "eos_min_tokens_per_sys", 48)),
                max_consec_rest_bars=int(getattr(dec_args, "max_consec_rest_bars", 0)),
                max_in_sys_measure_repeat=int(getattr(dec_args, "max_in_sys_measure_repeat", 0)),
            )
        except Exception:
            guard = None

    cur_ids = torch.full((1, 1), int(bos_id), dtype=torch.long, device=device)
    past_kvs: Optional[List[Any]] = None
    out_ids: List[int] = [int(bos_id)]
    text_spans: List[List[int]] = []
    pending_close = False
    lp_sum = 0.0
    tok_cnt = 0

    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.no_grad()
    with torch.no_grad(), amp_ctx:
        for _ in range(int(max_len)):
            dec_kwargs: Dict[str, Any] = {
                "memory": mem if past_kvs is None else None,
                "return_mtp": False,
                "past_kvs": past_kvs,
                "use_cache": True,
            }
            if coord_feat is not None and past_kvs is None:
                dec_kwargs["coord_feat"] = coord_feat
            logits, _, past_kvs = model.decode_tokens(cur_ids, **dec_kwargs)
            step_logits = logits[0, -1, :].float()
            raw_log_probs = F.log_softmax(step_logits, dim=-1)

            if can_decode_text and pending_close:
                tok_int = int(bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID)
                pending_close = False
            else:
                row_l = (
                    E._apply_decode_guard_logits(
                        step_logits,
                        guard,
                        eos_id=eos_id,
                        rest_ids=rest_ids,
                        bar_rest_id=bar_rest_id,
                        sys_id=sys_id,
                        staff_id=staff_id,
                    )
                    if guard is not None
                    else step_logits
                )
                gate_probs = getattr(model, "_last_text_gate_prob", None) if text_open_ids_list else None
                if text_open_ids_list and gate_probs is not None and int(gate_probs.numel()) > 0:
                    row_l = E._apply_text_mode_gate_logits(
                        row_l,
                        text_open_ids_list,
                        float(gate_probs[0].item()),
                        mode_gate_conf_thresh,
                    )
                allowed = E._allowed_ids_for_state(state, int(vocab_size)) if state is not None else None
                tok_int = _sample_constrained_token(
                    row_l,
                    allowed,
                    temperature=temperature,
                    top_p=top_p,
                    generator=gen,
                )

            lp_sum += float(raw_log_probs[tok_int].item())
            tok_cnt += 1
            out_ids.append(tok_int)
            if tok_int == int(eos_id) or tok_int == int(pad_id):
                break
            if state is not None:
                state = E._advance_grammar_state(
                    state, tok_int, strict=bool(strict_grammar), vocab_size=int(vocab_size)
                )
            if guard is not None:
                guard.update(id_to_tok.get(tok_int))
            if can_decode_text and tok_int in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS:
                mem_b = model._slice_mem_batch(mem, 0)
                coord_b = coord_feat[0:1] if coord_feat is not None else None
                past_kvs_b = model._slice_past_kvs_batch(past_kvs, 0)
                span_bytes = model._decode_utf8_text_span(
                    mem_b,
                    coord_b,
                    max_len=None,
                    past_kvs_b=past_kvs_b,
                    open_tok_id=int(tok_int),
                )
                text_spans.append(span_bytes)
                pending_close = True
            cur_ids = torch.full((1, 1), tok_int, dtype=torch.long, device=device)

    mean_lp = lp_sum / float(max(1, tok_cnt))
    return out_ids, mean_lp, text_spans


def _evaluate_candidate_tokens(
    *,
    name: str,
    toks_clean: List[str],
    hyp_toks: List[str],
    hit_eos: bool,
    mean_logprob: float,
    sys_count_pred: Optional[float],
    used_dewarp: bool,
    rust_avail: bool,
    cfg: Mapping[str, Any],
) -> CandidateEval:
    """Verify a decoded candidate with grammar + Rust assembly-serialize."""
    import rlvr_grpo
    import struct_mbr
    from dual_verifier import bekern_to_musicxml

    empty_abs = struct_mbr.is_empty_abstention(hyp_toks)
    emitted_sys = struct_mbr.count_emitted_systems(toks_clean)
    repeat_ratio, consec_rest, rest_bar_frac = compute_repeat_and_rest_stats(hyp_toks)

    trig = cfg.get("triggers", {})
    loop_detected = bool(
        repeat_ratio >= float(trig.get("repeat_ratio_thr", 0.35))
        or consec_rest >= int(trig.get("consec_rest_bars_min", 4))
    )

    if empty_abs:
        parse_ok, n_notes, n_valid_bars, n_int_bars = True, 0, 0, 0
        r_meter = 1.0
        rust_ok = True
        xml_text = None
        warn_total = 0
    else:
        parse_ok, n_notes, n_valid_bars, n_int_bars = walk_parse_and_meter_compat(hyp_toks)
        r_meter = (float(n_valid_bars) / float(n_int_bars)) if n_int_bars > 0 else 1.0
        w_info: Dict[str, Any] = {}
        xml_text = bekern_to_musicxml(hyp_toks, use_fallback=False, warnings_out=w_info) if rust_avail else None
        rust_ok = bool(xml_text and xml_text.strip())
        dw = w_info.get("decode_warnings") or {}
        warn_total = int(sum(int(v) for v in dw.values())) if isinstance(dw, dict) else 0

    return CandidateEval(
        name=name,
        toks=list(toks_clean),
        hyp_toks=list(hyp_toks),
        hit_eos=bool(hit_eos),
        mean_logprob=float(mean_logprob),
        emitted_sys=int(emitted_sys),
        sys_count_pred=None if sys_count_pred is None else float(sys_count_pred),
        parse_ok=bool(parse_ok),
        rust_compile_ok=bool(rust_ok),
        n_notes=int(n_notes),
        r_meter=float(r_meter),
        n_interior_bars=int(n_int_bars),
        repeat_ratio=float(repeat_ratio),
        consec_rest_bars=int(consec_rest),
        rest_bar_frac=float(rest_bar_frac),
        loop_detected=loop_detected,
        decode_warnings_total=warn_total,
        is_empty_abstention=empty_abs,
        used_dewarp=bool(used_dewarp),
        xml_text=xml_text,
    )


# ---------------------------------------------------------------------------
# Dry-run self-test (CPU-only, zero GPU)
# ---------------------------------------------------------------------------


def run_dry_run(cfg: Mapping[str, Any], ckpt: Path, manifest: Path, out_dir: Path) -> int:
    from dual_verifier import find_assembly_serialize_bin

    rust_bin = find_assembly_serialize_bin()
    print(f"[EXP-INF-04 DRY-RUN] exp_id={cfg['exp_id']}")
    print(f"[EXP-INF-04 DRY-RUN] ckpt={ckpt} (exists={ckpt.is_file()})")
    print(f"[EXP-INF-04 DRY-RUN] manifest={manifest} (exists={manifest.is_file()})")
    print(f"[EXP-INF-04 DRY-RUN] out_dir={out_dir}")
    print(f"[EXP-INF-04 DRY-RUN] rust_bin={rust_bin} (exists={bool(rust_bin and rust_bin.exists())})")

    if manifest.is_file():
        m_data = json.loads(manifest.read_text(encoding="utf-8"))
        pages = m_data.get("pages", [])
        n_nc = sum(1 for p in pages if p.get("is_negative_control"))
        print(f"[EXP-INF-04 DRY-RUN] manifest_pages={len(pages)} negative_controls={n_nc}")

    # 1. Verify NC abstention guard never triggers BoN-4
    nc_pass1 = CandidateEval(
        name="pass1", toks=[], hyp_toks=[], hit_eos=True, mean_logprob=-0.01,
        emitted_sys=0, sys_count_pred=0.05, parse_ok=True, rust_compile_ok=True,
        n_notes=0, r_meter=1.0, n_interior_bars=0, repeat_ratio=0.0,
        consec_rest_bars=0, rest_bar_frac=0.0, loop_detected=False,
        decode_warnings_total=0, is_empty_abstention=True, used_dewarp=True,
    )
    trig_nc, reasons_nc = check_hard_failure_triggers(nc_pass1, cfg)
    assert not trig_nc, f"NC abstention guard failed: {reasons_nc}"

    # 2. Verify hard-failure trigger + anti-simplification floor + hysteresis
    bad_pass1 = CandidateEval(
        name="pass1", toks=["4c"], hyp_toks=["4c"], hit_eos=False, mean_logprob=-0.25,
        emitted_sys=2, sys_count_pred=4.0, parse_ok=True, rust_compile_ok=False,
        n_notes=40, r_meter=0.50, n_interior_bars=6, repeat_ratio=0.10,
        consec_rest_bars=0, rest_bar_frac=0.0, loop_detected=False,
        decode_warnings_total=2, is_empty_abstention=False, used_dewarp=True,
    )
    trig_bad, reasons_bad = check_hard_failure_triggers(bad_pass1, cfg)
    assert trig_bad and "no_eos" in reasons_bad and "parse_or_compile_fail" in reasons_bad

    hack_short = CandidateEval(
        name="bon_1", toks=["4c"], hyp_toks=["4c"], hit_eos=True, mean_logprob=-0.05,
        emitted_sys=1, sys_count_pred=4.0, parse_ok=True, rust_compile_ok=True,
        n_notes=5, r_meter=1.0, n_interior_bars=2, repeat_ratio=0.0,
        consec_rest_bars=0, rest_bar_frac=0.0, loop_detected=False,
        decode_warnings_total=0, is_empty_abstention=False, used_dewarp=True,
    )
    good_bon = CandidateEval(
        name="bon_2", toks=["4c"], hyp_toks=["4c"], hit_eos=True, mean_logprob=-0.12,
        emitted_sys=4, sys_count_pred=4.0, parse_ok=True, rust_compile_ok=True,
        n_notes=42, r_meter=0.95, n_interior_bars=8, repeat_ratio=0.0,
        consec_rest_bars=0, rest_bar_frac=0.0, loop_detected=False,
        decode_warnings_total=0, is_empty_abstention=False, used_dewarp=True,
    )
    winner, swapped = select_winner(bad_pass1, [hack_short, good_bon], cfg)
    assert hack_short.anti_simplification_penalized, "Anti-simplification floor did not penalize short hack"
    assert swapped and winner.name == "bon_2", f"Unexpected winner: {winner.name} swapped={swapped}"

    print(
        f"[EXP-INF-04 DRY-RUN] self-test PASS | nc_guard=OK | "
        f"pass1_score={bad_pass1.score:.3f} hack_score={hack_short.score:.3f} "
        f"winner={winner.name}({winner.score:.3f}) swapped={swapped}"
    )
    print(f"[EXP-INF-04 DRY-RUN] kill_gates={json.dumps(cfg['kill_gates'])}")
    return 0


# ---------------------------------------------------------------------------
# Full GPU execution loop (Local RTX 4080 SUPER, BF16, --no-cudnn)
# ---------------------------------------------------------------------------


def run_gpu_eval(
    cfg: Mapping[str, Any],
    ckpt: Path,
    manifest: Path,
    out_dir: Path,
    *,
    limit_pages: int = 0,
    resume: bool = True,
) -> int:
    import torch
    from PIL import Image

    import eval_uni_northstar_infer as ns_infer
    import eval_uni_suite31 as E
    import preprocess_dewarp
    import uni_omr
    from dual_verifier import find_assembly_serialize_bin

    # Mandatory Windows RTX 4080 SUPER guardrail (33x cuDNN 9.10 slowdown prevention)
    torch.backends.cudnn.enabled = not bool(cfg["platform"].get("no_cudnn", True))
    use_bf16 = bool(cfg["platform"].get("bf16", True))
    device = torch.device("cuda")

    rust_bin = find_assembly_serialize_bin()
    rust_avail = bool(rust_bin and rust_bin.exists())
    if cfg["kill_gates"].get("require_rust_pages_eq_n_pages", True) and not rust_avail:
        raise RuntimeError("Rust assembly-serialize binary not found; refusing Python fallback.")

    model, m_cfg, meta = E.load_uni_checkpoint(str(ckpt), device)
    assert len(meta["missing_keys"]) == 0, f"Checkpoint missing keys: {meta['missing_keys']}"
    bos_id, _, eos_id, pad_id, _, _ = E._vocab_spec(int(m_cfg.vocab_size))

    dec_cfg = cfg["decode"]
    dec_args = SimpleNamespace(
        max_len=int(dec_cfg["max_len"]),
        use_grammar=bool(dec_cfg["use_grammar"]),
        strict_grammar=bool(dec_cfg["strict_grammar"]),
        use_mtp_spec=bool(dec_cfg["use_mtp_spec"]),
        suppress_early_eos=bool(dec_cfg["suppress_early_eos"]),
        eos_penalty=float(dec_cfg["eos_penalty"]),
        eos_min_sys_gap=int(dec_cfg["eos_min_sys_gap"]),
        eos_min_tokens_per_sys=int(dec_cfg["eos_min_tokens_per_sys"]),
        all_rest_gate=False,
        all_rest_max_bars=3,
        max_consec_rest_bars=int(dec_cfg["max_consec_rest_bars"]),
        all_rest_penalty=10.0,
        max_sys_overrun=None,
        soft_sys_overrun_penalty=0.0,
        max_staves_per_measure=None,
        max_in_sys_measure_repeat=int(dec_cfg["max_in_sys_measure_repeat"]),
        raw_decode=False,
    )

    m_data = json.loads(manifest.read_text(encoding="utf-8"))
    pages = list(m_data["pages"])
    if limit_pages > 0:
        pages = pages[:limit_pages]

    xml_dir = out_dir / "musicxml"
    xml_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "page_cache.jsonl"
    summary_path = out_dir / "inf04_summary.json"

    cached_rows: Dict[str, Dict[str, Any]] = {}
    if resume and cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached_rows[str(rec["page_id"])] = rec

    stop_requested = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    def _flush_summary() -> None:
        rows = list(cached_rows.values())
        n_done = len(rows)
        n_trig = sum(1 for r in rows if r.get("triggered"))
        n_swap = sum(1 for r in rows if r.get("swapped"))
        cdr_rows = [r for r in rows if str(r.get("stratum", "")).upper() == "CDR"]
        cdr_trig_rate = (
            sum(1 for r in cdr_rows if r.get("triggered")) / float(len(cdr_rows))
            if cdr_rows
            else 0.0
        )
        p1_lat = [float(r["pass1_sec"]) for r in rows if "pass1_sec" in r]
        tot_lat = [float(r["total_sec"]) for r in rows if "total_sec" in r]
        med_p1 = statistics.median(p1_lat) if p1_lat else 0.0
        med_tot = statistics.median(tot_lat) if tot_lat else 0.0
        med_overhead = ((med_tot - med_p1) / med_p1) if med_p1 > 0 else 0.0
        _atomic_write_json(
            summary_path,
            {
                "exp_id": cfg["exp_id"],
                "ckpt": str(ckpt),
                "manifest": str(manifest),
                "n_total_pages": len(pages),
                "n_completed_pages": n_done,
                "n_triggered": n_trig,
                "trigger_rate": round(n_trig / float(max(1, n_done)), 4),
                "n_swapped": n_swap,
                "clean_cdr_trigger_rate": round(cdr_trig_rate, 4),
                "median_pass1_sec": round(med_p1, 4),
                "median_total_sec": round(med_tot, 4),
                "median_latency_overhead": round(med_overhead, 4),
                "rust_bin": str(rust_bin),
                "kill_gates": cfg["kill_gates"],
            },
        )

    last_flush = time.monotonic()
    flush_every_sec = float(cfg["checkpointing"].get("flush_every_minutes", 5.0)) * 60.0
    flush_every_pages = int(cfg["checkpointing"].get("flush_every_pages", 10))
    bon_cfg = cfg["bon"]

    for idx, rec in enumerate(pages, 1):
        if stop_requested:
            print("[EXP-INF-04] Signal received; flushing checkpoint and exiting cleanly.", flush=True)
            break
        pid = str(rec["page_id"])
        out_xml = xml_dir / f"{pid}.musicxml"
        if resume and pid in cached_rows and out_xml.is_file():
            continue

        t_page0 = time.perf_counter()
        with Image.open(rec["image_path"]) as raw_im:
            raw_rgb = raw_im.convert("RGB")
        if bool(dec_cfg.get("pass1_oemer_dewarp", True)):
            p1_rgb, _ = preprocess_dewarp.oemer_staffline_vertical_dewarp(raw_rgb)
            p1_used_dewarp = True
        else:
            p1_rgb = raw_rgb
            p1_used_dewarp = False

        p1_pil = uni_omr._resize_fullpage_pil(
            p1_rgb,
            int(dec_cfg["max_dim"]),
            min_max_dim=int(dec_cfg["min_max_dim"]),
        )
        p1_raw = ns_infer._decode_view_candidate(
            view_name="pass1",
            pil_im=p1_pil,
            model=model,
            cfg=m_cfg,
            dec_args=dec_args,
            device=device,
            eos_id=eos_id,
            all_rest_gate=False,
            compute_logprob=True,
        )
        t_p1 = time.perf_counter() - t_page0

        p1_eval = _evaluate_candidate_tokens(
            name="pass1",
            toks_clean=p1_raw["toks"],
            hyp_toks=p1_raw["hyp_toks"],
            hit_eos=bool(p1_raw["hit_eos"]),
            mean_logprob=float(p1_raw["mean_logprob"] if p1_raw["mean_logprob"] is not None else -1.0),
            sys_count_pred=p1_raw.get("sys_count_pred"),
            used_dewarp=p1_used_dewarp,
            rust_avail=rust_avail,
            cfg=cfg,
        )
        should_trig, trig_reasons = check_hard_failure_triggers(p1_eval, cfg)
        winner = p1_eval
        swapped = False
        cand_summaries: List[Dict[str, Any]] = []

        if should_trig:
            extra_cands: List[CandidateEval] = []
            img_t = uni_omr._pil_to_chw_tensor(p1_pil).unsqueeze(0).to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.no_grad():
                mem, _, router_info = model.encode_image(img_t, return_aux=False)
            coord_feat = router_info.get("coord_feat") if isinstance(router_info, dict) else None
            del img_t

            n_bon = int(bon_cfg.get("n_samples", 4))
            seeds = list(bon_cfg.get("seeds", [101, 202, 303, 404]))[:n_bon]
            bon_max_len = int(dec_cfg["max_len"])
            if p1_eval.sys_count_pred is not None and float(p1_eval.sys_count_pred) >= 1.0:
                bon_max_len = min(bon_max_len, max(1024, int(round(float(p1_eval.sys_count_pred) * 480.0))))
            else:
                bon_max_len = min(bon_max_len, 2048)
            for b_i, seed in enumerate(seeds, 1):
                seq_ids, mean_lp, text_spans_b = _sample_from_memory(
                    model,
                    mem,
                    max_len=bon_max_len,
                    temperature=float(bon_cfg.get("temperature", 0.70)),
                    top_p=float(bon_cfg.get("top_p", 0.92)),
                    seed=int(seed),
                    bos_id=bos_id,
                    eos_id=eos_id,
                    pad_id=pad_id,
                    vocab_size=int(m_cfg.vocab_size),
                    use_bf16=use_bf16,
                    coord_feat=coord_feat,
                    use_grammar=bool(dec_cfg.get("use_grammar", True)),
                    strict_grammar=bool(dec_cfg.get("strict_grammar", False)),
                    dec_args=dec_args,
                    sys_count_pred=p1_eval.sys_count_pred,
                )
                hit_eos_b = eos_id in seq_ids[1:]
                toks_b = E.decode_uni_compat(
                    seq_ids,
                    vocab_size=int(m_cfg.vocab_size),
                    skip_special=True,
                    text_spans=text_spans_b,
                )
                if not hit_eos_b:
                    toks_b = E.trim_truncated_tokens(toks_b, vocab_size=int(m_cfg.vocab_size))
                toks_b = E.truncate_duplicate_trailing_systems(toks_b)
                hyp_b, _ = E.stitch_uni_tokens(toks_b, skip_dup_sys_trunc=False)
                extra_cands.append(
                    _evaluate_candidate_tokens(
                        name=f"bon_{b_i}",
                        toks_clean=toks_b,
                        hyp_toks=hyp_b,
                        hit_eos=hit_eos_b,
                        mean_logprob=mean_lp,
                        sys_count_pred=p1_eval.sys_count_pred,
                        used_dewarp=p1_used_dewarp,
                        rust_avail=rust_avail,
                        cfg=cfg,
                    )
                )
            del mem

            if bool(bon_cfg.get("include_gated_dewarp_alt", True)) and p1_used_dewarp:
                alt_pil = uni_omr._resize_fullpage_pil(
                    raw_rgb,
                    int(dec_cfg["max_dim"]),
                    min_max_dim=int(dec_cfg["min_max_dim"]),
                )
                alt_raw = ns_infer._decode_view_candidate(
                    view_name="gated_no_dewarp",
                    pil_im=alt_pil,
                    model=model,
                    cfg=m_cfg,
                    dec_args=dec_args,
                    device=device,
                    eos_id=eos_id,
                    all_rest_gate=False,
                    compute_logprob=True,
                )
                extra_cands.append(
                    _evaluate_candidate_tokens(
                        name="gated_no_dewarp",
                        toks_clean=alt_raw["toks"],
                        hyp_toks=alt_raw["hyp_toks"],
                        hit_eos=bool(alt_raw["hit_eos"]),
                        mean_logprob=float(alt_raw["mean_logprob"] if alt_raw["mean_logprob"] is not None else -1.0),
                        sys_count_pred=alt_raw.get("sys_count_pred", p1_eval.sys_count_pred),
                        used_dewarp=False,
                        rust_avail=rust_avail,
                        cfg=cfg,
                    )
                )

            winner, swapped = select_winner(p1_eval, extra_cands, cfg)
            cand_summaries = [
                {
                    "name": c.name,
                    "score": c.score,
                    "rust_ok": c.rust_compile_ok,
                    "eos": c.hit_eos,
                    "r_meter": round(c.r_meter, 3),
                    "sys": c.emitted_sys,
                    "notes": c.n_notes,
                    "anti_simp": c.anti_simplification_penalized,
                }
                for c in [p1_eval, *extra_cands]
            ]

        # Atomic MusicXML export
        if winner.is_empty_abstention:
            _atomic_write_text(out_xml, ns_infer.EMPTY_VALID_MUSICXML)
            export_status = "ok-empty-abstain"
        elif winner.xml_text and winner.xml_text.strip():
            _atomic_write_text(out_xml, winner.xml_text)
            export_status = "ok-rust"
        else:
            export_status = ns_infer.export_page_musicxml(
                winner.hyp_toks, out_xml, rust_avail=rust_avail
            )

        t_tot = time.perf_counter() - t_page0
        row = {
            "page_id": pid,
            "stratum": rec.get("stratum", ""),
            "is_negative_control": bool(rec.get("is_negative_control", False)),
            "triggered": bool(should_trig),
            "trigger_reasons": trig_reasons,
            "swapped": bool(swapped),
            "winner": winner.name,
            "pass1_score": p1_eval.score,
            "winner_score": winner.score,
            "export_status": export_status,
            "pass1_sec": round(t_p1, 4),
            "total_sec": round(t_tot, 4),
            "candidates": cand_summaries,
        }
        cached_rows[pid] = row
        with cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        if (idx % flush_every_pages == 0) or (time.monotonic() - last_flush >= flush_every_sec):
            _flush_summary()
            last_flush = time.monotonic()
            print(
                f"[EXP-INF-04] {idx}/{len(pages)} pid={pid} trig={should_trig} "
                f"swap={swapped} winner={winner.name} t={t_tot:.2f}s",
                flush=True,
            )

    _flush_summary()
    print(f"[EXP-INF-04] DONE. Summary written to {summary_path}", flush=True)
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="EXP-INF-04 Selective BoN-4 + Rust Verifier Runner")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--limit-pages", type=int, default=0)
    ap.add_argument("--resume", action="store_true", default=False)
    ap.add_argument("--dry-run", action="store_true", default=False)
    ap.add_argument("--music-lm-ckpt", type=Path, default=None)
    ap.add_argument("--music-lm-weight", type=float, default=0.0)
    ap.add_argument("--music-lm-tau-floor", type=float, default=4.5)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    ckpt = args.ckpt or Path(cfg["baseline_ckpt"])
    manifest = args.manifest or Path(cfg["manifest"])
    out_dir = args.out_dir or Path(cfg["out_dir"])

    if args.dry_run:
        return run_dry_run(cfg, ckpt, manifest, out_dir)
    return run_gpu_eval(
        cfg,
        ckpt,
        manifest,
        out_dir,
        limit_pages=int(args.limit_pages),
        resume=bool(args.resume),
    )


if __name__ == "__main__":
    raise SystemExit(main())

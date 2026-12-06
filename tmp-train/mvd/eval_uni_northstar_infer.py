"""Decode NorthStar dev-v1 pages (117) with a UniOMR v2 checkpoint -> per-page MusicXML.

Mirrors the milestone-watch recipe: max-dim 1536, max-len 4096, grammar +
MTP-spec decoding, suppress-early-eos, oemer dewarp, bf16, cuDNN off; bekern -> MusicXML via
``dual_verifier.bekern_to_musicxml`` (Rust binary when present, else the
python fallback — per-page status tag records which).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Sequence, Tuple

import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from PIL import Image

import bekern_full
import decode_flags
import eval_northstar_runner as ns_runner
import eval_uni_suite31 as E
import preprocess_dewarp
import struct_mbr
import uni_omr
from dual_verifier import (
    bekern_to_musicxml,
    bekern_to_musicxml_fallback,
    find_assembly_serialize_bin,
)

EMPTY_VALID_MUSICXML = ns_runner.EMPTY_VALID_MUSICXML

_ABSTENTION_SPECIAL_TOKENS = frozenset(
    {
        "<bos>",
        "<eos>",
        "<pad>",
        "<sys>",
        "<schema:v1>",
        "<schema:v2a>",
        "<schema:full>",
    }
)


def is_empty_abstention(tokens: Sequence[str]) -> bool:
    """Return True when decoded tokens contain no musical content (clean abstention).

    Strips special/structural tags (``<bos>``, ``<eos>``, ``<pad>``, ``<sys>``,
    ``<schema:*>``) and whitespace. Any note, rest, bar-rest, barline, header,
    or Layer 0/1/2/3 tag (e.g. ``<multirest>``, ``<part>``, ``<harm>``) counts
    as non-empty so rest-only or structural hallucinations are NOT masked as
    abstention.
    """
    for tok in tokens:
        t = str(tok).strip()
        if not t:
            continue
        if t in _ABSTENTION_SPECIAL_TOKENS:
            continue
        return False
    return True


def export_page_musicxml(
    hyp_toks: Sequence[str],
    out_xml: Path,
    *,
    rust_avail: bool,
    exporter: Optional[Callable[[Sequence[str]], Optional[str]]] = None,
    export_info: Optional[Dict[str, Any]] = None,
) -> str:
    """Export one page's decoded beKern tokens to MusicXML on disk.

    Clean empty-beKern abstentions write ``EMPTY_VALID_MUSICXML`` (valid
    MusicXML 3.1 with 0 notes and 0 measures) and return ``"ok-empty-abstain"``
    so negative-control pages are scored conclusively rather than marked
    ``missing`` / ``INCONCLUSIVE``.

    When using the default exporter with ``rust_avail=True``, calls Rust
    strictly (``use_fallback=False``) first and only falls back to Python
    (returning ``"ok-py-fallback"``) if Rust fails — never mislabeling a
    Python fallback as ``"ok-rust"``.

    When ``export_info`` is provided, populates ``decode_warnings`` and
    ``rust_empty_after_lenient`` from ``assembly-serialize --lenient`` stderr.
    """
    if export_info is not None:
        export_info["decode_warnings"] = {
            "malformed_headers": 0,
            "unclosed_spans": 0,
            "orphan_closers": 0,
            "skipped_tokens": 0,
        }
        export_info["rust_empty_after_lenient"] = False
    if is_empty_abstention(hyp_toks):
        out_xml.write_text(EMPTY_VALID_MUSICXML, encoding="utf-8")
        return "ok-empty-abstain"
    if exporter is not None:
        xml_text = exporter(hyp_toks)
        if xml_text and xml_text.strip():
            out_xml.write_text(xml_text, encoding="utf-8")
            return "ok-rust" if rust_avail else "ok-py-fallback"
        return "fail"
    if rust_avail:
        w_info: Dict[str, Any] = {}
        xml_text = bekern_to_musicxml(hyp_toks, use_fallback=False, warnings_out=w_info)
        if export_info is not None:
            export_info["decode_warnings"] = dict(w_info.get("decode_warnings") or export_info["decode_warnings"])
            export_info["rust_empty_after_lenient"] = bool(w_info.get("rust_empty_after_lenient", False))
        if xml_text and xml_text.strip():
            out_xml.write_text(xml_text, encoding="utf-8")
            return "ok-rust"
    xml_text = bekern_to_musicxml_fallback(hyp_toks)
    if xml_text and xml_text.strip():
        out_xml.write_text(xml_text, encoding="utf-8")
        return "ok-py-fallback"
    return "fail"


def resolve_max_sys_overrun(raw: Optional[int]) -> Optional[int]:
    """Normalize ``--max-sys-overrun``: ``None`` or ``< 0`` disables the guard."""
    if raw is None:
        return None
    val = int(raw)
    return None if val < 0 else val


@contextlib.contextmanager
def override_eval_max_mem_tokens(
    model: Any,
    cfg: Any,
    max_mem_tokens: Optional[int],
) -> Iterator[None]:
    """Temporarily override ``cfg.max_mem_tokens``, ``model.cfg.max_mem_tokens``,
    and the model router's ``max_mem_tokens`` budget during eval.

    When ``max_mem_tokens`` is ``None`` or ``<= 0``, cleanly no-ops and keeps
    the checkpoint's original values.
    """
    if max_mem_tokens is None or int(max_mem_tokens) <= 0:
        yield
        return
    val = int(max_mem_tokens)
    saved: list[Tuple[Any, int]] = []
    seen_ids: set[int] = set()
    for obj in (cfg, getattr(model, "cfg", None)):
        if obj is not None and id(obj) not in seen_ids and hasattr(obj, "max_mem_tokens"):
            seen_ids.add(id(obj))
            saved.append((obj, int(getattr(obj, "max_mem_tokens"))))
    with E.override_max_mem_tokens(model, val):
        for obj, _ in saved:
            setattr(obj, "max_mem_tokens", val)
        try:
            yield
        finally:
            for obj, orig in saved:
                setattr(obj, "max_mem_tokens", orig)


@contextlib.contextmanager
def override_eval_mode_gate_thresh(
    model: Any,
    cfg: Any,
    mode_gate_thresh: Optional[float],
) -> Iterator[None]:
    """Temporarily override ``cfg.mode_gate_conf_thresh`` and ``model.cfg.mode_gate_conf_thresh`` during eval.

    When ``mode_gate_thresh`` is ``None``, cleanly no-ops and keeps the
    checkpoint's original value. Values like ``0.0`` are valid overrides
    (disabling ``text_mode_gate`` masking).
    """
    if mode_gate_thresh is None:
        yield
        return
    val = float(mode_gate_thresh)
    saved: list[Tuple[Any, bool, Any]] = []
    seen_ids: set[int] = set()
    for obj in (cfg, getattr(model, "cfg", None)):
        if obj is not None and id(obj) not in seen_ids:
            seen_ids.add(id(obj))
            had_attr = hasattr(obj, "mode_gate_conf_thresh")
            saved.append((obj, had_attr, getattr(obj, "mode_gate_conf_thresh", None)))
    for obj, _, _ in saved:
        setattr(obj, "mode_gate_conf_thresh", val)
    try:
        yield
    finally:
        for obj, had_attr, orig in saved:
            if had_attr:
                setattr(obj, "mode_gate_conf_thresh", orig)
            else:
                delattr(obj, "mode_gate_conf_thresh")


def build_ns_flags_summary(
    page_flags: Mapping[str, Mapping[str, Any]],
    *,
    n_pages: int,
    n_ok_rust: int,
    n_ok_empty: int,
    n_ok_py: int,
    n_fail: int,
    max_len: int,
    mbr_enabled: bool = False,
    mbr_triggered_count: Optional[int] = None,
    mbr_swapped_count: Optional[int] = None,
    max_sys_overrun: Optional[int] = None,
    max_mem_tokens: Optional[int] = None,
    mode_gate_thresh: Optional[float] = None,
) -> Dict[str, Any]:
    """Build ``ns_infer_flags.json`` payload with explicit unreferenced rest-bar note."""
    summ = decode_flags.summarize_flags(
        [{"p_" + k: v for k, v in f.items()} for f in page_flags.values()], "p_"
    )
    rest_bar_hyp_total = sum(int(f.get("rest_bar_hyp", 0) or 0) for f in page_flags.values())
    if mbr_triggered_count is None:
        mbr_triggered_count = sum(1 for f in page_flags.values() if f.get("mbr_triggered"))
    if mbr_swapped_count is None:
        mbr_swapped_count = sum(1 for f in page_flags.values() if f.get("mbr_swapped"))
    flat_legacy_header_count = sum(1 for f in page_flags.values() if f.get("flat_legacy_header"))
    schema_v1_count = sum(1 for f in page_flags.values() if f.get("schema_v1"))
    schema_v2a_count = sum(1 for f in page_flags.values() if f.get("schema_v2a"))
    rust_empty_after_lenient_count = sum(
        1 for f in page_flags.values() if f.get("rust_empty_after_lenient")
    )
    dw_keys = ("malformed_headers", "unclosed_spans", "orphan_closers", "skipped_tokens")
    decode_warnings_totals = {k: 0 for k in dw_keys}
    decode_warnings_pages_count = 0
    for f in page_flags.values():
        dw = f.get("decode_warnings")
        if isinstance(dw, Mapping):
            any_w = False
            for k in dw_keys:
                v = int(dw.get(k, 0) or 0)
                decode_warnings_totals[k] += v
                if v > 0:
                    any_w = True
            if any_w:
                decode_warnings_pages_count += 1
    summ.update(
        {
            "n_pages": int(n_pages),
            "rust": int(n_ok_rust),
            "empty_abstain": int(n_ok_empty),
            "py_fallback": int(n_ok_py),
            "fail": int(n_fail),
            "max_len": int(max_len),
            "max_sys_overrun": max_sys_overrun,
            "max_mem_tokens": max_mem_tokens,
            "mode_gate_thresh": mode_gate_thresh,
            "flat_legacy_header_count": int(flat_legacy_header_count),
            "schema_v1_count": int(schema_v1_count),
            "schema_v2a_count": int(schema_v2a_count),
            "rust_empty_after_lenient_count": int(rust_empty_after_lenient_count),
            "decode_warnings_totals": decode_warnings_totals,
            "decode_warnings_pages_count": int(decode_warnings_pages_count),
            "struct_mbr_enabled": bool(mbr_enabled),
            "mbr_triggered_count": int(mbr_triggered_count),
            "mbr_swapped_count": int(mbr_swapped_count),
            # NorthStar has no beKern GT reference; rest_bar_excess == raw rest_bar_hyp.
            "rest_bar_hyp_unreferenced": rest_bar_hyp_total,
            "rest_bar_hyp_total": rest_bar_hyp_total,
            "rest_bar_excess_unreferenced": True,
            "pages": dict(page_flags),
        }
    )
    return summ


def build_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="UniOMR NorthStar inference to MusicXML")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--max-dim", type=int, default=1536)
    ap.add_argument(
        "--min-max-dim",
        type=int,
        default=1280,
        help="Upscale floor for low-res pages (max(W, H) < min_max_dim upscaled via LANCZOS, capped at --max-dim; default: 1280; pass 0 to disable).",
    )
    ap.add_argument(
        "--area-budget",
        action="store_true",
        default=False,
        help="Opt-in aspect-preserving pixel-area scaling (area <= max_dim^2, long edge <= --area-budget-max-edge). Default OFF for bit-identical legacy baselines.",
    )
    ap.add_argument(
        "--area-budget-max-edge",
        type=int,
        default=2048,
        help="Long-edge ceiling when --area-budget is enabled (default: 2048).",
    )
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument(
        "--max-mem-tokens",
        type=int,
        default=None,
        help="Temporarily override model.cfg.max_mem_tokens and router.max_mem_tokens at eval time (default: None = keep checkpoint value).",
    )
    ap.add_argument(
        "--mode-gate-thresh",
        type=float,
        default=None,
        help="Temporarily override cfg.mode_gate_conf_thresh at eval time (default: None = keep checkpoint value; e.g. 0.0 disables text_mode_gate masking).",
    )
    ap.add_argument("--limit-pages", type=int, default=0)
    ap.add_argument(
        "--suppress-early-eos",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    ap.add_argument("--eos-penalty", type=float, default=8.0)
    ap.add_argument("--eos-min-sys-gap", type=int, default=2)
    ap.add_argument("--eos-min-tokens-per-sys", type=int, default=180)
    ap.add_argument("--all-rest-gate", action="store_true", default=False)
    ap.add_argument("--all-rest-max-bars", type=int, default=3)
    ap.add_argument(
        "--max-consec-rest-bars",
        type=int,
        default=8,
        help="Max consecutive pure-rest / bar-rest measures before breaking into <sys>/<eos> (default: 8; 0 = disabled).",
    )
    ap.add_argument("--all-rest-penalty", type=float, default=10.0)
    ap.add_argument(
        "--max-sys-overrun",
        type=int,
        default=None,
        help="Opt-in cap on emitted systems at round(sys_pred) + N (default: None = disabled; pass >=0 to enable or -1 to disable).",
    )
    ap.add_argument(
        "--soft-sys-overrun-penalty",
        type=float,
        default=0.0,
        help="Opt-in Learn23-01 soft <sys> penalty once emitted_systems >= round(sys_count_pred) + 1 when sys_count_pred >= 1.5 (default: 0.0 = off).",
    )
    ap.add_argument("--max-staves-per-measure", type=int, default=None)
    ap.add_argument(
        "--max-in-sys-measure-repeat",
        type=int,
        default=3,
        help="In-system 1-bar/2-bar identical measure-loop breaker threshold (default: 3; 0 = disabled).",
    )
    ap.add_argument(
        "--struct-mbr",
        action="store_true",
        default=False,
        help="Enable confidence-gated multi-contrast x multi-scale structural-MBR reranking.",
    )
    ap.add_argument(
        "--mbr-views",
        type=str,
        default=None,
        help="Comma-separated extra MBR view names (default: hires; also supports bg_flat, clahe).",
    )
    ap.add_argument(
        "--router-eval-thr",
        type=float,
        default=None,
        help=(
            "Explicit eval saliency threshold override for InkTokenRouterV2 "
            "(default: None = respect checkpoint cfg.saliency_thr with no silent 0.15 clamp)."
        ),
    )
    ap.add_argument(
        "--crop-dark-borders",
        "--auto-crop-dark-borders",
        dest="crop_dark_borders",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-10 Phase A edge-connected dark-border cropper (auto-skips clean pages).",
    )
    ap.add_argument(
        "--auto-bg-flat",
        dest="auto_bg_flat",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-10 Phase A auto-triggered illumination flattening (bgR > 0.25 or dyn < 0.55; NO-OP on clean pages).",
    )
    ap.add_argument(
        "--dewarp-2d-3band",
        "--dewarp-2d",
        dest="dewarp_2d_3band",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-10 Phase A 3-band 2D bilinear staff-grid dewarp (replaces 1D dewarp; auto-skips flat pages).",
    )
    ap.add_argument(
        "--router-percentile-border-thr",
        "--percentile-border-gate",
        dest="router_percentile_border_thr",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-10 Phase A percentile-relative InkTokenRouter border threshold (0.35 * p75_interior).",
    )
    ap.add_argument(
        "--bar-kv-rewind",
        dest="bar_kv_rewind",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-06 bar-level verifier-triggered past_kvs rewind + local beam (default: False).",
    )
    ap.add_argument(
        "--bar-kv-rewind-max-per-page",
        "--rewind-max-per-page",
        dest="bar_kv_rewind_max_per_page",
        type=int,
        default=3,
        help="Max bar-level KV rewinds allowed per page (EXP-V3-06 default: 3).",
    )
    ap.add_argument(
        "--bar-kv-rewind-beam",
        "--rewind-beam-k",
        dest="bar_kv_rewind_beam",
        type=int,
        default=4,
        help="Local bar beam width for EXP-V3-06 KV rewind (default: 4).",
    )
    ap.add_argument(
        "--bar-kv-rewind-max-bar-toks",
        "--rewind-max-bar-toks",
        dest="bar_kv_rewind_max_bar_toks",
        type=int,
        default=64,
        help="Max tokens per rewound bar beam (EXP-V3-06 default: 64).",
    )
    ap.add_argument(
        "--bar-kv-rewind-visual-kl",
        dest="bar_kv_rewind_visual_kl",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-06 Trigger B per-measure Visual-KL silent-hallucination rewind (default: False).",
    )
    ap.add_argument(
        "--rewind-visual-kl-thr",
        dest="rewind_visual_kl_thr",
        type=float,
        default=None,
        help="Explicit Visual-KL threshold in nats for EXP-V3-06 (0.0 disables Trigger B; >0 enables Trigger B).",
    )
    ap.add_argument(
        "--raw-decode",
        action="store_true",
        default=False,
        help=(
            "Zero-heuristic eval mode: disables ALL DecodeGuardConfig logit overrides, "
            "truncate_duplicate_trailing_systems, oemer dewarp, min_max_dim upscaling, "
            "struct_mbr, mode_gate_thresh (sets 0.0), and UTF-8 text cycle breakers, leaving pure model + syntactic FSA only."
        ),
    )
    return ap.parse_args(argv)


def _decode_view_candidate(
    *,
    view_name: str,
    pil_im: Image.Image,
    model: Any,
    cfg: Any,
    dec_args: Any,
    device: torch.device,
    eos_id: int,
    all_rest_gate: bool,
    compute_logprob: bool,
) -> Dict[str, Any]:
    """Decode one prepared PIL view and return a structured candidate record."""
    img_t = uni_omr._pil_to_chw_tensor(pil_im).unsqueeze(0).to(device)
    aux_out: Dict[str, Any] = {}
    seq, mtp_stats, _, mean_lp = E._decode_single_view(
        model=model,
        cfg=cfg,
        img_t=img_t,
        args=dec_args,
        device=device,
        use_bf16=True,
        beam_size=1,
        beam_length_penalty=0.6,
        measure_beam_size=1,
        measure_beam_cap=4,
        measure_beam_lp=2.0,
        measure_beam_max_window=64,
        compute_logprob=bool(compute_logprob),
        ilms_alpha=0.0,
        ilms_conf_thr=0.85,
        mem_blank=None,
        aux_out=aux_out,
    )
    seq_ids = seq[0].detach().cpu().tolist()
    del img_t, seq
    toks = E.decode_uni_compat(
        seq_ids,
        vocab_size=int(cfg.vocab_size),
        skip_special=True,
        text_spans=aux_out.get("text_spans"),
    )
    hit_eos = eos_id in seq_ids[1:]
    if not hit_eos:
        toks = E.trim_truncated_tokens(toks, vocab_size=int(cfg.vocab_size))
    if all_rest_gate:
        toks, _ = decode_flags.filter_all_rest_systems(toks)
    skip_dup_trunc = bool(getattr(dec_args, "raw_decode", False))
    toks_clean = list(toks) if skip_dup_trunc else E.truncate_duplicate_trailing_systems(toks)
    hyp_toks, _ = E.stitch_uni_tokens(toks_clean, skip_dup_sys_trunc=skip_dup_trunc)
    # No reference bekern on NorthStar: only no_eos/rest-bar are measurable.
    pf = decode_flags.decode_flags(hit_eos=hit_eos, hyp_toks=hyp_toks)
    pf["rest_bar_hyp_unreferenced"] = int(pf.get("rest_bar_hyp", 0) or 0)
    pf["rest_bar_excess_unreferenced"] = True
    mtp_acc = (
        float(mtp_stats["acceptance_rate"])
        if isinstance(mtp_stats, dict) and mtp_stats.get("acceptance_rate") is not None
        else None
    )
    return {
        "view": view_name,
        "toks": toks_clean,
        "hyp_toks": hyp_toks,
        "hit_eos": hit_eos,
        "mean_logprob": mean_lp,
        "mtp_acc": mtp_acc,
        "sys_count_pred": aux_out.get("sys_count_pred"),
        "rewind_telemetry": aux_out.get("rewind_telemetry"),
        "emitted_sys": struct_mbr.count_emitted_systems(toks_clean),
        "rest_bar_excess": int(pf.get("rest_bar_excess", 0) or 0),
        "rest_bar_excess_unreferenced": True,
        "pf": pf,
    }


def main() -> int:
    args = build_args()
    E.apply_raw_decode_overrides(args)
    torch.backends.cudnn.enabled = False
    device = torch.device("cuda")
    model, cfg, meta = E.load_uni_checkpoint(args.ckpt, device)
    E.apply_raw_decode_overrides(args, model=model)
    is_bekern_full = bool(getattr(cfg, "bekern_full", False)) or bekern_full.is_bekern_full_vocab_size(int(cfg.vocab_size))
    max_sys_overrun = resolve_max_sys_overrun(args.max_sys_overrun)
    max_mem_tokens_override = (
        int(args.max_mem_tokens)
        if args.max_mem_tokens is not None and int(args.max_mem_tokens) > 0
        else None
    )
    mode_gate_thresh_override = (
        float(args.mode_gate_thresh)
        if args.mode_gate_thresh is not None
        else None
    )
    router_eval_thr_override = (
        float(args.router_eval_thr)
        if getattr(args, "router_eval_thr", None) is not None
        else None
    )
    _router_obj = E._get_model_router(model)
    _active_rthr = (
        router_eval_thr_override
        if router_eval_thr_override is not None
        else (
            float(getattr(_router_obj, "active_eval_saliency_thr", getattr(_router_obj, "saliency_thr", 0.05)))
            if _router_obj is not None
            else None
        )
    )
    mbr_view_names: Tuple[str, ...] = (
        tuple(v.strip() for v in str(args.mbr_views).split(",") if v.strip())
        if args.mbr_views
        else struct_mbr.DEFAULT_MBR_VIEWS
    )
    print(
        f"[ns-infer] arch={meta['arch']} step={meta.get('step')} "
        f"vocab_size={int(cfg.vocab_size)} bekern_full={is_bekern_full} "
        f"missing={len(meta['missing_keys'])} max_sys_overrun={max_sys_overrun} "
        f"max_mem_tokens={max_mem_tokens_override if max_mem_tokens_override is not None else getattr(cfg, 'max_mem_tokens', None)} "
        f"mode_gate_thresh={mode_gate_thresh_override if mode_gate_thresh_override is not None else getattr(cfg, 'mode_gate_conf_thresh', None)} "
        f"router_eval_thr={_active_rthr} raw_decode={bool(getattr(args, 'raw_decode', False))}",
        flush=True,
    )
    dec_args = SimpleNamespace(
        max_len=int(args.max_len),
        use_grammar=True,
        strict_grammar=False,
        use_mtp_spec=True,
        suppress_early_eos=bool(args.suppress_early_eos),
        eos_penalty=float(args.eos_penalty),
        eos_min_sys_gap=int(args.eos_min_sys_gap),
        eos_min_tokens_per_sys=int(args.eos_min_tokens_per_sys),
        all_rest_gate=bool(args.all_rest_gate),
        all_rest_max_bars=int(args.all_rest_max_bars),
        max_consec_rest_bars=int(args.max_consec_rest_bars),
        all_rest_penalty=float(args.all_rest_penalty),
        max_sys_overrun=max_sys_overrun,
        soft_sys_overrun_penalty=float(args.soft_sys_overrun_penalty),
        max_staves_per_measure=args.max_staves_per_measure,
        max_in_sys_measure_repeat=int(args.max_in_sys_measure_repeat),
        raw_decode=bool(getattr(args, "raw_decode", False)),
        bar_kv_rewind=bool(getattr(args, "bar_kv_rewind", False)),
        bar_kv_rewind_max_per_page=int(getattr(args, "bar_kv_rewind_max_per_page", 3) or 3),
        bar_kv_rewind_beam=int(getattr(args, "bar_kv_rewind_beam", 4) or 4),
        bar_kv_rewind_max_bar_toks=int(getattr(args, "bar_kv_rewind_max_bar_toks", 64) or 64),
        bar_kv_rewind_visual_kl=bool(getattr(args, "bar_kv_rewind_visual_kl", False)),
        rewind_visual_kl_thr=getattr(args, "rewind_visual_kl_thr", None),
    )
    _, _, eos_id, _, _, _ = E._vocab_spec(int(cfg.vocab_size))
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    pages = manifest["pages"]
    if int(args.limit_pages) > 0:
        pages = pages[: int(args.limit_pages)]
    pred_dir = Path(args.pred_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)
    n_ok_rust = n_ok_empty = n_ok_py = n_fail = 0
    page_flags: dict = {}
    _prev = pred_dir / "ns_infer_flags.json"
    if _prev.is_file():  # resumed run: keep flags of already-decoded pages
        page_flags.update(json.loads(_prev.read_text(encoding="utf-8")).get("pages", {}))
    rust_bin = find_assembly_serialize_bin()
    rust_avail = rust_bin is not None and rust_bin.exists()
    print(f"[ns-infer] rust bin: {rust_bin if rust_avail else 'absent (python fallback)'}", flush=True)
    use_struct_mbr = bool(args.struct_mbr)
    use_crop_dark_borders = bool(getattr(args, "crop_dark_borders", False))
    use_auto_bg_flat = bool(getattr(args, "auto_bg_flat", False))
    use_dewarp_2d_3band = bool(getattr(args, "dewarp_2d_3band", False))
    use_router_pbt = bool(getattr(args, "router_percentile_border_thr", False))
    t0 = time.perf_counter()
    with (
        override_eval_max_mem_tokens(model, cfg, max_mem_tokens_override),
        override_eval_mode_gate_thresh(model, cfg, mode_gate_thresh_override),
        E.override_router_eval_thr(model, router_eval_thr_override),
        E.override_router_percentile_border_thr(model, use_router_pbt),
    ):
        for i, rec in enumerate(pages, 1):
            pid = rec["page_id"]
            out_xml = pred_dir / f"{pid}.musicxml"
            if out_xml.is_file():
                continue
            with Image.open(rec["image_path"]) as raw_im:
                work_rgb = raw_im.convert("RGB")
            pre_meta: Dict[str, Any] = {}
            if not bool(getattr(args, "raw_decode", False)):
                if use_crop_dark_borders:
                    work_rgb, cb_meta = preprocess_dewarp.crop_dark_borders(
                        work_rgb, percentile_thr=use_router_pbt
                    )
                    pre_meta["crop_dark_borders"] = cb_meta
                if use_auto_bg_flat:
                    work_rgb, bgf_meta = struct_mbr.auto_bg_flat_rgb(work_rgb)
                    pre_meta["auto_bg_flat"] = bgf_meta
                if use_dewarp_2d_3band:
                    work_rgb, dw2_meta = preprocess_dewarp.oemer_staffline_2d_bilinear_dewarp(work_rgb)
                    pre_meta["dewarp_2d_3band"] = dw2_meta
                else:
                    work_rgb, _ = preprocess_dewarp.oemer_staffline_vertical_dewarp(work_rgb)
            pil_im = uni_omr._resize_fullpage_pil(
                work_rgb,
                int(args.max_dim),
                min_max_dim=int(args.min_max_dim),
                area_budget=bool(getattr(args, "area_budget", False)),
                max_edge=int(getattr(args, "area_budget_max_edge", 2048) or 2048),
            )
            pass1_cand = _decode_view_candidate(
                view_name="orig",
                pil_im=pil_im,
                model=model,
                cfg=cfg,
                dec_args=dec_args,
                device=device,
                eos_id=eos_id,
                all_rest_gate=bool(args.all_rest_gate),
                compute_logprob=use_struct_mbr,
            )
            toks_clean = pass1_cand["toks"]
            pf = dict(pass1_cand["pf"])
            if pre_meta:
                pf["pre_meta"] = pre_meta
            if pass1_cand.get("rewind_telemetry") is not None:
                pf["rewind_telemetry"] = pass1_cand["rewind_telemetry"]
            if pass1_cand.get("sys_count_pred") is not None:
                pf["sys_count_pred"] = round(float(pass1_cand["sys_count_pred"]), 4)
            pf["flat_legacy_header"] = bool(
                "<schema:full>" in toks_clean and "<staff-def>" not in toks_clean
            )
            pf["schema_v1"] = bool("<schema:v1>" in toks_clean)
            pf["schema_v2a"] = bool("<schema:v2a>" in toks_clean or "<schema:v2>" in toks_clean)
            if use_struct_mbr:
                if struct_mbr.should_trigger_struct_mbr(
                    pass1_cand, rest_bar_excess_unreferenced=True
                ):
                    extra_views = struct_mbr.generate_mbr_views(
                        work_rgb,
                        base_max_dim=int(args.max_dim),
                        view_names=mbr_view_names,
                    )
                    candidates = [pass1_cand]
                    for view in extra_views:
                        candidates.append(
                            _decode_view_candidate(
                                view_name=str(view["name"]),
                                pil_im=view["image"],
                                model=model,
                                cfg=cfg,
                                dec_args=dec_args,
                                device=device,
                                eos_id=eos_id,
                                all_rest_gate=bool(args.all_rest_gate),
                                compute_logprob=True,
                            )
                        )
                    winner = struct_mbr.select_best_mbr_candidate(candidates)
                    toks_clean = winner["toks"]
                    pf = dict(winner["pf"])
                    if pass1_cand.get("sys_count_pred") is not None:
                        pf["sys_count_pred"] = round(float(pass1_cand["sys_count_pred"]), 4)
                    pf["flat_legacy_header"] = bool(
                        "<schema:full>" in toks_clean and "<staff-def>" not in toks_clean
                    )
                    pf["schema_v1"] = bool("<schema:v1>" in toks_clean)
                    pf["schema_v2a"] = bool(
                        "<schema:v2a>" in toks_clean or "<schema:v2>" in toks_clean
                    )
                    pf["mbr_triggered"] = True
                    pf["mbr_swapped"] = bool(winner["mbr_swapped"])
                    pf["mbr_selected_view"] = str(winner.get("view", "orig"))
                    pf["mbr_score"] = round(float(winner["mbr_score"]), 4)
                else:
                    pf["mbr_triggered"] = False
                    pf["mbr_swapped"] = False
                    pf["mbr_selected_view"] = "orig"
            # Pass pre-stitched toks_clean (with <sys> intact) so _prepare_bekern_and_breaks
            # accurately injects <print new-system="yes"/> and preserves bekern-full <sys> anchors.
            exp_info: Dict[str, Any] = {}
            tag = export_page_musicxml(
                toks_clean, out_xml, rust_avail=rust_avail, export_info=exp_info
            )
            pf["decode_warnings"] = exp_info.get(
                "decode_warnings",
                {
                    "malformed_headers": 0,
                    "unclosed_spans": 0,
                    "orphan_closers": 0,
                    "skipped_tokens": 0,
                },
            )
            pf["rust_empty_after_lenient"] = bool(
                exp_info.get("rust_empty_after_lenient", False)
            )
            page_flags[pid] = pf
            if tag == "ok-rust":
                n_ok_rust += 1
            elif tag == "ok-empty-abstain":
                n_ok_empty += 1
            elif tag == "ok-py-fallback":
                n_ok_py += 1
            else:
                n_fail += 1
            if i % 20 == 0 or i == len(pages):
                print(f"[ns-infer] {i}/{len(pages)} pages decoded ({pid}, {tag})", flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    dt = time.perf_counter() - t0
    summ = build_ns_flags_summary(
        page_flags,
        n_pages=len(pages),
        n_ok_rust=n_ok_rust,
        n_ok_empty=n_ok_empty,
        n_ok_py=n_ok_py,
        n_fail=n_fail,
        max_len=int(args.max_len),
        mbr_enabled=use_struct_mbr,
        max_sys_overrun=max_sys_overrun,
        max_mem_tokens=max_mem_tokens_override,
        mode_gate_thresh=mode_gate_thresh_override,
    )
    (pred_dir / "ns_infer_flags.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    mbr_msg = (
        f" mbr_triggered={summ['mbr_triggered_count']} mbr_swapped={summ['mbr_swapped_count']}"
        if use_struct_mbr
        else ""
    )
    print(
        f"[ns-infer] decode flags: truncated={summ['truncated_count']} no_eos={summ['no_eos_count']} "
        f"rest_bar_hyp_unreferenced={summ['rest_bar_hyp_unreferenced']}{mbr_msg}",
        flush=True,
    )
    if n_ok_py:
        print(f"[ns-infer] WARNING: {n_ok_py} pages used the python fallback exporter", flush=True)
    print(
        f"[ns-infer] DONE {len(pages)} pages in {dt:.1f}s "
        f"(rust={n_ok_rust}, empty-abstain={n_ok_empty}, py-fallback={n_ok_py}, fail={n_fail}) -> {pred_dir}",
        flush=True,
    )
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run UniOMR on all labelled real-HW training pages and diagnose the bottom 10%.

Evaluates every page in ``real_hw_train_inventory.jsonl`` using ``eval_uni_suite31``'s
exact ``generate_mtp_spec`` + FSA grammar + ``oemer_staffline_vertical_dewarp`` +
``bf16`` + ``--no-cudnn`` pipeline, writes ``--resume``-safe per-page scores to
``scores.jsonl``, generates ``bottom10_summary.json``, and renders 4x3 labeled
thumbnail contact sheets (``bottom10_sheet_01.jpg``, ...) for visual inspection.

Usage (RTX 4080 SUPER):
    .\\.venv\\Scripts\\python.exe -u tmp-train/mvd/diagnose_real_hw_train.py \\
        --ckpt D:\\tmp\\exp_l1_grpo_rlvr\\step_000400.pt \\
        --inventory D:\\tmp\\real_hw_train_diag\\real_hw_train_inventory.jsonl \\
        --out-dir D:\\tmp\\real_hw_train_diag \\
        --max-dim 1536 --max-len 3584 --bf16 --no-cudnn --resume
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_uni_suite31 as ev  # noqa: E402
import grammar  # noqa: E402
import preprocess_dewarp  # noqa: E402
import uni_omr  # noqa: E402


DEFAULT_CKPT = r"D:\tmp\exp_l1_grpo_rlvr\step_000400.pt"
DEFAULT_INVENTORY = r"D:\tmp\real_hw_train_diag\real_hw_train_inventory.jsonl"
DEFAULT_OUT_DIR = r"D:\tmp\real_hw_train_diag"


# ---------------------------------------------------------------------------
# Token / Bar / Staff helpers
# ---------------------------------------------------------------------------

def load_ref_systems(bekern_paths: Sequence[str]) -> List[List[str]]:
    """Read per-system bekern files into token lists."""
    systems: List[List[str]] = []
    for p in bekern_paths:
        txt = Path(p).read_text(encoding="utf-8").strip()
        toks = txt.split() if txt else []
        if toks:
            systems.append(toks)
    return systems


def split_raw_systems(toks: Sequence[str]) -> List[List[str]]:
    """Split a raw full-page token sequence on ``<sys>``."""
    chunks: List[List[str]] = []
    cur: List[str] = []
    for t in toks:
        if t == uni_omr.SYS_TOKEN:
            if cur:
                chunks.append(cur)
                cur = []
        else:
            cur.append(t)
    if cur:
        chunks.append(cur)
    return chunks


def count_staves_in_system(sys_toks: Sequence[str]) -> int:
    """Estimate number of staves in one bekern system from header clefs or ``<staff>``."""
    header_clefs = 0
    for t in sys_toks:
        if t.startswith("voice-") or t in grammar.BAR_LIKES:
            break
        if t.startswith("clef-"):
            header_clefs += 1
    if header_clefs > 0:
        return header_clefs
    # Fallback: count <staff> separators in first measure
    first_bar_staff = 0
    for t in sys_toks:
        if t in grammar.BAR_LIKES:
            break
        if t == "<staff>":
            first_bar_staff += 1
    return max(1, first_bar_staff + 1) if sys_toks else 0


def estimate_page_staves(systems: Sequence[Sequence[str]]) -> int:
    """Return median/mode staves-per-system across systems (0 if empty)."""
    if not systems:
        return 0
    counts = [count_staves_in_system(s) for s in systems if s]
    if not counts:
        return 0
    return Counter(counts).most_common(1)[0][0]


def split_bars(toks: Sequence[str]) -> List[Tuple[str, ...]]:
    """Split a stitched page token sequence into canonical bar tuples."""
    bars: List[Tuple[str, ...]] = []
    cur: List[str] = []
    for t in toks:
        if t in grammar.BAR_LIKES:
            if cur:
                bars.append(tuple(cur))
                cur = []
        else:
            cur.append(t)
    if cur:
        bars.append(tuple(cur))
    return bars


def compute_bar_f1(ref_toks: Sequence[str], hyp_toks: Sequence[str]) -> float:
    """Compute multiset exact-bar F1 between reference and hypothesis page tokens."""
    ref_bars = split_bars(ref_toks)
    hyp_bars = split_bars(hyp_toks)
    if not ref_bars and not hyp_bars:
        return 1.0
    if not ref_bars or not hyp_bars:
        return 0.0
    rc = Counter(ref_bars)
    hc = Counter(hyp_bars)
    inter = sum((rc & hc).values())
    if inter == 0:
        return 0.0
    prec = inter / len(hyp_bars)
    rec = inter / len(ref_bars)
    return 2.0 * prec * rec / (prec + rec)


# ---------------------------------------------------------------------------
# Failure-mode tagging & summary aggregation
# ---------------------------------------------------------------------------

def tag_failure_modes(row: Dict[str, Any]) -> List[str]:
    """Attach concise diagnostic tags explaining why a page scored poorly."""
    tags: List[str] = []
    if row.get("error"):
        tags.append("runtime_error")
        return tags
    if not row.get("hit_eos", True):
        tags.append("no_eos_trunc")
    hr = row.get("hr_ratio")
    if hr is not None:
        if hr < 0.50:
            tags.append("severe_undergen")
        elif hr < 0.75:
            tags.append("undergen")
        elif hr > 1.50:
            tags.append("overgen_or_loop")
    ps = row.get("pred_sys", 0)
    rs = row.get("ref_sys", 0)
    if rs > 0 and ps != rs:
        if ps < rs:
            tags.append("missed_systems")
        else:
            tags.append("extra_systems")
    pst = row.get("pred_staves", 0)
    rst = row.get("ref_staves", 0)
    if rst > 0 and pst != rst:
        tags.append("staff_mismatch")
    if row.get("tok_lcs", 1.0) < 0.25:
        tags.append("very_low_lcs")
    if (row.get("tok_f1", 0.0) - row.get("tok_lcs", 0.0)) > 0.25:
        tags.append("order_or_align_shift")
    return tags


def _percentile(sorted_vals: Sequence[float], q: float) -> Optional[float]:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(float(sorted_vals[0]), 6)
    idx = (len(sorted_vals) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(float(sorted_vals[lo]), 6)
    val = sorted_vals[lo] * (hi - idx) + sorted_vals[hi] * (idx - lo)
    return round(float(val), 6)


def _metric_stats(vals: Sequence[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return {"mean": None, "median": None, "p10": None, "p25": None, "p75": None, "p90": None}
    sv = sorted(float(v) for v in vals)
    return {
        "mean": round(sum(sv) / len(sv), 6),
        "median": round(statistics.median(sv), 6),
        "p10": _percentile(sv, 0.10),
        "p25": _percentile(sv, 0.25),
        "p75": _percentile(sv, 0.75),
        "p90": _percentile(sv, 0.90),
    }


def build_bottom10_summary(
    rows: Sequence[Dict[str, Any]],
    ckpt: str,
    bottom_pct: float = 10.0,
    config_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Sort ascending by (tok_lcs, tok_f1), extract bottom N%, and summarize."""
    valid_rows = list(rows)
    valid_rows.sort(key=lambda r: (float(r.get("tok_lcs", 0.0)), float(r.get("tok_f1", 0.0)), str(r.get("page_id", ""))))
    n_total = len(valid_rows)
    n_bottom = max(1, int(math.ceil(n_total * (bottom_pct / 100.0)))) if n_total > 0 else 0
    bottom_rows = valid_rows[:n_bottom]
    bottom_ids = {r["page_id"] for r in bottom_rows}

    def _group_stats(key_fn) -> Dict[str, Any]:
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in valid_rows:
            groups[str(key_fn(r))].append(r)
        out: Dict[str, Any] = {}
        for gname, grows in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            b_cnt = sum(1 for r in grows if r["page_id"] in bottom_ids)
            share_in_group = b_cnt / max(1, len(grows))
            share_of_bottom = b_cnt / max(1, n_bottom)
            enrichment = share_in_group / max(1e-9, (n_bottom / max(1, n_total)))
            out[gname] = {
                "count": len(grows),
                "bottom10_count": b_cnt,
                "bottom10_rate_in_group": round(share_in_group, 4),
                "share_of_bottom10": round(share_of_bottom, 4),
                "enrichment_vs_overall": round(enrichment, 3),
                "mean_tok_lcs": round(sum(float(r.get("tok_lcs", 0.0)) for r in grows) / len(grows), 4),
                "median_tok_lcs": round(statistics.median(float(r.get("tok_lcs", 0.0)) for r in grows), 4),
                "mean_tok_f1": round(sum(float(r.get("tok_f1", 0.0)) for r in grows) / len(grows), 4),
                "mean_bar_f1": round(sum(float(r.get("bar_f1", 0.0)) for r in grows) / len(grows), 4),
                "mean_hr_ratio": round(sum(float(r.get("hr_ratio", 0.0)) for r in grows) / len(grows), 4),
                "eos_rate": round(sum(1 for r in grows if r.get("hit_eos")) / len(grows), 4),
            }
        return out

    tag_counts: Counter[str] = Counter()
    enriched_bottom: List[Dict[str, Any]] = []
    for rank, r in enumerate(bottom_rows, start=1):
        tags = tag_failure_modes(r)
        for t in tags:
            tag_counts[t] += 1
        rec = dict(r)
        rec["bottom_rank"] = rank
        rec["failure_tags"] = tags
        enriched_bottom.append(rec)

    summary = {
        "ckpt": ckpt,
        "config": config_meta or {},
        "total_pages": n_total,
        "bottom_pct": bottom_pct,
        "n_bottom10": n_bottom,
        "bottom10_tok_lcs_cutoff": round(float(bottom_rows[-1].get("tok_lcs", 0.0)), 6) if bottom_rows else None,
        "overall_stats": {
            "tok_lcs": _metric_stats([float(r.get("tok_lcs", 0.0)) for r in valid_rows]),
            "tok_f1": _metric_stats([float(r.get("tok_f1", 0.0)) for r in valid_rows]),
            "tok_ser": _metric_stats([float(r.get("tok_ser", 1.0)) for r in valid_rows]),
            "bar_f1": _metric_stats([float(r.get("bar_f1", 0.0)) for r in valid_rows]),
            "hr_ratio": _metric_stats([float(r.get("hr_ratio", 0.0)) for r in valid_rows]),
            "hit_eos_rate": round(sum(1 for r in valid_rows if r.get("hit_eos")) / max(1, n_total), 4),
            "error_count": sum(1 for r in valid_rows if r.get("error")),
        },
        "by_bucket": _group_stats(lambda r: r.get("bucket", "unknown")),
        "by_manifest_group": _group_stats(lambda r: r.get("manifest_group", "unknown")),
        "by_source": _group_stats(lambda r: r.get("source", "unknown")),
        "bottom10_failure_tags": dict(tag_counts.most_common()),
        "bottom10_pages": enriched_bottom,
    }
    return summary, enriched_bottom


# ---------------------------------------------------------------------------
# Contact-sheet renderer (4x3 labeled grids)
# ---------------------------------------------------------------------------

def _load_font(size: int) -> ImageFont.ImageFont:
    for cand in (
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\DejaVuSansMono.ttf",
    ):
        if os.path.exists(cand):
            try:
                return ImageFont.truetype(cand, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_contact_sheets(
    bottom_rows: Sequence[Dict[str, Any]],
    out_dir: Path,
    cols: int = 4,
    rows_per_sheet: int = 3,
    tile_w: int = 480,
    tile_h: int = 640,
) -> List[Path]:
    """Render 4x3 thumbnail contact sheets with diagnostic headers on each tile."""
    per_sheet = max(1, cols * rows_per_sheet)
    header_h = 84
    pad = 8
    body_w = tile_w - 2 * pad
    body_h = tile_h - header_h - 2 * pad
    font_lg = _load_font(16)
    font_sm = _load_font(14)

    sheet_paths: List[Path] = []
    n_sheets = max(1, int(math.ceil(len(bottom_rows) / per_sheet))) if bottom_rows else 0

    for s_idx in range(n_sheets):
        chunk = bottom_rows[s_idx * per_sheet : (s_idx + 1) * per_sheet]
        canvas = Image.new("RGB", (cols * tile_w, rows_per_sheet * tile_h), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)

        for local_idx, rec in enumerate(chunk):
            r_idx = local_idx // cols
            c_idx = local_idx % cols
            x0 = c_idx * tile_w
            y0 = r_idx * tile_h

            # Tile border and header background
            draw.rectangle([x0 + 1, y0 + 1, x0 + tile_w - 2, y0 + tile_h - 2], outline=(70, 74, 84), width=1)
            lcs = float(rec.get("tok_lcs", 0.0))
            hdr_bg = (90, 28, 28) if lcs < 0.20 else ((92, 58, 20) if lcs < 0.45 else (34, 52, 74))
            draw.rectangle([x0 + 2, y0 + 2, x0 + tile_w - 3, y0 + header_h], fill=hdr_bg)

            rank = rec.get("bottom_rank", s_idx * per_sheet + local_idx + 1)
            mgrp = str(rec.get("manifest_group") or rec.get("source") or "")[:18]
            pid = str(rec.get("page_id", ""))
            if len(pid) > 34:
                pid = pid[:16] + ".." + pid[-16:]

            line1 = f"#{rank:02d} [{mgrp}] {pid}"
            line2 = (
                f"LCS={lcs:.3f} F1={float(rec.get('tok_f1', 0.0)):.3f} "
                f"Bar={float(rec.get('bar_f1', 0.0)):.3f} H/R={float(rec.get('hr_ratio', 0.0)):.2f}"
            )
            eos_ch = "Y" if rec.get("hit_eos") else "N"
            tags_s = ",".join(rec.get("failure_tags", [])[:2])
            line3 = (
                f"sys={rec.get('pred_sys', 0)}/{rec.get('ref_sys', 0)} "
                f"stf={rec.get('pred_staves', 0)}/{rec.get('ref_staves', 0)} "
                f"EOS={eos_ch} {tags_s}"
            )

            draw.text((x0 + 8, y0 + 6), line1[:56], fill=(255, 255, 255), font=font_lg)
            draw.text((x0 + 8, y0 + 30), line2[:58], fill=(255, 232, 160), font=font_sm)
            draw.text((x0 + 8, y0 + 54), line3[:58], fill=(205, 225, 255), font=font_sm)

            img_path = rec.get("image", "")
            try:
                with Image.open(img_path) as raw_im:
                    thumb = ImageOps.exif_transpose(raw_im).convert("RGB")
                thumb = ImageOps.contain(thumb, (body_w, body_h), Image.Resampling.LANCZOS)
                px = x0 + pad + (body_w - thumb.width) // 2
                py = y0 + header_h + pad + (body_h - thumb.height) // 2
                canvas.paste(thumb, (px, py))
            except Exception as exc:  # noqa: BLE001
                draw.text((x0 + 16, y0 + header_h + 24), f"IMG ERR: {str(exc)[:42]}", fill=(255, 120, 120), font=font_sm)

            rec["contact_sheet"] = f"bottom10_sheet_{s_idx + 1:02d}.jpg"
            rec["contact_tile"] = f"r{r_idx + 1}c{c_idx + 1}"

        out_path = out_dir / f"bottom10_sheet_{s_idx + 1:02d}.jpg"
        canvas.save(out_path, format="JPEG", quality=88, optimize=True)
        sheet_paths.append(out_path)

    return sheet_paths


# ---------------------------------------------------------------------------
# Main inference loop
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Diagnose UniOMR on all labelled real-HW training pages.")
    p.add_argument("--ckpt", type=str, default=DEFAULT_CKPT, help="UniOMR checkpoint path.")
    p.add_argument("--inventory", type=str, default=DEFAULT_INVENTORY, help="Input real-HW JSONL inventory.")
    p.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR, help="Output directory for scores, summary, contact sheets.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-dim", type=int, default=1536)
    p.add_argument("--max-len", type=int, default=3584)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--no-cudnn", action="store_true", default=True)
    p.add_argument("--use-grammar", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--strict-grammar", action="store_true", default=False)
    p.add_argument("--use-mtp-spec", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--oemer-dewarp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--aniso-patch-merger", action="store_true", default=False)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--limit", type=int, default=None, help="Optional cap on number of pages to evaluate.")
    p.add_argument("--bottom-pct", type=float, default=10.0)
    p.add_argument("--sheet-cols", type=int, default=4)
    p.add_argument("--sheet-rows", type=int, default=3)
    p.add_argument("--summarize-only", action="store_true", default=False, help="Skip GPU inference; rebuild summary & contact sheets from scores.jsonl.")
    p.add_argument("--cpu-dry-run", action="store_true", default=False, help="1-page CPU smoke test (max_dim=384, max_len=16, no CUDA).")
    return p


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.cpu_dry_run:
        args.device = "cpu"
        args.bf16 = False
        args.limit = 1 if args.limit is None else min(int(args.limit), 1)
        args.max_dim = min(int(args.max_dim), 384)
        args.max_len = min(int(args.max_len), 16)
        args.resume = False

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores_path = out_dir / "scores.jsonl"
    summary_path = out_dir / "bottom10_summary.json"

    if not args.summarize_only:
        if args.no_cudnn:
            torch.backends.cudnn.enabled = False
        device = torch.device(args.device)
        use_bf16 = bool(args.bf16 and device.type == "cuda")

        inv_rows = load_jsonl(Path(args.inventory))
        if args.limit is not None:
            inv_rows = inv_rows[: int(args.limit)]

        done_ids: set[str] = set()
        if args.resume and scores_path.exists():
            for existing in load_jsonl(scores_path):
                pid = existing.get("page_id")
                if pid:
                    done_ids.add(str(pid))
            print(f"[resume] Loaded {len(done_ids)} already-scored pages from {scores_path}", flush=True)
        elif scores_path.exists() and not args.resume:
            scores_path.unlink()

        todo_rows = [r for r in inv_rows if str(r["page_id"]) not in done_ids]
        print(
            f"[diagnose_real_hw_train] ckpt={args.ckpt} | device={device} | bf16={use_bf16} | "
            f"no_cudnn={args.no_cudnn} | grammar={args.use_grammar} | mtp_spec={args.use_mtp_spec} | "
            f"dewarp={args.oemer_dewarp} | max_dim={args.max_dim} | max_len={args.max_len} | "
            f"todo={len(todo_rows)}/{len(inv_rows)}",
            flush=True,
        )

        if todo_rows:
            model, cfg, ckpt_meta = ev.load_uni_checkpoint(
                args.ckpt,
                device=device,
                aniso_patch_merger=bool(args.aniso_patch_merger),
            )
            _, _, eos_id, _, _, _ = ev._vocab_spec(int(cfg.vocab_size))
            print(
                f"[model] Loaded arch={ckpt_meta['arch']} step={ckpt_meta['step']} vocab={cfg.vocab_size}",
                flush=True,
            )

            # Build minimal Namespace compatible with eval_uni_suite31._decode_single_view
            dec_args = argparse.Namespace(
                max_len=int(args.max_len),
                use_grammar=bool(args.use_grammar),
                strict_grammar=bool(args.strict_grammar),
                use_mtp_spec=bool(args.use_mtp_spec),
            )

            t_start = time.perf_counter()
            with scores_path.open("a", encoding="utf-8") as fout:
                for idx, item in enumerate(todo_rows, start=1):
                    pid = str(item["page_id"])
                    img_path = str(item["image"])
                    rec: Dict[str, Any] = {
                        "page_id": pid,
                        "image": img_path,
                        "source": item.get("source", ""),
                        "domain": item.get("domain", ""),
                        "manifest_group": item.get("manifest_group", ""),
                        "bucket": item.get("bucket", ""),
                        "archive": item.get("archive", ""),
                        "era_bucket": item.get("era_bucket", ""),
                        "error": None,
                    }
                    try:
                        ref_systems = load_ref_systems(item["bekerns"])
                        ref_raw_toks: List[str] = []
                        for s_i, s_toks in enumerate(ref_systems):
                            if s_i > 0:
                                ref_raw_toks.append(uni_omr.SYS_TOKEN)
                            ref_raw_toks.extend(s_toks)
                        ref_page_toks, ref_sys = ev.stitch_uni_tokens(ref_raw_toks)
                        ref_staves = estimate_page_staves(ref_systems)

                        with Image.open(img_path) as raw_im:
                            work_rgb = ImageOps.exif_transpose(raw_im).convert("RGB")
                        img_w, img_h = work_rgb.size
                        dewarp_applied = False
                        if args.oemer_dewarp:
                            work_rgb, dw_meta = preprocess_dewarp.oemer_staffline_vertical_dewarp(work_rgb)
                            dewarp_applied = bool(dw_meta.get("dewarp_applied", dw_meta.get("applied", False)))

                        pil_im = uni_omr._resize_fullpage_pil(work_rgb, int(args.max_dim))
                        img_t = uni_omr._pil_to_chw_tensor(pil_im).unsqueeze(0).to(device)

                        decode_aux_out: Dict[str, Any] = {}
                        seq, mtp_stats, elapsed, _ = ev._decode_single_view(
                            model=model,
                            cfg=cfg,
                            img_t=img_t,
                            args=dec_args,
                            device=device,
                            use_bf16=use_bf16,
                            beam_size=1,
                            beam_length_penalty=0.6,
                            measure_beam_size=1,
                            compute_logprob=False,
                            aux_out=decode_aux_out,
                        )
                        seq_ids = seq[0].detach().cpu().tolist()
                        pred_raw_toks = ev.decode_uni_compat(
                            seq_ids,
                            vocab_size=int(cfg.vocab_size),
                            skip_special=True,
                            text_spans=decode_aux_out.get("text_spans"),
                        )
                        hit_eos = eos_id in seq_ids[1:]
                        if not hit_eos:
                            pred_raw_toks = ev.trim_truncated_tokens(
                                pred_raw_toks, vocab_size=int(cfg.vocab_size)
                            )
                        pred_systems = split_raw_systems(pred_raw_toks)
                        pred_staves = estimate_page_staves(pred_systems)
                        hyp_page_toks, pred_sys = ev.stitch_uni_tokens(pred_raw_toks)

                        tok_edits = uni_omr.levenshtein_distance(ref_page_toks, hyp_page_toks)
                        tok_ser = tok_edits / max(1, len(ref_page_toks))
                        _, _, tok_f1 = uni_omr.compute_token_f1(ref_page_toks, hyp_page_toks)
                        tok_lcs = ev.compute_token_lcs_f1(ref_page_toks, hyp_page_toks)
                        bar_f1 = compute_bar_f1(ref_page_toks, hyp_page_toks)
                        hr_ratio = len(hyp_page_toks) / max(1, len(ref_page_toks))
                        mtp_acc = (
                            round(float(mtp_stats["acceptance_rate"]), 4)
                            if isinstance(mtp_stats, dict) and "acceptance_rate" in mtp_stats
                            else None
                        )
                        n_gen = max(1, len(pred_raw_toks) + 1)

                        rec.update({
                            "tok_f1": round(float(tok_f1), 6),
                            "tok_lcs": round(float(tok_lcs), 6),
                            "tok_ser": round(float(tok_ser), 6),
                            "bar_f1": round(float(bar_f1), 6),
                            "hr_ratio": round(float(hr_ratio), 4),
                            "n_ref_toks": len(ref_page_toks),
                            "n_pred_toks": len(hyp_page_toks),
                            "pred_sys": int(pred_sys),
                            "ref_sys": int(ref_sys),
                            "pred_staves": int(pred_staves),
                            "ref_staves": int(ref_staves),
                            "mtp_acc": mtp_acc,
                            "hit_eos": bool(hit_eos),
                            "img_w": int(img_w),
                            "img_h": int(img_h),
                            "dewarp_applied": bool(dewarp_applied),
                            "elapsed_secs": round(float(elapsed), 4),
                            "tok_per_sec": round(n_gen / max(1e-6, float(elapsed)), 2),
                            "pred_head20": " ".join(hyp_page_toks[:20]),
                            "ref_head20": " ".join(ref_page_toks[:20]),
                        })
                    except Exception as exc:  # noqa: BLE001
                        rec.update({
                            "tok_f1": 0.0,
                            "tok_lcs": 0.0,
                            "tok_ser": 1.0,
                            "bar_f1": 0.0,
                            "hr_ratio": 0.0,
                            "pred_sys": 0,
                            "ref_sys": 0,
                            "pred_staves": 0,
                            "ref_staves": 0,
                            "mtp_acc": None,
                            "hit_eos": False,
                            "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                        })

                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()

                    if idx == 1 or idx % 10 == 0 or idx == len(todo_rows):
                        dt = time.perf_counter() - t_start
                        rate = idx / max(1e-6, dt)
                        eta_m = (len(todo_rows) - idx) / max(1e-6, rate) / 60.0
                        print(
                            f"[{idx:03d}/{len(todo_rows):03d}] {pid[:34]:34s} "
                            f"LCS={rec['tok_lcs']:.3f} F1={rec['tok_f1']:.3f} Bar={rec['bar_f1']:.3f} "
                            f"H/R={rec['hr_ratio']:.2f} sys={rec['pred_sys']}/{rec['ref_sys']} "
                            f"stf={rec['pred_staves']}/{rec['ref_staves']} EOS={'Y' if rec['hit_eos'] else 'N'} "
                            f"({rec.get('elapsed_secs', 0.0):.2f}s | ETA {eta_m:.1f}m)",
                            flush=True,
                        )

    # Summarize & render bottom-10% contact sheets
    all_scores = load_jsonl(scores_path)
    if not all_scores:
        print(f"[warn] No scored pages found in {scores_path}", flush=True)
        return 1

    # Deduplicate by page_id keeping latest entry if scores.jsonl was appended across reruns
    dedup_map: Dict[str, Dict[str, Any]] = {}
    for r in all_scores:
        dedup_map[str(r["page_id"])] = r
    final_scores = list(dedup_map.values())

    config_meta = {
        "max_dim": int(args.max_dim),
        "max_len": int(args.max_len),
        "bf16": bool(args.bf16),
        "no_cudnn": bool(args.no_cudnn),
        "use_grammar": bool(args.use_grammar),
        "strict_grammar": bool(args.strict_grammar),
        "use_mtp_spec": bool(args.use_mtp_spec),
        "oemer_dewarp": bool(args.oemer_dewarp),
    }
    summary, enriched_bottom = build_bottom10_summary(
        final_scores,
        ckpt=args.ckpt,
        bottom_pct=float(args.bottom_pct),
        config_meta=config_meta,
    )
    sheet_paths = render_contact_sheets(
        enriched_bottom,
        out_dir=out_dir,
        cols=int(args.sheet_cols),
        rows_per_sheet=int(args.sheet_rows),
    )
    summary["contact_sheets"] = [str(p) for p in sheet_paths]
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ov = summary["overall_stats"]
    print(
        f"\n[DONE] Scored {summary['total_pages']} real-HW pages | "
        f"Overall TokLCS mean={ov['tok_lcs']['mean']:.4f} median={ov['tok_lcs']['median']:.4f} "
        f"p10={ov['tok_lcs']['p10']:.4f} | TokF1 mean={ov['tok_f1']['mean']:.4f} | "
        f"BarF1 mean={ov['bar_f1']['mean']:.4f} | EOS={ov['hit_eos_rate']:.3f}",
        flush=True,
    )
    print(
        f"[BOTTOM {args.bottom_pct:g}%] n={summary['n_bottom10']} (TokLCS <= {summary['bottom10_tok_lcs_cutoff']:.4f}) | "
        f"tags={summary['bottom10_failure_tags']} | sheets={len(sheet_paths)}",
        flush=True,
    )
    print(f"[OUTPUTS] {scores_path} | {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

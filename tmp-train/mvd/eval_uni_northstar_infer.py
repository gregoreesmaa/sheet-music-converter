"""Decode NorthStar dev-v1 pages (117) with a UniOMR v2 checkpoint -> per-page MusicXML.

Mirrors the milestone-watch recipe: max-dim 1536, max-len 3584, grammar +
MTP-spec decoding, oemer dewarp, bf16, cuDNN off; bekern -> MusicXML via
``dual_verifier.bekern_to_musicxml`` (Rust binary when present, else the
python fallback — per-page status tag records which).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from PIL import Image

import decode_flags
import eval_uni_suite31 as E
import preprocess_dewarp
import uni_omr
from dual_verifier import bekern_to_musicxml, find_assembly_serialize_bin


def build_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="UniOMR NorthStar inference to MusicXML")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--max-dim", type=int, default=1536)
    ap.add_argument("--max-len", type=int, default=3584)
    ap.add_argument("--limit-pages", type=int, default=0)
    ap.add_argument("--suppress-early-eos", action="store_true", default=False)
    ap.add_argument("--eos-penalty", type=float, default=8.0)
    ap.add_argument("--eos-min-sys-gap", type=int, default=2)
    ap.add_argument("--eos-min-tokens-per-sys", type=int, default=180)
    ap.add_argument("--all-rest-gate", action="store_true", default=False)
    ap.add_argument("--all-rest-max-bars", type=int, default=3)
    ap.add_argument("--max-consec-rest-bars", type=int, default=4)
    ap.add_argument("--all-rest-penalty", type=float, default=10.0)
    return ap.parse_args()


def main() -> int:
    args = build_args()
    torch.backends.cudnn.enabled = False
    device = torch.device("cuda")
    model, cfg, meta = E.load_uni_checkpoint(args.ckpt, device)
    print(
        f"[ns-infer] arch={meta['arch']} step={meta.get('step')} "
        f"missing={len(meta['missing_keys'])}",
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
    )
    _, _, eos_id, _, _, _ = E._vocab_spec(int(cfg.vocab_size))
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    pages = manifest["pages"]
    if int(args.limit_pages) > 0:
        pages = pages[: int(args.limit_pages)]
    pred_dir = Path(args.pred_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)
    n_ok_rust = n_ok_py = n_fail = 0
    page_flags: dict = {}
    _prev = pred_dir / "ns_infer_flags.json"
    if _prev.is_file():  # resumed run: keep flags of already-decoded pages
        page_flags.update(json.loads(_prev.read_text(encoding="utf-8")).get("pages", {}))
    rust_bin = find_assembly_serialize_bin()
    rust_avail = rust_bin is not None and rust_bin.exists()
    print(f"[ns-infer] rust bin: {rust_bin if rust_avail else 'absent (python fallback)'}", flush=True)
    t0 = time.perf_counter()
    for i, rec in enumerate(pages, 1):
        pid = rec["page_id"]
        out_xml = pred_dir / f"{pid}.musicxml"
        if out_xml.is_file():
            continue
        with Image.open(rec["image_path"]) as raw_im:
            work_rgb = raw_im.convert("RGB")
        work_rgb, _ = preprocess_dewarp.oemer_staffline_vertical_dewarp(work_rgb)
        pil_im = uni_omr._resize_fullpage_pil(work_rgb, int(args.max_dim))
        img_t = uni_omr._pil_to_chw_tensor(pil_im).unsqueeze(0).to(device)
        seq, _, _, _ = E._decode_single_view(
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
            compute_logprob=False,
            ilms_alpha=0.0,
            ilms_conf_thr=0.85,
            mem_blank=None,
        )
        seq_ids = seq[0].detach().cpu().tolist()
        toks = E.decode_uni_compat(seq_ids, vocab_size=int(cfg.vocab_size), skip_special=True)
        hit_eos = eos_id in seq_ids[1:]
        if not hit_eos:
            toks = E.trim_truncated_tokens(toks)
        if bool(args.all_rest_gate):
            toks, _ = decode_flags.filter_all_rest_systems(toks)
        hyp_toks, _ = E.stitch_uni_tokens(toks)
        # No reference bekern on NorthStar: only no_eos/rest-bar are measurable.
        page_flags[pid] = decode_flags.decode_flags(hit_eos=hit_eos, hyp_toks=hyp_toks)
        xml_text = bekern_to_musicxml(hyp_toks)
        if xml_text and xml_text.strip():
            out_xml.write_text(xml_text, encoding="utf-8")
            tag = "ok-rust" if rust_avail else "ok-py-fallback"
            if rust_avail:
                n_ok_rust += 1
            else:
                n_ok_py += 1
        else:
            tag = "fail"
            n_fail += 1
        if i % 20 == 0 or i == len(pages):
            print(f"[ns-infer] {i}/{len(pages)} pages decoded ({pid}, {tag})", flush=True)
    dt = time.perf_counter() - t0
    summ = decode_flags.summarize_flags(
        [{"p_" + k: v for k, v in f.items()} for f in page_flags.values()], "p_"
    )
    summ.update(
        {"n_pages": len(pages), "rust": n_ok_rust, "py_fallback": n_ok_py, "fail": n_fail,
         "max_len": int(args.max_len), "pages": page_flags}
    )
    (pred_dir / "ns_infer_flags.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(
        f"[ns-infer] decode flags: truncated={summ['truncated_count']} no_eos={summ['no_eos_count']} "
        f"rest_bar_excess={summ['rest_bar_excess_total']}",
        flush=True,
    )
    if n_ok_py:
        print(f"[ns-infer] WARNING: {n_ok_py} pages used the python fallback exporter", flush=True)
    print(
        f"[ns-infer] DONE {len(pages)} pages in {dt:.1f}s "
        f"(rust={n_ok_rust}, py-fallback={n_ok_py}, fail={n_fail}) -> {pred_dir}",
        flush=True,
    )
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

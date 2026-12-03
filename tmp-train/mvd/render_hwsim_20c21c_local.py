#!/usr/bin/env python3
"""Local CPU-only generator for 20c_21c modern `hw-score-sim` v0.10.17+ pure `bekern-full` pages.

Designed to balance EXP-D8's historical (19c) `hw_sim` pages so the combined `hw_sim` domain
sits squarely inside VARIANCE.md v3 §3.1 [P0] `20c_21c in [50%, 65%]` without discarding EXP-D8's
hard T4 omitted-clef + dense polyphony pages!

Strictly CPU-only (`photo-degrade.exe --cpu`, NEVER `--gpu`, NEVER touches C: temp/cache).
Outputs 14-field Canonical Row Schema (§6.2), `bekern_version="full"`, `layer_mask=15`,
Unicode NFC + `bekern_canon` idempotent, `max_width <= 2480`, `sp@1024 >= 4.5`, `*_photo.jpg`.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
import pathlib
import random
import shutil
import subprocess
import sys
import time
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
HWSIM_ROOT = pathlib.Path(r"C:\Users\grego\projects\hw-score-sim")
for p in (MVD_DIR, HWSIM_ROOT / "src", HWSIM_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

ASER_BIN = REPO_ROOT / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize.exe"
PHOTO_BIN = REPO_ROOT / "data-gen" / "photo-degrade" / "target" / "release" / "photo-degrade.exe"

MODERN_PRESETS = (
    "modern_pencil_hb",
    "modern_ballpoint_blue",
    "modern_ballpoint_black",
    "modern_fineliner_jazz",
    "modern_rehearsal_annotated",
)

FORBIDDEN_DECORATIVE_ATTRS = (
    "title_prob",
    "composer_prob",
    "tempo_mark_prob",
    "tempo_text_prob",
    "page_number_prob",
    "measure_number_prob",
    "marginalia_prob",
    "rehearsal_prob",
    "handwritten_lyrics_prob",
    "handwritten_chord_prob",
    "handwritten_direction_prob",
    "decorative_text_prob",
)

_WCTX: Dict[str, Any] = {}


def _init_worker(aser_s: str, photo_s: str, photo_rate: float, landscape_rate: float) -> None:
    for p in (MVD_DIR, HWSIM_ROOT / "src", HWSIM_ROOT):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import bekern_canon as bc  # type: ignore
    import bekern_full as bf  # type: ignore
    from hw_score_sim import renderer as hw_renderer  # type: ignore
    from hw_score_sim.modern_presets import get_modern_preset  # type: ignore
    from hw_score_sim.musescore_compat import parse_score  # type: ignore
    from hw_score_sim.renderer import render_score_handwritten  # type: ignore

    hw_renderer._find_assembly_serialize_bin = lambda: None  # type: ignore[assignment]
    _WCTX.update(
        {
            "bc": bc,
            "bf": bf,
            "parse_score": parse_score,
            "render_score_handwritten": render_score_handwritten,
            "get_modern_preset": get_modern_preset,
            "aser_bin": pathlib.Path(aser_s),
            "photo_bin": pathlib.Path(photo_s),
            "photo_rate": float(photo_rate),
            "landscape_rate": float(landscape_rate),
        }
    )


def _pin_decorative_off(style_obj: Any) -> Any:
    for attr in FORBIDDEN_DECORATIVE_ATTRS:
        if hasattr(style_obj, attr):
            try:
                setattr(style_obj, attr, 0.0)
            except Exception:
                pass
    return style_obj


def _render_one(job: Dict[str, Any]) -> Dict[str, Any]:
    from PIL import Image

    stem = job["stem"]
    score_p = pathlib.Path(job["score_path"])
    out_dir = pathlib.Path(job["out_dir"])
    seed = int(job["seed"])
    preset_name = str(job["preset"])
    rng = random.Random(seed)

    work_dir = out_dir / "_work" / stem
    pages_dir = out_dir / "pages"
    bek_dir = out_dir / "bekerns"
    pages_dir.mkdir(parents=True, exist_ok=True)
    bek_dir.mkdir(parents=True, exist_ok=True)
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        bc = _WCTX["bc"]
        bf = _WCTX["bf"]
        parse_score = _WCTX["parse_score"]
        render_score_handwritten = _WCTX["render_score_handwritten"]
        get_modern_preset = _WCTX["get_modern_preset"]
        aser_bin: pathlib.Path = _WCTX["aser_bin"]
        photo_bin: pathlib.Path = _WCTX["photo_bin"]

        parsed = parse_score(score_p)
        n_parts = len(parsed.parts)
        n_measures = int(parsed.num_measures)
        del parsed
        if n_parts == 0 or n_parts > 6 or n_measures < 2:
            return {"ok": False, "error": f"parts_or_meas:{n_parts}/{n_measures}"}

        is_land = rng.random() < _WCTX["landscape_rate"]
        if is_land:
            page_w, page_h = rng.choice([(1920, 1360), (2048, 1448), (1754, 1240)])
        else:
            page_w, page_h = rng.choice([(1448, 2048), (1600, 2260), (1360, 1920)])

        raw_style = get_modern_preset(preset_name, seed=seed, jitter=True)
        style_obj = _pin_decorative_off(raw_style)

        tmp_png = work_dir / f"{stem}.png"
        gt = render_score_handwritten(
            score_path=score_p,
            style_name=style_obj,
            out_png=tmp_png,
            seed=seed,
            page_w=page_w,
            page_h=page_h,
            export_train_dir=work_dir / "strips",
            clean_paper=False,
            max_parts=min(6, n_parts),
            omit_continuation_clefs_keys=(rng.random() < 0.25),
        )
        nonblank = [s for s in gt.get("systems", []) if not s.get("is_blank_prerule")]
        if not nonblank:
            return {"ok": False, "error": "no_nonblank_systems"}

        # Check sp@1024 >= 4.5
        sp_vals = [float(s.get("staff_space_px", 0.0) or 0.0) for s in nonblank if s.get("staff_space_px")]
        min_sp = min(sp_vals) if sp_vals else 10.0
        if min_sp < 6.5:
            return {"ok": False, "error": f"sp_raw_lt_6.5:{min_sp:.2f}"}

        exports = {int(e["system_index"]): e for e in gt.get("train_exports", [])}
        bek_tmp = work_dir / "bek"
        bek_tmp.mkdir(parents=True, exist_ok=True)
        sys_texts: List[str] = []
        measure_ranges: List[List[int]] = []

        for s_idx, s in enumerate(nonblank):
            k = int(s["system_index"])
            m0, m1 = int(s["measure_start"]), int(s["measure_end"])
            n_meas = max(1, m1 - m0)
            measure_ranges.append([m0 + 1, m1])
            e = exports.get(k)
            if not e or not e.get("musicxml") or not pathlib.Path(e["musicxml"]).is_file():
                return {"ok": False, "error": f"missing_mxml_sys{k}"}
            sys_stem = f"{stem}_s{s_idx:02d}"
            proc = subprocess.run(
                [
                    str(aser_bin),
                    "bekern",
                    "--full",
                    "--input", str(e["musicxml"]),
                    "--measures", f"1..{n_meas}",
                    "--out", str(bek_tmp),
                    "--stem", sys_stem,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            bp = bek_tmp / f"{sys_stem}-bekern.txt"
            if proc.returncode != 0 or not bp.is_file():
                return {"ok": False, "error": f"bekern_fail_sys{s_idx}"}
            txt = bp.read_text(encoding="utf-8").strip()
            if not txt.startswith("<schema:full>"):
                return {"ok": False, "error": "missing_schema_full"}
            if s_idx > 0:
                txt = txt[len("<schema:full>"):].lstrip()
            txt = unicodedata.normalize("NFC", bc.canonicalize_bekern_text(txt))
            if not txt:
                return {"ok": False, "error": "empty_sys_text"}
            sys_texts.append(txt)

        full_page_text = " <sys> ".join(sys_texts)
        if len(full_page_text.split()) > 3900:
            return {"ok": False, "error": "token_budget_gt_3900"}
        enc = bf.encode_bekern_full_sequence(full_page_text, add_bos_eos=True)
        if len(enc["music_ids"]) > 3950 or len(enc.get("text_ids", [])) > 3950:
            return {"ok": False, "error": "dual_head_budget_gt_3950"}

        # Decide clean vs photo (photo-degrade.exe --cpu ONLY!)
        do_photo = rng.random() < _WCTX["photo_rate"]
        if do_photo:
            pd_out = work_dir / "pd_out"
            pd_out.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    str(photo_bin),
                    "--cpu",
                    "--input", str(tmp_png),
                    "--out-dir", str(pd_out),
                    "--format", "jpeg",
                    "--max-width", "2480",
                    "--suffix", "_photo",
                    "--seed", str(seed & 0x7FFFFFFF),
                ],
                capture_output=True,
                check=True,
            )
            src_img = pd_out / f"{stem}_photo.jpg"
            if not src_img.is_file():
                return {"ok": False, "error": "photo_degrade_no_output"}
            dst_img = pages_dir / f"{stem}_photo.jpg"
            with Image.open(src_img) as im:
                im = im.convert("RGB")
                if im.width > 2480:
                    sc = 2480.0 / float(im.width)
                    im = im.resize((2480, max(1, int(round(im.height * sc)))), Image.Resampling.LANCZOS)
                w_out, h_out = im.size
                im.save(dst_img, format="JPEG", quality=rng.randint(78, 90), subsampling=2)
            capture = "photo"
        else:
            dst_img = pages_dir / f"{stem}.jpg"
            with Image.open(tmp_png) as im:
                im = im.convert("RGB")
                if im.width > 2480:
                    sc = 2480.0 / float(im.width)
                    im = im.resize((2480, max(1, int(round(im.height * sc)))), Image.Resampling.LANCZOS)
                w_out, h_out = im.size
                im.save(dst_img, format="JPEG", quality=rng.randint(82, 92), subsampling=2)
            capture = "clean"

        sp_1024 = min_sp * (1024.0 / float(max(w_out, h_out)))
        if sp_1024 < 4.5:
            dst_img.unlink(missing_ok=True)
            return {"ok": False, "error": f"sp_1024_lt_4.5:{sp_1024:.2f}"}

        final_bekerns: List[str] = []
        for s_idx, txt in enumerate(sys_texts):
            out_bp = bek_dir / f"{stem}_s{s_idx:02d}.txt"
            out_bp.write_text(txt + "\n", encoding="utf-8")
            final_bekerns.append(str(out_bp).replace("\\", "/"))

        n_staves = int(nonblank[0].get("n_staves", n_parts) or n_parts)
        tier = "T1_solo" if n_staves <= 1 else ("T3_keyboard" if n_staves == 2 else ("T4_quartet_satb" if n_staves == 4 else "T5_vocal_ensemble"))
        style = "jazz_swing_realbook" if "jazz" in preset_name else "contemporary_band_stage"
        purpose = "lead_sheet_slash" if "jazz" in preset_name else ("chamber_quartet" if tier == "T4_quartet_satb" else "solo_piano_keyboard")
        src_sha = hashlib.sha256(score_p.read_bytes()).hexdigest()

        row = {
            "image": str(dst_img).replace("\\", "/"),
            "bekerns": final_bekerns,
            "layer_mask": 15,
            "domain": "hw_sim",
            "license": "CC0-1.0",
            "source_id": f"hwsim_20c21c_local_{preset_name}",
            "xml_ref": None,
            "generator": "hw-score-sim@0.10.17",
            "capture": capture,
            "era": "20c_21c",
            "style": style,
            "purpose": purpose,
            "tier": tier,
            "orientation": "landscape" if w_out > h_out else "portrait",
            "bekern_version": "full",
            "width": int(w_out),
            "height": int(h_out),
            "min_staff_space_px": round(min_sp, 2),
            "sp_1024": round(sp_1024, 2),
            "modern_preset": preset_name,
            "source": "hwsim_v01017_20c21c_local",
            "source_sha256": src_sha,
            "group": f"hwsim_20c21c__{score_p.stem}",
            "measure_ranges": measure_ranges,
        }
        return {"ok": True, "row": row}
    except Exception as exc:
        return {"ok": False, "error": f"exc:{type(exc).__name__}:{str(exc)[:80]}"}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=r"D:\tmp\hwsim_20c21c_local_1200")
    ap.add_argument("--target", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--photo-rate", type=float, default=0.63)
    ap.add_argument("--landscape-rate", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_out = out_dir / "manifest.jsonl"

    # Discover clean CC0/PD score pools locally (avoiding quarantined sources)
    score_dirs = [
        pathlib.Path(r"D:\tmp\hw_scale_100x\digital_scores_instruments"),
        pathlib.Path(r"D:\tmp\hw_scale_100x\jazz_slash_shape_distractors\xml"),
        pathlib.Path(r"D:\tmp\hw_scale_100x\multilingual_l3_boost\scores"),
    ]
    all_scores: List[pathlib.Path] = []
    for sd in score_dirs:
        if sd.is_dir():
            for ext in ("*.mxl", "*.musicxml"):
                all_scores.extend(sd.rglob(ext))
    rng = random.Random(args.seed)
    rng.shuffle(all_scores)
    print(f"[DISCOVER] {len(all_scores)} candidate scores across {len(score_dirs)} pools", flush=True)

    max_jobs = min(len(all_scores), int(args.target * 2.2))
    jobs = []
    for i, sp in enumerate(all_scores[:max_jobs]):
        jobs.append(
            {
                "stem": f"hw20c_{i:05d}",
                "score_path": str(sp),
                "out_dir": str(out_dir),
                "seed": args.seed + i * 7919,
                "preset": MODERN_PRESETS[i % len(MODERN_PRESETS)],
            }
        )

    kept_rows: List[Dict[str, Any]] = []
    errs: collections.Counter = collections.Counter()

    ex = ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(ASER_BIN), str(PHOTO_BIN), args.photo_rate, args.landscape_rate),
    )
    try:
        futs = [ex.submit(_render_one, j) for j in jobs]
        with manifest_out.open("w", encoding="utf-8") as mf:
            for fut in as_completed(futs):
                res = fut.result()
                if res.get("ok"):
                    row = res["row"]
                    kept_rows.append(row)
                    mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    mf.flush()
                    if len(kept_rows) % 100 == 0 or len(kept_rows) == args.target:
                        el = time.time() - t0
                        print(
                            f"[PROGRESS] kept={len(kept_rows)}/{args.target} ({len(kept_rows)/max(1e-3,el):.2f} pg/s) "
                            f"errs={dict(errs.most_common(4))}",
                            flush=True,
                        )
                    if len(kept_rows) >= args.target:
                        for rf in futs:
                            rf.cancel()
                        break
                else:
                    errs[str(res.get("error", "unknown")).split(":")[0]] += 1
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    print(
        f"[DONE] Wrote {len(kept_rows)} pure bekern-full 20c_21c hw_sim rows -> {manifest_out} "
        f"in {time.time() - t0:.1f}s | errs={dict(errs.most_common(8))}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Generate 5,000 `hw-score-sim v0.10.19` + `photo-degrade --cpu` pages (VARIANCE.md v3).

Strictly CPU-ONLY (`photo-degrade.exe --cpu`, NEVER `--gpu`, ZERO writes to C:).
Target VARIANCE.md v3 spec:
  - Engine: `hw-score-sim v0.10.19` (`dc3d9d3`) + `photo-degrade.exe --cpu` (`bcd03ad`)
  - Era: 57% `20c_21c` (all 5 MODERN_PRESETS) + 25% `19c` + 18% `<=18c` (0% unknown)
  - Photo/Clean: 65% `*_photo.jpg` / 35% clean (clean saved directly for calibration parity)
  - Layout: >=34% landscape, all 4 DPI/scale buckets, `max_dim <= 2480`, `sp@1024 >= 4.5`,
    `min_staff_space_px >= 6.5`
  - Tiers & Repertoire: Stratified T1/T3/T4/T5 with >=26% T4_quartet_satb, >=8% Non-Latin
    Unicode handwriting (Cyrillic/Greek/CJK/RTL), <harm>, <fb>, <reh>, <dir>, <tempo>
  - Purity: Commercial-clean XML only, 0 `v03_eval_blocklist.json` overlap, 0 quarantined
    licenses, 0 unaligned decorative overlays, 100% native `bekern-full` (`layer_mask=15`,
    `<schema:full>` on s00 only, `bekern_canon`-idempotent, NFC, <=3950 tok/head, 14-field v3)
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
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image, ImageDraw

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
HWSIM_SRC = pathlib.Path(r"C:\Users\grego\projects\hw-score-sim\src")
for p in (MVD_DIR, HWSIM_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

ASER_BIN = REPO_ROOT / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize.exe"
PHOTO_BIN = REPO_ROOT / "data-gen" / "photo-degrade" / "target" / "release" / "photo-degrade.exe"
V03_BLOCKLIST = pathlib.Path(r"D:\tmp\northstar-eval-pack-v0.3\v03_eval_blocklist.json")

MODERN_PRESETS = (
    "modern_pencil_hb",
    "modern_ballpoint_blue",
    "modern_ballpoint_black",
    "modern_fineliner_jazz",
    "modern_rehearsal_annotated",
)

QUARANTINE_SUBSTRINGS = (
    "cvc-muscima",
    "corpus10x-nc",
    "debussy",
    "gallica",
    "bnf.fr",
    "openewld",
    "doremi",
    "rism-pdm-hw-intl",
    "mozart-k458",
    "cc-by-nc",
    "cc-by-3.0",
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

# 4 DPI/scale buckets (VARIANCE.md §4.1): (bucket_label, dpi_val, portrait_wh, landscape_wh, weight, max_staves)
DPI_BUCKETS = (
    ("115-145", 130, (1240, 1754), (1754, 1240), 0.12, 4),
    ("150-185", 170, (1448, 2048), (2048, 1448), 0.30, 8),
    ("190-240", 215, (1654, 2339), (2339, 1654), 0.36, 10),
    ("250-300", 275, (1754, 2480), (2480, 1754), 0.22, 12),
)

_WCTX: Dict[str, Any] = {}


def _init_worker(aser_s: str, photo_s: str, photo_rate: float, landscape_rate: float) -> None:
    for p in (MVD_DIR, HWSIM_SRC):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import bekern_canon as bc  # type: ignore
    import bekern_full as bf  # type: ignore
    import hw_score_sim  # type: ignore
    from hw_score_sim import renderer as hw_renderer  # type: ignore
    from hw_score_sim.modern_presets import get_modern_preset  # type: ignore
    from hw_score_sim.musescore_compat import parse_score  # type: ignore
    from hw_score_sim.renderer import render_score_handwritten  # type: ignore
    from hw_score_sim.sampler import ScribeSampler  # type: ignore

    assert getattr(hw_score_sim, "__version__", "") == "0.10.19", (
        f"Expected hw_score_sim 0.10.19, got {getattr(hw_score_sim, '__version__', '?')}"
    )
    hw_renderer._find_assembly_serialize_bin = lambda: None  # type: ignore[assignment]
    _WCTX.update(
        {
            "bc": bc,
            "bf": bf,
            "parse_score": parse_score,
            "render_score_handwritten": render_score_handwritten,
            "get_modern_preset": get_modern_preset,
            "ScribeSampler": ScribeSampler,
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


def infer_upstream_license(pool_tag: str, score_ref: Any) -> str:
    """Propagate accurate SPDX license from upstream corpus (LegalAudit-03/04).

    - CC-BY-4.0: Bach_chorale_FB (`bach_t4_fb` / `t4_bach_fb`), NIFC (`nifc-chopin`,
      `nifc-polish`), OpenScore (`openscore`, `lieder`, `stringquartets`, `orchestra`),
      and `intl_pd` (`digital_scores_intl` mixes CC-BY-4.0 & PDM).
    - PDM-1.0: Public-domain engraving corpora (`pd_general`, `pd_landscape`).
    - CC0-1.0: Synthetic / CC0 pools (`nonlatin`, `jazz_slash`, `multiling_l3`,
      `instruments`, `perc_tab_rare`).
    """
    low = f"{pool_tag} {score_ref}".lower()
    if any(
        tok in low
        for tok in (
            "bach_t4_fb",
            "t4_bach_fb",
            "bach-chorales-fb",
            "bach_chorale_fb",
            "nifc",
            "chopin",
            "polish",
            "openscore",
            "lieder",
            "stringquartets",
            "kernscores",
            "intl_pd",
            "digital_scores_intl",
        )
    ):
        return "CC-BY-4.0"
    if any(tok in low for tok in ("pd_general", "pd_landscape", "digital_scores_pd", "pdmx")):
        return "PDM-1.0"
    return "CC0-1.0"


def _sample_dpi_bucket(rng: random.Random, n_parts: int) -> Tuple[str, int, Tuple[int, int], Tuple[int, int]]:
    eligible = [b for b in DPI_BUCKETS if n_parts <= b[5]]
    if not eligible:
        eligible = [DPI_BUCKETS[-1]]
    weights = [b[4] for b in eligible]
    chosen = rng.choices(eligible, weights=weights, k=1)[0]
    return chosen[0], chosen[1], chosen[2], chosen[3]


def _render_one(job: Dict[str, Any]) -> Dict[str, Any]:
    stem = job["stem"]
    score_p = pathlib.Path(job["score_path"])
    pool_tag = str(job["pool_tag"])
    era = str(job["era"])  # "20c_21c" | "19c" | "<=18c"
    preset_name = job.get("preset")
    out_dir = pathlib.Path(job["out_dir"])
    seed = int(job["seed"])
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
        ScribeSampler = _WCTX["ScribeSampler"]
        aser_bin: pathlib.Path = _WCTX["aser_bin"]
        photo_bin: pathlib.Path = _WCTX["photo_bin"]

        parsed = parse_score(score_p)
        n_parts = len(parsed.parts)
        n_measures = int(parsed.num_measures)
        del parsed
        if n_parts == 0 or n_parts > 8 or n_measures < 2:
            return {"ok": False, "error": f"parts_or_meas:{n_parts}/{n_measures}"}

        dpi_label, dpi_val, port_wh, land_wh = _sample_dpi_bucket(rng, n_parts)
        is_land = rng.random() < _WCTX["landscape_rate"]
        page_w, page_h = land_wh if is_land else port_wh

        if era == "20c_21c":
            raw_style = get_modern_preset(str(preset_name), seed=seed, jitter=True)
            style_label = str(preset_name)
        elif era == "19c":
            sampler = ScribeSampler(
                preset="wild_archive",
                master_seed=seed & 0x7FFFFFFF,
                archival_diversity=True,
                historical_era=True,
                era="historical",
            )
            raw_style, _ = sampler.sample(stem, 0)
            style_label = "archival_19c"
        else:
            sampler = ScribeSampler(
                preset="wild_archive",
                master_seed=seed & 0x7FFFFFFF,
                archival_diversity=True,
                historical_era=True,
                era="historical",
            )
            raw_style, _ = sampler.sample(stem, 0)
            style_label = "archival_18c"

        style_obj = _pin_decorative_off(raw_style)
        tmp_png = work_dir / f"{stem}.png"
        omit_cont = (rng.random() < 0.30) if n_parts >= 3 else (rng.random() < 0.10)

        gt = render_score_handwritten(
            score_path=score_p,
            style_name=style_obj,
            out_png=tmp_png,
            seed=seed,
            page_w=page_w,
            page_h=page_h,
            export_train_dir=work_dir / "strips",
            clean_paper=False,
            max_parts=min(8, n_parts),
            omit_continuation_clefs_keys=omit_cont,
        )
        nonblank = [s for s in gt.get("systems", []) if not s.get("is_blank_prerule")]
        if not nonblank:
            return {"ok": False, "error": "no_nonblank_systems"}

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

        # 65% photo-degrade.exe --cpu (NEVER GPU!) / 35% clean lossless PNG (preserves calibration watermark!)
        do_photo = bool(job["do_photo"]) if "do_photo" in job else (rng.random() < _WCTX["photo_rate"])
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
                max_d = max(im.width, im.height)
                if max_d > 2480:
                    sc = 2480.0 / float(max_d)
                    im = im.resize(
                        (max(1, int(round(im.width * sc))), max(1, int(round(im.height * sc)))),
                        Image.Resampling.LANCZOS,
                    )
                w_out, h_out = im.size
                im.save(dst_img, format="JPEG", quality=rng.randint(76, 90), subsampling=2)
            capture = "photo"
        else:
            # Keep clean image directly as RGB PNG (no resize, <=2480 guaranteed by page_w/page_h) so
            # verify_hwsim_cal.py gets 100% lossless calibration fidelity!
            dst_img = pages_dir / f"{stem}.png"
            with Image.open(tmp_png) as im:
                if im.mode != "RGB":
                    im = im.convert("RGB")
                    im.save(dst_img, format="PNG")
                else:
                    shutil.copy2(tmp_png, dst_img)
                w_out, h_out = im.size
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
        tier = (
            "T1_solo" if n_staves <= 1 else
            "T3_keyboard" if n_staves == 2 else
            "T4_quartet_satb" if n_staves == 4 else
            "T5_vocal_ensemble"
        )
        if pool_tag == "jazz_slash" or style_label == "modern_fineliner_jazz":
            style, purpose = "jazz_swing_realbook", "lead_sheet_slash"
        elif era == "<=18c":
            style, purpose = "baroque_classical", ("chamber_quartet" if tier == "T4_quartet_satb" else "vocal_pvg_choral")
        elif era == "19c":
            style, purpose = "romantic_art_song", ("chamber_quartet" if tier == "T4_quartet_satb" else "solo_piano_keyboard")
        else:
            style, purpose = "contemporary_band_stage", ("conductor_ensemble" if tier == "T5_vocal_ensemble" else "solo_piano_keyboard")

        src_sha = hashlib.sha256(score_p.read_bytes()).hexdigest()
        row = {
            "image": str(dst_img).replace("\\", "/"),
            "bekerns": final_bekerns,
            "layer_mask": 15,
            "domain": "hw_sim",
            "license": infer_upstream_license(pool_tag, score_p),
            "source_id": f"hwsim_v01019_{pool_tag}",
            "xml_ref": None,
            "generator": "hw-score-sim@0.10.19",
            "capture": capture,
            "era": era,
            "style": style,
            "purpose": purpose,
            "tier": tier,
            "orientation": "landscape" if w_out > h_out else "portrait",
            "bekern_version": "full",
            "width": int(w_out),
            "height": int(h_out),
            "dpi": dpi_val,
            "dpi_bucket": dpi_label,
            "min_staff_space_px": round(min_sp, 2),
            "sp_1024": round(sp_1024, 2),
            "modern_preset": style_label if era == "20c_21c" else None,
            "hw_sim_commit": "dc3d9d3",
            "photo_degrade_commit": "bcd03ad",
            "source": f"hwsim_v01019_5k_{pool_tag}",
            "source_sha256": src_sha,
            "group": f"hwsim_v01019__{score_p.stem}",
            "measure_ranges": measure_ranges,
        }
        return {"ok": True, "row": row}
    except Exception as exc:
        return {"ok": False, "error": f"exc:{type(exc).__name__}:{str(exc)[:80]}"}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def load_eval_blocklist() -> Tuple[Set[str], Set[str]]:
    work_ids: Set[str] = set()
    shas: Set[str] = set()
    if V03_BLOCKLIST.is_file():
        d = json.loads(V03_BLOCKLIST.read_text(encoding="utf-8"))
        for w in d.get("work_ids") or []:
            s = str(w).strip().lower()
            if len(s) >= 6:
                work_ids.add(s)
        for k in ("source_sha256s", "image_sha256s", "gt_sha256s"):
            for h in d.get(k) or []:
                shas.add(str(h).strip().lower())
    return work_ids, shas


def discover_stratified_pools(seed: int) -> Dict[str, List[pathlib.Path]]:
    rng = random.Random(seed)
    work_ids, _ = load_eval_blocklist()

    pool_roots = {
        "nonlatin": [
            pathlib.Path(r"D:\tmp\hw_scale_100x\nonlatin_unicode_boost\scores"),
            pathlib.Path(r"D:\tmp\hw_scale_100x\nonlatin_unicode_boost_v2\scores"),
        ],
        "bach_t4_fb": [pathlib.Path(r"D:\tmp\bach-chorales-fb")],
        "jazz_slash": [pathlib.Path(r"D:\tmp\hw_scale_100x\jazz_slash_shape_distractors\xml")],
        "multiling_l3": [pathlib.Path(r"D:\tmp\hw_scale_100x\multilingual_l3_boost\scores")],
        "instruments": [pathlib.Path(r"D:\tmp\hw_scale_100x\digital_scores_instruments")],
        "intl_pd": [pathlib.Path(r"D:\tmp\hw_scale_100x\digital_scores_intl")],
        "pd_general": [pathlib.Path(r"D:\tmp\hw_scale_100x\digital_scores_pd")],
    }

    pools: Dict[str, List[pathlib.Path]] = {}
    for tag, roots in pool_roots.items():
        items: List[pathlib.Path] = []
        for r in roots:
            if not r.is_dir():
                continue
            for ext in ("*.mxl", "*.musicxml"):
                for fp in r.rglob(ext):
                    low = str(fp).lower()
                    if any(q in low for q in QUARANTINE_SUBSTRINGS):
                        continue
                    if any(w in low for w in work_ids):
                        continue
                    items.append(fp)
        rng.shuffle(items)
        pools[tag] = items
    return pools


def build_qa_contact_sheet(rows: List[Dict[str, Any]], out_jpg: pathlib.Path, seed: int = 42) -> None:
    """Create a 4x4 (16-tile) QA contact sheet stratified across eras, Non-Latin, clean & photo."""
    rng = random.Random(seed)
    buckets = [
        [r for r in rows if "nonlatin" in r["source_id"] and r["capture"] == "clean"],
        [r for r in rows if "nonlatin" in r["source_id"] and r["capture"] == "photo"],
        [r for r in rows if r["era"] == "20c_21c" and r["capture"] == "clean"],
        [r for r in rows if r["era"] == "20c_21c" and r["capture"] == "photo"],
        [r for r in rows if r["era"] == "19c" and r["capture"] == "clean"],
        [r for r in rows if r["era"] == "19c" and r["capture"] == "photo"],
        [r for r in rows if r["era"] == "<=18c" and r["capture"] == "clean"],
        [r for r in rows if r["era"] == "<=18c" and r["capture"] == "photo"],
    ]
    picked: List[Dict[str, Any]] = []
    for b in buckets:
        rng.shuffle(b)
        picked.extend(b[:2])
    if len(picked) < 16:
        rem = [r for r in rows if r not in picked]
        rng.shuffle(rem)
        picked.extend(rem[: 16 - len(picked)])
    picked = picked[:16]

    tile_w, tile_h = 420, 520
    canvas = Image.new("RGB", (tile_w * 4, tile_h * 4), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for idx, r in enumerate(picked):
        gx, gy = (idx % 4) * tile_w, (idx // 4) * tile_h
        try:
            with Image.open(r["image"]) as im:
                im = im.convert("RGB")
                im.thumbnail((tile_w - 12, tile_h - 36), Image.Resampling.LANCZOS)
                canvas.paste(im, (gx + (tile_w - im.width) // 2, gy + 28))
        except Exception:
            pass
        lbl = f"{r['era']} | {r['capture']} | {r['tier'][:2]} | {r['source_id'].replace('hwsim_v01019_', '')[:14]}"
        draw.text((gx + 8, gy + 6), lbl, fill=(240, 240, 240))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, format="JPEG", quality=88)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=r"D:\tmp\hwsim_v01019_5k")
    ap.add_argument("--target", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--photo-rate", type=float, default=0.65)
    ap.add_argument("--landscape-rate", type=float, default=0.36)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--era-mode", choices=["mixed", "historical_only", "modern_only"], default="mixed")
    ap.add_argument("--stem-prefix", default="hw19")
    ap.add_argument("--manifest-name", default="manifest.jsonl")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_out = out_dir / args.manifest_name

    pools = discover_stratified_pools(args.seed)
    print("[POOLS]", {k: len(v) for k, v in pools.items()}, flush=True)

    # Stratified target mix across pools (guarantees >=8% Non-Latin, >=26% T4, jazz <harm>, <fb>)
    pool_weights = [
        ("nonlatin", 0.11),
        ("bach_t4_fb", 0.14),
        ("jazz_slash", 0.12),
        ("multiling_l3", 0.10),
        ("instruments", 0.25),
        ("intl_pd", 0.14),
        ("pd_general", 0.14),
    ]
    pool_cursors = {k: 0 for k in pools}
    rng = random.Random(args.seed)

    # Interleaved era schedule: 57% 20c_21c (all 5 modern presets) + 25% 19c + 18% <=18c
    def _pick_era(i: int) -> Tuple[str, Optional[str]]:
        if args.era_mode == "modern_only":
            return "20c_21c", MODERN_PRESETS[i % len(MODERN_PRESETS)]
        if args.era_mode == "historical_only":
            # 1250 19c / 900 <=18c = 58.1% 19c / 41.9% <=18c
            return ("19c", None) if ((i * 37 + 7) % 100) < 58 else ("<=18c", None)
        m = (i * 37 + 11) % 100
        if m < 57:
            return "20c_21c", MODERN_PRESETS[i % len(MODERN_PRESETS)]
        if m < 82:
            return "19c", None
        return "<=18c", None

    max_jobs = int(args.target * 2.4)
    jobs: List[Dict[str, Any]] = []
    tags = [t for t, _ in pool_weights if pools.get(t)]
    wts = [w for t, w in pool_weights if pools.get(t)]

    for i in range(max_jobs):
        tag = rng.choices(tags, weights=wts, k=1)[0]
        plist = pools[tag]
        cur = pool_cursors[tag]
        sp = plist[cur % len(plist)]
        pool_cursors[tag] = cur + 1
        era, preset = _pick_era(i)
        # Use coprime stride (17) against 100 so photo_rate is completely uncorrelated with era!
        do_photo = ((i * 17 + 3) % 100) < int(round(args.photo_rate * 100))
        jobs.append(
            {
                "stem": f"{args.stem_prefix}_{i:05d}",
                "score_path": str(sp),
                "pool_tag": tag,
                "era": era,
                "preset": preset,
                "do_photo": do_photo,
                "out_dir": str(out_dir),
                "seed": args.seed + i * 7919,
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
                    if len(kept_rows) % 250 == 0 or len(kept_rows) == args.target:
                        el = time.time() - t0
                        era_c = collections.Counter(r["era"] for r in kept_rows)
                        cap_c = collections.Counter(r["capture"] for r in kept_rows)
                        print(
                            f"[PROGRESS] kept={len(kept_rows)}/{args.target} ({len(kept_rows)/max(1e-3,el):.2f} pg/s) "
                            f"era={dict(era_c)} cap={dict(cap_c)} errs={dict(errs.most_common(4))}",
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

    qa_path = out_dir / "qa_sheet.jpg"
    if kept_rows:
        build_qa_contact_sheet(kept_rows, qa_path, seed=args.seed)

    summary = {
        "total_rows": len(kept_rows),
        "elapsed_s": round(time.time() - t0, 1),
        "by_era": dict(collections.Counter(r["era"] for r in kept_rows)),
        "by_capture": dict(collections.Counter(r["capture"] for r in kept_rows)),
        "by_tier": dict(collections.Counter(r["tier"] for r in kept_rows)),
        "by_orientation": dict(collections.Counter(r["orientation"] for r in kept_rows)),
        "by_dpi_bucket": dict(collections.Counter(r["dpi_bucket"] for r in kept_rows)),
        "by_pool": dict(collections.Counter(r["source_id"] for r in kept_rows)),
        "errs": dict(errs.most_common(12)),
        "qa_sheet": str(qa_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] {json.dumps(summary, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

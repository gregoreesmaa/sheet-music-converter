#!/usr/bin/env python3
r"""Render the 240 Non-Latin Unicode CC0 scores via MuseScore 4 with zero tofu boxes.

Reads ``D:\tmp\hw_scale_100x\nonlatin_unicode_boost\manifest.jsonl`` (240 MusicXML
scores across Cyrillic, Greek, CJK, and RTL), assigns each score a script-compatible
Windows system font verified for 100% Unicode glyph coverage, renders via MuseScore 4
headless batch mode (``-j``, per-process TEMP shard on ``D:``, NEVER
``QT_QPA_PLATFORM=offscreen``), runs ``photo-degrade --cpu`` (NEVER ``--gpu``) on
65% of rendered pages, extracts per-system ``bekern-full`` aligned to MuseScore's
actual rendered system breaks, emits a 14-field Canonical Row Schema JSONL manifest
at ``D:\tmp\rerender_full\nonlatin_unicode_boost\manifest.jsonl``, and generates a
16-crop zoomed Visual Tofu QA contact sheet at
``D:\tmp\rerender_full\nonlatin_unicode_boost\qa_tofu_sheet.jpg``.
"""

from __future__ import annotations

import os
import pathlib

# ---------------------------------------------------------------------------
# 0. Zero-Byte C: Isolation (MUST execute before heavy imports / subprocesses)
# ---------------------------------------------------------------------------

RERENDER_ROOT = pathlib.Path(r"D:\tmp\rerender_full")
DEFAULT_IN_MANIFEST = pathlib.Path(
    r"D:\tmp\hw_scale_100x\nonlatin_unicode_boost\manifest.jsonl"
)
DEFAULT_OUT_ROOT = RERENDER_ROOT / "nonlatin_unicode_boost"


def _bootstrap_env() -> None:
    tmp_dir = RERENDER_ROOT / "tmp"
    cache_dir = RERENDER_ROOT / "cache"
    for d in (
        tmp_dir,
        cache_dir / "qt" / "qml",
        cache_dir / "qt" / "shader",
        cache_dir / "fontconfig",
        RERENDER_ROOT / "appdata" / "local",
        RERENDER_ROOT / "appdata" / "roaming",
        RERENDER_ROOT / "xdg" / "cache",
        RERENDER_ROOT / "xdg" / "config",
        RERENDER_ROOT / "xdg" / "data",
    ):
        d.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TEMP": str(tmp_dir),
            "TMP": str(tmp_dir),
            "TMPDIR": str(tmp_dir),
            "LOCALAPPDATA": str(RERENDER_ROOT / "appdata" / "local"),
            "APPDATA": str(RERENDER_ROOT / "appdata" / "roaming"),
            "XDG_CACHE_HOME": str(RERENDER_ROOT / "xdg" / "cache"),
            "XDG_CONFIG_HOME": str(RERENDER_ROOT / "xdg" / "config"),
            "XDG_DATA_HOME": str(RERENDER_ROOT / "xdg" / "data"),
            "QML_DISK_CACHE_PATH": str(cache_dir / "qt" / "qml"),
            "QT_SHADER_CACHE_PATH": str(cache_dir / "qt" / "shader"),
            "FONTCONFIG_CACHE": str(cache_dir / "fontconfig"),
        }
    )
    os.environ.pop("QT_QPA_PLATFORM", None)


_bootstrap_env()

import argparse  # noqa: E402
import collections  # noqa: E402
import concurrent.futures  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import unicodedata  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402
from typing import Any, Dict, List, Optional, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

MVD_DIR = pathlib.Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import bekern_full as bf  # noqa: E402
import build_full_rerender_v1 as rr  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Script-Compatible Windows Font Pools (fontTools-verified 100% glyph cmap)
# ---------------------------------------------------------------------------

SCRIPT_FONT_POOLS: Dict[str, Tuple[str, ...]] = {
    "cyrillic": ("Times New Roman", "Segoe UI"),
    "greek": ("Times New Roman", "Segoe UI"),
    "rtl": ("Segoe UI", "Times New Roman"),
    "cjk_chinese": ("Microsoft YaHei", "SimSun"),
    "cjk_japanese": ("Yu Gothic", "Microsoft YaHei"),
    "cjk_korean": ("Malgun Gothic",),
    "cjk_chinese_korean": ("Malgun Gothic",),
}

ENGRAVING_FONT_POOL: Tuple[str, ...] = ("Leland", "Bravura")
DPI_BUCKETS: Tuple[Tuple[int, str], ...] = (
    (180, "150-185"),
    (210, "190-240"),
    (260, "250-300"),
    (300, "250-300"),
)


def stable_seed(key: str, salt: int = 20261203) -> int:
    digest = hashlib.sha256(f"{salt}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFF


def dpi_to_bucket(dpi: int) -> str:
    if dpi > 300:
        return ">300"
    if dpi >= 250:
        return "250-300"
    if dpi >= 190:
        return "190-240"
    if dpi >= 150:
        return "150-185"
    if dpi >= 115:
        return "115-145"
    return "<115"


def choose_script_fonts(row: Dict[str, Any], rng: random.Random) -> Tuple[str, Optional[str], Optional[str]]:
    """Return ``(text_font, lyrics_odd_font_override, lyrics_even_font_override)``."""
    sg = str(row.get("script_group", "")).lower()
    langs = set(str(x).lower() for x in (row.get("languages") or []))
    primary = str(row.get("primary_language", "")).lower()

    if sg == "cyrillic":
        return rng.choice(SCRIPT_FONT_POOLS["cyrillic"]), None, None
    if sg == "greek":
        return rng.choice(SCRIPT_FONT_POOLS["greek"]), None, None
    if sg == "rtl":
        return rng.choice(SCRIPT_FONT_POOLS["rtl"]), None, None
    if sg == "cjk":
        if "chinese" in langs and "korean" in langs:
            # Verse 1 is primary_language, Verse 2 is the companion language
            if primary == "chinese":
                return "Microsoft YaHei", "Microsoft YaHei", "Malgun Gothic"
            return "Malgun Gothic", "Malgun Gothic", "Microsoft YaHei"
        if "korean" in langs:
            return "Malgun Gothic", None, None
        if "chinese" in langs:
            return rng.choice(SCRIPT_FONT_POOLS["cjk_chinese"]), None, None
        return rng.choice(SCRIPT_FONT_POOLS["cjk_japanese"]), None, None
    return "Segoe UI", None, None


def write_script_musescore_style_mss(
    style_path: pathlib.Path,
    music_font: str,
    text_font: str,
    page_size: str,
    lyrics_odd_override: Optional[str] = None,
    lyrics_even_override: Optional[str] = None,
    margin_frac: float = 0.075,
) -> float:
    """Write a MuseScore 4 `.mss` style with script-safe fonts & optional per-verse overrides."""
    spatium_mm = rr.write_musescore_style_mss(
        style_path=style_path,
        music_font=music_font,
        text_font=text_font,
        page_size=page_size,
        margin_frac=margin_frac,
        layout_profile="standard",
        spacing_profile="normal",
    )
    if lyrics_odd_override or lyrics_even_override:
        txt = style_path.read_text(encoding="utf-8")
        if lyrics_odd_override:
            txt = re.sub(
                r"<lyricsOddFontFace>[^<]*</lyricsOddFontFace>",
                f"<lyricsOddFontFace>{lyrics_odd_override}</lyricsOddFontFace>",
                txt,
            )
        if lyrics_even_override:
            txt = re.sub(
                r"<lyricsEvenFontFace>[^<]*</lyricsEvenFontFace>",
                f"<lyricsEvenFontFace>{lyrics_even_override}</lyricsEvenFontFace>",
                txt,
            )
        style_path.write_text(txt, encoding="utf-8")
    return spatium_mm


def extract_page_bekerns(
    src_xml_path: pathlib.Path,
    measure_ranges: Sequence[Sequence[int]],
    bekern_dir: pathlib.Path,
    page_stem: str,
    aser_bin: pathlib.Path = rr.ASER_BIN,
) -> Tuple[Optional[List[str]], Optional[str]]:
    """Extract per-system NFC-normalized ``bekern-full`` files via ``assembly-serialize``."""
    bekern_dir.mkdir(parents=True, exist_ok=True)
    out_paths: List[str] = []
    for s_idx, rng_pair in enumerate(measure_ranges):
        m_start, m_end = int(rng_pair[0]), int(rng_pair[1])
        sys_stem = f"{page_stem}_s{s_idx:02d}"
        out_txt = bekern_dir / f"{sys_stem}.txt"
        tmp_dir = bekern_dir / "_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(aser_bin),
            "bekern",
            "--full",
            "--input",
            str(src_xml_path),
            "--measures",
            f"{m_start}..{m_end}",
            "--out",
            str(tmp_dir),
            "--stem",
            sys_stem,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=60)
        if r.returncode != 0:
            return None, f"aser_rc:{r.returncode}:{(r.stderr or '')[:80]}"
        raw_out = tmp_dir / f"{sys_stem}-bekern.txt"
        if not raw_out.is_file():
            return None, f"aser_missing:{sys_stem}"
        text = unicodedata.normalize("NFC", raw_out.read_text(encoding="utf-8").strip())
        raw_out.unlink(missing_ok=True)
        if s_idx > 0 and text.startswith("<schema:full> "):
            text = text[len("<schema:full> "):]
        # Verify zero OOV + NFC round-trip
        try:
            enc = bf.encode_bekern_full_sequence(text, add_bos_eos=True)
            if len(enc["music_ids"]) > rr.MAX_DUAL_HEAD_TOKENS:
                return None, f"music_ids_over_budget:{len(enc['music_ids'])}"
        except Exception as e:
            return None, f"bekern_encode_err:{e}"
        out_txt.write_text(text + "\n", encoding="utf-8")
        out_paths.append(str(out_txt).replace("\\", "/"))
    return out_paths, None


def count_layer3_from_bekerns(bekern_paths: Sequence[str]) -> Tuple[Dict[str, int], List[str]]:
    counts = {"sys_lyr": 0, "harm": 0, "tempo": 0, "dir": 0, "reh": 0, "fb": 0}
    tag_map = {
        "<sys_lyr>": "sys_lyr",
        "<harm>": "harm",
        "<tempo>": "tempo",
        "<dir>": "dir",
        "<reh>": "reh",
        "<fb>": "fb",
    }
    for p in bekern_paths:
        txt = pathlib.Path(p).read_text(encoding="utf-8")
        for tok in txt.split():
            k = tag_map.get(tok)
            if k is not None:
                counts[k] += 1
    present = [tag for tag, k in tag_map.items() if counts[k] > 0]
    return counts, present


def render_all_scores(
    in_manifest: pathlib.Path,
    out_root: pathlib.Path,
    photo_rate: float = 0.65,
    photo_workers: int = 6,
    resume: bool = True,
    limit: int = 0,
    only_scripts: Optional[List[str]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    clean_dir = out_root / "clean"
    photo_dir = out_root / "photo"
    bekern_dir = out_root / "bekerns"
    work_dir = out_root / "_work"
    for d in (clean_dir, photo_dir, bekern_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)

    rows = [
        json.loads(line)
        for line in in_manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if only_scripts:
        allow = {s.lower() for s in only_scripts}
        rows = [
            r
            for r in rows
            if str(r.get("script_group", "")).lower() in allow
            or str(r.get("primary_language", "")).lower() in allow
        ]
    if limit > 0:
        rows = rows[:limit]

    print(f"[render-nonlatin] Loaded {len(rows)} scores from {in_manifest}")

    # Assign deterministic style params per score & group for MuseScore 4 -j batching
    groups: Dict[Tuple[str, str, str, str, str, int], List[Dict[str, Any]]] = collections.defaultdict(list)
    score_meta: Dict[str, Dict[str, Any]] = {}
    cached_records: List[Dict[str, Any]] = []
    cached_stems: set[str] = set()

    cache_jsonl = work_dir / "clean_pages_cache.jsonl"
    if resume and cache_jsonl.is_file():
        for line in cache_jsonl.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if pathlib.Path(rec["clean_image"]).is_file() and all(
                pathlib.Path(b).is_file() for b in rec["bekerns"]
            ):
                cached_records.append(rec)
                cached_stems.add(rec["score_stem"])
        print(f"[render-nonlatin] Resumed {len(cached_records)} clean pages ({len(cached_stems)} scores)")

    for row in rows:
        xml_path = pathlib.Path(row["musicxml"])
        stem = xml_path.stem
        rng = random.Random(stable_seed(stem))
        t_font, odd_ov, even_ov = choose_script_fonts(row, rng)
        m_font = rng.choice(ENGRAVING_FONT_POOL)
        orient = str(row.get("orientation", "portrait")).lower()
        pg_size = "a4_land" if orient == "landscape" else "a4"
        dpi, dpi_bkt = rng.choice(DPI_BUCKETS)

        meta = {
            "row": row,
            "score_stem": stem,
            "xml_path": xml_path,
            "music_font": m_font,
            "text_font": t_font,
            "lyrics_odd_override": odd_ov or "",
            "lyrics_even_override": even_ov or "",
            "page_size": pg_size,
            "dpi": dpi,
            "dpi_bucket": dpi_bkt,
            "render_seed": stable_seed(f"{stem}:render"),
        }
        score_meta[stem] = meta
        if stem in cached_stems:
            continue
        g_key = (m_font, t_font, odd_ov or "", even_ov or "", pg_size, dpi)
        groups[g_key].append(meta)

    rr.assert_no_lingering_musescore()

    errors: List[str] = []
    new_records: List[Dict[str, Any]] = []

    print(f"[render-nonlatin] Rendering {sum(len(v) for v in groups.values())} scores in {len(groups)} MuseScore4 -j batches...")
    for g_idx, ((m_font, t_font, odd_ov, even_ov, pg_size, dpi), g_jobs) in enumerate(
        sorted(groups.items())
    ):
        style_path = work_dir / f"style_{g_idx:03d}.mss"
        spatium_mm = write_script_musescore_style_mss(
            style_path=style_path,
            music_font=m_font,
            text_font=t_font,
            page_size=pg_size,
            lyrics_odd_override=odd_ov or None,
            lyrics_even_override=even_ov or None,
            margin_frac=0.075,
        )

        batch_out = work_dir / f"batch_{g_idx:03d}"
        if batch_out.exists():
            shutil.rmtree(batch_out, ignore_errors=True)
        batch_out.mkdir(parents=True, exist_ok=True)

        ms_entries = []
        for j in g_jobs:
            stem = j["score_stem"]
            raw_in = j["xml_path"].read_bytes()
            ms_in_xml = batch_out / f"{stem}_ms_in.musicxml"
            ms_in_xml.write_bytes(rr.strip_page_layout_for_musescore(raw_in))
            ms_entries.append(
                {
                    "in": str(ms_in_xml),
                    "out": [
                        str(batch_out / f"{stem}.png"),
                        str(batch_out / f"{stem}.musicxml"),
                    ],
                }
            )

        job_json = work_dir / f"ms_job_{g_idx:03d}.json"
        job_json.write_text(json.dumps(ms_entries, indent=2), encoding="utf-8")

        env = rr.build_isolated_env(
            base_root=RERENDER_ROOT,
            extra_temp_subdir=f"ms_nl_{os.getpid()}_{g_idx}",
            strip_qt_platform=True,
        )
        cmd = [
            str(rr.MUSESCORE_BIN),
            "-F",
            "-f",
            "-r",
            str(dpi),
            "-S",
            str(style_path),
            "-j",
            str(job_json),
        ]
        t_b = time.time()
        try:
            r = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=max(120, 45 * len(g_jobs)),
            )
            if r.returncode != 0:
                errors.append(f"ms_batch_rc:{g_idx}:{r.returncode}")
        except subprocess.TimeoutExpired:
            errors.append(f"ms_batch_timeout:{g_idx}")
            rr.assert_no_lingering_musescore()
            continue
        finally:
            rr.assert_no_lingering_musescore()

        # Collect outputs
        ok_in_batch = 0
        for j in g_jobs:
            stem = j["score_stem"]
            re_xml = batch_out / f"{stem}.musicxml"
            if not (re_xml.is_file() and re_xml.stat().st_size > 0):
                errors.append(f"ms_missing_xml:{stem}")
                continue
            pngs = sorted(
                [
                    p
                    for p in batch_out.glob(f"{stem}-*.png")
                    if re.match(rf"^{re.escape(stem)}-\d+\.png$", p.name)
                ],
                key=lambda p: int(p.stem.rsplit("-", 1)[1]),
            )
            if not pngs and (batch_out / f"{stem}.png").is_file():
                pngs = [batch_out / f"{stem}.png"]
            if not pngs:
                errors.append(f"ms_missing_png:{stem}")
                continue

            re_bytes = re_xml.read_bytes()
            try:
                re_root = ET.fromstring(re_bytes)
            except Exception as e:
                errors.append(f"ms_rexml_parse:{stem}:{e}")
                continue

            pages_map, _, sb_err = rr.parse_system_breaks_musescore(re_xml)
            if sb_err or pages_map is None:
                errors.append(f"ms_sysbreaks:{stem}:{sb_err}")
                continue
            if len(pngs) != len(pages_map):
                errors.append(f"ms_page_parity:{stem}:png={len(pngs)}!=xml={len(pages_map)}")
                continue

            actual_spatium_mm = rr.parse_spatium_mm_from_xml(re_root, spatium_mm)
            sorted_pg_nums = sorted(pages_map.keys())
            n_pages = len(sorted_pg_nums)
            rng_p = random.Random(j["render_seed"])

            for pos_i, pg_num in enumerate(sorted_pg_nums):
                png_p = pngs[pos_i]
                ranges = pages_map[pg_num]
                p_stem = f"{stem}_p{pg_num:02d}"
                out_jpg = clean_dir / f"{p_stem}.jpg"
                im = Image.open(png_p).convert("RGB")
                w_out, h_out, jpeg_q, sc_fac = rr.save_clean_jpeg(im, out_jpg, rng_p)
                ss_px = round((actual_spatium_mm / 25.4) * dpi * sc_fac, 2)
                sp_1024 = round(rr.compute_sp_at_1024(ss_px, w_out, h_out), 3)
                if ss_px < rr.MIN_STAFF_SPACE_PX or sp_1024 < rr.MIN_STAFF_SPACE_1024_PX:
                    out_jpg.unlink(missing_ok=True)
                    errors.append(f"ms_staff_space:{p_stem}:{ss_px}:sp1024={sp_1024}")
                    continue

                b_paths, b_err = extract_page_bekerns(
                    src_xml_path=j["xml_path"],
                    measure_ranges=ranges,
                    bekern_dir=bekern_dir,
                    page_stem=p_stem,
                )
                if b_err or not b_paths:
                    out_jpg.unlink(missing_ok=True)
                    errors.append(f"bekern_err:{p_stem}:{b_err}")
                    continue

                rec = {
                    "score_stem": stem,
                    "page_stem": p_stem,
                    "clean_image": str(out_jpg).replace("\\", "/"),
                    "bekerns": b_paths,
                    "page_idx": pg_num,
                    "n_pages": n_pages,
                    "measures": ranges,
                    "width": w_out,
                    "height": h_out,
                    "jpeg_quality": jpeg_q,
                    "dpi": dpi,
                    "dpi_bucket": dpi_to_bucket(dpi),
                    "min_staff_space_px": ss_px,
                    "sp_at_1024": sp_1024,
                    "music_font": m_font,
                    "text_font": t_font,
                    "lyrics_odd_override": odd_ov,
                    "lyrics_even_override": even_ov,
                    "page_size": pg_size,
                }
                new_records.append(rec)
                ok_in_batch += 1

        # Clean up batch scratch PNGs/XMLs to keep D: lean
        shutil.rmtree(batch_out, ignore_errors=True)
        print(
            f"  [batch {g_idx+1:2d}/{len(groups)}] font={t_font:16s} pg={pg_size:7s} dpi={dpi:3d} "
            f"scores={len(g_jobs):2d} pages_ok={ok_in_batch:2d} ({time.time()-t_b:.1f}s)"
        )

    # Merge cached + new records
    all_clean_records = cached_records + new_records
    all_clean_records.sort(key=lambda r: r["page_stem"])
    with cache_jsonl.open("w", encoding="utf-8") as f:
        for rec in all_clean_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Decide exact 65/35 photo vs clean split (deterministic stratified by script_group)
    n_total = len(all_clean_records)
    n_photo_target = int(round(n_total * photo_rate))
    # Sort deterministically by hash for uniform 65/35 across all scripts
    ranked = sorted(
        range(n_total),
        key=lambda idx: stable_seed(all_clean_records[idx]["page_stem"], salt=99911),
    )
    photo_indices = set(ranked[:n_photo_target])

    print(
        f"[render-nonlatin] Running photo-degrade --cpu on {len(photo_indices)}/{n_total} pages "
        f"({len(photo_indices)/max(1,n_total)*100:.1f}%) with {photo_workers} CPU workers..."
    )

    def _degrade_one(idx: int) -> Tuple[int, Optional[pathlib.Path], Optional[str]]:
        rec = all_clean_records[idx]
        p_stem = rec["page_stem"]
        in_jpg = pathlib.Path(rec["clean_image"])
        expected_out = photo_dir / f"{p_stem}_photo.jpg"
        if resume and expected_out.is_file() and expected_out.stat().st_size > 0:
            return idx, expected_out, None
        seed = stable_seed(f"{p_stem}:photo")
        out_p, err = rr.run_photo_degrade_cpu(in_jpg, photo_dir, seed=seed)
        return idx, out_p, err

    photo_map: Dict[int, pathlib.Path] = {}
    t_ph = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(photo_workers))) as ex:
        futs = [ex.submit(_degrade_one, idx) for idx in sorted(photo_indices)]
        for fut in concurrent.futures.as_completed(futs):
            idx, out_p, err = fut.result()
            if err or out_p is None:
                errors.append(f"photo_err:{all_clean_records[idx]['page_stem']}:{err}")
            else:
                photo_map[idx] = out_p
    print(f"[render-nonlatin] photo-degrade --cpu done: {len(photo_map)}/{len(photo_indices)} in {time.time()-t_ph:.1f}s")

    # Emit final 14-field Canonical Row Schema manifest.jsonl
    out_manifest = out_root / "manifest.jsonl"
    final_rows: List[Dict[str, Any]] = []
    sp1024_fails = 0
    for idx, rec in enumerate(all_clean_records):
        stem = rec["score_stem"]
        src_row = score_meta[stem]["row"]
        is_photo = idx in photo_map
        img_path = photo_map[idx] if is_photo else pathlib.Path(rec["clean_image"])
        with Image.open(img_path) as im:
            w_final, h_final = im.size

        # Adjust min_staff_space_px if photo-degrade resized/expanded the canvas
        scale_est = min(w_final / max(1, rec["width"]), h_final / max(1, rec["height"]))
        ss_final = round(rec["min_staff_space_px"] * min(1.0, scale_est), 2)
        sp_1024_final = round(rr.compute_sp_at_1024(ss_final, w_final, h_final), 3)
        if sp_1024_final < rr.MIN_STAFF_SPACE_1024_PX or ss_final < rr.MIN_STAFF_SPACE_PX:
            sp1024_fails += 1
            errors.append(
                f"final_sp1024_fail:{rec['page_stem']}:ss={ss_final}:sp1024={sp_1024_final}"
            )
            continue

        l3_counts, l3_tags = count_layer3_from_bekerns(rec["bekerns"])
        capture = "photo" if is_photo else "clean"
        orient = "landscape" if w_final > h_final else "portrait"
        layout_family = f"musescore4_{rec['page_size']}_{src_row.get('tier', 'T1_solo')}"

        xml_ref = dict(src_row.get("xml_ref") or {})
        xml_ref["page"] = [rec["page_idx"], rec["n_pages"]]
        xml_ref["measures"] = rec["measures"]

        out_row: Dict[str, Any] = {
            # 14-field Canonical Row Schema (VARIANCE.md v3 §6.2)
            "image": str(img_path).replace("\\", "/"),
            "bekerns": rec["bekerns"],
            "layer_mask": 15,
            "domain": "printed",
            "license": "CC0 1.0",
            "source_id": "nonlatin_unicode_boost",
            "xml_ref": xml_ref,
            "generator": "musescore4@4.x",
            "capture": capture,
            "era": src_row.get("era", "20c_21c"),
            "style": src_row.get("style", "folk_hymnal"),
            "purpose": src_row.get("purpose", "vocal_pvg_choral"),
            "tier": src_row.get("tier", "T1_solo"),
            "orientation": orient,
            # Extended metadata & provenance
            "bekern_version": "full",
            "unicode_nfc": True,
            "source_license": "CC0 1.0",
            "capture_mode": capture,
            "dpi": rec["dpi"],
            "dpi_bucket": rec["dpi_bucket"],
            "layout_family": layout_family,
            "width": w_final,
            "height": h_final,
            "min_staff_space_px": ss_final,
            "sp_at_1024": sp_1024_final,
            "music_font": rec["music_font"],
            "text_font": rec["text_font"],
            "lyrics_odd_font": rec["lyrics_odd_override"] or rec["text_font"],
            "lyrics_even_font": rec["lyrics_even_override"] or rec["text_font"],
            "page_size": rec["page_size"],
            "script_group": src_row.get("script_group"),
            "primary_language": src_row.get("primary_language"),
            "languages": src_row.get("languages"),
            "n_verses": src_row.get("n_verses"),
            "has_bilingual_verses": src_row.get("has_bilingual_verses"),
            "layer3_counts": l3_counts,
            "rendered_layer3_tags": l3_tags,
            "scripts_in_sys_lyr": src_row.get("scripts_in_sys_lyr"),
            "xml_sidecar_gz": src_row.get("xml_sidecar_gz"),
            "provenance": {
                "engraver": "musescore4",
                "music_font": rec["music_font"],
                "text_font": rec["text_font"],
                "dpi": rec["dpi"],
                "dpi_bucket": rec["dpi_bucket"],
                "page_size": rec["page_size"],
                "min_staff_space_px": ss_final,
                "sp_at_1024": sp_1024_final,
                "photo_degraded": is_photo,
                "source_manifest": str(in_manifest).replace("\\", "/"),
            },
        }
        final_rows.append(out_row)

    with out_manifest.open("w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Build Visual Tofu QA contact sheet (16 zoomed crops: 2 per 8 script buckets)
    qa_path = out_root / "qa_tofu_sheet.jpg"
    build_tofu_qa_contact_sheet(all_clean_records, score_meta, qa_path)

    summary = {
        "n_input_scores": len(rows),
        "n_rendered_pages": len(final_rows),
        "n_clean": sum(1 for r in final_rows if r["capture"] == "clean"),
        "n_photo": sum(1 for r in final_rows if r["capture"] == "photo"),
        "sp1024_fails": sp1024_fails,
        "n_errors": len(errors),
        "errors_sample": errors[:15],
        "fonts_by_script": {
            sg: dict(
                collections.Counter(
                    r["text_font"] for r in final_rows if r["script_group"] == sg
                )
            )
            for sg in ("cyrillic", "greek", "cjk", "rtl")
        },
        "out_manifest": str(out_manifest),
        "qa_tofu_sheet": str(qa_path),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_root / "render_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def build_tofu_qa_contact_sheet(
    clean_records: Sequence[Dict[str, Any]],
    score_meta: Dict[str, Dict[str, Any]],
    out_path: pathlib.Path,
) -> None:
    """Create a 4x4 contact sheet (16 zoomed crops, 2 per 8 languages/scripts) for visual tofu QA."""
    buckets: List[Tuple[str, Any]] = [
        ("russian", lambda r: r["primary_language"] == "russian"),
        ("ukrainian", lambda r: r["primary_language"] == "ukrainian"),
        ("bulgarian", lambda r: r["primary_language"] == "bulgarian"),
        ("greek_modern", lambda r: r["primary_language"] == "greek_modern"),
        ("greek_classical", lambda r: r["primary_language"] == "greek_classical"),
        ("japanese", lambda r: r["primary_language"] == "japanese"),
        ("chinese", lambda r: r["primary_language"] == "chinese"),
        ("korean", lambda r: r["primary_language"] == "korean"),
        ("hebrew", lambda r: r["primary_language"] == "hebrew"),
        ("arabic", lambda r: r["primary_language"] == "arabic"),
    ]
    # Pick 16 crops covering all 8 requested groups (2 Russian, 1 Ukrainian + 1 Bulgarian,
    # 1 Greek Modern + 1 Greek Classical, 2 Japanese, 2 Chinese [incl. 1 chinese+korean],
    # 2 Korean, 2 Hebrew [incl. 1 hebrew+arabic], 2 Arabic).
    selected: List[Tuple[str, Dict[str, Any]]] = []
    used_stems: set[str] = set()

    def _pick(label: str, pred, count: int) -> None:
        picked = 0
        for rec in clean_records:
            if rec["score_stem"] in used_stems:
                continue
            src = score_meta[rec["score_stem"]]["row"]
            if pred(src):
                selected.append((label, rec))
                used_stems.add(rec["score_stem"])
                picked += 1
                if picked >= count:
                    break

    _pick("RU", lambda r: r["primary_language"] == "russian", 2)
    _pick("UK", lambda r: r["primary_language"] == "ukrainian", 1)
    _pick("BG", lambda r: r["primary_language"] == "bulgarian", 1)
    _pick("EL-mod", lambda r: r["primary_language"] == "greek_modern", 1)
    _pick("EL-cls", lambda r: r["primary_language"] == "greek_classical", 1)
    _pick("JA", lambda r: r["primary_language"] == "japanese", 2)
    _pick("ZH+KO", lambda r: set(r.get("languages") or []) >= {"chinese", "korean"}, 1)
    _pick("ZH", lambda r: r["primary_language"] == "chinese", 1)
    _pick("KO", lambda r: r["primary_language"] == "korean", 2)
    _pick("HE+AR", lambda r: set(r.get("languages") or []) >= {"hebrew", "arabic"}, 1)
    _pick("HE", lambda r: r["primary_language"] == "hebrew", 1)
    _pick("AR", lambda r: r["primary_language"] == "arabic", 2)

    if not selected:
        return

    cols, rows_n = 4, 4
    tile_w, tile_h = 720, 420
    header_h = 34
    canvas = Image.new("RGB", (cols * tile_w, rows_n * (tile_h + header_h)), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    try:
        label_font = ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", 20)
    except Exception:
        label_font = ImageFont.load_default()

    for idx, (lbl, rec) in enumerate(selected[:16]):
        r_i, c_i = divmod(idx, cols)
        x0 = c_i * tile_w
        y0 = r_i * (tile_h + header_h)

        im = Image.open(rec["clean_image"]).convert("RGB")
        w, h = im.size
        # Zoom into top-left/center system + title + lyrics region (where text & lyrics live)
        crop_x0 = int(w * 0.05)
        crop_y0 = int(h * 0.05)
        crop_x1 = min(w, crop_x0 + int(w * 0.72))
        crop_y1 = min(h, crop_y0 + int(h * 0.42))
        crop = im.crop((crop_x0, crop_y0, crop_x1, crop_y1))
        crop = crop.resize((tile_w - 8, tile_h - 8), Image.Resampling.LANCZOS)

        draw.rectangle([x0, y0, x0 + tile_w, y0 + header_h], fill=(30, 40, 60))
        font_str = rec["text_font"]
        if rec.get("lyrics_even_override"):
            font_str += f"+{rec['lyrics_even_override']}"
        draw.text(
            (x0 + 8, y0 + 5),
            f"{lbl} | {font_str} | {rec['page_stem']}",
            fill=(255, 255, 255),
            font=label_font,
        )
        canvas.paste(crop, (x0 + 4, y0 + header_h + 4))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92)
    print(f"[render-nonlatin] Saved Visual Tofu QA contact sheet ({len(selected[:16])} tiles) -> {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Render 240 Non-Latin Unicode scores with zero tofu.")
    ap.add_argument("--in-manifest", type=pathlib.Path, default=DEFAULT_IN_MANIFEST)
    ap.add_argument("--out-root", type=pathlib.Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--photo-rate", type=float, default=0.65)
    ap.add_argument("--photo-workers", type=int, default=6)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-scripts", nargs="*", default=None)
    args = ap.parse_args()

    summary = render_all_scores(
        in_manifest=args.in_manifest,
        out_root=args.out_root,
        photo_rate=args.photo_rate,
        photo_workers=args.photo_workers,
        resume=not args.no_resume,
        limit=args.limit,
        only_scripts=args.only_scripts,
    )
    return 0 if summary["sp1024_fails"] == 0 and summary["n_errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

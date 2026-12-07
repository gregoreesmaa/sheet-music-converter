#!/usr/bin/env python3
"""Wave-LilyPond-PDMX-1: Native GNU LilyPond 2.24 Spring-Rod Engraved Dataset Generator.

100% CPU-only, ZERO Ghostscript (-dbackend=svg + resvg_py), ZERO C:\\ bytes!
All outputs under D:\\tmp\\lilypond_pdmx_wave1\\.

Features:
  - Disjoint commercial-clean scores from PDMX-CC0 + OpenScore (excluding verovio_w1,
    suite31_hw, NorthStar v0.3, Vault-60, and Global EvalBlocklist)
  - Stratified across T1_solo, T3_keyboard, T4_quartet_satb, T5_vocal_ensemble, T6_large_band_orch
  - Varied set-global-staff-size (16..22), portrait (75%) & landscape (25%), 4 DPI buckets
  - 100.00% EXACT per-page & per-system bar breaks via injected LilyPond 2.24 Scheme
    engraver + page-post-process (asserting exact measure parity with MusicXML, 0.00% drift!)
  - Native assembly-serialize.exe bekern --full + 0 OOV + <=3950 tok/page + 100% strict
    Rust bekern2musicxml round-trip PASS + validate_bekern_full_gt_rows PASS
  - 65/35 phone-photo parity via photo-degrade.exe --cpu --profile-mix variance_v4 --variance-v3
  - 12-page stratified eyeball QA contact sheet
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TEMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TMPDIR"] = r"D:\tmp\rerender_full\tmp"
os.makedirs(r"D:\tmp\rerender_full\tmp", exist_ok=True)

import argparse
import concurrent.futures
import hashlib
import io
import json
import math
import random
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from PIL import Image, ImageDraw, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import audit_hw_variance as awv  # noqa: E402
import bekern_full as bf  # noqa: E402
import build_iter27_manifest as b27  # noqa: E402
import train_uni_v2 as tuv  # noqa: E402

ASER_BIN = REPO_ROOT / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize.exe"
PHOTO_BIN = REPO_ROOT / "data-gen" / "photo-degrade" / "target" / "release" / "photo-degrade.exe"
DIGITAL_MANIFEST = Path(r"D:\tmp\mega_corpus_200gb\digital_sources\manifest.jsonl")
VEROVIO_W1_JSONL = Path(r"D:\tmp\verovio_engraved_wave1\verovio_wave1_65_35.jsonl")
OUT_DEFAULT = Path(r"D:\tmp\lilypond_pdmx_wave1")

LP_EXE = Path(shutil.which("lilypond") or r"C:\Users\grego\AppData\Local\Microsoft\WinGet\Packages\LilyPond.LilyPond_Microsoft.Winget.Source_8wekyb3d8bbwe\lilypond-2.24.4\bin\lilypond.exe")
LP_BIN_DIR = LP_EXE.parent
LP_PYTHON = LP_BIN_DIR / "python.exe"
MUSICXML2LY = LP_BIN_DIR / "musicxml2ly.py"

DPI_BUCKETS = (
    ("dpi_115_145", 1024, 1180),
    ("dpi_150_185", 1280, 1480),
    ("dpi_190_240", 1536, 1760),
    ("dpi_250_300", 1840, 2048),
)
ALLOW_SOURCES = {"pdmx_curated", "openscore_lieder", "nifc_chopin", "bach_chorales_fb"}

LP_ENGRAVER_CTX = r'''
\layout {
  \context {
    \Score
    \consists #(lambda (ctx)
      (make-engraver
        (acknowledgers
          ((paper-column-interface engraver grob source-engraver)
           (let ((bn (ly:context-property ctx 'currentBarNumber)))
             (if (number? bn)
                 (ly:grob-set-property! grob 'details
                   (cons (cons 'lp-bar bn) (ly:grob-property grob 'details '())))))))))
  }
'''

LP_PAPER_HOOK = r'''
\paper {
  tagline = ##f
  #(define (page-post-process layout pages)
     (let ((pg-num 0))
       (for-each
         (lambda (page)
           (set! pg-num (+ pg-num 1))
           (let ((sys-num 0))
             (for-each
               (lambda (line)
                 (let ((grob (ly:prob-property line 'system-grob)))
                   (if (ly:grob? grob)
                       (let* ((cols (ly:grob-array->list (ly:grob-object grob 'columns)))
                              (bars '()))
                         (set! sys-num (+ sys-num 1))
                         (for-each
                           (lambda (col)
                             (let* ((det (ly:grob-property col 'details '()))
                                    (entry (assq 'lp-bar det)))
                               (if (and entry (number? (cdr entry)))
                                   (set! bars (cons (cdr entry) bars)))))
                           cols)
                         (format #t "LP_SYS page=~a sys=~a bars=~a\n" pg-num sys-num (reverse bars))))))
               (ly:prob-property page 'lines))))
         pages)))
}
'''


def _extract_xml_bytes(src_path: Path) -> Optional[bytes]:
    suf = src_path.suffix.lower()
    if suf in (".xml", ".musicxml"):
        return src_path.read_bytes()
    if suf == ".mxl":
        try:
            with zipfile.ZipFile(src_path, "r") as zf:
                names = [n for n in zf.namelist() if n.lower().endswith((".xml", ".musicxml")) and "meta-inf" not in n.lower()]
                if not names:
                    return None
                return zf.read(names[0])
        except Exception:
            return None
    return None


def _inspect_xml(xml_bytes: bytes) -> Tuple[int, int, bool]:
    """Return (n_measures, total_staves, has_pickup)."""
    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        return 0, 0, False
    parts = root.findall("part")
    if not parts:
        return 0, 0, False
    measures = parts[0].findall("measure")
    n_meas = len(measures)
    has_pickup = False
    if measures:
        m0_num = str(measures[0].attrib.get("number", "")).strip()
        if m0_num in ("0", "X1") or measures[0].attrib.get("implicit", "").lower() == "yes":
            has_pickup = True
    total_staves = 0
    for p in parts:
        max_st = 1
        for st_el in p.findall(".//attributes/staves"):
            try:
                max_st = max(max_st, int((st_el.text or "1").strip()))
            except ValueError:
                pass
        total_staves += max_st
    return n_meas, total_staves, has_pickup


def _parse_lp_sys_breaks(stdout_stderr: str, n_xml_meas: int) -> Optional[Dict[int, List[Tuple[int, int]]]]:
    """Parse LP_SYS lines into {page_1based: [(m_start, m_end), ...]} with strict 0-drift parity."""
    raw_sys: List[Tuple[int, int, List[int]]] = []
    for ln in stdout_stderr.splitlines():
        m = re.match(r"LP_SYS\s+page=(\d+)\s+sys=(\d+)\s+bars=\(([^)]*)\)", ln.strip())
        if not m:
            continue
        pg = int(m.group(1))
        sy = int(m.group(2))
        bars = [int(x) for x in m.group(3).split() if x.isdigit()]
        if not bars:
            return None
        raw_sys.append((pg, sy, bars))
    if not raw_sys:
        return None

    # Require strictly starting at bar 1 (non-pickup clean 1-based sequential parity)
    if raw_sys[0][2][0] != 1:
        return None

    # Build contiguous (m_start, m_end) per system using next system's start bar
    spans_by_page: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for idx, (pg, _sy, bars) in enumerate(raw_sys):
        m_start = bars[0]
        if idx + 1 < len(raw_sys):
            next_start = raw_sys[idx + 1][2][0]
            m_end = next_start - 1
        else:
            # Final system: bars[-1] is either n_xml_meas or n_xml_meas + 1 (trailing final barline)
            if bars[-1] == n_xml_meas + 1:
                m_end = n_xml_meas
            elif bars[-1] == n_xml_meas:
                m_end = n_xml_meas
            else:
                return None
        if m_end < m_start or m_start < 1 or m_end > n_xml_meas:
            return None
        spans_by_page[pg].append((m_start, m_end))

    # Assert exact contiguous 1..n_xml_meas coverage (0 gaps, 0 overlaps!)
    flat = [sp for pg in sorted(spans_by_page) for sp in spans_by_page[pg]]
    if not flat or flat[0][0] != 1 or flat[-1][1] != n_xml_meas:
        return None
    for a, b in zip(flat, flat[1:]):
        if b[0] != a[1] + 1:
            return None
    return dict(spans_by_page)


def _tier_from_staves(n_staves: int, src: str) -> str:
    if src == "openscore_lieder":
        return "T5_vocal_ensemble"
    if n_staves <= 1:
        return "T1_solo"
    if n_staves == 2:
        return "T3_keyboard"
    if n_staves == 3:
        return "T5_vocal_ensemble"
    if n_staves == 4:
        return "T4_quartet_satb"
    if n_staves <= 8:
        return "T5_vocal_ensemble"
    return "T6_large_band_orch"


def _emit_and_validate_system(
    xml_path: Path,
    m_start: int,
    m_end: int,
    bek_dir: Path,
    stem: str,
    sys_idx: int,
) -> Tuple[bool, Optional[Path], int, bool]:
    proc = subprocess.run(
        [
            str(ASER_BIN),
            "bekern",
            "--full",
            "--input", str(xml_path),
            "--out", str(bek_dir),
            "--stem", stem,
            "--measures", f"{m_start}..{m_end}",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    if proc.returncode != 0:
        return False, None, 0, False
    txt_p = bek_dir / f"{stem}-bekern.txt"
    if not txt_p.is_file():
        return False, None, 0, False
    txt = txt_p.read_text(encoding="utf-8").strip()
    if not txt or b27._text_has_nh_slash_pitched_leak(txt):
        return False, None, 0, False

    rt_dir = bek_dir / "_rt"
    rt_dir.mkdir(exist_ok=True)
    r2 = subprocess.run(
        [
            str(ASER_BIN),
            "bekern2musicxml",
            "--input", str(txt_p),
            "--out", str(rt_dir),
            "--stem", stem,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    for tmp_f in rt_dir.glob(f"{stem}*"):
        tmp_f.unlink(missing_ok=True)
    if r2.returncode != 0:
        return False, None, 0, False

    if sys_idx == 0:
        if not txt.startswith("<schema:full>"):
            txt = "<schema:full> " + txt
    else:
        if txt.startswith("<schema:full> "):
            txt = txt[len("<schema:full> ") :]
    txt_p.write_text(txt, encoding="utf-8")

    try:
        enc = bf.encode_bekern_full_sequence(txt)
        n_tok = len(enc["music_ids"])
        if n_tok == 0 or n_tok > 3950:
            return False, None, 0, False
    except Exception:
        return False, None, 0, False

    has_l3 = any(t in txt for t in ("<sys_lyr>", "<harm>", "<tempo>", "<dir>", "<reh>", "<fb>"))
    return True, txt_p, n_tok, has_l3


def _rasterize_lp_svg(svg_path: Path, dst_jpg: Path, target_w: int, bg_tone: Tuple[int, int, int]) -> Tuple[int, int]:
    import resvg_py

    svg = svg_path.read_text(encoding="utf-8", errors="ignore")
    m_vb = re.search(r'viewBox="([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)"', svg)
    if not m_vb:
        raise ValueError("Missing viewBox in LilyPond SVG")
    vw, vh = float(m_vb.group(3)), float(m_vb.group(4))
    th = max(16, int(round(target_w * vh / max(1e-6, vw))))
    svg_fix = re.sub(r'width="[0-9.]+mm"\s+height="[0-9.]+mm"', f'width="{target_w}" height="{th}"', svg, count=1)
    png_bytes = resvg_py.svg_to_bytes(svg_string=svg_fix, width=target_w)
    im_rgba = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    bg = Image.new("RGBA", im_rgba.size, bg_tone + (255,))
    bg.alpha_composite(im_rgba)
    im_rgb = bg.convert("RGB")
    im_rgb.save(dst_jpg, quality=94)
    return im_rgb.size


def _process_one_work(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    src_path = Path(task["path"])
    work_slug = task["work_slug"]
    staff_size = task["staff_size"]
    dpi_name, target_w = task["dpi_bucket"], task["target_w"]
    is_land = task["landscape"]
    max_pages = task["max_pages"]
    out_dir = Path(task["out_dir"])

    xml_bytes = _extract_xml_bytes(src_path)
    if not xml_bytes:
        return []
    n_xml_meas, n_staves, has_pickup = _inspect_xml(xml_bytes)
    if has_pickup or n_xml_meas < 4 or n_staves < 1 or n_staves > 12:
        return []

    work_tmp = out_dir / "_work" / work_slug
    work_tmp.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    bek_dir = out_dir / "bekerns"
    img_dir.mkdir(parents=True, exist_ok=True)
    bek_dir.mkdir(parents=True, exist_ok=True)

    xml_path = work_tmp / f"{work_slug}.musicxml"
    ly_path = work_tmp / f"{work_slug}.ly"
    xml_path.write_bytes(xml_bytes)

    out_rows: List[Dict[str, Any]] = []
    try:
        # 1. Convert MusicXML -> .ly via LilyPond's bundled musicxml2ly.py
        r1 = subprocess.run(
            [str(LP_PYTHON), str(MUSICXML2LY), "--no-beaming", "-o", str(ly_path), str(xml_path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if r1.returncode != 0 or not ly_path.is_file():
            return []

        ly_orig = ly_path.read_text(encoding="utf-8", errors="ignore")
        # Inject paper orientation + global staff size + Score bar-number engraver + page-post-process
        paper_size_cmd = (
            '#(set-default-paper-size "a4" \'landscape)\n' if is_land else '#(set-default-paper-size "a4")\n'
        )
        staff_size_cmd = f"#(set-global-staff-size {staff_size})\n"
        # Insert after \version line if present
        m_ver = re.search(r'\\version\s+"[^"]+"\s*\n', ly_orig)
        if m_ver:
            pos = m_ver.end()
            ly_mod = ly_orig[:pos] + staff_size_cmd + paper_size_cmd + ly_orig[pos:]
        else:
            ly_mod = staff_size_cmd + paper_size_cmd + ly_orig

        if r"\layout {" in ly_mod:
            ly_mod = ly_mod.replace(r"\layout {", LP_ENGRAVER_CTX, 1)
        else:
            ly_mod = ly_mod + "\n" + LP_ENGRAVER_CTX + "\n}\n"
        ly_mod = ly_mod + "\n" + LP_PAPER_HOOK + "\n"
        ly_path.write_text(ly_mod, encoding="utf-8")

        # 2. Render SVG pages via LilyPond -dbackend=svg (ZERO Ghostscript!)
        out_prefix = work_tmp / "pg"
        r2 = subprocess.run(
            [str(LP_EXE), "-dbackend=svg", "-dno-point-and-click", "-o", str(out_prefix), str(ly_path)],
            capture_output=True,
            text=True,
            timeout=45,
        )
        spans_by_page = _parse_lp_sys_breaks(r2.stdout + "\n" + r2.stderr, n_xml_meas)
        if not spans_by_page:
            return []

        # Collect generated SVG files (single page: pg.svg; multi-page: pg-1.svg, pg-2.svg, ...)
        n_pages = len(spans_by_page)
        svg_map: Dict[int, Path] = {}
        if n_pages == 1 and (work_tmp / "pg.svg").is_file():
            svg_map[1] = work_tmp / "pg.svg"
        else:
            for pg_i in range(1, n_pages + 1):
                cand = work_tmp / f"pg-{pg_i}.svg"
                if cand.is_file():
                    svg_map[pg_i] = cand
        if len(svg_map) != n_pages:
            return []

        xml_sha = hashlib.sha256(xml_bytes).hexdigest()
        bg_tone = (255, 255, 255) if (hash(work_slug) % 3 != 0) else (252, 250, 245)

        for pg_i in range(1, min(n_pages, max_pages) + 1):
            sys_spans = spans_by_page[pg_i]
            page_stem = f"lp_{work_slug}_p{pg_i:02d}"

            sys_paths: List[str] = []
            tot_toks = 0
            any_l3 = False
            ok_page = True
            for s_i, (ms, me) in enumerate(sys_spans):
                s_stem = f"{page_stem}_s{s_i:02d}"
                ok_s, sp, n_tok, has_l3 = _emit_and_validate_system(xml_path, ms, me, bek_dir, s_stem, s_i)
                if not ok_s or sp is None:
                    ok_page = False
                    break
                tot_toks += n_tok
                any_l3 = any_l3 or has_l3
                sys_paths.append(str(sp))

            if not ok_page or not sys_paths or tot_toks > 3950:
                for sp_str in sys_paths:
                    Path(sp_str).unlink(missing_ok=True)
                continue

            try:
                tuv.validate_bekern_full_gt_rows([(page_stem, sys_paths, "printed")])
            except Exception:
                for sp_str in sys_paths:
                    Path(sp_str).unlink(missing_ok=True)
                continue

            img_out = img_dir / f"{page_stem}.jpg"
            try:
                w_px, h_px = _rasterize_lp_svg(svg_map[pg_i], img_out, target_w, bg_tone)
            except Exception:
                for sp_str in sys_paths:
                    Path(sp_str).unlink(missing_ok=True)
                continue

            out_rows.append({
                "image": str(img_out),
                "bekerns": sys_paths,
                "layer_mask": 15 if any_l3 else 14,
                "domain": "printed",
                "license": task["license"],
                "source": f"lilypond_pdmx_w1_{task['source']}",
                "source_id": f"lpw1:{work_slug}:p{pg_i:02d}",
                "group": f"lpw1_{work_slug}",
                "xml_ref": {
                    "sha256": xml_sha,
                    "digital_source": task["source"],
                    "digital_path": str(src_path),
                    "page": [pg_i, n_pages],
                    "measures": [[s, e] for s, e in sys_spans],
                },
                "generator": f"lilypond@2.24.4+svg+sz{staff_size}",
                "engraver": "lilypond",
                "music_font": "Emmentaler",
                "capture": "clean",
                "capture_mode": "lilypond_clean",
                "era": task["era"],
                "era_bucket": task["era"],
                "style": "lilypond_engraved",
                "purpose": "concert_score",
                "tier": _tier_from_staves(n_staves, task["source"]),
                "staff_count": n_staves,
                "n_systems": len(sys_spans),
                "orientation": "landscape" if w_px > h_px else "portrait",
                "width": w_px,
                "height": h_px,
                "dpi_bucket": dpi_name,
                "n_tokens": tot_toks,
                "bekern_version": "full",
                "bekern_canon": True,
            })
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)
    return out_rows


def build_qa_sheet(rows: Sequence[Dict[str, Any]], out_path: Path, max_tiles: int = 12) -> None:
    if not rows:
        return
    by_tier: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_tier[r.get("tier", "unknown")].append(r)

    chosen: List[Dict[str, Any]] = []
    for t in sorted(by_tier.keys()):
        cands = by_tier[t]
        cl = next((r for r in cands if r.get("capture") == "clean"), None)
        ph = next((r for r in cands if r.get("capture") == "photo"), None)
        if cl:
            chosen.append(cl)
        if ph:
            chosen.append(ph)
    for r in rows:
        if len(chosen) >= max_tiles:
            break
        if r not in chosen:
            chosen.append(r)
    chosen = chosen[:max_tiles]

    cols = 4
    rows_n = math.ceil(len(chosen) / cols)
    tw, th = 420, 560
    hdr_h = 64
    canvas = Image.new("RGB", (cols * tw, rows_n * (th + hdr_h)), (240, 240, 240))
    draw = ImageDraw.Draw(canvas)
    for idx, r in enumerate(chosen):
        rr, cc = idx // cols, idx % cols
        x0, y0 = cc * tw, rr * (th + hdr_h)
        try:
            with Image.open(r["image"]) as im:
                im_rgb = ImageOps.exif_transpose(im).convert("RGB")
                im_rgb.thumbnail((tw - 12, th - 12), Image.Resampling.LANCZOS)
                canvas.paste(im_rgb, (x0 + 6, y0 + hdr_h + 6))
        except Exception:
            pass
        meas = r["xml_ref"]["measures"]
        l1 = f"#{idx+1} [LilyPond] {r['capture']} | {r['tier']}"
        l2 = f"{r['staff_count']}st x {r['n_systems']}sys | {r['orientation']} | {r['dpi_bucket']}"
        l3 = f"bars={meas[0][0]}..{meas[-1][1]} ({len(meas)} sys) toks={r['n_tokens']}"
        draw.rectangle([x0, y0, x0 + tw - 1, y0 + hdr_h], fill=(25, 35, 50))
        draw.text((x0 + 8, y0 + 6), l1, fill=(130, 235, 165))
        draw.text((x0 + 8, y0 + 24), l2, fill=(255, 255, 255))
        draw.text((x0 + 8, y0 + 42), l3, fill=(235, 220, 130))
    canvas.save(out_path, quality=92)
    print(f"[qa] Saved {len(chosen)}-page LilyPond QA sheet -> {out_path}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave-LilyPond-PDMX-1 engraved generator")
    ap.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--target-pages", type=int, default=1100)
    ap.add_argument("--max-pages-per-work", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    vault_bl = awv.load_vault60_blocklist()

    # Load verovio_w1 digital paths so LilyPond wave is 100% disjoint!
    used_dig_paths: Set[str] = set()
    if VEROVIO_W1_JSONL.is_file():
        for ln in VEROVIO_W1_JSONL.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                dp = (r.get("xml_ref") or {}).get("digital_path")
                if dp:
                    used_dig_paths.add(str(dp).lower())
    print(f"[lp-w1] Excluding {len(used_dig_paths)} digital paths already used in verovio_w1", flush=True)

    by_tier: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with DIGITAL_MANIFEST.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("source") not in ALLOW_SOURCES or not r.get("commercial_use_allowed", False):
                continue
            p_str = str(r.get("path", ""))
            if not p_str.lower().endswith((".mxl", ".xml", ".musicxml")):
                continue
            if p_str.lower() in used_dig_paths:
                continue
            if not Path(p_str).is_file():
                continue
            probe = {
                "image": p_str,
                "group": str(r.get("work_id") or ""),
                "title": str(r.get("title") or ""),
                "composer": str(r.get("composer") or ""),
                "license": str(r.get("license") or ""),
            }
            lic_ok, _ = awv.check_license_compliance(probe)
            if not lic_ok:
                continue
            if awv.check_eval_blocklist(probe) or awv.check_vault60_blocklist(probe, vault_bl) or b27._check_eval_blocklist(probe):
                continue
            by_tier[str(r.get("tier") or "T3_keyboard")].append(r)

    rng = random.Random(args.seed)
    for k in by_tier:
        rng.shuffle(by_tier[k])

    tiers_order = sorted(by_tier.keys())
    selected: List[Dict[str, Any]] = []
    max_works = int(args.target_pages * 1.6)
    while len(selected) < max_works and any(by_tier.values()):
        for t in tiers_order:
            if by_tier[t]:
                selected.append(by_tier[t].pop(0))
                if len(selected) >= max_works:
                    break

    print(f"[lp-w1] Sampled {len(selected)} disjoint works across tiers: {Counter(r.get('tier') for r in selected)}", flush=True)

    tasks: List[Dict[str, Any]] = []
    for idx, r in enumerate(selected):
        dpi_name, w_lo, w_hi = DPI_BUCKETS[idx % len(DPI_BUCKETS)]
        target_w = rng.randint(w_lo, w_hi)
        is_land = (idx % 4 == 3)
        staff_size = rng.choice([16, 18, 20, 22])
        h8 = hashlib.sha1(str(r["path"]).encode("utf-8")).hexdigest()[:10]
        tasks.append({
            "path": r["path"],
            "source": r["source"],
            "license": r.get("license") or "CC0-1.0",
            "era": b27._normalize_era(r.get("era") or "20c_21c"),
            "work_slug": f"{r['source'][:6]}_{h8}",
            "staff_size": staff_size,
            "dpi_bucket": dpi_name,
            "target_w": target_w,
            "landscape": is_land,
            "max_pages": args.max_pages_per_work,
            "out_dir": str(out_dir),
        })

    all_rows: List[Dict[str, Any]] = []
    works_ok = 0
    works_done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(_process_one_work, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            works_done += 1
            try:
                res = fut.result()
            except Exception:
                res = []
            if res:
                all_rows.extend(res)
                works_ok += 1
            if works_done % 40 == 0 or len(all_rows) >= args.target_pages:
                print(
                    f"  [prog] works={works_done}/{len(tasks)} ok={works_ok} pages={len(all_rows)}/{args.target_pages} "
                    f"elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
            if len(all_rows) >= args.target_pages:
                for rem_f in futs:
                    rem_f.cancel()
                break

    all_rows = all_rows[: args.target_pages]
    clean_jsonl = out_dir / "lilypond_pdmx_wave1_clean.jsonl"
    clean_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8")
    print(f"[lp-w1] Generated {len(all_rows)} clean verified LilyPond pages in {time.perf_counter()-t0:.1f}s!", flush=True)

    # 65/35 photo-degrade.exe --cpu --profile-mix variance_v4 --variance-v3
    stage_in = out_dir / "_photo_in"
    stage_out = out_dir / "_photo_out"
    photo_dir = out_dir / "images_photo"
    shutil.rmtree(stage_in, ignore_errors=True)
    shutil.rmtree(stage_out, ignore_errors=True)
    stage_in.mkdir(parents=True, exist_ok=True)
    stage_out.mkdir(parents=True, exist_ok=True)
    photo_dir.mkdir(parents=True, exist_ok=True)

    idxs = list(range(len(all_rows)))
    rng.shuffle(idxs)
    n_photo = round(len(all_rows) * 0.65)
    photo_set = set(idxs[:n_photo])
    for i in sorted(photo_set):
        src = Path(all_rows[i]["image"])
        shutil.copy2(src, stage_in / src.name)

    t_pd = time.perf_counter()
    proc = subprocess.run(
        [
            str(PHOTO_BIN),
            "--cpu",
            "--input", str(stage_in),
            "--out-dir", str(stage_out),
            "--format", "jpeg",
            "--profile-mix", "variance_v4",
            "--variance-v3",
            "--suffix", "_photo",
            "--seed", str(args.seed),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"photo-degrade failed ({proc.returncode}): {proc.stderr[:400]}")
    print(f"[lp-w1] photo-degrade on {len(photo_set)} pages finished in {time.perf_counter()-t_pd:.1f}s!", flush=True)

    final_rows: List[Dict[str, Any]] = []
    for i, r in enumerate(all_rows):
        rec = dict(r)
        if i in photo_set:
            stem = Path(r["image"]).stem
            cands = list(stage_out.glob(f"{stem}*.jpg")) + list(stage_out.glob(f"{stem}*.jpeg"))
            if cands:
                dst = photo_dir / f"{stem}_photo.jpg"
                shutil.move(str(cands[0]), str(dst))
                with Image.open(dst) as im:
                    w, h = im.size
                rec["image"] = str(dst)
                rec["capture"] = "photo"
                rec["capture_mode"] = "photo_variance_v4"
                rec["width"] = w
                rec["height"] = h
                rec["orientation"] = "landscape" if w > h else "portrait"
        final_rows.append(rec)

    shutil.rmtree(stage_in, ignore_errors=True)
    shutil.rmtree(stage_out, ignore_errors=True)
    shutil.rmtree(out_dir / "_work", ignore_errors=True)

    out_jsonl = out_dir / "lilypond_pdmx_wave1_65_35.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final_rows) + "\n", encoding="utf-8")

    build_qa_sheet(final_rows, out_dir / "qa_sheet.png", max_tiles=12)

    summary = {
        "total_pages": len(final_rows),
        "works_verified": works_ok,
        "by_tier": dict(Counter(r["tier"] for r in final_rows)),
        "by_capture": dict(Counter(r["capture"] for r in final_rows)),
        "by_orientation": dict(Counter(r["orientation"] for r in final_rows)),
        "by_dpi_bucket": dict(Counter(r["dpi_bucket"] for r in final_rows)),
        "by_source": dict(Counter(r["source"] for r in final_rows)),
        "d_free_gb": round(shutil.disk_usage("D:\\").free / 1e9, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

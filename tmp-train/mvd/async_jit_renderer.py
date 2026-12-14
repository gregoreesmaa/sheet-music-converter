#!/usr/bin/env python3
"""Infinite Non-Blocking Async JIT Render Engine for UniOMR iter33+.

Spawns low-priority background CPU worker processes (Windows-safe ``spawn``)
that continuously sample random commercial-clean works from a symbolic score
catalog and render fresh clean masters (PNG + exact per-page canonical bekern
+ metadata) across:
  - ``verovio`` (all 5 SMuFL fonts, A4/Letter/B4/A5/Landscape, scale, margins,
    spacing, header/footer, mnumInterval, justifyVertically, line widths,
    svgCss text-font swaps, random valid page index, all 4 VARIANCE.md v5 DPI buckets)
  - ``hw_sim`` (``hw-score-sim`` ``substrate_mode="clean_for_degrade"`` across
    all 214 scribe hands & 20c-21c presets, varied orientation/DPI, preserving
    100% of pen/scribe-time ink defects)
  - Pluggable ``lilypond`` hook (auto-detected if on PATH, cleanly skipped if absent)

Each popped clean master flows directly into ``RustPhotoDegradeWorkerPool``
(65% ``variance_v5`` / 35% clean) inside ``UniFullPageDataset.__getitem__``.
If the bounded async queue is momentarily empty, ``try_pop()`` returns ``None``
immediately (0ms wait / zero GPU stalls).

Strictly CPU-only (``CUDA_VISIBLE_DEVICES=""``).
"""
from __future__ import annotations

import atexit
import collections
import ctypes
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import unicodedata
import uuid
import weakref
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image

MVD_DIR = Path(__file__).resolve().parent
REPO_ROOT = MVD_DIR.parent.parent
HWSIM_ROOT = Path(r"C:\Users\grego\projects\hw-score-sim")

for _p in (MVD_DIR, HWSIM_ROOT / "src", HWSIM_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DEFAULT_ASER_BIN: Path = (
    REPO_ROOT
    / "converter"
    / "assembly-serialize"
    / "target"
    / "release"
    / ("assembly-serialize.exe" if os.name == "nt" else "assembly-serialize")
)

VEROVIO_SMUFL_FONTS: Tuple[str, ...] = (
    "Leipzig",
    "Bravura",
    "Petaluma",
    "Gootville",
    "Leland",
)

VEROVIO_TEXT_FONTS: Tuple[str, ...] = (
    "Georgia",
    "Times New Roman",
    "Garamond",
    "Helvetica",
    "Palatino",
)

# (name, pageWidth_vrv, pageHeight_vrv, width_mm, scale_min, scale_max, is_landscape)
VEROVIO_PAGE_PRESETS: Tuple[Tuple[str, int, int, float, int, int, bool], ...] = (
    ("A4", 2100, 2970, 210.0, 34, 48, False),
    ("Letter", 2159, 2794, 215.9, 34, 48, False),
    ("B4", 2500, 3530, 250.0, 38, 52, False),
    ("A5", 1480, 2100, 148.0, 30, 42, False),
    ("Landscape_A4", 2970, 2100, 297.0, 34, 46, True),
    ("Landscape_Letter", 2794, 2159, 279.4, 34, 46, True),
)

# VARIANCE.md v5 4 DPI buckets
VARIANCE_V5_DPI_BUCKETS: Tuple[int, ...] = (150, 200, 250, 300)

# hw-score-sim page base sizes (portrait & landscape) scaled across 4 DPI buckets
HWSIM_PORTRAIT_BASES: Tuple[Tuple[int, int], ...] = (
    (1240, 1754),  # ~150 DPI A4
    (1448, 2048),  # ~175-200 DPI
    (1600, 2260),  # ~200-250 DPI
    (1800, 2546),  # ~250-300 DPI
)
HWSIM_LANDSCAPE_BASES: Tuple[Tuple[int, int], ...] = (
    (1754, 1240),
    (1920, 1360),
    (2048, 1448),
    (2260, 1600),
)

# 40-slot era cycle: 23 x 20c_21c (57.5%), 10 x 19c (25.0%), 7 x 18c (17.5%)
_ERA_CYCLE_40: Tuple[str, ...] = (
    "20c_21c", "19c", "20c_21c", "18c", "20c_21c",
    "19c", "20c_21c", "20c_21c", "18c", "20c_21c",
    "19c", "20c_21c", "20c_21c", "19c", "18c",
    "20c_21c", "20c_21c", "19c", "20c_21c", "20c_21c",
    "18c", "20c_21c", "19c", "20c_21c", "20c_21c",
    "18c", "19c", "20c_21c", "20c_21c", "20c_21c",
    "19c", "18c", "20c_21c", "20c_21c", "19c",
    "20c_21c", "20c_21c", "18c", "19c", "20c_21c",
)

VEROVIO_COMPAT_FORMATS = frozenset(("musicxml", "mxl", "xml"))
HWSIM_COMPAT_FORMATS = frozenset(("musicxml", "mxl", "xml", "mscx"))
ELIGIBLE_JIT_BUCKETS = frozenset(("printed", "hw_sim"))


def normalize_jit_bucket(domain: str) -> Optional[str]:
    """Map dataset domain name to an eligible JIT bucket ('printed' | 'hw_sim') or None."""
    d = str(domain or "").strip().lower()
    if d == "printed":
        return "printed"
    if d == "hw_sim":
        return "hw_sim"
    return None


def _lower_process_priority() -> None:
    """Lower background worker process priority so it never starves GPU training."""
    try:
        if os.name == "nt":
            # BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, 0x00004000)
        else:
            os.nice(10)
    except Exception:
        pass


def detect_lilypond_tools() -> Tuple[Optional[str], Optional[str]]:
    """Return (lilypond_path, musicxml2ly_path) if available on PATH."""
    return shutil.which("lilypond"), shutil.which("musicxml2ly")


def _extract_mxl_to_xml(mxl_path: Path, tmp_dir: Path) -> Optional[Path]:
    """Unzip a compressed .mxl MusicXML archive to a temporary .musicxml file."""
    try:
        with zipfile.ZipFile(mxl_path, "r") as zf:
            names = zf.namelist()
            target_member: Optional[str] = None
            if "META-INF/container.xml" in names:
                try:
                    c_root = ET.fromstring(zf.read("META-INF/container.xml"))
                    for el in c_root.iter():
                        if el.tag.endswith("rootfile") and el.attrib.get("full-path"):
                            cand = el.attrib["full-path"]
                            if cand in names:
                                target_member = cand
                                break
                except Exception:
                    pass
            if target_member is None:
                for n in names:
                    nl = n.lower()
                    if nl.startswith("meta-inf/") or nl.endswith("/"):
                        continue
                    if nl.endswith(".xml") or nl.endswith(".musicxml"):
                        target_member = n
                        break
            if target_member is None:
                return None
            out_xml = tmp_dir / f"{mxl_path.stem}_{uuid.uuid4().hex[:8]}.musicxml"
            out_xml.write_bytes(zf.read(target_member))
            return out_xml
    except Exception:
        return None


def _count_xml_measures(xml_path: Path) -> int:
    try:
        root = ET.parse(str(xml_path)).getroot()
        part = root.find("part")
        if part is None:
            for el in root.iter():
                if el.tag.endswith("part") and not el.tag.endswith("score-part"):
                    part = el
                    break
        if part is None:
            return 0
        return sum(1 for ch in part if ch.tag.endswith("measure"))
    except Exception:
        return 0


def _parse_verovio_svg_measure_counts(svg_text: str) -> List[int]:
    root = ET.fromstring(svg_text)
    sys_counts: List[int] = []
    for el in root.iter():
        if el.tag.endswith("g") and "system" in el.attrib.get("class", "").split():
            n_meas = sum(
                1
                for sub in el.iter()
                if sub.tag.endswith("g") and "measure" in sub.attrib.get("class", "").split()
            )
            if n_meas > 0:
                sys_counts.append(n_meas)
    return sys_counts


def _svg_to_rgb_png(svg_text: str, width_px: int, out_png: Path) -> Tuple[int, int]:
    import resvg_py  # type: ignore

    png_bytes = resvg_py.svg_to_bytes(svg_string=svg_text, width=int(width_px))
    rgba = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    bg = Image.new("RGB", rgba.size, (255, 255, 255))
    bg.paste(rgba, mask=rgba.split()[3])
    tmp_p = out_png.with_suffix(".tmp.png")
    bg.save(tmp_p, format="PNG", compress_level=1)
    os.replace(tmp_p, out_png)
    return bg.size


def _emit_system_bekern_full(
    xml_path: Path,
    start_m: int,
    end_m: int,
    tmp_dir: Path,
    stem: str,
    aser_bin: Path,
    timeout_sec: float,
) -> Optional[str]:
    proc = subprocess.run(
        [
            str(aser_bin),
            "bekern",
            "--full",
            "--input",
            str(xml_path),
            "--measures",
            f"{int(start_m)}..{int(end_m)}",
            "--out",
            str(tmp_dir),
            "--stem",
            stem,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=max(2.0, float(timeout_sec)),
    )
    bp = tmp_dir / f"{stem}-bekern.txt"
    if proc.returncode != 0 or not bp.is_file():
        return None
    txt = bp.read_text(encoding="utf-8").strip()
    try:
        bp.unlink()
    except OSError:
        pass
    return txt or None


def render_verovio_page(
    score_entry: Dict[str, Any],
    out_png: Path,
    seed: int,
    aser_bin: Path = DEFAULT_ASER_BIN,
    timeout_sec: float = 12.0,
) -> Optional[Dict[str, Any]]:
    """Render one randomized Verovio page -> clean RGB PNG + exact canonical bekern + metadata."""
    import verovio  # type: ignore
    import bekern_canon as bc  # type: ignore
    import bekern_full as bf  # type: ignore

    t0 = time.perf_counter()
    try:
        verovio.enableLog(verovio.LOG_ERROR)
    except Exception:
        pass

    score_path = Path(score_entry["path"])
    if not score_path.is_file():
        return None

    rng = random.Random(int(seed))
    font = rng.choice(VEROVIO_SMUFL_FONTS)
    preset_name, page_w, page_h, width_mm, sc_lo, sc_hi, is_land = rng.choice(VEROVIO_PAGE_PRESETS)
    dpi = rng.choice(VARIANCE_V5_DPI_BUCKETS)
    width_px = max(1024, min(2480, int(round((width_mm / 25.4) * dpi))))
    scale = rng.randint(sc_lo, sc_hi)
    margin_t = rng.randint(35, 95)
    margin_b = rng.randint(35, 95)
    margin_l = rng.randint(35, 95)
    margin_r = rng.randint(35, 95)
    spacing_staff = rng.randint(6, 20)
    spacing_system = rng.randint(4, 22)
    spacing_linear = round(rng.uniform(0.18, 0.40), 3)
    spacing_nonlinear = round(rng.uniform(0.45, 0.72), 3)
    header_mode = rng.choice(("auto", "none"))
    footer_mode = rng.choice(("auto", "none"))
    mnum_interval = rng.choice((0, 1, 5))
    justify_vert = rng.random() < 0.50
    bar_lw = round(rng.uniform(0.22, 0.38), 2)
    staff_lw = round(rng.uniform(0.11, 0.22), 2)
    text_font = rng.choice(VEROVIO_TEXT_FONTS)
    svg_css = f"text, tspan {{ font-family: '{text_font}', serif; }}"

    with tempfile.TemporaryDirectory(prefix="vrv_jit_") as td:
        td_p = Path(td)
        if score_path.suffix.lower() == ".mxl":
            xml_path = _extract_mxl_to_xml(score_path, td_p)
            if xml_path is None:
                return None
        else:
            xml_path = score_path

        total_xml_measures = _count_xml_measures(xml_path)
        if total_xml_measures < 2:
            return None

        tk = verovio.toolkit()
        vrv_opts: Dict[str, Any] = {
            "font": font,
            "pageWidth": int(page_w),
            "pageHeight": int(page_h),
            "scale": int(scale),
            "pageMarginTop": int(margin_t),
            "pageMarginBottom": int(margin_b),
            "pageMarginLeft": int(margin_l),
            "pageMarginRight": int(margin_r),
            "spacingStaff": int(spacing_staff),
            "spacingSystem": int(spacing_system),
            "spacingLinear": float(spacing_linear),
            "spacingNonLinear": float(spacing_nonlinear),
            "header": header_mode,
            "footer": footer_mode,
            "mnumInterval": int(mnum_interval),
            "justifyVertically": bool(justify_vert),
            "barLineWidth": float(bar_lw),
            "staffLineWidth": float(staff_lw),
            "svgCss": svg_css,
            "adjustPageHeight": False,
            "breaks": "auto",
            "condense": "none",
            "svgAdditionalAttribute": ["measure@n"],
        }
        tk.setOptions(vrv_opts)
        if not tk.loadFile(str(xml_path)):
            return None

        n_pages = int(tk.getPageCount())
        if n_pages < 1 or n_pages > 24:
            return None

        # Render SVGs to verify exact measure count parity across all pages
        svgs: List[str] = []
        page_sys_counts: List[List[int]] = []
        total_svg_measures = 0
        for p_idx in range(1, n_pages + 1):
            if (time.perf_counter() - t0) > timeout_sec:
                return None
            svg = tk.renderToSVG(p_idx)
            sc = _parse_verovio_svg_measure_counts(svg)
            total_svg_measures += sum(sc)
            svgs.append(svg)
            page_sys_counts.append(sc)

        if total_svg_measures != total_xml_measures:
            return None

        # Compute cumulative measure start for each page, then pick a random valid page
        valid_pages: List[Tuple[int, int, str, List[int]]] = []
        cur_m = 1
        for p_idx, (svg, sc) in enumerate(zip(svgs, page_sys_counts), start=1):
            if sc:
                valid_pages.append((p_idx, cur_m, svg, sc))
                cur_m += sum(sc)
        if not valid_pages:
            return None

        chosen_pi, start_m_page, chosen_svg, chosen_sc = rng.choice(valid_pages)
        spans: List[Tuple[int, int]] = []
        m_cursor = start_m_page
        for nm in chosen_sc:
            spans.append((m_cursor, m_cursor + nm - 1))
            m_cursor += nm

        sys_texts: List[str] = []
        for s_idx, (sm, em) in enumerate(spans):
            if (time.perf_counter() - t0) > timeout_sec:
                return None
            raw = _emit_system_bekern_full(
                xml_path=xml_path,
                start_m=sm,
                end_m=em,
                tmp_dir=td_p,
                stem=f"vrv_{seed}_p{chosen_pi}_s{s_idx:02d}",
                aser_bin=aser_bin,
                timeout_sec=max(2.0, timeout_sec - (time.perf_counter() - t0)),
            )
            if not raw or not raw.startswith("<schema:full>"):
                return None
            if s_idx > 0:
                raw = raw[len("<schema:full>") :].lstrip()
            raw = unicodedata.normalize("NFC", bc.canonicalize_bekern_text(raw))
            if not raw:
                return None
            sys_texts.append(raw)

        full_page_bekern = " <sys> ".join(sys_texts)
        n_tokens = len(full_page_bekern.split())
        if n_tokens < 20 or n_tokens > 3900:
            return None

        enc = bf.encode_bekern_full_sequence(full_page_bekern, add_bos_eos=True)
        if len(enc["music_ids"]) > 3950 or len(enc.get("text_ids", [])) > 3950:
            return None

        w_out, h_out = _svg_to_rgb_png(chosen_svg, width_px=width_px, out_png=out_png)
        if w_out < 256 or h_out < 256:
            try:
                out_png.unlink()
            except OSError:
                pass
            return None

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "image_path": str(out_png),
        "bekern": full_page_bekern,
        "bekern_version": "full",
        "layer_mask": 15,
        "domain": "printed",
        "renderer": "verovio",
        "work_id": str(score_entry.get("work_id", score_path.stem)),
        "source": str(score_entry.get("source", "catalog")),
        "era": str(score_entry.get("era", "unknown")),
        "render_ms": round(elapsed_ms, 2),
        "meta": {
            "is_already_aged": False,
            "jit_eligible": True,
            "capture": "clean",
            "capture_mode": "clean",
            "engraver": "verovio",
            "font": font,
            "text_font": text_font,
            "page_preset": preset_name,
            "is_landscape": is_land,
            "dpi_bucket": dpi,
            "page_index": chosen_pi,
            "n_pages": n_pages,
            "scale": scale,
            "width_px": w_out,
            "height_px": h_out,
            "mnum_interval": mnum_interval,
            "header": header_mode,
            "footer": footer_mode,
            "justify_vertically": justify_vert,
            "seed": int(seed),
        },
    }


def _build_hwsim_style_pools() -> Tuple[Dict[str, List[str]], Tuple[str, ...]]:
    from hw_score_sim import modern_presets, renderer, styles  # type: ignore

    era_styles: Dict[str, List[str]] = {"18c": [], "19c": [], "20c_21c": []}
    for name in styles.list_styles():
        st = styles.get_style(name)
        e = renderer._resolve_handoff_era(st, False, False)
        if e in era_styles:
            era_styles[e].append(name)
    return era_styles, tuple(modern_presets.MODERN_PRESET_NAMES)


def _sample_hwsim_era_and_style(
    draw_idx: int,
    rng: random.Random,
    era_styles: Dict[str, List[str]],
    modern_preset_names: Tuple[str, ...],
) -> Tuple[str, str, bool]:
    """VARIANCE.md v5 era mix: 57.5% 20c_21c (tablet_dark <= 3%), 25% 19c, 17.5% 18c."""
    target_era = _ERA_CYCLE_40[draw_idx % len(_ERA_CYCLE_40)]
    if target_era == "20c_21c":
        if rng.random() < 0.60 and modern_preset_names:
            non_tablet = [m for m in modern_preset_names if m != "modern_tablet_stylus"]
            if "modern_tablet_stylus" in modern_preset_names and rng.random() < 0.06:
                return target_era, "modern_tablet_stylus", True
            return target_era, rng.choice(non_tablet or list(modern_preset_names)), True
        return target_era, rng.choice(era_styles["20c_21c"]), False
    if target_era == "19c":
        return target_era, rng.choice(era_styles["19c"]), False
    return target_era, rng.choice(era_styles["18c"]), False


def render_hw_sim_page(
    score_entry: Dict[str, Any],
    out_png: Path,
    seed: int,
    draw_idx: int = 0,
    era_styles: Optional[Dict[str, List[str]]] = None,
    modern_preset_names: Optional[Tuple[str, ...]] = None,
    aser_bin: Path = DEFAULT_ASER_BIN,
    timeout_sec: float = 12.0,
) -> Optional[Dict[str, Any]]:
    """Render one randomized hw-score-sim clean_for_degrade page + exact canonical bekern + handoff_meta."""
    import bekern_canon as bc  # type: ignore
    import bekern_full as bf  # type: ignore
    from hw_score_sim import renderer as hw_renderer  # type: ignore
    from hw_score_sim.modern_presets import get_modern_preset  # type: ignore
    from hw_score_sim.musescore_compat import parse_score  # type: ignore
    from hw_score_sim.renderer import render_score_handwritten  # type: ignore
    from hw_score_sim.styles import get_style  # type: ignore

    t0 = time.perf_counter()
    score_path = Path(score_entry["path"])
    if not score_path.is_file():
        return None

    # Prevent duplicate internal assembly-serialize call inside hw_renderer
    hw_renderer._find_assembly_serialize_bin = lambda: None  # type: ignore[assignment]

    if era_styles is None or modern_preset_names is None:
        era_styles, modern_preset_names = _build_hwsim_style_pools()

    rng = random.Random(int(seed))
    target_era, style_name, is_modern_preset = _sample_hwsim_era_and_style(
        draw_idx, rng, era_styles, modern_preset_names
    )

    try:
        parsed = parse_score(score_path)
        n_parts = len(parsed.parts)
        n_measures = int(parsed.num_measures)
        del parsed
    except Exception:
        return None
    if n_parts == 0 or n_parts > 8 or n_measures < 2:
        return None

    is_land = rng.random() < 0.30
    dpi_idx = rng.randrange(len(VARIANCE_V5_DPI_BUCKETS))
    dpi_bucket = VARIANCE_V5_DPI_BUCKETS[dpi_idx]
    page_w, page_h = (HWSIM_LANDSCAPE_BASES if is_land else HWSIM_PORTRAIT_BASES)[dpi_idx]

    if is_modern_preset:
        style_obj = get_modern_preset(style_name, seed=int(seed), jitter=True)
    else:
        style_obj = get_style(style_name)

    with tempfile.TemporaryDirectory(prefix="hwsim_jit_") as td:
        td_p = Path(td)
        tmp_png = td_p / f"hw_{seed}.png"
        gt = render_score_handwritten(
            score_path=score_path,
            style_name=style_obj,
            out_png=tmp_png,
            seed=int(seed),
            page_w=page_w,
            page_h=page_h,
            export_train_dir=td_p / "strips",
            substrate_mode="clean_for_degrade",
            max_parts=min(6, n_parts),
            omit_continuation_clefs_keys=(rng.random() < 0.25),
            allow_decorative_overlays=False,
        )

        if not tmp_png.is_file() or tmp_png.stat().st_size < 2048:
            return None

        nonblank = [s for s in gt.get("systems", []) if not s.get("is_blank_prerule")]
        if not nonblank:
            return None

        sp_vals = [
            float(s.get("staff_space_px", 0.0) or 0.0)
            for s in nonblank
            if s.get("staff_space_px")
        ]
        if sp_vals and min(sp_vals) < 6.5:
            return None

        exports = {int(e["system_index"]): e for e in gt.get("train_exports", [])}
        bek_tmp = td_p / "bek"
        bek_tmp.mkdir(parents=True, exist_ok=True)
        sys_texts: List[str] = []

        for s_idx, s in enumerate(nonblank):
            if (time.perf_counter() - t0) > timeout_sec:
                return None
            k = int(s["system_index"])
            m0, m1 = int(s["measure_start"]), int(s["measure_end"])
            n_meas = max(1, m1 - m0)
            e = exports.get(k)
            if not e or not e.get("musicxml") or not Path(e["musicxml"]).is_file():
                return None
            raw = _emit_system_bekern_full(
                xml_path=Path(e["musicxml"]),
                start_m=1,
                end_m=n_meas,
                tmp_dir=bek_tmp,
                stem=f"hw_{seed}_s{s_idx:02d}",
                aser_bin=aser_bin,
                timeout_sec=max(2.0, timeout_sec - (time.perf_counter() - t0)),
            )
            if not raw or not raw.startswith("<schema:full>"):
                return None
            if s_idx > 0:
                raw = raw[len("<schema:full>") :].lstrip()
            raw = unicodedata.normalize("NFC", bc.canonicalize_bekern_text(raw))
            if not raw:
                return None
            sys_texts.append(raw)

        full_page_bekern = " <sys> ".join(sys_texts)
        n_tokens = len(full_page_bekern.split())
        if n_tokens < 20 or n_tokens > 3900:
            return None

        enc = bf.encode_bekern_full_sequence(full_page_bekern, add_bos_eos=True)
        if len(enc["music_ids"]) > 3950 or len(enc.get("text_ids", [])) > 3950:
            return None

        with Image.open(tmp_png) as im:
            w_out, h_out = im.size
        if w_out < 256 or h_out < 256:
            return None

        tmp_dest = out_png.with_suffix(".tmp.png")
        shutil.copy2(tmp_png, tmp_dest)
        os.replace(tmp_dest, out_png)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    handoff_meta = dict(gt.get("handoff_meta") or {})
    prose_boxes = gt.get("prose_boxes")
    return {
        "image_path": str(out_png),
        "bekern": full_page_bekern,
        "bekern_version": "full",
        "layer_mask": 15,
        "domain": "hw_sim",
        "renderer": "hw_sim",
        "work_id": str(score_entry.get("work_id", score_path.stem)),
        "source": str(score_entry.get("source", "catalog")),
        "era": str(handoff_meta.get("era") or target_era),
        "render_ms": round(elapsed_ms, 2),
        "prose_gt_boxes": list(prose_boxes) if prose_boxes is not None else None,
        "meta": {
            "is_already_aged": False,
            "jit_eligible": True,
            "substrate_mode": "clean_for_degrade",
            "capture": "clean",
            "capture_mode": "clean",
            "style_name": style_name,
            "is_modern_preset": is_modern_preset,
            "target_era": target_era,
            "is_landscape": is_land,
            "dpi_bucket": dpi_bucket,
            "width_px": w_out,
            "height_px": h_out,
            "handoff_meta": handoff_meta,
            "seed": int(seed),
        },
    }


def render_lilypond_page(
    score_entry: Dict[str, Any],
    out_png: Path,
    seed: int,
    aser_bin: Path = DEFAULT_ASER_BIN,
    timeout_sec: float = 12.0,
) -> Optional[Dict[str, Any]]:
    """Pluggable LilyPond renderer hook. Auto-skips cleanly if lilypond or musicxml2ly is absent."""
    ly_bin, mxl2ly_bin = detect_lilypond_tools()
    if not ly_bin or not mxl2ly_bin:
        return None
    # Note: LilyPond does not expose per-system MusicXML measure boundaries without custom
    # scheme callbacks; keep as an extensible hook that returns None unless custom alignment is wired.
    return None


RENDERER_HOOKS: Dict[str, Callable[..., Optional[Dict[str, Any]]]] = {
    "verovio": render_verovio_page,
    "hw_sim": render_hw_sim_page,
    "lilypond": render_lilypond_page,
}


def _load_stratified_catalog(
    catalog_path: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load catalog into (verovio_pool, hwsim_pool) with source-balanced sampling lists."""
    vrv_by_src: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    hw_by_src: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)

    with catalog_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            row = json.loads(ln)
            fmt = str(row.get("format", "")).lower()
            src = str(row.get("source", "unknown"))
            if fmt in VEROVIO_COMPAT_FORMATS:
                vrv_by_src[src].append(row)
            if fmt in HWSIM_COMPAT_FORMATS:
                hw_by_src[src].append(row)

    def _flatten_capped(by_src: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        # Cap monophonic folk tune domination (zenodo_thesession) so polyphonic scores stay well-represented
        out: List[Dict[str, Any]] = []
        non_folk = sum(len(v) for k, v in by_src.items() if "thesession" not in k)
        folk_cap = max(500, int(non_folk * 0.12))
        for k, rows in by_src.items():
            if "thesession" in k and len(rows) > folk_cap:
                out.extend(rows[:folk_cap])
            else:
                out.extend(rows)
        return out

    return _flatten_capped(vrv_by_src), _flatten_capped(hw_by_src)


def _worker_loop(
    worker_id: int,
    catalog_path_str: str,
    temp_dir_str: str,
    printed_q: Any,
    hw_sim_q: Any,
    stop_event: Any,
    renderers: Tuple[str, ...],
    hw_sim_prob: float,
    base_seed: int,
    timeout_sec: float,
    aser_bin_str: str,
    produced_cnt: Any,
    error_cnt: Any,
    render_ms_sum: Any,
    verovio_cnt: Any,
    hwsim_cnt: Any,
    lilypond_cnt: Any,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _lower_process_priority()

    for _p in (MVD_DIR, HWSIM_ROOT / "src", HWSIM_ROOT):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

    catalog_path = Path(catalog_path_str)
    temp_dir = Path(temp_dir_str)
    aser_bin = Path(aser_bin_str)

    vrv_pool, hw_pool = _load_stratified_catalog(catalog_path)
    want_hw = ("hw_sim" in renderers) and bool(hw_pool)
    want_vrv = ("verovio" in renderers) and bool(vrv_pool)
    ly_bin, mxl2ly_bin = detect_lilypond_tools()
    want_ly = ("lilypond" in renderers) and bool(ly_bin and mxl2ly_bin) and bool(vrv_pool)

    if not (want_hw or want_vrv or want_ly):
        return

    era_styles: Optional[Dict[str, List[str]]] = None
    modern_preset_names: Optional[Tuple[str, ...]] = None
    if want_hw:
        try:
            era_styles, modern_preset_names = _build_hwsim_style_pools()
        except Exception:
            want_hw = False

    rng = random.Random(int(base_seed) + 104729 * (int(worker_id) + 1))
    draw_idx = int(worker_id) * 7

    while not stop_event.is_set():
        # Decide target bucket based on hw_sim_prob and queue fullness
        if want_hw and (want_vrv or want_ly):
            # Prefer whichever queue has room if one is full
            pr_full = printed_q.full()
            hw_full = hw_sim_q.full()
            if pr_full and hw_full:
                time.sleep(0.08)
                continue
            if pr_full:
                use_hw = True
            elif hw_full:
                use_hw = False
            else:
                use_hw = rng.random() < hw_sim_prob
        elif want_hw:
            if hw_sim_q.full():
                time.sleep(0.08)
                continue
            use_hw = True
        else:
            if printed_q.full():
                time.sleep(0.08)
                continue
            use_hw = False

        draw_idx += 1
        draw_seed = rng.randint(1, 2**31 - 1)
        out_png = temp_dir / f"jit_w{worker_id}_{draw_idx}_{uuid.uuid4().hex[:8]}.png"
        item: Optional[Dict[str, Any]] = None

        try:
            if use_hw:
                entry = hw_pool[rng.randrange(len(hw_pool))]
                item = render_hw_sim_page(
                    score_entry=entry,
                    out_png=out_png,
                    seed=draw_seed,
                    draw_idx=draw_idx,
                    era_styles=era_styles,
                    modern_preset_names=modern_preset_names,
                    aser_bin=aser_bin,
                    timeout_sec=timeout_sec,
                )
            else:
                entry = vrv_pool[rng.randrange(len(vrv_pool))]
                item = render_verovio_page(
                    score_entry=entry,
                    out_png=out_png,
                    seed=draw_seed,
                    aser_bin=aser_bin,
                    timeout_sec=timeout_sec,
                )
        except Exception:
            item = None

        if item is None:
            with error_cnt.get_lock():
                error_cnt.value += 1
            if out_png.exists():
                try:
                    out_png.unlink()
                except OSError:
                    pass
            continue

        target_q = hw_sim_q if item["domain"] == "hw_sim" else printed_q
        pushed = False
        while not stop_event.is_set():
            try:
                target_q.put(item, timeout=0.25)
                pushed = True
                break
            except queue.Full:
                continue
            except Exception:
                break

        if not pushed:
            if out_png.exists():
                try:
                    out_png.unlink()
                except OSError:
                    pass
            break

        with produced_cnt.get_lock():
            produced_cnt.value += 1
        with render_ms_sum.get_lock():
            render_ms_sum.value += float(item.get("render_ms", 0.0))
        if item.get("renderer") == "hw_sim":
            with hwsim_cnt.get_lock():
                hwsim_cnt.value += 1
        elif item.get("renderer") == "lilypond":
            with lilypond_cnt.get_lock():
                lilypond_cnt.value += 1
        else:
            with verovio_cnt.get_lock():
                verovio_cnt.value += 1


def _weak_close_pool(pool_ref: "weakref.ref[AsyncJitRenderPool]") -> None:
    pool = pool_ref()
    if pool is not None:
        pool.close()


class AsyncJitRenderPool:
    """Non-blocking bounded async ring-buffer render pool for synthetic printed & hw_sim sheets."""

    def __init__(
        self,
        catalog_path: Union[str, Path],
        n_workers: int = 2,
        max_queue_size: int = 48,
        seed: int = 42,
        renderers: Sequence[str] = ("verovio", "hw_sim"),
        hw_sim_prob: float = 0.45,
        timeout_sec: float = 12.0,
        aser_bin: Optional[Union[str, Path]] = None,
        temp_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.catalog_path = Path(catalog_path)
        self.n_workers = max(0, int(n_workers))
        self.max_queue_size = max(2, int(max_queue_size))
        self.seed = int(seed)
        self.renderers = tuple(str(r).strip().lower() for r in renderers)
        self.hw_sim_prob = float(max(0.0, min(1.0, hw_sim_prob)))
        self.timeout_sec = float(max(1.0, timeout_sec))
        self.aser_bin = Path(aser_bin) if aser_bin else DEFAULT_ASER_BIN

        self._owns_temp_dir = temp_dir is None
        if temp_dir is not None:
            self._temp_dir = Path(temp_dir)
            self._temp_dir.mkdir(parents=True, exist_ok=True)
        else:
            self._temp_dir = Path(tempfile.mkdtemp(prefix="async_jit_render_"))

        self._ctx = mp.get_context("spawn")
        want_hw = "hw_sim" in self.renderers
        want_pr = ("verovio" in self.renderers) or ("lilypond" in self.renderers)
        if want_hw and want_pr:
            hw_cap = max(1, int(round(self.max_queue_size * self.hw_sim_prob)))
            pr_cap = max(1, self.max_queue_size - hw_cap)
        elif want_hw:
            hw_cap = self.max_queue_size
            pr_cap = 1
        else:
            pr_cap = self.max_queue_size
            hw_cap = 1

        self._printed_q: Any = self._ctx.Queue(maxsize=pr_cap)
        self._hw_sim_q: Any = self._ctx.Queue(maxsize=hw_cap)
        self._stop_event: Any = self._ctx.Event()
        self._workers: List[Any] = []
        self._started = False
        self._closed = False

        self._produced_cnt = self._ctx.Value("q", 0)
        self._error_cnt = self._ctx.Value("q", 0)
        self._render_ms_sum = self._ctx.Value("d", 0.0)
        self._verovio_cnt = self._ctx.Value("q", 0)
        self._hwsim_cnt = self._ctx.Value("q", 0)
        self._lilypond_cnt = self._ctx.Value("q", 0)

        self._pop_lock = threading.Lock()
        self._popped_cnt = 0
        self._fallback_cnt = 0

        atexit.register(_weak_close_pool, weakref.ref(self))

    def start(self) -> "AsyncJitRenderPool":
        if self._closed:
            raise RuntimeError("AsyncJitRenderPool is already closed")
        if self._started:
            return self
        self._started = True
        if self.n_workers <= 0:
            return self
        if not self.catalog_path.is_file():
            raise FileNotFoundError(f"Symbolic score catalog not found: {self.catalog_path}")

        for wid in range(self.n_workers):
            p = self._ctx.Process(
                target=_worker_loop,
                args=(
                    wid,
                    str(self.catalog_path),
                    str(self._temp_dir),
                    self._printed_q,
                    self._hw_sim_q,
                    self._stop_event,
                    self.renderers,
                    self.hw_sim_prob,
                    self.seed,
                    self.timeout_sec,
                    str(self.aser_bin),
                    self._produced_cnt,
                    self._error_cnt,
                    self._render_ms_sum,
                    self._verovio_cnt,
                    self._hwsim_cnt,
                    self._lilypond_cnt,
                ),
                daemon=True,
                name=f"AsyncJitRenderWorker-{wid}",
            )
            p.start()
            self._workers.append(p)
        return self

    def try_pop(self, bucket: str) -> Optional[Dict[str, Any]]:
        """Non-blocking pop from ``bucket`` ('printed' | 'hw_sim'). Returns None immediately if empty."""
        if self._closed:
            return None
        b = normalize_jit_bucket(bucket)
        if b is None:
            return None
        target_q = self._hw_sim_q if b == "hw_sim" else self._printed_q
        try:
            item = target_q.get_nowait()
        except queue.Empty:
            with self._pop_lock:
                self._fallback_cnt += 1
            return None
        except Exception:
            with self._pop_lock:
                self._fallback_cnt += 1
            return None

        with self._pop_lock:
            self._popped_cnt += 1
        return item

    def release_item(self, item: Optional[Dict[str, Any]]) -> None:
        """Delete the temporary clean PNG owned by this pool after the caller has consumed it."""
        if not item:
            return
        img_p = item.get("image_path")
        if not img_p:
            return
        try:
            p = Path(img_p)
            if p.exists() and (self._temp_dir in p.parents):
                p.unlink()
        except OSError:
            pass

    def stats(self) -> Dict[str, Any]:
        produced = int(self._produced_cnt.value)
        errors = int(self._error_cnt.value)
        ms_sum = float(self._render_ms_sum.value)
        with self._pop_lock:
            popped = int(self._popped_cnt)
            fallbacks = int(self._fallback_cnt)
        try:
            q_pr = int(self._printed_q.qsize())
        except Exception:
            q_pr = -1
        try:
            q_hw = int(self._hw_sim_q.qsize())
        except Exception:
            q_hw = -1
        return {
            "produced": produced,
            "popped": popped,
            "fallbacks": fallbacks,
            "errors": errors,
            "avg_render_ms": round(ms_sum / max(1, produced), 2) if produced > 0 else 0.0,
            "queue_printed": q_pr,
            "queue_hw_sim": q_hw,
            "by_renderer": {
                "verovio": int(self._verovio_cnt.value),
                "hw_sim": int(self._hwsim_cnt.value),
                "lilypond": int(self._lilypond_cnt.value),
            },
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()

        # Drain queues so workers blocked on put() unblock immediately and temp PNGs are cleaned up
        for q in (self._printed_q, self._hw_sim_q):
            while True:
                try:
                    it = q.get_nowait()
                    self.release_item(it)
                except Exception:
                    break

        for p in self._workers:
            try:
                p.join(timeout=2.0)
            except Exception:
                pass
            if p.is_alive():
                try:
                    p.terminate()
                    p.join(timeout=1.5)
                except Exception:
                    pass
        self._workers.clear()

        for q in (self._printed_q, self._hw_sim_q):
            try:
                q.close()
                q.cancel_join_thread()
            except Exception:
                pass

        if self._owns_temp_dir and self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)

    def __enter__(self) -> "AsyncJitRenderPool":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

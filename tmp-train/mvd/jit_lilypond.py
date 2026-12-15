#!/usr/bin/env python3
"""GNU LilyPond 2.24.4 JIT Renderer Module for UniOMR iter34+.

Converts MusicXML (file path, compressed ``.mxl``, or raw XML string) into
randomized, GT-safe engraved white-background RGB PNG pages via:
  1. ``musicxml2ly`` (properly invoking LilyPond's bundled ``bin/python.exe`` +
     ``bin/musicxml2ly.py`` on Windows where ``musicxml2ly.exe`` does not exist)
  2. GT-safe ``\\paper`` / ``\\layout`` / ``\\header`` style randomization across
     commercial-clean Feta music fonts (built-in ``emmentaler`` + staged
     OpenLilyPondFonts under ``D:\\tmp\\fonts_10x\\lilypond_fonts``) while
     strictly forbidding ``RemoveEmptyStaves`` and suppressing ``tagline``
  3. ``lilypond -dbackend=svg -dno-point-and-click`` into an isolated temp dir
     with a hard Windows ``taskkill /F /T /PID`` timeout guard
  4. ``resvg_py`` rasterization onto a white RGB background (consistent with
     the Verovio JIT renderer in ``async_jit_renderer.py``)

Strictly CPU-only, zero GPU usage, and safe for multi-process background workers.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import io
import json
import logging
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import uuid
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image

logger = logging.getLogger(__name__)

# Default staged LilyPond Feta font directory (commercial-clean OpenLilyPondFonts)
DEFAULT_LILYPOND_FONTS_DIR = Path(r"D:\tmp\fonts_10x\lilypond_fonts")

# VARIANCE.md v5 4 DPI buckets (matches async_jit_renderer.py)
VARIANCE_V5_DPI_BUCKETS: Tuple[int, ...] = (150, 200, 250, 300)

# Strictly commercial-clean license substrings (allowlist)
_COMMERCIAL_CLEAN_LICENSES: Tuple[str, ...] = (
    "sil-ofl",
    "ofl",
    "mit",
    "apache",
    "public-domain",
    "public domain",
    "cc0",
    "bsd",
    "isc",
)

# Explicitly denied licenses / slugs (non-commercial, GPL, or unclear provenance)
_DENIED_LICENSE_MARKERS: Tuple[str, ...] = (
    "gpl",
    "agpl",
    "lgpl",
    "non-commercial",
    "nc-",
    "unclear",
    "proprietary",
)
_DENIED_FONT_SLUGS = frozenset(("cadence", "lilyjazz"))

# Safe, widely installed text fonts that resvg_py can rasterize cleanly
LILYPOND_ROMAN_FONTS: Tuple[str, ...] = (
    "Georgia",
    "Times New Roman",
    "Garamond",
    "Palatino Linotype",
    "Book Antiqua",
    "Cambria",
    "Constantia",
)
LILYPOND_SANS_FONTS: Tuple[str, ...] = (
    "Arial",
    "Calibri",
    "Verdana",
    "Segoe UI",
    "Trebuchet MS",
    "Tahoma",
)
LILYPOND_MONO_FONTS: Tuple[str, ...] = (
    "Consolas",
    "Courier New",
    "Lucida Console",
)

# (preset_name, lilypond_paper_name, width_mm, height_mm, is_landscape, staff_lo, staff_hi)
# Spans full 11.0..26.0 pt across presets to exercise all 8 Emmentaler optical masters (E1).
LILYPOND_PAPER_PRESETS: Tuple[Tuple[str, str, float, float, bool, float, float], ...] = (
    ("A4", "a4", 210.0, 297.0, False, 11.0, 25.0),
    ("Letter", "letter", 215.9, 279.4, False, 11.0, 25.0),
    ("B4", "b4", 250.0, 353.0, False, 14.0, 26.0),
    ("A5", "a5", 148.0, 210.0, False, 11.0, 19.0),
    ("Landscape_A4", "a4", 297.0, 210.0, True, 11.0, 24.0),
    ("Landscape_Letter", "letter", 279.4, 215.9, True, 11.0, 24.0),
)

_REMOVE_EMPTY_STAVES_RE = re.compile(
    r"\\Remove(?:All)?EmptyStaves\b", flags=re.IGNORECASE
)
_VERSION_LINE_RE = re.compile(r'(\\version\s+"[^"]+"\s*)')


@dataclass(frozen=True)
class LilyPondTools:
    """Resolved paths and invocation command for GNU LilyPond + musicxml2ly."""

    lilypond_bin: str
    musicxml2ly_cmd: Tuple[str, ...]
    python_bin: Optional[str] = None
    musicxml2ly_script: Optional[str] = None
    version: Optional[str] = None


@dataclass(frozen=True)
class LilyPondFont:
    """A verified commercial-clean LilyPond Feta music font family."""

    slug: str
    name: str
    brace_slug: str
    font_dir: Optional[Path]
    license: str
    style_world: str


@dataclass(frozen=True)
class TupletStyle:
    """Deterministic GT-safe LilyPond tuplet bracket & number engraving style."""

    bracket_visibility: str = "#'if-no-beam"  # "##t" | "#'if-no-beam" | "##f"
    tuplet_slur: bool = False
    thickness: float = 1.6
    edge_height: float = 0.7
    bracket_flare: float = 0.0
    padding: float = 1.1
    direction: Optional[str] = None  # None (neutral) | "#UP" | "#DOWN"
    number_text_mode: str = "default"  # "default" | "fraction" | "fraction_note"
    font_shape: str = "#'italic"  # "#'italic" | "#'upright"
    font_series: str = "#'medium"  # "#'medium" | "#'bold"
    font_size: float = 0.0  # -2.0..+2.0


@dataclass(frozen=True)
class LilyPondStyle:
    """Deterministic GT-safe LilyPond engraving & layout style parameters."""

    music_font: str
    brace_font: str
    font_dir: Optional[str]
    font_style_world: str
    roman_font: str
    sans_font: str
    mono_font: str
    paper_preset: str
    paper_size: str
    width_mm: float
    height_mm: float
    is_landscape: bool
    staff_size: float
    dpi_bucket: int
    margin_top_mm: float
    margin_bottom_mm: float
    margin_left_mm: float
    margin_right_mm: float
    ragged_right: bool
    ragged_last: bool
    ragged_bottom: bool
    ragged_last_bottom: bool
    print_page_number: bool
    staff_thickness: float
    stem_thickness: float
    beam_thickness: float
    barline_thickness: float
    system_spacing: float
    system_min_distance: float
    system_padding: float
    markup_system_spacing: float
    seed: int
    tuplet_style: TupletStyle = field(default_factory=TupletStyle)
    church_rests: bool = False
    # VARIANCE.md v6.3 pure engraving-layer overrides (M1-M10 / E1-E10, 100% GT-invariant)
    # M1 / E2: Beams, Stems, Flags & Tremolos
    beam_damping: float = 1.0
    beam_french_beaming: bool = False
    stem_length_fraction: float = 1.0
    flag_stencil: str = "default"  # "default" | "#modern-straight-flag" | "#old-straight-flag" | "#flat-flag"
    stem_tremolo_slope: float = 0.30
    stem_tremolo_style: str = "default"  # "default" | "#'rectangle"
    # M2 / E3: Slurs, Ties & Hairpins
    slur_thickness: float = 1.40
    slur_height_limit: float = 2.00
    slur_eccentricity: float = 0.0
    slur_dashed: bool = False
    tie_thickness: float = 1.40
    tie_height_limit: float = 1.20
    hairpin_height: float = 0.67
    # M3 / M4 / E5 / E6: Keys, Meters, Rests, Voltas, Rehearsal Marks, Bar Numbers & Dividers
    print_key_cancellation: bool = True
    numeric_time_signature: bool = False
    rest_style: str = "default"  # "default" | "#'classical"
    volta_bracket_thickness: float = 1.60
    volta_bracket_edge_height: float = 2.00
    rehearsal_mark_formatter: str = "#format-mark-box-letters"
    bar_number_visibility: str = "system_start"  # "system_start" | "every_1" | "every_5" | "every_10"
    system_separator_slash: bool = False
    # M5 / M6 / M7 / M9: Accidentals, Scripts, Pedal, Ledgers & Unison Merging
    extra_natural: bool = False
    accidental_whiteout: bool = False
    script_avoid_slur: str = "#'around"  # "#'inside" | "#'outside" | "#'around"
    script_toward_stem_shift: float = 0.5
    pedal_sustain_style: str = "#'text"  # "#'text" | "#'bracket" | "#'mixed"
    ledger_length_fraction: float = 0.25
    merge_differently_headed: bool = False


def _kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Force-terminate a subprocess and all of its descendants (Windows + POSIX)."""
    pid = proc.pid
    if pid is None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                text=True,
                check=False,
                timeout=5.0,
            )
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass
    else:
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def _run_with_hard_timeout(
    cmd: Sequence[str],
    timeout_sec: float,
    cwd: Optional[Union[str, Path]] = None,
    env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command with a hard process-tree kill on timeout (no zombie lilypond/guile)."""
    kwargs: Dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "cwd": str(cwd) if cwd is not None else None,
        "env": env,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True

    proc = subprocess.Popen(list(cmd), **kwargs)
    try:
        stdout, stderr = proc.communicate(timeout=max(0.5, float(timeout_sec)))
    except subprocess.TimeoutExpired:
        _kill_process_tree(proc)
        try:
            proc.communicate(timeout=3.0)
        except Exception:
            pass
        raise
    return subprocess.CompletedProcess(
        args=list(cmd),
        returncode=int(proc.returncode or 0),
        stdout=stdout,
        stderr=stderr,
    )


def _probe_lilypond_version(lilypond_bin: str) -> Optional[str]:
    try:
        res = _run_with_hard_timeout([lilypond_bin, "--version"], timeout_sec=5.0)
        first_line = (res.stdout or res.stderr or "").splitlines()
        if first_line:
            m = re.search(r"LilyPond\s+([0-9]+(?:\.[0-9]+)+)", first_line[0])
            if m:
                return m.group(1)
            return first_line[0].strip()
    except Exception:
        return None
    return None


def _candidate_lilypond_bins(
    extra_search_dirs: Optional[Sequence[Union[str, Path]]] = None,
) -> List[Path]:
    """Build ordered list of candidate lilypond executables across env, PATH, and WinGet."""
    cands: List[Path] = []
    seen: set[str] = set()

    def _add(p: Optional[Union[str, Path]]) -> None:
        if not p:
            return
        try:
            rp = Path(p)
            key = str(rp).lower() if os.name == "nt" else str(rp)
            if key not in seen and rp.is_file():
                seen.add(key)
                cands.append(rp)
        except Exception:
            pass

    exe_name = "lilypond.exe" if os.name == "nt" else "lilypond"

    if extra_search_dirs:
        for d in extra_search_dirs:
            dp = Path(d)
            _add(dp / exe_name)
            _add(dp / "bin" / exe_name)

    env_bin = os.environ.get("LILYPOND_BIN")
    if env_bin:
        _add(env_bin)

    env_home = os.environ.get("LILYPOND_HOME")
    if env_home:
        _add(Path(env_home) / "bin" / exe_name)
        _add(Path(env_home) / exe_name)

    which_lp = shutil.which("lilypond") or (shutil.which("lilypond.exe") if os.name == "nt" else None)
    if which_lp:
        _add(which_lp)

    if os.name == "nt":
        winget_roots: List[Path] = []
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            winget_roots.append(Path(local_app) / "Microsoft" / "WinGet" / "Packages")
        winget_roots.append(Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages")
        for root in winget_roots:
            if not root.is_dir():
                continue
            for pkg in sorted(root.glob("LilyPond*"), reverse=True):
                for lp in sorted(pkg.glob("lilypond-*/bin/lilypond.exe"), reverse=True):
                    _add(lp)
                _add(pkg / "bin" / "lilypond.exe")

        for prog_root in (
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")),
            Path("C:\\"),
        ):
            if not prog_root.is_dir():
                continue
            for lp in sorted(prog_root.glob("lilypond*/bin/lilypond.exe"), reverse=True):
                _add(lp)
            for lp in sorted(prog_root.glob("LilyPond*/bin/lilypond.exe"), reverse=True):
                _add(lp)
    else:
        for unix_p in (
            Path("/usr/bin/lilypond"),
            Path("/usr/local/bin/lilypond"),
            Path("/opt/homebrew/bin/lilypond"),
        ):
            _add(unix_p)

    return cands


def detect_lilypond_tools(
    extra_search_dirs: Optional[Sequence[Union[str, Path]]] = None,
    probe_version: bool = True,
) -> Optional[LilyPondTools]:
    """Detect GNU LilyPond and its matching ``musicxml2ly`` invocation.

    Fixes the Windows bug where ``shutil.which("musicxml2ly")`` returns ``None``
    because official Windows LilyPond distributions ship ``bin/python.exe`` and
    ``bin/musicxml2ly.py`` rather than a ``musicxml2ly.exe`` binary.
    """
    for lp_path in _candidate_lilypond_bins(extra_search_dirs=extra_search_dirs):
        bin_dir = lp_path.resolve().parent
        ly_cmd: Optional[Tuple[str, ...]] = None
        py_bin_str: Optional[str] = None
        m2l_script_str: Optional[str] = None

        if os.name == "nt":
            bundled_py = bin_dir / "python.exe"
            m2l_py = bin_dir / "musicxml2ly.py"
            m2l_exe = bin_dir / "musicxml2ly.exe"
            if bundled_py.is_file() and m2l_py.is_file():
                py_bin_str = str(bundled_py)
                m2l_script_str = str(m2l_py)
                ly_cmd = (py_bin_str, m2l_script_str)
            elif m2l_exe.is_file():
                m2l_script_str = str(m2l_exe)
                ly_cmd = (m2l_script_str,)
            elif m2l_py.is_file():
                which_py = shutil.which("python") or shutil.which("python3")
                if which_py:
                    py_bin_str = which_py
                    m2l_script_str = str(m2l_py)
                    ly_cmd = (py_bin_str, m2l_script_str)
        else:
            m2l_bin = bin_dir / "musicxml2ly"
            m2l_py = bin_dir / "musicxml2ly.py"
            bundled_py = bin_dir / "python3"
            if not bundled_py.is_file():
                bundled_py = bin_dir / "python"
            if m2l_bin.is_file() and os.access(m2l_bin, os.X_OK):
                m2l_script_str = str(m2l_bin)
                ly_cmd = (m2l_script_str,)
            elif bundled_py.is_file() and m2l_py.is_file():
                py_bin_str = str(bundled_py)
                m2l_script_str = str(m2l_py)
                ly_cmd = (py_bin_str, m2l_script_str)
            else:
                which_m2l = shutil.which("musicxml2ly")
                if which_m2l:
                    m2l_script_str = which_m2l
                    ly_cmd = (m2l_script_str,)

        if ly_cmd is not None:
            ver = _probe_lilypond_version(str(lp_path)) if probe_version else None
            return LilyPondTools(
                lilypond_bin=str(lp_path),
                musicxml2ly_cmd=ly_cmd,
                python_bin=py_bin_str,
                musicxml2ly_script=m2l_script_str,
                version=ver,
            )

    return None


def _is_commercial_clean_license(license_str: str) -> bool:
    low = (license_str or "").strip().lower()
    if not low:
        return False
    if any(bad in low for bad in _DENIED_LICENSE_MARKERS):
        return False
    return any(ok in low for ok in _COMMERCIAL_CLEAN_LICENSES)


def _dir_has_clean_license(font_dir: Path) -> Tuple[bool, str]:
    """Check license files inside a font directory when registry.json is absent."""
    for fname in ("OFL.txt", "OFL-1.1.txt", "LICENSE", "LICENSE.txt", "LICENSE.md", "COPYING"):
        p = font_dir / fname
        if p.is_file():
            try:
                head = p.read_text(encoding="utf-8", errors="ignore")[:2048].lower()
            except OSError:
                continue
            if "sil open font license" in head or "ofl" in fname.lower():
                return True, "SIL-OFL-1.1"
            if "apache license" in head:
                return True, "Apache-2.0"
            if "mit license" in head or "permission is hereby granted, free of charge" in head:
                return True, "MIT"
            if "public domain" in head or "cc0" in head:
                return True, "Public-Domain"
            if "gnu general public license" in head or "gpl" in head:
                return False, "GPL"
    return False, "unknown"


def discover_lilypond_fonts(
    fonts_dir: Optional[Union[str, Path]] = None,
    include_builtin: bool = True,
) -> List[LilyPondFont]:
    """Discover commercial-clean LilyPond Feta music fonts.

    Always includes built-in ``emmentaler`` when ``include_builtin=True``, then
    scans ``fonts_dir`` (default ``D:\\tmp\\fonts_10x\\lilypond_fonts`` or
    ``$LILYPOND_FONTS_DIR``) for LilyPond Feta optical-size families with
    verified commercial-clean licenses (SIL-OFL / MIT / Apache / Public Domain).
    """
    discovered: List[LilyPondFont] = []
    if include_builtin:
        discovered.append(
            LilyPondFont(
                slug="emmentaler",
                name="Emmentaler (built-in)",
                brace_slug="emmentaler",
                font_dir=None,
                license="GPL-3.0-with-font-exception",
                style_world="standard_lilypond",
            )
        )

    root = Path(
        fonts_dir
        if fonts_dir is not None
        else os.environ.get("LILYPOND_FONTS_DIR", str(DEFAULT_LILYPOND_FONTS_DIR))
    )
    if not root.is_dir():
        logger.info("LilyPond staged font dir not found (%s); using built-in emmentaler only.", root)
        return discovered

    registry_path = root / "registry.json"
    registry_families: Dict[str, Dict[str, Any]] = {}
    if registry_path.is_file():
        try:
            reg = json.loads(registry_path.read_text(encoding="utf-8"))
            for fam in reg.get("families", []):
                slug = str(fam.get("slug", "")).strip()
                if slug:
                    registry_families[slug] = fam
        except Exception as exc:
            logger.warning("Failed to parse %s: %s; falling back to dir scan.", registry_path, exc)

    seen_slugs = {f.slug for f in discovered}
    skipped: List[str] = []

    for sub in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not sub.is_dir():
            continue
        slug = sub.name
        if slug in seen_slugs or slug.lower() in _DENIED_FONT_SLUGS:
            skipped.append(f"{slug}(denied)")
            continue

        # Must be a LilyPond Feta optical-size family (e.g. <slug>-20.otf + <slug>-11.otf)
        otf_20 = sub / f"{slug}-20.otf"
        if not otf_20.is_file():
            skipped.append(f"{slug}(non-feta)")
            continue

        fam_meta = registry_families.get(slug)
        if fam_meta is not None:
            if not fam_meta.get("lilypond_feta", False) or fam_meta.get("encoding") != "lilypond_feta":
                skipped.append(f"{slug}(encoding={fam_meta.get('encoding')})")
                continue
            lic = str(fam_meta.get("license", ""))
            if not _is_commercial_clean_license(lic):
                skipped.append(f"{slug}(license={lic})")
                continue
            name = str(fam_meta.get("name", slug))
            style_world = str(fam_meta.get("style_world", "staged_feta"))
        else:
            ok_lic, lic = _dir_has_clean_license(sub)
            if not ok_lic:
                skipped.append(f"{slug}(license={lic})")
                continue
            name = slug
            style_world = "staged_feta"

        has_brace = (sub / f"{slug}-brace.otf").is_file()
        brace_slug = slug if has_brace else "emmentaler"
        discovered.append(
            LilyPondFont(
                slug=slug,
                name=name,
                brace_slug=brace_slug,
                font_dir=sub,
                license=lic,
                style_world=style_world,
            )
        )
        seen_slugs.add(slug)

    logger.info(
        "Discovered %d LilyPond Feta fonts (%s); skipped=%s",
        len(discovered),
        ", ".join(f.slug for f in discovered),
        ", ".join(skipped) if skipped else "none",
    )
    return discovered


def sample_tuplet_style(rng_or_seed: Union[random.Random, int]) -> TupletStyle:
    """Deterministically sample a GT-safe LilyPond tuplet bracket & number style."""
    rng = rng_or_seed if isinstance(rng_or_seed, random.Random) else random.Random(int(rng_or_seed))

    u_vis = rng.random()
    if u_vis < 0.35:
        bracket_visibility = "##t"
    elif u_vis < 0.80:
        bracket_visibility = "#'if-no-beam"
    else:
        bracket_visibility = "##f"

    tuplet_slur = rng.random() < 0.25
    thickness = round(rng.uniform(0.8, 2.2), 2)
    edge_height = round(rng.uniform(0.0, 1.2), 2)
    bracket_flare = round(rng.uniform(0.0, 0.45), 2)
    padding = round(rng.uniform(0.6, 1.8), 2)

    u_dir = rng.random()
    if u_dir < 0.60:
        direction: Optional[str] = None
    elif u_dir < 0.80:
        direction = "#UP"
    else:
        direction = "#DOWN"

    u_txt = rng.random()
    if u_txt < 0.65:
        number_text_mode = "default"
    elif u_txt < 0.90:
        number_text_mode = "fraction"
    else:
        number_text_mode = "fraction_note"

    font_shape = "#'italic" if rng.random() < 0.55 else "#'upright"
    font_series = "#'bold" if rng.random() < 0.50 else "#'medium"
    font_size = round(rng.uniform(-2.0, 2.0), 2)

    return TupletStyle(
        bracket_visibility=bracket_visibility,
        tuplet_slur=tuplet_slur,
        thickness=thickness,
        edge_height=edge_height,
        bracket_flare=bracket_flare,
        padding=padding,
        direction=direction,
        number_text_mode=number_text_mode,
        font_shape=font_shape,
        font_series=font_series,
        font_size=font_size,
    )


def sample_lilypond_style(
    seed: int,
    fonts: Optional[Sequence[LilyPondFont]] = None,
    dpi: Optional[int] = None,
) -> LilyPondStyle:
    """Deterministically sample a GT-safe LilyPond engraving style from ``seed``."""
    rng = random.Random(int(seed))
    font_pool = list(fonts) if fonts else discover_lilypond_fonts()
    chosen_font = rng.choice(font_pool)

    preset_name, paper_name, width_mm, height_mm, is_land, st_lo, st_hi = rng.choice(
        LILYPOND_PAPER_PRESETS
    )
    dpi_bucket = int(dpi) if dpi is not None else int(rng.choice(VARIANCE_V5_DPI_BUCKETS))
    staff_size = round(rng.uniform(st_lo, st_hi), 2)

    # Sample core layout/engraving fields first, then Wave-1 tuplet & church-rest styles
    base_kwargs: Dict[str, Any] = dict(
        music_font=chosen_font.slug,
        brace_font=chosen_font.brace_slug,
        font_dir=str(chosen_font.font_dir) if chosen_font.font_dir is not None else None,
        font_style_world=chosen_font.style_world,
        roman_font=rng.choice(LILYPOND_ROMAN_FONTS),
        sans_font=rng.choice(LILYPOND_SANS_FONTS),
        mono_font=rng.choice(LILYPOND_MONO_FONTS),
        paper_preset=preset_name,
        paper_size=paper_name,
        width_mm=width_mm,
        height_mm=height_mm,
        is_landscape=is_land,
        staff_size=staff_size,
        dpi_bucket=dpi_bucket,
        margin_top_mm=round(rng.uniform(10.0, 22.0), 1),
        margin_bottom_mm=round(rng.uniform(10.0, 22.0), 1),
        margin_left_mm=round(rng.uniform(10.0, 22.0), 1),
        margin_right_mm=round(rng.uniform(10.0, 22.0), 1),
        ragged_right=(rng.random() < 0.25),
        ragged_last=(rng.random() < 0.60),
        ragged_bottom=(rng.random() < 0.45),
        ragged_last_bottom=(rng.random() < 0.70),
        print_page_number=(rng.random() < 0.75),
        staff_thickness=round(rng.uniform(0.85, 1.35), 2),
        stem_thickness=round(rng.uniform(1.05, 1.55), 2),
        beam_thickness=round(rng.uniform(0.42, 0.56), 2),
        barline_thickness=round(rng.uniform(1.5, 2.2), 2),
        system_spacing=round(rng.uniform(10.0, 18.0), 1),
        system_min_distance=round(rng.uniform(6.0, 11.0), 1),
        system_padding=round(rng.uniform(1.0, 4.0), 1),
        markup_system_spacing=round(rng.uniform(4.0, 10.0), 1),
        seed=int(seed),
    )
    tuplet_style = sample_tuplet_style(rng)
    church_rests = rng.random() < 0.25

    # VARIANCE.md v6.3 M1-M10 / E1-E10 pure engraving-layer sampling
    beam_damping = 100000.0 if rng.random() < 0.12 else round(rng.uniform(0.6, 2.5), 2)
    beam_french_beaming = rng.random() < 0.20
    stem_length_fraction = round(rng.uniform(0.85, 1.18), 2)

    u_flag = rng.random()
    if u_flag < 0.15:
        flag_stencil = "#modern-straight-flag"
    elif u_flag < 0.23:
        flag_stencil = "#old-straight-flag"
    elif u_flag < 0.28:
        flag_stencil = "#flat-flag"
    else:
        flag_stencil = "default"

    stem_tremolo_slope = round(rng.uniform(0.15, 0.50), 2)
    stem_tremolo_style = "#'rectangle" if rng.random() < 0.30 else "default"

    slur_thickness = round(rng.uniform(1.0, 2.2), 2)
    slur_height_limit = round(rng.uniform(1.2, 3.0), 2)
    slur_eccentricity = round(rng.uniform(-0.8, 0.8), 2)
    slur_dashed = rng.random() < 0.05
    tie_thickness = round(rng.uniform(1.0, 2.2), 2)
    tie_height_limit = round(rng.uniform(0.8, 1.8), 2)
    hairpin_height = round(rng.uniform(0.4, 1.0), 2)

    print_key_cancellation = rng.random() >= 0.35
    numeric_time_signature = rng.random() < 0.50
    rest_style = "#'classical" if rng.random() < 0.15 else "default"
    volta_bracket_thickness = round(rng.uniform(1.0, 2.2), 2)
    volta_bracket_edge_height = round(rng.uniform(1.2, 2.6), 2)

    u_reh = rng.random()
    if u_reh < 0.45:
        rehearsal_mark_formatter = "#format-mark-box-letters"
    elif u_reh < 0.70:
        rehearsal_mark_formatter = "#format-mark-circle-letters"
    else:
        rehearsal_mark_formatter = "#format-mark-letters"

    u_bnum = rng.random()
    if u_bnum < 0.40:
        bar_number_visibility = "system_start"
    elif u_bnum < 0.60:
        bar_number_visibility = "every_1"
    elif u_bnum < 0.85:
        bar_number_visibility = "every_5"
    else:
        bar_number_visibility = "every_10"

    system_separator_slash = rng.random() < 0.25

    extra_natural = rng.random() < 0.35
    accidental_whiteout = rng.random() < 0.15
    script_avoid_slur = rng.choice(("#'inside", "#'outside", "#'around"))
    script_toward_stem_shift = rng.choice((0.0, 0.5, 1.0))
    pedal_sustain_style = rng.choice(("#'text", "#'bracket", "#'mixed"))
    ledger_length_fraction = round(rng.uniform(0.18, 0.45), 2)
    merge_differently_headed = rng.random() < 0.50

    return LilyPondStyle(
        **base_kwargs,
        tuplet_style=tuplet_style,
        church_rests=church_rests,
        beam_damping=beam_damping,
        beam_french_beaming=beam_french_beaming,
        stem_length_fraction=stem_length_fraction,
        flag_stencil=flag_stencil,
        stem_tremolo_slope=stem_tremolo_slope,
        stem_tremolo_style=stem_tremolo_style,
        slur_thickness=slur_thickness,
        slur_height_limit=slur_height_limit,
        slur_eccentricity=slur_eccentricity,
        slur_dashed=slur_dashed,
        tie_thickness=tie_thickness,
        tie_height_limit=tie_height_limit,
        hairpin_height=hairpin_height,
        print_key_cancellation=print_key_cancellation,
        numeric_time_signature=numeric_time_signature,
        rest_style=rest_style,
        volta_bracket_thickness=volta_bracket_thickness,
        volta_bracket_edge_height=volta_bracket_edge_height,
        rehearsal_mark_formatter=rehearsal_mark_formatter,
        bar_number_visibility=bar_number_visibility,
        system_separator_slash=system_separator_slash,
        extra_natural=extra_natural,
        accidental_whiteout=accidental_whiteout,
        script_avoid_slur=script_avoid_slur,
        script_toward_stem_shift=script_toward_stem_shift,
        pedal_sustain_style=pedal_sustain_style,
        ledger_length_fraction=ledger_length_fraction,
        merge_differently_headed=merge_differently_headed,
    )


def build_lilypond_micro_v6(style: LilyPondStyle) -> Dict[str, Any]:
    """Build canonical VARIANCE.md v6.3 ``micro_v6`` provenance dict for LilyPond."""
    ts = style.tuplet_style
    if ts.tuplet_slur:
        m0_bracket = "slur"
    elif ts.bracket_visibility == "##t":
        m0_bracket = "forced"
    elif ts.bracket_visibility == "##f":
        m0_bracket = "bare"
    else:
        m0_bracket = "if_no_beam"

    if ts.direction == "#UP":
        m0_placement = "above"
    elif ts.direction == "#DOWN":
        m0_placement = "below"
    else:
        m0_placement = "neutral"

    if style.beam_damping >= 1000.0:
        m1_beam_slope = "flat"
    elif style.beam_damping < 1.0:
        m1_beam_slope = "steep"
    else:
        m1_beam_slope = "damped"

    if style.slur_eccentricity > 0.25:
        m2_slur_curve = "high_shoulder"
    elif style.slur_eccentricity < -0.25:
        m2_slur_curve = "flat_apex"
    else:
        m2_slur_curve = "dome"

    if style.hairpin_height < 0.55:
        m2_hairpin_aperture = "narrow"
    elif style.hairpin_height > 0.85:
        m2_hairpin_aperture = "wide"
    else:
        m2_hairpin_aperture = "standard"

    if "box" in style.rehearsal_mark_formatter:
        m10_reh_style = "box"
    elif "circle" in style.rehearsal_mark_formatter:
        m10_reh_style = "circle"
    else:
        m10_reh_style = "plain"

    avoid_clean = style.script_avoid_slur.lstrip("#'")
    pedal_clean = style.pedal_sustain_style.lstrip("#'")
    flag_clean = "curved" if style.flag_stencil == "default" else style.flag_stencil.lstrip("#")

    return {
        "schema": "micro_v6",
        "renderer": "jit_lilypond",
        "svg_perturbed": False,
        "hide_empty_staves": False,
        "gt_invariance_ok": True,
        "manifold_mode": "uncoupled",
        "archetype_id": style.font_style_world,
        # M0: Tuplets
        "m0_bracket": m0_bracket,
        "m0_slope": "sloped",
        "m0_digit": ts.number_text_mode,
        "m0_placement": m0_placement,
        "m0_erase_bg": False,
        "m0_fingering_coloc": False,
        # M1: Beams, Stems, Flags & Tremolos
        "m1_beam_slope": m1_beam_slope,
        "m1_french_beaming": bool(style.beam_french_beaming),
        "m1_flag_style": flag_clean,
        "m1_tremolo_2n": "default",
        "m1_tremolo_1n": "rectangle" if style.stem_tremolo_style == "#'rectangle" else "slanted",
        # M2: Slurs, Ties, Gliss & Hairpins
        "m2_slur_curve": m2_slur_curve,
        "m2_slur_line": "dashed" if style.slur_dashed else "solid",
        "m2_gliss_style": "default",
        "m2_hairpin_aperture": m2_hairpin_aperture,
        # M3: Clefs, Keys, Meters & Barlines
        "m3_clef_allograph": "default",
        "m3_key_cancel": bool(style.print_key_cancellation),
        "m3_meter_style": "numeric" if style.numeric_time_signature else "symbol",
        "m3_barline_style": "standard",
        # M4: Rests, MMRest & Repeats/Nav
        "m4_qrest_style": "classical" if style.rest_style == "#'classical" else "modern",
        "m4_mmrest_style": "church" if style.church_rests else "hbar",
        "m4_volta_style": "thick" if style.volta_bracket_thickness >= 1.7 else "standard",
        "m4_nav_style": "default",
        # M5: Accidentals
        "m5_caut_acc": "extra_natural" if style.extra_natural else "bare",
        "m5_dbl_sharp": "default",
        "m5_acc_whiteout": bool(style.accidental_whiteout),
        # M6: Dynamics, Articulations, Ornaments & Fermatas
        "m6_dyn_style": "default",
        "m6_staccato": f"shift_{style.script_toward_stem_shift:.1f}_{avoid_clean}",
        "m6_trill_style": "default",
        "m6_fermata_style": "default",
        "m6_breath_style": "default",
        # M7: Graces, Cues, Ossias, Arps & Pedals
        "m7_grace_scale": "default",
        "m7_cue_scale": "default",
        "m7_has_ossia": False,
        "m7_arp_style": "default",
        "m7_pedal_style": pedal_clean,
        # M8: Lyrics, Harm, Frame & FB
        "m8_lyric_style": "default",
        "m8_harm_style": "default",
        "m8_frame_style": "default",
        "m8_fb_style": "default",
        # M9: Noteheads, Polyphony, Ledgers & TAB
        "m9_notehead_var": f"optical_{style.staff_size:.1f}pt",
        "m9_unison_mode": "merge_diff_headed" if style.merge_differently_headed else "split",
        "m9_tab_stem": "default",
        "m9_tab_halo": "default",
        # M10: Layout, Casting-Off, Rehearsal Marks & Dividers
        "m10_staff_line_sp": round(float(style.staff_thickness), 3),
        "m10_divider": "slash" if style.system_separator_slash else "none",
        "m10_mnum": style.bar_number_visibility,
        "m10_reh_style": m10_reh_style,
        "m10_distractors": [],
        "m10_page_size": style.paper_preset,
        "m10_screen_repro": "clean",
        # Continuous numeric telemetry for stream knob-entropy audit (G10)
        "staff_size_pt": round(float(style.staff_size), 2),
        "beam_damping": float(style.beam_damping),
        "stem_length_fraction": round(float(style.stem_length_fraction), 2),
        "slur_thickness": round(float(style.slur_thickness), 2),
        "slur_height_limit": round(float(style.slur_height_limit), 2),
        "slur_eccentricity": round(float(style.slur_eccentricity), 2),
        "tie_thickness": round(float(style.tie_thickness), 2),
        "tie_height_limit": round(float(style.tie_height_limit), 2),
        "hairpin_height": round(float(style.hairpin_height), 2),
        "ledger_length_fraction": round(float(style.ledger_length_fraction), 2),
        "volta_bracket_thickness": round(float(style.volta_bracket_thickness), 2),
        "volta_bracket_edge_height": round(float(style.volta_bracket_edge_height), 2),
        "stem_tremolo_slope": round(float(style.stem_tremolo_slope), 2),
        "script_avoid_slur": avoid_clean,
        "script_toward_stem_shift": round(float(style.script_toward_stem_shift), 1),
    }


def _ly_bool(v: bool) -> str:
    return "##t" if v else "##f"


def _escape_ly_string(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def inject_lilypond_style(ly_text: str, style: LilyPondStyle) -> str:
    """Inject GT-safe ``\\paper`` / ``\\layout`` / ``\\header`` randomization into a ``.ly`` file.

    Guarantees:
      - ``tagline = ##f`` is always set (overrides any musicxml2ly ``\\header``).
      - ``RemoveEmptyStaves`` / ``RemoveAllEmptyStaves`` are NEVER emitted and any
        pre-existing occurrences are stripped so staves cannot be dropped.
      - ``\\pointAndClickOff`` is ensured.
    """
    # Strictly strip any RemoveEmptyStaves / RemoveAllEmptyStaves from source .ly
    sanitized = _REMOVE_EMPTY_STAVES_RE.sub("", ly_text)

    paper_size_expr = (
        f'#(set-paper-size "{_escape_ly_string(style.paper_size)}" \'landscape)'
        if style.is_landscape
        else f'#(set-paper-size "{_escape_ly_string(style.paper_size)}")'
    )

    music_esc = _escape_ly_string(style.music_font)
    brace_esc = _escape_ly_string(style.brace_font)
    roman_esc = _escape_ly_string(style.roman_font)
    sans_esc = _escape_ly_string(style.sans_font)
    mono_esc = _escape_ly_string(style.mono_font)

    # Score context (M3/M4/M10: rehearsal marks, bar numbers, volta brackets)
    bnum_map = {
        "system_start": "#first-bar-number-invisible-save-broken-bars",
        "every_1": "#(every-nth-bar-number-visible 1)",
        "every_5": "#(every-nth-bar-number-visible 5)",
        "every_10": "#(every-nth-bar-number-visible 10)",
    }
    bnum_expr = bnum_map.get(
        style.bar_number_visibility,
        "#first-bar-number-invisible-save-broken-bars",
    )
    score_lines: List[str] = [
        f"    rehearsalMarkFormatter = {style.rehearsal_mark_formatter}",
        f"    barNumberVisibility = {bnum_expr}",
        f"    \\override VoltaBracket.thickness = #{style.volta_bracket_thickness:.2f}",
        f"    \\override VoltaBracket.edge-height = #'({style.volta_bracket_edge_height:.2f} . {style.volta_bracket_edge_height:.2f})",
    ]
    if style.bar_number_visibility in ("every_1", "every_5", "every_10"):
        score_lines.append("    \\override BarNumber.break-visibility = #end-of-line-invisible")
    score_context_body = "\n".join(score_lines)

    # Staff context (M3/M5/M7/M9: key cancellation, numeric time sig, extraNatural, pedal, ledgers, unison merge)
    staff_lines: List[str] = [
        f"    printKeyCancellation = {_ly_bool(style.print_key_cancellation)}",
        f"    extraNatural = {_ly_bool(style.extra_natural)}",
        f"    pedalSustainStyle = {style.pedal_sustain_style}",
        f"    \\override StaffSymbol.thickness = #{style.staff_thickness:.2f}",
        f"    \\override Stem.thickness = #{style.stem_thickness:.2f}",
        f"    \\override Beam.beam-thickness = #{style.beam_thickness:.2f}",
        f"    \\override BarLine.hair-thickness = #{style.barline_thickness:.2f}",
        f"    \\override LedgerLineSpanner.length-fraction = #{style.ledger_length_fraction:.2f}",
        f"    \\override NoteCollision.merge-differently-headed = {_ly_bool(style.merge_differently_headed)}",
    ]
    if style.numeric_time_signature:
        staff_lines.append("    \\numericTimeSignature")
    staff_context_body = "\n".join(staff_lines)

    # Voice context (M0/M1/M2/M4/M5/M6: tuplets, beams, stems, flags, tremolos, slurs, ties, hairpins, rests, scripts)
    ts = style.tuplet_style
    beam_damp_str = f"#{int(round(style.beam_damping))}" if style.beam_damping >= 1000.0 else f"#{style.beam_damping:.2f}"
    voice_lines: List[str] = [
        f"    \\override TupletBracket.bracket-visibility = {ts.bracket_visibility}",
        f"    \\override TupletBracket.tuplet-slur = {_ly_bool(ts.tuplet_slur)}",
        f"    \\override TupletBracket.thickness = #{ts.thickness:.2f}",
        f"    \\override TupletBracket.edge-height = #'({ts.edge_height:.2f} . {ts.edge_height:.2f})",
        f"    \\override TupletBracket.bracket-flare = #'({ts.bracket_flare:.2f} . {ts.bracket_flare:.2f})",
        f"    \\override TupletBracket.padding = #{ts.padding:.2f}",
    ]
    if ts.direction in ("#UP", "#DOWN"):
        voice_lines.append(f"    \\override TupletBracket.direction = {ts.direction}")
    if ts.number_text_mode == "fraction":
        voice_lines.append("    \\override TupletNumber.text = #tuplet-number::calc-fraction-text")
    elif ts.number_text_mode == "fraction_note":
        voice_lines.append(
            "    \\override TupletNumber.text = "
            "#(tuplet-number::append-note-wrapper tuplet-number::calc-fraction-text (ly:make-duration 3 0))"
        )
    voice_lines.extend(
        [
            f"    \\override TupletNumber.font-shape = {ts.font_shape}",
            f"    \\override TupletNumber.font-series = {ts.font_series}",
            f"    \\override TupletNumber.font-size = #{ts.font_size:.2f}",
            f"    \\override MultiMeasureRest.expand-limit = #{8 if style.church_rests else 1}",
            # M1 / E2
            f"    \\override Beam.damping = {beam_damp_str}",
            f"    \\override Beam.french-beaming = {_ly_bool(style.beam_french_beaming)}",
            f"    \\override Stem.length-fraction = #{style.stem_length_fraction:.2f}",
            f"    \\override StemTremolo.slope = #{style.stem_tremolo_slope:.2f}",
        ]
    )
    if style.flag_stencil in ("#modern-straight-flag", "#old-straight-flag", "#flat-flag"):
        voice_lines.append(f"    \\override Flag.stencil = {style.flag_stencil}")
    if style.stem_tremolo_style == "#'rectangle":
        voice_lines.append("    \\override StemTremolo.style = #'rectangle")
    # M2 / E3
    voice_lines.extend(
        [
            f"    \\override Slur.thickness = #{style.slur_thickness:.2f}",
            f"    \\override Slur.height-limit = #{style.slur_height_limit:.2f}",
            f"    \\override Slur.eccentricity = #{style.slur_eccentricity:.2f}",
            f"    \\override Tie.thickness = #{style.tie_thickness:.2f}",
            f"    \\override Tie.height-limit = #{style.tie_height_limit:.2f}",
            f"    \\override Hairpin.height = #{style.hairpin_height:.2f}",
        ]
    )
    if style.slur_dashed:
        voice_lines.append("    \\slurDashed")
    # M4 / M5 / M6
    if style.rest_style == "#'classical":
        voice_lines.append("    \\override Rest.style = #'classical")
    if style.accidental_whiteout:
        voice_lines.append("    \\override Accidental.whiteout = ##t")
    voice_lines.extend(
        [
            f"    \\override Script.avoid-slur = {style.script_avoid_slur}",
            f"    \\override Script.toward-stem-shift = #{style.script_toward_stem_shift:.2f}",
        ]
    )
    voice_context_body = "\n".join(voice_lines)

    separator_line = (
        "  system-separator-markup = \\slashSeparator\n"
        if style.system_separator_slash
        else ""
    )

    top_inject = (
        f"\n% --- UniOMR JIT LilyPond GT-safe style (seed={style.seed}) ---\n"
        f"\\pointAndClickOff\n"
        f"#(set-global-staff-size {style.staff_size:.2f})\n"
        f"\\paper {{\n"
        f"  {paper_size_expr}\n"
        f"  top-margin = {style.margin_top_mm:.1f}\\mm\n"
        f"  bottom-margin = {style.margin_bottom_mm:.1f}\\mm\n"
        f"  left-margin = {style.margin_left_mm:.1f}\\mm\n"
        f"  right-margin = {style.margin_right_mm:.1f}\\mm\n"
        f"  ragged-right = {_ly_bool(style.ragged_right)}\n"
        f"  ragged-last = {_ly_bool(style.ragged_last)}\n"
        f"  ragged-bottom = {_ly_bool(style.ragged_bottom)}\n"
        f"  ragged-last-bottom = {_ly_bool(style.ragged_last_bottom)}\n"
        f"  print-page-number = {_ly_bool(style.print_page_number)}\n"
        f"{separator_line}"
        f"  system-system-spacing.basic-distance = #{style.system_spacing:.1f}\n"
        f"  system-system-spacing.minimum-distance = #{style.system_min_distance:.1f}\n"
        f"  system-system-spacing.padding = #{style.system_padding:.1f}\n"
        f"  markup-system-spacing.basic-distance = #{style.markup_system_spacing:.1f}\n"
        f"  #(define fonts\n"
        f"    (set-global-fonts\n"
        f'      #:music "{music_esc}"\n'
        f'      #:brace "{brace_esc}"\n'
        f'      #:roman "{roman_esc}"\n'
        f'      #:sans "{sans_esc}"\n'
        f'      #:typewriter "{mono_esc}"\n'
        f"      #:factor (/ staff-height pt 20)))\n"
        f"}}\n"
        f"\\layout {{\n"
        f"  \\context {{\n"
        f"    \\Score\n"
        f"{score_context_body}\n"
        f"  }}\n"
        f"  \\context {{\n"
        f"    \\Staff\n"
        f"{staff_context_body}\n"
        f"  }}\n"
        f"  \\context {{\n"
        f"    \\Voice\n"
        f"{voice_context_body}\n"
        f"  }}\n"
        f"}}\n"
        f"% --- end UniOMR JIT top style ---\n"
    )

    m = _VERSION_LINE_RE.search(sanitized)
    if m:
        body = sanitized[: m.end()] + top_inject + sanitized[m.end() :]
    else:
        body = '\\version "2.24.4"\n' + top_inject + sanitized

    # Append header override last so tagline = ##f always wins over musicxml2ly's \header
    footer_inject = "\n\\header {\n  tagline = ##f\n}\n"
    return body + footer_inject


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


def _collect_lilypond_svgs(out_dir: Path, prefix_name: str) -> List[Path]:
    """Collect single-page (<prefix>.svg) or multi-page (<prefix>-1.svg, ...) SVGs in page order."""
    single = out_dir / f"{prefix_name}.svg"
    if single.is_file():
        return [single]

    numbered: List[Tuple[int, Path]] = []
    pat = re.compile(rf"^{re.escape(prefix_name)}-(\d+)\.svg$")
    for p in out_dir.iterdir():
        if not p.is_file():
            continue
        m = pat.match(p.name)
        if m:
            numbered.append((int(m.group(1)), p))
    numbered.sort(key=lambda kv: kv[0])
    return [p for _, p in numbered]


_SVG_OPEN_TAG_RE = re.compile(r"<svg\b[^>]*>", flags=re.IGNORECASE | re.DOTALL)
_SVG_DIM_RE = re.compile(
    r'\b(width|height)\s*=\s*"([0-9]+(?:\.[0-9]+)?)(mm|cm|in|pt|px)?"',
    flags=re.IGNORECASE,
)


def _normalize_svg_root_size(svg_text: str, width_px: int) -> str:
    """Convert physical root ``<svg width="..mm" height="..mm">`` to ``px`` for resvg_py."""
    m = _SVG_OPEN_TAG_RE.search(svg_text)
    if not m:
        return svg_text
    tag = m.group(0)
    dims: Dict[str, Tuple[float, str]] = {}
    for dm in _SVG_DIM_RE.finditer(tag):
        dims[dm.group(1).lower()] = (float(dm.group(2)), (dm.group(3) or "px").lower())
    if "width" not in dims or "height" not in dims:
        return svg_text
    w_val, w_unit = dims["width"]
    h_val, h_unit = dims["height"]
    if w_unit == "px" and h_unit == "px":
        return svg_text
    if w_val <= 0 or h_val <= 0:
        return svg_text
    unit_to_mm = {"mm": 1.0, "cm": 10.0, "in": 25.4, "pt": 25.4 / 72.0, "px": 25.4 / 96.0}
    w_mm = w_val * unit_to_mm.get(w_unit, 1.0)
    h_mm = h_val * unit_to_mm.get(h_unit, 1.0)
    h_px = max(1, int(round(int(width_px) * (h_mm / w_mm))))

    def _repl(dm: re.Match[str]) -> str:
        attr = dm.group(1).lower()
        return f'{attr}="{int(width_px)}px"' if attr == "width" else f'{attr}="{h_px}px"'

    new_tag = _SVG_DIM_RE.sub(_repl, tag)
    return svg_text[: m.start()] + new_tag + svg_text[m.end() :]


def _svg_to_rgb_png(svg_text: str, width_px: int, out_png: Path) -> Tuple[int, int]:
    """Rasterize SVG string onto a white RGB background via resvg_py with atomic write."""
    import resvg_py  # type: ignore

    norm_svg = _normalize_svg_root_size(svg_text, width_px=int(width_px))
    png_bytes = resvg_py.svg_to_bytes(svg_string=norm_svg, width=int(width_px))
    rgba = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    bg = Image.new("RGB", rgba.size, (255, 255, 255))
    bg.paste(rgba, mask=rgba.split()[3])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_png.with_suffix(".tmp.png")
    bg.save(tmp_p, format="PNG", compress_level=1)
    os.replace(tmp_p, out_png)
    return bg.size


def _is_raw_musicxml_string(value: Union[str, Path]) -> bool:
    if isinstance(value, Path):
        return False
    s = value.lstrip()
    return s.startswith("<?xml") or "<score-partwise" in s[:512] or "<score-timewise" in s[:512]


def render_musicxml_lilypond(
    musicxml_path_or_str: Union[str, Path],
    seed: int,
    out_dir: Union[str, Path],
    *,
    stem: Optional[str] = None,
    dpi: Optional[int] = None,
    max_pages: int = 24,
    musicxml2ly_timeout_sec: float = 10.0,
    lilypond_timeout_sec: float = 15.0,
    tools: Optional[LilyPondTools] = None,
    fonts: Optional[Sequence[LilyPondFont]] = None,
    fonts_dir: Optional[Union[str, Path]] = None,
    style_override: Optional[LilyPondStyle] = None,
) -> Optional[Dict[str, Any]]:
    """Render MusicXML via GNU LilyPond SVG backend -> white-background RGB PNG page(s).

    Returns a metadata dict with ``page_paths``, ``page_sizes``, ``n_pages``,
    timing breakdowns, and ``meta`` (style/font/paper/DPI), or ``None`` if
    LilyPond is unavailable or rendering fails / times out.
    """
    t0 = time.perf_counter()
    resolved_tools = tools if tools is not None else detect_lilypond_tools(probe_version=True)
    if resolved_tools is None:
        logger.debug("LilyPond tools not detected; skipping LilyPond render.")
        return None

    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)

    if style_override is not None:
        style = style_override
    else:
        font_pool = list(fonts) if fonts is not None else discover_lilypond_fonts(fonts_dir=fonts_dir)
        style = sample_lilypond_style(seed=seed, fonts=font_pool, dpi=dpi)

    width_px = max(1024, min(2480, int(round((style.width_mm / 25.4) * style.dpi_bucket))))

    tmp_dir = Path(tempfile.mkdtemp(prefix="ly_jit_"))
    try:
        # 1. Resolve input MusicXML file inside isolated temp dir
        if _is_raw_musicxml_string(musicxml_path_or_str):
            xml_path = tmp_dir / "input.musicxml"
            xml_path.write_text(str(musicxml_path_or_str), encoding="utf-8")
            base_stem = stem or f"ly_{int(seed)}"
        else:
            src_path = Path(musicxml_path_or_str)
            if not src_path.is_file():
                return None
            base_stem = stem or f"{src_path.stem}_ly_{int(seed)}"
            if src_path.suffix.lower() == ".mxl":
                extracted = _extract_mxl_to_xml(src_path, tmp_dir)
                if extracted is None:
                    return None
                xml_path = extracted
            else:
                xml_path = src_path

        # 2. Convert MusicXML -> .ly via musicxml2ly
        raw_ly = tmp_dir / "converted.ly"
        m2l_cmd = [
            *resolved_tools.musicxml2ly_cmd,
            "--no-page-layout",
            "--nd",
            "--nrp",
            "--loglevel=ERROR",
            "-o",
            str(raw_ly),
            str(xml_path),
        ]
        t_m2l0 = time.perf_counter()
        try:
            m2l_res = _run_with_hard_timeout(
                m2l_cmd, timeout_sec=musicxml2ly_timeout_sec, cwd=tmp_dir
            )
        except subprocess.TimeoutExpired:
            logger.warning("musicxml2ly timed out after %.1fs (seed=%s)", musicxml2ly_timeout_sec, seed)
            return None
        m2l_ms = (time.perf_counter() - t_m2l0) * 1000.0

        if m2l_res.returncode != 0 or not raw_ly.is_file():
            logger.debug(
                "musicxml2ly failed (rc=%s): %s",
                m2l_res.returncode,
                (m2l_res.stderr or "")[:400],
            )
            return None

        raw_ly_text = raw_ly.read_text(encoding="utf-8", errors="replace")
        styled_ly_text = inject_lilypond_style(raw_ly_text, style)
        styled_ly = tmp_dir / "styled.ly"
        styled_ly.write_text(styled_ly_text, encoding="utf-8")

        # 3. Render .ly -> SVG page(s) via LilyPond
        svg_prefix = tmp_dir / "page"
        ly_cmd: List[str] = [resolved_tools.lilypond_bin]
        if style.font_dir:
            ly_cmd.extend(["-I", style.font_dir])
        ly_cmd.extend(
            [
                "-dbackend=svg",
                "-dno-point-and-click",
                "--loglevel=ERROR",
                "-o",
                str(svg_prefix),
                str(styled_ly),
            ]
        )

        t_ly0 = time.perf_counter()
        try:
            ly_res = _run_with_hard_timeout(
                ly_cmd, timeout_sec=lilypond_timeout_sec, cwd=tmp_dir
            )
        except subprocess.TimeoutExpired:
            logger.warning("lilypond timed out after %.1fs (seed=%s)", lilypond_timeout_sec, seed)
            return None
        ly_ms = (time.perf_counter() - t_ly0) * 1000.0

        svgs = _collect_lilypond_svgs(tmp_dir, "page")
        if ly_res.returncode != 0 or not svgs or len(svgs) > int(max_pages):
            logger.debug(
                "lilypond failed (rc=%s, n_svgs=%d): %s",
                ly_res.returncode,
                len(svgs),
                (ly_res.stderr or "")[:400],
            )
            return None

        # 4. Rasterize SVG page(s) -> white-background RGB PNG via resvg_py
        t_ras0 = time.perf_counter()
        page_paths: List[str] = []
        page_sizes: List[Tuple[int, int]] = []
        for p_idx, svg_p in enumerate(svgs, start=1):
            svg_text = svg_p.read_text(encoding="utf-8", errors="replace")
            out_png = (
                out_dir_p / f"{base_stem}.png"
                if len(svgs) == 1
                else out_dir_p / f"{base_stem}_p{p_idx:02d}.png"
            )
            w_out, h_out = _svg_to_rgb_png(svg_text, width_px=width_px, out_png=out_png)
            if w_out < 256 or h_out < 256:
                try:
                    out_png.unlink()
                except OSError:
                    pass
                return None
            page_paths.append(str(out_png))
            page_sizes.append((w_out, h_out))
        ras_ms = (time.perf_counter() - t_ras0) * 1000.0

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    total_ms = (time.perf_counter() - t0) * 1000.0
    style_meta = asdict(style)
    return {
        "page_paths": page_paths,
        "page_sizes": page_sizes,
        "n_pages": len(page_paths),
        "renderer": "lilypond",
        "lilypond_version": resolved_tools.version,
        "render_ms": round(total_ms, 2),
        "musicxml2ly_ms": round(m2l_ms, 2),
        "lilypond_ms": round(ly_ms, 2),
        "raster_ms": round(ras_ms, 2),
        "meta": {
            "engraver": "lilypond",
            "lilypond_version": resolved_tools.version,
            "font": style.music_font,
            "brace_font": style.brace_font,
            "font_style_world": style.font_style_world,
            "text_font": style.roman_font,
            "sans_font": style.sans_font,
            "mono_font": style.mono_font,
            "page_preset": style.paper_preset,
            "paper_size": style.paper_size,
            "is_landscape": style.is_landscape,
            "staff_size": style.staff_size,
            "dpi_bucket": style.dpi_bucket,
            "width_px_target": width_px,
            "width_px": page_sizes[0][0],
            "height_px": page_sizes[0][1],
            "n_pages": len(page_paths),
            "seed": int(seed),
            "tuplet_style": asdict(style.tuplet_style),
            "church_rests": bool(style.church_rests),
            "micro_v6": build_lilypond_micro_v6(style),
            "style": style_meta,
        },
    }

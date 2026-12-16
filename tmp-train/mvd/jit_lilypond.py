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

from dataclasses import asdict, dataclass, field, replace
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

# Built-in LilyPond 2.24.4 paper names recognized directly by #(set-paper-size "...")
_LILYPOND_BUILTIN_PAPER_SIZES = frozenset(("a4", "letter", "b4", "a5"))

# (preset_name, lilypond_paper_name, width_mm, height_mm, is_landscape, staff_lo, staff_hi)
# 13 standard page sizes spanning full 11.0..26.0 pt optical masters (E1).
LILYPOND_PAPER_PRESETS: Tuple[Tuple[str, str, float, float, bool, float, float], ...] = (
    ("A4", "a4", 210.0, 297.0, False, 11.0, 25.0),
    ("Landscape_A4", "a4", 297.0, 210.0, True, 11.0, 24.0),
    ("Letter", "letter", 215.9, 279.4, False, 11.0, 25.0),
    ("Landscape_Letter", "letter", 279.4, 215.9, True, 11.0, 24.0),
    ("B4", "b4", 250.0, 353.0, False, 14.0, 26.0),
    ("A5", "a5", 148.0, 210.0, False, 11.0, 19.0),
    ("Folio", "folio", 240.0, 355.0, False, 14.0, 26.0),
    ("Octavo", "octavo", 171.0, 267.0, False, 12.0, 20.0),
    ("march_card", "march_card", 171.0, 133.0, False, 11.0, 16.0),
    ("pew_6x9", "pew_6x9", 152.0, 229.0, False, 11.5, 19.0),
    ("oblong_9x6", "oblong_9x6", 229.0, 152.0, False, 11.5, 19.0),
    ("concert_9x12", "concert_9x12", 229.0, 305.0, False, 13.0, 25.0),
    ("concert_10x13", "concert_10x13", 254.0, 330.0, False, 14.0, 26.0),
)

_PAPER_PRESETS_BY_NAME: Dict[str, Tuple[str, str, float, float, bool, float, float]] = {
    p[0]: p for p in LILYPOND_PAPER_PRESETS
}

# G1 Correlated House-Style Archetypes (70% archetype / 20% Beta(2,2) interp / 10% uncoupled)
LILYPOND_ARCHETYPES: Tuple[str, ...] = (
    "urtext_barenreiter",
    "henle",
    "peters",
    "dover_19c",
    "modern_jazz_realbook",
    "pocket_miniature",
    "choral_octavo",
)

_LILYPOND_ARCHETYPE_SPECS: Dict[str, Dict[str, Any]] = {
    "urtext_barenreiter": {
        "page_presets": ("A4", "B4", "Folio", "concert_9x12", "concert_10x13"),
        "staff_size": (17.5, 22.0),
        "staff_thickness": (0.90, 1.15),
        "stem_thickness": (1.10, 1.35),
        "beam_thickness": (0.44, 0.50),
        "barline_thickness": (1.60, 1.95),
        "margin_mm": (14.0, 20.0),
        "indent_mm": (10.0, 18.0),
        "flat_beam_prob": 0.06,
        "french_beam_prob": 0.20,
        "subdivide_prob": 0.30,
        "stemlet_prob": 0.25,
        "auto_beam_off_prob": 0.12,
        "flag_weights": (0.82, 0.10, 0.05, 0.03),
        "rect_trem_prob": 0.25,
        "slur_dashed_prob": 0.05,
        "key_cancel_false_prob": 0.35,
        "numeric_ts_prob": 0.50,
        "classical_rest_prob": 0.10,
        "church_rest_prob": 0.22,
        "crowded_prob": 0.15,
        "spacing_weights": (0.20, 0.60, 0.20),
        "repeat_bar_weights": (0.60, 0.25, 0.15),
        "span_bar_weights": (0.65, 0.25, 0.10),
    },
    "henle": {
        "page_presets": ("A4", "Folio", "B4", "concert_9x12", "concert_10x13"),
        "staff_size": (19.0, 26.0),
        "staff_thickness": (0.95, 1.25),
        "stem_thickness": (1.15, 1.45),
        "beam_thickness": (0.46, 0.54),
        "barline_thickness": (1.65, 2.05),
        "margin_mm": (15.0, 22.0),
        "indent_mm": (12.0, 20.0),
        "flat_beam_prob": 0.05,
        "french_beam_prob": 0.25,
        "subdivide_prob": 0.35,
        "stemlet_prob": 0.25,
        "auto_beam_off_prob": 0.10,
        "flag_weights": (0.85, 0.08, 0.05, 0.02),
        "rect_trem_prob": 0.22,
        "slur_dashed_prob": 0.06,
        "key_cancel_false_prob": 0.30,
        "numeric_ts_prob": 0.45,
        "classical_rest_prob": 0.12,
        "church_rest_prob": 0.20,
        "crowded_prob": 0.12,
        "spacing_weights": (0.15, 0.60, 0.25),
        "repeat_bar_weights": (0.65, 0.25, 0.10),
        "span_bar_weights": (0.70, 0.20, 0.10),
    },
    "peters": {
        "page_presets": ("A4", "Letter", "B4", "concert_9x12", "concert_10x13"),
        "staff_size": (16.0, 21.0),
        "staff_thickness": (0.90, 1.20),
        "stem_thickness": (1.10, 1.40),
        "beam_thickness": (0.45, 0.53),
        "barline_thickness": (1.60, 2.00),
        "margin_mm": (12.0, 18.0),
        "indent_mm": (8.0, 16.0),
        "flat_beam_prob": 0.08,
        "french_beam_prob": 0.30,
        "subdivide_prob": 0.25,
        "stemlet_prob": 0.20,
        "auto_beam_off_prob": 0.15,
        "flag_weights": (0.76, 0.12, 0.08, 0.04),
        "rect_trem_prob": 0.30,
        "slur_dashed_prob": 0.05,
        "key_cancel_false_prob": 0.35,
        "numeric_ts_prob": 0.50,
        "classical_rest_prob": 0.22,
        "church_rest_prob": 0.30,
        "crowded_prob": 0.28,
        "spacing_weights": (0.30, 0.55, 0.15),
        "repeat_bar_weights": (0.50, 0.35, 0.15),
        "span_bar_weights": (0.60, 0.25, 0.15),
    },
    "dover_19c": {
        "page_presets": ("A4", "Letter", "B4", "oblong_9x6", "Folio"),
        "staff_size": (15.0, 20.5),
        "staff_thickness": (1.05, 1.35),
        "stem_thickness": (1.20, 1.55),
        "beam_thickness": (0.48, 0.56),
        "barline_thickness": (1.75, 2.20),
        "margin_mm": (10.0, 16.0),
        "indent_mm": (8.0, 15.0),
        "flat_beam_prob": 0.08,
        "french_beam_prob": 0.30,
        "subdivide_prob": 0.20,
        "stemlet_prob": 0.15,
        "auto_beam_off_prob": 0.15,
        "flag_weights": (0.74, 0.10, 0.12, 0.04),
        "rect_trem_prob": 0.35,
        "slur_dashed_prob": 0.04,
        "key_cancel_false_prob": 0.40,
        "numeric_ts_prob": 0.45,
        "classical_rest_prob": 0.30,
        "church_rest_prob": 0.35,
        "crowded_prob": 0.32,
        "spacing_weights": (0.35, 0.50, 0.15),
        "repeat_bar_weights": (0.40, 0.40, 0.20),
        "span_bar_weights": (0.55, 0.30, 0.15),
    },
    "modern_jazz_realbook": {
        "page_presets": ("Letter", "A4", "Landscape_Letter", "Landscape_A4", "concert_9x12"),
        "staff_size": (18.0, 24.5),
        "staff_thickness": (1.05, 1.35),
        "stem_thickness": (1.20, 1.55),
        "beam_thickness": (0.48, 0.56),
        "barline_thickness": (1.75, 2.20),
        "margin_mm": (11.0, 18.0),
        "indent_mm": (0.0, 10.0),
        "flat_beam_prob": 0.38,
        "french_beam_prob": 0.08,
        "subdivide_prob": 0.30,
        "stemlet_prob": 0.25,
        "auto_beam_off_prob": 0.10,
        "flag_weights": (0.40, 0.35, 0.12, 0.13),
        "rect_trem_prob": 0.38,
        "slur_dashed_prob": 0.06,
        "key_cancel_false_prob": 0.45,
        "numeric_ts_prob": 0.65,
        "classical_rest_prob": 0.05,
        "church_rest_prob": 0.15,
        "crowded_prob": 0.22,
        "spacing_weights": (0.20, 0.55, 0.25),
        "repeat_bar_weights": (0.35, 0.50, 0.15),
        "span_bar_weights": (0.65, 0.25, 0.10),
    },
    "pocket_miniature": {
        "page_presets": ("A5", "Octavo", "march_card", "pew_6x9", "oblong_9x6"),
        "staff_size": (11.0, 15.5),
        "staff_thickness": (0.85, 1.12),
        "stem_thickness": (1.05, 1.32),
        "beam_thickness": (0.42, 0.50),
        "barline_thickness": (1.50, 1.85),
        "margin_mm": (10.0, 14.0),
        "indent_mm": (4.0, 12.0),
        "flat_beam_prob": 0.10,
        "french_beam_prob": 0.15,
        "subdivide_prob": 0.20,
        "stemlet_prob": 0.18,
        "auto_beam_off_prob": 0.15,
        "flag_weights": (0.74, 0.14, 0.07, 0.05),
        "rect_trem_prob": 0.30,
        "slur_dashed_prob": 0.05,
        "key_cancel_false_prob": 0.30,
        "numeric_ts_prob": 0.50,
        "classical_rest_prob": 0.15,
        "church_rest_prob": 0.30,
        "crowded_prob": 0.35,
        "spacing_weights": (0.38, 0.47, 0.15),
        "repeat_bar_weights": (0.55, 0.30, 0.15),
        "span_bar_weights": (0.60, 0.25, 0.15),
    },
    "choral_octavo": {
        "page_presets": ("Octavo", "Letter", "A4", "pew_6x9", "oblong_9x6"),
        "staff_size": (14.5, 19.5),
        "staff_thickness": (0.90, 1.22),
        "stem_thickness": (1.10, 1.42),
        "beam_thickness": (0.44, 0.52),
        "barline_thickness": (1.55, 1.95),
        "margin_mm": (11.0, 17.0),
        "indent_mm": (6.0, 16.0),
        "flat_beam_prob": 0.09,
        "french_beam_prob": 0.12,
        "subdivide_prob": 0.20,
        "stemlet_prob": 0.15,
        "auto_beam_off_prob": 0.42,
        "flag_weights": (0.73, 0.16, 0.07, 0.04),
        "rect_trem_prob": 0.30,
        "slur_dashed_prob": 0.04,
        "key_cancel_false_prob": 0.30,
        "numeric_ts_prob": 0.45,
        "classical_rest_prob": 0.11,
        "church_rest_prob": 0.23,
        "crowded_prob": 0.25,
        "spacing_weights": (0.22, 0.53, 0.25),
        "repeat_bar_weights": (0.55, 0.30, 0.15),
        "span_bar_weights": (0.35, 0.15, 0.50),
    },
}

_REMOVE_EMPTY_STAVES_RE = re.compile(
    r"\\Remove(?:All)?EmptyStaves\b", flags=re.IGNORECASE
)
_VERSION_LINE_RE = re.compile(r'(\\version\s+"[^"]+"\s*)')
_KEY_DECL_RE = re.compile(
    r"\\key\s+([a-g](?:is|es|s|f)?)\s+\\(major|minor|ionian|dorian|phrygian|lydian|mixolydian|aeolian|locrian)\b",
    flags=re.IGNORECASE,
)

# Pairs of (lilypond_pitch, mode) that have 0 accidentals (key+0)
_ZERO_ACCIDENTAL_KEYS = frozenset(
    (
        ("c", "major"),
        ("c", "ionian"),
        ("a", "minor"),
        ("a", "aeolian"),
        ("d", "dorian"),
        ("e", "phrygian"),
        ("f", "lydian"),
        ("g", "mixolydian"),
        ("b", "locrian"),
    )
)


def ly_modulates_to_key_zero(ly_text: str) -> bool:
    """Return True if ``ly_text`` modulates to a 0-accidental key (``key+0`` / C major / A minor).

    Per VARIANCE.md M3, ``printKeyCancellation = ##f`` is strictly FORBIDDEN when
    modulating to 0 accidentals (because omitting cancellation naturals makes
    the modulation visually indistinguishable).
    """
    matches = _KEY_DECL_RE.findall(ly_text or "")
    if len(matches) < 2:
        return False
    seen_nonzero = False
    for idx, (pitch, mode) in enumerate(matches):
        is_zero = (pitch.lower(), mode.lower()) in _ZERO_ACCIDENTAL_KEYS
        if not is_zero:
            seen_nonzero = True
        elif idx > 0 and seen_nonzero:
            return True
    # Also guard if any non-zero key and any zero key coexist across voices/staves
    has_zero = any((p.lower(), m.lower()) in _ZERO_ACCIDENTAL_KEYS for p, m in matches)
    return bool(seen_nonzero and has_zero)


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
    # G1 Correlated Style Manifold provenance
    manifold_mode: str = "uncoupled"  # "archetype" | "interp" | "uncoupled"
    archetype_id: str = "uncoupled"
    # M1/E2 extended: secondary beam subdivision, rest stemlets, vocal autoBeamOff
    subdivide_beams: bool = False
    stemlet_length: float = 0.0
    auto_beam_off: bool = False
    # G2 Spatial rhythm & SpacingSpanner
    spacing_regime: str = "normal"  # "cramped" | "normal" | "stretched"
    spacing_shortest_space: float = 2.0
    spacing_increment: float = 1.2
    spacing_uniform_stretching: bool = False
    # G3 Crowded skyline padding relaxation
    crowded_skyline: bool = False
    # M2/E3/E7 extended: TieColumn, Glissando.style, DynamicTextSpanner
    tie_column_padding: float = 0.25
    glissando_style: str = "#'line"  # "#'line" | "#'zigzag" | "#'trill" | "#'dashed-line"
    dynamic_spanner_style: str = "#'dashed-line"  # "#'dashed-line" | "#'dotted-line" | "#'line" | "#'none"
    dynamic_spanner_dash_period: float = 3.0
    # M6/E7 extended: OttavaBracket, BreathingSign
    ottava_style: str = "#'dashed-line"  # "#'dashed-line" | "#'dotted-line" | "#'line"
    ottava_edge_height: float = 1.0
    breathing_sign_style: str = "default"  # "default" | "tickmark"
    # M7 extended: PianoPedalBracket, Arpeggio
    pedal_bracket_edge_height: float = 1.0
    pedal_bracket_flare: float = 0.0
    arpeggio_curved: bool = False
    arpeggio_padding: float = 0.50
    # M9 extended: DotColumn, RestCollision
    dot_column_padding: float = 0.20
    rest_collision_min_dist: float = 1.0
    # M3/E5/E6 extended: indent, clefTranspositionStyle, repeatBarType, SpanBar
    indent_mm: float = 12.0
    short_indent_mm: float = 4.0
    clef_transposition_style: str = "#'default"  # "#'default" | "#'parenthesized" | "#'bracketed"
    repeat_bar_style: str = "standard"  # "standard" | "winged" | "double_bar"
    span_bar_style: str = "standard"  # "standard" | "thick" | "broken_vocal"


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
        res = _run_with_hard_timeout([lilypond_bin, "--version"], timeout_sec=10.0)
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


_FONT_DISCOVERY_CACHE: Dict[Tuple[str, bool, int], Tuple[LilyPondFont, ...]] = {}


def discover_lilypond_fonts(
    fonts_dir: Optional[Union[str, Path]] = None,
    include_builtin: bool = True,
    *,
    use_cache: bool = True,
) -> List[LilyPondFont]:
    """Discover commercial-clean LilyPond Feta music fonts.

    Always includes built-in ``emmentaler`` when ``include_builtin=True``, then
    scans ``fonts_dir`` (default ``D:\\tmp\\fonts_10x\\lilypond_fonts`` or
    ``$LILYPOND_FONTS_DIR``) for LilyPond Feta optical-size families with
    verified commercial-clean licenses (SIL-OFL / MIT / Apache / Public Domain).
    """
    root = Path(
        fonts_dir
        if fonts_dir is not None
        else os.environ.get("LILYPOND_FONTS_DIR", str(DEFAULT_LILYPOND_FONTS_DIR))
    )
    root_exists = root.is_dir()
    if root_exists:
        try:
            root_mtime_ns = int(root.stat().st_mtime_ns)
            reg_p = root / "registry.json"
            if reg_p.is_file():
                root_mtime_ns ^= int(reg_p.stat().st_mtime_ns)
        except OSError:
            root_mtime_ns = -1
        try:
            root_key = str(root.resolve())
        except OSError:
            root_key = str(root)
    else:
        root_mtime_ns = -2
        root_key = str(root)

    cache_key = (root_key, bool(include_builtin), root_mtime_ns)
    if use_cache and cache_key in _FONT_DISCOVERY_CACHE:
        return list(_FONT_DISCOVERY_CACHE[cache_key])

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

    if not root_exists:
        logger.info("LilyPond staged font dir not found (%s); using built-in emmentaler only.", root)
        if use_cache:
            _FONT_DISCOVERY_CACHE[cache_key] = tuple(discovered)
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
    if use_cache:
        _FONT_DISCOVERY_CACHE[cache_key] = tuple(discovered)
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


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _jitter_bounds(
    rng: random.Random,
    lo: float,
    hi: float,
    g_lo: float,
    g_hi: float,
    jitter_frac: float = 0.20,
    digits: int = 2,
) -> float:
    base = rng.uniform(lo, hi)
    span = max(1e-6, hi - lo)
    jitter = rng.uniform(-jitter_frac, jitter_frac) * span
    return round(_clamp(base + jitter, g_lo, g_hi), digits)


def _sample_g1_manifold_mode(
    rng: random.Random,
    archetypes: Sequence[str],
    explicit_mode: Optional[str] = None,
    explicit_archetype: Optional[str] = None,
) -> Tuple[str, str, Optional[str], Optional[str], float]:
    """Sample G1 70/20/10 correlated manifold mode (delegates to jit_style_manifold if present)."""
    try:
        import jit_style_manifold as _jsm  # type: ignore

        if hasattr(_jsm, "sample_g1_manifold"):
            return _jsm.sample_g1_manifold(
                rng,
                archetypes=archetypes,
                explicit_mode=explicit_mode,
                explicit_archetype=explicit_archetype,
            )
    except Exception:
        pass

    if explicit_archetype is not None and explicit_archetype in archetypes and explicit_mode is None:
        return ("archetype", explicit_archetype, explicit_archetype, None, 0.0)

    mode = explicit_mode
    if mode not in ("archetype", "interp", "uncoupled"):
        u = rng.random()
        if u < 0.70:
            mode = "archetype"
        elif u < 0.90:
            mode = "interp"
        else:
            mode = "uncoupled"

    if mode == "archetype":
        a = explicit_archetype if explicit_archetype in archetypes else rng.choice(archetypes)
        return ("archetype", a, a, None, 0.0)
    if mode == "interp" and len(archetypes) >= 2:
        a, b = rng.sample(list(archetypes), 2)
        lam = float(rng.betavariate(2.0, 2.0))
        return ("interp", f"{a}+{b}", a, b, lam)
    return ("uncoupled", "uncoupled", None, None, 0.0)


def sample_lilypond_style(
    seed: int,
    fonts: Optional[Sequence[LilyPondFont]] = None,
    dpi: Optional[int] = None,
    manifold_mode: Optional[str] = None,
    archetype: Optional[str] = None,
) -> LilyPondStyle:
    """Deterministically sample a GT-safe LilyPond engraving style from ``seed`` with G1 70/20/10 manifold."""
    rng = random.Random(int(seed))
    font_pool = list(fonts) if fonts else discover_lilypond_fonts()
    chosen_font = rng.choice(font_pool)

    m_mode, arch_id, arch_a, arch_b, lam = _sample_g1_manifold_mode(
        rng,
        LILYPOND_ARCHETYPES,
        explicit_mode=manifold_mode,
        explicit_archetype=archetype,
    )

    spec_a = _LILYPOND_ARCHETYPE_SPECS[arch_a] if arch_a else None
    spec_b = _LILYPOND_ARCHETYPE_SPECS[arch_b] if arch_b else None

    def _pick_spec() -> Optional[Dict[str, Any]]:
        if m_mode == "archetype":
            return spec_a
        if m_mode == "interp" and spec_a and spec_b:
            return spec_b if rng.random() < lam else spec_a
        return None

    def _cont(key: str, g_lo: float, g_hi: float, digits: int = 2) -> float:
        if m_mode == "archetype" and spec_a is not None:
            lo, hi = spec_a[key]
            return _jitter_bounds(rng, lo, hi, g_lo, g_hi, jitter_frac=0.20, digits=digits)
        if m_mode == "interp" and spec_a is not None and spec_b is not None:
            va = rng.uniform(*spec_a[key])
            vb = rng.uniform(*spec_b[key])
            return round(_clamp((1.0 - lam) * va + lam * vb, g_lo, g_hi), digits)
        return round(rng.uniform(g_lo, g_hi), digits)

    def _prob(key: str, default_p: float) -> float:
        if m_mode == "archetype" and spec_a is not None:
            return float(spec_a[key])
        if m_mode == "interp" and spec_a is not None and spec_b is not None:
            return (1.0 - lam) * float(spec_a[key]) + lam * float(spec_b[key])
        return default_p

    def _weights(key: str, default_w: Sequence[float]) -> List[float]:
        if m_mode == "archetype" and spec_a is not None:
            return list(spec_a[key])
        if m_mode == "interp" and spec_a is not None and spec_b is not None:
            return [
                (1.0 - lam) * float(wa) + lam * float(wb)
                for wa, wb in zip(spec_a[key], spec_b[key])
            ]
        return list(default_w)

    picked_spec = _pick_spec()
    if picked_spec is not None:
        preset_name = rng.choice(picked_spec["page_presets"])
        _, paper_name, width_mm, height_mm, is_land, st_lo, st_hi = _PAPER_PRESETS_BY_NAME[preset_name]
    else:
        preset_name, paper_name, width_mm, height_mm, is_land, st_lo, st_hi = rng.choice(
            LILYPOND_PAPER_PRESETS
        )

    dpi_bucket = int(dpi) if dpi is not None else int(rng.choice(VARIANCE_V5_DPI_BUCKETS))
    staff_size = _cont("staff_size", st_lo, st_hi, digits=2)
    staff_size = round(_clamp(staff_size, 11.0, 26.0), 2)

    margin_top_mm = _cont("margin_mm", 10.0, 22.0, digits=1)
    margin_bottom_mm = _cont("margin_mm", 10.0, 22.0, digits=1)
    margin_left_mm = _cont("margin_mm", 10.0, 22.0, digits=1)
    margin_right_mm = _cont("margin_mm", 10.0, 22.0, digits=1)

    crowded_skyline = rng.random() < _prob("crowded_prob", 0.25)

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
        margin_top_mm=margin_top_mm,
        margin_bottom_mm=margin_bottom_mm,
        margin_left_mm=margin_left_mm,
        margin_right_mm=margin_right_mm,
        ragged_right=(rng.random() < 0.25),
        ragged_last=(rng.random() < 0.60),
        ragged_bottom=(rng.random() < 0.45),
        ragged_last_bottom=(rng.random() < 0.70),
        print_page_number=(rng.random() < 0.75),
        staff_thickness=_cont("staff_thickness", 0.85, 1.35, digits=2),
        stem_thickness=_cont("stem_thickness", 1.05, 1.55, digits=2),
        beam_thickness=_cont("beam_thickness", 0.42, 0.56, digits=2),
        barline_thickness=_cont("barline_thickness", 1.5, 2.2, digits=2),
        system_spacing=round(rng.uniform(7.5, 11.5) if crowded_skyline else rng.uniform(10.0, 18.0), 1),
        system_min_distance=round(rng.uniform(4.5, 7.0) if crowded_skyline else rng.uniform(6.0, 11.0), 1),
        system_padding=round(rng.uniform(0.3, 1.2) if crowded_skyline else rng.uniform(1.0, 4.0), 1),
        markup_system_spacing=round(rng.uniform(4.0, 10.0), 1),
        seed=int(seed),
    )
    tuplet_style = sample_tuplet_style(rng)
    church_rests = rng.random() < _prob("church_rest_prob", 0.25)

    # VARIANCE.md v6.3 M1-M10 / E1-E10 / G2 / G3 pure engraving-layer sampling
    beam_damping = (
        100000.0 if rng.random() < _prob("flat_beam_prob", 0.12) else round(rng.uniform(0.6, 2.5), 2)
    )
    beam_french_beaming = rng.random() < _prob("french_beam_prob", 0.20)
    stem_length_fraction = round(rng.uniform(0.85, 1.18), 2)

    flag_choices = ("default", "#modern-straight-flag", "#old-straight-flag", "#flat-flag")
    flag_w = _weights("flag_weights", (0.72, 0.15, 0.08, 0.05))
    flag_stencil = str(rng.choices(flag_choices, weights=flag_w, k=1)[0])

    stem_tremolo_slope = round(rng.uniform(0.15, 0.50), 2)
    stem_tremolo_style = "#'rectangle" if rng.random() < _prob("rect_trem_prob", 0.30) else "default"

    slur_thickness = round(rng.uniform(1.0, 2.2), 2)
    slur_height_limit = round(rng.uniform(1.2, 3.0), 2)
    slur_eccentricity = round(rng.uniform(-0.8, 0.8), 2)
    slur_dashed = rng.random() < _prob("slur_dashed_prob", 0.05)
    tie_thickness = round(rng.uniform(1.0, 2.2), 2)
    tie_height_limit = round(rng.uniform(0.8, 1.8), 2)
    hairpin_height = round(rng.uniform(0.4, 1.0), 2)

    print_key_cancellation = rng.random() >= _prob("key_cancel_false_prob", 0.35)
    numeric_time_signature = rng.random() < _prob("numeric_ts_prob", 0.50)
    rest_style = "#'classical" if rng.random() < _prob("classical_rest_prob", 0.15) else "default"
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

    # Extended M1-M10 / E1-E10 / G2 / G3 overrides
    subdivide_beams = rng.random() < _prob("subdivide_prob", 0.25)
    stemlet_length = round(rng.uniform(0.50, 1.05), 2) if rng.random() < _prob("stemlet_prob", 0.20) else 0.0
    auto_beam_off = rng.random() < _prob("auto_beam_off_prob", 0.18)

    spacing_w = _weights("spacing_weights", (0.25, 0.55, 0.20))
    spacing_regime = str(rng.choices(("cramped", "normal", "stretched"), weights=spacing_w, k=1)[0])
    if spacing_regime == "cramped":
        spacing_shortest_space = round(rng.uniform(1.25, 1.75), 2)
        spacing_increment = round(rng.uniform(0.75, 1.05), 2)
        spacing_uniform_stretching = False
    elif spacing_regime == "stretched":
        spacing_shortest_space = round(rng.uniform(2.35, 3.20), 2)
        spacing_increment = round(rng.uniform(1.40, 2.00), 2)
        spacing_uniform_stretching = rng.random() < 0.60
    else:
        spacing_shortest_space = round(rng.uniform(1.80, 2.30), 2)
        spacing_increment = round(rng.uniform(1.05, 1.40), 2)
        spacing_uniform_stretching = False

    tie_column_padding = round(rng.uniform(0.10, 0.45), 2)
    glissando_style = str(
        rng.choices(("#'line", "#'zigzag", "#'trill", "#'dashed-line"), weights=(0.45, 0.35, 0.12, 0.08), k=1)[0]
    )
    dynamic_spanner_style = str(
        rng.choices(("#'dashed-line", "#'dotted-line", "#'line", "#'none"), weights=(0.55, 0.15, 0.15, 0.15), k=1)[0]
    )
    dynamic_spanner_dash_period = round(rng.uniform(1.6, 4.2), 2)
    ottava_style = str(
        rng.choices(("#'dashed-line", "#'dotted-line", "#'line"), weights=(0.65, 0.15, 0.20), k=1)[0]
    )
    ottava_edge_height = round(rng.uniform(0.0, 1.6), 2)
    breathing_sign_style = str(
        rng.choices(("default", "tickmark"), weights=(0.75, 0.25), k=1)[0]
    )
    pedal_bracket_edge_height = round(rng.uniform(0.5, 1.5), 2)
    pedal_bracket_flare = round(rng.uniform(0.0, 0.55), 2)
    arpeggio_curved = rng.random() < 0.15
    arpeggio_padding = round(rng.uniform(0.30, 0.80), 2)
    dot_column_padding = round(rng.uniform(0.10, 0.45), 2)
    rest_collision_min_dist = round(rng.uniform(0.60, 1.40), 2)
    indent_mm = _cont("indent_mm", 0.0, 24.0, digits=1)
    short_indent_mm = round(rng.uniform(0.0, min(12.0, indent_mm + 2.0)), 1)
    clef_transposition_style = str(
        rng.choices(("#'default", "#'parenthesized", "#'bracketed"), weights=(0.60, 0.25, 0.15), k=1)[0]
    )
    repeat_bar_style = str(
        rng.choices(
            ("standard", "winged", "double_bar"),
            weights=_weights("repeat_bar_weights", (0.55, 0.30, 0.15)),
            k=1,
        )[0]
    )
    span_bar_style = str(
        rng.choices(
            ("standard", "thick", "broken_vocal"),
            weights=_weights("span_bar_weights", (0.60, 0.20, 0.20)),
            k=1,
        )[0]
    )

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
        manifold_mode=m_mode,
        archetype_id=arch_id,
        subdivide_beams=subdivide_beams,
        stemlet_length=stemlet_length,
        auto_beam_off=auto_beam_off,
        spacing_regime=spacing_regime,
        spacing_shortest_space=spacing_shortest_space,
        spacing_increment=spacing_increment,
        spacing_uniform_stretching=spacing_uniform_stretching,
        crowded_skyline=crowded_skyline,
        tie_column_padding=tie_column_padding,
        glissando_style=glissando_style,
        dynamic_spanner_style=dynamic_spanner_style,
        dynamic_spanner_dash_period=dynamic_spanner_dash_period,
        ottava_style=ottava_style,
        ottava_edge_height=ottava_edge_height,
        breathing_sign_style=breathing_sign_style,
        pedal_bracket_edge_height=pedal_bracket_edge_height,
        pedal_bracket_flare=pedal_bracket_flare,
        arpeggio_curved=arpeggio_curved,
        arpeggio_padding=arpeggio_padding,
        dot_column_padding=dot_column_padding,
        rest_collision_min_dist=rest_collision_min_dist,
        indent_mm=indent_mm,
        short_indent_mm=short_indent_mm,
        clef_transposition_style=clef_transposition_style,
        repeat_bar_style=repeat_bar_style,
        span_bar_style=span_bar_style,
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
    gliss_clean = style.glissando_style.lstrip("#'")
    dyn_span_clean = style.dynamic_spanner_style.lstrip("#'")
    ottava_clean = style.ottava_style.lstrip("#'")
    clef_trans_clean = style.clef_transposition_style.lstrip("#'")

    return {
        "schema": "micro_v6",
        "renderer": "jit_lilypond",
        "svg_perturbed": False,
        "hide_empty_staves": False,
        "gt_invariance_ok": True,
        "manifold_mode": str(style.manifold_mode),
        "archetype_id": str(style.archetype_id),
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
        "m1_subdivide_beams": bool(style.subdivide_beams),
        "m1_stemlet": bool(style.stemlet_length > 0.0),
        "m1_vocal_auto_beam_off": bool(style.auto_beam_off),
        "m1_flag_style": flag_clean,
        "m1_tremolo_2n": "default",
        "m1_tremolo_1n": "rectangle" if style.stem_tremolo_style == "#'rectangle" else "slanted",
        # M2: Slurs, Ties, Gliss & Hairpins
        "m2_slur_curve": m2_slur_curve,
        "m2_slur_line": "dashed" if style.slur_dashed else "solid",
        "m2_gliss_style": gliss_clean,
        "m2_hairpin_aperture": m2_hairpin_aperture,
        # M3: Clefs, Keys, Meters & Barlines
        "m3_clef_allograph": clef_trans_clean,
        "m3_key_cancel": bool(style.print_key_cancellation),
        "m3_meter_style": "numeric" if style.numeric_time_signature else "symbol",
        "m3_barline_style": f"{style.repeat_bar_style}_{style.span_bar_style}",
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
        "m6_dyn_style": dyn_span_clean,
        "m6_staccato": f"shift_{style.script_toward_stem_shift:.1f}_{avoid_clean}",
        "m6_trill_style": "default",
        "m6_ottava_style": ottava_clean,
        "m6_fermata_style": "default",
        "m6_breath_style": str(style.breathing_sign_style),
        # M7: Graces, Cues, Ossias, Arps & Pedals
        "m7_grace_scale": "default",
        "m7_cue_scale": "default",
        "m7_has_ossia": False,
        "m7_arp_style": "curved_slur" if style.arpeggio_curved else "wavy",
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
        # G2 / G3 Meta-generalization flags
        "g2_spacing_regime": str(style.spacing_regime),
        "g3_crowded_skyline": bool(style.crowded_skyline),
        # Continuous numeric telemetry for stream knob-entropy audit (G10)
        "staff_size_pt": round(float(style.staff_size), 2),
        "beam_damping": float(style.beam_damping),
        "stem_length_fraction": round(float(style.stem_length_fraction), 2),
        "stemlet_length": round(float(style.stemlet_length), 2),
        "slur_thickness": round(float(style.slur_thickness), 2),
        "slur_height_limit": round(float(style.slur_height_limit), 2),
        "slur_eccentricity": round(float(style.slur_eccentricity), 2),
        "tie_thickness": round(float(style.tie_thickness), 2),
        "tie_height_limit": round(float(style.tie_height_limit), 2),
        "tie_column_padding": round(float(style.tie_column_padding), 2),
        "hairpin_height": round(float(style.hairpin_height), 2),
        "ledger_length_fraction": round(float(style.ledger_length_fraction), 2),
        "volta_bracket_thickness": round(float(style.volta_bracket_thickness), 2),
        "volta_bracket_edge_height": round(float(style.volta_bracket_edge_height), 2),
        "stem_tremolo_slope": round(float(style.stem_tremolo_slope), 2),
        "script_avoid_slur": avoid_clean,
        "script_toward_stem_shift": round(float(style.script_toward_stem_shift), 1),
        "spacing_shortest_space": round(float(style.spacing_shortest_space), 2),
        "spacing_increment": round(float(style.spacing_increment), 2),
        "indent_mm": round(float(style.indent_mm), 1),
        "short_indent_mm": round(float(style.short_indent_mm), 1),
        "dot_column_padding": round(float(style.dot_column_padding), 2),
        "rest_collision_min_dist": round(float(style.rest_collision_min_dist), 2),
    }


def _ly_bool(v: bool) -> str:
    return "##t" if v else "##f"


def _escape_ly_string(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def inject_lilypond_style(
    ly_text: str,
    style: LilyPondStyle,
    *,
    system_breaks_out: Optional[Union[str, Path]] = None,
) -> str:
    """Inject GT-safe ``\\paper`` / ``\\layout`` / ``\\header`` randomization into a ``.ly`` file.

    Guarantees:
      - ``tagline = ##f`` is always set (overrides any musicxml2ly ``\\header``).
      - ``RemoveEmptyStaves`` / ``RemoveAllEmptyStaves`` are NEVER emitted and any
        pre-existing occurrences are stripped so staves cannot be dropped.
      - ``printKeyCancellation = ##f`` is NEVER emitted when modulating to ``key+0``.
      - ``\\pointAndClickOff`` is ensured.
    """
    # Strictly strip any RemoveEmptyStaves / RemoveAllEmptyStaves from source .ly
    sanitized = _REMOVE_EMPTY_STAVES_RE.sub("", ly_text)

    # Operational key+0 guard: NEVER suppress key cancellation when modulating to 0 accidentals
    effective_key_cancel = (
        True if ly_modulates_to_key_zero(sanitized) else bool(style.print_key_cancellation)
    )

    paper_alist_decl = ""
    if style.paper_size not in _LILYPOND_BUILTIN_PAPER_SIZES:
        p_esc = _escape_ly_string(style.paper_size)
        paper_alist_decl = (
            f"#(set! paper-alist (cons '(\"{p_esc}\" . "
            f"(cons (* {style.width_mm:.1f} mm) (* {style.height_mm:.1f} mm))) paper-alist))\n"
        )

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

    # Score context (M3/M4/M10/G2: rehearsal marks, bar numbers, volta brackets, repeatBarType, SpacingSpanner)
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
        # G2 Spatial rhythm & SpacingSpanner
        "    \\override SpacingSpanner.common-shortest-duration = #(ly:make-moment 1/16)",
        f"    \\override SpacingSpanner.shortest-duration-space = #{style.spacing_shortest_space:.2f}",
        f"    \\override SpacingSpanner.spacing-increment = #{style.spacing_increment:.2f}",
        f"    \\override SpacingSpanner.uniform-stretching = {_ly_bool(style.spacing_uniform_stretching)}",
    ]
    if style.bar_number_visibility in ("every_1", "every_5", "every_10"):
        score_lines.append("    \\override BarNumber.break-visibility = #end-of-line-invisible")
    # M3/E6 repeatBarType
    if style.repeat_bar_style == "winged":
        score_lines.extend(
            [
                '    startRepeatBarType = "[|:"',
                '    endRepeatBarType = ":|]"',
                '    doubleRepeatBarType = ":|][|:"',
            ]
        )
    elif style.repeat_bar_style == "double_bar":
        score_lines.extend(
            [
                '    startRepeatBarType = ".|:"',
                '    endRepeatBarType = ":|."',
                '    doubleRepeatBarType = ":|.|:"',
            ]
        )
    else:
        score_lines.extend(
            [
                '    startRepeatBarType = ".|:"',
                '    endRepeatBarType = ":|."',
                '    doubleRepeatBarType = ":..:"',
            ]
        )
    sys_hook_decl = ""
    if system_breaks_out is not None:
        sb_path_esc = _escape_ly_string(Path(system_breaks_out).as_posix())
        sys_hook_decl = (
            "#(define uniomr-cmd-cols (make-hash-table 64))\n"
            "#(define (uniomr-track-engraver ctx)\n"
            "  (make-engraver\n"
            "    ((stop-translation-timestep engraver)\n"
            "      (let* ((col (ly:context-property ctx 'currentCommandColumn))\n"
            "             (bar (ly:context-property ctx 'internalBarNumber))\n"
            "             (mp  (ly:context-property ctx 'measurePosition)))\n"
            "        (when (and (ly:grob? col) (integer? bar) (not (hashq-ref uniomr-cmd-cols col #f)))\n"
            "          (let ((eff-bar (if (and (ly:moment? mp) (< (ly:moment-main mp) 0)) (- bar 1) bar)))\n"
            "            (hashq-set! uniomr-cmd-cols col eff-bar)))))\n"
            "    ((finalize engraver)\n"
            "      (let* ((col (ly:context-property ctx 'currentCommandColumn))\n"
            "             (bar (ly:context-property ctx 'internalBarNumber)))\n"
            "        (when (and (ly:grob? col) (integer? bar) (not (hashq-ref uniomr-cmd-cols col #f)))\n"
            "          (hashq-set! uniomr-cmd-cols col bar))))))\n"
            "#(define (uniomr-sys-callback sys)\n"
            "  (let* ((cols (ly:grob-array->list (ly:grob-object sys 'columns)))\n"
            "         (bars '()))\n"
            "    (for-each\n"
            "      (lambda (c)\n"
            "        (let* ((orig (ly:grob-original c))\n"
            "               (hit (or (hashq-ref uniomr-cmd-cols c #f)\n"
            "                        (and (ly:grob? orig) (hashq-ref uniomr-cmd-cols orig #f)))))\n"
            "          (when hit (set! bars (cons hit bars)))))\n"
            "      cols)\n"
            "    (when (pair? bars)\n"
            "      (let* ((m-start (apply min bars))\n"
            "             (m-end (- (apply max bars) 1))\n"
            f'             (port (open-file "{sb_path_esc}" "a")))\n'
            "        (when (<= m-start m-end)\n"
            '          (display (format #f "~a ~a~%" m-start m-end) port))\n'
            "        (close-port port)))))\n"
        )
        score_lines.extend(
            [
                "    \\consists #uniomr-track-engraver",
                "    \\override System.after-line-breaking =",
                "      #(grob-transformer 'after-line-breaking",
                "        (lambda (grob orig)",
                "          (uniomr-sys-callback grob)",
                "          orig))",
            ]
        )
    score_context_body = "\n".join(score_lines)

    # StaffGroup context (M3/E6: SpanBar)
    if style.span_bar_style == "broken_vocal":
        staffgroup_lines = ["    \\override SpanBar.break-visibility = #all-invisible"]
    elif style.span_bar_style == "thick":
        staffgroup_lines = [f"    \\override SpanBar.hair-thickness = #{style.barline_thickness * 1.15:.2f}"]
    else:
        staffgroup_lines = [f"    \\override SpanBar.hair-thickness = #{style.barline_thickness:.2f}"]
    staffgroup_context_body = "\n".join(staffgroup_lines)

    # Staff context (M3/M5/M7/M9/G3: key cancellation, numeric time sig, clefTranspositionStyle, extraNatural, pedal, ledgers, unison merge, skyline)
    staff_lines: List[str] = [
        f"    printKeyCancellation = {_ly_bool(effective_key_cancel)}",
        f"    clefTranspositionStyle = {style.clef_transposition_style}",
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
    if style.crowded_skyline:
        staff_lines.append("    \\override VerticalAxisGroup.staff-staff-spacing.padding = #0.45")
    staff_context_body = "\n".join(staff_lines)

    # Voice context (M0/M1/M2/M4/M5/M6/M7/M9/G3: tuplets, beams, stems, flags, tremolos, slurs, ties, gliss, hairpins, ottava, breath, pedal, arp, dots, rests, scripts)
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
            f"    subdivideBeams = {_ly_bool(style.subdivide_beams)}",
            f"    \\override Beam.damping = {beam_damp_str}",
            f"    \\override Beam.french-beaming = {_ly_bool(style.beam_french_beaming)}",
            f"    \\override Stem.length-fraction = #{style.stem_length_fraction:.2f}",
            f"    \\override StemTremolo.slope = #{style.stem_tremolo_slope:.2f}",
        ]
    )
    if style.stemlet_length > 0.0:
        voice_lines.append(f"    \\override Stem.stemlet-length = #{style.stemlet_length:.2f}")
    if style.auto_beam_off:
        voice_lines.append("    autoBeaming = ##f")
    if style.flag_stencil in ("#modern-straight-flag", "#old-straight-flag", "#flat-flag"):
        voice_lines.append(f"    \\override Flag.stencil = {style.flag_stencil}")
    if style.stem_tremolo_style == "#'rectangle":
        voice_lines.append("    \\override StemTremolo.style = #'rectangle")
    # M2 / E3 / E7
    voice_lines.extend(
        [
            f"    \\override Slur.thickness = #{style.slur_thickness:.2f}",
            f"    \\override Slur.height-limit = #{style.slur_height_limit:.2f}",
            f"    \\override Slur.eccentricity = #{style.slur_eccentricity:.2f}",
            f"    \\override Tie.thickness = #{style.tie_thickness:.2f}",
            f"    \\override Tie.height-limit = #{style.tie_height_limit:.2f}",
            f"    \\override TieColumn.padding = #{style.tie_column_padding:.2f}",
            f"    \\override Glissando.style = {style.glissando_style}",
            f"    \\override Hairpin.height = #{style.hairpin_height:.2f}",
            f"    \\override DynamicTextSpanner.style = {style.dynamic_spanner_style}",
            f"    \\override DynamicTextSpanner.dash-period = #{style.dynamic_spanner_dash_period:.2f}",
            # M6 / E7: OttavaBracket
            f"    \\override OttavaBracket.style = {style.ottava_style}",
            f"    \\override OttavaBracket.edge-height = #'(0 . {style.ottava_edge_height:.2f})",
            # M7: PianoPedalBracket & Arpeggio
            f"    \\override PianoPedalBracket.edge-height = #'(0.0 . {style.pedal_bracket_edge_height:.2f})",
            f"    \\override PianoPedalBracket.bracket-flare = #'({style.pedal_bracket_flare:.2f} . {style.pedal_bracket_flare:.2f})",
            f"    \\override Arpeggio.padding = #{style.arpeggio_padding:.2f}",
            # M9: DotColumn & RestCollision
            f"    \\override DotColumn.padding = #{style.dot_column_padding:.2f}",
            f"    \\override RestCollision.minimum-distance = #{style.rest_collision_min_dist:.2f}",
        ]
    )
    if style.arpeggio_curved:
        voice_lines.append("    \\override Arpeggio.stencil = #ly:arpeggio::brew-chord-slur")
    if style.breathing_sign_style == "tickmark":
        voice_lines.append(
            '    \\override BreathingSign.text = \\markup { \\musicglyph "scripts.tickmark" }'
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
    if style.crowded_skyline:
        voice_lines.extend(
            [
                "    \\override Script.padding = #0.15",
                "    \\override DynamicLineSpanner.padding = #0.25",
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
        f"{sys_hook_decl}"
        f"#(set-global-staff-size {style.staff_size:.2f})\n"
        f"{paper_alist_decl}"
        f"\\paper {{\n"
        f"  {paper_size_expr}\n"
        f"  indent = {style.indent_mm:.1f}\\mm\n"
        f"  short-indent = {style.short_indent_mm:.1f}\\mm\n"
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
        f"    \\StaffGroup\n"
        f"{staffgroup_context_body}\n"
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


def _collect_lilypond_pngs(out_dir: Path, prefix_name: str) -> List[Path]:
    """Collect single-page (<prefix>.png) or multi-page (<prefix>-page1.png / <prefix>-1.png) PNGs in page order."""
    single = out_dir / f"{prefix_name}.png"
    if single.is_file():
        return [single]

    numbered: List[Tuple[int, Path]] = []
    pat = re.compile(rf"^{re.escape(prefix_name)}-(?:page)?(\d+)\.png$")
    for p in out_dir.iterdir():
        if not p.is_file():
            continue
        m = pat.match(p.name)
        if m:
            numbered.append((int(m.group(1)), p))
    numbered.sort(key=lambda kv: kv[0])
    return [p for _, p in numbered]


def _finalize_cairo_png(src_png: Path, width_px: int, out_png: Path) -> Tuple[int, int]:
    """Composite Cairo PNG onto a white RGB background, normalize width if needed, and save atomically."""
    with Image.open(src_png) as im:
        if im.mode == "RGBA":
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[3])
        elif im.mode == "LA":
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
        else:
            bg = im.convert("RGB")

    w, h = bg.size
    target_w = max(1024, min(2480, int(width_px)))
    if w > 2480 or w < 1024 or abs(w - target_w) > max(48, int(round(0.10 * target_w))):
        new_h = max(1, int(round(h * (target_w / max(1, w)))))
        bg = bg.resize((target_w, new_h), Image.Resampling.LANCZOS)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_png.with_suffix(".tmp.png")
    bg.save(tmp_p, format="PNG", compress_level=1)
    os.replace(tmp_p, out_png)
    return bg.size


def _xml_local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def inspect_musicxml_structure(xml_path: Union[str, Path]) -> Tuple[int, int]:
    """Return ``(total_measures, total_staves)`` for a MusicXML partwise file, or ``(0, 0)`` on error."""
    try:
        root = ET.parse(str(xml_path)).getroot()
    except Exception:
        return 0, 0
    parts = [el for el in root if _xml_local_tag(el.tag) == "part"]
    if not parts:
        parts = [
            el
            for el in root.iter()
            if _xml_local_tag(el.tag) == "part" and _xml_local_tag(el.tag) != "score-part"
        ]
    if not parts:
        return 0, 0

    max_measures = 0
    total_staves = 0
    for part in parts:
        measures = [ch for ch in part if _xml_local_tag(ch.tag) == "measure"]
        if len(measures) > max_measures:
            max_measures = len(measures)
        part_staves = 1
        for m in measures[:8]:
            for attr in m:
                if _xml_local_tag(attr.tag) != "attributes":
                    continue
                for sub in attr:
                    if _xml_local_tag(sub.tag) == "staves" and sub.text:
                        try:
                            part_staves = max(part_staves, int(sub.text.strip()))
                        except ValueError:
                            pass
        total_staves += part_staves
    return max_measures, max(1, total_staves)


def choose_lilypond_measure_window(
    total_measures: int,
    total_staves: int,
    seed: int,
    *,
    staff_size: float = 20.0,
    height_mm: float = 297.0,
) -> Tuple[int, int]:
    """Choose a 1-indexed inclusive ``(start_m, end_m)`` window sized to fit cleanly on 1 LilyPond page."""
    total_m = max(1, int(total_measures))
    staves = max(1, int(total_staves))
    if staves == 1:
        base_cap = 26.0
    elif staves == 2:
        base_cap = 16.0
    elif staves == 3:
        base_cap = 12.0
    elif staves == 4:
        base_cap = 10.0
    elif staves <= 6:
        base_cap = 8.0
    else:
        base_cap = 6.0

    height_scale = _clamp(float(height_mm) / 297.0, 0.55, 1.30)
    size_scale = _clamp(20.0 / max(10.0, float(staff_size)), 0.65, 1.30)
    window_m = max(4, min(32, int(round(base_cap * height_scale * size_scale))))

    if total_m <= window_m:
        return 1, total_m

    rng = random.Random(int(seed) ^ 0x51A7E1)
    # 50% opening page (preserves title/header/indent), 50% random interior/late page
    if rng.random() < 0.50:
        return 1, window_m
    max_start = max(1, total_m - window_m + 1)
    start_m = rng.randint(1, max_start)
    return start_m, min(total_m, start_m + window_m - 1)


def slice_musicxml_measures(
    xml_path: Union[str, Path],
    start_m: int,
    end_m: int,
    out_xml: Union[str, Path],
) -> Optional[Path]:
    """Slice a partwise MusicXML file to 1-indexed inclusive measures ``[start_m, end_m]``.

    Carries forward active ``<attributes>`` (divisions, key, time, staves, clefs, transpose)
    from measures ``1..start_m-1`` into the first sliced measure so mid-score windows are
    self-contained and 100% GT-paired between ``musicxml2ly`` and ``assembly-serialize``.
    """
    import copy

    s_idx = max(1, int(start_m))
    e_idx = max(s_idx, int(end_m))
    try:
        tree = ET.parse(str(xml_path))
        root = tree.getroot()
    except Exception:
        return None
    if _xml_local_tag(root.tag) != "score-partwise":
        return None

    # Strip <credit> title headers on mid-score slices so they don't eat half the page
    if s_idx > 1:
        for ch in list(root):
            if _xml_local_tag(ch.tag) == "credit":
                root.remove(ch)

    ns_prefix = ""
    if "}" in root.tag:
        ns_prefix = root.tag.rsplit("}", 1)[0] + "}"

    parts = [el for el in root if _xml_local_tag(el.tag) == "part"]
    if not parts:
        return None

    for part in parts:
        measures = [ch for ch in part if _xml_local_tag(ch.tag) == "measure"]
        if len(measures) < s_idx:
            return None
        actual_end = min(len(measures), e_idx)

        # Accumulate active <attributes> from preceding measures when s_idx > 1
        active_divisions: Optional[ET.Element] = None
        active_keys: Dict[str, ET.Element] = {}
        active_times: Dict[str, ET.Element] = {}
        active_staves: Optional[ET.Element] = None
        active_clefs: Dict[str, ET.Element] = {}
        active_staff_details: Dict[str, ET.Element] = {}
        active_transposes: Dict[str, ET.Element] = {}

        if s_idx > 1:
            for prev_m in measures[: s_idx - 1]:
                for child in prev_m:
                    if _xml_local_tag(child.tag) != "attributes":
                        continue
                    for sub in child:
                        st = _xml_local_tag(sub.tag)
                        if st == "divisions":
                            active_divisions = copy.deepcopy(sub)
                        elif st == "key":
                            k_num = str(sub.attrib.get("number", ""))
                            active_keys[k_num] = copy.deepcopy(sub)
                        elif st == "time":
                            t_num = str(sub.attrib.get("number", ""))
                            active_times[t_num] = copy.deepcopy(sub)
                        elif st == "staves":
                            active_staves = copy.deepcopy(sub)
                        elif st == "clef":
                            c_num = str(sub.attrib.get("number", "1"))
                            active_clefs[c_num] = copy.deepcopy(sub)
                        elif st == "staff-details":
                            sd_num = str(sub.attrib.get("number", "1"))
                            active_staff_details[sd_num] = copy.deepcopy(sub)
                        elif st == "transpose":
                            tr_num = str(sub.attrib.get("number", ""))
                            active_transposes[tr_num] = copy.deepcopy(sub)

        kept = measures[s_idx - 1 : actual_end]
        if not kept:
            return None

        # Remove all old measures from <part> and re-append only the sliced window
        for m in measures:
            part.remove(m)

        # Inject inherited attributes into the first kept measure if missing
        if s_idx > 1:
            first_m = kept[0]
            # Only reuse an <attributes> element if it precedes ALL <note>, <backup>, and <forward> elements
            first_attr: Optional[ET.Element] = None
            for child in first_m:
                ctag = _xml_local_tag(child.tag)
                if ctag in ("note", "backup", "forward"):
                    break
                if ctag == "attributes":
                    first_attr = child
                    break
            if first_attr is None:
                first_attr = ET.Element(f"{ns_prefix}attributes")
                first_m.insert(0, first_attr)

            present_tags = {_xml_local_tag(c.tag) for c in first_attr}
            present_keys = {
                str(c.attrib.get("number", ""))
                for c in first_attr
                if _xml_local_tag(c.tag) == "key"
            }
            present_times = {
                str(c.attrib.get("number", ""))
                for c in first_attr
                if _xml_local_tag(c.tag) == "time"
            }
            present_clefs = {
                str(c.attrib.get("number", "1"))
                for c in first_attr
                if _xml_local_tag(c.tag) == "clef"
            }
            present_staff_details = {
                str(c.attrib.get("number", "1"))
                for c in first_attr
                if _xml_local_tag(c.tag) == "staff-details"
            }
            present_transposes = {
                str(c.attrib.get("number", ""))
                for c in first_attr
                if _xml_local_tag(c.tag) == "transpose"
            }

            def _num_sort_key(k: str) -> Tuple[int, Any]:
                return (0, int(k)) if k.isdigit() else (1, k)

            to_insert: List[ET.Element] = []
            if active_divisions is not None and "divisions" not in present_tags:
                to_insert.append(copy.deepcopy(active_divisions))
            for k_num in sorted(active_keys.keys(), key=_num_sort_key):
                if k_num not in present_keys:
                    to_insert.append(copy.deepcopy(active_keys[k_num]))
            for t_num in sorted(active_times.keys(), key=_num_sort_key):
                if t_num not in present_times:
                    to_insert.append(copy.deepcopy(active_times[t_num]))
            if active_staves is not None and "staves" not in present_tags:
                to_insert.append(copy.deepcopy(active_staves))
            for c_num in sorted(active_clefs.keys(), key=_num_sort_key):
                if c_num not in present_clefs:
                    to_insert.append(copy.deepcopy(active_clefs[c_num]))
            for sd_num in sorted(active_staff_details.keys(), key=_num_sort_key):
                if sd_num not in present_staff_details:
                    to_insert.append(copy.deepcopy(active_staff_details[sd_num]))
            for tr_num in sorted(active_transposes.keys(), key=_num_sort_key):
                if tr_num not in present_transposes:
                    to_insert.append(copy.deepcopy(active_transposes[tr_num]))

            for el_ins in to_insert:
                first_attr.append(el_ins)

            # Enforce MusicXML DTD child order inside <attributes>
            _attr_dtd_order = {
                "footnote": 0,
                "level": 1,
                "divisions": 2,
                "key": 3,
                "time": 4,
                "staves": 5,
                "part-symbol": 6,
                "instruments": 7,
                "clef": 8,
                "staff-details": 9,
                "transpose": 10,
                "for-part": 11,
                "directive": 12,
                "measure-style": 13,
            }
            ordered_children = sorted(
                list(first_attr),
                key=lambda el: _attr_dtd_order.get(_xml_local_tag(el.tag), 99),
            )
            first_attr[:] = ordered_children

        # Strip forced new-page attributes inside the sliced window
        for m_el in kept:
            for ch in m_el:
                if _xml_local_tag(ch.tag) == "print" and "new-page" in ch.attrib:
                    ch.attrib.pop("new-page", None)
            part.append(m_el)

    out_p = Path(out_xml)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    try:
        tree.write(str(out_p), encoding="utf-8", xml_declaration=True)
        return out_p
    except Exception:
        return None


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


def build_musicxml2ly_cmd(
    tools: LilyPondTools,
    out_ly: Union[str, Path],
    xml_path: Union[str, Path],
) -> List[str]:
    """Build the ``musicxml2ly`` command with mandatory ``--no-page-layout`` guard."""
    return [
        *tools.musicxml2ly_cmd,
        "--no-page-layout",
        "--nd",
        "--nrp",
        "--loglevel=ERROR",
        "-o",
        str(out_ly),
        str(xml_path),
    ]


def _parse_lilypond_system_breaks(sidecar_path: Path) -> List[Tuple[int, int]]:
    """Parse per-system ``m_start m_end`` lines emitted by the LilyPond Scheme hook."""
    if not sidecar_path.is_file():
        return []
    spans: List[Tuple[int, int]] = []
    try:
        for ln in sidecar_path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = ln.strip().split()
            if len(parts) != 2:
                continue
            sm, em = int(parts[0]), int(parts[1])
            if sm <= em:
                spans.append((sm, em))
    except Exception:
        return []
    return spans


def _unlink_page_paths(paths: Sequence[Union[str, Path]]) -> None:
    for p in paths:
        try:
            Path(p).unlink()
        except OSError:
            pass


def render_musicxml_lilypond(
    musicxml_path_or_str: Union[str, Path],
    seed: int,
    out_dir: Union[str, Path],
    *,
    stem: Optional[str] = None,
    dpi: Optional[int] = None,
    max_pages: int = 24,
    musicxml2ly_timeout_sec: float = 20.0,
    lilypond_timeout_sec: float = 40.0,
    tools: Optional[LilyPondTools] = None,
    fonts: Optional[Sequence[LilyPondFont]] = None,
    fonts_dir: Optional[Union[str, Path]] = None,
    style_override: Optional[LilyPondStyle] = None,
    raise_on_timeout: bool = False,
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

        # 2. Convert MusicXML -> .ly via musicxml2ly (always passes --no-page-layout)
        raw_ly = tmp_dir / "converted.ly"
        m2l_cmd = build_musicxml2ly_cmd(resolved_tools, raw_ly, xml_path)
        t_m2l0 = time.perf_counter()
        try:
            m2l_res = _run_with_hard_timeout(
                m2l_cmd, timeout_sec=musicxml2ly_timeout_sec, cwd=tmp_dir
            )
        except subprocess.TimeoutExpired:
            logger.warning("musicxml2ly timed out after %.1fs (seed=%s)", musicxml2ly_timeout_sec, seed)
            if raise_on_timeout:
                raise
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
        effective_style = (
            replace(style, print_key_cancellation=True)
            if (not style.print_key_cancellation and ly_modulates_to_key_zero(raw_ly_text))
            else style
        )
        system_breaks_sidecar = tmp_dir / "system_breaks.txt"
        styled_ly_text = inject_lilypond_style(
            raw_ly_text,
            effective_style,
            system_breaks_out=system_breaks_sidecar,
        )
        styled_ly = tmp_dir / "styled.ly"
        styled_ly.write_text(styled_ly_text, encoding="utf-8")

        # 3. Render .ly -> PNG page(s) via LilyPond Cairo backend (avoids LilyPond 2.24.4
        #    -dbackend=svg Guile crash "cannot find SVG font #f" on OpenLilyPondFonts and is
        #    5-10x faster than SVG + resvg_py), with automatic fallback to SVG if Cairo is absent.
        page_prefix = tmp_dir / "page"
        res_dpi = max(72, min(300, int(round(width_px * 25.4 / max(1.0, float(style.width_mm))))))
        ly_cmd: List[str] = [resolved_tools.lilypond_bin]
        if style.font_dir:
            ly_cmd.extend(["-I", style.font_dir])
        ly_cmd.extend(
            [
                "-dbackend=cairo",
                "--png",
                f"-dresolution={res_dpi}",
                "-dno-point-and-click",
                "--loglevel=ERROR",
                "-o",
                str(page_prefix),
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
            if raise_on_timeout:
                raise
            return None
        ly_ms = (time.perf_counter() - t_ly0) * 1000.0

        pngs = _collect_lilypond_pngs(tmp_dir, "page")
        use_svg_fallback = False
        svgs: List[Path] = []
        if (ly_res.returncode != 0 or not pngs) and "cairo" in (ly_res.stderr or "").lower():
            # Fallback for older LilyPond builds without Cairo backend
            use_svg_fallback = True
            if system_breaks_sidecar.exists():
                try:
                    system_breaks_sidecar.unlink()
                except OSError:
                    pass
            svg_cmd: List[str] = [resolved_tools.lilypond_bin]
            if style.font_dir:
                svg_cmd.extend(["-I", style.font_dir])
            svg_cmd.extend(
                [
                    "-dbackend=svg",
                    "-dno-point-and-click",
                    "--loglevel=ERROR",
                    "-o",
                    str(page_prefix),
                    str(styled_ly),
                ]
            )
            t_ly0 = time.perf_counter()
            try:
                ly_res = _run_with_hard_timeout(
                    svg_cmd, timeout_sec=lilypond_timeout_sec, cwd=tmp_dir
                )
            except subprocess.TimeoutExpired:
                logger.warning("lilypond svg fallback timed out after %.1fs (seed=%s)", lilypond_timeout_sec, seed)
                if raise_on_timeout:
                    raise
                return None
            ly_ms = (time.perf_counter() - t_ly0) * 1000.0
            svgs = _collect_lilypond_svgs(tmp_dir, "page")

        if use_svg_fallback:
            if ly_res.returncode != 0 or not svgs or len(svgs) > int(max_pages):
                logger.debug(
                    "lilypond svg failed (rc=%s, n_svgs=%d): %s",
                    ly_res.returncode,
                    len(svgs),
                    (ly_res.stderr or "")[:400],
                )
                return None
            # 4b. Rasterize SVG page(s) -> white-background RGB PNG via resvg_py
            t_ras0 = time.perf_counter()
            page_paths: List[str] = []
            page_sizes: List[Tuple[int, int]] = []
            try:
                for p_idx, svg_p in enumerate(svgs, start=1):
                    svg_text = svg_p.read_text(encoding="utf-8", errors="replace")
                    out_png = (
                        out_dir_p / f"{base_stem}.png"
                        if len(svgs) == 1
                        else out_dir_p / f"{base_stem}_p{p_idx:02d}.png"
                    )
                    w_out, h_out = _svg_to_rgb_png(svg_text, width_px=width_px, out_png=out_png)
                    if w_out < 256 or h_out < 256:
                        _unlink_page_paths([*page_paths, out_png])
                        return None
                    page_paths.append(str(out_png))
                    page_sizes.append((w_out, h_out))
            except BaseException:
                _unlink_page_paths(page_paths)
                raise
            ras_ms = (time.perf_counter() - t_ras0) * 1000.0
        else:
            if ly_res.returncode != 0 or not pngs or len(pngs) > int(max_pages):
                logger.debug(
                    "lilypond cairo failed (rc=%s, n_pngs=%d): %s",
                    ly_res.returncode,
                    len(pngs),
                    (ly_res.stderr or "")[:400],
                )
                return None
            # 4a. Composite Cairo PNG page(s) onto white RGB background & normalize width
            t_ras0 = time.perf_counter()
            page_paths = []
            page_sizes = []
            try:
                for p_idx, png_p in enumerate(pngs, start=1):
                    out_png = (
                        out_dir_p / f"{base_stem}.png"
                        if len(pngs) == 1
                        else out_dir_p / f"{base_stem}_p{p_idx:02d}.png"
                    )
                    w_out, h_out = _finalize_cairo_png(png_p, width_px=width_px, out_png=out_png)
                    if w_out < 256 or h_out < 256:
                        _unlink_page_paths([*page_paths, out_png])
                        return None
                    page_paths.append(str(out_png))
                    page_sizes.append((w_out, h_out))
            except BaseException:
                _unlink_page_paths(page_paths)
                raise
            ras_ms = (time.perf_counter() - t_ras0) * 1000.0

        system_measure_spans = _parse_lilypond_system_breaks(system_breaks_sidecar)

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    total_ms = (time.perf_counter() - t0) * 1000.0
    style_meta = asdict(effective_style)
    return {
        "page_paths": page_paths,
        "page_sizes": page_sizes,
        "n_pages": len(page_paths),
        "system_measure_spans": system_measure_spans,
        "n_systems": len(system_measure_spans),
        "renderer": "lilypond",
        "lilypond_version": resolved_tools.version,
        "render_ms": round(total_ms, 2),
        "musicxml2ly_ms": round(m2l_ms, 2),
        "lilypond_ms": round(ly_ms, 2),
        "raster_ms": round(ras_ms, 2),
        "meta": {
            "engraver": "lilypond",
            "lilypond_version": resolved_tools.version,
            "font": effective_style.music_font,
            "brace_font": effective_style.brace_font,
            "font_style_world": effective_style.font_style_world,
            "text_font": effective_style.roman_font,
            "sans_font": effective_style.sans_font,
            "mono_font": effective_style.mono_font,
            "page_preset": effective_style.paper_preset,
            "paper_size": effective_style.paper_size,
            "is_landscape": effective_style.is_landscape,
            "staff_size": effective_style.staff_size,
            "dpi_bucket": effective_style.dpi_bucket,
            "width_px_target": width_px,
            "width_px": page_sizes[0][0],
            "height_px": page_sizes[0][1],
            "n_pages": len(page_paths),
            "seed": int(seed),
            "tuplet_style": asdict(effective_style.tuplet_style),
            "church_rests": bool(effective_style.church_rests),
            "micro_v6": build_lilypond_micro_v6(effective_style),
            "style": style_meta,
        },
    }

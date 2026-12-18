#!/usr/bin/env python3
"""Safe Batched MuseScore 4.70 JIT Render Engine for UniOMR.

Amortizes MuseScore 4.70 startup cost across micro-batches via ``-j <jobs.json>``
(default ``batch_size=12``), generating randomized ``.mss`` publisher archetypes
(7 distinct engraving houses), sampling from staged fonts in ``D:\\tmp\\fonts_10x``
(with graceful built-in fallback), and enforcing:

1. **3-layer ``hideEmptyStaves=0`` GT defense:**
   - Layer 1: ``.mss`` explicitly emits ``<hideEmptyStaves>0</hideEmptyStaves>``
     and ``<dontHideStavesInFirstSystem>1</dontHideStavesInFirstSystem>``.
   - Layer 2: input MusicXML/MSCX/MXL/MSCZ files are copied/extracted into the
     batch temp dir and sanitized to strip ``<hideEmptyStaves>1</hideEmptyStaves>``
     and ``print-object="no"`` on ``<staff-details>``.
   - Layer 3: ``-F`` (factory settings) + ``-S <style.mss>`` are always passed so
     user preferences can never re-enable empty-staff hiding.
2. **Windows process & single-instance isolation:**
   - Isolated per-batch ``TEMP``/``TMP`` shard dir (``jit-ms-<pid>-<rand>``).
   - **NEVER** sets ``QT_QPA_PLATFORM=offscreen`` (explicitly stripped from env).
   - Win32 Job Object (``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`` via ``ctypes``)
     plus hard ``taskkill /F /T /PID`` timeout guard.
   - Pure-white RGB ``(255, 255, 255)`` flattening of all output PNGs.
   - Strict ``finally`` cleanup of all temporary shard directories.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import functools
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import uuid
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_escape
import zipfile

from PIL import Image

DEFAULT_FONTS_10X_DIR = Path(r"D:\tmp\fonts_10x")
DEFAULT_BATCH_SIZE = 12
DEFAULT_DPI_RANGE: Tuple[int, int] = (200, 300)
DEFAULT_DPI_BUCKETS: Tuple[int, ...] = (200, 225, 250, 275, 300)

# Built-in MuseScore 4.70 SMuFL engraving fonts (compiled into Qt resources)
BUILTIN_MUSIC_FONTS: Tuple[str, ...] = (
    "Leland",
    "Bravura",
    "Finale Maestro",
    "Finale Broadway",
    "Gootville",
    "MuseJazz",
    "Petaluma",
)

# Built-in / ubiquitous Windows fallback text fonts
BUILTIN_TEXT_FONTS: Tuple[str, ...] = (
    "Edwin",
    "FreeSerif",
    "FreeSans",
    "Georgia",
    "Times New Roman",
    "Arial",
)

# Role-split MuseScore 4.70 *FontFace keys (excludes figuredBassFontFace -> MScoreBC)
TITLE_FONT_KEYS: Tuple[str, ...] = (
    "titleFontFace",
    "subTitleFontFace",
    "composerFontFace",
    "lyricistFontFace",
    "translatorFontFace",
    "headerFontFace",
    "footerFontFace",
    "frameFontFace",
    "partInstrumentFontFace",
    "rehearsalMarkFontFace",
)

BODY_FONT_KEYS: Tuple[str, ...] = (
    "defaultFontFace",
    "lyricsEvenFontFace",
    "lyricsOddFontFace",
    "dynamicsFontFace",
    "expressionFontFace",
    "tempoFontFace",
    "metronomeFontFace",
    "staffFontFace",
    "systemFontFace",
    "systemTextLineFontFace",
    "textLineFontFace",
    "longInstrumentFontFace",
    "shortInstrumentFontFace",
    "instrumentChangeFontFace",
)

UTILITY_FONT_KEYS: Tuple[str, ...] = (
    "bendFontFace",
    "chordSymbolAFontFace",
    "chordSymbolBFontFace",
    "fingeringFontFace",
    "glissandoFontFace",
    "hairpinFontFace",
    "letRingFontFace",
    "lhGuitarFingeringFontFace",
    "measureNumberFontFace",
    "mmRestRangeFontFace",
    "nashvilleNumberFontFace",
    "ottavaFontFace",
    "palmMuteFontFace",
    "pedalFontFace",
    "repeatLeftFontFace",
    "repeatRightFontFace",
    "rhGuitarFingeringFontFace",
    "romanNumeralFontFace",
    "stickingFontFace",
    "stringNumberFontFace",
    "tabFretNumberFontFace",
    "tupletFontFace",
    "user1FontFace",
    "user2FontFace",
    "user3FontFace",
    "user4FontFace",
    "user5FontFace",
    "user6FontFace",
    "user7FontFace",
    "user8FontFace",
    "user9FontFace",
    "user10FontFace",
    "user11FontFace",
    "user12FontFace",
    "voltaFontFace",
)

# Page size specs: name -> (width_mm, height_mm) (13 standard sizes)
PAGE_SIZES_MM: Dict[str, Tuple[float, float]] = {
    "a4": (210.0, 297.0),
    "a4_land": (297.0, 210.0),
    "letter": (215.9, 279.4),
    "letter_land": (279.4, 215.9),
    "b4": (250.0, 353.0),
    "folio": (240.0, 355.0),
    "a5": (148.0, 210.0),
    "octavo": (171.0, 267.0),
    "march_card": (171.0, 133.0),
    "pew_6x9": (152.0, 229.0),
    "oblong_9x6": (229.0, 152.0),
    "concert_9x12": (229.0, 305.0),
    "concert_10x13": (254.0, 330.0),
}

PUBLISHER_ARCHETYPES: Tuple[str, ...] = (
    "urtext_barenreiter",
    "henle",
    "peters",
    "dover_19c",
    "modern_jazz_realbook",
    "pocket_miniature",
    "choral_octavo",
    "muzgiz_slab",
    "baroque_orchestral",
)

# Per-archetype parameter bounds & preferred font pools
_ARCHETYPE_SPECS: Dict[str, Dict[str, Any]] = {
    "urtext_barenreiter": {
        "page_presets": ("a4", "b4", "folio", "concert_9x12", "concert_10x13"),
        "spatium_mm": (1.65, 1.85),
        "margin_mm": (14.0, 19.0),
        "preferred_music": ("Leland", "Bravura", "Leipzig", "Sebastian", "Finale Maestro"),
        "staff_line_width": (0.09, 0.12),
        "stem_width": (0.09, 0.12),
        "bar_width": (0.15, 0.19),
        "double_bar_width": (0.15, 0.20),
        "end_bar_width": (0.48, 0.58),
        "ledger_line_width": (0.13, 0.17),
        "ledger_line_length": (0.26, 0.34),
        "beam_width": (0.46, 0.52),
        "beam_distance": (0.22, 0.42),
        "beam_min_len": (1.20, 1.45),
        "beam_no_slope_prob": 0.04,
        "slur_mid_width": (0.19, 0.24),
        "slur_end_width": (0.06, 0.09),
        "measure_spacing": (1.18, 1.42),
        "min_measure_width": (6.5, 8.8),
        "bracket_width": (0.42, 0.50),
        "pedal_styles": ("solid", "dashed"),
        "mnum_intervals": (1, 5),
        "mnum_v_below_prob": 0.20,
        "mnum_frame_weights": (0.75, 0.15, 0.10),
        "rehearsal_frame_weights": (0.25, 0.50, 0.25),
        "repeat_bar_tips_prob": 0.14,
        "divider_left_prob": 0.20,
        "old_style_mm_rest_prob": 0.20,
        "title_tier": "standard",
        "body_tier": "standard",
        "utility_tier": "standard",
        "tuplet_bracket_weights": (0.50, 0.25, 0.25),
        "tuplet_out_of_staff_prob": 0.65,
        "tuplet_flat_slope_prob": 0.20,
        "tuplet_use_symbols_prob": 0.70,
        "tuplet_font_style_weights": (0.10, 0.05, 0.75, 0.10),
    },
    "henle": {
        "page_presets": ("a4", "folio", "b4", "concert_9x12", "concert_10x13"),
        "spatium_mm": (1.72, 1.92),
        "margin_mm": (16.0, 22.0),
        "preferred_music": ("Bravura", "Finale Maestro", "Sebastian", "Golden Age", "Leland"),
        "staff_line_width": (0.10, 0.14),
        "stem_width": (0.10, 0.13),
        "bar_width": (0.16, 0.21),
        "double_bar_width": (0.16, 0.22),
        "end_bar_width": (0.50, 0.60),
        "ledger_line_width": (0.14, 0.19),
        "ledger_line_length": (0.24, 0.32),
        "beam_width": (0.48, 0.55),
        "beam_distance": (0.24, 0.42),
        "beam_min_len": (1.25, 1.48),
        "beam_no_slope_prob": 0.03,
        "slur_mid_width": (0.21, 0.27),
        "slur_end_width": (0.06, 0.10),
        "measure_spacing": (1.25, 1.52),
        "min_measure_width": (7.0, 9.4),
        "bracket_width": (0.45, 0.55),
        "pedal_styles": ("solid", "dashed", "dotted"),
        "mnum_intervals": (1, 5),
        "mnum_v_below_prob": 0.30,
        "mnum_frame_weights": (0.65, 0.25, 0.10),
        "rehearsal_frame_weights": (0.25, 0.55, 0.20),
        "repeat_bar_tips_prob": 0.16,
        "divider_left_prob": 0.25,
        "old_style_mm_rest_prob": 0.25,
        "title_tier": "standard",
        "body_tier": "standard",
        "utility_tier": "standard",
        "tuplet_bracket_weights": (0.55, 0.20, 0.25),
        "tuplet_out_of_staff_prob": 0.70,
        "tuplet_flat_slope_prob": 0.15,
        "tuplet_use_symbols_prob": 0.75,
        "tuplet_font_style_weights": (0.10, 0.05, 0.75, 0.10),
    },
    "peters": {
        "page_presets": ("a4", "b4", "letter", "concert_9x12", "concert_10x13"),
        "spatium_mm": (1.58, 1.78),
        "margin_mm": (12.5, 17.5),
        "preferred_music": ("Leipzig", "Leland", "Finale Engraver", "Punzon", "Bravura"),
        "staff_line_width": (0.09, 0.13),
        "stem_width": (0.09, 0.13),
        "bar_width": (0.15, 0.20),
        "double_bar_width": (0.15, 0.21),
        "end_bar_width": (0.50, 0.62),
        "ledger_line_width": (0.13, 0.18),
        "ledger_line_length": (0.22, 0.30),
        "beam_width": (0.46, 0.54),
        "beam_distance": (0.22, 0.40),
        "beam_min_len": (1.15, 1.40),
        "beam_no_slope_prob": 0.05,
        "slur_mid_width": (0.19, 0.25),
        "slur_end_width": (0.05, 0.09),
        "measure_spacing": (1.05, 1.30),
        "min_measure_width": (5.5, 7.8),
        "bracket_width": (0.42, 0.52),
        "pedal_styles": ("solid", "dashed", "dotted"),
        "mnum_intervals": (1, 5),
        "mnum_v_below_prob": 0.35,
        "mnum_frame_weights": (0.60, 0.30, 0.10),
        "rehearsal_frame_weights": (0.20, 0.55, 0.25),
        "repeat_bar_tips_prob": 0.18,
        "divider_left_prob": 0.30,
        "old_style_mm_rest_prob": 0.28,
        "title_tier": "standard",
        "body_tier": "standard",
        "utility_tier": "standard",
        "tuplet_bracket_weights": (0.45, 0.30, 0.25),
        "tuplet_out_of_staff_prob": 0.20,
        "tuplet_flat_slope_prob": 0.20,
        "tuplet_use_symbols_prob": 0.45,
        "tuplet_font_style_weights": (0.15, 0.10, 0.60, 0.15),
    },
    "dover_19c": {
        "page_presets": ("a4", "letter", "b4", "oblong_9x6"),
        "spatium_mm": (1.50, 1.72),
        "margin_mm": (11.0, 16.0),
        "preferred_music": ("Gootville", "Finale Legacy", "Bettenhoven", "Golden Age", "Eugene", "Punzon"),
        "staff_line_width": (0.11, 0.15),
        "stem_width": (0.10, 0.15),
        "bar_width": (0.17, 0.24),
        "double_bar_width": (0.18, 0.25),
        "end_bar_width": (0.54, 0.66),
        "ledger_line_width": (0.15, 0.22),
        "ledger_line_length": (0.27, 0.38),
        "beam_width": (0.50, 0.58),
        "beam_distance": (0.20, 0.38),
        "beam_min_len": (1.10, 1.38),
        "beam_no_slope_prob": 0.06,
        "slur_mid_width": (0.20, 0.28),
        "slur_end_width": (0.06, 0.11),
        "measure_spacing": (1.00, 1.24),
        "min_measure_width": (5.0, 7.2),
        "bracket_width": (0.46, 0.60),
        "pedal_styles": ("solid", "dotted"),
        "mnum_intervals": (5, 10),
        "mnum_v_below_prob": 0.25,
        "mnum_frame_weights": (0.75, 0.15, 0.10),
        "rehearsal_frame_weights": (0.30, 0.45, 0.25),
        "repeat_bar_tips_prob": 0.14,
        "divider_left_prob": 0.18,
        "old_style_mm_rest_prob": 0.30,
        "title_tier": "distinctive",
        "body_tier": "standard",
        "utility_tier": "standard",
        "tuplet_bracket_weights": (0.40, 0.25, 0.35),
        "tuplet_out_of_staff_prob": 0.15,
        "tuplet_flat_slope_prob": 0.20,
        "tuplet_use_symbols_prob": 0.35,
        "tuplet_font_style_weights": (0.15, 0.10, 0.60, 0.15),
    },
    "modern_jazz_realbook": {
        "page_presets": ("letter", "a4", "letter_land", "a4_land", "concert_9x12"),
        "spatium_mm": (1.70, 1.98),
        "margin_mm": (12.0, 18.0),
        "preferred_music": ("Petaluma", "MuseJazz", "Finale Jazz", "Finale Broadway", "Finale Ash", "ReallyFake"),
        "staff_line_width": (0.11, 0.15),
        "stem_width": (0.11, 0.15),
        "bar_width": (0.18, 0.24),
        "double_bar_width": (0.20, 0.28),
        "end_bar_width": (0.56, 0.68),
        "ledger_line_width": (0.16, 0.22),
        "ledger_line_length": (0.30, 0.42),
        "beam_width": (0.48, 0.58),
        "beam_distance": (0.24, 0.46),
        "beam_min_len": (1.15, 1.50),
        "beam_no_slope_prob": 0.45,
        "slur_mid_width": (0.20, 0.27),
        "slur_end_width": (0.07, 0.11),
        "measure_spacing": (1.10, 1.40),
        "min_measure_width": (5.8, 8.5),
        "bracket_width": (0.44, 0.58),
        "pedal_styles": ("dashed", "solid"),
        "mnum_intervals": (1, 4, 5),
        "mnum_v_below_prob": 0.45,
        "mnum_frame_weights": (0.50, 0.40, 0.10),
        "rehearsal_frame_weights": (0.0, 0.65, 0.35),
        "repeat_bar_tips_prob": 1.0,
        "divider_left_prob": 0.12,
        "old_style_mm_rest_prob": 0.08,
        "title_tier": "distinctive",
        "body_tier": "distinctive",
        "utility_tier": "distinctive",
        "tuplet_bracket_weights": (0.20, 0.70, 0.10),
        "tuplet_out_of_staff_prob": 0.80,
        "tuplet_flat_slope_prob": 0.50,
        "tuplet_use_symbols_prob": 0.20,
        "tuplet_font_style_weights": (0.30, 0.55, 0.05, 0.10),
    },
    "pocket_miniature": {
        "page_presets": ("a5", "octavo", "march_card", "pew_6x9", "oblong_9x6"),
        "spatium_mm": (1.35, 1.52),
        "margin_mm": (9.5, 13.5),
        "preferred_music": ("Leland", "Bravura", "Finale Maestro", "Leipzig", "Legato"),
        "staff_line_width": (0.08, 0.11),
        "stem_width": (0.08, 0.11),
        "bar_width": (0.14, 0.18),
        "double_bar_width": (0.14, 0.19),
        "end_bar_width": (0.46, 0.56),
        "ledger_line_width": (0.12, 0.16),
        "ledger_line_length": (0.25, 0.33),
        "beam_width": (0.45, 0.51),
        "beam_distance": (0.20, 0.38),
        "beam_min_len": (1.05, 1.32),
        "beam_no_slope_prob": 0.05,
        "slur_mid_width": (0.18, 0.23),
        "slur_end_width": (0.05, 0.08),
        "measure_spacing": (1.00, 1.22),
        "min_measure_width": (5.0, 6.8),
        "bracket_width": (0.40, 0.48),
        "pedal_styles": ("solid",),
        "mnum_intervals": (1, 5),
        "mnum_v_below_prob": 0.20,
        "mnum_frame_weights": (0.80, 0.10, 0.10),
        "rehearsal_frame_weights": (0.30, 0.50, 0.20),
        "repeat_bar_tips_prob": 0.12,
        "divider_left_prob": 0.15,
        "old_style_mm_rest_prob": 0.20,
        "title_tier": "standard",
        "body_tier": "standard",
        "utility_tier": "standard",
        "tuplet_bracket_weights": (0.50, 0.35, 0.15),
        "tuplet_out_of_staff_prob": 0.45,
        "tuplet_flat_slope_prob": 0.25,
        "tuplet_use_symbols_prob": 0.55,
        "tuplet_font_style_weights": (0.20, 0.15, 0.50, 0.15),
    },
    "choral_octavo": {
        "page_presets": ("octavo", "letter", "a4", "pew_6x9", "oblong_9x6"),
        "spatium_mm": (1.55, 1.76),
        "margin_mm": (12.0, 16.5),
        "preferred_music": ("Leland", "Bravura", "Legato", "Skye", "Finale Maestro"),
        "staff_line_width": (0.09, 0.13),
        "stem_width": (0.09, 0.13),
        "bar_width": (0.15, 0.20),
        "double_bar_width": (0.16, 0.21),
        "end_bar_width": (0.48, 0.58),
        "ledger_line_width": (0.13, 0.18),
        "ledger_line_length": (0.26, 0.36),
        "beam_width": (0.46, 0.54),
        "beam_distance": (0.22, 0.42),
        "beam_min_len": (1.18, 1.45),
        "beam_no_slope_prob": 0.05,
        "slur_mid_width": (0.19, 0.25),
        "slur_end_width": (0.06, 0.09),
        "measure_spacing": (1.12, 1.38),
        "min_measure_width": (6.0, 8.2),
        "bracket_width": (0.42, 0.54),
        "pedal_styles": ("solid", "dashed"),
        "mnum_intervals": (1, 5),
        "mnum_v_below_prob": 0.15,
        "mnum_frame_weights": (0.75, 0.15, 0.10),
        "rehearsal_frame_weights": (0.25, 0.50, 0.25),
        "repeat_bar_tips_prob": 0.12,
        "divider_left_prob": 0.18,
        "old_style_mm_rest_prob": 0.20,
        "title_tier": "standard",
        "body_tier": "standard",
        "utility_tier": "standard",
        "tuplet_bracket_weights": (0.55, 0.35, 0.10),
        "tuplet_out_of_staff_prob": 0.60,
        "tuplet_flat_slope_prob": 0.25,
        "tuplet_use_symbols_prob": 0.50,
        "tuplet_font_style_weights": (0.20, 0.15, 0.50, 0.15),
    },
    "muzgiz_slab": {
        "page_presets": ("a4", "b4", "folio", "concert_9x12", "concert_10x13"),
        "spatium_mm": (1.58, 1.82),
        "margin_mm": (11.5, 16.5),
        "preferred_music": ("Gootville", "Finale Legacy", "Leipzig", "Bravura", "Leland"),
        "staff_line_width": (0.13, 0.17),
        "stem_width": (0.12, 0.17),
        "bar_width": (0.20, 0.28),
        "double_bar_width": (0.22, 0.30),
        "end_bar_width": (0.62, 0.78),
        "ledger_line_width": (0.18, 0.26),
        "ledger_line_length": (0.34, 0.46),
        "beam_width": (0.54, 0.62),
        "beam_distance": (0.20, 0.38),
        "beam_min_len": (1.15, 1.45),
        "beam_no_slope_prob": 0.08,
        "slur_mid_width": (0.22, 0.28),
        "slur_end_width": (0.07, 0.11),
        "measure_spacing": (1.02, 1.28),
        "min_measure_width": (5.5, 7.8),
        "bracket_width": (0.50, 0.60),
        "pedal_styles": ("solid", "dotted"),
        "mnum_intervals": (1, 5),
        "mnum_v_below_prob": 0.25,
        "mnum_frame_weights": (0.20, 0.70, 0.10),
        "rehearsal_frame_weights": (0.15, 0.70, 0.15),
        "repeat_bar_tips_prob": 0.16,
        "divider_left_prob": 0.22,
        "old_style_mm_rest_prob": 0.24,
        "title_tier": "distinctive",
        "body_tier": "standard",
        "utility_tier": "standard",
        "tuplet_bracket_weights": (0.45, 0.35, 0.20),
        "tuplet_out_of_staff_prob": 0.45,
        "tuplet_flat_slope_prob": 0.20,
        "tuplet_use_symbols_prob": 0.45,
        "tuplet_font_style_weights": (0.20, 0.15, 0.55, 0.10),
    },
    "baroque_orchestral": {
        "page_presets": ("folio", "b4", "a4", "concert_10x13", "a4_land"),
        "spatium_mm": (1.52, 1.78),
        "margin_mm": (13.0, 18.5),
        "preferred_music": ("Leipzig", "Bravura", "Leland", "Finale Maestro", "Gootville"),
        "staff_line_width": (0.09, 0.12),
        "stem_width": (0.09, 0.12),
        "bar_width": (0.15, 0.20),
        "double_bar_width": (0.16, 0.22),
        "end_bar_width": (0.50, 0.62),
        "ledger_line_width": (0.13, 0.18),
        "ledger_line_length": (0.25, 0.34),
        "beam_width": (0.46, 0.53),
        "beam_distance": (0.22, 0.40),
        "beam_min_len": (1.15, 1.42),
        "beam_no_slope_prob": 0.04,
        "slur_mid_width": (0.19, 0.25),
        "slur_end_width": (0.05, 0.09),
        "measure_spacing": (1.10, 1.38),
        "min_measure_width": (6.0, 8.4),
        "bracket_width": (0.44, 0.54),
        "pedal_styles": ("solid", "dashed"),
        "mnum_intervals": (1, 5, 10),
        "mnum_v_below_prob": 0.20,
        "mnum_frame_weights": (0.70, 0.20, 0.10),
        "rehearsal_frame_weights": (0.20, 0.55, 0.25),
        "repeat_bar_tips_prob": 0.23,
        "divider_left_prob": 0.40,
        "old_style_mm_rest_prob": 0.50,
        "ornament_baroque_prob": 0.55,
        "figured_bass_historic_prob": 0.55,
        "title_tier": "standard",
        "body_tier": "standard",
        "utility_tier": "standard",
        "tuplet_bracket_weights": (0.50, 0.25, 0.25),
        "tuplet_out_of_staff_prob": 0.55,
        "tuplet_flat_slope_prob": 0.15,
        "tuplet_use_symbols_prob": 0.65,
        "tuplet_font_style_weights": (0.15, 0.10, 0.65, 0.10),
    },
}


# ---------------------------------------------------------------------------
# Font catalog (D:\tmp\fonts_10x\staged_fonts_verified.json + built-in fallback)
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=4)
def load_staged_font_catalog(fonts_root: str = str(DEFAULT_FONTS_10X_DIR)) -> Dict[str, Any]:
    """Load verified staged music/text fonts from D:\\tmp\\fonts_10x (cached)."""
    root = Path(fonts_root)
    verified_json = root / "staged_fonts_verified.json"
    smufl_staging_dir = root / "smufl_staging"
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    junction_ok = bool(local_app_data and (Path(local_app_data) / "SMuFL").exists())

    catalog: Dict[str, Any] = {
        "external_smufl_ready": False,
        "smufl_staging_dir": None,
        "music_all": list(BUILTIN_MUSIC_FONTS),
        "music_builtin": list(BUILTIN_MUSIC_FONTS),
        "text_standard": list(BUILTIN_TEXT_FONTS),
        "text_distinctive": list(BUILTIN_TEXT_FONTS),
        "text_all": list(BUILTIN_TEXT_FONTS),
    }

    if not verified_json.is_file():
        return catalog

    try:
        data = json.loads(verified_json.read_text(encoding="utf-8"))
    except Exception:
        return catalog

    staging_from_json = Path(data.get("smufl_staging_dir") or smufl_staging_dir)
    external_ready = bool(junction_ok and staging_from_json.is_dir())
    catalog["external_smufl_ready"] = external_ready
    catalog["smufl_staging_dir"] = str(staging_from_json) if external_ready else None

    music_names: List[str] = []
    builtin_names: List[str] = []
    for entry in data.get("music_fonts", []):
        name = str(entry.get("name", "")).strip()
        if not name:
            continue
        is_builtin = bool(entry.get("builtin", False))
        if is_builtin:
            builtin_names.append(name)
            music_names.append(name)
        elif external_ready:
            music_names.append(name)

    if builtin_names:
        catalog["music_builtin"] = builtin_names
    if music_names:
        catalog["music_all"] = music_names

    std_text: List[str] = []
    dist_text: List[str] = []
    all_text: List[str] = []
    for entry in data.get("text_fonts", []):
        fam = str(entry.get("family", "")).strip()
        if not fam:
            continue
        scripts = entry.get("scripts") or []
        if scripts and "latin" not in scripts:
            # Keep latin-capable fonts for standard score headers/lyrics/dynamics
            continue
        tier = str(entry.get("tier", "standard")).lower()
        all_text.append(fam)
        if tier == "distinctive":
            dist_text.append(fam)
        else:
            std_text.append(fam)

    if std_text:
        catalog["text_standard"] = std_text
    if dist_text:
        catalog["text_distinctive"] = dist_text
    if all_text:
        catalog["text_all"] = all_text

    return catalog


# ---------------------------------------------------------------------------
# MuseScore 4.70 binary detection (matches data-gen/score-render/src/main.rs)
# ---------------------------------------------------------------------------

def find_musescore_binary(explicit: Optional[Union[str, Path]] = None) -> Optional[Path]:
    """Locate MuseScore 4 binary without ever setting QT_QPA_PLATFORM=offscreen."""
    if explicit is not None:
        p = Path(explicit)
        return p if p.is_file() else None

    for name in ("MuseScore4", "musescore", "mscore"):
        found = shutil.which(name)
        if found:
            return Path(found)

    for probe in (
        r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe",
        r"C:\Program Files (x86)\MuseScore 4\bin\MuseScore4.exe",
        "/Applications/MuseScore 4.app/Contents/MacOS/mscore",
        "/usr/bin/musescore",
        "/usr/local/bin/musescore",
    ):
        p = Path(probe)
        if p.is_file():
            return p

    return None


# ---------------------------------------------------------------------------
# 3-layer hideEmptyStaves=0 GT defense (Layer 2: input sanitization)
# ---------------------------------------------------------------------------

_RE_HIDE_EMPTY_TRUE = re.compile(
    r"<hideEmptyStaves>\s*(?:1|true)\s*</hideEmptyStaves>",
    flags=re.IGNORECASE,
)
_RE_DONT_HIDE_FIRST_TYPO_OR_ZERO = re.compile(
    r"<dontHid(?:e)?StavesInFirstSyst(?:e)?m>\s*(?:0|false)\s*</dontHid(?:e)?StavesInFirstSyst(?:e)?m>",
    flags=re.IGNORECASE,
)
_RE_STAFF_DETAILS_PRINT_NO = re.compile(
    r"(<staff-details\b[^>]*\bprint-object\s*=\s*['\"])no(['\"])",
    flags=re.IGNORECASE,
)


def sanitize_xml_hide_empty_staves_text(xml_text: str) -> Tuple[str, bool]:
    """Strip hideEmptyStaves=1 and staff-details print-object='no' from XML text."""
    modified = False

    def _sub(pattern: re.Pattern[str], repl: str, text: str) -> str:
        nonlocal modified
        new_text, count = pattern.subn(repl, text)
        if count > 0:
            modified = True
        return new_text

    out = xml_text
    out = _sub(_RE_HIDE_EMPTY_TRUE, "<hideEmptyStaves>0</hideEmptyStaves>", out)
    out = _sub(
        _RE_DONT_HIDE_FIRST_TYPO_OR_ZERO,
        "<dontHideStavesInFirstSystem>1</dontHideStavesInFirstSystem>",
        out,
    )
    out = _sub(_RE_STAFF_DETAILS_PRINT_NO, r"\1yes\2", out)
    return out, modified


def _extract_archive_score(src_path: Path, dst_dir: Path, stem: str) -> Optional[Path]:
    """Extract .mxl -> .musicxml or .mscz -> .mscx into dst_dir."""
    ext = src_path.suffix.lower()
    try:
        with zipfile.ZipFile(src_path, "r") as zf:
            names = zf.namelist()
            target: Optional[str] = None
            if ext == ".mxl" and "META-INF/container.xml" in names:
                try:
                    c_root = ET.fromstring(zf.read("META-INF/container.xml"))
                    for el in c_root.iter():
                        if el.tag.endswith("rootfile") and el.attrib.get("full-path"):
                            cand = el.attrib["full-path"]
                            if cand in names:
                                target = cand
                                break
                except Exception:
                    pass
            if target is None:
                want_exts = (".mscx",) if ext == ".mscz" else (".musicxml", ".xml")
                for n in names:
                    nl = n.lower()
                    if nl.startswith("meta-inf/") or nl.endswith("/"):
                        continue
                    if any(nl.endswith(w) for w in want_exts):
                        target = n
                        break
            if target is None:
                return None
            out_ext = ".mscx" if ext == ".mscz" else ".musicxml"
            out_path = dst_dir / f"{stem}{out_ext}"
            out_path.write_bytes(zf.read(target))
            return out_path
    except Exception:
        return None


def sanitize_score_hide_empty_staves(
    src_path: Path,
    dst_dir: Path,
    stem: str,
) -> Tuple[Path, bool]:
    """Copy/extract score into dst_dir and neutralize any hideEmptyStaves=1 flags."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    ext = src_path.suffix.lower()

    if ext in (".mxl", ".mscz"):
        extracted = _extract_archive_score(src_path, dst_dir, stem)
        if extracted is None:
            # Fallback: raw copy if archive layout is non-standard
            dst = dst_dir / f"{stem}{ext}"
            shutil.copy2(src_path, dst)
            return dst, False
        work_path = extracted
    else:
        work_path = dst_dir / f"{stem}{ext or '.musicxml'}"
        shutil.copy2(src_path, work_path)

    if work_path.suffix.lower() in (".musicxml", ".xml", ".mscx"):
        raw_bytes = work_path.read_bytes()
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = raw_bytes.decode("latin-1")
        cleaned, modified = sanitize_xml_hide_empty_staves_text(text)
        if modified:
            work_path.write_text(cleaned, encoding="utf-8")
        return work_path, modified

    return work_path, False


# ---------------------------------------------------------------------------
# Publisher Archetype Sampler + Valid MS4.70 .mss Builder
# ---------------------------------------------------------------------------

def _pick_music_font(rng: random.Random, spec: Dict[str, Any], catalog: Dict[str, Any]) -> str:
    avail = catalog["music_all"]
    avail_set = set(avail)
    preferred = [f for f in spec["preferred_music"] if f in avail_set]
    # 75% archetype-preferred music font, 25% full staged catalog (including morphs/distinctive)
    if preferred and rng.random() < 0.75:
        return rng.choice(preferred)
    return rng.choice(avail)


def _pick_text_font(rng: random.Random, tier: str, catalog: Dict[str, Any]) -> str:
    if tier == "distinctive" and rng.random() < 0.65:
        pool = catalog["text_distinctive"] or catalog["text_all"]
    else:
        pool = catalog["text_standard"] or catalog["text_all"]
    return rng.choice(pool)


# Global safe clamps for G1 archetype ±15-25% jitter, Beta(2,2) interp, & uncoupled sampling
_GLOBAL_CONT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "spatium_mm": (1.35, 1.98),
    "margin_mm": (9.5, 22.0),
    "staff_line_width": (0.08, 0.18),
    "stem_width": (0.08, 0.18),
    "bar_width": (0.14, 0.28),
    "double_bar_width": (0.14, 0.30),
    "end_bar_width": (0.46, 0.78),
    "ledger_line_width": (0.12, 0.26),
    "ledger_line_length": (0.22, 0.46),
    "beam_width": (0.45, 0.62),
    "beam_distance": (0.20, 0.46),
    "beam_min_len": (1.05, 1.50),
    "slur_mid_width": (0.18, 0.28),
    "slur_end_width": (0.05, 0.11),
    "measure_spacing": (1.00, 1.52),
    "min_measure_width": (5.0, 9.4),
    "bracket_width": (0.40, 0.60),
}


def _clamp_ms(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _sample_g1_manifold_ms(
    rng: random.Random,
    explicit_archetype: Optional[str] = None,
    explicit_mode: Optional[str] = None,
) -> Tuple[str, str, Optional[str], Optional[str], float]:
    """Sample G1 70/20/10 correlated manifold mode for MuseScore."""
    try:
        import jit_style_manifold as _jsm  # type: ignore

        if hasattr(_jsm, "sample_g1_manifold"):
            return _jsm.sample_g1_manifold(
                rng,
                archetypes=PUBLISHER_ARCHETYPES,
                explicit_mode=explicit_mode,
                explicit_archetype=explicit_archetype,
            )
    except Exception:
        pass

    if explicit_archetype in _ARCHETYPE_SPECS and explicit_mode is None:
        return ("archetype", str(explicit_archetype), str(explicit_archetype), None, 0.0)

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
        arch = explicit_archetype if explicit_archetype in _ARCHETYPE_SPECS else rng.choice(PUBLISHER_ARCHETYPES)
        return ("archetype", arch, arch, None, 0.0)
    if mode == "interp":
        a, b = rng.sample(list(PUBLISHER_ARCHETYPES), 2)
        lam = float(rng.betavariate(2.0, 2.0))
        return ("interp", f"{a}+{b}", a, b, lam)
    return ("uncoupled", "uncoupled", None, None, 0.0)


def sample_publisher_style(
    seed: int,
    archetype: Optional[str] = None,
    fonts_root: Union[str, Path] = DEFAULT_FONTS_10X_DIR,
    manifold_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministically sample a valid MuseScore 4.70 publisher style spec with G1 70/20/10 manifold."""
    rng = random.Random(int(seed))
    m_mode, arch_id, arch_a, arch_b, lam = _sample_g1_manifold_ms(
        rng,
        explicit_archetype=archetype,
        explicit_mode=manifold_mode,
    )
    arch = arch_a if arch_a is not None else "uncoupled"
    spec_a = _ARCHETYPE_SPECS[arch_a] if arch_a is not None else None
    spec_b = _ARCHETYPE_SPECS[arch_b] if arch_b is not None else None
    catalog = load_staged_font_catalog(str(fonts_root))

    def _pick_spec() -> Optional[Dict[str, Any]]:
        if m_mode == "archetype":
            return spec_a
        if m_mode == "interp" and spec_a and spec_b:
            return spec_b if rng.random() < lam else spec_a
        return None

    def _cont_key(key: str, digits: int = 3) -> float:
        g_lo, g_hi = _GLOBAL_CONT_BOUNDS[key]
        if m_mode == "archetype" and spec_a is not None:
            lo, hi = spec_a[key]
            base = rng.uniform(lo, hi)
            jitter = rng.uniform(-0.20, 0.20) * max(1e-6, hi - lo)
            return round(_clamp_ms(base + jitter, g_lo, g_hi), digits)
        if m_mode == "interp" and spec_a is not None and spec_b is not None:
            va = rng.uniform(*spec_a[key])
            vb = rng.uniform(*spec_b[key])
            return round(_clamp_ms((1.0 - lam) * va + lam * vb, g_lo, g_hi), digits)
        return round(rng.uniform(g_lo, g_hi), digits)

    def _prob_key(key: str, default_p: float) -> float:
        if m_mode == "archetype" and spec_a is not None:
            return float(spec_a.get(key, default_p))
        if m_mode == "interp" and spec_a is not None and spec_b is not None:
            return (1.0 - lam) * float(spec_a.get(key, default_p)) + lam * float(spec_b.get(key, default_p))
        return default_p

    def _weights_key(key: str, default_w: Sequence[float]) -> List[float]:
        if m_mode == "archetype" and spec_a is not None:
            return list(spec_a.get(key, default_w))
        if m_mode == "interp" and spec_a is not None and spec_b is not None:
            wa_seq = spec_a.get(key, default_w)
            wb_seq = spec_b.get(key, default_w)
            return [
                (1.0 - lam) * float(wa) + lam * float(wb)
                for wa, wb in zip(wa_seq, wb_seq)
            ]
        return list(default_w)

    picked = _pick_spec()
    if picked is not None:
        page_name = rng.choice(picked["page_presets"])
    else:
        page_name = rng.choice(tuple(PAGE_SIZES_MM.keys()))
    w_mm, h_mm = PAGE_SIZES_MM[page_name]
    margin_x_mm = _cont_key("margin_mm", digits=2)
    margin_y_mm = _cont_key("margin_mm", digits=2)
    printable_mm = max(w_mm * 0.72, w_mm - 2.0 * margin_x_mm)
    spatium_mm = _cont_key("spatium_mm", digits=3)

    if picked is not None:
        music_font = _pick_music_font(rng, picked, catalog)
        title_font = _pick_text_font(rng, picked["title_tier"], catalog)
        body_font = _pick_text_font(rng, picked["body_tier"], catalog)
        utility_font = _pick_text_font(rng, picked["utility_tier"], catalog)
        pedal_styles = picked["pedal_styles"]
        mnum_intervals = picked["mnum_intervals"]
    else:
        music_font = rng.choice(catalog["music_all"])
        title_font = rng.choice(catalog["text_all"])
        body_font = rng.choice(catalog["text_all"])
        utility_font = rng.choice(catalog["text_all"])
        pedal_styles = ("solid", "dashed", "dotted")
        mnum_intervals = (1, 4, 5, 10)

    def _u3(bounds: Tuple[float, float]) -> float:
        return round(rng.uniform(bounds[0], bounds[1]), 3)

    tuplet_bracket_type = int(
        rng.choices((0, 1, 2), weights=_weights_key("tuplet_bracket_weights", (0.45, 0.35, 0.20)), k=1)[0]
    )
    tuplet_number_type = 0 if rng.random() < 0.75 else 1
    tuplet_direction = int(rng.choices((0, 1, 2), weights=(0.70, 0.15, 0.15), k=1)[0])
    tuplet_out_of_staff = 1 if rng.random() < _prob_key("tuplet_out_of_staff_prob", 0.50) else 0
    tuplet_max_slope = (
        0.0 if rng.random() < _prob_key("tuplet_flat_slope_prob", 0.25) else _u3((0.25, 0.65))
    )
    tuplet_bracket_width = _u3((0.08, 0.22))
    tuplet_bracket_hook_height = 0.0 if rng.random() < 0.20 else _u3((0.45, 1.25))
    tuplet_use_symbols = 1 if rng.random() < _prob_key("tuplet_use_symbols_prob", 0.50) else 0
    tuplet_musical_symbols_scale = _u3((0.80, 1.25))
    tuplet_font_size = round(rng.uniform(7.5, 12.5), 2)
    tuplet_font_style = int(
        rng.choices((0, 1, 2, 3), weights=_weights_key("tuplet_font_style_weights", (0.20, 0.15, 0.50, 0.15)), k=1)[0]
    )
    tuplet_v_head_distance = _u3((0.30, 1.00))
    tuplet_v_stem_distance = _u3((0.25, 0.95))
    tuplet_stem_left_distance = _u3((0.0, 0.80))
    old_style_mm_rests = 1 if rng.random() < _prob_key("old_style_mm_rest_prob", 0.25) else 0
    # Operational anti-shortcut guard: ALWAYS minEmptyMeasures = 2 whenever createMultiMeasureRests = 1
    create_mm_rests = 1 if rng.random() < 0.50 else 0
    min_empty_measures = 2

    # VARIANCE.md v6.5 M1-M10 / E1-E10 verified MS 4.70 pure engraving-layer keys
    # M1 / E2
    is_jazz = arch == "modern_jazz_realbook"
    is_choral = arch == "choral_octavo"
    straight_flag_prob = 0.40 if is_jazz else 0.20
    use_straight_note_flags = 1 if rng.random() < straight_flag_prob else 0
    stem_length = round(rng.uniform(3.0, 4.0), 2)
    shorten_stem = 1 if rng.random() < 0.70 else 0
    tremolo_stroke_style = int(rng.choice((0, 1, 2)))
    # M2 / E3
    tie_mid_width = _u3((0.18, 0.28))
    tie_end_width = _u3((0.05, 0.11))
    hairpin_height = round(rng.uniform(0.8, 1.6), 2)
    hairpin_line_width = _u3((0.09, 0.20))
    glissando_line_width = _u3((0.10, 0.24))
    # M3 / M4 / M5
    key_sig_naturals = int(rng.choice((0, 1, 2)))
    start_barline_single = 1 if rng.random() < 0.30 else 0
    time_sig_placement = int(rng.choices((0, 1, 2), weights=(0.75, 0.15, 0.10), k=1)[0])
    repeat_bar_tips = 1 if rng.random() < _prob_key("repeat_bar_tips_prob", 0.25) else 0
    mm_rest_show_range = 1 if rng.random() < 0.30 else 0
    volta_line_width = _u3((0.09, 0.22))
    volta_hook = round(rng.uniform(1.4, 2.6), 2)
    repeat_left_frame_type = 1 if rng.random() < 0.30 else 0
    repeat_right_frame_type = 1 if rng.random() < 0.30 else 0
    accidental_note_distance = _u3((0.16, 0.38))
    accidental_distance = _u3((0.16, 0.36))
    # M6 / M7 / M8 / M9 / M10 / G3
    dyn_above_prob = 0.40 if is_choral else 0.20
    dynamics_placement = 0 if rng.random() < dyn_above_prob else 1
    dynamics_size = round(rng.uniform(0.85, 1.25), 2)
    dynamics_override_font = 1 if rng.random() < 0.25 else 0
    ottava_numbers_only = 1 if rng.random() < 0.40 else 0
    ottava_line_style = str(rng.choices(("dashed", "dotted", "solid"), weights=(0.65, 0.15, 0.20), k=1)[0])
    ottava_line_width = _u3((0.09, 0.22))
    ottava_hook_above = round(rng.uniform(0.6, 1.8), 2)
    ottava_hook_below = round(rng.uniform(-1.8, -0.6), 2)
    ottava_font_style = int(rng.choices((0, 1, 2, 3), weights=(0.25, 0.15, 0.45, 0.15), k=1)[0])
    ornament_style = 1 if rng.random() < _prob_key("ornament_baroque_prob", 0.25) else 0
    chord_style = "jazz" if (is_jazz or rng.random() < 0.30) else "std"
    fret_mag = round(rng.uniform(0.80, 1.30), 2)
    fret_num_pos = 1 if rng.random() < 0.35 else 0
    fret_nut_thickness = _u3((0.20, 0.45))
    fret_dot_size = _u3((0.35, 0.60))
    fret_fret_spacing = _u3((0.75, 1.15))
    fret_string_spacing = _u3((0.65, 1.05))
    figured_bass_style = 1 if rng.random() < _prob_key("figured_bass_historic_prob", 0.30) else 0
    figured_bass_alignment = 1 if rng.random() < 0.45 else 0
    figured_bass_font_size = round(rng.uniform(7.5, 10.5), 2)
    figured_bass_line_height = round(rng.uniform(0.85, 1.20), 2)
    tempo_placement = 1 if rng.random() < 0.15 else 0
    tempo_font_style = int(rng.choices((0, 1, 2, 3), weights=(0.20, 0.55, 0.15, 0.10), k=1)[0])
    tempo_font_size = round(rng.uniform(9.5, 14.0), 2)
    tempo_min_distance = round(rng.uniform(0.30, 1.00), 2)
    tempo_align_right_of_reh = 1 if rng.random() < 0.35 else 0
    tab_fret_padding = round(rng.uniform(0.0, 0.50), 2)
    tab_fret_font_size = round(rng.uniform(7.5, 11.0), 2)
    tab_fret_font_style = int(rng.choices((0, 1, 2, 3), weights=(0.45, 0.35, 0.10, 0.10), k=1)[0])
    show_rhythmic = 1 if rng.random() < 0.55 else 0
    dot_note_distance = _u3((0.25, 0.55))
    dot_rest_distance = _u3((0.20, 0.45))
    dot_dot_distance = _u3((0.20, 0.45))
    arpeggio_line_width = _u3((0.12, 0.28))
    arpeggio_note_distance = _u3((0.35, 0.75))
    arpeggio_hook_len = _u3((0.50, 1.10))
    arpeggio_acc_distance = _u3((0.35, 0.75))
    grace_note_mag = round(rng.uniform(0.55, 0.75), 2)
    small_note_mag = round(rng.uniform(0.58, 0.78), 2)
    small_clef_mag = round(rng.uniform(0.68, 0.88), 2)
    small_staff_mag = round(rng.uniform(0.62, 0.82), 2)
    pedal_line_width = _u3((0.09, 0.22))
    pedal_hook_height = float(rng.choice((-1.2, 0.0, 1.2)))
    divider_left = 1 if rng.random() < _prob_key("divider_left_prob", 0.20) else 0
    divider_right = 1 if (divider_left == 1 and rng.random() < 0.40) else 0
    show_measure_number = 0 if rng.random() < 0.20 else 1
    measure_number_mode = int(rng.choice((0, 1, 2)))
    measure_number_v_placement = 1 if rng.random() < _prob_key("mnum_v_below_prob", 0.25) else 0
    measure_number_h_placement = str(rng.choices(("left", "center", "right"), weights=(0.65, 0.25, 0.10), k=1)[0])
    measure_number_frame_type = int(
        rng.choices((0, 1, 2), weights=_weights_key("mnum_frame_weights", (0.70, 0.20, 0.10)), k=1)[0]
    )
    rehearsal_mark_frame_type = int(
        rng.choices((0, 1, 2), weights=_weights_key("rehearsal_frame_weights", (0.25, 0.50, 0.25)), k=1)[0]
    )
    rehearsal_mark_frame_width = round(rng.uniform(0.14, 0.26), 2)
    rehearsal_mark_frame_round = int(rng.choice((0, 0, 10, 20))) if is_jazz else int(rng.choice((0, 0, 0, 10)))
    # G3 Crowded staffDistance (~24% crowded in [3.6, 5.0] vs normal [5.0, 9.0])
    crowded_staff = rng.random() < 0.24
    staff_distance = round(rng.uniform(3.6, 4.95) if crowded_staff else rng.uniform(5.0, 9.0), 2)
    min_system_distance = round(rng.uniform(5.2, 7.2) if crowded_staff else rng.uniform(7.0, 14.0), 2)

    return {
        "seed": int(seed),
        "archetype": arch,
        "manifold_mode": m_mode,
        "archetype_id": arch_id,
        "page_preset": page_name,
        "page_width_mm": w_mm,
        "page_height_mm": h_mm,
        "printable_width_mm": round(printable_mm, 2),
        "margin_x_mm": margin_x_mm,
        "margin_y_mm": margin_y_mm,
        "spatium_mm": spatium_mm,
        "music_font": music_font,
        "title_font": title_font,
        "body_font": body_font,
        "utility_font": utility_font,
        "staffLineWidth": _cont_key("staff_line_width", digits=3),
        "stemWidth": _cont_key("stem_width", digits=3),
        "barWidth": _cont_key("bar_width", digits=3),
        "doubleBarWidth": _cont_key("double_bar_width", digits=3),
        "endBarWidth": _cont_key("end_bar_width", digits=3),
        "ledgerLineWidth": _cont_key("ledger_line_width", digits=3),
        "ledgerLineLength": _cont_key("ledger_line_length", digits=3),
        "beamWidth": _cont_key("beam_width", digits=3),
        "beamDistance": _cont_key("beam_distance", digits=3),
        "beamMinLen": _cont_key("beam_min_len", digits=3),
        "beamNoSlope": 1 if rng.random() < _prob_key("beam_no_slope_prob", 0.12) else 0,
        "slurMidWidth": _cont_key("slur_mid_width", digits=3),
        "slurEndWidth": _cont_key("slur_end_width", digits=3),
        "measureSpacing": _cont_key("measure_spacing", digits=3),
        "minMeasureWidth": _cont_key("min_measure_width", digits=2),
        "bracketWidth": _cont_key("bracket_width", digits=3),
        "pedalLineStyle": rng.choice(pedal_styles),
        "showMeasureNumber": show_measure_number,
        "measureNumberInterval": int(rng.choice(mnum_intervals)),
        "hideEmptyStaves": 0,
        "dontHideStavesInFirstSystem": 1,
        # Operational anti-shortcut guard: minEmptyMeasures=2 whenever createMultiMeasureRests=1
        "createMultiMeasureRests": create_mm_rests,
        "minEmptyMeasures": min_empty_measures,
        # 14 verified MuseScore 4.70 <tuplet*> keys
        "tupletBracketType": tuplet_bracket_type,
        "tupletNumberType": tuplet_number_type,
        "tupletDirection": tuplet_direction,
        "tupletOutOfStaff": tuplet_out_of_staff,
        "tupletMaxSlope": tuplet_max_slope,
        "tupletBracketWidth": tuplet_bracket_width,
        "tupletBracketHookHeight": tuplet_bracket_hook_height,
        "tupletUseSymbols": tuplet_use_symbols,
        "tupletMusicalSymbolsScale": tuplet_musical_symbols_scale,
        "tupletFontSize": tuplet_font_size,
        "tupletFontStyle": tuplet_font_style,
        "tupletVHeadDistance": tuplet_v_head_distance,
        "tupletVStemDistance": tuplet_v_stem_distance,
        "tupletStemLeftDistance": tuplet_stem_left_distance,
        # Old-style church multi-measure rests (25% probability)
        "oldStyleMultiMeasureRests": old_style_mm_rests,
        # VARIANCE.md v6.3 M1-M10 / E1-E10 verified MS 4.70 keys
        "useStraightNoteFlags": use_straight_note_flags,
        "stemLength": stem_length,
        "shortenStem": shorten_stem,
        "tremoloStrokeStyle": tremolo_stroke_style,
        "tieMidWidth": tie_mid_width,
        "tieEndWidth": tie_end_width,
        "hairpinHeight": hairpin_height,
        "hairpinLineWidth": hairpin_line_width,
        "glissandoLineWidth": glissando_line_width,
        "keySigNaturals": key_sig_naturals,
        "startBarlineSingle": start_barline_single,
        "timeSigPlacement": time_sig_placement,
        "repeatBarTips": repeat_bar_tips,
        "mmRestShowMeasureNumberRange": mm_rest_show_range,
        "voltaLineWidth": volta_line_width,
        "voltaHook": volta_hook,
        "repeatLeftFrameType": repeat_left_frame_type,
        "repeatRightFrameType": repeat_right_frame_type,
        "accidentalNoteDistance": accidental_note_distance,
        "accidentalDistance": accidental_distance,
        "dynamicsPlacement": dynamics_placement,
        "dynamicsSize": dynamics_size,
        "dynamicsOverrideFont": dynamics_override_font,
        "ottavaNumbersOnly": ottava_numbers_only,
        "ottavaLineStyle": ottava_line_style,
        "ottavaLineWidth": ottava_line_width,
        "ottavaHookAbove": ottava_hook_above,
        "ottavaHookBelow": ottava_hook_below,
        "ottavaFontStyle": ottava_font_style,
        "ornamentStyle": ornament_style,
        "chordStyle": chord_style,
        "fretMag": fret_mag,
        "fretNumPos": fret_num_pos,
        "fretNutThickness": fret_nut_thickness,
        "fretDotSize": fret_dot_size,
        "fretFretSpacing": fret_fret_spacing,
        "fretStringSpacing": fret_string_spacing,
        "figuredBassStyle": figured_bass_style,
        "figuredBassAlignment": figured_bass_alignment,
        "figuredBassFontSize": figured_bass_font_size,
        "figuredBassLineHeight": figured_bass_line_height,
        "tempoPlacement": tempo_placement,
        "tempoFontStyle": tempo_font_style,
        "tempoFontSize": tempo_font_size,
        "tempoMinDistance": tempo_min_distance,
        "tempoAlignRightOfRehearsalMark": tempo_align_right_of_reh,
        "tabFretPadding": tab_fret_padding,
        "tabFretNumberFontSize": tab_fret_font_size,
        "tabFretNumberFontStyle": tab_fret_font_style,
        "showRhythmic": show_rhythmic,
        "dotNoteDistance": dot_note_distance,
        "dotRestDistance": dot_rest_distance,
        "dotDotDistance": dot_dot_distance,
        "arpeggioLineWidth": arpeggio_line_width,
        "arpeggioNoteDistance": arpeggio_note_distance,
        "ArpeggioHookLen": arpeggio_hook_len,
        "ArpeggioAccidentalDistance": arpeggio_acc_distance,
        "graceNoteMag": grace_note_mag,
        "smallNoteMag": small_note_mag,
        "smallClefMag": small_clef_mag,
        "smallStaffMag": small_staff_mag,
        "pedalLineWidth": pedal_line_width,
        "pedalHookHeight": pedal_hook_height,
        "dividerLeft": divider_left,
        "dividerRight": divider_right,
        "measureNumberMode": measure_number_mode,
        "measureNumberVPlacement": measure_number_v_placement,
        "measureNumberHPlacement": measure_number_h_placement,
        "measureNumberFrameType": measure_number_frame_type,
        "rehearsalMarkFrameType": rehearsal_mark_frame_type,
        "rehearsalMarkFrameWidth": rehearsal_mark_frame_width,
        "rehearsalMarkFrameRound": rehearsal_mark_frame_round,
        "crowded_staff": crowded_staff,
        "staffDistance": staff_distance,
        "minSystemDistance": min_system_distance,
    }


def build_musescore_micro_v6(style_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Build canonical VARIANCE.md v6.3 ``micro_v6`` provenance dict for MuseScore 4.70."""
    bt = int(style_spec.get("tupletBracketType", 0))
    m0_bracket = {0: "auto", 1: "forced", 2: "bare"}.get(bt, "auto")
    m0_slope = "flat" if float(style_spec.get("tupletMaxSlope", 0.5)) == 0.0 else "sloped"
    m0_digit = "ratio" if int(style_spec.get("tupletNumberType", 0)) == 1 else (
        "smufl" if int(style_spec.get("tupletUseSymbols", 0)) == 1 else "text"
    )
    td = int(style_spec.get("tupletDirection", 0))
    m0_placement = {0: "auto", 1: "above", 2: "below"}.get(td, "auto")

    trem_style = int(style_spec.get("tremoloStrokeStyle", 0))
    m1_trem_1n = {0: "default", 1: "all_strokes_attached", 2: "traditional_alternate"}.get(trem_style, "default")

    hp_h = float(style_spec.get("hairpinHeight", 1.2))
    m2_hp = "narrow" if hp_h < 1.05 else ("wide" if hp_h > 1.35 else "standard")

    ks_nat = int(style_spec.get("keySigNaturals", 0))
    m3_key_cancel = ks_nat != 0

    show_mnum = int(style_spec.get("showMeasureNumber", 1))
    if show_mnum == 0:
        m10_mnum = "none"
    else:
        mnum_mode = int(style_spec.get("measureNumberMode", 0))
        mnum_iv = int(style_spec.get("measureNumberInterval", 1))
        m10_mnum = f"mode{mnum_mode}_iv{mnum_iv}"

    div_l = int(style_spec.get("dividerLeft", 0))
    div_r = int(style_spec.get("dividerRight", 0))
    if div_l and div_r:
        m10_divider = "left_right"
    elif div_l:
        m10_divider = "left"
    elif div_r:
        m10_divider = "right"
    else:
        m10_divider = "none"

    reh_ft = int(style_spec.get("rehearsalMarkFrameType", 1))
    m10_reh = {0: "plain", 1: "box", 2: "circle"}.get(reh_ft, "box")

    nav_boxed = bool(int(style_spec.get("repeatLeftFrameType", 0)) or int(style_spec.get("repeatRightFrameType", 0)))

    return {
        "schema": "micro_v6",
        "renderer": "jit_musescore",
        "svg_perturbed": False,
        "hide_empty_staves": False,
        "gt_invariance_ok": True,
        "manifold_mode": str(style_spec.get("manifold_mode", "archetype")),
        "archetype_id": str(style_spec.get("archetype_id", style_spec.get("archetype", "unknown"))),
        # M0: Tuplets
        "m0_bracket": m0_bracket,
        "m0_slope": m0_slope,
        "m0_digit": m0_digit,
        "m0_placement": m0_placement,
        "m0_erase_bg": False,
        "m0_fingering_coloc": False,
        # M1: Beams, Stems, Flags & Tremolos
        "m1_beam_slope": "flat" if int(style_spec.get("beamNoSlope", 0)) == 1 else "sloped",
        "m1_french_beaming": False,
        "m1_flag_style": "straight" if int(style_spec.get("useStraightNoteFlags", 0)) == 1 else "curved",
        "m1_tremolo_2n": m1_trem_1n,
        "m1_tremolo_1n": m1_trem_1n,
        # M2: Slurs, Ties, Gliss & Hairpins
        "m2_slur_curve": "default",
        "m2_slur_line": "solid",
        "m2_gliss_style": "default",
        "m2_hairpin_aperture": m2_hp,
        # M3: Clefs, Keys, Meters & Barlines
        "m3_clef_allograph": "default",
        "m3_key_cancel": m3_key_cancel,
        "m3_meter_style": f"place_{int(style_spec.get('timeSigPlacement', 0))}",
        "m3_barline_style": (
            ("winged" if int(style_spec.get("repeatBarTips", 0)) == 1 else "standard")
            + ("_start1" if int(style_spec.get("startBarlineSingle", 0)) == 1 else "")
        ),
        # M4: Rests, MMRest & Repeats/Nav
        "m4_qrest_style": "modern",
        "m4_mmrest_style": (
            "church"
            if int(style_spec.get("oldStyleMultiMeasureRests", 0)) == 1
            else ("hbar_range" if int(style_spec.get("mmRestShowMeasureNumberRange", 0)) == 1 else "hbar")
        ),
        "m4_volta_style": "thick" if float(style_spec.get("voltaLineWidth", 0.11)) >= 0.16 else "standard",
        "m4_nav_style": "boxed" if nav_boxed else "plain",
        # M5: Accidentals
        "m5_caut_acc": f"key_nat_{ks_nat}",
        "m5_dbl_sharp": "default",
        "m5_acc_whiteout": False,
        # M6: Dynamics, Articulations, Ornaments & Fermatas
        "m6_dyn_style": (
            ("above" if int(style_spec.get("dynamicsPlacement", 1)) == 0 else "below")
            + ("_textfont" if int(style_spec.get("dynamicsOverrideFont", 0)) == 1 else "")
        ),
        "m6_staccato": "default",
        "m6_trill_style": "baroque" if int(style_spec.get("ornamentStyle", 0)) == 1 else "default",
        "m6_ottava_style": str(style_spec.get("ottavaLineStyle", "dashed")),
        "m6_fermata_style": "default",
        "m6_breath_style": "default",
        # M7: Graces, Cues, Ossias, Arps & Pedals
        "m7_grace_scale": round(float(style_spec.get("graceNoteMag", 0.7)), 2),
        "m7_cue_scale": round(float(style_spec.get("smallNoteMag", 0.7)), 2),
        "m7_has_ossia": False,
        "m7_arp_style": f"w{float(style_spec.get('arpeggioLineWidth', 0.18)):.2f}",
        "m7_pedal_style": str(style_spec.get("pedalLineStyle", "solid")),
        # M8: Lyrics, Harm, Frame & FB
        "m8_lyric_style": "default",
        "m8_harm_style": str(style_spec.get("chordStyle", "std")),
        "m8_frame_style": f"mag_{float(style_spec.get('fretMag', 1.0)):.2f}",
        "m8_fb_style": "historic" if int(style_spec.get("figuredBassStyle", 0)) == 1 else "modern",
        # M9: Noteheads, Polyphony, Ledgers & TAB
        "m9_notehead_var": str(style_spec.get("music_font", "Leland")),
        "m9_unison_mode": "default",
        "m9_tab_stem": "rhythmic" if int(style_spec.get("showRhythmic", 1)) == 1 else "stemless",
        "m9_tab_halo": f"pad_{float(style_spec.get('tabFretPadding', 0.1)):.2f}",
        # M10: Layout, Casting-Off, Rehearsal Marks & Dividers
        "m10_staff_line_sp": round(float(style_spec.get("staffLineWidth", 0.11)), 3),
        "m10_divider": m10_divider,
        "m10_mnum": m10_mnum,
        "m10_reh_style": m10_reh,
        "m10_distractors": [],
        "m10_page_size": str(style_spec.get("page_preset", "a4")),
        "m10_screen_repro": "clean",
        # G3 Crowding telemetry
        "g3_crowded_staff": bool(float(style_spec.get("staffDistance", 6.5)) < 5.0),
        # Continuous numeric telemetry for stream knob-entropy audit (G10)
        "spatium_mm": round(float(style_spec.get("spatium_mm", 1.75)), 3),
        "stem_length": round(float(style_spec.get("stemLength", 3.5)), 2),
        "shorten_stem": int(style_spec.get("shortenStem", 1)),
        "beam_distance": round(float(style_spec.get("beamDistance", 0.33)), 3),
        "tie_mid_width": round(float(style_spec.get("tieMidWidth", 0.22)), 3),
        "tie_end_width": round(float(style_spec.get("tieEndWidth", 0.07)), 3),
        "hairpin_height": round(hp_h, 2),
        "hairpin_line_width": round(float(style_spec.get("hairpinLineWidth", 0.12)), 3),
        "glissando_line_width": round(float(style_spec.get("glissandoLineWidth", 0.15)), 3),
        "volta_line_width": round(float(style_spec.get("voltaLineWidth", 0.11)), 3),
        "volta_hook": round(float(style_spec.get("voltaHook", 1.9)), 2),
        "accidental_note_distance": round(float(style_spec.get("accidentalNoteDistance", 0.25)), 3),
        "accidental_distance": round(float(style_spec.get("accidentalDistance", 0.22)), 3),
        "dynamics_size": round(float(style_spec.get("dynamicsSize", 1.0)), 2),
        "small_clef_mag": round(float(style_spec.get("smallClefMag", 0.8)), 2),
        "small_staff_mag": round(float(style_spec.get("smallStaffMag", 0.7)), 2),
        "end_bar_width": round(float(style_spec.get("endBarWidth", 0.55)), 3),
        "double_bar_width": round(float(style_spec.get("doubleBarWidth", 0.18)), 3),
        "pedal_line_width": round(float(style_spec.get("pedalLineWidth", 0.15)), 3),
        "pedal_hook_height": round(float(style_spec.get("pedalHookHeight", 1.2)), 2),
        "measure_number_v_placement": int(style_spec.get("measureNumberVPlacement", 0)),
        "measure_number_h_placement": str(style_spec.get("measureNumberHPlacement", "left")),
        "measure_number_frame_type": int(style_spec.get("measureNumberFrameType", 0)),
        "rehearsal_mark_frame_width": round(float(style_spec.get("rehearsalMarkFrameWidth", 0.16)), 2),
        "rehearsal_mark_frame_round": int(style_spec.get("rehearsalMarkFrameRound", 0)),
        "staff_distance": round(float(style_spec.get("staffDistance", 6.5)), 2),
        "min_system_distance": round(float(style_spec.get("minSystemDistance", 8.5)), 2),
        "dot_note_distance": round(float(style_spec.get("dotNoteDistance", 0.35)), 3),
        "arpeggio_line_width": round(float(style_spec.get("arpeggioLineWidth", 0.18)), 3),
    }


def build_style_mss_xml(style_spec: Dict[str, Any]) -> str:
    """Serialize a publisher style spec into a valid MuseScore 4.70 .mss XML document."""
    w_in = float(style_spec["page_width_mm"]) / 25.4
    h_in = float(style_spec["page_height_mm"]) / 25.4
    pw_in = float(style_spec["printable_width_mm"]) / 25.4
    mx_in = float(style_spec["margin_x_mm"]) / 25.4
    my_in = float(style_spec["margin_y_mm"]) / 25.4

    m_esc = xml_escape(str(style_spec["music_font"]))
    t_esc = xml_escape(str(style_spec["title_font"]))
    b_esc = xml_escape(str(style_spec["body_font"]))
    u_esc = xml_escape(str(style_spec["utility_font"]))
    pedal_esc = xml_escape(str(style_spec.get("pedalLineStyle", "solid")))
    ottava_ls_esc = xml_escape(str(style_spec.get("ottavaLineStyle", "dashed")))
    chord_style_esc = xml_escape(str(style_spec.get("chordStyle", "std")))

    # Operational anti-shortcut guard: ALWAYS force minEmptyMeasures = 2 whenever createMultiMeasureRests = 1
    create_mm_rests = 1 if int(style_spec.get("createMultiMeasureRests", 0)) == 1 else 0
    raw_min_empty = int(style_spec.get("minEmptyMeasures", 2))
    effective_min_empty = 2 if create_mm_rests == 1 else max(2, raw_min_empty)

    lines: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<museScore version="4.00">',
        "  <Style>",
        # Page geometry
        f"    <pageWidth>{w_in:.4f}</pageWidth>",
        f"    <pageHeight>{h_in:.4f}</pageHeight>",
        f"    <pagePrintableWidth>{pw_in:.4f}</pagePrintableWidth>",
        f"    <pageEvenLeftMargin>{mx_in:.4f}</pageEvenLeftMargin>",
        f"    <pageOddLeftMargin>{mx_in:.4f}</pageOddLeftMargin>",
        f"    <pageEvenTopMargin>{my_in:.4f}</pageEvenTopMargin>",
        f"    <pageOddTopMargin>{my_in:.4f}</pageOddTopMargin>",
        f"    <Spatium>{float(style_spec['spatium_mm']):.3f}</Spatium>",
        # Layer 1 GT defense: never hide empty staves
        "    <hideEmptyStaves>0</hideEmptyStaves>",
        "    <dontHideStavesInFirstSystem>1</dontHideStavesInFirstSystem>",
        # Paired SMuFL music font
        f"    <musicalSymbolFont>{m_esc}</musicalSymbolFont>",
        f"    <musicalTextFont>{m_esc} Text</musicalTextFont>",
        # Valid MS4.70 engraving weights (no dead <beamMaxSlope>)
        f"    <staffLineWidth>{float(style_spec['staffLineWidth']):.3f}</staffLineWidth>",
        f"    <stemWidth>{float(style_spec['stemWidth']):.3f}</stemWidth>",
        f"    <barWidth>{float(style_spec['barWidth']):.3f}</barWidth>",
        f"    <doubleBarWidth>{float(style_spec.get('doubleBarWidth', 0.18)):.3f}</doubleBarWidth>",
        f"    <endBarWidth>{float(style_spec.get('endBarWidth', 0.55)):.3f}</endBarWidth>",
        f"    <ledgerLineWidth>{float(style_spec['ledgerLineWidth']):.3f}</ledgerLineWidth>",
        f"    <ledgerLineLength>{float(style_spec['ledgerLineLength']):.3f}</ledgerLineLength>",
        f"    <beamWidth>{float(style_spec['beamWidth']):.3f}</beamWidth>",
        f"    <beamDistance>{float(style_spec['beamDistance']):.3f}</beamDistance>",
        f"    <beamMinLen>{float(style_spec['beamMinLen']):.3f}</beamMinLen>",
        f"    <beamNoSlope>{int(style_spec['beamNoSlope'])}</beamNoSlope>",
        f"    <slurMidWidth>{float(style_spec['slurMidWidth']):.3f}</slurMidWidth>",
        f"    <slurEndWidth>{float(style_spec['slurEndWidth']):.3f}</slurEndWidth>",
        f"    <measureSpacing>{float(style_spec['measureSpacing']):.3f}</measureSpacing>",
        f"    <minMeasureWidth>{float(style_spec['minMeasureWidth']):.2f}</minMeasureWidth>",
        f"    <bracketWidth>{float(style_spec['bracketWidth']):.3f}</bracketWidth>",
        f"    <pedalLineStyle>{pedal_esc}</pedalLineStyle>",
        f"    <showMeasureNumber>{int(style_spec.get('showMeasureNumber', 1))}</showMeasureNumber>",
        f"    <measureNumberInterval>{int(style_spec.get('measureNumberInterval', 1))}</measureNumberInterval>",
        # 14 verified MuseScore 4.70 <tuplet*> keys
        f"    <tupletBracketType>{int(style_spec.get('tupletBracketType', 0))}</tupletBracketType>",
        f"    <tupletNumberType>{int(style_spec.get('tupletNumberType', 0))}</tupletNumberType>",
        f"    <tupletDirection>{int(style_spec.get('tupletDirection', 0))}</tupletDirection>",
        f"    <tupletOutOfStaff>{int(style_spec.get('tupletOutOfStaff', 1))}</tupletOutOfStaff>",
        f"    <tupletMaxSlope>{float(style_spec.get('tupletMaxSlope', 0.5)):.3f}</tupletMaxSlope>",
        f"    <tupletBracketWidth>{float(style_spec.get('tupletBracketWidth', 0.1)):.3f}</tupletBracketWidth>",
        f"    <tupletBracketHookHeight>{float(style_spec.get('tupletBracketHookHeight', 0.75)):.3f}</tupletBracketHookHeight>",
        f"    <tupletUseSymbols>{int(style_spec.get('tupletUseSymbols', 0))}</tupletUseSymbols>",
        f"    <tupletMusicalSymbolsScale>{float(style_spec.get('tupletMusicalSymbolsScale', 1.0)):.3f}</tupletMusicalSymbolsScale>",
        f"    <tupletFontSize>{float(style_spec.get('tupletFontSize', 10.0)):.2f}</tupletFontSize>",
        f"    <tupletFontStyle>{int(style_spec.get('tupletFontStyle', 2))}</tupletFontStyle>",
        f"    <tupletVHeadDistance>{float(style_spec.get('tupletVHeadDistance', 0.5)):.3f}</tupletVHeadDistance>",
        f"    <tupletVStemDistance>{float(style_spec.get('tupletVStemDistance', 0.5)):.3f}</tupletVStemDistance>",
        f"    <tupletStemLeftDistance>{float(style_spec.get('tupletStemLeftDistance', 0.5)):.3f}</tupletStemLeftDistance>",
        # Old-style church multi-measure rests & operational minEmptyMeasures=2 guard
        f"    <createMultiMeasureRests>{create_mm_rests}</createMultiMeasureRests>",
        f"    <minEmptyMeasures>{effective_min_empty}</minEmptyMeasures>",
        f"    <oldStyleMultiMeasureRests>{int(style_spec.get('oldStyleMultiMeasureRests', 0))}</oldStyleMultiMeasureRests>",
        # VARIANCE.md v6.3 M1-M10 / E1-E10 verified MS 4.70 pure engraving-layer keys
        f"    <useStraightNoteFlags>{int(style_spec.get('useStraightNoteFlags', 0))}</useStraightNoteFlags>",
        f"    <stemLength>{float(style_spec.get('stemLength', 3.5)):.2f}</stemLength>",
        f"    <shortenStem>{int(style_spec.get('shortenStem', 1))}</shortenStem>",
        f"    <tremoloStrokeStyle>{int(style_spec.get('tremoloStrokeStyle', 0))}</tremoloStrokeStyle>",
        f"    <tieMidWidth>{float(style_spec.get('tieMidWidth', 0.22)):.3f}</tieMidWidth>",
        f"    <tieEndWidth>{float(style_spec.get('tieEndWidth', 0.07)):.3f}</tieEndWidth>",
        f"    <hairpinHeight>{float(style_spec.get('hairpinHeight', 1.2)):.2f}</hairpinHeight>",
        f"    <hairpinLineWidth>{float(style_spec.get('hairpinLineWidth', 0.12)):.3f}</hairpinLineWidth>",
        f"    <glissandoLineWidth>{float(style_spec.get('glissandoLineWidth', 0.15)):.3f}</glissandoLineWidth>",
        f"    <keySigNaturals>{int(style_spec.get('keySigNaturals', 0))}</keySigNaturals>",
        f"    <startBarlineSingle>{int(style_spec.get('startBarlineSingle', 0))}</startBarlineSingle>",
        f"    <timeSigPlacement>{int(style_spec.get('timeSigPlacement', 0))}</timeSigPlacement>",
        f"    <repeatBarTips>{int(style_spec.get('repeatBarTips', 0))}</repeatBarTips>",
        f"    <mmRestShowMeasureNumberRange>{int(style_spec.get('mmRestShowMeasureNumberRange', 0))}</mmRestShowMeasureNumberRange>",
        f"    <voltaLineWidth>{float(style_spec.get('voltaLineWidth', 0.11)):.3f}</voltaLineWidth>",
        f"    <voltaHook>{float(style_spec.get('voltaHook', 1.9)):.2f}</voltaHook>",
        f"    <repeatLeftFrameType>{int(style_spec.get('repeatLeftFrameType', 0))}</repeatLeftFrameType>",
        f"    <repeatRightFrameType>{int(style_spec.get('repeatRightFrameType', 0))}</repeatRightFrameType>",
        f"    <accidentalNoteDistance>{float(style_spec.get('accidentalNoteDistance', 0.25)):.3f}</accidentalNoteDistance>",
        f"    <accidentalDistance>{float(style_spec.get('accidentalDistance', 0.22)):.3f}</accidentalDistance>",
        f"    <dynamicsPlacement>{int(style_spec.get('dynamicsPlacement', 1))}</dynamicsPlacement>",
        f"    <dynamicsSize>{float(style_spec.get('dynamicsSize', 1.0)):.2f}</dynamicsSize>",
        f"    <dynamicsOverrideFont>{int(style_spec.get('dynamicsOverrideFont', 0))}</dynamicsOverrideFont>",
        f"    <ottavaNumbersOnly>{int(style_spec.get('ottavaNumbersOnly', 0))}</ottavaNumbersOnly>",
        f"    <ottavaLineStyle>{ottava_ls_esc}</ottavaLineStyle>",
        f"    <ottavaLineWidth>{float(style_spec.get('ottavaLineWidth', 0.11)):.3f}</ottavaLineWidth>",
        f"    <ottavaHookAbove>{float(style_spec.get('ottavaHookAbove', 1.0)):.2f}</ottavaHookAbove>",
        f"    <ottavaHookBelow>{float(style_spec.get('ottavaHookBelow', -1.0)):.2f}</ottavaHookBelow>",
        f"    <ottavaFontStyle>{int(style_spec.get('ottavaFontStyle', 2))}</ottavaFontStyle>",
        f"    <ornamentStyle>{int(style_spec.get('ornamentStyle', 0))}</ornamentStyle>",
        f"    <chordStyle>{chord_style_esc}</chordStyle>",
        f"    <fretMag>{float(style_spec.get('fretMag', 1.0)):.2f}</fretMag>",
        f"    <fretNumPos>{int(style_spec.get('fretNumPos', 0))}</fretNumPos>",
        f"    <fretNutThickness>{float(style_spec.get('fretNutThickness', 0.3)):.3f}</fretNutThickness>",
        f"    <fretDotSize>{float(style_spec.get('fretDotSize', 0.45)):.3f}</fretDotSize>",
        f"    <fretFretSpacing>{float(style_spec.get('fretFretSpacing', 0.9)):.3f}</fretFretSpacing>",
        f"    <fretStringSpacing>{float(style_spec.get('fretStringSpacing', 0.8)):.3f}</fretStringSpacing>",
        f"    <figuredBassStyle>{int(style_spec.get('figuredBassStyle', 0))}</figuredBassStyle>",
        f"    <figuredBassAlignment>{int(style_spec.get('figuredBassAlignment', 0))}</figuredBassAlignment>",
        f"    <figuredBassFontSize>{float(style_spec.get('figuredBassFontSize', 8.0)):.2f}</figuredBassFontSize>",
        f"    <figuredBassLineHeight>{float(style_spec.get('figuredBassLineHeight', 1.0)):.2f}</figuredBassLineHeight>",
        f"    <tempoPlacement>{int(style_spec.get('tempoPlacement', 0))}</tempoPlacement>",
        f"    <tempoFontStyle>{int(style_spec.get('tempoFontStyle', 1))}</tempoFontStyle>",
        f"    <tempoFontSize>{float(style_spec.get('tempoFontSize', 12.0)):.2f}</tempoFontSize>",
        f"    <tempoMinDistance>{float(style_spec.get('tempoMinDistance', 0.5)):.2f}</tempoMinDistance>",
        f"    <tempoAlignRightOfRehearsalMark>{int(style_spec.get('tempoAlignRightOfRehearsalMark', 0))}</tempoAlignRightOfRehearsalMark>",
        f"    <tabFretPadding>{float(style_spec.get('tabFretPadding', 0.1)):.2f}</tabFretPadding>",
        f"    <tabFretNumberFontSize>{float(style_spec.get('tabFretNumberFontSize', 9.0)):.2f}</tabFretNumberFontSize>",
        f"    <tabFretNumberFontStyle>{int(style_spec.get('tabFretNumberFontStyle', 0))}</tabFretNumberFontStyle>",
        f"    <showRhythmic>{int(style_spec.get('showRhythmic', 1))}</showRhythmic>",
        f"    <dotNoteDistance>{float(style_spec.get('dotNoteDistance', 0.35)):.3f}</dotNoteDistance>",
        f"    <dotRestDistance>{float(style_spec.get('dotRestDistance', 0.25)):.3f}</dotRestDistance>",
        f"    <dotDotDistance>{float(style_spec.get('dotDotDistance', 0.25)):.3f}</dotDotDistance>",
        f"    <arpeggioLineWidth>{float(style_spec.get('arpeggioLineWidth', 0.18)):.3f}</arpeggioLineWidth>",
        f"    <arpeggioNoteDistance>{float(style_spec.get('arpeggioNoteDistance', 0.5)):.3f}</arpeggioNoteDistance>",
        f"    <ArpeggioHookLen>{float(style_spec.get('ArpeggioHookLen', 0.8)):.3f}</ArpeggioHookLen>",
        f"    <ArpeggioAccidentalDistance>{float(style_spec.get('ArpeggioAccidentalDistance', 0.5)):.3f}</ArpeggioAccidentalDistance>",
        f"    <graceNoteMag>{float(style_spec.get('graceNoteMag', 0.7)):.2f}</graceNoteMag>",
        f"    <smallNoteMag>{float(style_spec.get('smallNoteMag', 0.7)):.2f}</smallNoteMag>",
        f"    <smallClefMag>{float(style_spec.get('smallClefMag', 0.8)):.2f}</smallClefMag>",
        f"    <smallStaffMag>{float(style_spec.get('smallStaffMag', 0.7)):.2f}</smallStaffMag>",
        f"    <pedalLineWidth>{float(style_spec.get('pedalLineWidth', 0.15)):.3f}</pedalLineWidth>",
        f"    <pedalHookHeight>{float(style_spec.get('pedalHookHeight', 1.2)):.2f}</pedalHookHeight>",
        f"    <dividerLeft>{int(style_spec.get('dividerLeft', 0))}</dividerLeft>",
        f"    <dividerRight>{int(style_spec.get('dividerRight', 0))}</dividerRight>",
        f"    <measureNumberMode>{int(style_spec.get('measureNumberMode', 0))}</measureNumberMode>",
        f"    <measureNumberVPlacement>{int(style_spec.get('measureNumberVPlacement', 0))}</measureNumberVPlacement>",
        f"    <measureNumberHPlacement>{xml_escape(str(style_spec.get('measureNumberHPlacement', 'left')))}</measureNumberHPlacement>",
        f"    <measureNumberFrameType>{int(style_spec.get('measureNumberFrameType', 0))}</measureNumberFrameType>",
        f"    <rehearsalMarkFrameType>{int(style_spec.get('rehearsalMarkFrameType', 1))}</rehearsalMarkFrameType>",
        f"    <rehearsalMarkFrameWidth>{float(style_spec.get('rehearsalMarkFrameWidth', 0.16)):.2f}</rehearsalMarkFrameWidth>",
        f"    <rehearsalMarkFrameRound>{int(style_spec.get('rehearsalMarkFrameRound', 0))}</rehearsalMarkFrameRound>",
        f"    <staffDistance>{float(style_spec.get('staffDistance', 6.5)):.2f}</staffDistance>",
        f"    <minSystemDistance>{float(style_spec.get('minSystemDistance', 8.5)):.2f}</minSystemDistance>",
    ]

    # Role-split text fonts (excluding figuredBassFontFace)
    for k in TITLE_FONT_KEYS:
        lines.append(f"    <{k}>{t_esc}</{k}>")
    for k in BODY_FONT_KEYS:
        lines.append(f"    <{k}>{b_esc}</{k}>")
    for k in UTILITY_FONT_KEYS:
        lines.append(f"    <{k}>{u_esc}</{k}>")

    lines.append("  </Style>")
    lines.append("</museScore>")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Batch Job JSON + PNG Output Discovery & White-BG Flattening
# ---------------------------------------------------------------------------

def build_batch_jobs_json(job_entries: Sequence[Dict[str, Any]]) -> str:
    """Build MuseScore 4 ``-j`` JSON job file payload."""
    normalized = []
    for entry in job_entries:
        in_path = str(entry["in"])
        outs = [str(o) for o in entry["out"]]
        normalized.append({"in": in_path, "out": outs})
    return json.dumps(normalized, indent=2)


def _page_sort_key(path: Path, stem: str) -> Tuple[int, str]:
    name_stem = path.stem
    if name_stem == stem:
        return (1, path.name)
    prefix = f"{stem}-"
    if name_stem.startswith(prefix):
        tail = name_stem[len(prefix) :]
        if tail.isdigit():
            return (int(tail), path.name)
    return (10**9, path.name)


def collect_rendered_pngs_for_stem(out_dir: Path, stem: str) -> List[Path]:
    """Return numerically ordered PNG pages produced by MuseScore for a given stem."""
    found: List[Path] = []
    prefix = f"{stem}-"
    for p in out_dir.iterdir():
        if not p.is_file() or p.suffix.lower() != ".png":
            continue
        if p.name.endswith(".tmp.png"):
            continue
        ps = p.stem
        if ps == stem or (ps.startswith(prefix) and ps[len(prefix) :].isdigit()):
            found.append(p)
    found.sort(key=lambda p: _page_sort_key(p, stem))
    return found


def flatten_png_to_white_rgb(png_path: Path) -> Tuple[int, int]:
    """Flatten any RGBA/LA/P PNG onto pure white RGB (255, 255, 255) atomically."""
    with Image.open(png_path) as im:
        if im.mode == "RGB":
            return im.size
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        size = bg.size
        tmp_path = png_path.with_suffix(".tmp.png")
        bg.save(tmp_path, format="PNG", compress_level=1)
    os.replace(tmp_path, png_path)
    return size


# ---------------------------------------------------------------------------
# Windows Process Guard: Win32 Job Object + taskkill /F /T /PID
# ---------------------------------------------------------------------------

class _Win32JobGuard:
    """Best-effort Win32 Job Object with KILL_ON_JOB_CLOSE for leak-free subprocesses."""

    def __init__(self) -> None:
        self._handle: Optional[int] = None
        if os.name != "nt":
            return
        try:
            kernel32 = ctypes.windll.kernel32
            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return

            class _IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            JOB_OBJECT_EXTENDED_LIMIT_INFO_CLASS = 9
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = kernel32.SetInformationJobObject(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFO_CLASS,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if ok:
                self._handle = int(job)
            else:
                kernel32.CloseHandle(job)
        except Exception:
            self._handle = None

    def assign_pid(self, pid: int) -> bool:
        if not self._handle or os.name != "nt":
            return False
        try:
            PROCESS_SET_QUOTA = 0x0100
            PROCESS_TERMINATE = 0x0001
            kernel32 = ctypes.windll.kernel32
            proc_h = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, int(pid))
            if not proc_h:
                return False
            try:
                return bool(kernel32.AssignProcessToJobObject(self._handle, proc_h))
            finally:
                kernel32.CloseHandle(proc_h)
        except Exception:
            return False

    def close(self) -> None:
        if self._handle and os.name == "nt":
            try:
                ctypes.windll.kernel32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None

    def __enter__(self) -> "_Win32JobGuard":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _force_kill_process_tree(proc: subprocess.Popen[bytes]) -> None:
    """Terminate a hung MuseScore process tree reliably on Windows or POSIX."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=10.0,
            )
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=5.0)
    except Exception:
        pass


def _run_musescore_batch_subprocess(
    cmd: Sequence[str],
    env: Dict[str, str],
    timeout_sec: float,
) -> Tuple[int, bool]:
    """Run MuseScore with Win32 Job Object + hard taskkill /F /T /PID timeout guard."""
    with _Win32JobGuard() as job_guard:
        proc = subprocess.Popen(
            list(cmd),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        job_guard.assign_pid(proc.pid)
        timed_out = False
        try:
            _, _ = proc.communicate(timeout=max(5.0, float(timeout_sec)))
        except subprocess.TimeoutExpired:
            timed_out = True
            _force_kill_process_tree(proc)
        except Exception:
            _force_kill_process_tree(proc)
            raise
        rc = proc.returncode if proc.returncode is not None else -1
        return rc, timed_out


# ---------------------------------------------------------------------------
# Public Batched JIT Renderer API
# ---------------------------------------------------------------------------

def _normalize_item(item: Union[str, Path, Dict[str, Any]], idx: int) -> Dict[str, Any]:
    if isinstance(item, (str, Path)):
        p = Path(item)
        return {
            "path": p,
            "stem": f"{p.stem}_{idx:04d}",
            "work_id": p.stem,
            "raw": {"path": str(p)},
        }
    p = Path(item["path"])
    raw_stem = str(item.get("stem") or f"{p.stem}_{idx:04d}")
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_stem).strip("_") or f"score_{idx:04d}"
    return {
        "path": p,
        "stem": safe_stem,
        "work_id": str(item.get("work_id") or p.stem),
        "raw": item,
    }


def render_batch_musescore(
    items: Sequence[Union[str, Path, Dict[str, Any]]],
    seed: int,
    out_dir: Union[str, Path],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    musescore_bin: Optional[Union[str, Path]] = None,
    dpi: Optional[int] = None,
    dpi_range: Tuple[int, int] = DEFAULT_DPI_RANGE,
    archetype: Optional[str] = None,
    export_musicxml: bool = False,
    timeout_sec: float = 120.0,
    fonts_root: Union[str, Path] = DEFAULT_FONTS_10X_DIR,
) -> List[Dict[str, Any]]:
    """Render a batch of symbolic scores via MuseScore 4.70 ``-j`` micro-batching.

    Args:
        items: Sequence of score paths or catalog dicts (``{"path": ..., "stem": ...}``).
        seed: Deterministic integer seed for publisher archetype, fonts, weights, and DPI.
        out_dir: Output directory where flattened RGB PNG pages will be written.
        batch_size: Max items per single MuseScore ``-j`` launch (default 12).
        musescore_bin: Optional explicit path to ``MuseScore4.exe``.
        dpi: Optional fixed export DPI; if None, sampled in ``dpi_range`` (default 200..300).
        dpi_range: Inclusive ``(lo, hi)`` DPI bounds when ``dpi`` is None.
        archetype: Optional fixed publisher archetype name (one of ``PUBLISHER_ARCHETYPES``).
        export_musicxml: Also export engraved ``.musicxml`` alongside PNGs if True.
        timeout_sec: Hard timeout per micro-batch before ``taskkill /F /T /PID``.
        fonts_root: Root of staged 10x font directory (default ``D:\\tmp\\fonts_10x``).

    Returns:
        List of per-item result dicts containing ``stem``, ``work_id``, ``source_path``,
        ``pages`` (list of RGB PNG paths), ``page_sizes`` (list of ``(w, h)``),
        ``musicxml_path`` (optional), ``dpi``, ``style`` (archetype + weights),
        ``hide_empty_staves_sanitized``, ``batch_ms``, ``ms_per_page``, and ``ok``.
    """
    if not items:
        return []

    ms_bin = find_musescore_binary(musescore_bin)
    if ms_bin is None:
        raise FileNotFoundError("MuseScore 4 binary not found (pass musescore_bin=...)")

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    catalog = load_staged_font_catalog(str(fonts_root))

    norm_items = [_normalize_item(it, i) for i, it in enumerate(items)]
    b_size = max(1, int(batch_size))
    all_results: List[Dict[str, Any]] = []

    for batch_idx in range(0, len(norm_items), b_size):
        chunk = norm_items[batch_idx : batch_idx + b_size]
        batch_seed = (int(seed) * 1000003 + batch_idx * 9176) & 0xFFFFFFFF
        rng = random.Random(batch_seed)

        if dpi is not None:
            batch_dpi = int(dpi)
        else:
            lo, hi = int(dpi_range[0]), int(dpi_range[1])
            cands = [d for d in DEFAULT_DPI_BUCKETS if lo <= d <= hi]
            batch_dpi = rng.choice(cands) if cands else rng.randint(min(lo, hi), max(lo, hi))

        style_spec = sample_publisher_style(
            seed=batch_seed,
            archetype=archetype,
            fonts_root=fonts_root,
        )
        mss_xml = build_style_mss_xml(style_spec)

        shard_root = Path(
            tempfile.mkdtemp(prefix=f"jit-ms-{os.getpid()}-{uuid.uuid4().hex[:8]}-")
        )
        try:
            tmp_shard = shard_root / "tmp"
            inputs_dir = shard_root / "inputs"
            tmp_shard.mkdir(parents=True, exist_ok=True)
            inputs_dir.mkdir(parents=True, exist_ok=True)

            mss_path = shard_root / f"style_{style_spec['archetype']}.mss"
            mss_path.write_text(mss_xml, encoding="utf-8")

            job_entries: List[Dict[str, Any]] = []
            prepared: List[Dict[str, Any]] = []

            for item in chunk:
                src = item["path"]
                stem = item["stem"]
                if not src.is_file():
                    prepared.append({
                        **item,
                        "valid": False,
                        "sanitized": False,
                        "musicxml_out": None,
                    })
                    continue

                # Clear any pre-existing PNGs for this stem
                for old in collect_rendered_pngs_for_stem(out_path, stem):
                    try:
                        old.unlink()
                    except OSError:
                        pass

                san_path, was_sanitized = sanitize_score_hide_empty_staves(src, inputs_dir, stem)
                png_target = out_path / f"{stem}.png"
                outs = [str(png_target)]
                mxl_target: Optional[Path] = None
                if export_musicxml:
                    mxl_target = out_path / f"{stem}.musicxml"
                    outs.append(str(mxl_target))

                job_entries.append({"in": str(san_path.resolve()), "out": outs})
                prepared.append({
                    **item,
                    "valid": True,
                    "sanitized": was_sanitized,
                    "musicxml_out": mxl_target,
                })

            batch_t0 = time.perf_counter()
            rc = 0
            timed_out = False

            if job_entries:
                jobs_json_path = shard_root / "jobs.json"
                jobs_json_path.write_text(build_batch_jobs_json(job_entries), encoding="utf-8")

                env = os.environ.copy()
                # CRITICAL Windows rule: NEVER set QT_QPA_PLATFORM=offscreen
                env.pop("QT_QPA_PLATFORM", None)
                env["TEMP"] = str(tmp_shard)
                env["TMP"] = str(tmp_shard)
                if catalog.get("external_smufl_ready") and catalog.get("smufl_staging_dir"):
                    env["LocalAppData"] = str(catalog["smufl_staging_dir"])

                cmd = [
                    str(ms_bin),
                    "-F",
                    "-f",
                    "-r",
                    str(batch_dpi),
                    "-S",
                    str(mss_path),
                    "-j",
                    str(jobs_json_path),
                ]
                rc, timed_out = _run_musescore_batch_subprocess(
                    cmd=cmd,
                    env=env,
                    timeout_sec=timeout_sec,
                )

            batch_ms = (time.perf_counter() - batch_t0) * 1000.0

            # Discover & flatten rendered PNGs to pure white RGB
            batch_results: List[Dict[str, Any]] = []
            total_pages_in_batch = 0
            micro_v6 = build_musescore_micro_v6(style_spec)

            for pitem in prepared:
                item_meta = {
                    "engraver": "musescore",
                    "archetype": style_spec["archetype"],
                    "music_font": style_spec["music_font"],
                    "dpi": batch_dpi,
                    "micro_v6": dict(micro_v6),
                }
                if not pitem["valid"] or timed_out or rc != 0:
                    batch_results.append({
                        "ok": False,
                        "stem": pitem["stem"],
                        "work_id": pitem["work_id"],
                        "source_path": str(pitem["path"]),
                        "pages": [],
                        "page_sizes": [],
                        "musicxml_path": None,
                        "dpi": batch_dpi,
                        "style": style_spec,
                        "meta": item_meta,
                        "hide_empty_staves_sanitized": pitem["sanitized"],
                        "timed_out": timed_out,
                        "returncode": rc,
                        "batch_ms": round(batch_ms, 2),
                        "ms_per_page": None,
                    })
                    continue

                pngs = collect_rendered_pngs_for_stem(out_path, pitem["stem"])
                sizes: List[Tuple[int, int]] = []
                for png in pngs:
                    sizes.append(flatten_png_to_white_rgb(png))
                total_pages_in_batch += len(pngs)

                mxl_p = pitem["musicxml_out"]
                mxl_str = str(mxl_p) if (mxl_p is not None and mxl_p.is_file()) else None

                batch_results.append({
                    "ok": len(pngs) > 0,
                    "stem": pitem["stem"],
                    "work_id": pitem["work_id"],
                    "source_path": str(pitem["path"]),
                    "pages": [str(p) for p in pngs],
                    "page_sizes": sizes,
                    "musicxml_path": mxl_str,
                    "dpi": batch_dpi,
                    "style": style_spec,
                    "meta": item_meta,
                    "hide_empty_staves_sanitized": pitem["sanitized"],
                    "timed_out": timed_out,
                    "returncode": rc,
                    "batch_ms": round(batch_ms, 2),
                    "ms_per_page": None,
                })

            if total_pages_in_batch > 0:
                ms_per_page = round(batch_ms / total_pages_in_batch, 2)
                for r in batch_results:
                    if r["ok"]:
                        r["ms_per_page"] = ms_per_page

            all_results.extend(batch_results)
        finally:
            shutil.rmtree(shard_root, ignore_errors=True)

    return all_results

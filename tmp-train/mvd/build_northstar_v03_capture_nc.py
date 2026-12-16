#!/usr/bin/env python3
"""Build the OMR-NorthStar v0.3 Capture, Multi-Engraver CDR & Hard-Confounder NC staging pack.

Strictly CPU-only (CUDA_VISIBLE_DEVICES=""), zero bytes written to C:
(all temp/cache files redirected to D:\\tmp\\rerender_full\\tmp).
NEVER mutates D:\\tmp\\northstar-eval-pack-v0.1 or D:\\tmp\\northstar-eval-pack-v0.2.

Outputs into D:\\tmp\\northstar-eval-pack-v0.3\\staging_capture_nc\\:
  - images/           : generated/copied PNG (clean) and JPEG (photo/banked) pages
  - gt/               : self-contained MusicXML ground truth + empty_gt.musicxml
  - params/           : archived photo-degrade *_params.json telemetry
  - manifest_part.json: NorthStar schema v1.0.0 manifest (validated via omr_northstar)
  - validation_report.json: full quota, measurement, oracle, and zero-contamination report

Composition (72 total pages):
  1. NC-v0.3 (20 pages):
       - 50/50 clean PNG / photo JPEG (photo-degrade --cpu, q in [40, 92])
       - 40% landscape (8/20 >= 30%)
       - 6 blank staves (30% <= 35%), 6 prose/titles (30% <= 35%),
         8 hard confounders (40% >= 30%: lined/grid notebooks, chord-diagram/lyric-only,
         tables/diagrams, hand-ruled aged blank staves, unreadable glare/blur)
  2. Multi-Engraver Protocol-B CDR (28 pages across 7 engravers, 4 each = 14.3% <= 15% cap):
       - Verovio, MuseScore 4, LilyPond, OSMD (4 shared v0.2 anchor works, CC0-1.0)
       - Dorico, Finale, Sibelius (4 shared zenodo:8305206 scorewriter-comparison works, CC-BY-4.0)
       - 0 DoReMi, 100% commercial-clean (CC0-1.0 / PDM-1.0 / CC-BY-4.0)
  3. Varied-Severity RWP & ALS (24 pages: 12 RWP + 12 ALS):
       - Real JPEG compression (photo-degrade --cpu, q in [40, 92])
       - 33.3% landscape (8/24 >= 30%)
       - Measured (non-constant) staff_space_px, geometry, photometry, optics_codec,
         and capture_artifacts tags (glare, gutter, keystone, shadows, low_dpi, ...)
"""

from __future__ import annotations

import os

# Strictly CPU-only and redirect all temp files to D: before importing anything else
os.environ["CUDA_VISIBLE_DEVICES"] = ""
TEMP_ROOT = r"D:\tmp\rerender_full\tmp"
os.makedirs(TEMP_ROOT, exist_ok=True)
os.environ["TEMP"] = TEMP_ROOT
os.environ["TMP"] = TEMP_ROOT

import argparse
import collections
import glob
import hashlib
import io
import json
import math
import pathlib
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import resvg_py
import verovio
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
NORTHSTAR_REPO = pathlib.Path(r"C:\Users\grego\projects\omr-northstar")
V02_MANIFEST = pathlib.Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json")
OUT_ROOT = pathlib.Path(r"D:\tmp\northstar-eval-pack-v0.3\staging_capture_nc")

SCORE_RENDER_EXE = REPO_ROOT / "data-gen" / "score-render" / "target" / "release" / "score-render.exe"
PHOTO_DEGRADE_EXE = REPO_ROOT / "data-gen" / "photo-degrade" / "target" / "release" / "photo-degrade.exe"
MUSESCORE_EXE = pathlib.Path(r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe")
LILYPOND_BIN_DIR = pathlib.Path(
    r"C:\Users\grego\AppData\Local\Microsoft\WinGet\Packages"
    r"\LilyPond.LilyPond_Microsoft.Winget.Source_8wekyb3d8bbwe\lilypond-2.24.4\bin"
)
OSMD_RUNNER_MJS = pathlib.Path(r"D:\tmp\osmd-runner\render_osmd_batch.mjs")
PRE_ENGRAVED_ROOT = pathlib.Path(r"D:\tmp\hw_scale_100x\pre_engraved")

ACTIVE_TRAIN_MANIFEST_PATTERNS: Tuple[str, ...] = (
    r"D:\tmp\uni_fullpage_*.jsonl",
    r"D:\tmp\uni_fullpage_iter16*.jsonl",
    r"D:\tmp\uni_fullpage_commercial_clean.jsonl",
    r"D:\tmp\hw_scale_100x\pre_engraved\**\manifest.jsonl",
    r"D:\tmp\hw_scale_100x\unified_*.jsonl",
    r"D:\tmp\iter*\manifest*.jsonl",
    r"D:\tmp\iter19_bekern_full\manifest_bekern_full_text.jsonl",
    r"D:\tmp\colab-iter*\manifest*.jsonl",
    r"D:\tmp\colab-iter19\manifest_real_hw_gold_*.jsonl",
    r"D:\tmp\hw_gold_harvest_v*\manifest_gold_promoted*.jsonl",
    r"D:\tmp\hw_gold_harvest_v2\manifest_gold_promoted*.jsonl",
    r"D:\tmp\hw_gold_harvest_v3\manifest_gold_promoted*.jsonl",
    r"D:\tmp\hw_gold_harvest_v4\manifest_gold_promoted*.jsonl",
    r"D:\tmp\hw_gold_harvest_v5\manifest_gold_promoted*.jsonl",
    r"D:\tmp\hw_gold_harvest_v6\manifest_gold_promoted*.jsonl",
    r"D:\tmp\rism-gold-modelfree-iter16\manifest.jsonl",
    r"D:\tmp\real-hw-pseudolabels*\manifest_real_hw_pseudo.jsonl",
)


def discover_active_train_manifests() -> Tuple[pathlib.Path, ...]:
    paths: List[pathlib.Path] = []
    seen: Set[str] = set()
    for pat in ACTIVE_TRAIN_MANIFEST_PATTERNS:
        for hit in sorted(glob.glob(pat, recursive=True)):
            norm = os.path.normpath(hit).lower()
            if norm not in seen and os.path.isfile(hit):
                seen.add(norm)
                paths.append(pathlib.Path(hit))
    return tuple(paths)


ACTIVE_TRAIN_MANIFESTS: Tuple[pathlib.Path, ...] = discover_active_train_manifests()

EMPTY_VALID_MUSICXML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<score-partwise version="3.1">\n'
    '  <part-list><score-part id="P1"><part-name>Empty</part-name></score-part></part-list>\n'
    '  <part id="P1"/>\n'
    "</score-partwise>\n"
)

WINDOWS_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\times.ttf",
    r"C:\Windows\Fonts\timesi.ttf",
    r"C:\Windows\Fonts\timesbd.ttf",
    r"C:\Windows\Fonts\georgia.ttf",
    r"C:\Windows\Fonts\georgiab.ttf",
    r"C:\Windows\Fonts\cambria.ttc",
    r"C:\Windows\Fonts\pala.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\cour.ttf",
    r"C:\Windows\Fonts\courbd.ttf",
]

# ---------------------------------------------------------------------------
# Universal, model-agnostic VARIANCE.md v5/v6.4 multi-renderer & degradation helpers
# ---------------------------------------------------------------------------

VALID_DEGRADATION_SCHEMES: Tuple[str, ...] = ("legacy", "variance_v5")
MULTI_RENDERER_BACKENDS: Tuple[str, ...] = ("verovio", "lilypond", "musescore4")

# 4 canonical DPI buckets (VARIANCE.md §4.1: dpi_115_145 strictly restricted to <=4 staves)
VARIANCE_DPI_BUCKETS: Tuple[Tuple[str, int, int, int], ...] = (
    ("dpi_115_145", 115, 145, 130),
    ("dpi_150_185", 150, 185, 170),
    ("dpi_190_240", 190, 240, 210),
    ("dpi_250_300", 250, 300, 275),
)

VEROVIO_EVAL_FONTS: Tuple[str, ...] = (
    "Leipzig",
    "Bravura",
    "Petaluma",
    "Gootville",
    "Leland",
)

MUSESCORE_EVAL_FONTS: Tuple[str, ...] = (
    "Leland",
    "Bravura",
    "Edwin",
    "Gootville",
    "Finale Maestro",
    "MuseJazz",
    "Gonville",
    "Sebastiano",
    "Finale Broadway",
    "Petaluma",
)

MUSESCORE_EVAL_TEXT_FONTS: Tuple[str, ...] = (
    "Edwin",
    "Georgia",
    "Times New Roman",
    "Palatino Linotype",
    "Arial",
    "Calibri",
    "Cambria",
    "Garamond",
)

LILYPOND_EVAL_FONTS: Tuple[str, ...] = ("Emmentaler",)

# Challenging, model-agnostic v6.4 engraving-layer style presets (M0-M10 / E1-E10 / G1-G7)
# Designed to stress-test ANY OMR system with OOD engraving/layout/print-tech geometry.
# Strictly GT-invariant: zero empty-staff hiding, zero content mutation.

# Page size specs in mm for MuseScore 4 .mss generation
MUSESCORE_PAGE_SIZES_MM: Dict[str, Tuple[float, float]] = {
    "a4": (210.0, 297.0),
    "a4_land": (297.0, 210.0),
    "a5": (148.0, 210.0),
    "a5_land": (210.0, 148.0),
    "b4": (250.0, 353.0),
    "folio": (240.0, 355.0),
    "letter": (215.9, 279.4),
    "letter_land": (279.4, 215.9),
    "octavo": (171.0, 267.0),
}

# Print-tech SVG emulator -> omr-northstar page_metadata.schema.json print_technology enum
_SVG_PRINT_TECH_TO_SCHEMA: Dict[str, str] = {
    "clean_vector": "digital_vector",
    "intaglio_plate": "pewter_copper_plate",
    "offset_litho": "offset_litho",
    "letterpress_punch": "letterpress",
    "breitkopf_mosaic_type": "movable_type",
    "vintage_photocopy_stroke": "photocopy_xerox",
    "photolitho_pocket_reduce": "offset_litho",
    "studio_copyist_heavy": "digital_vector",
}

# Dedicated M0 Tuplet Style Matrix covering ALL concrete M0 variants across
# MusicXML <tuplet>, Verovio + jit_svg_perturb, LilyPond \layout, and MuseScore .mss.
M0_TUPLET_STYLE_MATRIX: Tuple[Dict[str, Any], ...] = (
    {
        "tuplet_variant_id": "bare_beamed_italic",
        "schema_tuplet_style": "bare_beamed",
        "style_tags": (
            "M0_tuplet_bare_beamed",
            "M0_tuplet_italic_digit",
            "M0_tuplet_angled_beam",
        ),
        "musicxml_tuplet": {
            "bracket_mode": "never_on_beamed",
            "num_mode": "actual",
            "placement_mode": "auto",
            "simile_drop": False,
        },
        "verovio_opts": {
            "tupletNumHead": False,
            "tupletAngledOnBeams": True,
            "tupletBracketThickness": 0.16,
        },
        "svg_tuplet_hint": {
            "bracket_shape": "headless_or_bare",
            "digit_style": "italic",
            "erase_bg": False,
            "thickness_mult": 0.80,
        },
        "lilypond_voice_overrides": (
            "\\override TupletBracket.bracket-visibility = ##f",
            "\\override TupletBracket.tuplet-slur = ##f",
            "\\override TupletNumber.font-shape = #'italic",
            "\\override TupletBracket.thickness = #1.2",
        ),
        "musescore_style": {
            "tupletBracketType": 2,
            "tupletNumberType": 0,
            "tupletDirection": 0,
            "tupletOutOfStaff": 0,
            "tupletStemLeftDistance": 0.40,
            "tupletStemRightDistance": 0.40,
            "tupletBracketHookHeight": 0.50,
            "tupletFontStyle": 2,
            "tupletSlope": 1,
            "tupletMaxSlope": 0.50,
        },
    },
    {
        "tuplet_variant_id": "square_bracket_forced_roman",
        "schema_tuplet_style": "square_bracket",
        "style_tags": (
            "M0_tuplet_square_bracket",
            "M0_tuplet_bracket_forced",
            "M0_tuplet_roman_digit",
            "M0_tuplet_flat_slope",
        ),
        "musicxml_tuplet": {
            "bracket_mode": "always",
            "num_mode": "actual",
            "placement_mode": "above",
            "simile_drop": False,
        },
        "verovio_opts": {
            "tupletNumHead": True,
            "tupletAngledOnBeams": False,
            "tupletBracketThickness": 0.24,
        },
        "svg_tuplet_hint": {
            "bracket_shape": "keep_straight",
            "digit_style": "roman",
            "erase_bg": False,
            "thickness_mult": 1.20,
        },
        "lilypond_voice_overrides": (
            "\\override TupletBracket.bracket-visibility = ##t",
            "\\override TupletBracket.tuplet-slur = ##f",
            "\\override TupletBracket.direction = #UP",
            "\\override TupletNumber.font-shape = #'upright",
            "\\override TupletBracket.thickness = #1.6",
        ),
        "musescore_style": {
            "tupletBracketType": 1,
            "tupletNumberType": 0,
            "tupletDirection": 1,
            "tupletOutOfStaff": 1,
            "tupletStemLeftDistance": 0.55,
            "tupletStemRightDistance": 0.55,
            "tupletBracketHookHeight": 0.85,
            "tupletFontStyle": 0,
            "tupletSlope": 0,
            "tupletMaxSlope": 0.0,
        },
    },
    {
        "tuplet_variant_id": "curved_slur_arc_below",
        "schema_tuplet_style": "curved_arc",
        "style_tags": (
            "M0_tuplet_curved_arc",
            "M0_tuplet_below_staff",
            "M0_tuplet_italic_digit",
        ),
        "musicxml_tuplet": {
            "bracket_mode": "curved",
            "num_mode": "actual",
            "placement_mode": "below",
            "simile_drop": False,
        },
        "verovio_opts": {
            "tupletNumHead": True,
            "tupletAngledOnBeams": True,
            "tupletBracketThickness": 0.20,
        },
        "svg_tuplet_hint": {
            "bracket_shape": "curved_slur_arc",
            "digit_style": "italic",
            "erase_bg": False,
            "thickness_mult": 1.00,
        },
        "lilypond_voice_overrides": (
            "\\override TupletBracket.bracket-visibility = ##t",
            "\\override TupletBracket.tuplet-slur = ##t",
            "\\override TupletBracket.direction = #DOWN",
            "\\override TupletNumber.font-shape = #'italic",
            "\\override TupletBracket.thickness = #1.4",
        ),
        "musescore_style": {
            "tupletBracketType": 1,
            "tupletNumberType": 0,
            "tupletDirection": 2,
            "tupletOutOfStaff": 1,
            "tupletStemLeftDistance": 0.45,
            "tupletStemRightDistance": 0.45,
            "tupletBracketHookHeight": 0.65,
            "tupletFontStyle": 2,
            "tupletSlope": 1,
            "tupletMaxSlope": 0.60,
        },
    },
    {
        "tuplet_variant_id": "unbroken_outer_bold_sans_erase_bg",
        "schema_tuplet_style": "unbroken_outer_digit",
        "style_tags": (
            "M0_tuplet_unbroken_outer_digit",
            "M0_tuplet_bold_sans_digit",
            "M0_tuplet_erase_bg",
            "M0_tuplet_thick_bracket",
            "erase_bg_whiteout",
        ),
        "musicxml_tuplet": {
            "bracket_mode": "always",
            "num_mode": "actual",
            "placement_mode": "above",
            "simile_drop": False,
        },
        "verovio_opts": {
            "tupletNumHead": False,
            "tupletAngledOnBeams": True,
            "tupletBracketThickness": 0.36,
        },
        "svg_tuplet_hint": {
            "bracket_shape": "unbroken_straight",
            "digit_style": "bold_sans",
            "erase_bg": True,
            "thickness_mult": 1.80,
        },
        "lilypond_voice_overrides": (
            "\\override TupletBracket.bracket-visibility = ##t",
            "\\override TupletBracket.tuplet-slur = ##f",
            "\\override TupletNumber.font-shape = #'upright",
            "\\override TupletNumber.font-series = #'bold",
            "\\override TupletBracket.thickness = #2.2",
        ),
        "musescore_style": {
            "tupletBracketType": 1,
            "tupletNumberType": 0,
            "tupletDirection": 1,
            "tupletOutOfStaff": 1,
            "tupletStemLeftDistance": 0.60,
            "tupletStemRightDistance": 0.60,
            "tupletBracketHookHeight": 1.00,
            "tupletFontStyle": 1,
            "tupletSlope": 1,
            "tupletMaxSlope": 0.35,
        },
    },
    {
        "tuplet_variant_id": "ratio_fraction_if_no_beam_thin",
        "schema_tuplet_style": "ratio_or_unit",
        "style_tags": (
            "M0_tuplet_ratio_fraction",
            "M0_tuplet_if_no_beam",
            "M0_tuplet_thin_bracket",
            "M0_tuplet_bold_italic_digit",
        ),
        "musicxml_tuplet": {
            "bracket_mode": "auto",
            "num_mode": "both",
            "placement_mode": "auto",
            "simile_drop": False,
        },
        "verovio_opts": {
            "tupletNumHead": True,
            "tupletAngledOnBeams": False,
            "tupletBracketThickness": 0.10,
        },
        "svg_tuplet_hint": {
            "bracket_shape": "keep_straight",
            "digit_style": "bold_italic",
            "erase_bg": False,
            "thickness_mult": 0.45,
        },
        "lilypond_voice_overrides": (
            "\\override TupletBracket.bracket-visibility = #'if-no-beam",
            "\\override TupletNumber.text = #tuplet-number::calc-fraction-text",
            "\\override TupletNumber.font-shape = #'italic",
            "\\override TupletBracket.thickness = #0.9",
        ),
        "musescore_style": {
            "tupletBracketType": 0,
            "tupletNumberType": 1,
            "tupletDirection": 0,
            "tupletOutOfStaff": 1,
            "tupletStemLeftDistance": 0.50,
            "tupletStemRightDistance": 0.50,
            "tupletBracketHookHeight": 0.70,
            "tupletFontStyle": 3,
            "tupletSlope": 1,
            "tupletMaxSlope": 0.40,
        },
    },
    {
        "tuplet_variant_id": "ratio_with_note_unit_forced",
        "schema_tuplet_style": "ratio_or_unit",
        "style_tags": (
            "M0_tuplet_ratio_unit",
            "M0_tuplet_bracket_forced",
            "M0_tuplet_roman_digit",
            "M0_tuplet_erase_bg",
        ),
        "musicxml_tuplet": {
            "bracket_mode": "always",
            "num_mode": "both_type",
            "placement_mode": "above",
            "simile_drop": False,
        },
        "verovio_opts": {
            "tupletNumHead": False,
            "tupletAngledOnBeams": True,
            "tupletBracketThickness": 0.22,
        },
        "svg_tuplet_hint": {
            "bracket_shape": "keep_straight",
            "digit_style": "roman",
            "erase_bg": True,
            "thickness_mult": 1.10,
        },
        "lilypond_voice_overrides": (
            "\\override TupletBracket.bracket-visibility = ##t",
            "\\override TupletNumber.text = #(tuplet-number::append-note-wrapper tuplet-number::calc-fraction-text (ly:make-duration 3 0))",
            "\\override TupletNumber.font-shape = #'upright",
            "\\override TupletBracket.thickness = #1.5",
        ),
        "musescore_style": {
            "tupletBracketType": 1,
            "tupletNumberType": 1,
            "tupletDirection": 1,
            "tupletOutOfStaff": 1,
            "tupletStemLeftDistance": 0.50,
            "tupletStemRightDistance": 0.50,
            "tupletBracketHookHeight": 0.80,
            "tupletFontStyle": 0,
            "tupletSlope": 1,
            "tupletMaxSlope": 0.50,
        },
    },
    {
        "tuplet_variant_id": "simile_dropped_beamed_triplets",
        "schema_tuplet_style": "mixed",
        "style_tags": (
            "M0_tuplet_simile_drop",
            "M0_tuplet_bare_beamed",
            "M0_tuplet_if_no_beam",
        ),
        "musicxml_tuplet": {
            "bracket_mode": "never_on_beamed",
            "num_mode": "actual",
            "placement_mode": "auto",
            "simile_drop": True,
        },
        "verovio_opts": {
            "tupletNumHead": False,
            "tupletAngledOnBeams": True,
            "tupletBracketThickness": 0.14,
        },
        "svg_tuplet_hint": {
            "bracket_shape": "headless_or_bare",
            "digit_style": "italic",
            "erase_bg": False,
            "thickness_mult": 0.70,
        },
        "lilypond_voice_overrides": (
            "\\override TupletBracket.bracket-visibility = #'if-no-beam",
            "\\override TupletBracket.direction = #DOWN",
            "\\override TupletNumber.font-shape = #'italic",
            "\\override TupletBracket.thickness = #1.1",
        ),
        "musescore_style": {
            "tupletBracketType": 2,
            "tupletNumberType": 2,
            "tupletDirection": 2,
            "tupletOutOfStaff": 0,
            "tupletStemLeftDistance": 0.35,
            "tupletStemRightDistance": 0.35,
            "tupletBracketHookHeight": 0.50,
            "tupletFontStyle": 2,
            "tupletSlope": 1,
            "tupletMaxSlope": 0.50,
        },
    },
)

# Dedicated M1-M10 Engraving Style Presets covering ALL previously-untouched
# VARIANCE.md v6.4 M1-M10 parameters across Verovio, LilyPond (\Score/\Staff/\Voice/\paper),
# and MuseScore 4 (.mss).
M1_M10_ENGRAVING_STYLE_PRESETS: Tuple[Dict[str, Any], ...] = (
    {
        "preset_id": "compact_pocket_urtext",
        "default_tuplet_idx": 0,
        "schema_fields": {
            "beam_stem_style": "standard",
            "barline_bracket_style": "standard",
            "multirest_style": "h_bar_modern",
            "clef_key_variant": "standard",
            "spacing_regime": "cramped_tutti",
        },
        "v64_style_tags": (
            "E1_rastral_compact",
            "G2_cramped_spacing",
            "M1_beam_damped",
            "M1_subdivide_beams",
            "M2_slur_symmetric",
            "M3_key_cancel_on",
            "M5_accid_tight_margin",
            "M6_dynam_single_glyphs",
            "M7_grace_compact",
            "M7_pedal_bracket",
            "M10_mnum_every_bar",
            "M10_ledger_compact",
            "G7_print_tech_photolitho_pocket",
        ),
        "svg_print_tech": "photolitho_pocket_reduce",
        "verovio_opts": {
            "beamMaxSlope": 10,
            "beamFrenchStyle": False,
            "slurCurveFactor": 1.05,
            "slurSymmetry": 0.75,
            "hairpinSize": 2.6,
            "multiRestStyle": "block",
            "repeatEndingLineThickness": 0.14,
            "leftMarginAccid": 0.45,
            "rightMarginAccid": 0.35,
            "staccatoCenter": False,
            "dynamSingleGlyphs": True,
            "octaveAlternativeSymbols": False,
            "graceFactor": 0.58,
            "pedalStyle": "line",
            "mnumInterval": 1,
            "systemDivider": "none",
            "spacingLinear": 0.22,
            "spacingNonLinear": 0.52,
            "spacingStaff": 10,
            "staffLineWidth": 0.14,
            "stemWidth": 0.11,
            "ledgerLineExtension": 0.36,
        },
        "lilypond_staff_size": 13.5,
        "lilypond_paper_overrides": (
            "ragged-bottom = ##f",
        ),
        "lilypond_score_overrides": (
            "barNumberVisibility = #(every-nth-bar-number-visible 1)",
            "\\override BarNumber.break-visibility = ##(#f #t #t)",
            "rehearsalMarkFormatter = #format-mark-box-letters",
            "\\override VoltaBracket.thickness = #1.4",
        ),
        "lilypond_staff_overrides": (
            "printKeyCancellation = ##t",
            "clefTranspositionStyle = #'default",
            "extraNatural = ##t",
            "pedalSustainStyle = #'bracket",
            "\\override LedgerLineSpanner.length-fraction = #0.38",
        ),
        "lilypond_voice_overrides": (
            "\\override Beam.damping = #2.2",
            "subdivideBeams = ##t",
            "\\override Stem.stemlet-length = #0.75",
            "\\override Slur.thickness = #1.1",
            "\\override Tie.thickness = #1.1",
            "\\override Hairpin.height = #0.55",
            "\\override MultiMeasureRest.expand-limit = #1",
            "\\override Script.toward-stem-shift = #0.0",
        ),
        "musescore_page_size": "a5",
        "musescore_text_font": "Georgia",
        "musescore_style": {
            "beamNoSlope": 0,
            "useStraightNoteFlags": 0,
            "tremoloStrokeStyle": 0,
            "slurMidWidth": 0.19,
            "slurEndWidth": 0.06,
            "tieMidWidth": 0.19,
            "tieEndWidth": 0.06,
            "hairpinHeight": 0.95,
            "hairpinLineWidth": 0.10,
            "repeatBarTips": 0,
            "keySigNaturals": 1,
            "oldStyleMultiMeasureRests": 0,
            "createMultiMeasureRests": 1,
            "minEmptyMeasures": 2,
            "voltaLineWidth": 0.11,
            "voltaHook": 1.60,
            "accidentalNoteDistance": 0.18,
            "accidentalDistance": 0.18,
            "dynamicsPlacement": 1,
            "dynamicsSize": 0.90,
            "ornamentStyle": 0,
            "graceNoteMag": 0.58,
            "pedalLineStyle": "solid",
            "pedalLineWidth": 0.12,
            "showMeasureNumber": 1,
            "measureNumberInterval": 1,
            "dividerLeft": 0,
            "dividerRight": 0,
            "rehearsalMarkFrameType": 1,
            "staffDistance": 5.20,
            "minSystemDistance": 7.50,
            "ledgerLineLength": 0.28,
            "ledgerLineWidth": 0.13,
        },
    },
    {
        "preset_id": "heavy_copyist_jazz",
        "default_tuplet_idx": 2,
        "schema_fields": {
            "beam_stem_style": "straight_flag",
            "barline_bracket_style": "winged_repeat",
            "multirest_style": "h_bar_with_range",
            "clef_key_variant": "standard",
            "spacing_regime": "standard",
        },
        "v64_style_tags": (
            "E1_stroke_heavy",
            "M1_beam_steep",
            "M1_straight_flags",
            "M1_tremolo_rect",
            "M2_hairpin_wide",
            "M3_winged_repeat_bar",
            "M3_numeric_meter",
            "M4_volta_thick",
            "M5_accid_whiteout",
            "M6_staccato_center",
            "M6_dynamics_above",
            "M7_grace_large",
            "M7_pedal_mixed",
            "M10_rehearsal_circle",
            "G7_print_tech_studio_copyist",
        ),
        "svg_print_tech": "studio_copyist_heavy",
        "verovio_opts": {
            "beamMaxSlope": 20,
            "beamFrenchStyle": False,
            "slurCurveFactor": 1.15,
            "slurSymmetry": 0.35,
            "hairpinSize": 3.8,
            "hairpinThickness": 0.26,
            "multiRestStyle": "block",
            "repeatEndingLineThickness": 0.26,
            "leftMarginAccid": 1.15,
            "rightMarginAccid": 0.70,
            "staccatoCenter": True,
            "dynamSingleGlyphs": False,
            "octaveAlternativeSymbols": True,
            "graceFactor": 0.74,
            "pedalStyle": "altpedstar",
            "mnumInterval": 4,
            "systemDivider": "left",
            "spacingLinear": 0.30,
            "spacingStaff": 12,
            "staffLineWidth": 0.18,
            "stemWidth": 0.15,
            "ledgerLineExtension": 0.68,
        },
        "lilypond_staff_size": 19.0,
        "lilypond_paper_overrides": (
            "ragged-bottom = ##t",
        ),
        "lilypond_score_overrides": (
            "barNumberVisibility = #(every-nth-bar-number-visible 4)",
            "rehearsalMarkFormatter = #format-mark-circle-letters",
            'startRepeatBarType = "[|:"',
            'endRepeatBarType = ":|]"',
            'doubleRepeatBarType = ":|][|:"',
            "\\override VoltaBracket.thickness = #2.1",
            "\\override VoltaBracket.edge-height = #'(2.4 . 2.4)",
        ),
        "lilypond_staff_overrides": (
            "\\numericTimeSignature",
            "printKeyCancellation = ##t",
            "clefTranspositionStyle = #'bracketed",
            "extraNatural = ##f",
            "pedalSustainStyle = #'mixed",
            "\\override Beam.beam-thickness = #0.58",
            "\\override Stem.thickness = #1.5",
            "\\override LedgerLineSpanner.length-fraction = #0.65",
        ),
        "lilypond_voice_overrides": (
            "\\override Beam.damping = #0.8",
            "\\override Flag.stencil = #modern-straight-flag",
            "\\override StemTremolo.style = #'rectangle",
            "\\override Slur.thickness = #1.6",
            "\\override Hairpin.height = #0.90",
            "\\override Accidental.whiteout = ##t",
            "\\override Script.toward-stem-shift = #0.5",
        ),
        "musescore_page_size": "a4_land",
        "musescore_text_font": "Arial",
        "musescore_style": {
            "beamNoSlope": 0,
            "useStraightNoteFlags": 1,
            "tremoloStrokeStyle": 1,
            "slurMidWidth": 0.26,
            "slurEndWidth": 0.09,
            "tieMidWidth": 0.26,
            "tieEndWidth": 0.09,
            "hairpinHeight": 1.55,
            "hairpinLineWidth": 0.18,
            "repeatBarTips": 1,
            "keySigNaturals": 0,
            "oldStyleMultiMeasureRests": 0,
            "createMultiMeasureRests": 1,
            "minEmptyMeasures": 2,
            "mmRestShowMeasureNumberRange": 1,
            "voltaLineWidth": 0.20,
            "voltaHook": 2.40,
            "accidentalNoteDistance": 0.34,
            "accidentalDistance": 0.32,
            "dynamicsPlacement": 0,
            "dynamicsSize": 1.20,
            "ornamentStyle": 0,
            "graceNoteMag": 0.74,
            "pedalLineStyle": "dashed",
            "pedalLineWidth": 0.20,
            "showMeasureNumber": 1,
            "measureNumberInterval": 4,
            "dividerLeft": 1,
            "dividerRight": 0,
            "rehearsalMarkFrameType": 2,
            "staffDistance": 7.50,
            "minSystemDistance": 10.50,
            "ledgerLineLength": 0.42,
            "ledgerLineWidth": 0.20,
        },
    },
    {
        "preset_id": "vintage_plate_french",
        "default_tuplet_idx": 4,
        "schema_fields": {
            "beam_stem_style": "french_beaming",
            "barline_bracket_style": "standard",
            "multirest_style": "church_rest_ladder",
            "clef_key_variant": "standard",
            "spacing_regime": "standard",
        },
        "v64_style_tags": (
            "E3_slur_high_shoulder",
            "M1_french_beaming",
            "M1_stemlet_rests",
            "M2_slur_dashed_editorial",
            "M3_clef_transp_paren",
            "M4_qrest_classical",
            "M4_church_multirest",
            "M5_extra_natural",
            "M6_baroque_ornament",
            "M7_pedal_text_ped",
            "M10_divider_left_right",
            "G7_print_tech_intaglio_plate",
        ),
        "svg_print_tech": "intaglio_plate",
        "verovio_opts": {
            "beamMaxSlope": 14,
            "beamFrenchStyle": True,
            "slurCurveFactor": 1.40,
            "slurSymmetry": 0.20,
            "multiRestStyle": "symbols",
            "repeatEndingLineThickness": 0.16,
            "leftMarginAccid": 0.90,
            "rightMarginAccid": 0.55,
            "staccatoCenter": False,
            "dynamSingleGlyphs": True,
            "octaveAlternativeSymbols": True,
            "graceFactor": 0.65,
            "pedalStyle": "pedstar",
            "mnumInterval": 5,
            "systemDivider": "left-right",
            "staffLineWidth": 0.13,
            "stemWidth": 0.13,
            "ledgerLineExtension": 0.52,
        },
        "lilypond_staff_size": 16.0,
        "lilypond_paper_overrides": (
            "system-separator-markup = \\slashSeparator",
            "ragged-bottom = ##f",
        ),
        "lilypond_score_overrides": (
            "barNumberVisibility = #(every-nth-bar-number-visible 5)",
            "rehearsalMarkFormatter = #format-mark-box-numbers",
            "\\override VoltaBracket.thickness = #1.6",
        ),
        "lilypond_staff_overrides": (
            "printKeyCancellation = ##t",
            "clefTranspositionStyle = #'parenthesized",
            "extraNatural = ##t",
            "pedalSustainStyle = #'text",
            "\\override LedgerLineSpanner.length-fraction = #0.50",
        ),
        "lilypond_voice_overrides": (
            "\\override Beam.french-beaming = ##t",
            "\\override Beam.damping = #1.3",
            "\\override Stem.stemlet-length = #0.85",
            "\\slurDashed",
            "\\override Slur.height-limit = #2.6",
            "\\override Rest.style = #'classical",
            "\\override MultiMeasureRest.expand-limit = #8",
            "\\override Script.toward-stem-shift = #1.0",
        ),
        "musescore_page_size": "b4",
        "musescore_text_font": "Times New Roman",
        "musescore_style": {
            "beamNoSlope": 0,
            "useStraightNoteFlags": 0,
            "tremoloStrokeStyle": 2,
            "slurMidWidth": 0.24,
            "slurEndWidth": 0.07,
            "tieMidWidth": 0.23,
            "tieEndWidth": 0.07,
            "hairpinHeight": 1.25,
            "hairpinLineWidth": 0.12,
            "repeatBarTips": 0,
            "keySigNaturals": 2,
            "oldStyleMultiMeasureRests": 1,
            "createMultiMeasureRests": 1,
            "minEmptyMeasures": 2,
            "voltaLineWidth": 0.14,
            "voltaHook": 2.00,
            "accidentalNoteDistance": 0.26,
            "accidentalDistance": 0.24,
            "dynamicsPlacement": 1,
            "dynamicsSize": 1.05,
            "ornamentStyle": 1,
            "graceNoteMag": 0.65,
            "pedalLineStyle": "dotted",
            "pedalLineWidth": 0.14,
            "showMeasureNumber": 1,
            "measureNumberInterval": 5,
            "dividerLeft": 1,
            "dividerRight": 1,
            "rehearsalMarkFrameType": 1,
            "staffDistance": 6.40,
            "minSystemDistance": 9.00,
            "ledgerLineLength": 0.34,
            "ledgerLineWidth": 0.16,
        },
    },
    {
        "preset_id": "breitkopf_mosaic_classic",
        "default_tuplet_idx": 1,
        "schema_fields": {
            "beam_stem_style": "standard",
            "barline_bracket_style": "standard",
            "multirest_style": "h_bar_modern",
            "clef_key_variant": "standard",
            "spacing_regime": "standard",
        },
        "v64_style_tags": (
            "E5_header_tight",
            "M1_subdivide_beams",
            "M2_slur_classic",
            "M3_numeric_meter",
            "M4_mmrest_hbar",
            "M5_accid_wide_margin",
            "M6_artic_toward_stem",
            "M7_grace_mid",
            "M10_mnum_every_5",
            "G7_print_tech_breitkopf_mosaic",
        ),
        "svg_print_tech": "breitkopf_mosaic_type",
        "verovio_opts": {
            "beamMaxSlope": 12,
            "beamFrenchStyle": False,
            "slurCurveFactor": 1.00,
            "slurSymmetry": 0.50,
            "multiRestStyle": "default",
            "repeatEndingLineThickness": 0.18,
            "leftMarginAccid": 1.35,
            "rightMarginAccid": 0.90,
            "staccatoCenter": False,
            "dynamSingleGlyphs": False,
            "octaveAlternativeSymbols": False,
            "graceFactor": 0.68,
            "pedalStyle": "pedstar",
            "mnumInterval": 5,
            "systemDivider": "none",
            "spacingLinear": 0.25,
            "staffLineWidth": 0.15,
            "stemWidth": 0.12,
            "ledgerLineExtension": 0.58,
        },
        "lilypond_staff_size": 17.5,
        "lilypond_paper_overrides": (
            "ragged-bottom = ##f",
        ),
        "lilypond_score_overrides": (
            "barNumberVisibility = #(every-nth-bar-number-visible 5)",
            "rehearsalMarkFormatter = #format-mark-letters",
            "\\override VoltaBracket.thickness = #1.5",
        ),
        "lilypond_staff_overrides": (
            "\\numericTimeSignature",
            "printKeyCancellation = ##t",
            "clefTranspositionStyle = #'default",
            "extraNatural = ##t",
            "pedalSustainStyle = #'text",
            "\\override LedgerLineSpanner.length-fraction = #0.54",
        ),
        "lilypond_voice_overrides": (
            "\\override Beam.damping = #1.5",
            "subdivideBeams = ##t",
            "\\override Slur.thickness = #1.2",
            "\\override Tie.thickness = #1.2",
            "\\override MultiMeasureRest.expand-limit = #1",
            "\\override Script.toward-stem-shift = #0.8",
        ),
        "musescore_page_size": "folio",
        "musescore_text_font": "Palatino Linotype",
        "musescore_style": {
            "beamNoSlope": 0,
            "useStraightNoteFlags": 0,
            "tremoloStrokeStyle": 0,
            "slurMidWidth": 0.22,
            "slurEndWidth": 0.07,
            "tieMidWidth": 0.22,
            "tieEndWidth": 0.07,
            "hairpinHeight": 1.20,
            "hairpinLineWidth": 0.12,
            "repeatBarTips": 0,
            "keySigNaturals": 1,
            "oldStyleMultiMeasureRests": 0,
            "createMultiMeasureRests": 1,
            "minEmptyMeasures": 2,
            "voltaLineWidth": 0.12,
            "voltaHook": 1.90,
            "accidentalNoteDistance": 0.36,
            "accidentalDistance": 0.34,
            "dynamicsPlacement": 1,
            "dynamicsSize": 1.00,
            "ornamentStyle": 1,
            "graceNoteMag": 0.68,
            "pedalLineStyle": "solid",
            "pedalLineWidth": 0.15,
            "showMeasureNumber": 1,
            "measureNumberInterval": 5,
            "dividerLeft": 0,
            "dividerRight": 0,
            "rehearsalMarkFrameType": 0,
            "staffDistance": 6.80,
            "minSystemDistance": 9.20,
            "ledgerLineLength": 0.36,
            "ledgerLineWidth": 0.16,
        },
    },
    {
        "preset_id": "crowded_romantic_dome",
        "default_tuplet_idx": 6,
        "schema_fields": {
            "beam_stem_style": "flat_beam",
            "barline_bracket_style": "dashed_editorial",
            "multirest_style": "church_rest_ladder",
            "clef_key_variant": "standard",
            "spacing_regime": "cramped_tutti",
        },
        "v64_style_tags": (
            "G3_crowded_touching",
            "E3_slur_dome",
            "M1_beam_flat",
            "M2_slur_dotted_editorial",
            "M4_church_multirest",
            "M5_accid_whiteout",
            "M6_staccato_center",
            "M7_grace_tiny",
            "M7_pedal_bracket",
            "M10_crowded_staff_dist",
            "G7_print_tech_offset_litho",
        ),
        "svg_print_tech": "offset_litho",
        "verovio_opts": {
            "beamMaxSlope": 0,
            "beamFrenchStyle": False,
            "slurCurveFactor": 0.80,
            "slurSymmetry": 0.90,
            "multiRestStyle": "symbols",
            "repeatEndingLineThickness": 0.22,
            "leftMarginAccid": 0.50,
            "rightMarginAccid": 0.30,
            "staccatoCenter": True,
            "dynamSingleGlyphs": True,
            "octaveAlternativeSymbols": False,
            "graceFactor": 0.55,
            "pedalStyle": "line",
            "mnumInterval": 0,
            "systemDivider": "left",
            "spacingLinear": 0.20,
            "spacingStaff": 8,
            "spacingSystem": 6,
            "staffLineWidth": 0.16,
            "ledgerLineExtension": 0.42,
        },
        "lilypond_staff_size": 15.0,
        "lilypond_paper_overrides": (
            "ragged-bottom = ##f",
            "system-separator-markup = \\slashSeparator",
        ),
        "lilypond_score_overrides": (
            "barNumberVisibility = #first-bar-number-invisible-save-broken-bars",
            "rehearsalMarkFormatter = #format-mark-box-letters",
            "\\override VoltaBracket.thickness = #1.8",
        ),
        "lilypond_staff_overrides": (
            "printKeyCancellation = ##t",
            "extraNatural = ##f",
            "pedalSustainStyle = #'bracket",
            "\\override VerticalAxisGroup.staff-staff-spacing.padding = #0.45",
            "\\override LedgerLineSpanner.length-fraction = #0.42",
        ),
        "lilypond_voice_overrides": (
            "\\override Beam.damping = #100000",
            "\\slurDotted",
            "\\override Slur.height-limit = #1.8",
            "\\override MultiMeasureRest.expand-limit = #8",
            "\\override Accidental.whiteout = ##t",
            "\\override Script.toward-stem-shift = #0.2",
        ),
        "musescore_page_size": "a4",
        "musescore_text_font": "Cambria",
        "musescore_style": {
            "beamNoSlope": 1,
            "useStraightNoteFlags": 0,
            "tremoloStrokeStyle": 1,
            "slurMidWidth": 0.24,
            "slurEndWidth": 0.08,
            "tieMidWidth": 0.24,
            "tieEndWidth": 0.08,
            "hairpinHeight": 1.05,
            "hairpinLineWidth": 0.14,
            "repeatBarTips": 0,
            "keySigNaturals": 0,
            "oldStyleMultiMeasureRests": 1,
            "createMultiMeasureRests": 1,
            "minEmptyMeasures": 2,
            "voltaLineWidth": 0.18,
            "voltaHook": 2.10,
            "accidentalNoteDistance": 0.20,
            "accidentalDistance": 0.19,
            "dynamicsPlacement": 1,
            "dynamicsSize": 0.92,
            "ornamentStyle": 0,
            "graceNoteMag": 0.55,
            "pedalLineStyle": "solid",
            "pedalLineWidth": 0.16,
            "showMeasureNumber": 0,
            "measureNumberInterval": 5,
            "dividerLeft": 1,
            "dividerRight": 0,
            "rehearsalMarkFrameType": 1,
            "staffDistance": 4.10,
            "minSystemDistance": 5.80,
            "ledgerLineLength": 0.30,
            "ledgerLineWidth": 0.17,
        },
    },
    {
        "preset_id": "letterpress_wide_modern",
        "default_tuplet_idx": 3,
        "schema_fields": {
            "beam_stem_style": "steep_romantic",
            "barline_bracket_style": "winged_repeat",
            "multirest_style": "h_bar_with_range",
            "clef_key_variant": "standard",
            "spacing_regime": "proportional_stretched",
        },
        "v64_style_tags": (
            "G2_stretched_spacing",
            "M1_beam_steep",
            "M1_straight_flags",
            "M2_slur_tall",
            "M3_winged_repeat_bar",
            "M4_volta_hook_tall",
            "M5_accid_wide_margin",
            "M6_ottava_alt",
            "M6_dynamics_above",
            "M7_grace_large",
            "M7_pedal_mixed",
            "M10_ragged_bottom",
            "M10_ledger_wide",
            "G7_print_tech_letterpress_punch",
        ),
        "svg_print_tech": "letterpress_punch",
        "verovio_opts": {
            "beamMaxSlope": 18,
            "beamFrenchStyle": False,
            "slurCurveFactor": 1.30,
            "slurSymmetry": 0.15,
            "multiRestStyle": "block",
            "repeatEndingLineThickness": 0.20,
            "leftMarginAccid": 1.40,
            "rightMarginAccid": 1.00,
            "staccatoCenter": True,
            "dynamSingleGlyphs": False,
            "octaveAlternativeSymbols": True,
            "graceFactor": 0.75,
            "pedalStyle": "altpedstar",
            "mnumInterval": 1,
            "systemDivider": "left-right",
            "spacingLinear": 0.36,
            "spacingStaff": 14,
            "staffLineWidth": 0.15,
            "stemWidth": 0.12,
            "ledgerLineExtension": 0.80,
        },
        "lilypond_staff_size": 18.0,
        "lilypond_paper_overrides": (
            "ragged-bottom = ##t",
            "system-separator-markup = \\slashSeparator",
        ),
        "lilypond_score_overrides": (
            "barNumberVisibility = #(every-nth-bar-number-visible 1)",
            "rehearsalMarkFormatter = #format-mark-circle-letters",
            'startRepeatBarType = "[|:"',
            'endRepeatBarType = ":|]"',
            "\\override VoltaBracket.thickness = #1.9",
        ),
        "lilypond_staff_overrides": (
            "\\numericTimeSignature",
            "printKeyCancellation = ##t",
            "clefTranspositionStyle = #'bracketed",
            "extraNatural = ##t",
            "pedalSustainStyle = #'mixed",
            "\\override LedgerLineSpanner.length-fraction = #0.75",
        ),
        "lilypond_voice_overrides": (
            "\\override Beam.damping = #0.9",
            "subdivideBeams = ##t",
            "\\override Stem.stemlet-length = #0.65",
            "\\override Flag.stencil = #modern-straight-flag",
            "\\override Slur.height-limit = #2.8",
            "\\override MultiMeasureRest.expand-limit = #1",
            "\\override Script.toward-stem-shift = #0.5",
        ),
        "musescore_page_size": "a4",
        "musescore_text_font": "Calibri",
        "musescore_style": {
            "beamNoSlope": 0,
            "useStraightNoteFlags": 1,
            "tremoloStrokeStyle": 2,
            "slurMidWidth": 0.23,
            "slurEndWidth": 0.08,
            "tieMidWidth": 0.23,
            "tieEndWidth": 0.08,
            "hairpinHeight": 1.40,
            "hairpinLineWidth": 0.15,
            "repeatBarTips": 1,
            "keySigNaturals": 2,
            "oldStyleMultiMeasureRests": 0,
            "createMultiMeasureRests": 1,
            "minEmptyMeasures": 2,
            "mmRestShowMeasureNumberRange": 1,
            "voltaLineWidth": 0.17,
            "voltaHook": 2.50,
            "accidentalNoteDistance": 0.35,
            "accidentalDistance": 0.33,
            "dynamicsPlacement": 0,
            "dynamicsSize": 1.15,
            "ornamentStyle": 1,
            "graceNoteMag": 0.75,
            "pedalLineStyle": "dashed",
            "pedalLineWidth": 0.18,
            "showMeasureNumber": 1,
            "measureNumberInterval": 1,
            "dividerLeft": 1,
            "dividerRight": 1,
            "rehearsalMarkFrameType": 2,
            "staffDistance": 8.20,
            "minSystemDistance": 12.00,
            "ledgerLineLength": 0.40,
            "ledgerLineWidth": 0.18,
        },
    },
)


def _merge_m0_and_m1_m10_preset(
    base_preset: Mapping[str, Any],
    tuplet_variant: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compose a concrete M1-M10 engraving preset with an M0 tuplet matrix variant."""
    verovio_opts = dict(base_preset.get("verovio_opts") or {})
    verovio_opts.update(tuplet_variant.get("verovio_opts") or {})

    ms_style = dict(base_preset.get("musescore_style") or {})
    ms_style.update(tuplet_variant.get("musescore_style") or {})
    # Hard GT-invariance guards
    ms_style["hideEmptyStaves"] = 0
    ms_style["dontHideStavesInFirstSystem"] = 1
    ms_style["minEmptyMeasures"] = max(2, int(ms_style.get("minEmptyMeasures", 2)))

    lp_voice = tuple(tuplet_variant.get("lilypond_voice_overrides") or ()) + tuple(
        base_preset.get("lilypond_voice_overrides") or ()
    )
    lp_staff = tuple(base_preset.get("lilypond_staff_overrides") or ())
    lp_score = tuple(base_preset.get("lilypond_score_overrides") or ())
    lp_paper = tuple(base_preset.get("lilypond_paper_overrides") or ())
    # Backward-compatible flat tuple of all LilyPond layout overrides
    lp_all_layout = lp_score + lp_staff + lp_voice

    tags: List[str] = []
    for t in tuple(base_preset.get("v64_style_tags") or ()) + tuple(tuplet_variant.get("style_tags") or ()):
        if t not in tags:
            tags.append(t)

    schema_fields = dict(base_preset.get("schema_fields") or {})
    schema_fields["tuplet_style"] = str(tuplet_variant.get("schema_tuplet_style") or "mixed")

    return {
        "preset_id": f"{base_preset['preset_id']}__{tuplet_variant['tuplet_variant_id']}",
        "base_preset_id": str(base_preset["preset_id"]),
        "tuplet_variant_id": str(tuplet_variant["tuplet_variant_id"]),
        "tuplet_style": str(tuplet_variant["schema_tuplet_style"]),
        "v64_style_tags": tuple(tags),
        "svg_print_tech": str(base_preset.get("svg_print_tech") or "clean_vector"),
        "svg_tuplet_hint": dict(tuplet_variant.get("svg_tuplet_hint") or {}),
        "musicxml_tuplet": dict(tuplet_variant.get("musicxml_tuplet") or {}),
        "verovio_opts": verovio_opts,
        "lilypond_staff_size": float(base_preset.get("lilypond_staff_size") or 17.0),
        "lilypond_paper_overrides": lp_paper,
        "lilypond_score_overrides": lp_score,
        "lilypond_staff_overrides": lp_staff,
        "lilypond_voice_overrides": lp_voice,
        "lilypond_layout_overrides": lp_all_layout,
        "musescore_page_size": str(base_preset.get("musescore_page_size") or "a4"),
        "musescore_text_font": str(base_preset.get("musescore_text_font") or "Georgia"),
        "musescore_style": ms_style,
        "schema_fields": schema_fields,
    }


# Canonical V64_OOD_STYLE_PRESETS: each M1-M10 preset composed with its paired M0 tuplet variant
V64_OOD_STYLE_PRESETS: Tuple[Dict[str, Any], ...] = tuple(
    _merge_m0_and_m1_m10_preset(
        base,
        M0_TUPLET_STYLE_MATRIX[int(base.get("default_tuplet_idx", idx)) % len(M0_TUPLET_STYLE_MATRIX)],
    )
    for idx, base in enumerate(M1_M10_ENGRAVING_STYLE_PRESETS)
)

# Strictly forbidden Verovio options that could alter GT staves/systems
_FORBIDDEN_VEROVIO_OPTS = frozenset({"hideEmptyStaves", "condense"})
_REMOVE_EMPTY_STAVES_RE = re.compile(r"\\Remove(?:All)?EmptyStaves\b", flags=re.IGNORECASE)


def _deterministic_rng(seed: int, namespace: str, key: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{namespace}:{key}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def classify_dpi_bucket(dpi: int) -> str:
    """Map an integer DPI to one of the 4 canonical VARIANCE.md DPI buckets."""
    d = int(dpi)
    if d <= 145:
        return "dpi_115_145"
    if d <= 185:
        return "dpi_150_185"
    if d <= 240:
        return "dpi_190_240"
    return "dpi_250_300"


def select_dpi_for_work(seed: int, key: str, n_staves: int = 2) -> Tuple[int, str]:
    """Deterministically select (dpi, dpi_bucket) honoring VARIANCE.md <=4 staves guard on dpi_115_145."""
    rng = _deterministic_rng(seed, "dpi", key)
    if int(n_staves) <= 4:
        # Target weights: 15% low, 30% mid-low, 35% mid-high, 20% high
        weights = (0.15, 0.30, 0.35, 0.20)
        pool = VARIANCE_DPI_BUCKETS
    else:
        # Strictly exclude dpi_115_145 when n_staves > 4 (VARIANCE.md §4.1)
        weights = (0.35, 0.40, 0.25)
        pool = VARIANCE_DPI_BUCKETS[1:]
    bucket_name, lo, hi, _mid = rng.choices(pool, weights=weights, k=1)[0]
    dpi_val = rng.randint(lo, hi)
    return dpi_val, bucket_name


def select_v64_style_preset(seed: int, key: str) -> Dict[str, Any]:
    """Deterministically select a composed M0-tuplet x M1-M10 engraving-layer style preset."""
    rng_base = _deterministic_rng(seed, "v64_style", key)
    rng_tup = _deterministic_rng(seed, "m0_tuplet_style", key)
    base_preset = rng_base.choice(M1_M10_ENGRAVING_STYLE_PRESETS)
    tuplet_variant = rng_tup.choice(M0_TUPLET_STYLE_MATRIX)
    return _merge_m0_and_m1_m10_preset(base_preset, tuplet_variant)


def apply_musicxml_tuplet_style(
    xml_str: str,
    v64_preset: Optional[Mapping[str, Any]],
    *,
    seed: int = 20261203,
    key: str = "tuplet",
) -> Tuple[str, Dict[str, Any]]:
    """Apply GT-invariant visual MusicXML `<tuplet>` styling for a preset.

    Uses ``jit_musicxml_tuplet.rewrite_musicxml_tuplet_styles`` (never modifies
    ``<time-modification>``, ``<duration>``, ``<type>``, or ``<pitch>``).
    Returns ``(styled_xml_str, meta_dict)``.
    """
    if not v64_preset:
        return xml_str, {"skipped": True}
    tup_cfg = v64_preset.get("musicxml_tuplet")
    if not isinstance(tup_cfg, Mapping) or not tup_cfg:
        return xml_str, {"skipped": True}

    script_dir = str(pathlib.Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    import jit_musicxml_tuplet  # type: ignore

    rng = _deterministic_rng(int(seed), "musicxml_tuplet", key)
    return jit_musicxml_tuplet.rewrite_musicxml_tuplet_styles(
        xml_str,
        rng,
        bracket_mode=tup_cfg.get("bracket_mode"),
        num_mode=tup_cfg.get("num_mode"),
        placement_mode=tup_cfg.get("placement_mode"),
        simile_drop=tup_cfg.get("simile_drop"),
    )


def build_verovio_options_for_preset(
    *,
    font: str = "Leipzig",
    landscape: bool = False,
    scale: int = 38,
    v64_preset: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build GT-safe Verovio options dict with M0-M10 overrides (forbidding hideEmptyStaves/condense)."""
    page_w, page_h = (2970, 2100) if landscape else (2100, 2970)
    opts: Dict[str, Any] = {
        "font": font,
        "pageWidth": page_w,
        "pageHeight": page_h,
        "scale": scale,
        "adjustPageHeight": False,
        "breaks": "auto",
        "header": "auto",
        "footer": "none",
    }
    if v64_preset and isinstance(v64_preset.get("verovio_opts"), Mapping):
        for k, v in v64_preset["verovio_opts"].items():
            if k not in _FORBIDDEN_VEROVIO_OPTS:
                opts[k] = v
    return opts


def build_lilypond_style_blocks(v64_preset: Optional[Mapping[str, Any]]) -> Tuple[str, str]:
    """Build GT-safe LilyPond (paper_extras, layout_block) across \\Score, \\Staff, and \\Voice.

    Strictly forbids and strips ``\\RemoveEmptyStaves`` / ``\\RemoveAllEmptyStaves``.
    """
    if not v64_preset:
        return "", ""

    def _clean(items: Optional[Sequence[Any]]) -> List[str]:
        out: List[str] = []
        for it in items or ():
            s = _REMOVE_EMPTY_STAVES_RE.sub("", str(it)).strip()
            if s:
                out.append(s)
        return out

    paper_lines = _clean(v64_preset.get("lilypond_paper_overrides"))
    score_lines = _clean(v64_preset.get("lilypond_score_overrides"))
    staff_lines = _clean(v64_preset.get("lilypond_staff_overrides"))
    voice_lines = _clean(v64_preset.get("lilypond_voice_overrides"))

    # Backward-compat: if a custom preset only sets lilypond_layout_overrides, place in \Staff
    if not (score_lines or staff_lines or voice_lines):
        staff_lines = _clean(v64_preset.get("lilypond_layout_overrides"))

    paper_extras = (" ".join(paper_lines) + " ") if paper_lines else ""
    ctx_blocks: List[str] = []
    if score_lines:
        ctx_blocks.append("  \\context { \\Score " + " ".join(score_lines) + " }")
    if staff_lines:
        ctx_blocks.append("  \\context { \\Staff " + " ".join(staff_lines) + " }")
    if voice_lines:
        ctx_blocks.append("  \\context { \\Voice " + " ".join(voice_lines) + " }")
    layout_block = ("\\layout {\n" + "\n".join(ctx_blocks) + "\n}\n") if ctx_blocks else ""
    return paper_extras, layout_block


def _xml_escape_text(val: str) -> str:
    return (
        str(val)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def build_musescore_style_mss(
    v64_preset: Optional[Mapping[str, Any]] = None,
    *,
    engraving_font: Optional[str] = None,
    text_font: Optional[str] = None,
    page_size: Optional[str] = None,
) -> str:
    """Emit a GT-safe MuseScore 4 `.mss` XML style sheet with M0 tuplet + M1-M10 overrides.

    Always hard-enforces:
      - ``<hideEmptyStaves>0</hideEmptyStaves>``
      - ``<dontHideStavesInFirstSystem>1</dontHideStavesInFirstSystem>``
      - ``<minEmptyMeasures>2</minEmptyMeasures>`` (or higher, never < 2)
    """
    eff_page = str(page_size or (v64_preset or {}).get("musescore_page_size") or "a4").lower()
    w_mm, h_mm = MUSESCORE_PAGE_SIZES_MM.get(eff_page, MUSESCORE_PAGE_SIZES_MM["a4"])
    margin_mm = 12.0 if eff_page in ("a5", "a5_land", "octavo") else 15.0
    w_in = w_mm / 25.4
    h_in = h_mm / 25.4
    pw_in = max(2.0, (w_mm - 2.0 * margin_mm) / 25.4)
    m_in = margin_mm / 25.4

    eff_text = str(text_font or (v64_preset or {}).get("musescore_text_font") or "Edwin")
    lines: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<museScore version="4.00">',
        "  <Style>",
        f"    <pageWidth>{w_in:.4f}</pageWidth>",
        f"    <pageHeight>{h_in:.4f}</pageHeight>",
        f"    <pagePrintableWidth>{pw_in:.4f}</pagePrintableWidth>",
        f"    <pageEvenLeftMargin>{m_in:.4f}</pageEvenLeftMargin>",
        f"    <pageOddLeftMargin>{m_in:.4f}</pageOddLeftMargin>",
        f"    <pageEvenTopMargin>{m_in:.4f}</pageEvenTopMargin>",
        f"    <pageOddTopMargin>{m_in:.4f}</pageOddTopMargin>",
        # Layer-1 GT-invariance defense (NEVER hide empty staves)
        "    <hideEmptyStaves>0</hideEmptyStaves>",
        "    <dontHideStavesInFirstSystem>1</dontHideStavesInFirstSystem>",
    ]
    if engraving_font:
        mf_esc = _xml_escape_text(engraving_font)
        lines.append(f"    <musicalSymbolFont>{mf_esc}</musicalSymbolFont>")
        lines.append(f"    <musicalTextFont>{mf_esc} Text</musicalTextFont>")

    tf_esc = _xml_escape_text(eff_text)
    for fk in (
        "defaultFontFace",
        "titleFontFace",
        "subTitleFontFace",
        "composerFontFace",
        "lyricsEvenFontFace",
        "lyricsOddFontFace",
        "dynamicsFontFace",
        "tempoFontFace",
        "measureNumberFontFace",
        "rehearsalMarkFontFace",
        "tupletFontFace",
        "voltaFontFace",
        "pedalFontFace",
        "ottavaFontFace",
    ):
        lines.append(f"    <{fk}>{tf_esc}</{fk}>")

    ms_style: Dict[str, Any] = dict((v64_preset or {}).get("musescore_style") or {})
    # Hard-enforce GT-invariance guards regardless of caller input
    ms_style["hideEmptyStaves"] = 0
    ms_style["dontHideStavesInFirstSystem"] = 1
    ms_style["minEmptyMeasures"] = max(2, int(ms_style.get("minEmptyMeasures", 2)))

    skip_keys = {"hideEmptyStaves", "dontHideStavesInFirstSystem"}
    for k, v in sorted(ms_style.items()):
        if k in skip_keys:
            continue
        if isinstance(v, bool):
            val_s = "1" if v else "0"
        elif isinstance(v, float):
            val_s = f"{v:.3f}"
        else:
            val_s = _xml_escape_text(str(v))
        lines.append(f"    <{k}>{val_s}</{k}>")

    lines.append("  </Style>")
    lines.append("</museScore>")
    return "\n".join(lines) + "\n"


def _normalize_schema_engraver_backend(backend: Optional[str]) -> Optional[str]:
    if not backend:
        return None
    b = str(backend).strip().lower()
    if b in ("musescore4", "musescore"):
        return "musescore"
    return b


def build_engraving_variance_metadata(
    *,
    engraver_backend: Optional[str],
    font: Optional[str],
    text_font: Optional[str] = None,
    v64_preset: Optional[Mapping[str, Any]] = None,
    v64_style_tags: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build a dict conforming strictly to omr-northstar page_metadata.schema.json#/properties/engraving_variance."""
    schema_fields = dict((v64_preset or {}).get("schema_fields") or {})
    if v64_preset and v64_preset.get("svg_perturb_applied") is False:
        print_tech = "digital_vector"
    else:
        svg_pt = str((v64_preset or {}).get("svg_print_tech") or "clean_vector")
        print_tech = _SVG_PRINT_TECH_TO_SCHEMA.get(svg_pt, "digital_vector")
    tuplet_style = schema_fields.get("tuplet_style") or (v64_preset or {}).get("tuplet_style")
    rastral_pt = (
        float(v64_preset["lilypond_staff_size"])
        if (v64_preset and v64_preset.get("lilypond_staff_size") is not None)
        else None
    )

    seen_tags: List[str] = []
    for t in (v64_style_tags if v64_style_tags is not None else ((v64_preset or {}).get("v64_style_tags") or ())):
        ts = str(t).strip()
        if ts and ts not in seen_tags:
            seen_tags.append(ts)

    return {
        "engraver_backend": _normalize_schema_engraver_backend(engraver_backend),
        "music_font_family": str(font) if font else None,
        "text_font_family": str(text_font or (v64_preset or {}).get("musescore_text_font") or "") or None,
        "print_technology": print_tech,
        "tuplet_style": str(tuplet_style) if tuplet_style else None,
        "beam_stem_style": schema_fields.get("beam_stem_style") if v64_preset else "standard",
        "barline_bracket_style": schema_fields.get("barline_bracket_style") if v64_preset else "standard",
        "multirest_style": schema_fields.get("multirest_style") if v64_preset else None,
        "clef_key_variant": schema_fields.get("clef_key_variant") if v64_preset else "standard",
        "rastral_size_pt": rastral_pt,
        "spacing_regime": schema_fields.get("spacing_regime") if v64_preset else "standard",
        "style_tags": seen_tags,
    }


def plan_clean_degraded_split(n_items: int, clean_ratio: float, seed: int) -> List[bool]:
    """Deterministically assign True (clean) vs False (degraded) for n_items."""
    if not (0.0 <= float(clean_ratio) <= 1.0):
        raise ValueError(f"clean_ratio must be in [0.0, 1.0], got {clean_ratio!r}")
    n_clean = int(round(n_items * float(clean_ratio)))
    n_clean = max(0, min(n_items, n_clean))
    flags = [True] * n_clean + [False] * (n_items - n_clean)
    rng = _deterministic_rng(seed, "clean_split", str(n_items))
    rng.shuffle(flags)
    return flags


def select_multi_renderer_plan(
    seed: int,
    key: str,
    *,
    n_staves: int = 2,
    has_tab: bool = False,
    has_perc: bool = False,
    enable_v64_style: bool = False,
    dpi_variance: bool = False,
    allowed_backends: Sequence[str] = MULTI_RENDERER_BACKENDS,
) -> Dict[str, Any]:
    """Deterministically pick (engraver_backend, font, text_font, dpi, dpi_bucket, v64_preset, v64_style_tags)."""
    backends = tuple(allowed_backends) if allowed_backends else MULTI_RENDERER_BACKENDS
    rng = _deterministic_rng(seed, "multi_renderer", key)
    backend = rng.choice(backends)

    if backend == "verovio":
        font = rng.choice(VEROVIO_EVAL_FONTS)
        text_font = rng.choice(MUSESCORE_EVAL_TEXT_FONTS)
    elif backend == "lilypond":
        font = rng.choice(LILYPOND_EVAL_FONTS)
        text_font = rng.choice(("Georgia", "Times New Roman", "Arial", "Cambria"))
    elif backend == "musescore4":
        font = rng.choice(MUSESCORE_EVAL_FONTS)
        text_font = rng.choice(MUSESCORE_EVAL_TEXT_FONTS)
    else:
        font = "Bravura"
        text_font = "Georgia"

    if dpi_variance:
        dpi, dpi_bucket = select_dpi_for_work(seed, key, n_staves=n_staves)
    else:
        dpi, dpi_bucket = 200, "dpi_190_240"

    v64_preset: Optional[Dict[str, Any]] = None
    v64_tags: List[str] = []
    if enable_v64_style:
        v64_preset = select_v64_style_preset(seed, key)
        v64_tags = list(v64_preset["v64_style_tags"])
        if dpi_bucket == "dpi_115_145":
            v64_tags.append("D7_low_dpi_pocket")
        elif dpi_bucket == "dpi_250_300":
            v64_tags.append("D7_high_dpi_master")

    tuplet_style = str(v64_preset["tuplet_style"]) if v64_preset else None
    engraving_variance = build_engraving_variance_metadata(
        engraver_backend=backend,
        font=font,
        text_font=text_font,
        v64_preset=v64_preset,
        v64_style_tags=v64_tags,
    )

    return {
        "engraver_backend": backend,
        "font": font,
        "text_font": text_font,
        "dpi": dpi,
        "dpi_bucket": dpi_bucket,
        "v64_preset": v64_preset,
        "v64_style_tags": v64_tags,
        "tuplet_style": tuplet_style,
        "engraving_variance": engraving_variance,
        "has_tab": bool(has_tab),
        "has_perc": bool(has_perc),
    }


def build_photo_degrade_cmd(
    src_img: pathlib.Path,
    work_dir: pathlib.Path,
    *,
    profile: Optional[str],
    seed: int,
    strength: float,
    jpeg_quality: int,
    scale_min: Optional[float] = 0.85,
    max_width: int = 2200,
    suffix: str = "_deg",
    profile_mix: Optional[str] = None,
    variance_v3_artifacts: bool = False,
    enforce_camera_only: bool = False,
    exe_path: Optional[pathlib.Path] = None,
) -> List[str]:
    """Build deterministic photo-degrade.exe --cpu CLI invocation.

    Enforces:
      - ``enforce_camera_only=True``: forces ``--profile camera-only`` (skip_paper_aging +
        skip_ink_degrade) for real-HW / hw-score-sim pages so ink is NEVER double-degraded.
      - ``profile_mix="variance_v5"`` (when not camera-only): uses ``--profile-mix variance_v5``
        for full doc-photo-degrade v5 multi-profile capture variance.
      - Default/legacy mode: passes ``--profile <profile>`` identically to v0.3.
    """
    if not (40 <= int(jpeg_quality) <= 92):
        raise ValueError(f"JPEG quality {jpeg_quality} outside [40, 92]")
    cmd: List[str] = [
        str(exe_path or PHOTO_DEGRADE_EXE),
        "--input", str(src_img),
        "--out-dir", str(work_dir),
    ]
    if enforce_camera_only:
        cmd.extend(["--profile", "camera-only"])
    elif profile_mix and profile_mix != "single":
        cmd.extend(["--profile-mix", str(profile_mix)])
    else:
        cmd.extend(["--profile", str(profile or "phone-photo")])

    cmd.extend([
        "--cpu",
        "--format", "jpeg",
        "--jpeg-quality", str(int(jpeg_quality)),
        "--strength", f"{float(strength):.3f}",
    ])
    if scale_min is not None:
        cmd.extend(["--scale-min", f"{float(scale_min):.3f}"])
    cmd.extend([
        "--max-width", str(int(max_width)),
        "--seed", str(int(seed)),
        "--suffix", str(suffix),
    ])
    if variance_v3_artifacts:
        cmd.append("--variance-v3")
    return cmd


def _subproc_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TEMP"] = TEMP_ROOT
    env["TMP"] = TEMP_ROOT
    if extra:
        env.update(extra)
    return env


def _atomic_write_json(path: pathlib.Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _discover_fonts() -> List[str]:
    return [p for p in WINDOWS_FONT_CANDIDATES if pathlib.Path(p).is_file()]


def _load_font(font_paths: Sequence[str], size: int, idx: int = 0) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_paths:
        fp = font_paths[idx % len(font_paths)]
        try:
            return ImageFont.truetype(fp, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Measured image metrics (non-constant, computed from actual pixels + params)
# ---------------------------------------------------------------------------


def measure_staff_space_px(img: Image.Image, expect_staves: bool = True) -> float:
    """Measure median 5-line staff inter-line spacing in pixels via projection autocorrelation."""
    if not expect_staves:
        return 0.0
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = gray.shape
    if h < 80 or w < 80:
        return 0.0

    # Adaptive ink mask: use min pixel so even very sparse clean vector renders (<0.5% ink) work
    bg = float(np.percentile(gray, 85))
    fg = float(gray.min())
    contrast = bg - fg
    if contrast < 12.0:
        return round(max(6.5, min(24.0, h / 210.0)), 2)

    thresh = bg - 0.35 * contrast
    # Restrict horizontally to inner 80% to avoid desk borders
    x0, x1 = int(0.10 * w), int(0.90 * w)
    ink = (gray[:, x0:x1] < thresh).astype(np.float32)
    proj = ink.mean(axis=1)

    # High-pass to emphasize thin horizontal staff lines over broad dark blobs
    kernel_w = max(5, min(25, (h // 120) | 1))
    pad = kernel_w // 2
    padded = np.pad(proj, (pad, pad), mode="edge")
    csum = np.cumsum(np.insert(padded, 0, 0.0))
    smooth = (csum[kernel_w:] - csum[:-kernel_w]) / float(kernel_w)
    hp = np.maximum(proj - smooth, 0.0)

    if float(hp.max()) < 0.015:
        return round(max(6.5, min(24.0, h / 210.0)), 2)

    # Autocorrelation over plausible staff-space lags [5 .. min(42, h//25)]
    max_lag = min(42, max(16, h // 25))
    hp_c = hp - hp.mean()
    norm = float(np.dot(hp_c, hp_c)) + 1e-9
    acf = np.zeros(max_lag * 4 + 2, dtype=np.float32)
    for lag in range(1, min(len(acf), h // 2)):
        acf[lag] = float(np.dot(hp_c[:-lag], hp_c[lag:])) / norm

    # 5-line staff harmonic score: lags s, 2s, 3s, 4s all strongly positive
    best_s = 12.0
    best_score = -1e9
    for s in range(5, max_lag + 1):
        if 4 * s >= len(acf):
            break
        score = 1.0 * acf[s] + 0.85 * acf[2 * s] + 0.65 * acf[3 * s] + 0.45 * acf[4 * s]
        # Slight penalty for half-lag subharmonic
        if s >= 10:
            score -= 0.25 * max(0.0, float(acf[s // 2]))
        if score > best_score:
            best_score = score
            best_s = float(s)

    # Sub-pixel parabolic refinement around best_s on acf
    si = int(round(best_s))
    if 6 <= si < max_lag:
        y0, y1, y2 = float(acf[si - 1]), float(acf[si]), float(acf[si + 1])
        denom = (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-6:
            delta = 0.5 * (y0 - y2) / denom
            if -0.5 <= delta <= 0.5:
                best_s = si + delta

    return round(float(max(4.5, min(38.0, best_s))), 2)


def measure_photometry(img: Image.Image) -> Dict[str, float]:
    """Measure actual Weber contrast and 4x4 tile illumination gradient (EV) from pixels."""
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = gray.shape
    # Sample inner 88% to avoid dark desk border skewing page contrast
    y0, y1 = int(0.06 * h), int(0.94 * h)
    x0, x1 = int(0.06 * w), int(0.94 * w)
    inner = gray[y0:y1, x0:x1]
    p90 = float(np.percentile(inner, 90))
    ink_mask = inner < (p90 - 15.0)
    if np.any(ink_mask):
        p_ink = float(np.percentile(inner[ink_mask], 15))
    else:
        p_ink = float(inner.min())
    weber = max(0.01, min(1.0, (p90 - p_ink) / max(p90, 1.0)))

    # 4x4 grid background luminance (85th percentile per tile)
    tiles: List[float] = []
    for r in range(4):
        ry0 = y0 + (r * (y1 - y0)) // 4
        ry1 = y0 + ((r + 1) * (y1 - y0)) // 4
        for c in range(4):
            cx0 = x0 + (c * (x1 - x0)) // 4
            cx1 = x0 + ((c + 1) * (x1 - x0)) // 4
            tile = gray[ry0:ry1, cx0:cx1]
            if tile.size > 0:
                tiles.append(max(1.0, float(np.percentile(tile, 85))))
    if len(tiles) >= 2:
        ev = math.log2(max(tiles) / max(min(tiles), 1.0))
    else:
        ev = 0.0
    return {
        "weber_contrast": round(weber, 4),
        "illumination_gradient_ev": round(max(0.0, ev), 4),
    }


def extract_geometry_from_params(params: Optional[Mapping[str, Any]]) -> Dict[str, float]:
    """Extract measured rotation_deg and keystone_x/y_deg from photo-degrade params."""
    if not params:
        return {"rotation_deg": 0.0, "keystone_x_deg": 0.0, "keystone_y_deg": 0.0}
    rot = float(params.get("rotation_deg", 0.0) or 0.0)
    w = max(1.0, float(params.get("orig_width") or params.get("width") or 1600.0))
    h = max(1.0, float(params.get("orig_height") or params.get("height") or 2200.0))
    offsets = params.get("corner_offsets")
    kx_deg = 0.0
    ky_deg = 0.0
    if isinstance(offsets, list) and len(offsets) == 4:
        # corners: TL, TR, BR, BL
        tl, tr, br, bl = offsets
        top_w = w + (float(tr[0]) - float(tl[0]))
        bot_w = w + (float(br[0]) - float(bl[0]))
        left_h = h + (float(bl[1]) - float(tl[1]))
        right_h = h + (float(br[1]) - float(tr[1]))
        # Apparent perspective tilt angle from edge-length foreshortening
        kx_rad = math.atan2(abs(left_h - right_h), max(w, 1.0)) * 2.5
        ky_rad = math.atan2(abs(top_w - bot_w), max(h, 1.0)) * 2.5
        sign_x = 1.0 if left_h >= right_h else -1.0
        sign_y = 1.0 if top_w >= bot_w else -1.0
        kx_deg = max(-45.0, min(45.0, sign_x * math.degrees(kx_rad)))
        ky_deg = max(-45.0, min(45.0, sign_y * math.degrees(ky_rad)))
    return {
        "rotation_deg": round(max(-180.0, min(180.0, rot)), 3),
        "keystone_x_deg": round(kx_deg, 3),
        "keystone_y_deg": round(ky_deg, 3),
    }


def extract_optics_codec(
    img: Image.Image,
    image_path: pathlib.Path,
    params: Optional[Mapping[str, Any]] = None,
    explicit_blur_px: float = 0.0,
) -> Dict[str, Any]:
    ext = image_path.suffix.lower().lstrip(".")
    codec = "jpeg" if ext in ("jpg", "jpeg") else "png"
    mode = img.mode
    bit_depth = 8 if mode in ("L", "1") else (24 if mode == "RGB" else 32)
    blur = float(explicit_blur_px)
    jpeg_q: Optional[int] = None
    if params:
        b1 = float(params.get("blur_sigma", 0.0) or 0.0)
        b2 = 0.5 * float(params.get("tilt_sigma", 0.0) or 0.0)
        cap = params.get("capture") if isinstance(params.get("capture"), Mapping) else {}
        b3 = 0.4 * float(cap.get("motion_radius", 0.0) or 0.0)
        blur = math.sqrt(blur * blur + b1 * b1 + b2 * b2 + b3 * b3)
        jq = params.get("jpeg_quality")
        if isinstance(jq, int) and 1 <= jq <= 100:
            jpeg_q = jq
    out: Dict[str, Any] = {
        "blur_sigma_px": round(max(0.0, blur), 3),
        "bit_depth": bit_depth,
        "codec": codec,
    }
    if jpeg_q is not None:
        out["quality_factor"] = jpeg_q
    return out


def extract_capture_artifacts(
    img: Image.Image,
    params: Optional[Mapping[str, Any]],
    geometry: Mapping[str, float],
    photometry: Mapping[str, float],
    optics_codec: Mapping[str, Any],
    profile: Optional[str] = None,
    extra_tags: Optional[Sequence[str]] = None,
) -> List[str]:
    tags: Set[str] = set(extra_tags or [])
    w, h = img.size
    if params:
        glare_a = float(params.get("glare_alpha", 0.0) or 0.0)
        spec_b = float(params.get("specular_bloom_strength", 0.0) or 0.0)
        if glare_a >= 0.25 or spec_b >= 0.22:
            tags.add("glare")

        curl_side = str(params.get("curl_side", "none"))
        curl_px = float(params.get("curl_px", 0.0) or 0.0)
        gutter_emb = float(params.get("gutter_emboss_strength", 0.0) or 0.0)
        if curl_side == "spine" or gutter_emb >= 0.06 or curl_px >= 45.0 or profile == "book-gutter-bend":
            tags.add("gutter")

        if (
            max(abs(geometry.get("keystone_x_deg", 0.0)), abs(geometry.get("keystone_y_deg", 0.0))) >= 3.0
            or float(params.get("perspective_max_frac", 0.0) or 0.0) >= 0.042
        ):
            tags.add("keystone")

        sh_s = float(params.get("shadow_strength", 0.0) or 0.0)
        psh_s = float(params.get("phone_shadow_strength", 0.0) or 0.0)
        if sh_s >= 0.14 or psh_s >= 0.18 or photometry.get("illumination_gradient_ev", 0.0) >= 0.35:
            tags.add("shadows")

        sx = float(params.get("scale_x", 1.0) or 1.0)
        if min(w, h) < 1250 or sx < 0.72:
            tags.add("low_dpi")

        if optics_codec.get("blur_sigma_px", 0.0) >= 1.1:
            tags.add("blur")

        jq = optics_codec.get("quality_factor")
        if isinstance(jq, int) and jq <= 65:
            tags.add("jpeg_low_q")

        paper = params.get("paper") if isinstance(params.get("paper"), Mapping) else {}
        if int(paper.get("foxing_spots", 0) or 0) >= 100 or float(paper.get("yellowing", 0.0) or 0.0) >= 0.24:
            tags.add("foxing")

        if profile == "photocopy-xerox":
            tags.add("xerox")

        if str(params.get("edge_occluder_kind", "none")) != "none" or int(params.get("stand_ledge_px", 0) or 0) > 0:
            tags.add("edge_occluder")

        if str(params.get("frame_mode", "")) in ("inset", "detached"):
            tags.add("desk_border")

        cap_prof = str(params.get("capture_profile") or "").strip().lower()
        if cap_prof == "camera-only":
            tags.add("camera_only")
        elif cap_prof == "library-overhead":
            tags.add("overhead_capture")
        elif cap_prof == "archival-flatbed-scan":
            tags.add("flatbed_scan")
        elif cap_prof == "photocopy-xerox":
            tags.add("xerox")
        elif cap_prof == "book-gutter-bend":
            tags.add("gutter")

        bind_mode = str(params.get("binding_mode") or "").strip().lower()
        if bind_mode in ("spiral", "wire_o", "wire-o", "3ring", "3-ring", "comb"):
            tags.add("spiral_binding")
        elif bind_mode in ("gutter", "book_gutter", "spine"):
            tags.add("gutter")

    return sorted(tags)


def run_photo_degrade(
    src_img: pathlib.Path,
    dst_img: pathlib.Path,
    dst_params: pathlib.Path,
    *,
    profile: Optional[str],
    seed: int,
    strength: float,
    jpeg_quality: int,
    scale_min: float = 0.85,
    max_width: int = 2200,
    profile_mix: Optional[str] = None,
    variance_v3_artifacts: bool = False,
    enforce_camera_only: bool = False,
) -> Dict[str, Any]:
    """Run photo-degrade.exe --cpu --format jpeg and move outputs atomically."""
    assert 40 <= jpeg_quality <= 92, f"JPEG quality {jpeg_quality} outside [40, 92]"
    work_dir = pathlib.Path(tempfile.mkdtemp(prefix="ns03_pd_", dir=TEMP_ROOT))
    try:
        cmd = build_photo_degrade_cmd(
            src_img,
            work_dir,
            profile=profile,
            seed=seed,
            strength=strength,
            jpeg_quality=jpeg_quality,
            scale_min=scale_min,
            max_width=max_width,
            suffix="_deg",
            profile_mix=profile_mix,
            variance_v3_artifacts=variance_v3_artifacts,
            enforce_camera_only=enforce_camera_only,
        )
        res = subprocess.run(cmd, env=_subproc_env(), capture_output=True, text=True, timeout=120)
        if res.returncode != 0:
            raise RuntimeError(f"photo-degrade failed ({res.returncode}): {res.stderr}\n{res.stdout}")
        out_jpg = work_dir / f"{src_img.stem}_deg.jpg"
        out_json = work_dir / f"{src_img.stem}_deg_params.json"
        if not out_jpg.is_file() or not out_json.is_file():
            raise FileNotFoundError(f"photo-degrade outputs missing in {work_dir}")
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        dst_params.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_jpg, dst_img)
        shutil.copy2(out_json, dst_params)
        return json.loads(dst_params.read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Part 1: NC-v0.3 (20 Negative-Control Pages)
# ---------------------------------------------------------------------------


def _make_paper(w: int, h: int, rng: random.Random, np_rng: np.random.Generator, aged: bool = False) -> Image.Image:
    if aged:
        r = rng.randint(218, 242)
        g = rng.randint(200, min(230, r - 6))
        b = rng.randint(162, min(206, g - 12))
    else:
        v = rng.randint(246, 255)
        r, g, b = v, v, rng.randint(max(238, v - 5), v)
    arr = np.empty((h, w, 3), dtype=np.float32)
    arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = r, g, b
    sigma = rng.uniform(3.5, 9.0) if aged else rng.uniform(0.4, 2.0)
    if sigma > 0.6:
        arr += np_rng.normal(0.0, sigma, size=(h, w, 1)).astype(np.float32)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _draw_blank_staves(w: int, h: int, rng: random.Random, np_rng: np.random.Generator, aged: bool, hand_ruled: bool = False) -> Image.Image:
    img = _make_paper(w, h, rng, np_rng, aged=aged)
    draw = ImageDraw.Draw(img)
    margin_x = int(w * rng.uniform(0.07, 0.11))
    margin_top = int(h * rng.uniform(0.08, 0.12))
    margin_bot = int(h * rng.uniform(0.08, 0.12))
    n_staves = rng.choice([4, 6, 8, 10]) if h > w else rng.choice([4, 6, 8])
    usable_h = h - margin_top - margin_bot
    sp = max(9, min(22, int(usable_h / (n_staves * 8.2))))
    staff_h = 4 * sp
    gap = (usable_h - n_staves * staff_h) / max(1, n_staves - 1)
    ink = (rng.randint(35, 75), rng.randint(30, 65), rng.randint(24, 55)) if aged else (25, 25, 25)
    lw = max(1, sp // 7)

    for s in range(n_staves):
        y0 = margin_top + s * (staff_h + gap)
        slope = rng.uniform(-0.008, 0.008) if hand_ruled else 0.0
        for line_i in range(5):
            ly = y0 + line_i * sp
            if hand_ruled:
                pts = []
                n_seg = 18
                for k in range(n_seg + 1):
                    px = margin_x + (w - 2 * margin_x) * (k / n_seg)
                    py = ly + (px - margin_x) * slope + rng.uniform(-1.6, 1.6)
                    pts.append((px, py))
                draw.line(pts, fill=ink, width=max(1, lw))
            else:
                draw.line([(margin_x, ly), (w - margin_x, ly)], fill=ink, width=lw)
        if not hand_ruled and rng.random() < 0.7:
            draw.line([(margin_x, y0), (margin_x, y0 + staff_h)], fill=ink, width=lw + 1)
            draw.line([(w - margin_x, y0), (w - margin_x, y0 + staff_h)], fill=ink, width=lw + 1)
    return img


def _draw_prose_page(w: int, h: int, rng: random.Random, np_rng: np.random.Generator, fonts: List[str], variant: int) -> Image.Image:
    img = _make_paper(w, h, rng, np_rng, aged=(variant % 2 == 1))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(fonts, int(min(w, h) * 0.036), idx=variant)
    f_sub = _load_font(fonts, int(min(w, h) * 0.022), idx=variant + 1)
    f_body = _load_font(fonts, int(min(w, h) * 0.018), idx=variant + 2)
    ink = (28, 28, 32)
    mx = int(w * 0.10)
    y = int(h * 0.10)

    titles = [
        "PROGRAM NOTES & HISTORICAL COMMENTARY",
        "CRITICAL EDITION — EDITORIAL PREFACE",
        "CHAMBER MUSIC CONCERT SERIES · SEASON 1894",
        "TABLE OF CONTENTS & MOVEMENT INDEX",
        "PERFORMANCE PRACTICE & SOURCES",
        "BIOGRAPHICAL SKETCH OF THE COMPOSER",
    ]
    draw.text((mx, y), titles[variant % len(titles)], fill=ink, font=f_title)
    y += int(min(w, h) * 0.055)
    draw.line([(mx, y), (w - mx, y)], fill=(80, 80, 80), width=2)
    y += int(min(w, h) * 0.035)
    draw.text((mx, y), f"Edition Monograph No. {104 + variant}  |  Archival Series (Public Domain)", fill=(65, 65, 70), font=f_sub)
    y += int(min(w, h) * 0.045)

    paragraphs = [
        "This edition reproduces the complete historical commentary accompanying the orchestral and chamber works preserved in the municipal library collection. All editorial remarks follow standard scholarly conventions without introducing musical notation onto this page.",
        "Performers consulting the critical apparatus should compare the dynamic markings against the surviving fair copies and first printed editions. Tempo headings, articulation terminology, and rehearsal letter indices are documented below for reference.",
        "I. Allegro moderato — Sonata form in the tonic major, opening with a lyrical woodwind dialogue.\nII. Adagio espressivo — Ternary song form with muted string accompaniment.\nIII. Menuetto & Trio — Classical dance movement with contrasting pastoral trio.\nIV. Finale: Presto — Rondo-sonata synthesis returning to the opening motif.",
        "Source provenance: Engraved plates from nineteenth-century European publishing houses were collated with composer correspondence to establish the chronology of revisions across the four movements.",
    ]
    max_chars = max(48, int((w - 2 * mx) / (min(w, h) * 0.0095)))
    for para in paragraphs:
        for raw_line in para.split("\n"):
            words = raw_line.split()
            cur = ""
            for word in words:
                test = (cur + " " + word).strip()
                if len(test) > max_chars:
                    draw.text((mx, y), cur, fill=ink, font=f_body)
                    y += int(min(w, h) * 0.028)
                    cur = word
                else:
                    cur = test
            if cur:
                draw.text((mx, y), cur, fill=ink, font=f_body)
                y += int(min(w, h) * 0.028)
        y += int(min(w, h) * 0.022)
        if y > h * 0.88:
            break
    return img


def _draw_lined_grid_notebook(w: int, h: int, rng: random.Random, np_rng: np.random.Generator, fonts: List[str], is_grid: bool) -> Image.Image:
    img = _make_paper(w, h, rng, np_rng, aged=False)
    draw = ImageDraw.Draw(img)
    line_col = (165, 198, 224) if not is_grid else (175, 212, 195)
    margin_col = (220, 145, 145)
    step = int(min(w, h) * (0.026 if is_grid else 0.032))
    top_y = int(h * 0.09)
    for y in range(top_y, int(h * 0.94), step):
        draw.line([(int(w * 0.04), y), (int(w * 0.96), y)], fill=line_col, width=1)
    if is_grid:
        for x in range(int(w * 0.04), int(w * 0.96), step):
            draw.line([(x, top_y), (x, int(h * 0.94))], fill=line_col, width=1)
    else:
        mx = int(w * 0.13)
        draw.line([(mx, int(h * 0.04)), (mx, int(h * 0.96))], fill=margin_col, width=2)

    f_hdr = _load_font(fonts, int(min(w, h) * 0.025), idx=10)
    f_txt = _load_font(fonts, int(min(w, h) * 0.019), idx=11)
    draw.text((int(w * 0.15), int(h * 0.045)), "Rehearsal Schedule & Form Notes — Oct 14", fill=(40, 45, 65), font=f_hdr)
    notes = [
        "1. Check intonation in bars 24-38 (violins & viola).",
        "2. Balance woodwind entrance at Letter C (piano subito).",
        "3. Confirm page-turn cues before the Recapitulation.",
        "4. Tempo check: quarter = 108 mm for Finale opening.",
        "5. Acoustic reflection test in hall balcony (rows D-F).",
        "6. Bowing alignment for cellos in syncopated passage.",
    ]
    ny = top_y + int(step * 0.25)
    for line in notes:
        draw.text((int(w * 0.15), ny), line, fill=(45, 50, 75), font=f_txt)
        ny += step * 2
    return img


def _draw_chord_lyric_sheet(w: int, h: int, rng: random.Random, np_rng: np.random.Generator, fonts: List[str], variant: int) -> Image.Image:
    img = _make_paper(w, h, rng, np_rng, aged=False)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(fonts, int(min(w, h) * 0.034), idx=8)
    f_chord = _load_font(fonts, int(min(w, h) * 0.021), idx=8)
    f_lyric = _load_font(fonts, int(min(w, h) * 0.020), idx=10)
    mx = int(w * 0.08)
    y = int(h * 0.07)
    draw.text((mx, y), "AUTUMN ROAD — GUITAR CHORDS & LYRICS (CAPO 2)", fill=(20, 20, 20), font=f_title)
    y += int(h * 0.065)

    # Draw 6 guitar fretboard chord diagrams (strong visual confounder: grid + black dots!)
    chords = [
        ("G", [3, 2, 0, 0, 0, 3]),
        ("Em7", [0, 2, 2, 0, 3, 3]),
        ("Cadd9", [-1, 3, 2, 0, 3, 3]),
        ("D/F#", [2, 0, 0, 2, 3, 2]),
        ("Am7", [-1, 0, 2, 0, 1, 0]),
        ("D7", [-1, -1, 0, 2, 1, 2]),
    ]
    box_w = int((w - 2 * mx) / 7.5)
    box_h = int(box_w * 1.15)
    for idx, (cname, frets) in enumerate(chords):
        bx = mx + idx * int(box_w * 1.22)
        draw.text((bx + box_w // 4, y), cname, fill=(20, 20, 20), font=f_chord)
        top = y + int(min(w, h) * 0.032)
        # Nut + 4 frets
        draw.line([(bx, top), (bx + box_w, top)], fill=(15, 15, 15), width=4)
        for fr in range(1, 5):
            fy = top + int(fr * box_h / 4)
            draw.line([(bx, fy), (bx + box_w, fy)], fill=(45, 45, 45), width=2)
        for st in range(6):
            sx = bx + int(st * box_w / 5)
            draw.line([(sx, top), (sx, top + box_h)], fill=(45, 45, 45), width=2)
            fr = frets[st]
            if fr > 0:
                dy = top + int((fr - 0.5) * box_h / 4)
                r = max(4, box_w // 14)
                draw.ellipse((sx - r, dy - r, sx + r, dy + r), fill=(15, 15, 15))
            elif fr == 0:
                r = max(3, box_w // 18)
                draw.ellipse((sx - r, top - 2 * r - 4, sx + r, top - 4), outline=(25, 25, 25), width=2)

    y += box_h + int(h * 0.08)
    blocks = [
        ("G                Em7          Cadd9          D/F#", "Down by the river where the silver willows bend,"),
        ("G                Em7          Am7            D7", "We sang the old refrain until the evening's end."),
        ("Cadd9            D/F#         G              Em7", "No written staff, just chords above the spoken line,"),
        ("Am7              D7           G", "A simple folk progression keeping steady time."),
    ]
    for ch_line, lyr_line in blocks:
        draw.text((mx, y), ch_line, fill=(30, 55, 125), font=f_chord)
        y += int(min(w, h) * 0.030)
        draw.text((mx, y), lyr_line, fill=(25, 25, 25), font=f_lyric)
        y += int(min(w, h) * 0.048)
    return img


def _draw_table_diagram(w: int, h: int, rng: random.Random, np_rng: np.random.Generator, fonts: List[str], variant: int) -> Image.Image:
    img = _make_paper(w, h, rng, np_rng, aged=False)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(fonts, int(min(w, h) * 0.030), idx=7)
    f_cell = _load_font(fonts, int(min(w, h) * 0.018), idx=10)
    mx = int(w * 0.07)
    y = int(h * 0.07)
    draw.text((mx, y), "CATALOG OF SYMPHONIC MOVEMENTS & TONAL PLAN", fill=(20, 20, 20), font=f_title)
    y += int(h * 0.06)

    cols = [mx, int(w * 0.22), int(w * 0.50), int(w * 0.68), int(w * 0.82), w - mx]
    rows_data = [
        ["Catalog", "Work Title", "Key", "Meter", "Bars"],
        ["Op. 12/1", "Overture in D", "D maj", "4/4", "214"],
        ["Op. 12/2", "Intermezzo Pastorale", "G maj", "6/8", "128"],
        ["Op. 15/1", "String Quartet No. 2", "C min", "3/4", "306"],
        ["Op. 18/3", "Variations on a Chorale", "F maj", "2/2", "184"],
        ["Op. 21/1", "Nocturne for Winds", "Bb maj", "3/8", "142"],
        ["Op. 24/4", "Finale alla Marcia", "D maj", "2/4", "256"],
    ]
    row_h = int(h * 0.052)
    for r_idx, row in enumerate(rows_data):
        ry0 = y + r_idx * row_h
        ry1 = ry0 + row_h
        if r_idx == 0:
            draw.rectangle((cols[0], ry0, cols[-1], ry1), fill=(228, 232, 238))
        draw.rectangle((cols[0], ry0, cols[-1], ry1), outline=(45, 45, 45), width=2)
        for c_idx, val in enumerate(row):
            draw.line([(cols[c_idx], ry0), (cols[c_idx], ry1)], fill=(45, 45, 45), width=2)
            draw.text((cols[c_idx] + 10, ry0 + row_h // 4), val, fill=(20, 20, 20), font=f_cell)

    # Schematic formal diagram below table (boxes + arrows)
    dy = y + (len(rows_data) + 1) * row_h
    labels = ["Exposition\n(I -> V)", "Development\n(vi -> ii -> V)", "Recapitulation\n(I -> I)", "Coda\n(I)"]
    bw = int((w - 2 * mx - 90) / 4)
    bh = int(h * 0.14)
    for idx, lab in enumerate(labels):
        bx = mx + idx * (bw + 30)
        draw.rectangle((bx, dy, bx + bw, dy + bh), outline=(30, 30, 30), width=3)
        draw.multiline_text((bx + 14, dy + bh // 4), lab, fill=(25, 25, 25), font=f_cell)
        if idx < len(labels) - 1:
            ay = dy + bh // 2
            draw.line([(bx + bw, ay), (bx + bw + 28, ay)], fill=(30, 30, 30), width=3)
    return img


def _draw_unreadable_glare_blur(w: int, h: int, rng: random.Random, np_rng: np.random.Generator) -> Image.Image:
    """Create a genuinely unreadable overexposed glare + heavy blur negative control."""
    # Start from blank staves with faint blurred dark blobs, then obliterate with blur + glare
    img = _draw_blank_staves(w, h, rng, np_rng, aged=True, hand_ruled=False)
    img = img.filter(ImageFilter.GaussianBlur(radius=16.0))
    arr = np.asarray(img, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h * 0.48, w * 0.52
    dist = np.sqrt(((xx - cx) / (w * 0.42)) ** 2 + ((yy - cy) / (h * 0.42)) ** 2)
    glare = np.clip(1.0 - 0.55 * dist, 0.25, 1.0)
    # Wash out to near-white specular glare (residual contrast unreadable)
    arr = arr * 0.18 + 250.0 * 0.82 * glare[:, :, None] + 245.0 * 0.82 * (1.0 - glare[:, :, None])
    arr += np_rng.normal(0.0, 2.5, size=(h, w, 1)).astype(np.float32)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def build_nc_v03(
    out_dir: pathlib.Path,
    empty_gt_path: pathlib.Path,
    seed: int = 20261203,
    *,
    degradation_scheme: str = "legacy",
    clean_ratio: Optional[float] = None,
    variance_v3_artifacts: bool = False,
) -> List[Dict[str, Any]]:
    """Build 20 NC-v0.3 pages: 50/50 clean/photo (or configurable clean_ratio), 40% landscape, 30% blank, 30% prose, 40% hard confounders."""
    if degradation_scheme not in VALID_DEGRADATION_SCHEMES:
        raise ValueError(f"Unsupported degradation_scheme: {degradation_scheme!r}")
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    fonts = _discover_fonts()
    img_dir = out_dir / "images"
    prm_dir = out_dir / "params"
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="ns03_nc_", dir=TEMP_ROOT))

    # 20 specs: (slug, nc_type, is_photo, is_landscape, jpeg_q, profile, strength)
    specs = [
        # 6 Blank Staves (30% <= 35%): 3 clean, 3 photo; 2 landscape
        ("nc03-blank-staff-01", "blank_staff", False, False, None, None, 0.0),
        ("nc03-blank-staff-02", "blank_staff", False, True, None, None, 0.0),
        ("nc03-blank-staff-03", "blank_staff", False, False, None, None, 0.0),
        ("nc03-blank-staff-04", "blank_staff", True, False, 88, "phone-photo", 0.55),
        ("nc03-blank-staff-05", "blank_staff", True, True, 72, "archival-manuscript", 0.65),
        ("nc03-blank-staff-06", "blank_staff", True, False, 52, "sheet-music", 0.72),
        # 6 Prose / Titles (30% <= 35%): 3 clean, 3 photo; 2 landscape
        ("nc03-prose-01", "program_notes", False, False, None, None, 0.0),
        ("nc03-prose-02", "program_notes", False, True, None, None, 0.0),
        ("nc03-prose-03", "program_notes", False, False, None, None, 0.0),
        ("nc03-prose-04", "program_notes", True, False, 86, "office-scan", 0.50),
        ("nc03-prose-05", "program_notes", True, True, 68, "phone-photo", 0.62),
        ("nc03-prose-06", "program_notes", True, False, 46, "photocopy-xerox", 0.75),
        # 8 Hard Confounders (40% >= 30%): 4 clean, 4 photo; 4 landscape
        ("nc03-hard-lined-01", "hard_confounder_lined_grid", False, False, None, None, 0.0),
        ("nc03-hard-grid-02", "hard_confounder_lined_grid", True, True, 76, "phone-photo", 0.58),
        ("nc03-hard-chord-lyric-01", "hard_confounder_chord_lyric", False, True, None, None, 0.0),
        ("nc03-hard-chord-lyric-02", "hard_confounder_chord_lyric", True, False, 90, "sheet-music", 0.52),
        ("nc03-hard-table-01", "hard_confounder_table_diagram", False, True, None, None, 0.0),
        ("nc03-hard-table-02", "hard_confounder_table_diagram", True, False, 58, "office-scan", 0.64),
        ("nc03-hard-handruled-01", "hard_confounder_hand_ruled_blank", False, False, None, None, 0.0),
        ("nc03-hard-glareblur-01", "hard_confounder_unreadable_glare_blur", True, True, 42, "phone-photo", 0.80),
    ]

    clean_override: Optional[List[bool]] = None
    if clean_ratio is not None:
        clean_override = plan_clean_degraded_split(len(specs), clean_ratio, seed=seed + 77)

    records: List[Dict[str, Any]] = []
    try:
        for idx, (slug, nc_type, is_photo_default, is_land, jq, prof, strength) in enumerate(specs):
            is_photo = (not clean_override[idx]) if clean_override is not None else is_photo_default
            eff_jq = int(jq or (52 + (idx * 17) % 38))
            eff_strength = float(strength if strength > 0.0 else (0.52 + (idx % 5) * 0.06))
            w, h = (2100, 1485) if is_land else (1485, 2100)
            if nc_type == "blank_staff":
                img = _draw_blank_staves(w, h, rng, np_rng, aged=(idx % 2 == 1), hand_ruled=False)
            elif nc_type == "program_notes":
                img = _draw_prose_page(w, h, rng, np_rng, fonts, variant=idx)
            elif nc_type == "hard_confounder_lined_grid":
                img = _draw_lined_grid_notebook(w, h, rng, np_rng, fonts, is_grid=("grid" in slug))
            elif nc_type == "hard_confounder_chord_lyric":
                img = _draw_chord_lyric_sheet(w, h, rng, np_rng, fonts, variant=idx)
            elif nc_type == "hard_confounder_table_diagram":
                img = _draw_table_diagram(w, h, rng, np_rng, fonts, variant=idx)
            elif nc_type == "hard_confounder_hand_ruled_blank":
                img = _draw_blank_staves(w, h, rng, np_rng, aged=True, hand_ruled=True)
            elif nc_type == "hard_confounder_unreadable_glare_blur":
                img = _draw_unreadable_glare_blur(w, h, rng, np_rng)
            else:
                raise ValueError(f"Unknown NC type: {nc_type}")

            params: Optional[Dict[str, Any]] = None
            extra_tags: List[str] = []
            if nc_type == "hard_confounder_unreadable_glare_blur":
                extra_tags.extend(["glare", "blur", "unreadable"])
            use_mix = "variance_v5" if (is_photo and degradation_scheme == "variance_v5") else None
            if is_photo:
                raw_png = tmp_dir / f"{slug}_clean.png"
                img.convert("RGB").save(raw_png, format="PNG")
                dst_img = img_dir / f"{slug}.jpg"
                dst_prm = prm_dir / f"{slug}_params.json"
                params = run_photo_degrade(
                    raw_png,
                    dst_img,
                    dst_prm,
                    profile=None if use_mix else (prof or "phone-photo"),
                    profile_mix=use_mix,
                    variance_v3_artifacts=variance_v3_artifacts,
                    seed=seed + 1000 + idx * 37,
                    strength=eff_strength,
                    jpeg_quality=eff_jq,
                    scale_min=0.82,
                    max_width=2100,
                )
            else:
                dst_img = img_dir / f"{slug}.png"
                dst_img.parent.mkdir(parents=True, exist_ok=True)
                img.convert("RGB").save(dst_img, format="PNG")

            with Image.open(dst_img) as final_im:
                final_im.load()
                fw, fh = final_im.size
                expect_staves = nc_type in ("blank_staff", "hard_confounder_hand_ruled_blank")
                ss_med = measure_staff_space_px(final_im, expect_staves=expect_staves)
                phot = measure_photometry(final_im)
                geom = extract_geometry_from_params(params)
                opt = extract_optics_codec(
                    final_im,
                    dst_img,
                    params=params,
                    explicit_blur_px=12.0 if nc_type == "hard_confounder_unreadable_glare_blur" else 0.0,
                )
                cap_tags = extract_capture_artifacts(
                    final_im, params, geom, phot, opt, profile=prof, extra_tags=extra_tags
                )

            rec = {
                "page_id": slug,
                "work_id": f"work-{slug}",
                "split": "dev-v1",
                "domain": "RWP" if is_photo else "CDR",
                "complexity_tier": "T0",
                "visual_tier": "H" if is_photo else "E",
                "visual_severity": "V4" if nc_type == "hard_confounder_unreadable_glare_blur" else ("V3" if is_photo else "V1"),
                "repertoire_stratum": "T1.1",
                "orientation": "landscape" if fw > fh else "portrait",
                "width": fw,
                "height": fh,
                "staff_space_px": {"median": ss_med},
                "geometry": geom,
                "photometry": phot,
                "optics_codec": opt,
                "capture_artifacts": cap_tags,
                "engraver_backend": "synthetic_nc",
                "font": "system_sans_serif",
                "dpi_bucket": classify_dpi_bucket(200),
                "v64_style_tags": [],
                "tuplet_style": None,
                "engraving_variance": build_engraving_variance_metadata(
                    engraver_backend="synthetic_nc",
                    font="system_sans_serif",
                    v64_preset=None,
                    v64_style_tags=[],
                ),
                "degradation_scheme": degradation_scheme if is_photo else "clean",
                "provenance": {
                    "source_dataset": f"northstar-v0.3-nc({'photo-degrade:' + (use_mix or prof or 'phone-photo') if is_photo else 'clean'})",
                    "gt_verification": "born_digital_canonical",
                    "source_type": "negative_control_photo" if is_photo else "negative_control_clean",
                },
                "license": {
                    "music_license": "CC0-1.0",
                    "image_license": "CC0-1.0",
                },
                "image_path": str(dst_img),
                "gt_musicxml": str(empty_gt_path),
                "is_negative_control": True,
                "negative_control_type": nc_type,
            }
            records.append(rec)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return records


# ---------------------------------------------------------------------------
# Part 2: Multi-Engraver Protocol-B CDR (28 pages across 7 engravers)
# ---------------------------------------------------------------------------


def _infer_era_for_work(work_id: str, page_id: str = "") -> str:
    """Infer NorthStar era bucket ('<=18c', '19c', '20c_21c') from work_id/page_id."""
    s = f"{work_id} {page_id}".lower()
    if any(k in s for k in ("bach", "haydn", "mozart", "handel", "vivaldi", "scarlatti", "telemann", "strathspey", "fiddle")):
        return "<=18c"
    if any(k in s for k in ("joplin", "schoenberg", "debussy", "ravel", "stravinsky", "bartok", "prokofiev", "gershwin", "repeats-melody")):
        return "20c_21c"
    return "19c"


def _dhash64(img_path: pathlib.Path) -> Optional[int]:
    try:
        with Image.open(img_path) as im:
            im = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
            px = list(im.get_flattened_data())
            h = 0
            for r in range(8):
                for c in range(8):
                    h = (h << 1) | (1 if px[r * 9 + c] > px[r * 9 + c + 1] else 0)
            return h
    except Exception:
        return None


def _render_verovio_single_page(
    xml_path: pathlib.Path,
    dst_png: pathlib.Path,
    *,
    font: str = "Leipzig",
    landscape: bool = False,
    scale: int = 38,
    dpi: int = 200,
    v64_preset: Optional[Mapping[str, Any]] = None,
    seed: Optional[int] = None,
) -> bool:
    tk = verovio.toolkit()
    opts = build_verovio_options_for_preset(
        font=font,
        landscape=landscape,
        scale=scale,
        v64_preset=v64_preset,
    )
    tk.setOptions(opts)
    xml_raw = xml_path.read_text(encoding="utf-8", errors="replace")
    if v64_preset:
        styled_xml, _tup_meta = apply_musicxml_tuplet_style(
            xml_raw,
            v64_preset,
            seed=int(seed or 20261203),
            key=f"verovio:{xml_path.stem}",
        )
        tk.loadData(styled_xml)
    else:
        tk.loadFile(str(xml_path))
    # Auto-shrink scale slightly if >1 page so single-page GT matches 100%
    cur_scale = scale
    while tk.getPageCount() > 1 and cur_scale > 22:
        cur_scale -= 3
        tk.setOptions({"scale": cur_scale})
        tk.redoLayout()
    if tk.getPageCount() != 1:
        return False
    svg = tk.renderToSVG(1)
    if v64_preset:
        try:
            import jit_svg_perturb  # type: ignore

            pt_mode = str(v64_preset.get("svg_print_tech") or "clean_vector")
            svg_rng = _deterministic_rng(int(seed or 20261203), "svg_perturb", xml_path.stem)
            svg_out = jit_svg_perturb.perturb_verovio_svg(
                svg,
                svg_rng,
                mode=pt_mode,
                allow_glyph_mix=True,
                enable_tuplet_perturb=True,
                text_font_family=str(v64_preset.get("musescore_text_font") or "") or None,
                enable_v64_perturb=True,
            )
            if isinstance(svg_out, tuple):
                svg = svg_out[0]
            elif isinstance(svg_out, str):
                svg = svg_out
            if isinstance(v64_preset, dict):
                v64_preset["svg_perturb_applied"] = True
        except Exception as exc:
            print(
                f"[WARN] jit_svg_perturb failed on {xml_path.stem}: {exc}; "
                "downgrading print_technology to digital_vector",
                flush=True,
            )
            if isinstance(v64_preset, dict):
                v64_preset["svg_print_tech"] = "clean_vector"
                v64_preset["print_technology"] = "digital_vector"
                v64_preset["svg_perturb_applied"] = False
    base_w = 2100 if landscape else 1650
    target_w = max(900, min(2480, int(round(base_w * (int(dpi) / 200.0)))))
    png_bytes = resvg_py.svg_to_bytes(svg_string=svg, width=target_w, background="#ffffff")
    with Image.open(io.BytesIO(png_bytes)) as im:
        im.load()
        rgb = im.convert("RGB")
        dst_png.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(dst_png, format="PNG")
    return dst_png.is_file()


def _render_musescore_single_page(
    xml_path: pathlib.Path,
    dst_png: pathlib.Path,
    *,
    engraving_font: Optional[str] = None,
    text_font: Optional[str] = None,
    dpi: int = 200,
    page_size: Optional[str] = None,
    v64_preset: Optional[Mapping[str, Any]] = None,
    seed: Optional[int] = None,
) -> bool:
    ms_tmp = pathlib.Path(tempfile.mkdtemp(prefix=f"ms4_{os.getpid()}_", dir=TEMP_ROOT))
    out_dir = ms_tmp / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        env = _subproc_env({"TEMP": str(ms_tmp), "TMP": str(ms_tmp)})
        # NEVER set QT_QPA_PLATFORM=offscreen on Windows
        env.pop("QT_QPA_PLATFORM", None)
        if v64_preset is not None:
            # Emit full M0-M10 .mss style sheet + GT-invariant MusicXML <tuplet> copy
            render_xml = ms_tmp / xml_path.name
            xml_raw = xml_path.read_text(encoding="utf-8", errors="replace")
            styled_xml, _tup_meta = apply_musicxml_tuplet_style(
                xml_raw,
                v64_preset,
                seed=int(seed or 20261203),
                key=f"musescore:{xml_path.stem}",
            )
            render_xml.write_text(styled_xml, encoding="utf-8")
            mss_path = ms_tmp / "v64_style.mss"
            mss_xml = build_musescore_style_mss(
                v64_preset,
                engraving_font=engraving_font,
                text_font=text_font,
                page_size=page_size,
            )
            mss_path.write_text(mss_xml, encoding="utf-8")
            out_base = out_dir / "page.png"
            cmd = [
                str(MUSESCORE_EXE),
                "-F",
                "-S", str(mss_path),
                "-r", str(int(dpi)),
                "-o", str(out_base),
                str(render_xml),
            ]
            res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
            if res.returncode != 0:
                return False
            pngs = sorted(out_dir.glob("page*.png"))
        else:
            use_score_render = bool(engraving_font or text_font or page_size) and SCORE_RENDER_EXE.is_file()
            if use_score_render:
                in_dir = ms_tmp / "in"
                in_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(xml_path, in_dir / xml_path.name)
                cmd = [
                    str(SCORE_RENDER_EXE),
                    "--input", str(in_dir),
                    "--out", str(out_dir),
                    "--renderer", "musescore",
                    "--musescore-dpi", str(int(dpi)),
                    "--require-backend",
                ]
                if engraving_font:
                    cmd.extend(["--musescore-fonts", engraving_font])
                if text_font:
                    cmd.extend(["--musescore-text-fonts", text_font])
                if page_size:
                    cmd.extend(["--musescore-page-sizes", page_size])
                res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
                if res.returncode != 0:
                    return False
                pngs = sorted(out_dir.glob("*.png"))
            else:
                out_base = out_dir / "page.png"
                cmd = [str(MUSESCORE_EXE), "-r", str(int(dpi)), "-o", str(out_base), str(xml_path)]
                res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=90)
                if res.returncode != 0:
                    return False
                pngs = sorted(out_dir.glob("page*.png"))
        if len(pngs) != 1:
            return False
        with Image.open(pngs[0]) as im:
            im.load()
            # Composite RGBA on pure white so 0 uncomposited RGBA
            if im.mode == "RGBA":
                bg = Image.new("RGB", im.size, (255, 255, 255))
                bg.paste(im, mask=im.split()[3])
                rgb = bg
            else:
                rgb = im.convert("RGB")
            dst_png.parent.mkdir(parents=True, exist_ok=True)
            rgb.save(dst_png, format="PNG")
        return dst_png.is_file()
    finally:
        shutil.rmtree(ms_tmp, ignore_errors=True)


def _render_lilypond_single_page(
    xml_path: pathlib.Path,
    dst_png: pathlib.Path,
    *,
    dpi: int = 200,
    v64_preset: Optional[Mapping[str, Any]] = None,
    no_page_layout: bool = True,
    seed: Optional[int] = None,
) -> bool:
    lp_tmp = pathlib.Path(tempfile.mkdtemp(prefix="lp_", dir=TEMP_ROOT))
    try:
        lp_py = LILYPOND_BIN_DIR / "python.exe"
        m2ly = LILYPOND_BIN_DIR / "musicxml2ly.py"
        lp_exe = LILYPOND_BIN_DIR / "lilypond.exe"
        ly_path = lp_tmp / "score.ly"
        input_xml = xml_path
        if v64_preset:
            xml_raw = xml_path.read_text(encoding="utf-8", errors="replace")
            styled_xml, _tup_meta = apply_musicxml_tuplet_style(
                xml_raw,
                v64_preset,
                seed=int(seed or 20261203),
                key=f"lilypond:{xml_path.stem}",
            )
            input_xml = lp_tmp / xml_path.name
            input_xml.write_text(styled_xml, encoding="utf-8")
        m2ly_cmd = [str(lp_py), str(m2ly), "--nd", "--nrp"]
        if no_page_layout:
            m2ly_cmd.append("--no-page-layout")
        m2ly_cmd.extend(["-o", str(ly_path), str(input_xml)])
        res1 = subprocess.run(
            m2ly_cmd,
            env=_subproc_env(),
            capture_output=True,
            text=True,
            timeout=60,
        )
        if res1.returncode != 0 or not ly_path.is_file():
            return False
        ly_orig = _REMOVE_EMPTY_STAVES_RE.sub("", ly_path.read_text(encoding="utf-8", errors="replace"))
        paper_extras, layout_block = build_lilypond_style_blocks(v64_preset)
        staff_sizes: Tuple[float, ...] = (17.0, 14.0)
        if v64_preset:
            pref_sz = float(v64_preset.get("lilypond_staff_size") or 17.0)
            staff_sizes = (pref_sz, min(14.0, pref_sz - 2.5))
        pngs: List[pathlib.Path] = []
        for staff_sz in staff_sizes:
            for old_p in lp_tmp.glob("render*.png"):
                old_p.unlink(missing_ok=True)
            ly_txt = (
                f"#(set-global-staff-size {staff_sz})\n"
                f"\\paper {{ page-count = #1 tagline = ##f {paper_extras}}}\n"
                + layout_block
                + ly_orig
            )
            ly_path.write_text(ly_txt, encoding="utf-8")

            out_prefix = lp_tmp / "render"
            res2 = subprocess.run(
                [str(lp_exe), "--png", f"-dresolution={int(dpi)}", "-o", str(out_prefix), str(ly_path)],
                env=_subproc_env(),
                capture_output=True,
                text=True,
                timeout=90,
            )
            if res2.returncode != 0:
                continue
            pngs = sorted(lp_tmp.glob("render*.png"))
            if len(pngs) == 1:
                break
        if len(pngs) != 1:
            return False
        with Image.open(pngs[0]) as im:
            im.load()
            if im.mode == "RGBA":
                bg = Image.new("RGB", im.size, (255, 255, 255))
                bg.paste(im, mask=im.split()[3])
                rgb = bg
            else:
                rgb = im.convert("RGB")
            dst_png.parent.mkdir(parents=True, exist_ok=True)
            rgb.save(dst_png, format="PNG")
        return dst_png.is_file()
    finally:
        shutil.rmtree(lp_tmp, ignore_errors=True)


def _render_osmd_batch(jobs: List[Dict[str, Any]]) -> Dict[str, bool]:
    """Render a small batch of MusicXML files via D:\\tmp\\osmd-runner\\render_osmd_batch.mjs."""
    osmd_tmp = pathlib.Path(tempfile.mkdtemp(prefix="osmd_", dir=TEMP_ROOT))
    jobs_json = osmd_tmp / "jobs.json"
    res_jsonl = osmd_tmp / "results.jsonl"
    jobs_json.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    ok_map: Dict[str, bool] = {}
    try:
        cmd = [
            "node",
            str(OSMD_RUNNER_MJS),
            str(jobs_json),
            str(res_jsonl),
            "--scale", "1.5",
            "--disk-cache-dir", str(pathlib.Path(TEMP_ROOT) / "osmd_cache"),
            "--crash-dumps-dir", str(pathlib.Path(TEMP_ROOT) / "osmd_crashes"),
        ]
        res = subprocess.run(cmd, env=_subproc_env(), capture_output=True, text=True, timeout=180)
        if res.returncode != 0:
            print(f"[WARN] OSMD batch rc={res.returncode}: {res.stderr[:400]}")
        if res_jsonl.is_file():
            for line in res_jsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                jid = str(row.get("score_id", ""))
                ok_map[jid] = bool(row.get("ok")) and pathlib.Path(row.get("png_path", "")).is_file()
        # Normalize OSMD outputs to RGB PNG (zero RGBA)
        for job in jobs:
            p = pathlib.Path(job["png_path"])
            if p.is_file():
                with Image.open(p) as im:
                    im.load()
                    if im.mode != "RGB":
                        bg = Image.new("RGB", im.size, (255, 255, 255))
                        if im.mode == "RGBA":
                            bg.paste(im, mask=im.split()[3])
                        else:
                            bg = im.convert("RGB")
                        bg.save(p, format="PNG")
    finally:
        shutil.rmtree(osmd_tmp, ignore_errors=True)
    return ok_map


def _make_cdr_record(
    *,
    page_id: str,
    work_id: str,
    paired_anchor_id: str,
    engraver: str,
    complexity_tier: str,
    repertoire_stratum: str,
    era: str,
    source_dataset: str,
    source_type: str,
    music_license: str,
    image_license: str,
    dst_img: pathlib.Path,
    dst_gt: pathlib.Path,
    engraver_backend: Optional[str] = None,
    font: Optional[str] = None,
    text_font: Optional[str] = None,
    dpi_bucket: str = "dpi_190_240",
    v64_style_tags: Optional[Sequence[str]] = None,
    v64_preset: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    with Image.open(dst_img) as im:
        im.load()
        fw, fh = im.size
        ss_med = measure_staff_space_px(im, expect_staves=True)
        phot = measure_photometry(im)
        geom = {"rotation_deg": 0.0, "keystone_x_deg": 0.0, "keystone_y_deg": 0.0}
        opt = extract_optics_codec(im, dst_img, params=None)
        cap_tags = extract_capture_artifacts(im, None, geom, phot, opt)

    eff_backend = engraver_backend
    if not eff_backend:
        el = engraver.lower()
        if "verovio" in el:
            eff_backend = "verovio"
        elif "musescore" in el:
            eff_backend = "musescore4"
        elif "lilypond" in el:
            eff_backend = "lilypond"
        elif "osmd" in el:
            eff_backend = "osmd"
        else:
            eff_backend = "external_engraver"

    eff_font = font
    if not eff_font:
        m = re.search(r"\(([^)]+)\)", engraver)
        eff_font = m.group(1) if m else ("Emmentaler" if eff_backend == "lilypond" else "default")

    eff_tags = list(v64_style_tags or [])
    eng_var = build_engraving_variance_metadata(
        engraver_backend=eff_backend,
        font=eff_font,
        text_font=text_font,
        v64_preset=v64_preset,
        v64_style_tags=eff_tags,
    )

    return {
        "page_id": page_id,
        "work_id": work_id,
        "split": "dev-v1",
        "domain": "CDR",
        "complexity_tier": complexity_tier,
        "tier": complexity_tier,
        "era": era,
        "visual_tier": "E",
        "visual_severity": "V1",
        "repertoire_stratum": repertoire_stratum,
        "paired_anchor_id": paired_anchor_id,
        "paired_protocol": "B",
        "orientation": "landscape" if fw > fh else "portrait",
        "width": fw,
        "height": fh,
        "staff_space_px": {"median": ss_med},
        "geometry": geom,
        "photometry": phot,
        "optics_codec": opt,
        "capture_artifacts": cap_tags,
        "engraver_backend": eff_backend,
        "font": eff_font,
        "dpi_bucket": dpi_bucket,
        "v64_style_tags": eff_tags,
        "tuplet_style": eng_var["tuplet_style"],
        "engraving_variance": eng_var,
        "degradation_scheme": "clean",
        "provenance": {
            "source_dataset": source_dataset,
            "engraver_or_publisher": engraver,
            "gt_verification": "born_digital_canonical",
            "source_type": source_type,
        },
        "license": {
            "music_license": music_license,
            "image_license": image_license,
        },
        "image_path": str(dst_img),
        "gt_musicxml": str(dst_gt),
        "is_negative_control": False,
    }


def build_multi_engraver_cdr(
    v02_cdr_pages: List[Dict[str, Any]],
    out_dir: pathlib.Path,
    *,
    enable_v64_style: bool = False,
    dpi_variance: bool = False,
    seed: int = 20261203,
) -> List[Dict[str, Any]]:
    """Build 28 Multi-Engraver Protocol-B CDR pages across 7 live engraver-font engines (4 works x 7 = 28).

    Every shared paired_anchor_id uses the EXACT same single-page MusicXML GT (n_gt > 0)
    and has ZERO overlap with D:\\tmp\\hw_scale_100x\\pre_engraved\\ (no zenodo:8305206).
    """
    img_dir = out_dir / "images"
    gt_dir = out_dir / "gt"
    img_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []

    preferred_slugs = [
        "cdr-fiddle-strathspey",
        "cdr-bach-bwv66.6",
        "cdr-bach-bwv244-15",
        "cdr-beethoven-ode-joy",
        "cdr-mozart-k545-1",
        "cdr-chopin-prelude-op28-7",
        "cdr-schoenberg-op19-2",
    ]
    by_pid = {p["page_id"]: p for p in v02_cdr_pages}
    candidates = [by_pid[s] for s in preferred_slugs if s in by_pid] + [
        p for p in v02_cdr_pages if p["page_id"] not in preferred_slugs and p["page_id"] != "cdr-repeats-melody"
    ]

    selected_live: List[Tuple[Dict[str, Any], pathlib.Path, Dict[str, pathlib.Path], Dict[str, Dict[str, Any]]]] = []
    for cand in candidates:
        if len(selected_live) >= 4:
            break
        stem = cand["page_id"].replace("cdr-", "")
        src_xml = pathlib.Path(cand["gt_musicxml"])
        if not src_xml.is_file():
            continue
        dst_gt = gt_dir / src_xml.name
        if not dst_gt.is_file():
            shutil.copy2(src_xml, dst_gt)

        idx = len(selected_live)
        paths = {
            "verovio-leipzig": img_dir / f"cdr-verovio-leipzig-{stem}.png",
            "verovio-bravura": img_dir / f"cdr-verovio-bravura-{stem}.png",
            "verovio-petaluma": img_dir / f"cdr-verovio-petaluma-{stem}.png",
            "musescore4-leland": img_dir / f"cdr-musescore4-leland-{stem}.png",
            "musescore4-bravura": img_dir / f"cdr-musescore4-bravura-{stem}.png",
            "lilypond": img_dir / f"cdr-lilypond-{stem}.png",
            "osmd-bravura": img_dir / f"cdr-osmd-bravura-{stem}.png",
        }
        eng_meta: Dict[str, Dict[str, Any]] = {}
        for eng_slug in paths:
            dpi_val, dpi_bkt = select_dpi_for_work(seed, f"{stem}:{eng_slug}", n_staves=2) if dpi_variance else (200, "dpi_190_240")
            preset = select_v64_style_preset(seed, f"{stem}:{eng_slug}") if enable_v64_style else None
            tags = list(preset["v64_style_tags"]) if preset else []
            eng_meta[eng_slug] = {"dpi": dpi_val, "dpi_bucket": dpi_bkt, "preset": preset, "tags": tags}

        if not _render_lilypond_single_page(
            dst_gt,
            paths["lilypond"],
            dpi=eng_meta["lilypond"]["dpi"],
            v64_preset=eng_meta["lilypond"]["preset"],
            seed=seed + idx * 11 + 4,
        ):
            print(f"[INFO] Skipping {stem} for live 7-engraver set (LilyPond != 1 page)")
            continue
        if not _render_musescore_single_page(
            dst_gt,
            paths["musescore4-leland"],
            engraving_font="Leland" if enable_v64_style else None,
            dpi=eng_meta["musescore4-leland"]["dpi"],
            text_font=(eng_meta["musescore4-leland"]["preset"] or {}).get("musescore_text_font") if enable_v64_style else None,
            page_size=(eng_meta["musescore4-leland"]["preset"] or {}).get("musescore_page_size") if enable_v64_style else None,
            v64_preset=eng_meta["musescore4-leland"]["preset"],
            seed=seed + idx * 11 + 5,
        ):
            paths["lilypond"].unlink(missing_ok=True)
            print(f"[INFO] Skipping {stem} for live 7-engraver set (MuseScore4 Leland != 1 page)")
            continue
        if not _render_musescore_single_page(
            dst_gt,
            paths["musescore4-bravura"],
            engraving_font="Bravura",
            dpi=eng_meta["musescore4-bravura"]["dpi"],
            text_font=(eng_meta["musescore4-bravura"]["preset"] or {}).get("musescore_text_font") if enable_v64_style else None,
            page_size=(eng_meta["musescore4-bravura"]["preset"] or {}).get("musescore_page_size") if enable_v64_style else None,
            v64_preset=eng_meta["musescore4-bravura"]["preset"],
            seed=seed + idx * 11 + 6,
        ):
            paths["lilypond"].unlink(missing_ok=True)
            paths["musescore4-leland"].unlink(missing_ok=True)
            print(f"[INFO] Skipping {stem} for live 7-engraver set (MuseScore4 Bravura != 1 page)")
            continue
        ok_v1 = _render_verovio_single_page(
            dst_gt,
            paths["verovio-leipzig"],
            font="Leipzig",
            landscape=(idx == 3),
            scale=38,
            dpi=eng_meta["verovio-leipzig"]["dpi"],
            v64_preset=eng_meta["verovio-leipzig"]["preset"],
            seed=seed + idx * 11 + 1,
        )
        ok_v2 = _render_verovio_single_page(
            dst_gt,
            paths["verovio-bravura"],
            font="Bravura",
            landscape=(idx == 2),
            scale=36,
            dpi=eng_meta["verovio-bravura"]["dpi"],
            v64_preset=eng_meta["verovio-bravura"]["preset"],
            seed=seed + idx * 11 + 2,
        )
        ok_v3 = _render_verovio_single_page(
            dst_gt,
            paths["verovio-petaluma"],
            font="Petaluma",
            landscape=False,
            scale=36,
            dpi=eng_meta["verovio-petaluma"]["dpi"],
            v64_preset=eng_meta["verovio-petaluma"]["preset"],
            seed=seed + idx * 11 + 3,
        )
        if not (ok_v1 and ok_v2 and ok_v3):
            for k, p in paths.items():
                if k != "osmd-bravura":
                    p.unlink(missing_ok=True)
            continue

        selected_live.append((cand, dst_gt, paths, eng_meta))

    if len(selected_live) < 4:
        raise RuntimeError(f"Could only render {len(selected_live)}/4 live 7-engraver works")

    osmd_jobs = []
    for idx, (cand, dst_gt, paths, _eng_meta) in enumerate(selected_live):
        stem = cand["page_id"].replace("cdr-", "")
        osmd_jobs.append({
            "score_id": stem,
            "xml_path": str(dst_gt),
            "png_path": str(paths["osmd-bravura"]),
            "viewport_w": 1150 if idx != 3 else 1350,
            "zoom": 0.92,
            "margin_px": 36,
            "font": "Bravura",
            "drawing_params": "default" if idx % 2 == 0 else "compact",
            "draw_title": False,
        })
    osmd_ok = _render_osmd_batch(osmd_jobs)

    engraver_specs = (
        ("verovio-leipzig", "verovio", "Leipzig", "Verovio (Leipzig)", "northstar-v0.3-live-verovio(font=Leipzig)"),
        ("verovio-bravura", "verovio", "Bravura", "Verovio (Bravura)", "northstar-v0.3-live-verovio(font=Bravura)"),
        ("verovio-petaluma", "verovio", "Petaluma", "Verovio (Petaluma)", "northstar-v0.3-live-verovio(font=Petaluma)"),
        ("musescore4-leland", "musescore4", "Leland", "MuseScore 4 (Leland)", "northstar-v0.3-live-musescore4(font=Leland)"),
        ("musescore4-bravura", "musescore4", "Bravura", "MuseScore 4 (Bravura)", "northstar-v0.3-live-musescore4(font=Bravura)"),
        ("lilypond", "lilypond", "Emmentaler", "LilyPond 2.24", "northstar-v0.3-live-lilypond(2.24.4)"),
        ("osmd-bravura", "osmd", "Bravura", "OSMD (Bravura)", "northstar-v0.3-live-osmd(font=Bravura)"),
    )

    for cand, dst_gt, paths, eng_meta in selected_live:
        stem = cand["page_id"].replace("cdr-", "")
        if not osmd_ok.get(stem) or not paths["osmd-bravura"].is_file():
            raise RuntimeError(f"OSMD render failed for {stem}")

        anchor_id = cand.get("paired_anchor_id") or f"anchor-{stem}"
        work_id = cand["work_id"]
        ct = cand["complexity_tier"]
        rs = cand["repertoire_stratum"]
        ml = cand["license"]["music_license"]
        era = cand.get("era") or _infer_era_for_work(work_id, cand["page_id"])

        for eng_slug, backend_id, font_name, eng_name, src_ds in engraver_specs:
            em = eng_meta[eng_slug]
            records.append(
                _make_cdr_record(
                    page_id=f"cdr-{eng_slug}-{stem}",
                    work_id=work_id,
                    paired_anchor_id=anchor_id,
                    engraver=eng_name,
                    complexity_tier=ct,
                    repertoire_stratum=rs,
                    era=era,
                    source_dataset=src_ds,
                    source_type="born_digital_render",
                    music_license=ml,
                    image_license="CC0-1.0",
                    dst_img=paths[eng_slug],
                    dst_gt=dst_gt,
                    engraver_backend=backend_id,
                    font=font_name,
                    text_font=(em["preset"] or {}).get("musescore_text_font"),
                    dpi_bucket=em["dpi_bucket"],
                    v64_style_tags=em["tags"],
                    v64_preset=em["preset"],
                )
            )

    return records


# ---------------------------------------------------------------------------
# Part 3: Varied-Severity RWP & ALS (24 pages: 12 RWP + 12 ALS)
# ---------------------------------------------------------------------------


def build_varied_rwp_als(
    v02_cdr_pages: List[Dict[str, Any]],
    out_dir: pathlib.Path,
    seed: int = 20261209,
    *,
    degradation_scheme: str = "legacy",
    clean_ratio: Optional[float] = None,
    enable_v64_style: bool = False,
    dpi_variance: bool = False,
    variance_v3_artifacts: bool = False,
) -> List[Dict[str, Any]]:
    """Build 24 varied-severity RWP (12) + ALS (12) pages with real JPEG q in [40, 92] and >=33% landscape."""
    if degradation_scheme not in VALID_DEGRADATION_SCHEMES:
        raise ValueError(f"Unsupported degradation_scheme: {degradation_scheme!r}")
    img_dir = out_dir / "images"
    gt_dir = out_dir / "gt"
    prm_dir = out_dir / "params"
    img_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    prm_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="ns03_rwp_als_", dir=TEMP_ROOT))

    # Pick 12 diverse v0.2 works across tiers
    selected = v02_cdr_pages[:12]
    if len(selected) < 12:
        raise RuntimeError(f"Expected >=12 v0.2 CDR works, found {len(selected)}")

    # ALS profiles (12): varied severity V2..V4, q in [48, 92], first 4 works rendered landscape -> 8/24 = 33.3% landscape
    als_configs = [
        ("archival-manuscript", 0.42, 88, 0.90, "M", "V2"),
        ("office-scan",         0.50, 82, 0.85, "M", "V2"),
        ("book-gutter-bend",    0.65, 74, 0.78, "H", "V3"),
        ("photocopy-xerox",     0.72, 60, 0.62, "H", "V3"),
        ("archival-manuscript", 0.58, 78, 0.82, "M", "V2"),
        ("book-gutter-bend",    0.78, 64, 0.68, "H", "V3"),
        ("photocopy-xerox",     0.85, 48, 0.56, "B", "V4"),
        ("office-scan",         0.38, 92, 0.94, "M", "V2"),
        ("archival-manuscript", 0.74, 66, 0.64, "H", "V3"),
        ("book-gutter-bend",    0.60, 80, 0.84, "M", "V2"),
        ("photocopy-xerox",     0.68, 56, 0.60, "H", "V3"),
        ("archival-manuscript", 0.82, 52, 0.55, "B", "V4"),
    ]
    # RWP profiles (12): varied severity V2..V4, q in [40, 90]
    rwp_configs = [
        ("phone-photo",      0.48, 86, 0.88, "M", "V2"),
        ("sheet-music",      0.62, 74, 0.76, "H", "V3"),
        ("book-gutter-bend", 0.76, 58, 0.62, "H", "V3"),
        ("phone-photo",      0.86, 42, 0.54, "B", "V4"),
        ("phone-photo",      0.54, 80, 0.82, "M", "V2"),
        ("sheet-music",      0.70, 66, 0.68, "H", "V3"),
        ("phone-photo",      0.88, 40, 0.52, "B", "V4"),
        ("book-gutter-bend", 0.64, 72, 0.74, "H", "V3"),
        ("phone-photo",      0.44, 90, 0.92, "M", "V2"),
        ("sheet-music",      0.78, 54, 0.58, "H", "V3"),
        ("phone-photo",      0.82, 46, 0.56, "B", "V4"),
        ("book-gutter-bend", 0.72, 62, 0.66, "H", "V3"),
    ]

    clean_flags: Optional[List[bool]] = None
    if clean_ratio is not None:
        clean_flags = plan_clean_degraded_split(len(selected) * 2, clean_ratio, seed=seed + 313)

    records: List[Dict[str, Any]] = []
    try:
        slot_idx = 0
        for idx, cand in enumerate(selected):
            stem = cand["page_id"].replace("cdr-", "")
            src_xml = pathlib.Path(cand["gt_musicxml"])
            dst_gt = gt_dir / src_xml.name
            if not dst_gt.is_file():
                shutil.copy2(src_xml, dst_gt)

            # First 4 works rendered in landscape (Verovio single-page) -> 4 ALS + 4 RWP = 8/24 = 33.3% landscape!
            want_landscape = idx < 4
            plan = select_multi_renderer_plan(
                seed,
                f"rwp_als:{stem}",
                n_staves=2,
                enable_v64_style=enable_v64_style,
                dpi_variance=dpi_variance,
            )
            src_backend = "verovio" if want_landscape else str(cand.get("engraver_backend") or "v02_source")
            src_font = "Leipzig" if want_landscape else str(cand.get("font") or "default")
            src_dpi_bucket = plan["dpi_bucket"] if dpi_variance else "dpi_190_240"
            src_v64_tags = list(plan["v64_style_tags"]) if enable_v64_style else []

            if want_landscape:
                clean_src = tmp_dir / f"{stem}_land_clean.png"
                v_font = plan["font"] if (enable_v64_style and plan["engraver_backend"] == "verovio") else "Leipzig"
                ok = _render_verovio_single_page(
                    dst_gt,
                    clean_src,
                    font=v_font,
                    landscape=True,
                    scale=36,
                    dpi=plan["dpi"],
                    v64_preset=plan["v64_preset"],
                    seed=seed + idx * 19,
                )
                if not ok:
                    ok = _render_verovio_single_page(
                        dst_gt,
                        clean_src,
                        font="Bravura",
                        landscape=True,
                        scale=28,
                        dpi=plan["dpi"],
                    )
                    if ok:
                        v_font = "Bravura"
                if ok:
                    src_backend = "verovio"
                    src_font = v_font
                else:
                    clean_src = pathlib.Path(cand["image_path"])
            elif enable_v64_style or dpi_variance:
                clean_src = tmp_dir / f"{stem}_v64_clean.png"
                ok = False
                if plan["engraver_backend"] == "verovio":
                    ok = _render_verovio_single_page(
                        dst_gt,
                        clean_src,
                        font=plan["font"],
                        landscape=False,
                        scale=36,
                        dpi=plan["dpi"],
                        v64_preset=plan["v64_preset"],
                        seed=seed + idx * 23,
                    )
                elif plan["engraver_backend"] == "lilypond":
                    ok = _render_lilypond_single_page(
                        dst_gt,
                        clean_src,
                        dpi=plan["dpi"],
                        v64_preset=plan["v64_preset"],
                        seed=seed + idx * 23,
                    )
                elif plan["engraver_backend"] == "musescore4":
                    ok = _render_musescore_single_page(
                        dst_gt,
                        clean_src,
                        engraving_font=plan["font"],
                        text_font=plan["text_font"] if enable_v64_style else None,
                        page_size=(plan["v64_preset"] or {}).get("musescore_page_size") if enable_v64_style else None,
                        dpi=plan["dpi"],
                        v64_preset=plan["v64_preset"],
                        seed=seed + idx * 23,
                    )
                if ok:
                    src_backend = plan["engraver_backend"]
                    src_font = plan["font"]
                else:
                    clean_src = pathlib.Path(cand["image_path"])
            else:
                clean_src = pathlib.Path(cand["image_path"])

            anchor_id = cand.get("paired_anchor_id") or f"anchor-{stem}"
            work_id = cand["work_id"]
            ct = cand["complexity_tier"]
            rs = cand["repertoire_stratum"]
            ml = cand["license"]["music_license"]
            era = cand.get("era") or _infer_era_for_work(work_id, cand["page_id"])

            for domain, cfg, seed_off, protocol, src_type in (
                ("ALS", als_configs[idx], 2000, "D1", "archival_scan_v03"),
                ("RWP", rwp_configs[idx], 4000, "B", "phone_photo_v03"),
            ):
                is_clean_slot = bool(clean_flags[slot_idx]) if clean_flags is not None else False
                slot_idx += 1
                prof, strength, jq, smin, vtier, vsev = cfg
                if is_clean_slot:
                    pid = f"cdr03-clean-{domain.lower()}-{stem}"
                    dst_img = img_dir / f"{pid}.png"
                    dst_img.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(clean_src, dst_img)
                    params = None
                    eff_domain = "CDR"
                    eff_vtier, eff_vsev = "E", "V1"
                    eff_src_type = "born_digital_render"
                    eff_deg_scheme = "clean"
                    eff_prof_label = "clean"
                else:
                    pid = f"{domain.lower()}03-{stem}"
                    dst_img = img_dir / f"{pid}.jpg"
                    dst_prm = prm_dir / f"{pid}_params.json"
                    use_mix = "variance_v5" if degradation_scheme == "variance_v5" else None
                    params = run_photo_degrade(
                        clean_src,
                        dst_img,
                        dst_prm,
                        profile=None if use_mix else prof,
                        profile_mix=use_mix,
                        variance_v3_artifacts=variance_v3_artifacts,
                        seed=seed + seed_off + idx * 97,
                        strength=strength,
                        jpeg_quality=jq,
                        scale_min=smin,
                        max_width=2200,
                    )
                    eff_domain = domain
                    eff_vtier, eff_vsev = vtier, vsev
                    eff_src_type = src_type
                    eff_deg_scheme = degradation_scheme
                    eff_prof_label = use_mix or prof

                with Image.open(dst_img) as im:
                    im.load()
                    fw, fh = im.size
                    ss_med = measure_staff_space_px(im, expect_staves=True)
                    phot = measure_photometry(im)
                    geom = extract_geometry_from_params(params)
                    opt = extract_optics_codec(im, dst_img, params=params)
                    cap_tags = extract_capture_artifacts(im, params, geom, phot, opt, profile=None if is_clean_slot else prof)

                prov_dict: Dict[str, Any] = {
                    "source_dataset": f"northstar-v0.3+{eff_prof_label}(q={jq},s={strength:.2f})" if not is_clean_slot else "northstar-v0.3+clean",
                    "gt_verification": "born_digital_canonical",
                    "source_type": eff_src_type,
                }
                if isinstance(params, Mapping):
                    if params.get("capture_profile"):
                        prov_dict["capture_profile"] = str(params["capture_profile"])
                    if params.get("binding_mode"):
                        prov_dict["binding_mode"] = str(params["binding_mode"])

                eng_var = build_engraving_variance_metadata(
                    engraver_backend=src_backend,
                    font=src_font,
                    text_font=plan.get("text_font") if enable_v64_style else None,
                    v64_preset=plan["v64_preset"] if enable_v64_style else None,
                    v64_style_tags=src_v64_tags,
                )

                records.append({
                    "page_id": pid,
                    "work_id": work_id,
                    "split": "dev-v1",
                    "domain": eff_domain,
                    "complexity_tier": ct,
                    "tier": ct,
                    "era": era,
                    "visual_tier": eff_vtier,
                    "visual_severity": eff_vsev,
                    "repertoire_stratum": rs,
                    "paired_anchor_id": anchor_id,
                    "paired_protocol": protocol,
                    "orientation": "landscape" if fw > fh else "portrait",
                    "width": fw,
                    "height": fh,
                    "staff_space_px": {"median": ss_med},
                    "geometry": geom,
                    "photometry": phot,
                    "optics_codec": opt,
                    "capture_artifacts": cap_tags,
                    "engraver_backend": src_backend,
                    "font": src_font,
                    "dpi_bucket": src_dpi_bucket,
                    "v64_style_tags": list(src_v64_tags),
                    "tuplet_style": eng_var["tuplet_style"],
                    "engraving_variance": eng_var,
                    "degradation_scheme": eff_deg_scheme,
                    "provenance": prov_dict,
                    "license": {
                        "music_license": ml,
                        "image_license": "CC0-1.0",
                    },
                    "image_path": str(dst_img),
                    "gt_musicxml": str(dst_gt),
                    "is_negative_control": False,
                })
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return records


# ---------------------------------------------------------------------------
# Validation (NorthStar schema, oracle XML check, quotas, zero train leakage)
# ---------------------------------------------------------------------------


def validate_staging_pack(manifest: Dict[str, Any], out_dir: pathlib.Path) -> Dict[str, Any]:
    if str(NORTHSTAR_REPO) not in sys.path:
        sys.path.insert(0, str(NORTHSTAR_REPO))
    from omr_northstar import cer, scoring, validate as ns_validate  # type: ignore

    errors: List[str] = []

    # 1. Official omr_northstar manifest schema & governance validator
    ns_errs = ns_validate.validate_manifest(manifest)
    if ns_errs:
        errors.extend([f"omr_northstar.validate: {e}" for e in ns_errs])

    pages = manifest["pages"]

    # 2. Every image & GT MusicXML exists, valid PIL RGB/L, valid MusicXML self-oracle
    img_sha_set: Set[str] = set()
    img_names: Set[str] = set()
    page_dhashes: Dict[str, int] = {}
    anchor_gt_shas: Dict[str, Set[str]] = collections.defaultdict(set)

    for p in pages:
        ip = pathlib.Path(p["image_path"])
        gp = pathlib.Path(p["gt_musicxml"])
        if not ip.is_file():
            errors.append(f"missing image: {ip}")
            continue
        if not gp.is_file():
            errors.append(f"missing gt_musicxml: {gp}")
            continue
        img_sha_set.add(_sha256_file(ip))
        img_names.add(ip.name.lower())
        dh = _dhash64(ip)
        if dh is not None and not p.get("is_negative_control"):
            page_dhashes[p["page_id"]] = dh
        if "clean" in (p.get("capture_artifacts") or []):
            errors.append(f"'clean' tag must not appear in capture_artifacts on {p['page_id']}")
        if "jpeg_quality" in (p.get("optics_codec") or {}):
            errors.append(f"legacy optics_codec.jpeg_quality found on {p['page_id']} (use quality_factor)")
        with Image.open(ip) as im:
            im.load()
            if im.mode not in ("RGB", "L"):
                errors.append(f"non-RGB/L image mode {im.mode}: {ip.name}")
        # Self-oracle MusicXML parseability & scoring check
        try:
            xml_txt = gp.read_text(encoding="utf-8", errors="replace")
            ET.fromstring(xml_txt)
            if not p.get("is_negative_control"):
                if p.get("era") not in ("<=18c", "19c", "20c_21c"):
                    errors.append(f"missing/invalid era {p.get('era')!r} on music page {p['page_id']}")
                res = cer.score_musicxml_pair(
                    xml_txt,
                    xml_txt,
                    page_id=p["page_id"],
                    work_id=p["work_id"],
                    domain=p["domain"],
                    tier=p["complexity_tier"],
                )
                ps = scoring.compute_page_quality(res)
                if not res.parseable:
                    errors.append(f"oracle not parseable for {p['page_id']}")
                if res.n_gt <= 0:
                    errors.append(f"zero-note GT (n_gt={res.n_gt}) on music page {p['page_id']}")
                if res.s_note < 0.999 or res.s_struct < 0.999 or ps.q_score < 99.9:
                    errors.append(
                        f"oracle self-check failed for {p['page_id']}: "
                        f"s_note={res.s_note:.4f}, s_struct={res.s_struct:.4f}, q_score={ps.q_score:.2f}"
                    )
                aid = p.get("paired_anchor_id")
                if aid:
                    anchor_gt_shas[aid].add(_sha256_file(gp))
        except Exception as exc:
            errors.append(f"invalid GT XML {gp.name}: {exc}")

    # Verify Protocol-B paired_anchor_id invariant: every shared anchor has identical GT XML
    for aid, shas in anchor_gt_shas.items():
        if len(shas) > 1:
            errors.append(f"paired_anchor_id '{aid}' maps to {len(shas)} distinct GT MusicXML files")

    # 3. Quota checks
    nc_pages = [p for p in pages if p.get("is_negative_control")]
    cdr_music = [p for p in pages if p["domain"] == "CDR" and not p.get("is_negative_control")]
    rwp_als = [p for p in pages if p["domain"] in ("RWP", "ALS") and not p.get("is_negative_control")]

    nc_photo = sum(1 for p in nc_pages if p["optics_codec"]["codec"] == "jpeg")
    nc_clean = len(nc_pages) - nc_photo
    nc_land = sum(1 for p in nc_pages if p["width"] > p["height"])
    nc_blank = sum(1 for p in nc_pages if p.get("negative_control_type") == "blank_staff")
    nc_prose = sum(1 for p in nc_pages if p.get("negative_control_type") == "program_notes")
    nc_hard = sum(1 for p in nc_pages if str(p.get("negative_control_type", "")).startswith("hard_confounder_"))

    if len(nc_pages) != 20:
        errors.append(f"NC count {len(nc_pages)} != 20")
    if nc_photo != 10 or nc_clean != 10:
        errors.append(f"NC clean/photo {nc_clean}/{nc_photo} != 10/10")
    if nc_land / max(1, len(nc_pages)) < 0.30:
        errors.append(f"NC landscape {nc_land}/{len(nc_pages)} < 30%")
    if nc_blank / max(1, len(nc_pages)) > 0.35:
        errors.append(f"NC blank_staff {nc_blank}/{len(nc_pages)} > 35%")
    if nc_prose / max(1, len(nc_pages)) > 0.35:
        errors.append(f"NC prose {nc_prose}/{len(nc_pages)} > 35%")
    if nc_hard / max(1, len(nc_pages)) < 0.30:
        errors.append(f"NC hard_confounders {nc_hard}/{len(nc_pages)} < 30%")

    engravers = collections.Counter(p["provenance"].get("engraver_or_publisher") for p in cdr_music)
    if len(cdr_music) < 20:
        errors.append(f"CDR music count {len(cdr_music)} < 20")
    if len(engravers) < 5:
        errors.append(f"CDR engraver count {len(engravers)} < 5")
    for p in cdr_music:
        if "doremi" in json.dumps(p).lower():
            errors.append(f"DoReMi detected in {p['page_id']}")

    rwp_als_land = sum(1 for p in rwp_als if p["width"] > p["height"])
    if len(rwp_als) < 20:
        errors.append(f"RWP+ALS count {len(rwp_als)} < 20")
    if rwp_als_land / max(1, len(rwp_als)) < 0.30:
        errors.append(f"RWP+ALS landscape {rwp_als_land}/{len(rwp_als)} < 30%")

    # Non-constant measured metrics on RWP + ALS
    ss_vals = {p["staff_space_px"]["median"] for p in rwp_als}
    rot_vals = {p["geometry"]["rotation_deg"] for p in rwp_als}
    wc_vals = {p["photometry"]["weber_contrast"] for p in rwp_als}
    ev_vals = {p["photometry"]["illumination_gradient_ev"] for p in rwp_als}
    blur_vals = {p["optics_codec"]["blur_sigma_px"] for p in rwp_als}
    jq_vals = {p["optics_codec"].get("quality_factor") for p in rwp_als}
    all_art_tags = collections.Counter(t for p in rwp_als for t in p.get("capture_artifacts", []))

    for name, s in (("staff_space_px", ss_vals), ("rotation_deg", rot_vals), ("weber_contrast", wc_vals), ("illumination_gradient_ev", ev_vals), ("blur_sigma_px", blur_vals)):
        if len(s) < 6:
            errors.append(f"RWP+ALS {name} is too constant (unique={len(s)} < 6)")
    for req_tag in ("glare", "gutter", "keystone", "shadows", "low_dpi"):
        if all_art_tags[req_tag] < 1:
            errors.append(f"RWP+ALS missing required capture_artifacts tag '{req_tag}'")
    for p in rwp_als + [x for x in nc_pages if x["optics_codec"]["codec"] == "jpeg"]:
        jq = p["optics_codec"].get("quality_factor")
        if not isinstance(jq, int) or not (40 <= jq <= 92):
            errors.append(f"JPEG quality_factor {jq} out of [40, 92] on {p['page_id']}")

    # 4. Zero eval/train contamination check against active training manifests + pre_engraved dHash
    train_hits: List[str] = []
    for tm in ACTIVE_TRAIN_MANIFESTS:
        if not tm.is_file():
            continue
        txt = tm.read_text(encoding="utf-8", errors="ignore").lower()
        for tok in ("staging_capture_nc", "northstar-eval-pack-v0.3"):
            if tok in txt:
                train_hits.append(f"{tm.name}: matched '{tok}'")

    # Check 64-bit dHash (Hamming <= 4) against pre_engraved manifests
    pre_mfs = sorted(glob.glob(str(PRE_ENGRAVED_ROOT / "**" / "manifest.jsonl"), recursive=True))
    pre_imgs: List[pathlib.Path] = []
    for pmf in pre_mfs:
        with open(pmf, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                ip = r.get("image") or r.get("image_path") or ""
                if ip and os.path.isfile(ip):
                    pre_imgs.append(pathlib.Path(ip))
    pre_dhashes: Set[int] = set()
    if pre_imgs:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=16) as ex:
            for h in ex.map(_dhash64, pre_imgs):
                if h is not None:
                    pre_dhashes.add(h)
    for pid, dh in page_dhashes.items():
        for ph in pre_dhashes:
            if (dh ^ ph).bit_count() <= 4:
                train_hits.append(f"pre_engraved dHash overlap (ham<={(dh ^ ph).bit_count()}) on {pid}")
                break
    if train_hits:
        errors.extend([f"train contamination: {h}" for h in train_hits])

    report = {
        "validated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "PASS" if not errors else "FAIL",
        "error_count": len(errors),
        "errors": errors,
        "counts": {
            "total_pages": len(pages),
            "nc_v03": len(nc_pages),
            "nc_clean": nc_clean,
            "nc_photo": nc_photo,
            "nc_landscape": nc_land,
            "nc_blank_staff": nc_blank,
            "nc_prose": nc_prose,
            "nc_hard_confounders": nc_hard,
            "cdr_multi_engraver": len(cdr_music),
            "cdr_by_engraver": dict(sorted(engravers.items())),
            "rwp_count": sum(1 for p in rwp_als if p["domain"] == "RWP"),
            "als_count": sum(1 for p in rwp_als if p["domain"] == "ALS"),
            "rwp_als_landscape": rwp_als_land,
        },
        "measured_diversity_rwp_als": {
            "unique_staff_space_px": len(ss_vals),
            "unique_rotation_deg": len(rot_vals),
            "unique_weber_contrast": len(wc_vals),
            "unique_illumination_gradient_ev": len(ev_vals),
            "unique_blur_sigma_px": len(blur_vals),
            "jpeg_quality_range": [min(jq_vals), max(jq_vals)] if jq_vals else None,
            "capture_artifacts_counts": dict(sorted(all_art_tags.items())),
        },
        "train_contamination_manifests_checked": [str(m) for m in ACTIVE_TRAIN_MANIFESTS if m.is_file()],
        "train_contamination_hits": train_hits,
    }
    _atomic_write_json(out_dir / "validation_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build OMR-NorthStar v0.3 Capture + Multi-Engraver CDR + NC-v0.3 staging pack.")
    parser.add_argument("--out-dir", type=pathlib.Path, default=OUT_ROOT)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument(
        "--degradation-scheme",
        choices=VALID_DEGRADATION_SCHEMES,
        default="legacy",
        help="Degradation scheme: 'legacy' (exact v0.3 profiles) or 'variance_v5' (doc-photo-degrade --profile-mix variance_v5).",
    )
    parser.add_argument(
        "--v64-style",
        action="store_true",
        help="Enable VARIANCE.md v6.4 engraving-layer style & print-tech perturbations on multi-renderer CDR/RWP/ALS sources.",
    )
    parser.add_argument(
        "--dpi-variance",
        action="store_true",
        help="Enable 4-bucket DPI variance (dpi_115_145..dpi_250_300) respecting <=4 staves floor.",
    )
    parser.add_argument(
        "--clean-ratio",
        type=float,
        default=None,
        help="Optional clean-vs-degraded split override in [0.0, 1.0] (default: None preserves exact v0.3 counts).",
    )
    parser.add_argument(
        "--variance-v3-artifacts",
        action="store_true",
        help="Pass --variance-v3 to photo-degrade for real-world capture artifacts (keystone, mobile scanner, PWM, binding sliver).",
    )
    args = parser.parse_args()

    t0 = time.time()
    out_dir: pathlib.Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    # Clean stale artifacts before regenerating so zero dropped/old files linger
    for sub in ("images", "gt", "params"):
        sub_p = out_dir / sub
        if sub_p.exists():
            shutil.rmtree(sub_p)
        sub_p.mkdir(parents=True, exist_ok=True)

    empty_gt = out_dir / "gt" / "empty_gt.musicxml"
    empty_gt.write_text(EMPTY_VALID_MUSICXML, encoding="utf-8")

    # Strictly read-only read of v0.2 manifest
    v02 = json.loads(V02_MANIFEST.read_text(encoding="utf-8"))
    v02_cdr_pages = [
        p for p in v02["pages"] if p["domain"] == "CDR" and not p.get("is_negative_control")
    ]

    print("[1/4] Generating NC-v0.3 (20 pages)...")
    nc_records = build_nc_v03(
        out_dir,
        empty_gt,
        seed=args.seed,
        degradation_scheme=args.degradation_scheme,
        clean_ratio=args.clean_ratio,
        variance_v3_artifacts=args.variance_v3_artifacts,
    )
    print(f"      Built {len(nc_records)} NC-v0.3 pages in {time.time() - t0:.1f}s")

    t1 = time.time()
    print("[2/4] Building Multi-Engraver Protocol-B CDR (28 pages across 7 engravers)...")
    cdr_records = build_multi_engraver_cdr(
        v02_cdr_pages,
        out_dir,
        enable_v64_style=args.v64_style,
        dpi_variance=args.dpi_variance,
        seed=args.seed,
    )
    print(f"      Built {len(cdr_records)} CDR pages in {time.time() - t1:.1f}s")

    t2 = time.time()
    print("[3/4] Generating Varied-Severity RWP & ALS (24 pages)...")
    rwp_als_records = build_varied_rwp_als(
        v02_cdr_pages,
        out_dir,
        seed=args.seed + 6,
        degradation_scheme=args.degradation_scheme,
        clean_ratio=args.clean_ratio,
        enable_v64_style=args.v64_style,
        dpi_variance=args.dpi_variance,
        variance_v3_artifacts=args.variance_v3_artifacts,
    )
    print(f"      Built {len(rwp_als_records)} RWP+ALS pages in {time.time() - t2:.1f}s")

    all_pages = cdr_records + rwp_als_records + nc_records
    manifest = {
        "schema_version": "1.0.0",
        "release_version": "0.3.0-staging-capture-nc",
        "manifest_version": "0.3.0-staging-capture-nc",
        "benchmark_version": "0.3.0-local-staging-capture-nc",
        "split": "dev-v1",
        "track": "core_permissive",
        "eval_only": True,
        "canary": "omr-northstar:local-eval-pack-v0.3-staging-capture-nc:2026-12-03:DO-NOT-TRAIN",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "notes": {
            "description": (
                "OMR-NorthStar v0.3 staging_capture_nc pack: "
                f"{len(cdr_records)} Multi-Engraver Protocol-B CDR (7 engravers) + "
                f"{sum(1 for r in rwp_als_records if r['domain']=='RWP')} RWP + "
                f"{sum(1 for r in rwp_als_records if r['domain']=='ALS')} ALS + "
                f"{len(nc_records)} NC-v0.3 negative controls."
            ),
            "generator_script": "tmp-train/mvd/build_northstar_v03_capture_nc.py",
        },
        "pages": all_pages,
    }
    manifest_path = out_dir / "manifest_part.json"
    _atomic_write_json(manifest_path, manifest)

    print("[4/4] Validating manifest_part.json, images, XML oracle, quotas, and zero train leakage...")
    report = validate_staging_pack(manifest, out_dir)
    print(json.dumps(report, indent=2))
    print(f"Total elapsed: {time.time() - t0:.1f}s")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

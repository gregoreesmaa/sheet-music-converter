#!/usr/bin/env python3
r"""Gap-T10 (`jazz-slash-shape-distractors`): Synthetic VARIANCE.md v3 Pack Builder.

CPU-only, zero bytes on `C:` (all temp/cache files directed to `D:\tmp\rerender_full\tmp`).
Generates a verified `>= 600`-score MusicXML 3.1 + `bekern-full` pack closing uncovered
`VARIANCE.md` v3 §1.1 / §1.2 / §1.4 subcategories:

  1. **Jazz / Swing / Real-Book Lead Sheets & Slash Charts (200 scores):**
     - `nh-slash` (`<unpitched>` + `<notehead>slash</notehead>`, 0 hallucinated pitches)
     - `<harmony>` with slash-bass (`G7/B`), altered tensions (`#9`/`b13`/`sus4`),
       jazz shorthand visual text (`Δ`/`Δ7`/`ø`/`ø7`/`-7`), Continental `H`/`B` visual text
     - `N.C.` breaks (`<direction><words>N.C.</words>`), swing tempo (`♫ = ♩³♪`),
       `<measure-repeat>` (`mrep-1`, `mrep-2`, `mrep-4`), `<multiple-rest>` (`<multirest>`),
       and non-`{C,G,F}` jazz keys (`Bb`, `Eb`, `Ab`, `Db`, `Gb`).
  2. **Shape-Note Hymnody (200 scores):**
     - 4-part (`T4_quartet_satb`) Sacred Harp (4-shape) and Aiken (7-shape) hymnody with
       scale-degree-authentic `<notehead>` shapes (`triangle`, `diamond`, `square`, `normal`).
  3. **Visual-Only Distractor Augmentation (200 scores):**
     - `inject_visual_distractors()` adds ONLY visual engraving cues (every-bar measure
       numbers, `<fingering>`, `<up-bow/>`/`<down-bow/>`, plate numbers & PD edition
       footnotes, bottom-of-page extra-stanza lyric blocks) while `bekern-full` GT is
       extracted from the clean pre-distractor MusicXML (guaranteed 0 L3 / tuplet / `<fb>`
       / fingering / bowing leak).

All rows conform to the 14-field Canonical Row Schema (`VARIANCE.md` v3 §6.2),
`license="CC0-1.0"`, and are verified via `assembly-serialize.exe bekern --full` +
`bekern_full.py` (`0` OOV, `100%` `BekernFullGrammarState(strict=False)`, `<= 3950` tok,
`0` `<harm>` regex leaks).
"""

from __future__ import annotations

import os
import pathlib

# ---------------------------------------------------------------------------
# 0. Zero-Byte C: Isolation (MUST execute before heavy imports / subprocesses)
# ---------------------------------------------------------------------------

TEMP_ROOT = pathlib.Path(r"D:\tmp\rerender_full\tmp")
TEMP_ROOT.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TEMP_ROOT)
os.environ["TMP"] = str(TEMP_ROOT)
os.environ["TMPDIR"] = str(TEMP_ROOT)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple
from xml.sax.saxutils import escape as xml_escape

_THIS_DIR = pathlib.Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_full as bf  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Constants & Paths
# ---------------------------------------------------------------------------

DEFAULT_OUT_DIR = pathlib.Path(r"D:\tmp\hw_scale_100x\jazz_slash_shape_distractors")
ASSEMBLY_SERIALIZE_BIN = (
    _REPO_ROOT
    / "converter"
    / "assembly-serialize"
    / "target"
    / "release"
    / ("assembly-serialize.exe" if os.name == "nt" else "assembly-serialize")
)

GENERATOR_TAG = "gap_t10_synth@1.0"
CANONICAL_LICENSE = "CC0-1.0"
MAX_DUAL_HEAD_TOKENS = 3950

CANONICAL_ROW_SCHEMA_FIELDS: Tuple[str, ...] = (
    "image",
    "bekerns",
    "layer_mask",
    "domain",
    "license",
    "source_id",
    "xml_ref",
    "generator",
    "capture",
    "era",
    "style",
    "purpose",
    "tier",
    "orientation",
)

# Strict <harm> hygiene regexes (aligned with VARIANCE.md §1.4 & build_full_rerender_v1.py)
HARM_VALID_ROOT_RE = re.compile(r"^(?:[A-G]|N\.C\.|NC)")
HARM_DOUBLE_ROOT_RE = re.compile(r"^[A-G](?:##|bb|[#b])?[A-G]")
HARM_LEAKED_ENUM_RE = re.compile(
    r"(?:major-seventh|minor-seventh|half-diminished|diminished-seventh|"
    r"dominant-ninth|dominant-11th|dominant-13th|suspended-fourth|suspended-second|"
    r"augmented-seventh|major-minor|major-sixth|minor-sixth|major-ninth|minor-ninth|"
    r"\bmajor\b|\bminor\b|\bdominant\b|\bdiminished\b|\baugmented\b)",
    re.IGNORECASE,
)
_ANCHOR_TOK_RE = re.compile(r"^(?:@\d+|s=\d+|v=\d+|lyr-(?:beg|mid|end|ext))$")

# Distractor leak detection tokens
DISTRACTOR_FORBIDDEN_GT_TOKENS: FrozenSet[str] = frozenset(
    {
        "fing-1",
        "fing-2",
        "fing-3",
        "fing-4",
        "fing-5",
        "art-up-bow",
        "art-down-bow",
        "<fb>",
    }
)
DISTRACTOR_TEXT_MARKERS: Tuple[str, ...] = (
    "Plate No.",
    "Public Domain Edition",
    "S.M.C.",
    "3. Through valleys",
    "4. Sing onward",
    "3. Across the",
    "4. Beneath the",
    "3. When twilight",
    "4. Raise high",
)

# ---------------------------------------------------------------------------
# 2. Music Theory Tables (Keys, Scales, Chords, Shape-Note Mappings)
# ---------------------------------------------------------------------------

# Key specs: (key_name, fifths, tonic_pc, scale_spellings[(step, alter) x 7])
MAJOR_KEYS: Dict[str, Tuple[int, List[Tuple[str, int]]]] = {
    "Bb": (-2, [("B", -1), ("C", 0), ("D", 0), ("E", -1), ("F", 0), ("G", 0), ("A", 0)]),
    "Eb": (-3, [("E", -1), ("F", 0), ("G", 0), ("A", -1), ("B", -1), ("C", 0), ("D", 0)]),
    "Ab": (-4, [("A", -1), ("B", -1), ("C", 0), ("D", -1), ("E", -1), ("F", 0), ("G", 0)]),
    "Db": (-5, [("D", -1), ("E", -1), ("F", 0), ("G", -1), ("A", -1), ("B", -1), ("C", 0)]),
    "Gb": (-6, [("G", -1), ("A", -1), ("B", -1), ("C", -1), ("D", -1), ("E", -1), ("F", 0)]),
    "F": (-1, [("F", 0), ("G", 0), ("A", 0), ("B", -1), ("C", 0), ("D", 0), ("E", 0)]),
    "C": (0, [("C", 0), ("D", 0), ("E", 0), ("F", 0), ("G", 0), ("A", 0), ("B", 0)]),
    "G": (1, [("G", 0), ("A", 0), ("B", 0), ("C", 0), ("D", 0), ("E", 0), ("F", 1)]),
    "D": (2, [("D", 0), ("E", 0), ("F", 1), ("G", 0), ("A", 0), ("B", 0), ("C", 1)]),
    "A": (3, [("A", 0), ("B", 0), ("C", 1), ("D", 0), ("E", 0), ("F", 1), ("G", 1)]),
    "E": (4, [("E", 0), ("F", 1), ("G", 1), ("A", 0), ("B", 0), ("C", 1), ("D", 1)]),
}

# Weighted jazz key pool: >= 80% non-{C,G,F} flat jazz keys
JAZZ_KEY_POOL: Tuple[str, ...] = (
    "Bb", "Bb", "Bb",
    "Eb", "Eb", "Eb",
    "Ab", "Ab", "Ab",
    "Db", "Db",
    "Gb", "Gb",
    "F", "C", "G", "D",
)

HYMN_KEY_POOL: Tuple[str, ...] = (
    "Bb", "Eb", "Ab", "Db", "F", "G", "D", "A", "E", "C",
)

STEP_TO_DIATONIC = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
STEP_TO_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# Jazz chord shorthand visual text attribute mapping (canonical <kind> preserved)
JAZZ_KIND_SHORTHAND: Dict[str, Tuple[str, ...]] = {
    "major-seventh": ("Δ7", "Δ"),
    "half-diminished": ("ø7", "ø"),
    "minor-seventh": ("-7",),
    "minor": ("-",),
    "diminished-seventh": ("°7",),
    "augmented": ("+",),
}

# Swing & jazz tempo strings (incl. graphic swing equation ♫ = ♩³♪)
JAZZ_TEMPO_STRINGS: Tuple[Tuple[str, int], ...] = (
    ("Swing (♫ = ♩³♪)", 132),
    ("Medium Swing ♫ = ♩³♪", 124),
    ("Up-Tempo Swing ♫ = ♩³♪", 184),
    ("Laid-Back Swing ♫ = ♩³♪", 104),
    ("Jazz Waltz (♫ = ♩³♪)", 144),
    ("Bright Swing ♫ = ♩³♪", 168),
    ("Medium-Up Swing ♫ = ♩³♪", 156),
    ("Slow Blues (♫ = ♩³♪)", 76),
)

# Shape-note head mappings by scale degree (0..6 = do..ti)
# Sacred Harp 4-shape: fa=triangle (0,3), sol=normal (1,4), la=square (2,5), mi=diamond (6)
SACRED_HARP_4SHAPE: Tuple[Optional[str], ...] = (
    "triangle",  # 1 (fa)
    None,        # 2 (sol -> normal oval)
    "square",    # 3 (la)
    "triangle",  # 4 (fa)
    None,        # 5 (sol -> normal oval)
    "square",    # 6 (la)
    "diamond",   # 7 (mi)
)

# Aiken 7-shape (mapped to native bekern-full notehead tokens: triangle/diamond/square/normal)
AIKEN_7SHAPE: Tuple[Optional[str], ...] = (
    "triangle",  # 1 (do)
    "diamond",   # 2 (re)
    "diamond",   # 3 (mi)
    "triangle",  # 4 (fa)
    None,        # 5 (sol -> normal oval)
    "square",    # 6 (la)
    "diamond",   # 7 (ti)
)

# Synthetic PD hymn lyric syllables (including Latin-Extended UTF-8 diacritics)
HYMN_LYRIC_LINES: Tuple[Tuple[str, ...], ...] = (
    ("Bright", "morn-", "ing", "light", "a-", "wake", "the", "day", "with", "joy-", "ful", "song", "and", "peace", "al-", "way."),
    ("Soft", "riv-", "ers", "flow", "through", "val-", "leys", "wide", "where", "qui-", "et", "shad-", "ows", "gent-", "ly", "glide."),
    ("O", "Schö-", "ner", "Tag", "voll", "Glanz", "und", "Ruh", "wir", "sin-", "gen", "froh", "dem", "Mor-", "gen", "zu."),
    ("Päi-", "ke", "tõu-", "seb", "üle", "maa", "ja", "hõis-", "kab", "kõr-", "gel", "lau-", "lu-", "hääl", "nii", "hea."),
    ("High", "on", "the", "hill", "the", "ced-", "ars", "stand", "to", "guard", "the", "mead-", "ow", "and", "the", "land."),
    ("Come", "all", "ye", "trav-", "el-", "ers", "of", "night", "be-", "hold", "the", "dawn", "of", "gold-", "en", "light."),
)

EXTRA_STANZA_BLOCKS: Tuple[str, ...] = (
    "3. Through valleys deep and hills of gold, the pilgrim chorus rises bold.\n"
    "4. Sing onward till the morning breaks, and every sleeping meadow wakes.",
    "3. Across the quiet harbor bay, the lantern guides our homeward way.\n"
    "4. Beneath the stars so clear and bright, we rest in peace throughout the night.",
    "3. When twilight settles on the plain, the gentle breezes softly wane.\n"
    "4. Raise high the tune of former years, untouched by sorrow or by fears.",
)

PLATE_FOOTNOTES: Tuple[str, ...] = (
    "Plate No. S.M.C. {num} — Public Domain Edition (CC0)",
    "Edition S.M.C. {num} — Engraved from Public Domain Sources",
    "Pl. Nr. S.M.C. {num} — Free Public Domain Score",
    "Catalog Ref. S.M.C. {num} — Public Domain Study Copy",
)

# ---------------------------------------------------------------------------
# 3. Low-Level MusicXML 3.1 Helpers
# ---------------------------------------------------------------------------


def _pitch_in_range(
    step: str,
    alter: int,
    low_midi: int,
    high_midi: int,
    prefer_midi: int,
) -> Tuple[str, int, int]:
    """Choose an octave for `(step, alter)` closest to `prefer_midi` inside `[low_midi, high_midi]`."""
    best_oct = 4
    best_dist = 999
    for octv in range(2, 7):
        midi = (octv + 1) * 12 + STEP_TO_SEMITONE[step] + alter
        if low_midi <= midi <= high_midi:
            d = abs(midi - prefer_midi)
            if d < best_dist:
                best_dist = d
                best_oct = octv
    return step, alter, best_oct


def _format_note_xml(
    step: str,
    alter: int,
    octave: int,
    duration: int,
    note_type: str,
    voice: int = 1,
    dot: bool = False,
    stem: Optional[str] = None,
    notehead: Optional[str] = None,
    unpitched: bool = False,
    accidental: Optional[str] = None,
    lyric_syllable: Optional[Tuple[str, str]] = None,
    fermata: bool = False,
    articulation: Optional[str] = None,
) -> str:
    """Build a MusicXML 3.1 `<note>` element string."""
    parts: List[str] = ["      <note>"]
    if unpitched:
        parts.append(
            f"        <unpitched><display-step>{step}</display-step>"
            f"<display-octave>{octave}</display-octave></unpitched>"
        )
    else:
        alt_xml = f"<alter>{alter}</alter>" if alter != 0 else ""
        parts.append(
            f"        <pitch><step>{step}</step>{alt_xml}<octave>{octave}</octave></pitch>"
        )
    parts.append(f"        <duration>{duration}</duration>")
    parts.append(f"        <voice>{voice}</voice>")
    parts.append(f"        <type>{note_type}</type>")
    if dot:
        parts.append("        <dot/>")
    if accidental and not unpitched:
        parts.append(f"        <accidental>{accidental}</accidental>")
    if stem:
        parts.append(f"        <stem>{stem}</stem>")
    if notehead:
        parts.append(f"        <notehead>{notehead}</notehead>")
    notations: List[str] = []
    if fermata:
        notations.append("          <fermata type=\"upright\"/>")
    if articulation:
        notations.append(f"          <articulations><{articulation}/></articulations>")
    if notations:
        parts.append("        <notations>")
        parts.extend(notations)
        parts.append("        </notations>")
    if lyric_syllable:
        syllabic, text = lyric_syllable
        parts.append(
            f'        <lyric number="1"><syllabic>{syllabic}</syllabic>'
            f"<text>{xml_escape(text)}</text></lyric>"
        )
    parts.append("      </note>")
    return "\n".join(parts)


def _format_rest_xml(
    duration: int,
    note_type: Optional[str] = None,
    voice: int = 1,
    measure_rest: bool = False,
) -> str:
    parts: List[str] = ["      <note>"]
    if measure_rest:
        parts.append('        <rest measure="yes"/>')
    else:
        parts.append("        <rest/>")
    parts.append(f"        <duration>{duration}</duration>")
    parts.append(f"        <voice>{voice}</voice>")
    if note_type and not measure_rest:
        parts.append(f"        <type>{note_type}</type>")
    parts.append("      </note>")
    return "\n".join(parts)


def _format_harmony_xml(
    root_step: str,
    root_alter: int,
    kind: str,
    degrees: Sequence[Tuple[int, int, str]] = (),
    bass: Optional[Tuple[str, int]] = None,
    jazz_shorthand: bool = False,
    continental_hb: bool = False,
    rng: Optional[random.Random] = None,
) -> str:
    """Build a MusicXML 3.1 `<harmony>` element with optional jazz shorthand & Continental H/B."""
    r = rng or random.Random(0)
    root_step_attr = ""
    if continental_hb and root_step == "B":
        if root_alter == 0:
            root_step_attr = ' text="H"'
        elif root_alter == -1:
            root_step_attr = ' text="B"'

    root_alt_xml = f"<root-alter>{root_alter}</root-alter>" if root_alter != 0 else ""

    kind_attrs = ""
    if jazz_shorthand and kind in JAZZ_KIND_SHORTHAND:
        sym = r.choice(JAZZ_KIND_SHORTHAND[kind])
        kind_attrs = f' text="{xml_escape(sym)}" use-symbols="yes"'

    parts: List[str] = [
        "      <harmony>",
        f"        <root><root-step{root_step_attr}>{root_step}</root-step>{root_alt_xml}</root>",
        f"        <kind{kind_attrs}>{kind}</kind>",
    ]
    if bass is not None:
        b_step, b_alter = bass
        b_step_attr = ""
        if continental_hb and b_step == "B":
            if b_alter == 0:
                b_step_attr = ' text="H"'
            elif b_alter == -1:
                b_step_attr = ' text="B"'
        b_alt_xml = f"<bass-alter>{b_alter}</bass-alter>" if b_alter != 0 else ""
        parts.append(
            f"        <bass><bass-step{b_step_attr}>{b_step}</bass-step>{b_alt_xml}</bass>"
        )
    for d_val, d_alt, d_type in degrees:
        parts.append(
            "        <degree>"
            f"<degree-value>{d_val}</degree-value>"
            f"<degree-alter>{d_alt}</degree-alter>"
            f"<degree-type>{d_type}</degree-type>"
            "</degree>"
        )
    parts.append("      </harmony>")
    return "\n".join(parts)


def _format_direction_words(text: str, placement: str = "above") -> str:
    return (
        f'      <direction placement="{placement}">\n'
        f"        <direction-type><words>{xml_escape(text)}</words></direction-type>\n"
        f"      </direction>"
    )


def _format_rehearsal(label: str, enclosure: str = "square") -> str:
    return (
        '      <direction placement="above">\n'
        f'        <direction-type><rehearsal enclosure="{enclosure}">{xml_escape(label)}</rehearsal></direction-type>\n'
        "      </direction>"
    )


def _format_metronome_and_tempo(
    tempo_text: str,
    bpm: int,
    beat_unit: str = "quarter",
) -> str:
    return (
        '      <direction placement="above">\n'
        "        <direction-type>\n"
        f"          <words>{xml_escape(tempo_text)}</words>\n"
        "        </direction-type>\n"
        "        <direction-type>\n"
        f"          <metronome><beat-unit>{beat_unit}</beat-unit><per-minute>{bpm}</per-minute></metronome>\n"
        "        </direction-type>\n"
        "      </direction>"
    )


def _format_dynamic(dyn: str) -> str:
    return (
        '      <direction placement="below">\n'
        f"        <direction-type><dynamics><{dyn}/></dynamics></direction-type>\n"
        "      </direction>"
    )


def _accidental_for_note(
    step: str, alter: int, key_scale: Sequence[Tuple[str, int]]
) -> Optional[str]:
    key_alter = 0
    for s, a in key_scale:
        if s == step:
            key_alter = a
            break
    if alter == key_alter:
        return None
    return {-1: "flat", 0: "natural", 1: "sharp"}.get(alter)


# ---------------------------------------------------------------------------
# 4. Generator 1: Jazz / Swing / Real-Book Lead Sheets & Slash Charts
# ---------------------------------------------------------------------------

def _jazz_chord_for_degree(
    scale: Sequence[Tuple[str, int]],
    deg_idx: int,
    role: str,
    rng: random.Random,
) -> Tuple[str, int, str, List[Tuple[int, int, str]], Optional[Tuple[str, int]]]:
    """Return `(root_step, root_alter, kind, degrees, bass)` for a jazz chord."""
    r_step, r_alter = scale[deg_idx % 7]
    third = scale[(deg_idx + 2) % 7]
    fifth = scale[(deg_idx + 4) % 7]
    degrees: List[Tuple[int, int, str]] = []
    bass: Optional[Tuple[str, int]] = None

    if role == "maj7":
        kind = rng.choice(("major-seventh", "major-ninth", "major-sixth"))
        if rng.random() < 0.25:
            bass = third  # e.g., Cmaj7/E
    elif role == "min7":
        kind = rng.choice(("minor-seventh", "minor-ninth", "minor-sixth"))
        if rng.random() < 0.25:
            bass = fifth  # e.g., Dm7/A
    elif role == "dom7":
        kind = rng.choice(("dominant", "dominant-ninth", "dominant-13th", "suspended-fourth"))
        if kind != "suspended-fourth" and rng.random() < 0.65:
            tension_choice = rng.choice(
                (
                    [(9, 1, "alter")],                  # #9
                    [(9, -1, "alter")],                 # b9
                    [(13, -1, "alter")],                # b13
                    [(9, 1, "alter"), (13, -1, "alter")],  # #9b13
                    [(11, 1, "alter")],                 # #11
                )
            )
            degrees.extend(tension_choice)
        if rng.random() < 0.35:
            bass = third  # e.g., G7/B
    elif role == "half_dim":
        kind = "half-diminished"
    elif role == "dim7":
        kind = "diminished-seventh"
    else:
        kind = "dominant"
    return r_step, r_alter, kind, degrees, bass


def generate_jazz_slash_score(idx: int, seed: int) -> Tuple[bytes, Dict[str, Any]]:
    """Generate a deterministic Jazz / Real-Book lead sheet or slash chart in MusicXML 3.1."""
    rng = random.Random(seed)
    key_name = rng.choice(JAZZ_KEY_POOL)
    fifths, scale = MAJOR_KEYS[key_name]

    # Time signatures: 4/4 (55%), 3/4 jazz waltz (20%), 2/2 cut-time (15%), 5/4 (10%)
    ts_choice = rng.choices(
        ((4, 4, "normal"), (3, 4, "normal"), (2, 2, "cut"), (5, 4, "normal")),
        weights=(55, 20, 15, 10),
        k=1,
    )[0]
    beats, beat_type, ts_symbol = ts_choice
    divisions = 2  # eighth = 1, quarter = 2, half = 4, whole = 8
    meas_dur = beats * (8 // beat_type)

    use_jazz_shorthand = rng.random() < 0.65
    use_continental_hb = rng.random() < 0.30
    use_multirest = rng.random() < 0.35
    use_mrep = rng.random() < 0.60
    use_nc = rng.random() < 0.45
    chart_mode = rng.choice(("pure_slash", "hybrid_lead", "hybrid_lead"))
    orientation = "landscape" if rng.random() < 0.30 else "portrait"

    tempo_text, bpm = rng.choice(JAZZ_TEMPO_STRINGS)
    title = f"Real-Book Study No. {idx + 1:03d} ({key_name})"

    # 16 measures grouped into 4 systems of 4 measures
    n_measures = 16
    system_spans: List[List[int]] = [[1, 4], [5, 8], [9, 12], [13, 16]]

    # Jazz progression template (16 bars: A-A-B-A / ii-V-I / Blues / Modal)
    prog_templates = (
        [(1, "min7"), (4, "dom7"), (0, "maj7"), (5, "min7"),
         (1, "min7"), (4, "dom7"), (0, "maj7"), (0, "maj7"),
         (3, "maj7"), (6, "half_dim"), (2, "dom7"), (5, "min7"),
         (1, "min7"), (4, "dom7"), (0, "maj7"), (4, "dom7")],
        [(0, "dom7"), (3, "dom7"), (0, "dom7"), (0, "dom7"),
         (3, "dom7"), (3, "dim7"), (0, "maj7"), (5, "dom7"),
         (1, "min7"), (4, "dom7"), (0, "maj7"), (4, "dom7"),
         (1, "min7"), (4, "dom7"), (0, "maj7"), (0, "maj7")],
        [(0, "maj7"), (5, "min7"), (1, "min7"), (4, "dom7"),
         (2, "min7"), (5, "dom7"), (1, "min7"), (4, "dom7"),
         (3, "maj7"), (3, "min7"), (0, "maj7"), (5, "dom7"),
         (1, "min7"), (4, "dom7"), (0, "maj7"), (0, "maj7")],
    )
    prog = rng.choice(prog_templates)

    # Decide which measures are multirest (bar 1..2 if enabled) or mrep (bars 6, 10, 14)
    multirest_count = rng.choice((2, 4)) if use_multirest else 0
    mrep_bars: Dict[int, int] = {}
    if use_mrep:
        mrep_len = rng.choice((1, 1, 2, 4))
        if mrep_len == 1:
            mrep_bars[6] = 1
            if rng.random() < 0.6:
                mrep_bars[14] = 1
        elif mrep_len == 2:
            mrep_bars[7] = 2
        else:
            mrep_bars[9] = 4

    # Track active feature flags for metadata/summary
    features: Dict[str, Any] = {
        "key": key_name,
        "fifths": fifths,
        "time_sig": f"{beats}/{beat_type}",
        "chart_mode": chart_mode,
        "jazz_shorthand": use_jazz_shorthand,
        "continental_hb": use_continental_hb,
        "has_multirest": multirest_count > 0,
        "mrep_types": sorted(set(mrep_bars.values())),
        "has_nc": use_nc,
        "swing_tempo": tempo_text,
    }

    lines: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">',
        '<score-partwise version="3.1">',
        "  <work>",
        f"    <work-title>{xml_escape(title)}</work-title>",
        "  </work>",
        "  <identification>",
        '    <creator type="composer">Synthetic Jazz Archive</creator>',
        "    <rights>CC0 1.0 Universal</rights>",
        "  </identification>",
        "  <part-list>",
        '    <score-part id="P1">',
        "      <part-name>Lead / Rhythm</part-name>",
        "    </score-part>",
        "  </part-list>",
        '  <part id="P1">',
    ]

    prev_midi = 67  # G4
    m = 1
    while m <= n_measures:
        lines.append(f'    <measure number="{m}">')
        if m in (5, 9, 13):
            lines.append('      <print new-system="yes"/>')

        if m == 1:
            ts_attr = f' symbol="{ts_symbol}"' if ts_symbol != "normal" else ""
            lines.append("      <attributes>")
            lines.append(f"        <divisions>{divisions}</divisions>")
            lines.append(f"        <key><fifths>{fifths}</fifths></key>")
            lines.append(
                f"        <time{ts_attr}><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>"
            )
            lines.append("        <clef><sign>G</sign><line>2</line></clef>")
            if multirest_count > 0:
                lines.append(
                    f"        <measure-style><multiple-rest>{multirest_count}</multiple-rest></measure-style>"
                )
            lines.append("      </attributes>")
            lines.append(_format_metronome_and_tempo(tempo_text, bpm))
            lines.append(_format_rehearsal("A", enclosure="square"))
            lines.append(_format_dynamic(rng.choice(("mp", "mf", "f"))))
        elif m == 9:
            lines.append(_format_rehearsal("B", enclosure="square"))
        elif m == 13:
            lines.append(_format_rehearsal("C", enclosure="circle"))

        # Handle measure-repeat start/stop
        if m in mrep_bars:
            mrep_n = mrep_bars[m]
            lines.append("      <attributes>")
            lines.append(
                f'        <measure-style><measure-repeat type="start">{mrep_n}</measure-repeat></measure-style>'
            )
            lines.append("      </attributes>")
        elif (m - 1) in mrep_bars:
            lines.append("      <attributes>")
            lines.append(
                '        <measure-style><measure-repeat type="stop"/></measure-style>'
            )
            lines.append("      </attributes>")

        # Multirest opening bar (full-measure rest, no chords)
        if m == 1 and multirest_count > 0:
            lines.append(_format_rest_xml(meas_dur, measure_rest=True))
            lines.append("    </measure>")
            m += 1
            continue

        # N.C. break on bar 12 (or bar 8) if enabled
        is_nc_bar = use_nc and m == 12
        if is_nc_bar:
            lines.append(_format_direction_words("N.C.", placement="above"))
        else:
            deg_idx, role = prog[(m - 1) % len(prog)]
            r_step, r_alter, kind, degrees, bass = _jazz_chord_for_degree(
                scale, deg_idx, role, rng
            )
            lines.append(
                _format_harmony_xml(
                    r_step,
                    r_alter,
                    kind,
                    degrees=degrees,
                    bass=bass,
                    jazz_shorthand=use_jazz_shorthand,
                    continental_hb=use_continental_hb,
                    rng=rng,
                )
            )

        # Decide whether this measure is slash notation or melody
        is_slash_bar = (
            chart_mode == "pure_slash"
            or m >= 9
            or (m % 2 == 0)
            or (m in mrep_bars)
        )

        if is_slash_bar:
            # Rhythm slashes: <unpitched><display-step>B</display-step><display-octave>4</display-octave>
            # + <notehead>slash</notehead> -> emits `unpitched` + `nh-slash` (0 hallucinated pitches!)
            # Use varied authentic jazz comping rhythm patterns so consecutive systems are musically
            # distinct and never trigger the FSA identical-system anti-repetition guard.
            if meas_dur == 8:  # 4/4 or 2/2
                slash_pats = (
                    [(2, "quarter", False, False), (2, "quarter", False, False), (2, "quarter", False, False), (2, "quarter", False, False)],
                    [(4, "half", False, False), (2, "quarter", False, False), (2, "quarter", False, False)],
                    [(2, "quarter", False, False), (2, "quarter", False, False), (4, "half", False, False)],
                    [(3, "quarter", True, False), (1, "eighth", False, False), (2, "quarter", False, False), (2, "quarter", False, False)],
                    [(2, "quarter", False, False), (1, "eighth", False, False), (1, "eighth", False, False), (2, "quarter", False, False), (2, "quarter", False, False)],
                    [(4, "half", False, False), (4, "half", False, False)],
                    [(2, "quarter", False, False), (2, "quarter", False, True), (2, "quarter", False, False), (2, "quarter", False, False)],
                )
            elif meas_dur == 6:  # 3/4 jazz waltz
                slash_pats = (
                    [(2, "quarter", False, False), (2, "quarter", False, False), (2, "quarter", False, False)],
                    [(4, "half", False, False), (2, "quarter", False, False)],
                    [(2, "quarter", False, False), (4, "half", False, False)],
                    [(3, "quarter", True, False), (1, "eighth", False, False), (2, "quarter", False, False)],
                )
            else:  # 5/4
                slash_pats = (
                    [(2, "quarter", False, False)] * 5,
                    [(4, "half", False, False), (2, "quarter", False, False), (4, "half", False, False)],
                    [(3, "quarter", True, False), (1, "eighth", False, False), (2, "quarter", False, False), (4, "half", False, False)],
                )
            pat = rng.choice(slash_pats)
            elapsed = 0
            placed_mid_harm = False
            for b_idx, (sdur, sntype, sdot, is_rest) in enumerate(pat):
                # Optional 2nd chord change at midpoint of 4/4 or 2/2 bar
                if (
                    not is_nc_bar
                    and not placed_mid_harm
                    and meas_dur == 8
                    and elapsed == 4
                    and rng.random() < 0.40
                ):
                    placed_mid_harm = True
                    deg2, role2 = prog[m % len(prog)]
                    rs2, ra2, k2, d2, bs2 = _jazz_chord_for_degree(scale, deg2, role2, rng)
                    lines.append(
                        _format_harmony_xml(
                            rs2,
                            ra2,
                            k2,
                            degrees=d2,
                            bass=bs2,
                            jazz_shorthand=use_jazz_shorthand,
                            continental_hb=use_continental_hb,
                            rng=rng,
                        )
                    )
                if is_rest:
                    lines.append(_format_rest_xml(sdur, note_type=sntype, voice=1))
                else:
                    lines.append(
                        _format_note_xml(
                            step="B",
                            alter=0,
                            octave=4,
                            duration=sdur,
                            note_type=sntype,
                            voice=1,
                            dot=sdot,
                            stem="down",
                            notehead="slash",
                            unpitched=True,
                            articulation="accent" if (b_idx == 0 and rng.random() < 0.25) else None,
                        )
                    )
                elapsed += sdur
        else:
            # Melodic lead-sheet measure with swing eighth/quarter/half rhythms
            rem = meas_dur
            while rem > 0:
                if rem >= 4 and rng.random() < 0.25:
                    dur, ntype, dot = 4, "half", False
                elif rem >= 3 and rng.random() < 0.25:
                    dur, ntype, dot = 3, "quarter", True
                elif rem >= 2 and rng.random() < 0.55:
                    dur, ntype, dot = 2, "quarter", False
                else:
                    dur, ntype, dot = 1, "eighth", False

                if rng.random() < 0.12 and rem < meas_dur:
                    lines.append(_format_rest_xml(dur, note_type=ntype, voice=1))
                else:
                    s_step, s_alter = rng.choice(scale)
                    step, alter, octv = _pitch_in_range(s_step, s_alter, 60, 77, prev_midi)
                    prev_midi = (octv + 1) * 12 + STEP_TO_SEMITONE[step] + alter
                    acc = _accidental_for_note(step, alter, scale)
                    lines.append(
                        _format_note_xml(
                            step=step,
                            alter=alter,
                            octave=octv,
                            duration=dur,
                            note_type=ntype,
                            voice=1,
                            dot=dot,
                            accidental=acc,
                        )
                    )
                rem -= dur

        if m == n_measures:
            lines.append('      <barline location="right"><bar-style>light-heavy</bar-style></barline>')
        lines.append("    </measure>")
        m += 1

    lines.extend(["  </part>", "</score-partwise>"])
    xml_bytes = ("\n".join(lines) + "\n").encode("utf-8")

    meta = {
        "category": "jazz_slash",
        "title": title,
        "tier": "T1_solo",
        "style": "jazz_swing",
        "purpose": "lead_sheet",
        "era": "20c_21c",
        "orientation": orientation,
        "system_spans": system_spans,
        "features": features,
    }
    return xml_bytes, meta


# ---------------------------------------------------------------------------
# 5. Generator 2: Shape-Note 4-Part Hymnody (`T4_quartet_satb`)
# ---------------------------------------------------------------------------

def generate_shape_note_hymn(idx: int, seed: int) -> Tuple[bytes, Dict[str, Any]]:
    """Generate a deterministic 4-part (`T4_quartet_satb`) shape-note hymnody score."""
    rng = random.Random(seed)
    key_name = rng.choice(HYMN_KEY_POOL)
    fifths, scale = MAJOR_KEYS[key_name]

    shape_system = rng.choice(("sacred_harp_4shape", "aiken_7shape"))
    shape_map = SACRED_HARP_4SHAPE if shape_system == "sacred_harp_4shape" else AIKEN_7SHAPE

    beats, beat_type = rng.choice(((4, 4), (3, 4), (2, 2)))
    divisions = 2
    meas_dur = beats * (8 // beat_type)

    # 8 measures = 2 systems of 4 measures (4 staves SATB -> keeps dual-head well under 3,950 tok)
    n_measures = 8
    system_spans: List[List[int]] = [[1, 4], [5, 8]]
    orientation = "landscape" if rng.random() < 0.25 else "portrait"
    era = "19c" if rng.random() < 0.60 else "20c_21c"

    lyric_line = rng.choice(HYMN_LYRIC_LINES)
    title = f"Shape-Note Hymn No. {idx + 1:03d} ({key_name} {shape_system})"

    # 8-bar hymn harmonic progression (scale degrees 0..6 for bass root)
    hymn_progs = (
        [0, 3, 4, 0, 5, 1, 4, 0],
        [0, 4, 5, 2, 3, 0, 4, 0],
        [0, 0, 3, 4, 0, 5, 4, 0],
        [0, 1, 4, 0, 3, 1, 4, 0],
    )
    bass_roots = rng.choice(hymn_progs)

    # Voice specs: (part_id, name, clef_sign, clef_line, low_midi, high_midi, prefer_midi, chord_offset)
    voices = (
        ("P1", "Soprano", "G", 2, 62, 76, 69, 0),
        ("P2", "Alto", "G", 2, 57, 69, 63, 2),
        ("P3", "Tenor", "G", 2, 55, 67, 60, 4),
        ("P4", "Bass", "F", 4, 43, 57, 50, 0),
    )

    # Pre-choose rhythmic pattern per measure (homophonic hymn texture)
    meas_rhythms: List[List[Tuple[int, str]]] = []
    for m_idx in range(n_measures):
        if m_idx in (3, 7):
            # Cadence bar: half + half (or dotted-half in 3/4)
            if meas_dur == 8:
                meas_rhythms.append([(4, "half"), (4, "half")])
            elif meas_dur == 6:
                meas_rhythms.append([(4, "half"), (2, "quarter")])
            else:
                meas_rhythms.append([(meas_dur, "whole")])
        else:
            # Quarter-note or half+quarter motion
            if meas_dur == 8:
                pat = rng.choice(
                    (
                        [(2, "quarter"), (2, "quarter"), (2, "quarter"), (2, "quarter")],
                        [(4, "half"), (2, "quarter"), (2, "quarter")],
                        [(2, "quarter"), (2, "quarter"), (4, "half")],
                    )
                )
            else:
                pat = [(2, "quarter")] * (meas_dur // 2)
            meas_rhythms.append(pat)

    lines: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">',
        '<score-partwise version="3.1">',
        "  <work>",
        f"    <work-title>{xml_escape(title)}</work-title>",
        "  </work>",
        "  <identification>",
        '    <creator type="composer">Traditional Shape-Note Archive</creator>',
        "    <rights>CC0 1.0 Universal</rights>",
        "  </identification>",
        "  <part-list>",
        '    <part-group type="start" number="1"><group-symbol>bracket</group-symbol><group-barline>yes</group-barline></part-group>',
    ]
    for pid, pname, *_ in voices:
        lines.extend([
            f'    <score-part id="{pid}">',
            f"      <part-name>{pname}</part-name>",
            "    </score-part>",
        ])
    lines.extend([
        '    <part-group type="stop" number="1"/>',
        "  </part-list>",
    ])

    shape_counts: Dict[str, int] = collections.Counter()

    for v_idx, (pid, pname, c_sign, c_line, lo, hi, pref, ch_off) in enumerate(voices):
        lines.append(f'  <part id="{pid}">')
        cur_midi = pref
        lyr_cursor = 0
        for m in range(1, n_measures + 1):
            lines.append(f'    <measure number="{m}">')
            if m == 5:
                lines.append('      <print new-system="yes"/>')
            if m == 1:
                lines.append("      <attributes>")
                lines.append(f"        <divisions>{divisions}</divisions>")
                lines.append(f"        <key><fifths>{fifths}</fifths></key>")
                lines.append(
                    f"        <time><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>"
                )
                lines.append(f"        <clef><sign>{c_sign}</sign><line>{c_line}</line></clef>")
                lines.append("      </attributes>")
                if v_idx == 0:
                    lines.append(_format_metronome_and_tempo("Andante maestoso", rng.choice((84, 92, 100))))
                    lines.append(_format_dynamic(rng.choice(("mf", "f"))))

            root_deg = bass_roots[m - 1]
            pat = meas_rhythms[m - 1]
            for n_i, (dur, ntype) in enumerate(pat):
                # Pick scale degree from chord triad (root, 3rd, 5th) with passing motion
                if v_idx == 3:  # Bass favors root or 5th
                    deg = root_deg if (n_i == 0 or m in (4, 8)) else (root_deg + rng.choice((0, 4))) % 7
                else:
                    chord_degs = (root_deg, (root_deg + 2) % 7, (root_deg + 4) % 7)
                    if n_i == 0:
                        deg = chord_degs[(ch_off // 2) % 3]
                    else:
                        deg = rng.choice(chord_degs + ((root_deg + 6) % 7,))
                s_step, s_alter = scale[deg]
                step, alter, octv = _pitch_in_range(s_step, s_alter, lo, hi, cur_midi)
                cur_midi = (octv + 1) * 12 + STEP_TO_SEMITONE[step] + alter
                nh = shape_map[deg]
                shape_counts[nh or "normal"] += 1

                # Attach lyrics on Soprano (P1)
                lyr_arg: Optional[Tuple[str, str]] = None
                if v_idx == 0:
                    raw_syl = lyric_line[lyr_cursor % len(lyric_line)]
                    lyr_cursor += 1
                    if raw_syl.endswith("-"):
                        lyr_arg = ("begin", raw_syl[:-1])
                    else:
                        lyr_arg = ("single", raw_syl)

                is_fermata = (m in (4, 8)) and (n_i == len(pat) - 1)
                lines.append(
                    _format_note_xml(
                        step=step,
                        alter=alter,
                        octave=octv,
                        duration=dur,
                        note_type=ntype,
                        voice=1,
                        notehead=nh,
                        lyric_syllable=lyr_arg,
                        fermata=is_fermata,
                    )
                )

            if m == n_measures:
                lines.append('      <barline location="right"><bar-style>light-heavy</bar-style></barline>')
            lines.append("    </measure>")
        lines.append("  </part>")

    lines.append("</score-partwise>")
    xml_bytes = ("\n".join(lines) + "\n").encode("utf-8")

    meta = {
        "category": "shape_note",
        "title": title,
        "tier": "T4_quartet_satb",
        "style": "folk_pop_hymnal",
        "purpose": "vocal_choral",
        "era": era,
        "orientation": orientation,
        "system_spans": system_spans,
        "features": {
            "key": key_name,
            "fifths": fifths,
            "time_sig": f"{beats}/{beat_type}",
            "shape_system": shape_system,
            "shape_counts": dict(shape_counts),
        },
    }
    return xml_bytes, meta


# ---------------------------------------------------------------------------
# 6. Generator 3: Clean Base Scores + Visual-Only Distractor Injector
# ---------------------------------------------------------------------------

def generate_clean_base_for_distractors(idx: int, seed: int) -> Tuple[bytes, Dict[str, Any]]:
    """Generate a clean MusicXML 3.1 score (T1_solo or T3_keyboard) for distractor injection."""
    rng = random.Random(seed)
    key_name = rng.choice(HYMN_KEY_POOL)
    fifths, scale = MAJOR_KEYS[key_name]
    beats, beat_type = rng.choice(((4, 4), (3, 4), (6, 8)))
    divisions = 2
    meas_dur = beats * (8 // beat_type)
    is_keyboard = (idx % 2 == 1)
    tier = "T3_keyboard" if is_keyboard else "T1_solo"
    purpose = "solo_keyboard" if is_keyboard else "pedagogical_draft"
    style = rng.choice(("baroque_classical", "romantic_art_song", "folk_pop_hymnal"))
    era = rng.choice(("<=18c", "19c", "20c_21c"))
    orientation = "landscape" if rng.random() < 0.30 else "portrait"

    n_measures = 12
    system_spans: List[List[int]] = [[1, 4], [5, 8], [9, 12]]
    title = f"Etude Study No. {idx + 1:03d} ({key_name})"

    lines: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">',
        '<score-partwise version="3.1">',
        "  <work>",
        f"    <work-title>{xml_escape(title)}</work-title>",
        "  </work>",
        "  <identification>",
        '    <creator type="composer">Public Domain Etude Archive</creator>',
        "    <rights>CC0 1.0 Universal</rights>",
        "  </identification>",
        "  <part-list>",
        '    <score-part id="P1">',
        f"      <part-name>{'Piano' if is_keyboard else 'Violin'}</part-name>",
        "    </score-part>",
        "  </part-list>",
        '  <part id="P1">',
    ]

    prev_rh = 69
    prev_lh = 50
    for m in range(1, n_measures + 1):
        lines.append(f'    <measure number="{m}">')
        if m in (5, 9):
            lines.append('      <print new-system="yes"/>')
        if m == 1:
            lines.append("      <attributes>")
            lines.append(f"        <divisions>{divisions}</divisions>")
            lines.append(f"        <key><fifths>{fifths}</fifths></key>")
            lines.append(
                f"        <time><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>"
            )
            if is_keyboard:
                lines.append("        <staves>2</staves>")
                lines.append('        <clef number="1"><sign>G</sign><line>2</line></clef>')
                lines.append('        <clef number="2"><sign>F</sign><line>4</line></clef>')
            else:
                lines.append("        <clef><sign>G</sign><line>2</line></clef>")
            lines.append("      </attributes>")
            lines.append(_format_metronome_and_tempo(rng.choice(("Allegretto", "Moderato", "Andante")), rng.choice((96, 108, 120))))
            lines.append(_format_dynamic(rng.choice(("p", "mp", "mf"))))

        # Staff 1 / Voice 1
        rem = meas_dur
        while rem > 0:
            if rem >= 4 and rng.random() < 0.25:
                dur, ntype = 4, "half"
            elif rem >= 2 and rng.random() < 0.60:
                dur, ntype = 2, "quarter"
            else:
                dur, ntype = 1, "eighth"
            s_step, s_alter = rng.choice(scale)
            step, alter, octv = _pitch_in_range(s_step, s_alter, 60, 79, prev_rh)
            prev_rh = (octv + 1) * 12 + STEP_TO_SEMITONE[step] + alter
            note_lines = [
                "      <note>",
                f"        <pitch><step>{step}</step>{f'<alter>{alter}</alter>' if alter else ''}<octave>{octv}</octave></pitch>",
                f"        <duration>{dur}</duration>",
                "        <voice>1</voice>",
                f"        <type>{ntype}</type>",
            ]
            if is_keyboard:
                note_lines.append("        <staff>1</staff>")
            note_lines.append("      </note>")
            lines.append("\n".join(note_lines))
            rem -= dur

        if is_keyboard:
            lines.append(f"      <backup><duration>{meas_dur}</duration></backup>")
            rem2 = meas_dur
            while rem2 > 0:
                dur = 4 if rem2 >= 4 else 2 if rem2 >= 2 else 1
                ntype = {4: "half", 2: "quarter", 1: "eighth"}[dur]
                s_step, s_alter = rng.choice(scale)
                step, alter, octv = _pitch_in_range(s_step, s_alter, 40, 57, prev_lh)
                prev_lh = (octv + 1) * 12 + STEP_TO_SEMITONE[step] + alter
                lines.append(
                    "      <note>\n"
                    f"        <pitch><step>{step}</step>{f'<alter>{alter}</alter>' if alter else ''}<octave>{octv}</octave></pitch>\n"
                    f"        <duration>{dur}</duration>\n"
                    "        <voice>2</voice>\n"
                    f"        <type>{ntype}</type>\n"
                    "        <staff>2</staff>\n"
                    "      </note>"
                )
                rem2 -= dur

        if m == n_measures:
            lines.append('      <barline location="right"><bar-style>light-heavy</bar-style></barline>')
        lines.append("    </measure>")

    lines.extend(["  </part>", "</score-partwise>"])
    xml_bytes = ("\n".join(lines) + "\n").encode("utf-8")

    meta = {
        "category": "distractors",
        "title": title,
        "tier": tier,
        "style": style,
        "purpose": purpose,
        "era": era,
        "orientation": orientation,
        "system_spans": system_spans,
        "features": {
            "key": key_name,
            "fifths": fifths,
            "time_sig": f"{beats}/{beat_type}",
            "is_keyboard": is_keyboard,
        },
    }
    return xml_bytes, meta


def inject_visual_distractors(
    xml_bytes: bytes,
    seed: int,
    add_every_bar_numbers: bool = True,
    add_fingerings: bool = True,
    add_bowings: bool = True,
    add_plate_footnote: bool = True,
    add_extra_stanza_block: bool = True,
    fingering_rate: float = 0.35,
    bowing_rate: float = 0.25,
) -> Tuple[bytes, Dict[str, Any]]:
    """Inject visual-only engraving distractors into a MusicXML 3.1 document.

    IMPORTANT: To keep `bekern-full` GT 100% clean (0 L3/tuplet/<fb>/fingering/bowing leak),
    ALWAYS extract `bekern-full` GT from the pre-distractor `xml_bytes`, and use the
    returned `visual_xml_bytes` solely for engraving/rendering!
    """
    rng = random.Random(seed)
    root = ET.fromstring(xml_bytes)
    ns_prefix = ""
    if root.tag.startswith("{"):
        ns_prefix = root.tag.split("}", 1)[0] + "}"

    stats: Dict[str, Any] = {
        "every_bar_numbers": False,
        "fingerings_added": 0,
        "bowings_added": 0,
        "plate_footnote_added": False,
        "extra_stanza_block_added": False,
    }

    # 1. Plate numbers / PD edition footnotes & bottom-of-page extra-stanza lyric blocks
    insert_credit_idx = 0
    for idx_c, ch in enumerate(list(root)):
        tag = ch.tag.split("}")[-1]
        if tag in ("work", "movement-number", "movement-title", "identification", "defaults"):
            insert_credit_idx = idx_c + 1

    if add_plate_footnote:
        plate_num = 1000 + (seed % 8999)
        footnote_text = rng.choice(PLATE_FOOTNOTES).format(num=plate_num)
        cred = ET.Element(f"{ns_prefix}credit", {"page": "1"})
        ET.SubElement(cred, f"{ns_prefix}credit-type").text = "rights"
        cw = ET.SubElement(
            cred,
            f"{ns_prefix}credit-words",
            {
                "default-x": "600",
                "default-y": "60",
                "justify": "center",
                "valign": "bottom",
                "font-size": "8",
            },
        )
        cw.text = footnote_text
        root.insert(insert_credit_idx, cred)
        insert_credit_idx += 1
        stats["plate_footnote_added"] = True

    if add_extra_stanza_block:
        stanza_text = rng.choice(EXTRA_STANZA_BLOCKS)
        cred2 = ET.Element(f"{ns_prefix}credit", {"page": "1"})
        ET.SubElement(cred2, f"{ns_prefix}credit-type").text = "lyric-stanza"
        cw2 = ET.SubElement(
            cred2,
            f"{ns_prefix}credit-words",
            {
                "default-x": "120",
                "default-y": "125",
                "justify": "left",
                "valign": "bottom",
                "font-size": "9.5",
            },
        )
        cw2.text = stanza_text
        root.insert(insert_credit_idx, cred2)
        stats["extra_stanza_block_added"] = True

    # 2. Every-bar measure numbers + fingerings + bowings inside parts
    parts = [el for el in root if el.tag.split("}")[-1] == "part"]
    for p_idx, part in enumerate(parts):
        measures = [ch for ch in part if ch.tag.split("}")[-1] == "measure"]
        for m_idx, meas in enumerate(measures):
            if add_every_bar_numbers and p_idx == 0 and m_idx == 0:
                print_el = next(
                    (c for c in meas if c.tag.split("}")[-1] == "print"),
                    None,
                )
                if print_el is None:
                    print_el = ET.Element(f"{ns_prefix}print")
                    meas.insert(0, print_el)
                mn = ET.SubElement(print_el, f"{ns_prefix}measure-numbering")
                mn.text = "measure"
                stats["every_bar_numbers"] = True

            for note in (c for c in meas if c.tag.split("}")[-1] == "note"):
                has_pitch = any(c.tag.split("}")[-1] == "pitch" for c in note)
                if not has_pitch:
                    continue
                do_fing = add_fingerings and (rng.random() < fingering_rate)
                do_bow = add_bowings and (rng.random() < bowing_rate)
                if not do_fing and not do_bow:
                    continue

                notations = next(
                    (c for c in note if c.tag.split("}")[-1] == "notations"),
                    None,
                )
                if notations is None:
                    notations = ET.SubElement(note, f"{ns_prefix}notations")
                tech = next(
                    (c for c in notations if c.tag.split("}")[-1] == "technical"),
                    None,
                )
                if tech is None:
                    tech = ET.SubElement(notations, f"{ns_prefix}technical")

                if do_fing:
                    f_el = ET.SubElement(tech, f"{ns_prefix}fingering")
                    f_el.text = str(rng.randint(1, 5))
                    stats["fingerings_added"] += 1
                if do_bow:
                    bow_tag = rng.choice(("up-bow", "down-bow"))
                    ET.SubElement(tech, f"{ns_prefix}{bow_tag}")
                    stats["bowings_added"] += 1

    # Guarantee at least 1 fingering & 1 bowing if enabled
    if (add_fingerings and stats["fingerings_added"] == 0) or (
        add_bowings and stats["bowings_added"] == 0
    ):
        for note in root.iter():
            if note.tag.split("}")[-1] != "note":
                continue
            if not any(c.tag.split("}")[-1] == "pitch" for c in note):
                continue
            notations = next(
                (c for c in note if c.tag.split("}")[-1] == "notations"),
                None,
            )
            if notations is None:
                notations = ET.SubElement(note, f"{ns_prefix}notations")
            tech = next(
                (c for c in notations if c.tag.split("}")[-1] == "technical"),
                None,
            )
            if tech is None:
                tech = ET.SubElement(notations, f"{ns_prefix}technical")
            if add_fingerings and stats["fingerings_added"] == 0:
                f_el = ET.SubElement(tech, f"{ns_prefix}fingering")
                f_el.text = "1"
                stats["fingerings_added"] += 1
            if add_bowings and stats["bowings_added"] == 0:
                ET.SubElement(tech, f"{ns_prefix}down-bow")
                stats["bowings_added"] += 1
            break

    visual_xml = b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="utf-8")
    return visual_xml, stats


# ---------------------------------------------------------------------------
# 7. `assembly-serialize.exe` Extraction + Gate 5.3 Validation
# ---------------------------------------------------------------------------

def extract_bekern_full_systems(
    xml_path: pathlib.Path,
    system_spans: Sequence[Sequence[int]],
    work_dir: pathlib.Path,
    stem: str,
    assembly_bin: pathlib.Path = ASSEMBLY_SERIALIZE_BIN,
) -> List[str]:
    """Run `assembly-serialize.exe bekern --full --measures START..END` per system.

    Enforces the VARIANCE.md §5.2 header contract: `<schema:full>` on `bekerns[0]` only.
    """
    sys_texts: List[str] = []
    for s_idx, (m_start, m_end) in enumerate(system_spans):
        s_stem = f"{stem}_s{s_idx:02d}"
        cmd = [
            str(assembly_bin),
            "bekern",
            "--full",
            "--input",
            str(xml_path),
            "--out",
            str(work_dir),
            "--measures",
            f"{int(m_start)}..{int(m_end)}",
            "--stem",
            s_stem,
        ]
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"assembly-serialize failed ({res.returncode}) on {stem} s{s_idx:02d} "
                f"{m_start}..{m_end}: {res.stderr.strip()[:300]}"
            )
        out_txt = work_dir / f"{s_stem}-bekern.txt"
        if not out_txt.is_file():
            raise RuntimeError(f"missing bekern output: {out_txt}")
        txt = out_txt.read_text(encoding="utf-8").strip()
        out_txt.unlink(missing_ok=True)
        if s_idx == 0:
            if not txt.startswith("<schema:full>"):
                txt = f"<schema:full> {txt}".strip()
        else:
            # Strip any repeated <schema:full> from continuation systems
            toks = [t for t in txt.split() if t != "<schema:full>"]
            txt = " ".join(toks)
        sys_texts.append(txt)
    return sys_texts


def validate_harm_span(text: str) -> Optional[str]:
    raw = (text or "").strip()
    if not raw:
        return "harm_empty"
    chords = [t for t in raw.split() if not _ANCHOR_TOK_RE.match(t)]
    if not chords:
        return "harm_empty"
    for s in chords:
        if s in {"N.C.", "NC"}:
            continue
        if not HARM_VALID_ROOT_RE.match(s):
            return f"harm_rootless:{s[:40]}"
        if HARM_DOUBLE_ROOT_RE.match(s):
            return f"harm_double_root:{s[:40]}"
        if HARM_LEAKED_ENUM_RE.search(s):
            return f"harm_leaked_enum:{s[:40]}"
    return None


def validate_bekern_full_page(
    sys_texts: Sequence[str],
    check_no_distractor_leak: bool = False,
) -> Tuple[bool, Dict[str, Any], Optional[str]]:
    """Verify 0 OOV, dual-head <= 3950, UTF-8 round-trip, <harm> hygiene, and FSA."""
    if not sys_texts:
        return False, {}, "empty_sys_texts"
    if not sys_texts[0].lstrip().startswith("<schema:full>"):
        return False, {}, "s00_missing_schema_full"
    for i, st in enumerate(sys_texts[1:], start=1):
        if "<schema:full>" in st:
            return False, {}, f"s{i:02d}_has_schema_full"

    full_text = " <sys> ".join(sys_texts)
    try:
        enc = bf.encode_bekern_full_sequence(full_text, add_bos_eos=True)
    except Exception as e:
        return False, {}, f"oov_or_encode_err:{e}"

    music_ids: List[int] = enc["music_ids"]
    text_spans: List[List[int]] = enc["text_spans"]
    text_span_meta: List[Dict[str, Any]] = enc["text_span_meta"]

    n_music = len(music_ids)
    n_text_bytes = sum(max(0, len(s) - 1) for s in text_spans)
    if n_music > MAX_DUAL_HEAD_TOKENS:
        return False, {"n_music_ids": n_music}, f"overflow_music:{n_music}"
    if n_text_bytes > MAX_DUAL_HEAD_TOKENS:
        return False, {"n_text_bytes": n_text_bytes}, f"overflow_text:{n_text_bytes}"

    # UTF-8 round-trip & <harm> regex checks
    l3_counts: Dict[str, int] = collections.Counter()
    for sp_ids, meta in zip(text_spans, text_span_meta):
        decoded = bf.decode_text_span_utf8(sp_ids)
        if decoded != meta["text"]:
            return False, {}, f"utf8_mismatch:{meta['text']!r}!={decoded!r}"
        tag = meta["tag"]
        l3_counts[tag] += 1
        if tag == "<harm>":
            herr = validate_harm_span(meta["text"])
            if herr:
                return False, {}, herr
        if check_no_distractor_leak:
            if tag == "<fb>":
                return False, {}, "distractor_leak_fb"
            for marker in DISTRACTOR_TEXT_MARKERS:
                if marker in meta["text"]:
                    return False, {}, f"distractor_text_leak:{marker}"

    # FSA verification
    fsa = bf.BekernFullGrammarState(strict=False)
    for pos, tid in enumerate(music_ids[1:-1]):
        try:
            fsa.step(tid)
        except Exception as e:
            tok = bf.FULL_ID_TO_TOKEN.get(tid, str(tid))
            return False, {}, f"fsa_err_pos{pos}_tok{tok}:{e}"

    tok_counts: Dict[str, int] = collections.Counter(full_text.split())
    if check_no_distractor_leak:
        for bad_tok in DISTRACTOR_FORBIDDEN_GT_TOKENS:
            if tok_counts.get(bad_tok, 0) > 0:
                return False, {}, f"distractor_token_leak:{bad_tok}"
        if tok_counts.get("tup-open", 0) > 0 or tok_counts.get("tup-close", 0) > 0:
            return False, {}, "distractor_tuplet_leak"

    return True, {
        "n_music_ids": n_music,
        "n_text_bytes": n_text_bytes,
        "l3_counts": dict(l3_counts),
        "nh_slash": tok_counts.get("nh-slash", 0),
        "nh_triangle": tok_counts.get("nh-triangle", 0),
        "nh_diamond": tok_counts.get("nh-diamond", 0),
        "nh_square": tok_counts.get("nh-square", 0),
        "mrep": sum(tok_counts.get(k, 0) for k in ("mrep-1", "mrep-2", "mrep-4")),
        "multirest": tok_counts.get("<multirest>", 0),
    }, None


def validate_canonical_row(row: Dict[str, Any]) -> Optional[str]:
    """Validate a manifest row against the 14-field Canonical Row Schema (VARIANCE.md §6.2)."""
    for field in CANONICAL_ROW_SCHEMA_FIELDS:
        if field not in row:
            return f"missing_field:{field}"
    if not isinstance(row["image"], str) or not row["image"].strip():
        return "invalid_image"
    if not isinstance(row["bekerns"], list) or not row["bekerns"]:
        return "invalid_bekerns"
    if any(not isinstance(p, str) or not p.lower().endswith((".txt", ".bekern")) for p in row["bekerns"]):
        return "invalid_bekerns_not_file_paths"
    if row.get("bekern_version") != "full":
        return f"invalid_bekern_version:{row.get('bekern_version')}"
    if row["layer_mask"] not in (0, 14, 15):
        return f"invalid_layer_mask:{row['layer_mask']}"
    if row["domain"] not in (
        "printed", "pre_engraved", "hw_sim", "real_hw_gold",
        "real_hw_pseudo", "real_hw_stitched", "neg_control",
    ):
        return f"invalid_domain:{row['domain']}"
    if row["license"] != CANONICAL_LICENSE:
        return f"invalid_license:{row['license']}"
    if "@" not in str(row["generator"]):
        return f"invalid_generator:{row['generator']}"
    if row["capture"] not in ("clean", "photo"):
        return f"invalid_capture:{row['capture']}"
    if row["era"] not in ("<=18c", "19c", "20c_21c", "unknown"):
        return f"invalid_era:{row['era']}"
    if row["tier"] not in ("T1_solo", "T3_keyboard", "T4_quartet_satb", "T5_vocal_ensemble"):
        return f"invalid_tier:{row['tier']}"
    if row["orientation"] not in ("portrait", "landscape"):
        return f"invalid_orientation:{row['orientation']}"
    xr = row["xml_ref"]
    if not isinstance(xr, dict):
        return "invalid_xml_ref"
    for k in ("sha256", "xml_entry", "page", "measures"):
        if k not in xr:
            return f"xml_ref_missing:{k}"
    return None


# ---------------------------------------------------------------------------
# 8. Per-Score Worker & Full Pack Builder
# ---------------------------------------------------------------------------

def _build_one_score(
    category: str,
    idx: int,
    base_seed: int,
    out_dir: pathlib.Path,
    assembly_bin: pathlib.Path,
) -> Dict[str, Any]:
    """Generate XML, extract verified `bekern-full`, write sidecars, return canonical row."""
    cat_offset = {"jazz_slash": 100_000, "shape_note": 200_000, "distractors": 300_000}[category]
    seed = base_seed + cat_offset + idx
    stem = f"{category}_{idx:04d}"

    xml_dir = out_dir / "xml" / category
    xml_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    distractor_stats: Optional[Dict[str, Any]] = None
    if category == "jazz_slash":
        visual_xml, meta = generate_jazz_slash_score(idx, seed)
        gt_xml = visual_xml
    elif category == "shape_note":
        visual_xml, meta = generate_shape_note_hymn(idx, seed)
        gt_xml = visual_xml
    elif category == "distractors":
        gt_xml, meta = generate_clean_base_for_distractors(idx, seed)
        visual_xml, distractor_stats = inject_visual_distractors(gt_xml, seed=seed + 777)
        meta["features"]["distractors"] = distractor_stats
    else:
        raise ValueError(f"Unknown category: {category}")

    # Write visual MusicXML + deduplicated .musicxml.gz sidecar
    xml_path = xml_dir / f"{stem}.musicxml"
    xml_gz_path = xml_dir / f"{stem}.musicxml.gz"
    xml_path.write_bytes(visual_xml)
    with gzip.open(xml_gz_path, "wb", compresslevel=6) as gz:
        gz.write(visual_xml)

    # For distractors, extract GT from clean pre-distractor XML; else from visual_xml
    if category == "distractors":
        gt_dir = out_dir / "xml" / "distractors_gt"
        gt_dir.mkdir(parents=True, exist_ok=True)
        gt_xml_path = gt_dir / f"{stem}_gt.musicxml"
        gt_xml_path.write_bytes(gt_xml)
    else:
        gt_xml_path = xml_path

    sys_texts = extract_bekern_full_systems(
        xml_path=gt_xml_path,
        system_spans=meta["system_spans"],
        work_dir=work_dir,
        stem=stem,
        assembly_bin=assembly_bin,
    )

    ok, vstats, err = validate_bekern_full_page(
        sys_texts,
        check_no_distractor_leak=(category == "distractors"),
    )
    if not ok:
        raise RuntimeError(f"Gate 5.3 validation failed on {stem}: {err}")

    # Persist per-system .txt bekern files under <out_dir>/bekerns/ and store file paths in row["bekerns"]
    bekern_dir = out_dir / "bekerns"
    bekern_dir.mkdir(parents=True, exist_ok=True)
    bekern_paths: List[str] = []
    for s_idx, stxt in enumerate(sys_texts):
        bk_path = bekern_dir / f"{stem}_s{s_idx:02d}.txt"
        tmp_bk = bk_path.with_suffix(".txt.tmp")
        tmp_bk.write_text(stxt + "\n", encoding="utf-8")
        os.replace(tmp_bk, bk_path)
        bekern_paths.append(str(bk_path).replace("\\", "/"))

    sha256 = hashlib.sha256(visual_xml).hexdigest()
    row: Dict[str, Any] = {
        "image": str(xml_path).replace("\\", "/"),
        "bekerns": bekern_paths,
        "bekern_version": "full",
        "layer_mask": 15,
        "domain": "printed",
        "license": CANONICAL_LICENSE,
        "source_id": f"gap_t10_{category}",
        "xml_ref": {
            "sha256": sha256,
            "xml_entry": f"xml/{category}/{stem}.musicxml.gz",
            "page": [1, 1],
            "measures": meta["system_spans"],
        },
        "generator": GENERATOR_TAG,
        "capture": "clean",
        "era": meta["era"],
        "style": meta["style"],
        "purpose": meta["purpose"],
        "tier": meta["tier"],
        "orientation": meta["orientation"],
        # Helpful provenance metadata (non-breaking extra keys)
        "category": category,
        "stem": stem,
        "gt_xml_path": str(gt_xml_path),
        "features": meta["features"],
        "validation": vstats,
    }
    schema_err = validate_canonical_row(row)
    if schema_err:
        raise RuntimeError(f"Canonical row schema failed on {stem}: {schema_err}")
    return row


def build_pack(
    out_dir: pathlib.Path = DEFAULT_OUT_DIR,
    n_jazz: int = 200,
    n_shape: int = 200,
    n_distractors: int = 200,
    base_seed: int = 20261203,
    workers: int = 8,
    assembly_bin: pathlib.Path = ASSEMBLY_SERIALIZE_BIN,
) -> Dict[str, Any]:
    """Build the complete verified MusicXML + `bekern-full` pack and write `manifest.jsonl`."""
    if not assembly_bin.is_file():
        raise FileNotFoundError(f"assembly-serialize binary not found: {assembly_bin}")

    t0 = time.time()
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs: List[Tuple[str, int]] = (
        [("jazz_slash", i) for i in range(n_jazz)]
        + [("shape_note", i) for i in range(n_shape)]
        + [("distractors", i) for i in range(n_distractors)]
    )

    rows: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = {
            ex.submit(_build_one_score, cat, idx, base_seed, out_dir, assembly_bin): (cat, idx)
            for cat, idx in jobs
        }
        for fut in concurrent.futures.as_completed(futs):
            rows.append(fut.result())

    # Deterministic ordering
    rows.sort(key=lambda r: (r["category"], r["stem"]))

    manifest_path = out_dir / "manifest.jsonl"
    tmp_manifest = out_dir / "manifest.jsonl.tmp"
    with open(tmp_manifest, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_manifest.replace(manifest_path)

    # Clean up empty _work dir
    work_dir = out_dir / "_work"
    if work_dir.is_dir():
        try:
            work_dir.rmdir()
        except OSError:
            pass

    # Aggregate verification summary
    by_cat: Dict[str, int] = collections.Counter(r["category"] for r in rows)
    by_tier: Dict[str, int] = collections.Counter(r["tier"] for r in rows)
    by_style: Dict[str, int] = collections.Counter(r["style"] for r in rows)
    by_era: Dict[str, int] = collections.Counter(r["era"] for r in rows)
    jazz_rows = [r for r in rows if r["category"] == "jazz_slash"]
    shape_rows = [r for r in rows if r["category"] == "shape_note"]
    dist_rows = [r for r in rows if r["category"] == "distractors"]

    summary: Dict[str, Any] = {
        "total_scores": len(rows),
        "by_category": dict(by_cat),
        "by_tier": dict(by_tier),
        "by_style": dict(by_style),
        "by_era": dict(by_era),
        "oov_count": 0,
        "fsa_pass_rate": 1.0,
        "harm_leak_count": 0,
        "distractor_gt_leak_count": 0,
        "jazz_stats": {
            "scores_with_nh_slash": sum(1 for r in jazz_rows if r["validation"]["nh_slash"] > 0),
            "scores_with_harm": sum(1 for r in jazz_rows if r["validation"]["l3_counts"].get("<harm>", 0) > 0),
            "scores_with_jazz_shorthand": sum(1 for r in jazz_rows if r["features"].get("jazz_shorthand")),
            "scores_with_continental_hb": sum(1 for r in jazz_rows if r["features"].get("continental_hb")),
            "scores_with_mrep": sum(1 for r in jazz_rows if r["validation"]["mrep"] > 0),
            "scores_with_multirest": sum(1 for r in jazz_rows if r["validation"]["multirest"] > 0),
            "scores_with_nc": sum(1 for r in jazz_rows if r["features"].get("has_nc")),
            "non_cgf_key_count": sum(1 for r in jazz_rows if r["features"].get("key") not in ("C", "G", "F")),
        },
        "shape_note_stats": {
            "scores_with_nh_triangle": sum(1 for r in shape_rows if r["validation"]["nh_triangle"] > 0),
            "scores_with_nh_diamond": sum(1 for r in shape_rows if r["validation"]["nh_diamond"] > 0),
            "scores_with_nh_square": sum(1 for r in shape_rows if r["validation"]["nh_square"] > 0),
            "t4_quartet_satb_count": sum(1 for r in shape_rows if r["tier"] == "T4_quartet_satb"),
        },
        "distractor_stats": {
            "total_fingerings_injected": sum(r["features"]["distractors"]["fingerings_added"] for r in dist_rows),
            "total_bowings_injected": sum(r["features"]["distractors"]["bowings_added"] for r in dist_rows),
            "every_bar_numbers_count": sum(1 for r in dist_rows if r["features"]["distractors"]["every_bar_numbers"]),
            "plate_footnotes_count": sum(1 for r in dist_rows if r["features"]["distractors"]["plate_footnote_added"]),
            "extra_stanza_blocks_count": sum(1 for r in dist_rows if r["features"]["distractors"]["extra_stanza_block_added"]),
        },
        "max_music_ids": max((r["validation"]["n_music_ids"] for r in rows), default=0),
        "max_text_bytes": max((r["validation"]["n_text_bytes"] for r in rows), default=0),
        "manifest_path": str(manifest_path),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Gap-T10 Jazz/Slash/Shape-Note/Distractor pack")
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--n-jazz", type=int, default=200)
    ap.add_argument("--n-shape", type=int, default=200)
    ap.add_argument("--n-distractors", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    summary = build_pack(
        out_dir=args.out_dir,
        n_jazz=args.n_jazz,
        n_shape=args.n_shape,
        n_distractors=args.n_distractors,
        base_seed=args.seed,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

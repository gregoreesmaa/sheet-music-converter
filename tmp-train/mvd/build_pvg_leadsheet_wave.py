#!/usr/bin/env python3
"""Iter25+ Zero-Blind-Spot Commercial-Clean MusicXML Data-Wave Generator (VARIANCE.md v4).

CPU-only deterministic MusicXML enhancers/builders addressing VarAudit-02, 03, 04, 05, 07:
  A. `inject_chord_boxes_and_nav`: injects valid MusicXML `<frame>` guitar chord-box
     diagrams onto positive `<harmony>` scores (fixing the `<frame>` neg-control shortcut)
     plus optional `D.S. al Coda` / `<segno/>` / `<coda/>` navigation directions.
  B. `extract_stand_part_with_multirest_and_cue`: extracts a 1-staff instrumental stand
     part, collapses consecutive whole-measure rests (`>= 2` bars, NEVER degenerate `1`)
     into `<multiple-rest>N</multiple-rest>`, optionally injects 1-2 bar small-size
     `<cue/>` entrance notes from another active part, and adds `<rehearsal>` / `V.S.` /
     `tacet` directions.
  C. `synthesize_dual_std_tab`: synthesizes a paired Standard + TAB 2-staff score for
     `guitar_6`, `bass_4`, `bass_5`, or `ukulele_4` with optimal `<string>` + `<fret>` on
     every non-rest note (`>= 95%` non-empty `fret-*` GT), plus `<hammer-on>`/`<pull-off>`
     (`hopo`) and `<bend>`.
  D. `apply_cutaway_and_percussion_enhancements`:
     - `mode="cutaway"`: enables MuseScore/MusicXML `hideEmptyStaves=1` metadata & system
       layout on multi-staff choral/orchestral scores for genuine `min_st < max_st` pages.
     - `mode="percussion_1line"`: builds a 1-line snare/marching percussion part
       (`<staff-lines>1</staff-lines>`, `<clef><sign>percussion</sign><line>2</line></clef>`)
       with `<measure-repeat>` `%` and `R`/`L` sticking `<direction>`s.

Strictly commercial-clean (`cc-zero` / `PDM-1.0` / `CC-BY-4.0` ONLY; excludes `openewld`,
Gallica, `CC-BY-NC`, banned 20c poets, and all eval / Vault-60 overlaps).

Usage:
    .\\.venv\\Scripts\\python.exe -u tmp-train/mvd/build_pvg_leadsheet_wave.py --dry-run
    .\\.venv\\Scripts\\python.exe -u tmp-train/mvd/build_pvg_leadsheet_wave.py --input-dir D:\\tmp\\xml_in --out-dir D:\\tmp\\pvg_wave_v1 --mode pvg
"""

from __future__ import annotations

import os

# Hard-disable CUDA/GPU before any library can inspect devices (CPU-only builder)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import collections
import copy
import csv
import hashlib
import io
import json
import pathlib
import random
import re
import tarfile
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]

DEFAULT_PDMX_CSV = pathlib.Path(r"D:\tmp\rism-20k-gold-v25\PDMX.csv")
DEFAULT_PDMX_MXL_TAR = pathlib.Path(r"D:\tmp\corpus10x\pdmx\mxl.tar.gz")
DEFAULT_OUT_DIR = pathlib.Path(r"D:\tmp\pvg_leadsheet_wave_v1")

VAULT60_BLOCKLIST_PATH = SCRIPT_DIR / "vault60_blocklist.json"
SUITE31_HW_MANIFEST_PATH = REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"
SUITE31_MANIFEST_PATH = REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_manifest.json"
GATE20_EXCLUSION_PATH = REPO_ROOT / "data-gen" / "score-corpus" / "gate20" / "exclusion.json"
NORTHSTAR_MANIFEST_PATH = pathlib.Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json")

# Strict commercial-clean license allowlist
ALLOWED_PDMX_LICENSES: Set[str] = {
    "cc-zero",
    "cc0",
    "cc0-1.0",
    "pdm",
    "pdm-1.0",
    "public-domain",
    "cc-by-4.0",
}

QUARANTINE_SUBSTRINGS: Tuple[str, ...] = (
    "openewld",
    "gallica",
    "bnf.fr",
    "cvc-muscima",
    "debussy",
    "doremi",
    "mozart-k458",
    "cc-by-nc",
    "non-commercial",
)

# Copyright-risk 20c poets (EU life+70) excluded from commercial-clean vocal/PVG waves
BANNED_POET_PAT = re.compile(
    r"\b(aud[e]n|cummings|dylan\s+thomas|t\.?\s*s\.?\s*eliot|robert\s+frost|"
    r"federico\s+garcia\s+lorca|lorca|langston\s+hughes|edna\s+st\.?\s*vincent\s+millay|"
    r"ezra\s+pound|carl\s+sandburg|wallace\s+stevens|w\.?\s*b\.?\s*yeats|rainer\s+maria\s+rilke|"
    r"stefan\s+george|hugo\s+von\s+hofmannsthal|a\.?\s*e\.?\s*housman|thomas\s+hardy|"
    r"rudyard\s+kipling|rabindranath\s+tagore|james\s+joyce|paul\s+el[u]ard|jacques\s+prevert|"
    r"guillaume\s+apollinaire|bertolt\s+brecht|boris\s+pasternak|anna\s+akhmatova)\b",
    re.I,
)

# ---------------------------------------------------------------------------
# XML & Music Helpers
# ---------------------------------------------------------------------------

STEP_TO_SEMITONE: Dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

SEMITONE_TO_STEP_ALTER: List[Tuple[str, int]] = [
    ("C", 0),
    ("C", 1),
    ("D", 0),
    ("E", -1),
    ("E", 0),
    ("F", 0),
    ("F", 1),
    ("G", 0),
    ("A", -1),
    ("A", 0),
    ("B", -1),
    ("B", 0),
]


def _norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _tag_local(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _ns_prefix(tag: str) -> str:
    return (tag.split("}", 1)[0] + "}") if tag.startswith("{") else ""


def _parse_bool(val: Any) -> bool:
    return str(val or "").strip().lower() in {"1", "true", "yes"}


def _parse_int(val: Any, default: int = 0) -> int:
    try:
        return int(float(str(val or "").strip()))
    except Exception:
        return default


def _rehearsal_label(idx: int) -> str:
    out: List[str] = []
    n = idx
    while True:
        out.append(chr(ord("A") + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(reversed(out))


def _ensure_attributes_elem(measure: ET.Element, ns: str) -> ET.Element:
    for ch in measure:
        if _tag_local(ch.tag) == "attributes":
            return ch
    attr = ET.Element(f"{ns}attributes")
    insert_idx = 0
    for idx, ch in enumerate(measure):
        if _tag_local(ch.tag) == "print":
            insert_idx = idx + 1
        else:
            break
    measure.insert(insert_idx, attr)
    return attr


def _append_measure_style(measure: ET.Element, ns: str, child_elem: ET.Element) -> None:
    attr = _ensure_attributes_elem(measure, ns)
    ms = ET.SubElement(attr, f"{ns}measure-style")
    ms.append(child_elem)


def _insert_after_header(measure: ET.Element, elem: ET.Element) -> None:
    ins_pos = 0
    for idx, ch in enumerate(measure):
        if _tag_local(ch.tag) in {"print", "attributes"}:
            ins_pos = idx + 1
        else:
            break
    measure.insert(ins_pos, elem)


def _pitch_to_midi(pitch_elem: ET.Element) -> Optional[int]:
    step = ""
    alter = 0
    octave: Optional[int] = None
    for ch in pitch_elem:
        loc = _tag_local(ch.tag)
        if loc == "step" and ch.text:
            step = ch.text.strip().upper()
        elif loc == "alter" and ch.text:
            try:
                alter = int(round(float(ch.text.strip())))
            except ValueError:
                alter = 0
        elif loc == "octave" and ch.text:
            try:
                octave = int(ch.text.strip())
            except ValueError:
                octave = None
    if step not in STEP_TO_SEMITONE or octave is None:
        return None
    return (octave + 1) * 12 + STEP_TO_SEMITONE[step] + alter


def _note_is_rest(note: ET.Element) -> bool:
    return any(_tag_local(ch.tag) == "rest" for ch in note)


def _note_is_chord(note: ET.Element) -> bool:
    return any(_tag_local(ch.tag) == "chord" for ch in note)


def _note_duration(note: ET.Element) -> int:
    for ch in note:
        if _tag_local(ch.tag) == "duration" and ch.text:
            try:
                return max(0, int(ch.text.strip()))
            except ValueError:
                return 0
    return 0


def _note_staff(note: ET.Element) -> int:
    for ch in note:
        if _tag_local(ch.tag) == "staff" and ch.text and ch.text.strip().isdigit():
            return int(ch.text.strip())
    return 1


def _measure_is_whole_rest(measure: ET.Element) -> bool:
    notes = [ch for ch in measure if _tag_local(ch.tag) == "note"]
    if not notes:
        return False
    return all(_note_is_rest(n) for n in notes)


def _measure_rhythmic_signature(measure: ET.Element) -> Tuple[str, ...]:
    sig: List[str] = []
    for ch in measure:
        if _tag_local(ch.tag) == "note":
            is_rest = _note_is_rest(ch)
            is_chord = _note_is_chord(ch)
            dur = _note_duration(ch)
            ntype = ""
            for sub in ch:
                if _tag_local(sub.tag) == "type" and sub.text:
                    ntype = sub.text.strip()
            sig.append(f"{int(is_rest)}:{int(is_chord)}:{dur}:{ntype}")
    return tuple(sig)


# ---------------------------------------------------------------------------
# Commercial-Clean Filtering & Exclusions
# ---------------------------------------------------------------------------

def load_exclusion_sets(
    vault60_path: pathlib.Path = VAULT60_BLOCKLIST_PATH,
    extra_manifests: Sequence[pathlib.Path] = (
        SUITE31_HW_MANIFEST_PATH,
        SUITE31_MANIFEST_PATH,
        GATE20_EXCLUSION_PATH,
        NORTHSTAR_MANIFEST_PATH,
    ),
) -> Dict[str, Set[str]]:
    blocked_ids: Set[str] = set()
    blocked_titles: Set[str] = set()
    blocked_shas: Set[str] = set()

    if vault60_path.is_file():
        data = json.loads(vault60_path.read_text(encoding="utf-8"))
        for key in ("page_ids", "work_ids", "manuscript_ids", "image_stems"):
            for v in data.get(key, []):
                if v:
                    blocked_ids.add(str(v).strip().lower())
        for v in data.get("composer_titles", []):
            nt = _norm_text(str(v))
            if nt:
                blocked_titles.add(nt)
        for key in ("image_sha256s", "source_sha256s"):
            for v in data.get(key, []):
                if v:
                    blocked_shas.add(str(v).strip().lower())

    for mp in extra_manifests:
        if not mp.is_file():
            continue
        try:
            obj = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        items = obj if isinstance(obj, list) else (obj.get("pieces") or obj.get("items") or obj.get("pages") or [])
        if isinstance(obj, dict):
            for k in ("excluded_stems", "excluded_ids", "blocked_ids"):
                for v in obj.get(k, []) or []:
                    blocked_ids.add(str(v).strip().lower())
        for it in items:
            if not isinstance(it, dict):
                continue
            for k in ("id", "piece_id", "work_id", "stem", "page_id"):
                if it.get(k):
                    blocked_ids.add(str(it[k]).strip().lower())
            title = str(it.get("title") or it.get("name") or "")
            comp = str(it.get("composer") or "")
            nt = _norm_text(f"{comp} {title}")
            if len(nt) >= 6:
                blocked_titles.add(nt)

    return {"ids": blocked_ids, "titles": blocked_titles, "shas": blocked_shas}


def is_row_commercial_clean(row: Dict[str, str], exclusions: Dict[str, Set[str]]) -> bool:
    """Return True iff row is strictly commercial-clean and not in eval/Vault-60 blocklists."""
    lic = (row.get("license") or "").strip().lower()
    if lic not in ALLOWED_PDMX_LICENSES:
        return False
    if _parse_bool(row.get("is_draft")):
        return False
    # For PDMX rows, require is_original=True when column is present to avoid copyrighted covers
    if "is_original" in row and not _parse_bool(row.get("is_original")):
        return False

    haystack = " ".join(
        str(row.get(k) or "")
        for k in ("path", "title", "song_name", "composer_name", "artist_name", "lyricist", "tags", "genres", "license")
    )
    hay_low = haystack.lower()
    for q in QUARANTINE_SUBSTRINGS:
        if q in hay_low:
            return False
    if BANNED_POET_PAT.search(haystack):
        return False

    cid = pathlib.Path(row.get("path") or "").stem.lower()
    if cid and cid in exclusions["ids"]:
        return False
    title = _norm_text(row.get("title") or row.get("song_name") or "")
    comp = _norm_text(row.get("composer_name") or row.get("artist_name") or "")
    combined = _norm_text(f"{comp} {title}")
    if title and title in exclusions["titles"]:
        return False
    if combined and combined in exclusions["titles"]:
        return False
    return True


# ---------------------------------------------------------------------------
# A. Guitar Chord-Box `<frame>` & Navigation Enhancer (fixes VarAudit-02)
# ---------------------------------------------------------------------------

# Voicings ordered (string 6 low E, string 5 A, string 4 D, string 3 G, string 2 B, string 1 high E)
# None = muted (X), 0 = open (O), int > 0 = fret number
GUITAR_CHORD_VOICINGS: Dict[Tuple[str, int, str], Tuple[Optional[int], ...]] = {
    ("C", 0, "major"): (None, 3, 2, 0, 1, 0),
    ("G", 0, "major"): (3, 2, 0, 0, 0, 3),
    ("D", 0, "major"): (None, None, 0, 2, 3, 2),
    ("A", 0, "major"): (None, 0, 2, 2, 2, 0),
    ("E", 0, "major"): (0, 2, 2, 1, 0, 0),
    ("F", 0, "major"): (1, 3, 3, 2, 1, 1),
    ("B", 0, "major"): (None, 2, 4, 4, 4, 2),
    ("B", -1, "major"): (None, 1, 3, 3, 3, 1),
    ("E", -1, "major"): (None, None, 1, 3, 4, 3),
    ("A", -1, "major"): (4, 6, 6, 5, 4, 4),
    ("A", 0, "minor"): (None, 0, 2, 2, 1, 0),
    ("E", 0, "minor"): (0, 2, 2, 0, 0, 0),
    ("D", 0, "minor"): (None, None, 0, 2, 3, 1),
    ("B", 0, "minor"): (None, 2, 4, 4, 3, 2),
    ("C", 0, "minor"): (None, 3, 5, 5, 4, 3),
    ("F", 0, "minor"): (1, 3, 3, 1, 1, 1),
    ("G", 0, "minor"): (3, 5, 5, 3, 3, 3),
    ("F", 1, "minor"): (2, 4, 4, 2, 2, 2),
    ("C", 1, "minor"): (None, 4, 6, 6, 5, 4),
    ("G", 0, "dominant"): (3, 2, 0, 0, 0, 1),
    ("C", 0, "dominant"): (None, 3, 2, 3, 1, 0),
    ("D", 0, "dominant"): (None, None, 0, 2, 1, 2),
    ("E", 0, "dominant"): (0, 2, 0, 1, 0, 0),
    ("A", 0, "dominant"): (None, 0, 2, 0, 2, 0),
    ("B", 0, "dominant"): (None, 2, 1, 2, 0, 2),
    ("F", 0, "dominant"): (1, 3, 1, 2, 1, 1),
    ("F", 0, "major-seventh"): (None, None, 3, 2, 1, 0),
    ("C", 0, "major-seventh"): (None, 3, 2, 0, 0, 0),
    ("G", 0, "major-seventh"): (3, 2, 0, 0, 0, 2),
    ("D", 0, "major-seventh"): (None, None, 0, 2, 2, 2),
    ("A", 0, "major-seventh"): (None, 0, 2, 1, 2, 0),
    ("A", 0, "minor-seventh"): (None, 0, 2, 0, 1, 0),
    ("D", 0, "minor-seventh"): (None, None, 0, 2, 1, 1),
    ("E", 0, "minor-seventh"): (0, 2, 0, 0, 0, 0),
    ("G", 0, "minor-seventh"): (3, 5, 3, 3, 3, 3),
    ("C", 0, "minor-seventh"): (None, 3, 5, 3, 4, 3),
    ("D", 0, "suspended-fourth"): (None, None, 0, 2, 3, 3),
    ("A", 0, "suspended-fourth"): (None, 0, 2, 2, 3, 0),
    ("E", 0, "suspended-fourth"): (0, 2, 2, 2, 0, 0),
}

_KIND_CANON: Dict[str, str] = {
    "": "major",
    "major": "major",
    "maj": "major",
    "minor": "minor",
    "min": "minor",
    "m": "minor",
    "dominant": "dominant",
    "dominant-seventh": "dominant",
    "dominant-ninth": "dominant",
    "7": "dominant",
    "major-seventh": "major-seventh",
    "maj7": "major-seventh",
    "major-ninth": "major-seventh",
    "minor-seventh": "minor-seventh",
    "min7": "minor-seventh",
    "m7": "minor-seventh",
    "suspended-fourth": "suspended-fourth",
    "sus4": "suspended-fourth",
}


def _lookup_guitar_voicing(step: str, alter: int, kind: str) -> Tuple[Optional[int], ...]:
    """Return a 6-string voicing tuple (str6..str1) for any chord root + kind."""
    canon_kind = _KIND_CANON.get((kind or "").strip().lower(), "major")
    key = (step.upper(), alter, canon_kind)
    if key in GUITAR_CHORD_VOICINGS:
        return GUITAR_CHORD_VOICINGS[key]

    # Deterministic E-shape barre fallback transposed to the root semitone
    pc = (STEP_TO_SEMITONE.get(step.upper(), 0) + alter) % 12
    # Low E string is pitch class 4
    barre = (pc - 4) % 12
    if barre == 0:
        barre = 12
    if canon_kind == "minor":
        base = (0, 2, 2, 0, 0, 0)
    elif canon_kind == "dominant":
        base = (0, 2, 0, 1, 0, 0)
    elif canon_kind == "minor-seventh":
        base = (0, 2, 0, 0, 0, 0)
    elif canon_kind == "major-seventh":
        base = (0, 2, 1, 1, 0, 0)
    else:
        base = (0, 2, 2, 1, 0, 0)
    return tuple(barre + offset for offset in base)


def _build_frame_element(voicing: Tuple[Optional[int], ...], ns: str) -> ET.Element:
    """Build a valid MusicXML 3.1 `<frame>` element from a 6-string voicing (str6..str1)."""
    frame = ET.Element(f"{ns}frame")
    fs = ET.SubElement(frame, f"{ns}frame-strings")
    fs.text = "6"
    fretted = [f for f in voicing if f is not None and f > 0]
    min_fret = min(fretted) if fretted else 1
    max_fret = max(fretted) if fretted else 1
    span = max(4, max_fret - min_fret + 1) if max_fret > 4 else 4
    ff = ET.SubElement(frame, f"{ns}frame-frets")
    ff.text = str(span)
    if max_fret > 4 and min_fret > 1:
        first_f = ET.SubElement(frame, f"{ns}first-fret")
        first_f.text = str(min_fret)

    # MusicXML string numbers: 6 = low E (index 0), ..., 1 = high E (index 5)
    for idx, fret in enumerate(voicing):
        if fret is None:
            continue
        string_num = 6 - idx
        fn = ET.SubElement(frame, f"{ns}frame-note")
        st = ET.SubElement(fn, f"{ns}string")
        st.text = str(string_num)
        fr = ET.SubElement(fn, f"{ns}fret")
        fr.text = str(fret)
    return frame


def inject_chord_boxes_and_nav(
    xml_bytes: bytes,
    seed: int = 0,
    add_nav_prob: float = 0.35,
) -> Tuple[bytes, Dict[str, Any]]:
    """Deterministically inject MusicXML `<frame>` guitar chord-box diagrams onto `<harmony>`
    elements and optionally add `D.S. al Coda` / `<segno/>` / `<coda/>` navigation directions.

    Returns `(out_xml_bytes, metadata)` with `has_chord_diagrams: bool`.
    """
    rng = random.Random(seed)
    root = ET.fromstring(xml_bytes)
    ns = _ns_prefix(root.tag)
    if ns:
        ET.register_namespace("", ns[1:-1])

    harmonies_total = 0
    frames_existing = 0
    frames_added = 0

    for harm in root.iter():
        if _tag_local(harm.tag) != "harmony":
            continue
        harmonies_total += 1
        if any(_tag_local(ch.tag) == "frame" for ch in harm):
            frames_existing += 1
            continue

        root_step = ""
        root_alter = 0
        kind_text = ""
        for ch in harm:
            loc = _tag_local(ch.tag)
            if loc == "root":
                for rch in ch:
                    rloc = _tag_local(rch.tag)
                    if rloc == "root-step" and rch.text:
                        root_step = rch.text.strip().upper()
                    elif rloc == "root-alter" and rch.text:
                        try:
                            root_alter = int(round(float(rch.text.strip())))
                        except ValueError:
                            root_alter = 0
            elif loc == "kind":
                kind_text = (ch.text or ch.attrib.get("text") or "").strip()

        if root_step not in STEP_TO_SEMITONE:
            continue
        voicing = _lookup_guitar_voicing(root_step, root_alter, kind_text)
        harm.append(_build_frame_element(voicing, ns))
        frames_added += 1

    # Optionally add D.S. al Coda / <segno/> / <coda/> navigation directions on the top part
    nav_added = False
    parts = [ch for ch in root if _tag_local(ch.tag) == "part"]
    has_existing_nav = any(_tag_local(el.tag) in {"segno", "coda"} for el in root.iter())
    if parts and not has_existing_nav:
        measures = [ch for ch in parts[0] if _tag_local(ch.tag) == "measure"]
        if len(measures) >= 4 and rng.random() < add_nav_prob:
            segno_idx = min(1, len(measures) - 3)
            coda_idx = max(segno_idx + 1, len(measures) - 2)
            ds_idx = len(measures) - 1

            d_segno = ET.Element(f"{ns}direction", {"placement": "above"})
            dt_s = ET.SubElement(d_segno, f"{ns}direction-type")
            ET.SubElement(dt_s, f"{ns}segno")
            _insert_after_header(measures[segno_idx], d_segno)

            d_coda = ET.Element(f"{ns}direction", {"placement": "above"})
            dt_c = ET.SubElement(d_coda, f"{ns}direction-type")
            ET.SubElement(dt_c, f"{ns}coda")
            _insert_after_header(measures[coda_idx], d_coda)

            d_ds = ET.Element(f"{ns}direction", {"placement": "above"})
            dt_d = ET.SubElement(d_ds, f"{ns}direction-type")
            w_ds = ET.SubElement(dt_d, f"{ns}words", {"font-style": "italic"})
            w_ds.text = "D.S. al Coda"
            _insert_after_header(measures[ds_idx], d_ds)
            nav_added = True

    out_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return out_bytes, {
        "harmonies_total": harmonies_total,
        "frames_existing": frames_existing,
        "frames_added": frames_added,
        "has_chord_diagrams": (frames_existing + frames_added) > 0,
        "nav_added": nav_added,
    }


# ---------------------------------------------------------------------------
# B. 1-Staff Stand Part Extractor with Multirest & Cue (fixes VarAudit-07)
# ---------------------------------------------------------------------------

def _get_part_names(root: ET.Element) -> Dict[str, str]:
    names: Dict[str, str] = {}
    for sp in root.iter():
        if _tag_local(sp.tag) != "score-part":
            continue
        pid = sp.attrib.get("id", "")
        if not pid:
            continue
        pname = pid
        for ch in sp:
            if _tag_local(ch.tag) == "part-name" and ch.text and ch.text.strip():
                pname = ch.text.strip()
                break
        names[pid] = pname
    return names


def _part_staff_count(part: ET.Element) -> int:
    for el in part.iter():
        if _tag_local(el.tag) == "staves" and el.text and el.text.strip().isdigit():
            return int(el.text.strip())
    return 1


def _strip_to_single_staff(part: ET.Element) -> None:
    """Ensure a `<part>` contains only staff 1 and no `<staves>2+</staves>`."""
    for m in part:
        if _tag_local(m.tag) != "measure":
            continue
        to_remove: List[ET.Element] = []
        for ch in list(m):
            loc = _tag_local(ch.tag)
            if loc == "attributes":
                for ach in list(ch):
                    aloc = _tag_local(ach.tag)
                    if aloc == "staves":
                        ach.text = "1"
                    elif aloc == "clef" and ach.attrib.get("number") not in (None, "1"):
                        ch.remove(ach)
            elif loc == "note":
                if _note_staff(ch) > 1:
                    to_remove.append(ch)
                else:
                    for sub in list(ch):
                        if _tag_local(sub.tag) == "staff":
                            sub.text = "1"
        for el in to_remove:
            m.remove(el)


def _strip_degenerate_multirests(part: ET.Element) -> None:
    """Remove any degenerate `<multiple-rest>1</multiple-rest>` elements."""
    for attr in part.iter():
        if _tag_local(attr.tag) != "attributes":
            continue
        for ms in list(attr):
            if _tag_local(ms.tag) != "measure-style":
                continue
            for mr in list(ms):
                if _tag_local(mr.tag) == "multiple-rest":
                    val = _parse_int(mr.text, 0)
                    if val < 2:
                        ms.remove(mr)
            if len(ms) == 0:
                attr.remove(ms)


def extract_stand_part_with_multirest_and_cue(
    xml_bytes: bytes,
    part_id: Optional[str] = None,
    seed: int = 0,
    add_cue_prob: float = 0.75,
    add_direction_prob: float = 0.75,
) -> Tuple[bytes, Dict[str, Any]]:
    """Extract a single 1-staff instrumental stand part from a multi-part score:
    - Collapses consecutive whole-measure rests (`>= 2` bars, NEVER degenerate `1`) into
      `<attributes><measure-style><multiple-rest>N</multiple-rest></measure-style></attributes>`.
    - Optionally injects 1-2 bar small-size `<cue/>` entrance notes from another active part
      immediately before a non-rest entry.
    - Optionally adds `<rehearsal>`, `V.S.`, or `tacet` `<direction>` text.
    """
    rng = random.Random(seed)
    src_root = ET.fromstring(xml_bytes)
    ns = _ns_prefix(src_root.tag)
    if ns:
        ET.register_namespace("", ns[1:-1])

    all_parts = [ch for ch in src_root if _tag_local(ch.tag) == "part"]
    if not all_parts:
        raise ValueError("MusicXML contains no <part> elements")

    part_names = _get_part_names(src_root)
    target_part: Optional[ET.Element] = None
    if part_id is not None:
        for p in all_parts:
            if p.attrib.get("id") == part_id:
                target_part = p
                break
        if target_part is None:
            raise ValueError(f"part_id={part_id!r} not found in score")
    else:
        single_staff_parts = [p for p in all_parts if _part_staff_count(p) == 1]
        pool = single_staff_parts if single_staff_parts else all_parts
        target_part = pool[rng.randrange(len(pool))]

    chosen_pid = target_part.attrib.get("id", "P1")
    donor_parts = [p for p in all_parts if p.attrib.get("id") != chosen_pid]
    donor_measures_by_pid: Dict[str, List[ET.Element]] = {
        p.attrib.get("id", f"D{i}"): [ch for ch in p if _tag_local(ch.tag) == "measure"]
        for i, p in enumerate(donor_parts)
    }

    # Build clean single-part root
    new_root = ET.Element(src_root.tag, dict(src_root.attrib))
    for ch in src_root:
        loc = _tag_local(ch.tag)
        if loc in {"work", "movement-number", "movement-title", "identification", "defaults", "credit"}:
            new_root.append(copy.deepcopy(ch))
        elif loc == "part-list":
            new_pl = ET.Element(ch.tag, dict(ch.attrib))
            for sp in ch:
                if _tag_local(sp.tag) == "score-part" and sp.attrib.get("id") == chosen_pid:
                    new_pl.append(copy.deepcopy(sp))
            new_root.append(new_pl)

    out_part = copy.deepcopy(target_part)
    _strip_to_single_staff(out_part)
    _strip_degenerate_multirests(out_part)
    new_root.append(out_part)

    measures = [ch for ch in out_part if _tag_local(ch.tag) == "measure"]
    rest_flags = [_measure_is_whole_rest(m) for m in measures]

    # Identify consecutive whole-measure rest runs
    runs: List[Tuple[int, int]] = []  # (start_idx, length)
    i = 0
    while i < len(measures):
        if rest_flags[i]:
            j = i
            while j < len(measures) and rest_flags[j]:
                j += 1
            runs.append((i, j - i))
            i = j
        else:
            i += 1

    multirest_runs: List[int] = []
    cue_measures_added = 0

    for start_idx, run_len in runs:
        end_idx = start_idx + run_len  # exclusive
        has_entry_after = end_idx < len(measures) and not rest_flags[end_idx]

        # Optionally inject 1-2 cue bars at the end of a rest run right before an entry
        cue_len = 0
        if has_entry_after and donor_measures_by_pid and run_len >= 3 and rng.random() < add_cue_prob:
            # Ensure remaining multirest length is either 0 or >= 2 (NEVER 1!)
            max_cue = min(2, run_len - 2) if run_len >= 4 else 1
            if run_len - max_cue == 1:
                max_cue = 0
            if max_cue >= 1:
                # Find a donor part that has pitched notes in [end_idx - max_cue, end_idx)
                cue_start = end_idx - max_cue
                chosen_donor_pid: Optional[str] = None
                for dpid, dmeas in donor_measures_by_pid.items():
                    if len(dmeas) >= end_idx:
                        if all(not _measure_is_whole_rest(dmeas[k]) for k in range(cue_start, end_idx)):
                            chosen_donor_pid = dpid
                            break
                if chosen_donor_pid is not None:
                    dmeas = donor_measures_by_pid[chosen_donor_pid]
                    donor_label = part_names.get(chosen_donor_pid, "Cue")
                    for k in range(cue_start, end_idx):
                        target_m = measures[k]
                        # Remove existing rest notes
                        for ch in list(target_m):
                            if _tag_local(ch.tag) == "note":
                                target_m.remove(ch)
                        # Add cue instrument label on first cue bar
                        if k == cue_start:
                            cdir = ET.Element(f"{ns}direction", {"placement": "above"})
                            cdt = ET.SubElement(cdir, f"{ns}direction-type")
                            cw = ET.SubElement(cdt, f"{ns}words", {"font-style": "italic", "font-size": "8"})
                            cw.text = donor_label
                            _insert_after_header(target_m, cdir)
                        # Copy staff-1 notes from donor with <cue/> and size="cue"
                        for dch in dmeas[k]:
                            if _tag_local(dch.tag) == "note" and _note_staff(dch) == 1:
                                cn = copy.deepcopy(dch)
                                cn.attrib["size"] = "cue"
                                if not any(_tag_local(s.tag) == "cue" for s in cn):
                                    cn.insert(0, ET.Element(f"{ns}cue"))
                                for s in list(cn):
                                    if _tag_local(s.tag) == "staff":
                                        s.text = "1"
                                target_m.append(cn)
                        cue_measures_added += 1
                    cue_len = max_cue

        rem_rest_len = run_len - cue_len
        # Strictly >= 2 bars for <multiple-rest> (NEVER degenerate 1!)
        if rem_rest_len >= 2:
            mr = ET.Element(f"{ns}multiple-rest")
            mr.text = str(rem_rest_len)
            _append_measure_style(measures[start_idx], ns, mr)
            multirest_runs.append(rem_rest_len)

    # Optionally add <rehearsal>, V.S., or tacet directions
    rehearsal_added = 0
    directions_added: List[str] = []
    has_existing_reh = any(_tag_local(el.tag) == "rehearsal" for el in out_part.iter())
    if not has_existing_reh and len(measures) >= 4:
        for r_idx, m_i in enumerate(range(0, len(measures), 8)):
            d = ET.Element(f"{ns}direction", {"placement": "above"})
            dt = ET.SubElement(d, f"{ns}direction-type")
            reh = ET.SubElement(dt, f"{ns}rehearsal", {"enclosure": "rectangle"})
            reh.text = _rehearsal_label(r_idx)
            _insert_after_header(measures[m_i], d)
            rehearsal_added += 1

    if measures and rng.random() < add_direction_prob:
        label = rng.choice(["V.S.", "tacet"])
        target_m = measures[-1] if label == "V.S." else measures[0]
        d = ET.Element(f"{ns}direction", {"placement": "below" if label == "V.S." else "above"})
        dt = ET.SubElement(d, f"{ns}direction-type")
        w = ET.SubElement(dt, f"{ns}words", {"font-style": "italic"})
        w.text = label
        _insert_after_header(target_m, d)
        directions_added.append(label)

    out_bytes = ET.tostring(new_root, encoding="utf-8", xml_declaration=True)
    return out_bytes, {
        "part_id": chosen_pid,
        "part_name": part_names.get(chosen_pid, chosen_pid),
        "multirest_runs": multirest_runs,
        "cue_measures_added": cue_measures_added,
        "rehearsal_added": rehearsal_added,
        "directions_added": directions_added,
    }


# ---------------------------------------------------------------------------
# C. Dual Standard + TAB Synthesizer with Optimal Fret/String + HOPO/Bend (VarAudit-03)
# ---------------------------------------------------------------------------

TAB_INSTRUMENT_CONFIGS: Dict[str, Dict[str, Any]] = {
    "guitar_6": {
        "staff_lines": 6,
        # String 1 (high) .. String 6 (low): E4, B3, G3, D3, A2, E2
        "open_midi": [64, 59, 55, 50, 45, 40],
        "tuning_labels": [("E", 4), ("B", 3), ("G", 3), ("D", 3), ("A", 2), ("E", 2)],
        "max_fret": 20,
        "std_clef": ("G", "2"),
    },
    "bass_4": {
        "staff_lines": 4,
        # String 1 .. String 4: G2, D2, A1, E1
        "open_midi": [43, 38, 33, 28],
        "tuning_labels": [("G", 2), ("D", 2), ("A", 1), ("E", 1)],
        "max_fret": 20,
        "std_clef": ("F", "4"),
    },
    "bass_5": {
        "staff_lines": 5,
        # String 1 .. String 5: G2, D2, A1, E1, B0
        "open_midi": [43, 38, 33, 28, 23],
        "tuning_labels": [("G", 2), ("D", 2), ("A", 1), ("E", 1), ("B", 0)],
        "max_fret": 20,
        "std_clef": ("F", "4"),
    },
    "ukulele_4": {
        "staff_lines": 4,
        # String 1 .. String 4 (re-entrant G4-C4-E4-A4): A4, E4, C4, G4
        "open_midi": [69, 64, 60, 67],
        "tuning_labels": [("A", 4), ("E", 4), ("C", 4), ("G", 4)],
        "max_fret": 15,
        "std_clef": ("G", "2"),
    },
}


def _choose_optimal_string_fret(
    midi: int,
    open_midi: Sequence[int],
    max_fret: int,
    prev_fret: int = 3,
    used_strings: Optional[Set[int]] = None,
) -> Tuple[int, int]:
    """Deterministically choose optimal 1-based `(string_num, fret)` for `midi`."""
    low_bound = min(open_midi)
    high_bound = max(open_midi) + max_fret
    adj = midi
    while adj < low_bound:
        adj += 12
    while adj > high_bound:
        adj -= 12

    candidates: List[Tuple[float, int, int]] = []
    for idx, om in enumerate(open_midi):
        s_num = idx + 1
        fret = adj - om
        if 0 <= fret <= max_fret:
            penalty = abs(fret - prev_fret) + 0.15 * fret
            if used_strings and s_num in used_strings:
                penalty += 100.0
            candidates.append((penalty, fret, s_num))

    if not candidates:
        # Clamp to closest playable string/fret
        best_s = 1
        best_f = 0
        best_err = 999
        for idx, om in enumerate(open_midi):
            f = max(0, min(max_fret, adj - om))
            err = abs((om + f) - adj)
            if err < best_err:
                best_err = err
                best_s = idx + 1
                best_f = f
        return best_s, best_f

    candidates.sort()
    _, chosen_fret, chosen_str = candidates[0]
    return chosen_str, chosen_fret


def _ensure_notations_technical(note: ET.Element, ns: str) -> ET.Element:
    notations: Optional[ET.Element] = None
    for ch in note:
        if _tag_local(ch.tag) == "notations":
            notations = ch
            break
    if notations is None:
        notations = ET.SubElement(note, f"{ns}notations")
    for ch in notations:
        if _tag_local(ch.tag) == "technical":
            return ch
    return ET.SubElement(notations, f"{ns}technical")


def synthesize_dual_std_tab(
    xml_bytes: bytes,
    instrument: str = "guitar_6",
    seed: int = 0,
    hopo_prob: float = 0.5,
    bend_prob: float = 0.25,
) -> Tuple[bytes, Dict[str, Any]]:
    """Synthesize a paired Standard + TAB 2-staff MusicXML score for `guitar_6`, `bass_4`,
    `bass_5`, or `ukulele_4` with optimal `<string>` + `<fret>` on every non-rest note
    (`>= 95%` non-empty `fret-*` GT), plus `<hammer-on>`/`<pull-off>` (`hopo`) and `<bend>`.
    """
    if instrument not in TAB_INSTRUMENT_CONFIGS:
        raise ValueError(f"Unsupported TAB instrument: {instrument!r} (expected one of {sorted(TAB_INSTRUMENT_CONFIGS)})")

    cfg = TAB_INSTRUMENT_CONFIGS[instrument]
    open_midi: List[int] = cfg["open_midi"]
    tuning_labels: List[Tuple[str, int]] = cfg["tuning_labels"]
    staff_lines: int = cfg["staff_lines"]
    max_fret: int = cfg["max_fret"]
    std_sign, std_line = cfg["std_clef"]

    rng = random.Random(seed)
    root = ET.fromstring(xml_bytes)
    ns = _ns_prefix(root.tag)
    if ns:
        ET.register_namespace("", ns[1:-1])

    parts = [ch for ch in root if _tag_local(ch.tag) == "part"]
    if not parts:
        raise ValueError("MusicXML contains no <part> elements")

    part = parts[0]
    _strip_to_single_staff(part)
    measures = [ch for ch in part if _tag_local(ch.tag) == "measure"]

    # Configure measure 1 attributes for 2 staves (staff 1 = standard, staff 2 = TAB)
    if measures:
        attr = _ensure_attributes_elem(measures[0], ns)
        # Set <staves>2</staves>
        staves_el = None
        for ch in attr:
            if _tag_local(ch.tag) == "staves":
                staves_el = ch
                break
        if staves_el is None:
            staves_el = ET.SubElement(attr, f"{ns}staves")
        staves_el.text = "2"

        # Ensure clef 1 exists and has number="1"
        clef1 = None
        for ch in attr:
            if _tag_local(ch.tag) == "clef":
                clef1 = ch
                break
        if clef1 is None:
            clef1 = ET.SubElement(attr, f"{ns}clef", {"number": "1"})
            s_el = ET.SubElement(clef1, f"{ns}sign")
            s_el.text = std_sign
            l_el = ET.SubElement(clef1, f"{ns}line")
            l_el.text = std_line
        else:
            clef1.attrib["number"] = "1"

        # Remove any existing clef 2 / staff-details 2 before appending fresh ones
        for ch in list(attr):
            if _tag_local(ch.tag) in {"clef", "staff-details"} and ch.attrib.get("number") == "2":
                attr.remove(ch)

        clef2 = ET.SubElement(attr, f"{ns}clef", {"number": "2"})
        c2s = ET.SubElement(clef2, f"{ns}sign")
        c2s.text = "TAB"
        c2l = ET.SubElement(clef2, f"{ns}line")
        c2l.text = "5"

        sd2 = ET.SubElement(attr, f"{ns}staff-details", {"number": "2"})
        sl2 = ET.SubElement(sd2, f"{ns}staff-lines")
        sl2.text = str(staff_lines)
        # MusicXML staff-tuning lines are numbered 1 (lowest pitch string) .. N (highest)
        for idx in range(staff_lines):
            # tuning_labels[0] is string 1 (highest); tuning_labels[N-1] is string N (lowest = line 1)
            t_step, t_oct = tuning_labels[staff_lines - 1 - idx]
            st = ET.SubElement(sd2, f"{ns}staff-tuning", {"line": str(idx + 1)})
            ts = ET.SubElement(st, f"{ns}tuning-step")
            ts.text = t_step
            to = ET.SubElement(st, f"{ns}tuning-octave")
            to.text = str(t_oct)

    notes_total = 0
    notes_with_fret = 0
    hopo_added = 0
    bends_added = 0
    prev_fret = 3

    for m in measures:
        orig_notes = [ch for ch in m if _tag_local(ch.tag) == "note"]
        if not orig_notes:
            continue

        # Tag staff 1 notes explicitly
        meas_dur = 0
        for n in orig_notes:
            if not _note_is_chord(n):
                meas_dur += _note_duration(n)
            has_staff = False
            for sub in n:
                if _tag_local(sub.tag) == "staff":
                    sub.text = "1"
                    has_staff = True
                    break
            if not has_staff:
                st_el = ET.SubElement(n, f"{ns}staff")
                st_el.text = "1"

        if meas_dur > 0:
            bk = ET.SubElement(m, f"{ns}backup")
            bd = ET.SubElement(bk, f"{ns}duration")
            bd.text = str(meas_dur)

        tab_notes: List[Tuple[ET.Element, Optional[int], Optional[int], Optional[int], bool]] = []
        used_strings_in_chord: Set[int] = set()

        for n in orig_notes:
            tn = copy.deepcopy(n)
            # Update voice -> 2, staff -> 2
            has_voice = False
            has_staff = False
            for sub in tn:
                loc = _tag_local(sub.tag)
                if loc == "voice":
                    sub.text = "2"
                    has_voice = True
                elif loc == "staff":
                    sub.text = "2"
                    has_staff = True
            if not has_voice:
                v_el = ET.SubElement(tn, f"{ns}voice")
                v_el.text = "2"
            if not has_staff:
                s_el = ET.SubElement(tn, f"{ns}staff")
                s_el.text = "2"

            is_ch = _note_is_chord(tn)
            if not is_ch:
                used_strings_in_chord = set()

            if _note_is_rest(tn):
                m.append(tn)
                tab_notes.append((tn, None, None, None, is_ch))
                continue

            notes_total += 1
            pitch_el = None
            for sub in tn:
                if _tag_local(sub.tag) == "pitch":
                    pitch_el = sub
                    break
            midi = _pitch_to_midi(pitch_el) if pitch_el is not None else None
            if midi is None:
                m.append(tn)
                tab_notes.append((tn, None, None, None, is_ch))
                continue

            s_num, fret = _choose_optimal_string_fret(
                midi, open_midi, max_fret, prev_fret=prev_fret, used_strings=used_strings_in_chord
            )
            used_strings_in_chord.add(s_num)
            if not is_ch:
                prev_fret = fret

            tech = _ensure_notations_technical(tn, ns)
            # Remove any stale string/fret before inserting fresh optimal pair
            for sub in list(tech):
                if _tag_local(sub.tag) in {"string", "fret"}:
                    tech.remove(sub)
            s_tag = ET.SubElement(tech, f"{ns}string")
            s_tag.text = str(s_num)
            f_tag = ET.SubElement(tech, f"{ns}fret")
            f_tag.text = str(fret)
            notes_with_fret += 1

            m.append(tn)
            tab_notes.append((tn, s_num, fret, midi, is_ch))

        # Add <hammer-on> / <pull-off> on stepwise consecutive single notes on same string
        used_hopo_indices: Set[int] = set()
        for idx in range(len(tab_notes) - 1):
            if idx in used_hopo_indices:
                continue
            n1, s1, f1, m1, ch1 = tab_notes[idx]
            n2, s2, f2, m2, ch2 = tab_notes[idx + 1]
            if ch1 or ch2 or s1 is None or s2 is None or f1 is None or f2 is None:
                continue
            if s1 == s2 and 1 <= abs(f2 - f1) <= 3:
                has_slur = any(_tag_local(el.tag) == "slur" for el in n1.iter())
                if has_slur or rng.random() < hopo_prob:
                    tag_name = "hammer-on" if f2 > f1 else "pull-off"
                    lbl = "H" if f2 > f1 else "P"
                    t1 = _ensure_notations_technical(n1, ns)
                    t2 = _ensure_notations_technical(n2, ns)
                    h_start = ET.SubElement(t1, f"{ns}{tag_name}", {"type": "start", "number": "1"})
                    h_start.text = lbl
                    ET.SubElement(t2, f"{ns}{tag_name}", {"type": "stop", "number": "1"})
                    used_hopo_indices.add(idx)
                    used_hopo_indices.add(idx + 1)
                    hopo_added += 1

        # Add <bend> on selected fretted melody notes
        for idx, (tn, s_num, fret, midi, is_ch) in enumerate(tab_notes):
            if is_ch or idx in used_hopo_indices or fret is None or fret < 2:
                continue
            if rng.random() < bend_prob:
                tech = _ensure_notations_technical(tn, ns)
                bend = ET.SubElement(tech, f"{ns}bend")
                ba = ET.SubElement(bend, f"{ns}bend-alter")
                ba.text = rng.choice(["1", "2"])
                bends_added += 1

    fret_coverage = (notes_with_fret / notes_total) if notes_total > 0 else 1.0
    out_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return out_bytes, {
        "instrument": instrument,
        "staff_lines": staff_lines,
        "notes_total": notes_total,
        "notes_with_fret": notes_with_fret,
        "fret_coverage": round(fret_coverage, 4),
        "hopo_added": hopo_added,
        "bends_added": bends_added,
    }


# ---------------------------------------------------------------------------
# D. Cutaway & 1-Line Percussion Enhancer (fixes VarAudit-04 & VarAudit-05)
# ---------------------------------------------------------------------------

def apply_cutaway_and_percussion_enhancements(
    xml_bytes: bytes,
    mode: str,
    seed: int = 0,
) -> Tuple[bytes, Dict[str, Any]]:
    """Apply cutaway or 1-line percussion enhancements to a MusicXML score.

    - `mode="cutaway"`: enables MuseScore/MusicXML empty-staff hiding metadata
      (`hideEmptyStaves=1`) + `<print new-system="yes">` layout on multi-staff scores so
      `score-render` produces genuine `min_st < max_st` cutaway pages.
    - `mode="percussion_1line"`: converts/generates a 1-line snare/marching percussion part
      (`<staff-lines>1</staff-lines>`, `<clef><sign>percussion</sign><line>2</line></clef>`)
      with `<measure-repeat>` `%` and `R`/`L` sticking `<direction>`s.
    """
    if mode not in {"cutaway", "percussion_1line"}:
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'cutaway' or 'percussion_1line')")

    rng = random.Random(seed)
    root = ET.fromstring(xml_bytes)
    ns = _ns_prefix(root.tag)
    if ns:
        ET.register_namespace("", ns[1:-1])

    parts = [ch for ch in root if _tag_local(ch.tag) == "part"]
    if not parts:
        raise ValueError("MusicXML contains no <part> elements")

    if mode == "cutaway":
        # 1. Inject MuseScore/MusicXML hideEmptyStaves=1 metadata in <identification><miscellaneous>
        ident = None
        for ch in root:
            if _tag_local(ch.tag) == "identification":
                ident = ch
                break
        if ident is None:
            ident = ET.Element(f"{ns}identification")
            root.insert(0, ident)

        misc = None
        for ch in ident:
            if _tag_local(ch.tag) == "miscellaneous":
                misc = ch
                break
        if misc is None:
            misc = ET.SubElement(ident, f"{ns}miscellaneous")

        existing_fields = {
            ch.attrib.get("name"): ch
            for ch in misc
            if _tag_local(ch.tag) == "miscellaneous-field"
        }
        for fname, fval in (("hideEmptyStaves", "1"), ("dontHideStavesInFirstSystem", "1")):
            if fname in existing_fields:
                existing_fields[fname].text = fval
            else:
                mf = ET.SubElement(misc, f"{ns}miscellaneous-field", {"name": fname})
                mf.text = fval

        # 2. Mark system breaks on part 0 every 4 measures so non-first systems can drop empty staves
        cutaway_systems_marked = 0
        top_measures = [ch for ch in parts[0] if _tag_local(ch.tag) == "measure"]
        for m_i in range(4, len(top_measures), 4):
            meas = top_measures[m_i]
            pr = None
            for ch in meas:
                if _tag_local(ch.tag) == "print":
                    pr = ch
                    break
            if pr is None:
                pr = ET.Element(f"{ns}print", {"new-system": "yes"})
                meas.insert(0, pr)
            else:
                pr.attrib["new-system"] = "yes"
            cutaway_systems_marked += 1

        out_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
        return out_bytes, {
            "mode": "cutaway",
            "hide_empty_staves": True,
            "n_parts": len(parts),
            "cutaway_systems_marked": cutaway_systems_marked,
        }

    # mode == "percussion_1line"
    target_part = parts[0]
    chosen_pid = target_part.attrib.get("id", "P1")

    new_root = ET.Element(root.tag, dict(root.attrib))
    for ch in root:
        loc = _tag_local(ch.tag)
        if loc in {"work", "movement-number", "movement-title", "identification", "defaults", "credit"}:
            new_root.append(copy.deepcopy(ch))
        elif loc == "part-list":
            new_pl = ET.Element(ch.tag, dict(ch.attrib))
            sp = ET.SubElement(new_pl, f"{ns}score-part", {"id": chosen_pid})
            pn = ET.SubElement(sp, f"{ns}part-name")
            pn.text = "Snare Drum"
            si = ET.SubElement(sp, f"{ns}score-instrument", {"id": f"{chosen_pid}-I1"})
            iname = ET.SubElement(si, f"{ns}instrument-name")
            iname.text = "Snare Drum"
            mi = ET.SubElement(sp, f"{ns}midi-instrument", {"id": f"{chosen_pid}-I1"})
            mch = ET.SubElement(mi, f"{ns}midi-channel")
            mch.text = "10"
            mup = ET.SubElement(mi, f"{ns}midi-unpitched")
            mup.text = "39"
            new_root.append(new_pl)

    out_part = copy.deepcopy(target_part)
    _strip_to_single_staff(out_part)
    new_root.append(out_part)

    measures = [ch for ch in out_part if _tag_local(ch.tag) == "measure"]
    if measures:
        attr = _ensure_attributes_elem(measures[0], ns)
        # Replace clef with percussion line 2 (`clef-p-2`) and 1-line staff-details
        for ch in list(attr):
            if _tag_local(ch.tag) in {"clef", "staff-details", "key"}:
                attr.remove(ch)
        sd = ET.SubElement(attr, f"{ns}staff-details")
        sl = ET.SubElement(sd, f"{ns}staff-lines")
        sl.text = "1"
        clef = ET.SubElement(attr, f"{ns}clef")
        cs = ET.SubElement(clef, f"{ns}sign")
        cs.text = "percussion"
        cl = ET.SubElement(clef, f"{ns}line")
        cl.text = "2"

    # Convert pitched notes -> unpitched snare notes + inject R/L stickings
    sticking_patterns = (
        ("R", "L", "R", "L"),
        ("R", "L", "R", "R", "L", "R", "L", "L"),
        ("R", "R", "L", "L"),
    )
    pattern = rng.choice(sticking_patterns)
    stickings_added = 0

    for m in measures:
        new_children: List[ET.Element] = []
        pat_idx = 0
        for ch in list(m):
            if _tag_local(ch.tag) == "note":
                if not _note_is_rest(ch):
                    # Convert <pitch> -> <unpitched>
                    for sub in list(ch):
                        if _tag_local(sub.tag) == "pitch":
                            ch.remove(sub)
                            up = ET.Element(f"{ns}unpitched")
                            ds = ET.SubElement(up, f"{ns}display-step")
                            ds.text = "E"
                            do = ET.SubElement(up, f"{ns}display-octave")
                            do.text = "4"
                            ch.insert(0, up)
                            break
                    if not _note_is_chord(ch):
                        d_stk = ET.Element(f"{ns}direction", {"placement": "above"})
                        dt = ET.SubElement(d_stk, f"{ns}direction-type")
                        w = ET.SubElement(dt, f"{ns}words", {"font-weight": "bold"})
                        w.text = pattern[pat_idx % len(pattern)]
                        pat_idx += 1
                        new_children.append(d_stk)
                        stickings_added += 1
                new_children.append(ch)
            else:
                new_children.append(ch)
        m[:] = new_children

    # Mark repeated identical rhythmic bars with <measure-repeat type="start">1</measure-repeat> (%)
    sigs = [_measure_rhythmic_signature(m) for m in measures]
    repeat_mask = [False] * len(measures)
    for i in range(1, len(measures)):
        if sigs[i] and sigs[i] == sigs[i - 1] and not _measure_is_whole_rest(measures[i]):
            repeat_mask[i] = True

    # If no naturally identical consecutive bars exist and >= 3 active bars, mirror bar 0 onto bar 1
    if not any(repeat_mask) and len(measures) >= 3 and not _measure_is_whole_rest(measures[0]):
        notes_m0 = [copy.deepcopy(ch) for ch in measures[0] if _tag_local(ch.tag) == "note"]
        if notes_m0:
            for ch in list(measures[1]):
                if _tag_local(ch.tag) in {"note", "direction"}:
                    measures[1].remove(ch)
            for n in notes_m0:
                measures[1].append(n)
            repeat_mask[1] = True

    measure_repeats_added = 0
    in_repeat = False
    for i, m in enumerate(measures):
        if repeat_mask[i] and not in_repeat:
            mr = ET.Element(f"{ns}measure-repeat", {"type": "start"})
            mr.text = "1"
            _append_measure_style(m, ns, mr)
            in_repeat = True
            measure_repeats_added += 1
        elif not repeat_mask[i] and in_repeat:
            mr_stop = ET.Element(f"{ns}measure-repeat", {"type": "stop"})
            _append_measure_style(m, ns, mr_stop)
            in_repeat = False

    out_bytes = ET.tostring(new_root, encoding="utf-8", xml_declaration=True)
    return out_bytes, {
        "mode": "percussion_1line",
        "staff_lines": 1,
        "clef": "clef-p-2",
        "measure_repeats_added": measure_repeats_added,
        "stickings_added": stickings_added,
    }


# ---------------------------------------------------------------------------
# PDMX Filtering & Streaming Extraction + CLI
# ---------------------------------------------------------------------------

def _unpack_mxl_bytes(raw_bytes: bytes) -> Optional[bytes]:
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
            names = [n for n in zf.namelist() if not n.startswith("META-INF/") and n.lower().endswith((".xml", ".musicxml"))]
            if not names:
                return None
            return zf.read(names[0])
    except Exception:
        return None


def filter_pdmx_candidates(
    pdmx_csv: pathlib.Path,
    mode: str,
    exclusions: Optional[Dict[str, Set[str]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    excl = exclusions if exclusions is not None else load_exclusion_sets()
    stats: Dict[str, Any] = {"total_rows": 0, "commercial_clean": 0, "selected_total": 0}
    selected: List[Dict[str, Any]] = []

    with pdmx_csv.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            stats["total_rows"] += 1
            if not is_row_commercial_clean(row, excl):
                continue
            stats["commercial_clean"] += 1
            n_staves = _parse_int(row.get("n_tracks"), 0)
            if mode == "cutaway" and n_staves < 6:
                continue
            if mode == "stand_part" and n_staves < 3:
                continue
            cid = pathlib.Path(row.get("path") or "").stem
            if not cid:
                continue
            selected.append(
                {
                    "cid": cid,
                    "pdmx_path": row.get("path") or "",
                    "title": row.get("title") or row.get("song_name") or cid,
                    "composer": row.get("composer_name") or row.get("artist_name") or "Unknown",
                    "license": "CC0-1.0" if "cc" in (row.get("license") or "").lower() else "PDM-1.0",
                    "n_staves": n_staves,
                }
            )
    stats["selected_total"] = len(selected)
    return selected, stats


def _build_dry_run_fixture_xml() -> bytes:
    """Valid 2-part MusicXML fixture with <harmony>, multi-bar rests, and melodic notes."""
    p1_bars: List[str] = []
    p2_bars: List[str] = []
    pitches_p1 = [("C", 4), ("D", 4), ("E", 4), ("G", 4), ("A", 4), ("G", 4), ("E", 4), ("C", 4)]
    chords = [("C", "major"), ("G", "dominant"), ("A", "minor"), ("F", "major-seventh")]
    for m in range(1, 9):
        attr = '<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>' if m == 1 else ""
        root_s, kind = chords[(m - 1) % len(chords)]
        harm = f'<harmony><root><root-step>{root_s}</root-step></root><kind>{kind}</kind></harmony>'
        st1, oc1 = pitches_p1[m - 1]
        st2, oc2 = pitches_p1[min(m, len(pitches_p1) - 1)]
        notes_p1 = (
            f'<note><pitch><step>{st1}</step><octave>{oc1}</octave></pitch><duration>2</duration><type>half</type></note>'
            f'<note><pitch><step>{st2}</step><octave>{oc2}</octave></pitch><duration>2</duration><type>half</type></note>'
        )
        p1_bars.append(f'    <measure number="{m}">{attr}{harm}{notes_p1}</measure>\n')
        if 2 <= m <= 5:
            notes_p2 = '<note><rest measure="yes"/><duration>4</duration><type>whole</type></note>'
        else:
            notes_p2 = '<note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>'
        p2_bars.append(f'    <measure number="{m}">{attr}{notes_p2}</measure>\n')

    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        '  <part-list>\n'
        '    <score-part id="P1"><part-name>Lead Guitar</part-name></score-part>\n'
        '    <score-part id="P2"><part-name>Flute</part-name></score-part>\n'
        '  </part-list>\n'
        '  <part id="P1">\n'
        + "".join(p1_bars)
        + '  </part>\n'
        '  <part id="P2">\n'
        + "".join(p2_bars)
        + '  </part>\n'
        '</score-partwise>\n'
    ).encode("utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Iter25+ Zero-Blind-Spot MusicXML Data-Wave Generator (VARIANCE.md v4)")
    ap.add_argument("--pdmx-csv", type=pathlib.Path, default=DEFAULT_PDMX_CSV)
    ap.add_argument("--pdmx-tar", type=pathlib.Path, default=DEFAULT_PDMX_MXL_TAR)
    ap.add_argument("--input-dir", type=pathlib.Path, default=None, help="Optional directory of clean .xml/.musicxml/.mxl files")
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument(
        "--mode",
        choices=("all", "pvg", "stand_part", "dual_tab", "cutaway", "percussion_1line"),
        default="all",
    )
    ap.add_argument("--instrument", choices=tuple(sorted(TAB_INSTRUMENT_CONFIGS)), default="guitar_6")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--dry-run", action="store_true", help="Run deterministic self-test across all 4 MusicXML enhancers")
    args = ap.parse_args(argv)

    if args.dry_run:
        fixture = _build_dry_run_fixture_xml()
        out_pvg, m_pvg = inject_chord_boxes_and_nav(fixture, seed=args.seed, add_nav_prob=1.0)
        assert ET.fromstring(out_pvg) is not None and m_pvg["has_chord_diagrams"] and m_pvg["frames_added"] == 8

        out_sp, m_sp = extract_stand_part_with_multirest_and_cue(fixture, part_id="P2", seed=args.seed, add_cue_prob=1.0)
        assert ET.fromstring(out_sp) is not None and all(r >= 2 for r in m_sp["multirest_runs"])

        out_tab, m_tab = synthesize_dual_std_tab(fixture, instrument=args.instrument, seed=args.seed, hopo_prob=1.0, bend_prob=0.5)
        assert ET.fromstring(out_tab) is not None and m_tab["fret_coverage"] >= 0.95

        out_cut, m_cut = apply_cutaway_and_percussion_enhancements(fixture, mode="cutaway", seed=args.seed)
        assert ET.fromstring(out_cut) is not None and m_cut["hide_empty_staves"]

        out_perc, m_perc = apply_cutaway_and_percussion_enhancements(fixture, mode="percussion_1line", seed=args.seed)
        assert ET.fromstring(out_perc) is not None and m_perc["clef"] == "clef-p-2" and m_perc["stickings_added"] > 0

        print(
            "[DRY-RUN] All 4 v4 MusicXML enhancers PASS: "
            + json.dumps({"pvg": m_pvg, "stand_part": m_sp, "dual_tab": m_tab, "cutaway": m_cut, "percussion_1line": m_perc}),
            flush=True,
        )
        return 0

    xml_inputs: List[Tuple[str, bytes, Dict[str, Any]]] = []
    if args.input_dir is not None and args.input_dir.is_dir():
        files = sorted(
            p for p in args.input_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".xml", ".musicxml", ".mxl"}
        )
        if args.limit > 0:
            files = files[: args.limit]
        for fp in files:
            raw = fp.read_bytes()
            xml_b = _unpack_mxl_bytes(raw) if fp.suffix.lower() == ".mxl" else raw
            if xml_b:
                xml_inputs.append((fp.stem, xml_b, {"source_path": str(fp), "license": "CC0-1.0"}))
    else:
        if not args.pdmx_csv.is_file():
            print(f"[ERROR] PDMX.csv not found: {args.pdmx_csv}")
            return 1
        exclusions = load_exclusion_sets()
        selected, stats = filter_pdmx_candidates(args.pdmx_csv, mode=args.mode, exclusions=exclusions)
        print(f"[PVG-WAVE] PDMX filter summary: {json.dumps(stats)}", flush=True)
        rng = random.Random(args.seed)
        rng.shuffle(selected)
        if args.limit > 0:
            selected = selected[: args.limit]
        needed = {c["cid"]: c for c in selected}
        if args.pdmx_tar.is_file() and needed:
            with tarfile.open(args.pdmx_tar, "r:gz") as tf:
                for member in tf:
                    if not needed:
                        break
                    if not member.isfile():
                        continue
                    stem = pathlib.Path(member.name).stem
                    if stem not in needed:
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    raw = fobj.read()
                    xml_b = _unpack_mxl_bytes(raw) if member.name.lower().endswith(".mxl") else raw
                    if xml_b:
                        xml_inputs.append((stem, xml_b, needed.pop(stem)))

    out_xml_dir = args.out_dir / "enhanced_xml"
    out_xml_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / f"manifest_{args.mode}_candidates.jsonl"

    modes_to_run = ["pvg", "stand_part", "dual_tab", "cutaway", "percussion_1line"] if args.mode == "all" else [args.mode]
    written = 0
    with manifest_path.open("w", encoding="utf-8") as mf:
        for stem, xml_b, base_meta in xml_inputs:
            for m_name in modes_to_run:
                item_seed = int(hashlib.sha256(f"{args.seed}:{stem}:{m_name}".encode("utf-8")).hexdigest()[:8], 16)
                try:
                    if m_name == "pvg":
                        out_b, meta = inject_chord_boxes_and_nav(xml_b, seed=item_seed)
                    elif m_name == "stand_part":
                        out_b, meta = extract_stand_part_with_multirest_and_cue(xml_b, seed=item_seed)
                    elif m_name == "dual_tab":
                        out_b, meta = synthesize_dual_std_tab(xml_b, instrument=args.instrument, seed=item_seed)
                    else:
                        out_b, meta = apply_cutaway_and_percussion_enhancements(xml_b, mode=m_name, seed=item_seed)
                except Exception:
                    continue
                dst = out_xml_dir / f"{stem}__{m_name}.musicxml"
                tmp = dst.with_suffix(".tmp")
                tmp.write_bytes(out_b)
                os.replace(tmp, dst)
                rec = {
                    **base_meta,
                    "cid": stem,
                    "wave_mode": m_name,
                    "xml_path": str(dst),
                    "has_chord_diagrams": bool(meta.get("has_chord_diagrams", False)),
                    "enhancer_meta": meta,
                }
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1

    print(f"[PVG-WAVE] Wrote {written} enhanced MusicXML candidates -> {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Commercial-Clean `is_original=True` CC0 Big Band / Concert Band / Brass Band Builder + Deterministic XML Stylizer.

CPU-only data-prep pipeline targeting dense 8-24 staff Big Band, Concert Band, and Brass Band scores:
  1. Reads `D:\\tmp\\rism-20k-gold-v25\\PDMX.csv` strictly filtered to:
       - `license == 'cc-zero'`
       - `is_original == True` (ZERO cover / arrangement copyright risk)
       - `is_draft != True`
       - `n_tracks in [8, 24]`
       - Band instrumentation (Big Band Jazz / Concert Band / Brass Band via GM MIDI programs;
         excludes orchestral bowed strings)
       - Zero overlap with `vault60_blocklist.json`, `suite31_hw`, `suite31`, `gate20`, and `NorthStar`.
  2. Deterministic MusicXML Big Band Stylizer (`stylize_bigband_musicxml`):
       - On rhythm-section staves (Drumkit / Guitar / Piano / Bass), optionally converts
         repeated identical bars to `<measure-style><measure-repeat type="start">1</measure-repeat></measure-style>`
         (`%` repeat) and comping bars to `<measure-style><slash type="start" use-stems="yes"/></measure-style>`
         while strictly preserving `<harmony>` chord symbols.
       - Adds rehearsal boxes `<rehearsal enclosure="rectangle">` (`A`, `B`, `C`, ...) on phrase
         boundaries when absent.
  3. Supports `--dry-run` (verifies exact count of `is_original=True` CC0 band works + stylizer
     XML round-trip without extracting or launching MuseScore).

Usage:
    .\\.venv\\Scripts\\python.exe -u tmp-train/mvd/build_bigband_jazz_wave.py --dry-run
    .\\.venv\\Scripts\\python.exe -u tmp-train/mvd/build_bigband_jazz_wave.py --out-dir D:\\tmp\\bigband_jazz_wave_v1 --limit 250
"""

from __future__ import annotations

import os

# Hard-disable CUDA/GPU before any library can inspect devices (CPU-only builder)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import collections
import csv
import hashlib
import io
import json
import pathlib
import random
import re
import sys
import tarfile
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import font_zoo as fz  # noqa: E402

DEFAULT_PDMX_CSV = pathlib.Path(r"D:\tmp\rism-20k-gold-v25\PDMX.csv")
DEFAULT_PDMX_MXL_TAR = pathlib.Path(r"D:\tmp\corpus10x\pdmx\mxl.tar.gz")
DEFAULT_OUT_DIR = pathlib.Path(r"D:\tmp\bigband_jazz_wave_v1")

VAULT60_BLOCKLIST_PATH = SCRIPT_DIR / "vault60_blocklist.json"
SUITE31_HW_MANIFEST_PATH = REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"
SUITE31_MANIFEST_PATH = REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_manifest.json"
GATE20_EXCLUSION_PATH = REPO_ROOT / "data-gen" / "score-corpus" / "gate20" / "exclusion.json"
NORTHSTAR_MANIFEST_PATH = pathlib.Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json")

# General MIDI 0-based program groups (as recorded in PDMX.csv `tracks`)
GM_BRASS_PROGS: Set[int] = set(range(56, 64))       # Trumpet, Trombone, Tuba, Muted Tpt, Horn, Brass
GM_SAX_PROGS: Set[int] = {64, 65, 66, 67}           # Soprano, Alto, Tenor, Baritone Sax
GM_WOODWIND_PROGS: Set[int] = set(range(68, 76))    # Oboe, English Horn, Bassoon, Clarinet, Piccolo, Flute
GM_BOWED_STRING_PROGS: Set[int] = {40, 41, 42}      # Violin, Viola, Cello (keep 43 Contrabass for Big/Concert Band)
GM_RHYTHM_PROGS: Set[int] = set(range(0, 8)) | set(range(24, 40)) | set(range(112, 120))

# Rhythm-section identification for MusicXML stylizer
RHYTHM_NAME_PAT = re.compile(
    r"\b(drum|drumset|drum\s*kit|percussion|perc|kit|guitar|gtr|electric\s*guitar|"
    r"piano|pno|keyboard|keys|rhodes|wurlitzer|organ|hammond|bass|upright\s*bass|"
    r"double\s*bass|electric\s*bass|contrabass|rhythm|vibraphone|vibes)\b",
    re.I,
)
DRUM_NAME_PAT = re.compile(r"\b(drum|drumset|drum\s*kit|percussion|perc|kit|snare|cymbal|hi-?hat)\b", re.I)
COMPING_NAME_PAT = re.compile(
    r"\b(guitar|gtr|piano|pno|keyboard|keys|rhodes|wurlitzer|organ|hammond|rhythm|vibraphone|vibes)\b",
    re.I,
)
# 1-based MIDI programs in MusicXML `<midi-program>`
XML_COMPING_MIDI_PROGS: Set[int] = set(range(1, 9)) | set(range(17, 22)) | set(range(25, 33)) | {12}
XML_BASS_MIDI_PROGS: Set[int] = set(range(33, 41))
XML_RHYTHM_MIDI_PROGS: Set[int] = XML_COMPING_MIDI_PROGS | XML_BASS_MIDI_PROGS | set(range(113, 121))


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
    """Return 0-based rehearsal mark label: A, B, ..., Z, AA, AB, ..."""
    out: List[str] = []
    n = idx
    while True:
        out.append(chr(ord("A") + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(reversed(out))


def classify_band_ensemble(tracks_str: str) -> Optional[str]:
    """Classify PDMX `tracks` string into `big_band_jazz`, `concert_band`, `brass_band`, or `None`."""
    progs_list = [int(tok) for tok in (tracks_str or "").split("-") if tok.isdigit()]
    if not progs_list:
        return None
    progs = set(progs_list)
    # Exclude orchestral bowed-string ensembles (violin/viola/cello/string-section)
    if progs & GM_BOWED_STRING_PROGS:
        return None
    has_brass = bool(progs & GM_BRASS_PROGS)
    has_sax = bool(progs & GM_SAX_PROGS)
    has_ww = bool(progs & GM_WOODWIND_PROGS)
    has_rhythm = bool(progs & GM_RHYTHM_PROGS)
    n_brass = sum(1 for p in progs_list if p in GM_BRASS_PROGS)

    if has_sax and has_brass and has_rhythm:
        return "big_band_jazz"
    if has_brass and (has_sax or has_ww):
        return "concert_band"
    if n_brass >= 4:
        return "brass_band"
    return None


def load_exclusion_sets(
    vault60_path: pathlib.Path = VAULT60_BLOCKLIST_PATH,
    extra_manifests: Sequence[pathlib.Path] = (
        SUITE31_HW_MANIFEST_PATH,
        SUITE31_MANIFEST_PATH,
        GATE20_EXCLUSION_PATH,
        NORTHSTAR_MANIFEST_PATH,
    ),
) -> Dict[str, Set[str]]:
    """Load blocked IDs, stems, SHA256s, and normalized composer+title keys from vault60 & eval packs."""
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

    return {
        "ids": blocked_ids,
        "titles": blocked_titles,
        "shas": blocked_shas,
    }


def is_row_excluded(row: Dict[str, str], exclusions: Dict[str, Set[str]]) -> bool:
    """Return True if a PDMX.csv row matches any vault60 or eval blocklist entry."""
    cid = pathlib.Path(row.get("path") or "").stem.lower()
    if cid and cid in exclusions["ids"]:
        return True
    title = _norm_text(row.get("title") or row.get("song_name") or "")
    comp = _norm_text(row.get("composer_name") or row.get("artist_name") or "")
    combined = _norm_text(f"{comp} {title}")
    if title and title in exclusions["titles"]:
        return True
    if combined and combined in exclusions["titles"]:
        return True
    return False


def filter_pdmx_cc0_original_band(
    pdmx_csv: pathlib.Path,
    min_staves: int = 8,
    max_staves: int = 24,
    deduplicate: bool = True,
    band_only: bool = True,
    exclusions: Optional[Dict[str, Set[str]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Filter PDMX.csv strictly to commercial-clean `cc-zero` + `is_original=True` + `[min_staves, max_staves]`."""
    excl = exclusions if exclusions is not None else load_exclusion_sets()
    stats: Dict[str, Any] = {
        "total_rows": 0,
        "cc0_rows": 0,
        "cc0_original_rows": 0,
        "cc0_original_staves_rows": 0,
        "excluded_blocklist": 0,
        "ensemble_counts": collections.Counter(),
        "staves_hist": collections.Counter(),
    }
    selected: List[Dict[str, Any]] = []

    with pdmx_csv.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            stats["total_rows"] += 1
            if (row.get("license") or "").strip().lower() != "cc-zero":
                continue
            stats["cc0_rows"] += 1
            if not _parse_bool(row.get("is_original")):
                continue
            if _parse_bool(row.get("is_draft")):
                continue
            stats["cc0_original_rows"] += 1

            if deduplicate and "subset:deduplicated" in row and not _parse_bool(row.get("subset:deduplicated")):
                continue

            n_staves = _parse_int(row.get("n_tracks"), 0)
            if not (min_staves <= n_staves <= max_staves):
                continue
            stats["cc0_original_staves_rows"] += 1

            ensemble = classify_band_ensemble(row.get("tracks") or "")
            if band_only and ensemble is None:
                continue
            if ensemble is None:
                ensemble = "other_large_ensemble"

            if is_row_excluded(row, excl):
                stats["excluded_blocklist"] += 1
                continue

            cid = pathlib.Path(row.get("path") or "").stem
            if not cid:
                continue

            stats["ensemble_counts"][ensemble] += 1
            stats["staves_hist"][n_staves] += 1
            selected.append(
                {
                    "cid": cid,
                    "pdmx_path": row.get("path") or "",
                    "title": row.get("title") or row.get("song_name") or cid,
                    "composer": row.get("composer_name") or row.get("artist_name") or "Unknown",
                    "license": "cc-zero",
                    "is_original": True,
                    "n_staves": n_staves,
                    "n_bars": _parse_int(row.get("song_length.bars"), 0),
                    "tracks": row.get("tracks") or "",
                    "ensemble": ensemble,
                    "genres": row.get("genres") or "",
                    "tags": row.get("tags") or "",
                }
            )

    stats["ensemble_counts"] = dict(stats["ensemble_counts"])
    stats["staves_hist"] = dict(sorted(stats["staves_hist"].items()))
    stats["selected_total"] = len(selected)
    return selected, stats


# ---------------------------------------------------------------------------
# Deterministic MusicXML Big Band Stylizer
# ---------------------------------------------------------------------------

def _classify_score_parts(root: ET.Element) -> Dict[str, str]:
    """Classify each `<score-part id="...">` as `drum`, `comping`, `bass`, or `horn`."""
    roles: Dict[str, str] = {}
    for sp in root.iter():
        if _tag_local(sp.tag) != "score-part":
            continue
        pid = sp.attrib.get("id", "")
        if not pid:
            continue
        texts: List[str] = []
        midi_progs: Set[int] = set()
        is_perc_channel = False
        for ch in sp.iter():
            loc = _tag_local(ch.tag)
            if loc in {"part-name", "part-abbreviation", "instrument-name", "instrument-abbreviation"} and ch.text:
                texts.append(ch.text.strip())
            elif loc == "midi-channel" and ch.text and ch.text.strip() == "10":
                is_perc_channel = True
            elif loc == "midi-unpitched":
                is_perc_channel = True
            elif loc == "midi-program" and ch.text and ch.text.strip().isdigit():
                midi_progs.add(int(ch.text.strip()))
        joined = " ".join(texts)
        if is_perc_channel or DRUM_NAME_PAT.search(joined):
            roles[pid] = "drum"
        elif COMPING_NAME_PAT.search(joined) or bool(midi_progs & XML_COMPING_MIDI_PROGS):
            roles[pid] = "comping"
        elif re.search(r"\bbass\b", joined, re.I) or bool(midi_progs & XML_BASS_MIDI_PROGS):
            roles[pid] = "bass"
        elif RHYTHM_NAME_PAT.search(joined) or bool(midi_progs & XML_RHYTHM_MIDI_PROGS):
            roles[pid] = "comping"
        else:
            roles[pid] = "horn"
    return roles


def _measure_note_fingerprint(measure: ET.Element) -> Tuple[Tuple[str, ...], bool]:
    """Return `(canonical_note_signature, has_pitched_or_unpitched_note)` for a `<measure>`."""
    sig: List[str] = []
    has_sound = False
    for ch in measure:
        loc = _tag_local(ch.tag)
        if loc == "note":
            is_rest = False
            is_chord = False
            step = alt = octv = disp_step = disp_oct = dur = ntype = voice = staff = ""
            for sub in ch:
                sl = _tag_local(sub.tag)
                if sl == "rest":
                    is_rest = True
                elif sl == "chord":
                    is_chord = True
                elif sl == "pitch":
                    for p in sub:
                        pl = _tag_local(p.tag)
                        if pl == "step" and p.text:
                            step = p.text.strip()
                        elif pl == "alter" and p.text:
                            alt = p.text.strip()
                        elif pl == "octave" and p.text:
                            octv = p.text.strip()
                elif sl == "unpitched":
                    for p in sub:
                        pl = _tag_local(p.tag)
                        if pl == "display-step" and p.text:
                            disp_step = p.text.strip()
                        elif pl == "display-octave" and p.text:
                            disp_oct = p.text.strip()
                elif sl == "duration" and sub.text:
                    dur = sub.text.strip()
                elif sl == "type" and sub.text:
                    ntype = sub.text.strip()
                elif sl == "voice" and sub.text:
                    voice = sub.text.strip()
                elif sl == "staff" and sub.text:
                    staff = sub.text.strip()
            if not is_rest:
                has_sound = True
            sig.append(f"N:{int(is_rest)}:{int(is_chord)}:{step}{alt}{octv}:{disp_step}{disp_oct}:{dur}:{ntype}:{voice}:{staff}")
        elif loc in {"backup", "forward"}:
            dur = ""
            for sub in ch:
                if _tag_local(sub.tag) == "duration" and sub.text:
                    dur = sub.text.strip()
            sig.append(f"{loc[0].upper()}:{dur}")
    return tuple(sig), has_sound


def _ensure_attributes_elem(measure: ET.Element, ns: str) -> ET.Element:
    """Return existing `<attributes>` child of `<measure>` or insert one at the start."""
    for ch in measure:
        if _tag_local(ch.tag) == "attributes":
            return ch
    attr = ET.Element(f"{ns}attributes")
    # Insert after `<print>` if present, else at index 0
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


def stylize_bigband_musicxml(
    xml_bytes: bytes,
    seed: int = 42,
    enable_measure_repeat: bool = True,
    enable_slash_comping: bool = True,
    enable_rehearsal_marks: bool = True,
    measure_repeat_prob: float = 0.65,
    slash_comping_prob: float = 0.45,
    rehearsal_interval: int = 8,
) -> Tuple[bytes, Dict[str, Any]]:
    """Deterministically stylize a MusicXML score with idiomatic Big Band notation:

    1. On rhythm-section staves (Drumkit / Guitar / Piano / Bass), optionally converts
       repeated identical consecutive bars to `<measure-style><measure-repeat type="start">1</measure-repeat></measure-style>`
       (`%` repeat) with matching `<measure-repeat type="stop"/>`.
    2. On chordal comping staves (Guitar / Piano / Keys / Vibes), optionally adds
       `<measure-style><slash type="start" use-stems="yes"/></measure-style>` with matching
       `<slash type="stop"/>`, strictly preserving all `<harmony>` chord symbols.
    3. Adds rehearsal boxes `<rehearsal enclosure="rectangle">` (`A`, `B`, `C`, ...)
       at phrase boundaries on the top part when the score has no existing `<rehearsal>`.
    """
    rng = random.Random(seed)
    root = ET.fromstring(xml_bytes)
    ns = _ns_prefix(root.tag)
    if ns:
        ET.register_namespace("", ns[1:-1])

    part_roles = _classify_score_parts(root)
    parts = [ch for ch in root if _tag_local(ch.tag) == "part"]

    harmonies_before = sum(1 for el in root.iter() if _tag_local(el.tag) == "harmony")
    has_existing_rehearsal = any(_tag_local(el.tag) == "rehearsal" for el in root.iter())

    rhythm_part_ids: List[str] = []
    measure_repeats_added = 0
    slash_spans_added = 0
    rehearsal_marks_added = 0

    for part in parts:
        pid = part.attrib.get("id", "")
        role = part_roles.get(pid, "horn")
        if role not in {"drum", "comping", "bass"}:
            continue
        rhythm_part_ids.append(pid)

        measures = [ch for ch in part if _tag_local(ch.tag) == "measure"]
        if len(measures) < 2:
            continue

        fps: List[Tuple[Tuple[str, ...], bool]] = [_measure_note_fingerprint(m) for m in measures]
        repeat_mask = [False] * len(measures)

        # 1. Mark identical repeated consecutive bars on rhythm-section staves
        if enable_measure_repeat:
            for i in range(1, len(measures)):
                sig_cur, sound_cur = fps[i]
                sig_prev, sound_prev = fps[i - 1]
                if sound_cur and sound_prev and sig_cur == sig_prev:
                    if rng.random() < measure_repeat_prob:
                        repeat_mask[i] = True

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

        # 2. Mark slash comping bars on chordal rhythm-section staves (Guitar/Piano/Keys/Vibes)
        if enable_slash_comping and role == "comping":
            slash_mask = [False] * len(measures)
            for i, m in enumerate(measures):
                if repeat_mask[i]:
                    continue
                _, sound_cur = fps[i]
                has_harm = any(_tag_local(ch.tag) == "harmony" for ch in m)
                if (sound_cur or has_harm) and rng.random() < slash_comping_prob:
                    slash_mask[i] = True

            in_slash = False
            for i, m in enumerate(measures):
                if slash_mask[i] and not in_slash:
                    sl = ET.Element(f"{ns}slash", {"type": "start", "use-stems": "yes"})
                    _append_measure_style(m, ns, sl)
                    in_slash = True
                    slash_spans_added += 1
                elif not slash_mask[i] and in_slash:
                    sl_stop = ET.Element(f"{ns}slash", {"type": "stop"})
                    _append_measure_style(m, ns, sl_stop)
                    in_slash = False

    # 3. Add rehearsal boxes on phrase boundaries on top part if absent
    if enable_rehearsal_marks and not has_existing_rehearsal and parts:
        top_measures = [ch for ch in parts[0] if _tag_local(ch.tag) == "measure"]
        interval = max(4, int(rehearsal_interval))
        if len(top_measures) >= 4:
            reh_idx = 0
            for m_i in range(0, len(top_measures), interval):
                meas = top_measures[m_i]
                direction = ET.Element(f"{ns}direction", {"placement": "above"})
                dtype = ET.SubElement(direction, f"{ns}direction-type")
                reh = ET.SubElement(dtype, f"{ns}rehearsal", {"enclosure": "rectangle"})
                reh.text = _rehearsal_label(reh_idx)
                # Insert after `<print>` / `<attributes>` / `<harmony>`? Place right after `<attributes>` if present
                ins_pos = 0
                for idx, ch in enumerate(meas):
                    if _tag_local(ch.tag) in {"print", "attributes"}:
                        ins_pos = idx + 1
                    else:
                        break
                meas.insert(ins_pos, direction)
                reh_idx += 1
                rehearsal_marks_added += 1

    harmonies_after = sum(1 for el in root.iter() if _tag_local(el.tag) == "harmony")
    out_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return out_bytes, {
        "rhythm_part_ids": rhythm_part_ids,
        "measure_repeats_added": measure_repeats_added,
        "slash_spans_added": slash_spans_added,
        "rehearsal_marks_added": rehearsal_marks_added,
        "harmonies_before": harmonies_before,
        "harmonies_after": harmonies_after,
    }


def _unpack_mxl_bytes(raw_bytes: bytes) -> Optional[bytes]:
    """Unpack compressed `.mxl` ZIP bytes into uncompressed MusicXML bytes."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
            names = [n for n in zf.namelist() if not n.startswith("META-INF/") and n.lower().endswith((".xml", ".musicxml"))]
            if not names:
                return None
            return zf.read(names[0])
    except Exception:
        return None


def extract_cids_from_pdmx_tar(
    tar_path: pathlib.Path,
    needed_cids: Set[str],
    out_xml_dir: pathlib.Path,
) -> Dict[str, pathlib.Path]:
    """Single streaming pass over `mxl.tar.gz` extracting only `needed_cids`."""
    out_xml_dir.mkdir(parents=True, exist_ok=True)
    resolved: Dict[str, pathlib.Path] = {}
    remaining: Set[str] = set()

    for cid in needed_cids:
        dst = out_xml_dir / f"{cid}.musicxml"
        if dst.is_file() and dst.stat().st_size > 0:
            resolved[cid] = dst
        else:
            remaining.add(cid)

    if not remaining or not tar_path.is_file():
        return resolved

    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            if not remaining:
                break
            if not member.isfile():
                continue
            stem = pathlib.Path(member.name).stem
            if stem not in remaining:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                remaining.discard(stem)
                continue
            raw = fobj.read()
            xml_bytes = _unpack_mxl_bytes(raw) if member.name.lower().endswith(".mxl") else raw
            if xml_bytes:
                dst = out_xml_dir / f"{stem}.musicxml"
                tmp = dst.with_suffix(".tmp")
                tmp.write_bytes(xml_bytes)
                os.replace(tmp, dst)
                resolved[stem] = dst
            remaining.discard(stem)

    return resolved


def _build_dry_run_fixture_xml() -> bytes:
    """Minimal valid 2-part (Trumpet + Guitar with <harmony> and repeated bars) MusicXML for dry-run self-test."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        '  <part-list>\n'
        '    <score-part id="P1"><part-name>Trumpet in Bb</part-name></score-part>\n'
        '    <score-part id="P2"><part-name>Jazz Guitar</part-name></score-part>\n'
        '  </part-list>\n'
        '  <part id="P1">\n'
        + "".join(
            f'    <measure number="{m}">'
            + ('<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>' if m == 1 else "")
            + '<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><type>whole</type></note>'
            f'</measure>\n'
            for m in range(1, 10)
        )
        + '  </part>\n'
        '  <part id="P2">\n'
        + "".join(
            f'    <measure number="{m}">'
            + ('<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>' if m == 1 else "")
            + '<harmony><root><root-step>C</root-step></root><kind>major-seventh</kind></harmony>'
            + '<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>'
            f'</measure>\n'
            for m in range(1, 10)
        )
        + '  </part>\n'
        '</score-partwise>\n'
    ).encode("utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Commercial-clean CC0 is_original=True Big Band / Band wave builder")
    ap.add_argument("--pdmx-csv", type=pathlib.Path, default=DEFAULT_PDMX_CSV)
    ap.add_argument("--pdmx-tar", type=pathlib.Path, default=DEFAULT_PDMX_MXL_TAR)
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--min-staves", type=int, default=8)
    ap.add_argument("--max-staves", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0, help="Max works to extract/stylize (0 = all)")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--font-zoo-dir", type=pathlib.Path, default=fz.DEFAULT_FONT_ZOO_DIR, help="Unified 10x font zoo root directory (default D:\\tmp\\fonts_10x)")
    ap.add_argument("--distinctive-font-prob", type=float, default=fz.DEFAULT_DISTINCTIVE_PROB, help="Probability of sampling distinctive/morphed fonts vs standard (default 0.60)")
    ap.add_argument("--include-all-ensembles", action="store_true", help="Include non-band 8-24 staff original CC0 works")
    ap.add_argument("--dry-run", action="store_true", help="Verify counts + stylizer XML round-trip without tar extraction or MuseScore")
    args = ap.parse_args(argv)

    active_font_zoo = fz.FontZoo(root_dir=args.font_zoo_dir, use_builtin_fallback=True)

    if not args.pdmx_csv.is_file():
        print(f"[ERROR] PDMX.csv not found: {args.pdmx_csv}")
        return 1

    exclusions = load_exclusion_sets()
    selected, stats = filter_pdmx_cc0_original_band(
        pdmx_csv=args.pdmx_csv,
        min_staves=args.min_staves,
        max_staves=args.max_staves,
        deduplicate=True,
        band_only=not args.include_all_ensembles,
        exclusions=exclusions,
    )

    print(
        f"[BIGBAND-WAVE] PDMX filter summary: selected={stats['selected_total']} "
        f"(cc0={stats['cc0_rows']}, cc0_original={stats['cc0_original_rows']}, "
        f"cc0_orig_staves={stats['cc0_original_staves_rows']}, excluded_bl={stats['excluded_blocklist']})",
        flush=True,
    )
    print(f"[BIGBAND-WAVE] Ensembles: {json.dumps(stats['ensemble_counts'])}", flush=True)
    print(f"[BIGBAND-WAVE] Staves hist: {json.dumps(stats['staves_hist'])}", flush=True)

    if args.dry_run:
        # Verify deterministic stylizer XML round-trip on a fixture score
        fixture = _build_dry_run_fixture_xml()
        stylized, sstats = stylize_bigband_musicxml(
            fixture,
            seed=args.seed,
            measure_repeat_prob=0.5,
            slash_comping_prob=0.8,
            rehearsal_interval=4,
        )
        parsed = ET.fromstring(stylized)
        assert _tag_local(parsed.tag) == "score-partwise"
        assert sstats["harmonies_before"] == sstats["harmonies_after"] == 9
        assert sstats["rehearsal_marks_added"] >= 2
        assert sstats["measure_repeats_added"] >= 1 or sstats["slash_spans_added"] >= 1
        sample_fp = active_font_zoo.sample_font_pair(
            seed=args.seed,
            genre="jazz",
            script="latin",
            distinctive_prob=args.distinctive_font_prob,
        )
        print(
            f"[DRY-RUN] Stylizer XML round-trip PASS: {json.dumps(sstats)} "
            f"font_sample={json.dumps({'font': sample_fp['music_font'], 'music_font_tier': sample_fp['music_tier'], 'text_font': sample_fp['text_font'], 'text_font_tier': sample_fp['text_tier']})}",
            flush=True,
        )
        return 0

    rng = random.Random(args.seed)
    rng.shuffle(selected)
    if args.limit > 0:
        selected = selected[: args.limit]

    raw_dir = args.out_dir / "raw_xml"
    stylized_dir = args.out_dir / "stylized_xml"
    stylized_dir.mkdir(parents=True, exist_ok=True)

    needed_cids = {c["cid"] for c in selected}
    print(f"[BIGBAND-WAVE] Streaming {len(needed_cids)} CIDs from {args.pdmx_tar}...", flush=True)
    extracted = extract_cids_from_pdmx_tar(args.pdmx_tar, needed_cids, raw_dir)
    print(f"[BIGBAND-WAVE] Extracted {len(extracted)}/{len(needed_cids)} MusicXML files", flush=True)

    manifest_path = args.out_dir / "manifest_bigband_candidates.jsonl"
    written = 0
    with manifest_path.open("w", encoding="utf-8") as mf:
        for cand in selected:
            src_xml = extracted.get(cand["cid"])
            if src_xml is None or not src_xml.is_file():
                continue
            raw_bytes = src_xml.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            if sha.lower() in exclusions["shas"]:
                continue
            item_seed = int(hashlib.sha256(f"{args.seed}:{cand['cid']}".encode("utf-8")).hexdigest()[:8], 16)
            try:
                sty_bytes, sty_stats = stylize_bigband_musicxml(raw_bytes, seed=item_seed)
            except Exception:
                continue
            dst_xml = stylized_dir / f"{cand['cid']}.musicxml"
            tmp = dst_xml.with_suffix(".tmp")
            tmp.write_bytes(sty_bytes)
            os.replace(tmp, dst_xml)

            fp = active_font_zoo.sample_font_pair(
                seed=item_seed,
                genre="jazz" if cand.get("ensemble") == "big_band_jazz" else "general",
                script="latin",
                distinctive_prob=args.distinctive_font_prob,
            )
            rec = {
                **cand,
                "source_id": "pdmx_cc0_original_bigband",
                "raw_xml_path": str(src_xml),
                "stylized_xml_path": str(dst_xml),
                "source_sha256": sha,
                "stylize_stats": sty_stats,
                "font": fp["music_font"],
                "music_font_tier": fp["music_tier"],
                "text_font": fp["text_font"],
                "text_font_tier": fp["text_tier"],
            }
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1

    print(f"[BIGBAND-WAVE] Wrote {written} stylized Big Band candidates to {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

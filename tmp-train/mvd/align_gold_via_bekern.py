#!/usr/bin/env python3
r"""Pillar 1 — `bekern`-Guided Monotonic DP Forced-Alignment GOLD Slicer.

Aligns decoded real-handwritten manuscript pages (from
`D:\tmp\real-hw-pseudolabels-v4-goldpool996\manifest_real_hw_pseudo.jsonl`)
against their candidate commercial-clean digital `.mxl` scores (in
`D:\tmp\hw_gold_harvest_v2\pdmx_mxl\`) via monotonic dynamic programming on
pitch-interval + rhythm signatures, then slices verified GOLD matches with
native `assembly-serialize.exe bekern --full --measures START..END`.

Hard Constraints:
  - 100% CPU only (`CUDA_VISIBLE_DEVICES=""`, zero torch/CUDA imports).
  - Zero bytes on `C:` (all outputs, caches, and temp files under
    `D:\tmp\hw_scale_100x\gold_dp\` and `D:\tmp\rerender_full\tmp`).
  - Commercial-clean archive/license allowlist + hardened `Global EvalBlocklist`
    (`suite31_hw` 45p + `NorthStar v0.2` 113 scored + `gate20` + `mozart-k458`
    + melodic n-gram fingerprint gate).
  - Strict verification gates:
      * `n_systems >= 2`
      * `min_sys_score >= 0.72` AND `min_pitch_score >= 0.72` on EVERY system
      * Strictly contiguous monotonic non-overlapping `[m_start, m_end]`
        (1-based inclusive XML ordinals, `m_start[s] == m_end[s-1] + 1`)
      * 0 eval overlap, 0 OOV against `bekern_full.py` (746-vocab),
        Gate 5.3 dual-head budget `<= 3950`, `BekernFullGrammarState(strict=False)` pass
      * `s00` carries `<schema:full>`; `s01+` strips `<schema:full>`
      * `layer_mask = 14` (L0+L1+L2 supervised; Layer-3 masked for archival HW safety)
"""

from __future__ import annotations

import os
import pathlib

# ---------------------------------------------------------------------------
# 0. Zero-Byte C: Isolation (MUST execute before heavy imports / subprocesses)
# ---------------------------------------------------------------------------

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ["TEMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TMPDIR"] = r"D:\tmp\rerender_full\tmp"
os.makedirs(r"D:\tmp\rerender_full\tmp", exist_ok=True)
os.environ.setdefault("HF_HOME", r"D:\tmp\rerender_full\cache\hf_home")
os.environ.setdefault("MPLCONFIGDIR", r"D:\tmp\rerender_full\cache\mpl")

import argparse
import collections
from dataclasses import dataclass, field
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None

MVD_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = MVD_DIR.parent.parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import bekern_full as bf  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Paths, Constants & Commercial-Clean / EvalBlocklist Policies
# ---------------------------------------------------------------------------

_BIN_EXT = ".exe" if os.name == "nt" else ""
ASER_BIN = (
    REPO_ROOT
    / "converter"
    / "assembly-serialize"
    / "target"
    / "release"
    / f"assembly-serialize{_BIN_EXT}"
)
PHOTO_DEGRADE_BIN = (
    REPO_ROOT
    / "data-gen"
    / "photo-degrade"
    / "target"
    / "release"
    / f"photo-degrade{_BIN_EXT}"
)
MSCZ_RS_DIR = pathlib.Path(r"C:\Users\grego\projects\mscz-rs")
MUSESCORE_BIN = pathlib.Path(r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe")
RERENDER_ROOT = pathlib.Path(r"D:\tmp\rerender_full")

DEFAULT_PSEUDO_MANIFEST = pathlib.Path(
    r"D:\tmp\real-hw-pseudolabels-v4-goldpool996\manifest_real_hw_pseudo.jsonl"
)
DEFAULT_CANDIDATES_FILES: Tuple[pathlib.Path, ...] = (
    pathlib.Path(r"D:\tmp\hw_gold_harvest_v2\candidates.jsonl"),
    pathlib.Path(r"D:\tmp\hw_gold_harvest_v2\candidates_continuation.jsonl"),
)
DEFAULT_OUT_DIR = pathlib.Path(r"D:\tmp\hw_scale_100x\gold_dp")
DEFAULT_EYEBALL_PATH = pathlib.Path(r"D:\tmp\hw_scale_100x\gold_dp_eyeball.png")

SUITE31_MANIFEST = (
    REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"
)
NORTHSTAR_MANIFEST = pathlib.Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json")
GATE20_EXCLUSION = REPO_ROOT / "data-gen" / "score-corpus" / "gate20" / "exclusion.json"

MAX_DUAL_HEAD_TOKENS = 3950
DEFAULT_MIN_SYS_SCORE = 0.72
STEP_TO_SEMITONE: Dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

# Quantized duration classes (quarters -> integer bucket)
DUR_NAME_TO_QUARTERS: Dict[str, float] = {
    "breve": 8.0,
    "long": 16.0,
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "16th": 0.25,
    "32nd": 0.125,
    "64th": 0.0625,
    "128th": 0.03125,
}

BAR_TOKENS: Set[str] = {
    "bar",
    "bar-double",
    "bar-light-heavy",
    "bar-heavy-light",
    "bar-repeat-left",
    "bar-repeat-right",
    "bar-repeat-both",
    "bar-dashed",
    "bar-dotted",
    "bar-none",
}

STRICT_ALLOWED_ARCHIVES: Set[str] = {
    "slub-dresden",
    "slub_dresden",
    "archive_slub",
    "digitale-sammlungen",
    "staatsbibliothek-berlin",
    "archive_bsb_sbb",
    "archive_bsb_sbb:sbb",
    "archive_bsb_sbb:bsb",
    "sbb",
    "bsb",
    "archive_onb_loc_bach",
    "archive_onb_loc_bach:d-leb",
    "d-leb",
    "archive_intl_pdm",
    "archive_modern_20c21c",
    "archives_pd:polona_pl",
    "archives_pd:slub_dresden",
    "polona_pl",
    "onb",
    "loc",
    "bach-digital",
    "themorgan",
    "alvin",
    "musikverket",
    "rism-ch",
    "rism-pdm-hw",
    "rism_pdm_hw",
    "rism_pdm_extra",
    "rism_iiif:d-b",
    "rism_iiif:d-dl",
    "rism_iiif:d-mbs",
    "d-b",
    "d-dl",
    "d-mbs",
    "rism_hw_unlabeled",
    "real_hw_expanded",
    "real_hw_expanded:slub-dresden",
    "pdm-openscore-hw",
    "pdm_openscore_hw",
    "pdm-openscore-sq-hw",
    "pdm_openscore_sq_hw",
    "nifc-polish-hw",
    "nifc_polish_hw",
}

STRICT_BLOCKED_ARCHIVE_SUBSTRINGS: Tuple[str, ...] = (
    "gallica",
    "bnf",
    "btv1b",
    "deb_",
    "doremi",
    "cvc-muscima",
    "muscima",
    "openewld",
    "e-manuscripta",
    "wikimedia",
    "archive.org",
    "rism-pdm-hw-intl",
)

STRICT_BLOCKED_LICENSES: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bcc[- ]by[- ]nc\b", re.I),
    re.compile(r"licenses/by-nc", re.I),
    re.compile(r"\bnon[- ]?commercial\b", re.I),
    re.compile(r"\bno[- ]?derivatives\b|\bcc[- ]by[- ]nd\b", re.I),
    re.compile(r"licenses/by-nd", re.I),
    re.compile(r"\bin copyright\b|\binc\b", re.I),
    re.compile(r"\ball rights reserved\b", re.I),
    re.compile(r"\bcc[- ]by[- ]?3\.0\b", re.I),
    re.compile(r"licenses/by/3\.0", re.I),
)

PRIORITY_TIER_ORDER: Dict[str, int] = {
    "T4_string_quartet": 0,
    "T5_vocal_piano_lieder": 1,
    "T3_keyboard_piano": 2,
    "T_other_multistaff": 3,
    "T_single_or_unknown": 4,
}

XML_SCORE_EXTS: Set[str] = {".mxl", ".musicxml", ".xml", ".mscx", ".mscz", ".krn"}
SUPPORTED_SCORE_EXTS: Set[str] = XML_SCORE_EXTS

DEFAULT_PSEUDO_MANIFESTS_ALL7: Tuple[pathlib.Path, ...] = (
    pathlib.Path(r"D:\tmp\real-hw-pseudolabels-v1\manifest_real_hw_pseudo.jsonl"),
    pathlib.Path(r"D:\tmp\real-hw-pseudolabels-v2\manifest_real_hw_pseudo.jsonl"),
    pathlib.Path(r"D:\tmp\real-hw-pseudolabels-v3\manifest_real_hw_pseudo.jsonl"),
    pathlib.Path(r"D:\tmp\real-hw-pseudolabels-v31\manifest_real_hw_pseudo.jsonl"),
    pathlib.Path(r"D:\tmp\real-hw-pseudolabels-v4-batch2\manifest_real_hw_pseudo.jsonl"),
    pathlib.Path(r"D:\tmp\real-hw-pseudolabels-v4-goldpool996\manifest_real_hw_pseudo.jsonl"),
    pathlib.Path(r"D:\tmp\real-hw-pseudolabels-v4-iter18-4k\manifest_real_hw_pseudo.jsonl"),
)

STRICT_ACCEPT_LICENSES: Tuple[re.Pattern[str], ...] = (
    re.compile(r"creativecommons\.org/publicdomain/mark/1\.0", re.I),
    re.compile(r"public domain mark\s*1\.0", re.I),
    re.compile(r"\bpdm[- ]?1\.0\b", re.I),
    re.compile(r"domena\s+publiczna", re.I),
    re.compile(r"eu-popc2-pd-art14", re.I),
    re.compile(r"rightsstatements\.org/vocab/pdm/", re.I),
    re.compile(r"creativecommons\.org/publicdomain/zero/1\.0", re.I),
    re.compile(r"\bcc0\b", re.I),
    re.compile(r"\bcc-zero\b", re.I),
    re.compile(r"creativecommons\.org/licenses/by/4\.0", re.I),
    re.compile(r"\bcc[- ]by[- ]?4\.0\b", re.I),
    re.compile(r"\bmit\b", re.I),
    re.compile(r"\bapache[- ]2\.0\b", re.I),
    re.compile(r"public domain", re.I),
)

EXPLICIT_EVAL_SUBSTRINGS: Tuple[str, ...] = (
    "mozart-k458", "k458", "k.458", "k_458", "k155", "k.155", "k_155",
    "k464", "k.464", "k_464", "k387", "k.387", "k_387", "k421", "k.421", "k_421",
    "dichterliebe", "lindenbaum", "grosse-fuge", "grosse_fuge", "op133", "op.133",
    "op18n1", "op.18_no.1", "op18_no1", "op135", "op.135",
    "op74n1", "op.74_no.1", "op41n1", "op.41_no.1",
    "bwv66.6", "bwv_66.6", "bwv066", "mazurka06-2", "op6_no2", "op.6_no.2",
    "foster-leadsheet", "beach-prayer", "aloha-oe", "airds-air", "maple-leaf",
    "schoenberg-op19", "clara-polonaise", "clara-op17", "cpebach-h186",
    "verdi-la-donna", "la_donna_e_mobile", "handel-lascia", "lascia_ch_io_pianga",
    "palestrina-agnus", "luca-gloria", "weber-concertino",
    "ryans-jig", "ryans-hornpipe", "oneills-tune", "essen-altdeu", "essen-ballad",
    "fiddle-strathspey", "repeats-melody",
    "d810", "d.810", "death_and_the_maiden", "tod_und_das_madchen",
    "morgengruss", "herbstlied", "das_blumchen_wunderhold", "blumchen_wunderhold",
    "botschaft", "im_herbste", "vetement_du_blesse", "berceuse_heroique",
    "la_plus_que_lente", "lindaraja", "debussy", "hensel",
)


def _norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return s.lower().strip()


def _quantize_quarters(quarters: float) -> int:
    """Map quarter-note duration into a discrete log-spaced bucket (0..10)."""
    if quarters <= 0.0:
        return 0
    # Bucket by nearest standard note value (in 1/16ths, log2 scaled)
    q16 = max(0.5, quarters * 4.0)
    return int(round(math.log2(q16) * 2.0))


def get_mscz_rs_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(MSCZ_RS_DIR), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# 2. Hardened Global EvalBlocklist (Metadata + Melodic N-Gram Fingerprint)
# ---------------------------------------------------------------------------


def _strip_xml_namespaces(root: ET.Element) -> ET.Element:
    """Strip `{namespace}` prefixes from all tags in an ElementTree in-place."""
    for el in root.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.rsplit("}", 1)[1]
    return root


def extract_melodic_ngrams(
    xml_bytes_or_root: bytes | ET.Element,
) -> Tuple[Set[Tuple[Tuple[int, int], ...]], Set[Tuple[Tuple[int, int], ...]]]:
    """Extract canonical signed pitch-interval + quantized rhythm n-grams from MusicXML.

    Strips XML namespaces and tracks per-`(part, staff, voice)` onset streams
    across `<backup>` / `<forward>` so multi-staff / multi-voice measures are
    never interleaved.
    """
    root = (
        ET.fromstring(xml_bytes_or_root)
        if isinstance(xml_bytes_or_root, (bytes, bytearray))
        else xml_bytes_or_root
    )
    _strip_xml_namespaces(root)
    ng12: Set[Tuple[Tuple[int, int], ...]] = set()
    ng10: Set[Tuple[Tuple[int, int], ...]] = set()

    for p_idx, part in enumerate(root.findall("part")):
        divisions = 1
        # Per-(staff, voice) chronological streams across the part
        sv_streams: Dict[Tuple[str, str], List[Tuple[int, int]]] = collections.defaultdict(list)
        for meas in part.findall("measure"):
            div_el = meas.find("./attributes/divisions")
            if div_el is not None and div_el.text:
                try:
                    divisions = max(1, int(float(div_el.text.strip())))
                except ValueError:
                    pass
            cursor = 0
            last_onset = 0
            by_sv_meas: Dict[Tuple[str, str], Dict[int, Tuple[int, int]]] = collections.defaultdict(dict)
            for child in meas:
                tag = child.tag
                if tag == "backup":
                    d_el = child.find("duration")
                    if d_el is not None and d_el.text:
                        try:
                            cursor = max(0, cursor - int(round(float(d_el.text.strip()))))
                        except ValueError:
                            pass
                elif tag == "forward":
                    d_el = child.find("duration")
                    if d_el is not None and d_el.text:
                        try:
                            cursor += int(round(float(d_el.text.strip())))
                        except ValueError:
                            pass
                elif tag == "note":
                    if child.find("grace") is not None:
                        continue
                    is_chord = child.find("chord") is not None
                    onset = last_onset if is_chord else cursor
                    dur_ticks = 0
                    dur_el = child.find("duration")
                    if dur_el is not None and dur_el.text:
                        try:
                            dur_ticks = int(round(float(dur_el.text.strip())))
                        except ValueError:
                            dur_ticks = 0
                    if not is_chord:
                        last_onset = cursor
                        cursor += dur_ticks
                    if child.find("rest") is not None:
                        continue
                    pitch = child.find("pitch")
                    if pitch is None:
                        continue
                    step_el = pitch.find("step")
                    oct_el = pitch.find("octave")
                    if step_el is None or oct_el is None or not step_el.text or not oct_el.text:
                        continue
                    step = step_el.text.strip().upper()
                    if step not in STEP_TO_SEMITONE:
                        continue
                    try:
                        octv = int(oct_el.text.strip())
                    except ValueError:
                        continue
                    alter_el = pitch.find("alter")
                    alter = 0
                    if alter_el is not None and alter_el.text:
                        try:
                            alter = int(round(float(alter_el.text.strip())))
                        except ValueError:
                            alter = 0
                    midi = (octv + 1) * 12 + STEP_TO_SEMITONE[step] + alter
                    quarters = (dur_ticks / float(divisions)) if dur_ticks > 0 else 1.0
                    dur_b = _quantize_quarters(quarters)
                    staff = (child.findtext("staff") or "1").strip()
                    voice = (child.findtext("voice") or "1").strip()
                    prev = by_sv_meas[(staff, voice)].get(onset)
                    if prev is None or midi > prev[0]:
                        by_sv_meas[(staff, voice)][onset] = (midi, dur_b)

            for sv_key, onset_map in by_sv_meas.items():
                for t in sorted(onset_map):
                    sv_streams[sv_key].append(onset_map[t])

        for stream in sv_streams.values():
            if len(stream) < 11:
                continue
            pairs: List[Tuple[int, int]] = []
            for i in range(1, len(stream)):
                diff = max(-24, min(24, stream[i][0] - stream[i - 1][0]))
                pairs.append((diff, stream[i][1]))
            for n, target in ((12, ng12), (10, ng10)):
                if len(pairs) < n:
                    continue
                for i in range(0, len(pairs) - n + 1):
                    win = tuple(pairs[i : i + n])
                    ivs = [p[0] for p in win]
                    if len(set(ivs)) < 4:
                        continue
                    # Reject purely monotonic scales/arpeggios
                    if all(x >= 0 for x in ivs) or all(x <= 0 for x in ivs):
                        continue
                    target.add(win)

    return ng12, ng10


class EvalBlocklist:
    """Hardened zero-leakage blocklist across suite31_hw (45) + NorthStar v0.2 (113) + gate20."""

    def __init__(self) -> None:
        self.meta_tokens: Set[str] = set(EXPLICIT_EVAL_SUBSTRINGS)
        self.eval_ng12: Set[Tuple[Tuple[int, int], ...]] = set()
        self.eval_ng10: Set[Tuple[Tuple[int, int], ...]] = set()
        self.stats: collections.Counter[str] = collections.Counter()

    @classmethod
    def from_manifests(
        cls,
        suite31_path: pathlib.Path = SUITE31_MANIFEST,
        northstar_path: pathlib.Path = NORTHSTAR_MANIFEST,
        gate20_path: pathlib.Path = GATE20_EXCLUSION,
        load_fingerprints: bool = True,
    ) -> "EvalBlocklist":
        bl = cls()
        gt_xml_paths: List[pathlib.Path] = []

        if suite31_path.is_file():
            obj = json.loads(suite31_path.read_text(encoding="utf-8"))
            pieces = obj if isinstance(obj, list) else obj.get("pieces", [])
            for p in pieces:
                slug = str(p.get("slug", "")).strip().lower()
                if slug:
                    bl.meta_tokens.add(slug)
                    if slug.startswith("hw-"):
                        bl.meta_tokens.add(slug[3:])
                gt_info = p.get("gt")
                if isinstance(gt_info, dict) and gt_info.get("file"):
                    gt_p = suite31_path.parent / gt_info["file"]
                    if gt_p.is_file():
                        gt_xml_paths.append(gt_p)

        if northstar_path.is_file():
            dns = json.loads(northstar_path.read_text(encoding="utf-8"))
            pages = dns if isinstance(dns, list) else dns.get("pages", [])
            for pg in pages:
                if pg.get("is_negative_control"):
                    bl.stats["ns_skipped_neg_control"] += 1
                    continue
                for k in ("page_id", "work_id", "paired_anchor_id"):
                    val = str(pg.get(k) or "").strip().lower()
                    if val and len(val) >= 5:
                        bl.meta_tokens.add(val)
                        stripped = re.sub(r"^(?:cdr|rwp|als|hwm|work|anchor)-", "", val)
                        if len(stripped) >= 5:
                            bl.meta_tokens.add(stripped)
                gt_xml = pg.get("gt_musicxml")
                if gt_xml:
                    gt_p = pathlib.Path(gt_xml)
                    if not gt_p.is_absolute():
                        gt_p = northstar_path.parent / gt_p
                    if gt_p.is_file():
                        gt_xml_paths.append(gt_p)

        if gate20_path.is_file():
            try:
                g20 = json.loads(gate20_path.read_text(encoding="utf-8"))
                vals: Iterable[Any] = (
                    (item for v in g20.values() if isinstance(v, list) for item in v)
                    if isinstance(g20, dict)
                    else (g20 if isinstance(g20, list) else ())
                )
                for item in vals:
                    s = str(item).strip().lower()
                    if len(s) >= 4:
                        bl.meta_tokens.add(s)
            except Exception:
                pass

        if load_fingerprints:
            seen_gt: Set[str] = set()
            for gt_p in gt_xml_paths:
                key = str(gt_p.resolve()).lower()
                if key in seen_gt:
                    continue
                seen_gt.add(key)
                try:
                    ng12, ng10 = extract_melodic_ngrams(gt_p.read_bytes())
                    bl.eval_ng12.update(ng12)
                    bl.eval_ng10.update(ng10)
                    bl.stats["eval_gt_fingerprinted"] += 1
                except Exception:
                    bl.stats["eval_gt_fp_errors"] += 1

        bl.stats["meta_tokens_loaded"] = len(bl.meta_tokens)
        bl.stats["eval_ng12_loaded"] = len(bl.eval_ng12)
        bl.stats["eval_ng10_loaded"] = len(bl.eval_ng10)
        return bl

    def check_metadata(self, *fields: str) -> Optional[str]:
        blob = " ".join(_norm_text(f) for f in fields if f)
        blob_norm = f"-{re.sub(r'[^a-z0-9]+', '-', blob)}-"
        for tok in self.meta_tokens:
            if len(tok) < 4:
                continue
            tok_norm = f"-{re.sub(r'[^a-z0-9]+', '-', tok)}-"
            if tok_norm in blob_norm:
                self.stats["meta_rejected"] += 1
                return f"eval_meta:{tok}"
        return None

    def check_xml_fingerprint(self, xml_bytes: bytes) -> Optional[str]:
        self.stats["fp_checked"] += 1
        if not self.eval_ng12 and not self.eval_ng10:
            return None
        ng12, ng10 = extract_melodic_ngrams(xml_bytes)
        hit12 = ng12 & self.eval_ng12
        if hit12:
            self.stats["fp_rejected_n12"] += 1
            return f"eval_fp_n12:{len(hit12)}"
        hit10 = ng10 & self.eval_ng10
        if len(hit10) >= 3:
            self.stats["fp_rejected_n10"] += 1
            return f"eval_fp_n10:{len(hit10)}"
        return None


def is_commercial_clean(
    archive: str,
    license_str: str,
    digital_license: str = "",
    image_path: str = "",
    score_path: str = "",
    allow_vetted_pd_archives: bool = False,
) -> bool:
    arch = (archive or "").strip().lower()
    # Normalize prefixed archive_source like "hw_gold_v2:slub-dresden"
    if ":" in arch:
        arch = arch.split(":", 1)[1].strip()
    img_low = (image_path or "").lower()
    score_low = (score_path or "").lower()
    _vetted_relaxed = {"wikimedia", "archive.org"} if allow_vetted_pd_archives else set()
    for blk in STRICT_BLOCKED_ARCHIVE_SUBSTRINGS:
        if blk in _vetted_relaxed:
            continue
        if blk in arch or blk in img_low or blk in score_low:
            return False
    # Normalize full institutional Polona/SLUB/BSB/SBB/ONB labels or polona_pl directory paths
    if "polona" in arch or "\\polona_pl\\" in img_low or "/polona_pl/" in img_low:
        arch = "polona_pl"
    elif "slub" in arch or "dresden" in arch:
        arch = "slub-dresden"
    elif "bavarian state library" in arch or "bsb munich" in arch:
        arch = "bsb"
    elif "berlin state library" in arch or "staatsbibliothek zu berlin" in arch:
        arch = "sbb"
    elif "austrian national library" in arch or "önb" in arch:
        arch = "onb"
    elif allow_vetted_pd_archives and "wikimedia" in arch:
        arch = "wikimedia"
    elif allow_vetted_pd_archives and ("internet archive" in arch or "archive.org" in arch):
        arch = "internet_archive"
    allowed_set = (
        STRICT_ALLOWED_ARCHIVES | {"wikimedia", "internet_archive", "unlabeled_10k_real", "hw_scale_100x"}
        if allow_vetted_pd_archives
        else STRICT_ALLOWED_ARCHIVES
    )
    if arch not in allowed_set:
        return False
    lic = (license_str or "").strip()
    if not lic:
        return False
    if any(pat.search(lic) for pat in STRICT_BLOCKED_LICENSES):
        return False
    dlic = (digital_license or "").strip()
    if dlic:
        if any(pat.search(dlic) for pat in STRICT_BLOCKED_LICENSES):
            return False
        if not any(pat.search(dlic) for pat in STRICT_ACCEPT_LICENSES):
            return False
    return any(pat.search(lic) for pat in STRICT_ACCEPT_LICENSES)


def tier_sort_key(rec: Dict[str, Any]) -> Tuple[int, int, float]:
    """Sort key: T4 -> T5 -> T3 -> T_other -> T_single, then priority_rank asc, confidence desc."""
    tier = str(rec.get("priority_tier") or "T_other_multistaff")
    t_ord = PRIORITY_TIER_ORDER.get(tier, 99)
    pr = int(rec.get("priority_rank") or 999999)
    conf = float(rec.get("match_confidence") or 0.0)
    return (t_ord, pr, -conf)


# ---------------------------------------------------------------------------
# 2b. VARIANCE.md Provenance Tagging, Diversity Caps & 65/35 Photo Parity
# ---------------------------------------------------------------------------

_ERA_18C_COMPOSERS: Tuple[str, ...] = (
    "bach", "handel", "händel", "haendel", "vivaldi", "scarlatti", "telemann",
    "haydn", "mozart", "gluck", "rameau", "couperin", "purcell", "pergolesi",
    "boccherini", "saint-georges", "cimarosa", "salieri", "albinoni", "corelli",
)
_ERA_19C_COMPOSERS: Tuple[str, ...] = (
    "beethoven", "schubert", "schumann", "chopin", "brahms", "mendelssohn",
    "liszt", "verdi", "wagner", "cornelius", "berlioz", "dvorak", "dvořák",
    "tchaikovsky", "grieg", "franck", "faure", "fauré", "saint-saens",
    "rossini", "donizetti", "bellini", "weber", "mahler", "bruckner",
    "wolf", "smetana", "mussorgsky", "rimsky", "paderewski", "moniuszko",
    "noskowski", "karlowicz", "suk", "elgar", "sibelius", "strauss",
)
_ERA_20C_COMPOSERS: Tuple[str, ...] = (
    "ravel", "bartok", "bartók", "stravinsky", "prokofiev", "shostakovich",
    "schoenberg", "berg", "webern", "hindemith", "gershwin", "copland",
    "rachmaninoff", "rachmaninov", "scriabin", "satie", "poulenc", "milhaud",
    "joplin", "berlin", "porter", "ellington", "britten", "barber", "ives",
)


def classify_era_bucket(composer: str, title: str = "", image_path: str = "") -> str:
    """Classify work into VARIANCE.md era bucket: 18c, 19c, 20c, 21c, or 18c_19c_archival."""
    blob = _norm_text(f"{composer} {title} {image_path}")
    # Check explicit birth-death years like (1833-1897) or (1756-1791)
    m = re.search(r"\b(1[6789]\d{2}|20\d{2})\s*[-–]\s*(1[6789]\d{2}|20\d{2})\b", blob)
    if m:
        y_mid = (int(m.group(1)) + int(m.group(2))) // 2
        if y_mid < 1805:
            return "18c"
        if y_mid < 1905:
            return "19c"
        if y_mid < 2000:
            return "20c"
        return "21c"
    for name in _ERA_20C_COMPOSERS:
        if name in blob:
            return "20c"
    for name in _ERA_19C_COMPOSERS:
        if name in blob:
            return "19c"
    for name in _ERA_18C_COMPOSERS:
        if name in blob:
            return "18c"
    return "18c_19c_archival"


def classify_style_and_purpose(
    instrumentation_tier: str,
    composer: str = "",
    title: str = "",
    n_staves: int = 2,
    image_path: str = "",
) -> Tuple[str, str]:
    """Return `(style_bucket, purpose_bucket)` per VARIANCE.md §5.3."""
    blob = _norm_text(f"{composer} {title} {image_path}")
    tier = (instrumentation_tier or "T_other_multistaff").strip()

    # Style bucket
    if tier == "T5_vocal_piano_lieder" or any(k in blob for k in ("lied", "lieder", "veilchen", "walde", "lust", "song", "melodie")):
        style = "romantic_art_song"
    elif tier == "T4_string_quartet" or any(k in blob for k in ("quartet", "quintet", "trio", "chamber")):
        style = "classical_chamber"
    elif any(k in blob for k in ("mass", "msza", "messiah", "chorale", "choral", "motet", "kyrie", "gloria", "requiem", "psalm", "hymn", "oratorio", "cantata")):
        style = "choral_liturgical"
    elif any(k in blob for k in ("folk", "jig", "hornpipe", "lead", "ballad", "traditional")):
        style = "folk_lead_sheet"
    elif tier == "T3_keyboard_piano" or any(k in blob for k in ("piano", "klavier", "sonata", "etude", "prelude", "fugue", "partita", "mazurka", "nocturne", "waltz")):
        style = "piano_etude" if any(k in blob for k in ("etude", "mazurka", "nocturne", "chopin", "liszt", "schumann", "brahms")) else "baroque_classical"
    elif n_staves >= 6 or any(k in blob for k in ("symphon", "overture", "concerto", "opera", "fireworks", "orchestr")):
        style = "orchestral_band"
    else:
        style = "baroque_classical"

    # Purpose bucket
    if "autograph" in blob or "draft" in blob or "sketch" in blob:
        purpose = "composer_draft"
    elif tier == "T5_vocal_piano_lieder":
        purpose = "pvg_vocal"
    elif style == "choral_liturgical":
        purpose = "choral_satb"
    elif tier == "T3_keyboard_piano":
        purpose = "solo_keyboard"
    elif n_staves == 1:
        purpose = "performance_part"
    elif n_staves >= 4:
        purpose = "conductor_score"
    else:
        purpose = "fair_copy"

    return style, purpose


def detect_orientation(img_path: pathlib.Path) -> Tuple[str, int, int]:
    """Return `(orientation, width, height)` where orientation is 'portrait' or 'landscape'."""
    try:
        with Image.open(img_path) as im:
            w, h = im.size
        return ("landscape" if w > h else "portrait"), int(w), int(h)
    except Exception:
        return "portrait", 0, 0


def canonical_composer_key(composer: str, title: str = "", image_path: str = "") -> str:
    """Normalized short composer key for diversity cap accounting."""
    c = _norm_text(composer)
    if c:
        return c.split(",")[0].split("(")[0].strip() or "unknown"
    blob = _norm_text(f"{title} {image_path}")
    for name in _ERA_18C_COMPOSERS + _ERA_19C_COMPOSERS + _ERA_20C_COMPOSERS:
        if name in blob:
            return name
    return "unknown"


def cap_rows_by_composer_frac(
    rows: Sequence[Dict[str, Any]],
    max_composer_frac: float = 0.15,
    min_pool_for_frac_cap: int = 20,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Enforce VARIANCE.md §7 per-composer fraction cap (`<= max_composer_frac`) preserving priority order.

    Iterates to fixed point so removing excess rows of an over-represented composer
    (e.g. Bach at 42.9%) still satisfies `count[c] / len(kept) <= max_composer_frac`
    in the final emitted pool whenever `len(kept) >= min_pool_for_frac_cap`.
    """
    kept = list(rows)
    if max_composer_frac <= 0.0 or max_composer_frac >= 1.0 or len(kept) < min_pool_for_frac_cap:
        counts = collections.Counter(
            canonical_composer_key(
                str(r.get("composer", "")),
                str(r.get("title", "")),
                str(r.get("image", r.get("manuscript_page_path", ""))),
            )
            for r in kept
        )
        named = {k: v for k, v in counts.items() if k != "unknown"}
        top_c, top_n = max(named.items(), key=lambda kv: kv[1]) if named else ("none", 0)
        return kept, {
            "input_count": len(rows),
            "kept_count": len(kept),
            "dropped_count": 0,
            "cap_applied": False,
            "top_composer": top_c,
            "top_composer_count": top_n,
            "top_composer_frac": round(top_n / float(len(kept)), 4) if kept else 0.0,
        }

    for _ in range(12):
        n_cur = len(kept)
        if n_cur < min_pool_for_frac_cap:
            break
        limit = max(1, int(math.floor(max_composer_frac * n_cur)))
        seen: collections.Counter[str] = collections.Counter()
        nxt: List[Dict[str, Any]] = []
        for r in kept:
            ck = canonical_composer_key(
                str(r.get("composer", "")),
                str(r.get("title", "")),
                str(r.get("image", r.get("manuscript_page_path", ""))),
            )
            if ck != "unknown" and seen[ck] >= limit:
                continue
            seen[ck] += 1
            nxt.append(r)
        if len(nxt) == n_cur:
            break
        kept = nxt

    counts = collections.Counter(
        canonical_composer_key(
            str(r.get("composer", "")),
            str(r.get("title", "")),
            str(r.get("image", r.get("manuscript_page_path", ""))),
        )
        for r in kept
    )
    named = {k: v for k, v in counts.items() if k != "unknown"}
    top_c, top_n = max(named.items(), key=lambda kv: kv[1]) if named else ("none", 0)
    return kept, {
        "input_count": len(rows),
        "kept_count": len(kept),
        "dropped_count": len(rows) - len(kept),
        "cap_applied": True,
        "max_composer_frac": max_composer_frac,
        "min_pool_for_frac_cap": min_pool_for_frac_cap,
        "top_composer": top_c,
        "top_composer_count": top_n,
        "top_composer_frac": round(top_n / float(len(kept)), 4) if kept else 0.0,
    }


def generate_photo_variants_for_gold(
    clean_rows: Sequence[Dict[str, Any]],
    out_dir: pathlib.Path,
    photo_degrade_bin: pathlib.Path = PHOTO_DEGRADE_BIN,
    target_photo_ratio: float = 0.65,
    base_seed: int = 20261202,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Generate paired `--cpu` phone-photo variants (`*_photo.jpg`) at ~65/35 photo/clean parity.

    NEVER double-degrades (skips any row already degraded or ending in `_photo`).
    Writes all degraded JPEGs strictly under `out_dir / "photo_variants"`.
    Returns `(combined_rows, stats)`.
    """
    n_clean = len(clean_rows)
    if n_clean == 0:
        return [], {"n_clean": 0, "n_photo": 0, "photo_frac": 0.0, "errors": 0}

    photo_dir = out_dir / "photo_variants"
    photo_dir.mkdir(parents=True, exist_ok=True)

    # Number of photo variants needed to hit target_photo_ratio (e.g. 0.65 -> round(N * 0.65 / 0.35))
    n_photo_target = max(n_clean, int(round(n_clean * target_photo_ratio / max(1e-6, 1.0 - target_photo_ratio))))
    # Distribute variants evenly across all clean pages (every clean page gets >= 1 photo variant)
    per_page_counts = [n_photo_target // n_clean] * n_clean
    for i in range(n_photo_target % n_clean):
        per_page_counts[i] += 1

    combined: List[Dict[str, Any]] = []
    n_photo_ok = 0
    n_errors = 0

    for idx, row in enumerate(clean_rows):
        clean_copy = dict(row)
        clean_img = pathlib.Path(row["image"])
        # Never double-degrade an already-degraded image
        if row.get("degraded") or clean_img.stem.lower().endswith("_photo"):
            clean_copy["degraded"] = True
            clean_copy["photo_ready"] = True
            combined.append(clean_copy)
            continue

        clean_copy["degraded"] = False
        clean_copy["photo_ready"] = False
        page_photos: List[Dict[str, Any]] = []

        if photo_degrade_bin.is_file() and clean_img.is_file():
            k_vars = per_page_counts[idx]
            for v_i in range(k_vars):
                seed = base_seed + idx * 1009 + v_i * 97
                suffix = f"_{row['page_stem']}_v{v_i + 1}_photo"
                # photo-degrade writes `<input_stem><suffix>.jpg` into photo_dir
                expected_jpg = photo_dir / f"{clean_img.stem}{suffix}.jpg"
                r = subprocess.run(
                    [
                        str(photo_degrade_bin),
                        "--cpu",
                        "--format",
                        "jpeg",
                        "--max-width",
                        "2480",
                        "--suffix",
                        suffix,
                        "--seed",
                        str(seed),
                        "--input",
                        str(clean_img),
                        "--out-dir",
                        str(photo_dir),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                if r.returncode == 0 and expected_jpg.is_file():
                    orient, pw, ph = detect_orientation(expected_jpg)
                    prow = dict(clean_copy)
                    prow["page_stem"] = f"{row['page_stem']}_v{v_i + 1}_photo"
                    prow["image"] = str(expected_jpg).replace("\\", "/")
                    prow["clean_source_image"] = clean_copy["image"]
                    prow["degraded"] = True
                    prow["photo_ready"] = True
                    prow["photo_degrade_seed"] = seed
                    prow["photo_degrade_backend"] = "cpu"
                    prow["orientation"] = orient
                    prow["width"] = pw
                    prow["height"] = ph
                    page_photos.append(prow)
                    n_photo_ok += 1
                else:
                    n_errors += 1

        if page_photos:
            clean_copy["photo_ready"] = True
        combined.append(clean_copy)
        combined.extend(page_photos)

    total = len(combined)
    stats = {
        "n_clean": n_clean,
        "n_photo": n_photo_ok,
        "total_rows": total,
        "photo_frac": round(n_photo_ok / float(total), 4) if total else 0.0,
        "clean_frac": round(n_clean / float(total), 4) if total else 0.0,
        "errors": n_errors,
    }
    return combined, stats


# ---------------------------------------------------------------------------
# 3. Pitch-Interval & Rhythm Signature Extraction (MusicXML + v2a Bekern)
# ---------------------------------------------------------------------------


@dataclass
class MeasureSignature:
    """Per-measure pitch-interval & rhythm signature (1-based XML ordinal)."""

    measure_ordinal: int
    melody_pitches: Tuple[int, ...]
    melody_rhythm: Tuple[int, ...]
    # Per-stream (e.g. part/voice) pitch & rhythm sequences for multi-part robustness
    voice_streams: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]] = field(
        default_factory=dict
    )
    interval_bigrams: Dict[Tuple[int, int], int] = field(default_factory=dict)
    rhythm_hist: Dict[int, int] = field(default_factory=dict)
    n_notes: int = 0


@dataclass
class SystemSignature:
    """Predicted `<sys>` block pitch-interval & rhythm signature."""

    sys_idx: int
    n_measures: int
    melody_pitches: Tuple[int, ...]
    melody_intervals: Tuple[int, ...]
    melody_rhythm: Tuple[int, ...]
    voice_streams: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]] = field(
        default_factory=dict
    )
    interval_bigrams: Dict[Tuple[int, int], int] = field(default_factory=dict)
    rhythm_hist: Dict[int, int] = field(default_factory=dict)
    n_notes: int = 0
    n_staves: int = 1


def _pitches_to_intervals(pitches: Sequence[int]) -> Tuple[int, ...]:
    if len(pitches) < 2:
        return ()
    return tuple(max(-24, min(24, pitches[i] - pitches[i - 1])) for i in range(1, len(pitches)))


def _intervals_to_bigrams(intervals: Sequence[int]) -> Dict[Tuple[int, int], int]:
    bg: Dict[Tuple[int, int], int] = {}
    for i in range(len(intervals) - 1):
        k = (intervals[i], intervals[i + 1])
        bg[k] = bg.get(k, 0) + 1
    return bg


def _build_isolated_musescore_env(temp_subdir: pathlib.Path) -> Dict[str, str]:
    """Return a MuseScore 4 subprocess env with zero C: writes and no QT_QPA_PLATFORM."""
    env = dict(os.environ)
    # CRITICAL Windows MuseScore 4 gotcha: NEVER set QT_QPA_PLATFORM=offscreen
    env.pop("QT_QPA_PLATFORM", None)
    temp_subdir.mkdir(parents=True, exist_ok=True)
    appdata_local = RERENDER_ROOT / "appdata" / "local"
    appdata_roaming = RERENDER_ROOT / "appdata" / "roaming"
    xdg_cache = RERENDER_ROOT / "xdg" / "cache"
    xdg_config = RERENDER_ROOT / "xdg" / "config"
    xdg_data = RERENDER_ROOT / "xdg" / "data"
    for d in (appdata_local, appdata_roaming, xdg_cache, xdg_config, xdg_data):
        d.mkdir(parents=True, exist_ok=True)
    env["TEMP"] = str(temp_subdir)
    env["TMP"] = str(temp_subdir)
    env["TMPDIR"] = str(temp_subdir)
    env["LOCALAPPDATA"] = str(appdata_local)
    env["APPDATA"] = str(appdata_roaming)
    env["XDG_CACHE_HOME"] = str(xdg_cache)
    env["XDG_CONFIG_HOME"] = str(xdg_config)
    env["XDG_DATA_HOME"] = str(xdg_data)
    return env


def convert_krn_to_musicxml_bytes(
    krn_path: pathlib.Path,
    cache_dir: Optional[pathlib.Path] = None,
) -> bytes:
    """Deterministically convert a Humdrum `.krn` file to MusicXML bytes via music21.

    Uses in-memory `parseData(..., format="humdrum")` (no pickle cache on disk) and
    `GeneralObjectExporter` with a `makeNotation=False` fallback for irregular measures.
    When `cache_dir` is provided, caches converted bytes atomically under `cache_dir`.
    """
    raw = krn_path.read_bytes()
    src_sha = hashlib.sha256(raw).hexdigest()
    cached: Optional[pathlib.Path] = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached = cache_dir / f"krn_{src_sha[:16]}.musicxml"
        if cached.is_file() and cached.stat().st_size > 0:
            return cached.read_bytes()

    import music21
    from music21.musicxml import m21ToXml

    krn_text = raw.decode("utf-8", errors="replace")
    sc = music21.converter.parseData(krn_text, format="humdrum")
    try:
        xml_bytes = m21ToXml.GeneralObjectExporter(sc).parse()
    except Exception:
        gex = m21ToXml.GeneralObjectExporter(sc)
        gex.makeNotation = False
        xml_bytes = gex.parse()

    if not isinstance(xml_bytes, (bytes, bytearray)) or not xml_bytes:
        raise ValueError(f"Empty MusicXML produced from {krn_path}")
    xml_bytes = bytes(xml_bytes)
    root = ET.fromstring(xml_bytes)
    if not root.findall("part"):
        raise ValueError(f"No <part> elements in converted MusicXML from {krn_path}")

    if cached is not None:
        tmp_out = cached.with_suffix(f".tmp.{os.getpid()}")
        tmp_out.write_bytes(xml_bytes)
        os.replace(tmp_out, cached)
    return xml_bytes


def convert_mscx_to_musicxml_bytes(
    mscx_path: pathlib.Path,
    cache_dir: Optional[pathlib.Path] = None,
    musescore_bin: pathlib.Path = MUSESCORE_BIN,
) -> bytes:
    """Deterministically convert a MuseScore `.mscx`/`.mscz` file to MusicXML bytes.

    Invokes headless `MuseScore4.exe -o <tmp.musicxml> <input>` with an isolated
    per-invocation `D:\\tmp\\rerender_full\\tmp\\...` TEMP shard and no `QT_QPA_PLATFORM`.
    """
    raw = mscx_path.read_bytes()
    src_sha = hashlib.sha256(raw).hexdigest()
    cached: Optional[pathlib.Path] = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached = cache_dir / f"mscx_{src_sha[:16]}.musicxml"
        if cached.is_file() and cached.stat().st_size > 0:
            return cached.read_bytes()

    if not musescore_bin.is_file():
        raise FileNotFoundError(f"MuseScore binary not found: {musescore_bin}")

    work_tmp = RERENDER_ROOT / "tmp" / f"align_ms_{os.getpid()}_{src_sha[:10]}"
    env = _build_isolated_musescore_env(work_tmp)
    tmp_xml = work_tmp / f"out_{src_sha[:10]}.musicxml"
    try:
        r = subprocess.run(
            [str(musescore_bin), "-o", str(tmp_xml), str(mscx_path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if r.returncode != 0 or not tmp_xml.is_file() or tmp_xml.stat().st_size == 0:
            err = (r.stderr or r.stdout or f"rc={r.returncode}").strip().splitlines()
            tail = err[-1][:120] if err else f"rc={r.returncode}"
            raise RuntimeError(f"musescore_mscx_convert_failed:{tail}")
        xml_bytes = tmp_xml.read_bytes()
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)

    root = ET.fromstring(xml_bytes)
    if not root.findall("part"):
        raise ValueError(f"No <part> elements in converted MusicXML from {mscx_path}")

    if cached is not None:
        tmp_out = cached.with_suffix(f".tmp.{os.getpid()}")
        tmp_out.write_bytes(xml_bytes)
        os.replace(tmp_out, cached)
    return xml_bytes


def read_mxl_xml_bytes(
    score_path: pathlib.Path,
    cache_dir: Optional[pathlib.Path] = None,
    musescore_bin: pathlib.Path = MUSESCORE_BIN,
) -> bytes:
    """Read or convert digital score bytes (`.mxl`, `.musicxml`, `.xml`, `.krn`, `.mscx`, `.mscz`) to MusicXML."""
    ext = score_path.suffix.lower()
    if ext == ".mxl":
        with zipfile.ZipFile(score_path, "r") as zf:
            names = zf.namelist()
            # Prefer container.xml rootfile if present
            rootfile: Optional[str] = None
            if "META-INF/container.xml" in names:
                try:
                    croot = ET.fromstring(zf.read("META-INF/container.xml"))
                    for rf in croot.iter():
                        if rf.tag.endswith("rootfile") and rf.attrib.get("full-path"):
                            rootfile = rf.attrib["full-path"]
                            break
                except Exception:
                    rootfile = None
            if rootfile and rootfile in names:
                return zf.read(rootfile)
            xml_names = [
                n
                for n in names
                if n.lower().endswith((".xml", ".musicxml"))
                and "meta-inf" not in n.lower()
            ]
            if not xml_names:
                raise ValueError(f"No MusicXML payload found in {score_path}")
            return zf.read(xml_names[0])
    if ext in (".musicxml", ".xml"):
        return score_path.read_bytes()
    if ext == ".krn":
        return convert_krn_to_musicxml_bytes(score_path, cache_dir=cache_dir)
    if ext in (".mscx", ".mscz"):
        return convert_mscx_to_musicxml_bytes(
            score_path, cache_dir=cache_dir, musescore_bin=musescore_bin
        )
    raise ValueError(f"Unsupported digital score extension: {ext or '<none>'}")


def extract_mxl_measures(
    xml_bytes: bytes,
) -> Tuple[List[MeasureSignature], Dict[str, Any]]:
    """Parse MusicXML into 1-based XML ordinal `MeasureSignature`s."""
    root = _strip_xml_namespaces(ET.fromstring(xml_bytes))
    parts = root.findall("part")
    if not parts:
        return [], {
            "n_parts": 0,
            "n_staves": 0,
            "n_measures": 0,
            "part_measure_counts": [],
            "part_measure_mismatch": False,
            "work_title": "",
        }

    part_measures: List[List[ET.Element]] = [p.findall("measure") for p in parts]
    part_measure_counts = [len(pm) for pm in part_measures]
    part_measure_mismatch = len(set(part_measure_counts)) > 1
    n_measures = max(part_measure_counts) if part_measure_counts else 0
    part_divisions: List[int] = [1] * len(parts)
    n_staves = 0
    for p in parts:
        st = 1
        for st_el in p.findall(".//attributes/staves"):
            if st_el.text and st_el.text.strip().isdigit():
                st = max(st, int(st_el.text.strip()))
        n_staves += st

    work_title = (
        (root.findtext(".//work-title") or "")
        or (root.findtext(".//movement-title") or "")
    ).strip()

    sigs: List[MeasureSignature] = []
    for m_idx in range(n_measures):
        voice_streams: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}
        rhythm_hist: Dict[int, int] = {}
        interval_bigrams: Dict[Tuple[int, int], int] = {}
        total_notes = 0

        for p_idx, p_meas_list in enumerate(part_measures):
            if m_idx >= len(p_meas_list):
                continue
            meas = p_meas_list[m_idx]
            div_el = meas.find("./attributes/divisions")
            if div_el is not None and div_el.text:
                try:
                    part_divisions[p_idx] = max(1, int(float(div_el.text.strip())))
                except ValueError:
                    pass
            div = float(part_divisions[p_idx])

            # Group notes by (staff, voice) maintaining onset order; for chords take highest pitch
            cursor = 0
            last_onset = 0
            by_sv: Dict[str, Dict[int, Tuple[int, int]]] = collections.defaultdict(dict)

            for child in meas:
                tag = child.tag
                if tag == "backup":
                    d_el = child.find("duration")
                    if d_el is not None and d_el.text:
                        try:
                            cursor = max(0, cursor - int(round(float(d_el.text.strip()))))
                        except ValueError:
                            pass
                elif tag == "forward":
                    d_el = child.find("duration")
                    if d_el is not None and d_el.text:
                        try:
                            cursor += int(round(float(d_el.text.strip())))
                        except ValueError:
                            pass
                elif tag == "note":
                    if child.find("grace") is not None:
                        continue
                    is_chord = child.find("chord") is not None
                    onset = last_onset if is_chord else cursor
                    dur_ticks = 0
                    dur_el = child.find("duration")
                    if dur_el is not None and dur_el.text:
                        try:
                            dur_ticks = int(round(float(dur_el.text.strip())))
                        except ValueError:
                            dur_ticks = 0
                    if not is_chord:
                        last_onset = cursor
                        cursor += dur_ticks

                    if child.find("rest") is not None:
                        continue
                    pitch = child.find("pitch")
                    if pitch is None:
                        continue
                    step_el = pitch.find("step")
                    oct_el = pitch.find("octave")
                    if step_el is None or oct_el is None or not step_el.text or not oct_el.text:
                        continue
                    step = step_el.text.strip().upper()
                    if step not in STEP_TO_SEMITONE:
                        continue
                    try:
                        octv = int(oct_el.text.strip())
                    except ValueError:
                        continue
                    alter = 0
                    alter_el = pitch.find("alter")
                    if alter_el is not None and alter_el.text:
                        try:
                            alter = int(round(float(alter_el.text.strip())))
                        except ValueError:
                            alter = 0
                    midi = (octv + 1) * 12 + STEP_TO_SEMITONE[step] + alter
                    dur_b = _quantize_quarters(dur_ticks / div if dur_ticks > 0 else 1.0)
                    rhythm_hist[dur_b] = rhythm_hist.get(dur_b, 0) + 1
                    total_notes += 1

                    staff = (child.findtext("staff") or "1").strip()
                    voice = (child.findtext("voice") or "1").strip()
                    sv_key = f"p{p_idx}_s{staff}_v{voice}"
                    prev = by_sv[sv_key].get(onset)
                    if prev is None or midi > prev[0]:
                        by_sv[sv_key][onset] = (midi, dur_b)

            for sv_key, onset_map in by_sv.items():
                ordered = [onset_map[t] for t in sorted(onset_map)]
                ps = tuple(x[0] for x in ordered)
                ds = tuple(x[1] for x in ordered)
                voice_streams[sv_key] = (ps, ds)
                ivs = _pitches_to_intervals(ps)
                for k, v in _intervals_to_bigrams(ivs).items():
                    interval_bigrams[k] = interval_bigrams.get(k, 0) + v

        # Primary melody stream: first non-empty stream in part/staff/voice order
        mel_p: Tuple[int, ...] = ()
        mel_r: Tuple[int, ...] = ()
        for k in sorted(voice_streams.keys()):
            if voice_streams[k][0]:
                mel_p, mel_r = voice_streams[k]
                break

        sigs.append(
            MeasureSignature(
                measure_ordinal=m_idx + 1,
                melody_pitches=mel_p,
                melody_rhythm=mel_r,
                voice_streams=voice_streams,
                interval_bigrams=interval_bigrams,
                rhythm_hist=rhythm_hist,
                n_notes=total_notes,
            )
        )

    meta = {
        "n_parts": len(parts),
        "n_staves": n_staves,
        "n_measures": n_measures,
        "part_measure_counts": part_measure_counts,
        "part_measure_mismatch": part_measure_mismatch,
        "work_title": work_title,
    }
    return sigs, meta


def parse_bekern_system_signature(bekern_text: str, sys_idx: int = 0) -> SystemSignature:
    """Parse a predicted `v2a` bekern system string into a `SystemSignature`.

    Tracks `<staff>` separators within each measure so multi-staff `voice-1`
    streams are keyed by `(cur_staff, cur_voice)` (`f"s{cur_staff}_{cur_voice}"`)
    instead of interleaving all staves into a single voice stream.
    """
    toks = bekern_text.strip().split()
    n_staves_hdr = 0
    for t in toks:
        if t.startswith("voice-") or t in BAR_TOKENS:
            break
        if t.startswith("clef-"):
            n_staves_hdr += 1
    n_staves = max(1, n_staves_hdr)
    n_measures = 0
    cur_staff = 0
    cur_voice = "voice-1"
    in_body = False
    voice_pitches: Dict[str, List[int]] = collections.defaultdict(list)
    voice_rhythms: Dict[str, List[int]] = collections.defaultdict(list)
    rhythm_hist: Dict[int, int] = {}
    total_notes = 0
    has_events_since_bar = False

    i = 0
    n = len(toks)
    while i < n:
        tok = toks[i]
        if tok in BAR_TOKENS:
            in_body = True
            if has_events_since_bar:
                n_measures += 1
                has_events_since_bar = False
            cur_staff = 0
            cur_voice = "voice-1"
            i += 1
            continue
        if tok == "<staff>":
            if in_body:
                cur_staff += 1
                cur_voice = "voice-1"
            i += 1
            continue
        if tok.startswith("voice-"):
            in_body = True
            cur_voice = tok
            i += 1
            continue
        if tok == "bar-rest":
            in_body = True
            has_events_since_bar = True
            i += 1
            continue
        if tok == "rest":
            in_body = True
            has_events_since_bar = True
            i += 2  # skip duration
            continue

        is_chord = False
        if tok == "chord":
            in_body = True
            is_chord = True
            i += 1
            if i >= n:
                break
            tok = toks[i]

        if tok in DUR_NAME_TO_QUARTERS and i + 2 < n:
            step = toks[i + 1]
            oct_tok = toks[i + 2]
            if step in STEP_TO_SEMITONE and oct_tok.isdigit():
                in_body = True
                quarters = DUR_NAME_TO_QUARTERS[tok]
                octv = int(oct_tok)
                alter = 0
                j = i + 3
                while j < n:
                    nt = toks[j]
                    if nt in ("a1", "a-1", "a2", "a-2"):
                        alter = int(nt[1:])
                        j += 1
                    elif nt == "dot":
                        quarters *= 1.5
                        j += 1
                    elif nt == "dot-dot":
                        quarters *= 1.75
                        j += 1
                    else:
                        break
                midi = (octv + 1) * 12 + STEP_TO_SEMITONE[step] + alter
                dur_b = _quantize_quarters(quarters)
                rhythm_hist[dur_b] = rhythm_hist.get(dur_b, 0) + 1
                total_notes += 1
                has_events_since_bar = True
                sv_key = f"s{cur_staff}_{cur_voice}"
                if is_chord and voice_pitches[sv_key]:
                    # Keep highest pitch at chord onset
                    if midi > voice_pitches[sv_key][-1]:
                        voice_pitches[sv_key][-1] = midi
                else:
                    voice_pitches[sv_key].append(midi)
                    voice_rhythms[sv_key].append(dur_b)
                i = j
                continue
        i += 1

    if has_events_since_bar:
        n_measures += 1
    n_measures = max(1, n_measures)

    voice_streams: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}
    interval_bigrams: Dict[Tuple[int, int], int] = {}
    for vk, ps_list in voice_pitches.items():
        ps = tuple(ps_list)
        rs = tuple(voice_rhythms[vk])
        voice_streams[vk] = (ps, rs)
        ivs = _pitches_to_intervals(ps)
        for k, v in _intervals_to_bigrams(ivs).items():
            interval_bigrams[k] = interval_bigrams.get(k, 0) + v

    # Primary melodic voice: staff 0 voice-1 ("s0_voice-1") if non-empty, else longest voice
    mel_vk = "s0_voice-1" if voice_streams.get("s0_voice-1", ((), ()))[0] else ""
    if not mel_vk and voice_streams:
        mel_vk = max(voice_streams.keys(), key=lambda k: len(voice_streams[k][0]))
    mel_p, mel_r = voice_streams.get(mel_vk, ((), ()))
    mel_ivs = _pitches_to_intervals(mel_p)

    return SystemSignature(
        sys_idx=sys_idx,
        n_measures=n_measures,
        melody_pitches=mel_p,
        melody_intervals=mel_ivs,
        melody_rhythm=mel_r,
        voice_streams=voice_streams,
        interval_bigrams=interval_bigrams,
        rhythm_hist=rhythm_hist,
        n_notes=total_notes,
        n_staves=n_staves,
    )


# ---------------------------------------------------------------------------
# 4. Sequence Similarity & Monotonic DP Alignment
# ---------------------------------------------------------------------------


def lcs_f1(seq_a: Sequence[int], seq_b: Sequence[int]) -> float:
    """Dice/F1-normalized Longest Common Subsequence similarity in [0, 1].

    Uses exact bit-parallel Allison-Dix / Myers Python-int bitmask LCS
    (100% bit-exact with O(m*n) DP, ~30x faster in pure Python).
    """
    na, nb = len(seq_a), len(seq_b)
    if na == 0 or nb == 0:
        return 0.0
    if na < nb:
        short, long_ = seq_a, seq_b
    else:
        short, long_ = seq_b, seq_a
    m = len(short)
    pos_mask: Dict[int, int] = {}
    bit = 1
    for y in short:
        pos_mask[y] = pos_mask.get(y, 0) | bit
        bit <<= 1
    mask = (1 << m) - 1
    s_bits = mask
    for x in long_:
        b_mask = pos_mask.get(x)
        if b_mask:
            u = s_bits & b_mask
            s_bits = ((s_bits + u) | (s_bits ^ u)) & mask
    lcs_len = m - s_bits.bit_count()
    return (2.0 * lcs_len) / float(na + nb)


def cosine_sim(hist_a: Dict[Any, int], hist_b: Dict[Any, int]) -> float:
    if not hist_a or not hist_b:
        return 0.0
    if len(hist_a) > len(hist_b):
        hist_a, hist_b = hist_b, hist_a
    dot = 0.0
    for k, va in hist_a.items():
        vb = hist_b.get(k)
        if vb:
            dot += va * vb
    if dot <= 0.0:
        return 0.0
    na = math.sqrt(sum(v * v for v in hist_a.values()))
    nb = math.sqrt(sum(v * v for v in hist_b.values()))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def _merge_measure_range(
    measures: Sequence[MeasureSignature],
    m_start_1based: int,
    m_end_1based: int,
    range_cache: Optional[
        Dict[
            Tuple[int, int],
            Tuple[
                Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]],
                Dict[Tuple[int, int], int],
                Dict[int, int],
                int,
            ],
        ]
    ] = None,
) -> Tuple[
    Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]],
    Dict[Tuple[int, int], int],
    Dict[int, int],
    int,
]:
    """Concatenate per-voice pitch & rhythm streams across 1-based inclusive `[a, b]`."""
    cache_key = (m_start_1based, m_end_1based)
    if range_cache is not None:
        cached = range_cache.get(cache_key)
        if cached is not None:
            return cached

    vp: Dict[str, List[int]] = collections.defaultdict(list)
    vr: Dict[str, List[int]] = collections.defaultdict(list)
    rhist: Dict[int, int] = {}
    n_notes = 0
    for m in measures[m_start_1based - 1 : m_end_1based]:
        n_notes += m.n_notes
        for k, v in m.rhythm_hist.items():
            rhist[k] = rhist.get(k, 0) + v
        for sv_k, (ps, rs) in m.voice_streams.items():
            vp[sv_k].extend(ps)
            vr[sv_k].extend(rs)

    streams: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}
    bigrams: Dict[Tuple[int, int], int] = {}
    for sv_k, ps_list in vp.items():
        ps = tuple(ps_list)
        rs = tuple(vr[sv_k])
        streams[sv_k] = (ps, rs)
        ivs = _pitches_to_intervals(ps)
        for k, v in _intervals_to_bigrams(ivs).items():
            bigrams[k] = bigrams.get(k, 0) + v
    res = (streams, bigrams, rhist, n_notes)
    if range_cache is not None:
        range_cache[cache_key] = res
    return res


def score_system_to_range(
    sys_sig: SystemSignature,
    measures: Sequence[MeasureSignature],
    m_start_1based: int,
    m_end_1based: int,
    stream_limit: int = 180,
    range_cache: Optional[Dict[Tuple[int, int], Any]] = None,
) -> Tuple[float, float, float, float]:
    """Score `(sys_sig, [m_start, m_end])` -> `(combined, pitch_score, rhythm_score, meas_score)`.

    - `pitch_score`: best order-preserving pitch-interval LCS F1 across matching
      voice pairs (robust to voice/staff permutation), blended lightly with
      interval-bigram cosine similarity (`0.80 * best_lcs + 0.20 * bigram_cos`,
      capped so bigram cosine alone can never lift a bad LCS).
    - `rhythm_score`: quantized rhythm LCS F1 on the best-matched voice pair
      blended with rhythm histogram cosine (`0.65 * r_lcs + 0.35 * r_cos`).
    - `meas_score`: measure-count consistency `1 - |k_pred - k_ref| / max(k_pred, k_ref)`.
    - `combined`: `0.65 * pitch_score + 0.20 * rhythm_score + 0.15 * meas_score`.
    """
    k_ref = m_end_1based - m_start_1based + 1
    k_pred = max(1, sys_sig.n_measures)
    meas_score = 1.0 - min(1.0, abs(k_pred - k_ref) / float(max(k_pred, k_ref)))

    streams, ref_bigrams, ref_rhist, ref_notes = _merge_measure_range(
        measures, m_start_1based, m_end_1based, range_cache=range_cache
    )
    if ref_notes == 0 or sys_sig.n_notes == 0:
        return 0.15 * meas_score, 0.0, 0.0, meas_score

    # Pick top 2 longest predicted voices to compare against candidate digital streams
    pred_voices = sorted(
        [(vk, ps, rs) for vk, (ps, rs) in sys_sig.voice_streams.items() if len(ps) >= 2],
        key=lambda x: len(x[1]),
        reverse=True,
    )[:2]
    if not pred_voices:
        return 0.15 * meas_score, 0.0, 0.0, meas_score

    best_lcs = 0.0
    best_r_lcs = 0.0

    # Compare each top predicted voice against each non-empty digital stream
    ref_voice_items = sorted(
        [(rk, ps, rs) for rk, (ps, rs) in streams.items() if len(ps) >= 2],
        key=lambda x: len(x[1]),
        reverse=True,
    )[:6]

    for _, p_ps, p_rs in pred_voices:
        p_ivs = _pitches_to_intervals(p_ps[:stream_limit])
        if not p_ivs:
            continue
        p_len = len(p_ivs)
        for _, r_ps, r_rs in ref_voice_items:
            r_ivs = _pitches_to_intervals(r_ps[:stream_limit])
            r_len = len(r_ivs)
            if r_len == 0:
                continue
            # Fast upper-bound prune
            ub = (2.0 * min(p_len, r_len)) / float(p_len + r_len)
            if ub <= best_lcs:
                continue
            sim = lcs_f1(p_ivs, r_ivs)
            if sim > best_lcs:
                best_lcs = sim
                best_r_lcs = lcs_f1(p_rs[:stream_limit], r_rs[:stream_limit])

    bg_cos = cosine_sim(sys_sig.interval_bigrams, ref_bigrams)
    pitch_score = 0.80 * best_lcs + 0.20 * bg_cos if best_lcs > 0.0 else 0.0

    r_cos = cosine_sim(sys_sig.rhythm_hist, ref_rhist)
    rhythm_score = 0.65 * best_r_lcs + 0.35 * r_cos

    combined = 0.65 * pitch_score + 0.20 * rhythm_score + 0.15 * meas_score
    return combined, pitch_score, rhythm_score, meas_score


@dataclass
class AlignmentResult:
    """Result of monotonic DP alignment of K systems to M digital measures."""

    measure_ranges: List[List[int]]  # 1-based inclusive [[a0, b0], ...]
    per_system_scores: List[float]
    per_system_pitch_scores: List[float]
    per_system_rhythm_scores: List[float]
    min_sys_score: float
    min_pitch_score: float
    mean_sys_score: float
    dp_margin: float


def align_systems_to_measures(
    systems: Sequence[SystemSignature],
    measures: Sequence[MeasureSignature],
    min_span_ratio: float = 0.45,
    max_span_ratio: float = 1.80,
    min_slack_bars: int = 3,
    top_k_starts: Optional[int] = None,
    range_cache: Optional[Dict[Tuple[int, int], Any]] = None,
) -> Optional[AlignmentResult]:
    """Monotonic non-overlapping contiguous DP alignment of K systems to M measures.

    Constraints enforced by construction:
      - `1 <= m_start[0] <= m_end[0]` (page may start at ANY measure `>= 1`)
      - `m_start[s] == m_end[s-1] + 1` for all `s >= 1` (0 gap, 0 overlap)
      - `m_end[K-1] <= M`
    """
    k_sys = len(systems)
    n_meas = len(measures)
    if k_sys == 0 or n_meas < k_sys:
        return None
    if range_cache is None:
        range_cache = {}

    # Precompute valid span bounds [min_len, max_len] per system
    span_bounds: List[Tuple[int, int]] = []
    for s in systems:
        km = max(1, s.n_measures)
        lo = max(1, min(km - 1, int(math.floor(km * min_span_ratio))))
        hi = max(km + min_slack_bars, int(math.ceil(km * max_span_ratio)))
        lo = max(1, min(lo, n_meas))
        hi = min(hi, n_meas)
        span_bounds.append((lo, hi))

    # Optional fast coarse prefilter for very long scores (> 200 measures)
    allowed_starts: Optional[Set[int]] = None
    if top_k_starts is not None and n_meas > 180:
        s0 = systems[0]
        lo0, hi0 = span_bounds[0]
        est0 = max(lo0, min(hi0, s0.n_measures))
        coarse: List[Tuple[float, int]] = []
        for a in range(1, n_meas - k_sys + 2):
            b = min(n_meas, a + est0 - 1)
            _, bg_m, rh_m, _ = _merge_measure_range(measures, a, b, range_cache=range_cache)
            c_sc = 0.7 * cosine_sim(s0.interval_bigrams, bg_m) + 0.3 * cosine_sim(
                s0.rhythm_hist, rh_m
            )
            coarse.append((c_sc, a))
        coarse.sort(reverse=True)
        allowed_starts = set()
        for _, a in coarse[:top_k_starts]:
            for da in range(-2, 3):
                if 1 <= a + da <= n_meas:
                    allowed_starts.add(a + da)

    # DP table: dp[s][b] = (total_score, min_score, start_a, details)
    # where b is 1-based inclusive end measure of system s
    NEG_INF = -1e9
    dp: List[Dict[int, Tuple[float, float, int, Tuple[float, float, float]]]] = [
        {} for _ in range(k_sys)
    ]

    # System 0: can start at any measure a >= 1
    lo0, hi0 = span_bounds[0]
    rem_min_0 = sum(b[0] for b in span_bounds[1:])
    for a in range(1, n_meas - rem_min_0 + 1):
        if allowed_starts is not None and a not in allowed_starts:
            continue
        max_b = min(n_meas - rem_min_0, a + hi0 - 1)
        for b in range(a + lo0 - 1, max_b + 1):
            comb, p_sc, r_sc, _ = score_system_to_range(
                systems[0], measures, a, b, range_cache=range_cache
            )
            prev_entry = dp[0].get(b)
            if prev_entry is None or comb > prev_entry[0]:
                dp[0][b] = (comb, comb, a, (comb, p_sc, r_sc))

    # Systems 1..K-1: strictly contiguous a = prev_b + 1
    for s in range(1, k_sys):
        if not dp[s - 1]:
            return None
        lo_s, hi_s = span_bounds[s]
        rem_min = sum(b[0] for b in span_bounds[s + 1 :])
        # Prune weak partial states on long scores to stay fast on CPU
        prev_states = sorted(dp[s - 1].items(), key=lambda kv: kv[1][0], reverse=True)
        if len(prev_states) > 90:
            prev_states = prev_states[:90]

        for prev_b, (prev_tot, prev_min, _, _) in prev_states:
            a = prev_b + 1
            if a + lo_s - 1 > n_meas - rem_min:
                continue
            max_b = min(n_meas - rem_min, a + hi_s - 1)
            for b in range(a + lo_s - 1, max_b + 1):
                comb, p_sc, r_sc, _ = score_system_to_range(
                    systems[s], measures, a, b, range_cache=range_cache
                )
                tot = prev_tot + comb
                mn = min(prev_min, comb)
                cur = dp[s].get(b)
                if cur is None or tot > cur[0]:
                    dp[s][b] = (tot, mn, a, (comb, p_sc, r_sc))

    if not dp[k_sys - 1]:
        return None

    # Sort final endings by total score descending
    final_cands = sorted(dp[k_sys - 1].items(), key=lambda kv: kv[1][0], reverse=True)
    best_b, (best_tot, _, _, _) = final_cands[0]

    # Backtrack best alignment
    def _backtrack(end_b: int) -> Tuple[List[List[int]], List[float], List[float], List[float]]:
        ranges: List[List[int]] = []
        s_comb: List[float] = []
        s_pitch: List[float] = []
        s_rhythm: List[float] = []
        cur_b = end_b
        for s in range(k_sys - 1, -1, -1):
            _, _, a, (comb, p_sc, r_sc) = dp[s][cur_b]
            ranges.append([a, cur_b])
            s_comb.append(round(comb, 4))
            s_pitch.append(round(p_sc, 4))
            s_rhythm.append(round(r_sc, 4))
            cur_b = a - 1
        ranges.reverse()
        s_comb.reverse()
        s_pitch.reverse()
        s_rhythm.reverse()
        return ranges, s_comb, s_pitch, s_rhythm

    ranges, s_comb, s_pitch, s_rhythm = _backtrack(best_b)
    best_mean = best_tot / float(k_sys)

    # Margin vs best alternative with distinct start measure (|start - best_start| >= 2)
    second_mean = 0.0
    best_start = ranges[0][0]
    for alt_b, (alt_tot, _, _, _) in final_cands[1:]:
        alt_ranges, _, _, _ = _backtrack(alt_b)
        if abs(alt_ranges[0][0] - best_start) >= 2:
            second_mean = alt_tot / float(k_sys)
            break

    return AlignmentResult(
        measure_ranges=ranges,
        per_system_scores=s_comb,
        per_system_pitch_scores=s_pitch,
        per_system_rhythm_scores=s_rhythm,
        min_sys_score=round(min(s_comb), 4),
        min_pitch_score=round(min(s_pitch), 4),
        mean_sys_score=round(best_mean, 4),
        dp_margin=round(best_mean - second_mean, 4),
    )


# ---------------------------------------------------------------------------
# 5. Native `bekern --full` Slicing & Gate 5.3 Validation
# ---------------------------------------------------------------------------


def validate_gate_5_3(
    sys_texts: Sequence[str],
) -> Tuple[bool, Dict[str, Any], Optional[str]]:
    """Gate 5.3: 0 OOV (746-vocab), dual-head budget <= 3950, BekernFullGrammarState(strict=False)."""
    if not sys_texts:
        return False, {}, "empty_systems"
    if not sys_texts[0].lstrip().startswith("<schema:full>"):
        return False, {}, "s00_missing_schema_full"
    for idx, stxt in enumerate(sys_texts[1:], start=1):
        if "<schema:full>" in stxt:
            return False, {}, f"s{idx:02d}_has_schema_full"

    full_page_text = " <sys> ".join(sys_texts)
    try:
        enc = bf.encode_bekern_full_sequence(full_page_text, add_bos_eos=True)
    except Exception as e:
        return False, {}, f"oov_or_encode_err:{str(e)[:120]}"

    music_ids: List[int] = enc["music_ids"]
    text_spans: List[List[int]] = enc["text_spans"]
    text_span_meta: List[Dict[str, Any]] = enc["text_span_meta"]

    n_music = len(music_ids)
    n_text_bytes = sum(max(0, len(s) - 1) for s in text_spans)
    if n_music > MAX_DUAL_HEAD_TOKENS:
        return False, {"n_music_ids": n_music, "n_text_bytes": n_text_bytes}, f"overflow_music:{n_music}"
    if n_text_bytes > MAX_DUAL_HEAD_TOKENS:
        return False, {"n_music_ids": n_music, "n_text_bytes": n_text_bytes}, f"overflow_text:{n_text_bytes}"

    for sp_ids, meta in zip(text_spans, text_span_meta):
        decoded = bf.decode_text_span_utf8(sp_ids)
        if decoded != meta["text"]:
            return False, {}, f"utf8_roundtrip_mismatch:{meta['text'][:40]!r}"

    fsa = bf.BekernFullGrammarState(strict=False)
    for pos, tid in enumerate(music_ids[1:-1]):
        try:
            fsa.step(tid)
        except Exception as e:
            tok = bf.FULL_ID_TO_TOKEN.get(tid, str(tid))
            return False, {}, f"fsa_err_pos{pos}_tok{tok}:{str(e)[:100]}"

    return True, {"n_music_ids": n_music, "n_text_bytes": n_text_bytes}, None


def export_page_bekerns_full(
    xml_path: pathlib.Path,
    measure_ranges: Sequence[Sequence[int]],
    out_dir: pathlib.Path,
    page_stem: str,
    aser_bin: pathlib.Path = ASER_BIN,
) -> Tuple[Optional[List[pathlib.Path]], Optional[List[str]], Optional[str]]:
    """Run `assembly-serialize bekern --full --measures START..END` per system; strip `<schema:full>` on `s01+`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[pathlib.Path] = []
    texts: List[str] = []

    for s_idx, span in enumerate(measure_ranges):
        m_start, m_end = int(span[0]), int(span[1])
        if m_start < 1 or m_end < m_start:
            return None, None, f"bad_span:{span}"
        sys_stem = f"{page_stem}_s{s_idx:02d}"
        raw_out = out_dir / f"{sys_stem}-bekern.txt"
        final_out = out_dir / f"{sys_stem}.txt"

        r = subprocess.run(
            [
                str(aser_bin),
                "bekern",
                "--full",
                "--input",
                str(xml_path),
                "--out",
                str(out_dir),
                "--measures",
                f"{m_start}..{m_end}",
                "--stem",
                sys_stem,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if r.returncode != 0 or not raw_out.is_file():
            err = (r.stderr or r.stdout or f"rc={r.returncode}").strip().splitlines()
            return None, None, f"aser_bekern_err:{err[-1][:120] if err else r.returncode}"

        txt = raw_out.read_text(encoding="utf-8").strip()
        raw_out.unlink(missing_ok=True)
        if not txt.startswith("<schema:full>"):
            return None, None, f"aser_missing_schema_full:s{s_idx:02d}"

        if s_idx > 0:
            txt = txt[len("<schema:full>") :].lstrip()

        tmp = final_out.with_suffix(".tmp")
        tmp.write_text(txt + "\n", encoding="utf-8")
        os.replace(tmp, final_out)
        paths.append(final_out)
        texts.append(txt)

    if not paths:
        return None, None, "no_systems_exported"
    return paths, texts, None


# ---------------------------------------------------------------------------
# 6. Eyeball Montage Renderer
# ---------------------------------------------------------------------------


def render_eyeball_montage(
    records: Sequence[Dict[str, Any]],
    out_path: pathlib.Path,
    max_cards: int = 12,
) -> pathlib.Path:
    """Render a side-by-side eyeball QA montage (thumbnail + alignment metadata + GT tokens)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cards = list(records[:max_cards])
    if not cards:
        img = Image.new("RGB", (900, 160), (250, 250, 250))
        d = ImageDraw.Draw(img)
        d.text((24, 60), "No pages available for eyeball montage.", fill=(180, 30, 30))
        img.save(out_path)
        return out_path

    card_w, card_h = 1100, 320
    cols = 2 if len(cards) > 1 else 1
    rows = int(math.ceil(len(cards) / float(cols)))
    canvas = Image.new("RGB", (cols * card_w, rows * card_h), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for idx, rec in enumerate(cards):
        r_idx, c_idx = divmod(idx, cols)
        x0, y0 = c_idx * card_w, r_idx * card_h
        status = rec.get("status", "PROMOTED")
        border_col = (24, 140, 60) if status == "PROMOTED" else (180, 60, 40)
        draw.rectangle([x0 + 4, y0 + 4, x0 + card_w - 5, y0 + card_h - 5], fill=(255, 255, 255), outline=border_col, width=3)

        # Thumbnail on left
        img_p = pathlib.Path(rec["image"])
        if img_p.is_file():
            try:
                im = Image.open(img_p).convert("RGB")
                im.thumbnail((360, card_h - 24))
                canvas.paste(im, (x0 + 12, y0 + 12))
            except Exception:
                pass

        tx = x0 + 388
        ty = y0 + 14
        lines = [
            f"[{status}] {pathlib.Path(rec['image']).name}",
            f"Work: {str(rec.get('composer', ''))[:32]} | {str(rec.get('title', ''))[:42]}",
            f"MXL: {pathlib.Path(rec.get('source_mxl', '')).name} (cat={rec.get('catalog_key', '')})",
            f"Ranges (1-based incl): {rec.get('measure_ranges')}",
            f"Scores: min={rec.get('min_sys_score')} (pitch={rec.get('min_pitch_score')}) mean={rec.get('mean_sys_score')} margin={rec.get('dp_margin')}",
            f"Per-sys: {rec.get('per_system_scores')}",
            f"Per-sys pitch: {rec.get('per_system_pitch_scores')}",
        ]
        if rec.get("reject_reason"):
            lines.append(f"Reject: {rec['reject_reason']}")
        if rec.get("sample_gt_tokens"):
            tok_str = str(rec["sample_gt_tokens"])
            lines.append(f"GT s00: {tok_str[:88]}")
            if len(tok_str) > 88:
                lines.append(f"        {tok_str[88:176]}")
        if rec.get("n_music_ids") is not None:
            lines.append(
                f"Gate 5.3: music_ids={rec.get('n_music_ids')}/3950 text_bytes={rec.get('n_text_bytes')}/3950 lm={rec.get('layer_mask')}"
            )

        for ln in lines:
            draw.text((tx, ty), ln, fill=(20, 20, 20), font=font)
            ty += 22

    tmp_p = out_path.with_suffix(".tmp.png")
    canvas.save(tmp_p)
    os.replace(tmp_p, out_path)
    return out_path


# ---------------------------------------------------------------------------
# 7. Main Orchestrator
# ---------------------------------------------------------------------------


def load_candidate_map(
    candidate_files: Sequence[pathlib.Path],
) -> Dict[str, List[Dict[str, Any]]]:
    by_img: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    seen_pairs: Set[Tuple[str, str]] = set()
    for cf in candidate_files:
        if not cf.is_file():
            continue
        for line in cf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            img_key = os.path.normpath(rec["image_path"]).lower()
            sp = os.path.normpath(rec["score_path"])
            pk = (img_key, sp.lower())
            if pk in seen_pairs:
                continue
            seen_pairs.add(pk)
            by_img[img_key].append(rec)
    return by_img


def run_pipeline(
    pseudo_manifest: pathlib.Path = DEFAULT_PSEUDO_MANIFEST,
    candidate_files: Sequence[pathlib.Path] = DEFAULT_CANDIDATES_FILES,
    out_dir: pathlib.Path = DEFAULT_OUT_DIR,
    eyeball_path: pathlib.Path = DEFAULT_EYEBALL_PATH,
    min_sys_score: float = DEFAULT_MIN_SYS_SCORE,
    aser_bin: pathlib.Path = ASER_BIN,
    load_eval_fingerprints: bool = True,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bekerns_dir = out_dir / "bekerns"
    xml_cache_dir = out_dir / "_xml_cache"
    bekerns_dir.mkdir(parents=True, exist_ok=True)
    xml_cache_dir.mkdir(parents=True, exist_ok=True)
    for stale in bekerns_dir.glob("gold_dp_*.txt"):
        stale.unlink(missing_ok=True)

    print(f"[gold-dp] Loading Global EvalBlocklist (fingerprints={load_eval_fingerprints})...")
    blocklist = EvalBlocklist.from_manifests(load_fingerprints=load_eval_fingerprints)
    print(
        f"[gold-dp] EvalBlocklist ready: meta={blocklist.stats['meta_tokens_loaded']}, "
        f"gt_xmls={blocklist.stats['eval_gt_fingerprinted']}, "
        f"ng12={blocklist.stats['eval_ng12_loaded']}, ng10={blocklist.stats['eval_ng10_loaded']}"
    )

    cand_map = load_candidate_map(candidate_files)
    pseudo_rows = [
        json.loads(l)
        for l in pseudo_manifest.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    mscz_commit = get_mscz_rs_commit()

    # Cache parsed MXL measures + XML bytes + sha256 + eval fp status
    mxl_cache: Dict[str, Dict[str, Any]] = {}

    def _get_mxl(score_path_str: str) -> Dict[str, Any]:
        key = os.path.normpath(score_path_str).lower()
        if key in mxl_cache:
            return mxl_cache[key]
        sp = pathlib.Path(score_path_str)
        if not sp.is_file():
            mxl_cache[key] = {"error": f"missing_mxl:{sp.name}"}
            return mxl_cache[key]
        try:
            xml_bytes = read_mxl_xml_bytes(sp, cache_dir=xml_cache_dir)
            sha = hashlib.sha256(xml_bytes).hexdigest()
            fp_hit = blocklist.check_xml_fingerprint(xml_bytes)
            measures, meta = extract_mxl_measures(xml_bytes)
            if meta.get("part_measure_mismatch"):
                mxl_cache[key] = {
                    "error": f"part_measure_mismatch:{meta.get('part_measure_counts')}",
                }
                return mxl_cache[key]
            xml_out = xml_cache_dir / f"{sp.stem}_{sha[:12]}.musicxml"
            if not xml_out.is_file():
                tmp_x = xml_out.with_suffix(".tmp")
                tmp_x.write_bytes(xml_bytes)
                os.replace(tmp_x, xml_out)
            mxl_cache[key] = {
                "error": None,
                "xml_path": xml_out,
                "sha256": sha,
                "fp_hit": fp_hit,
                "measures": measures,
                "meta": meta,
            }
        except Exception as e:
            mxl_cache[key] = {"error": f"parse_mxl_err:{str(e)[:100]}"}
        return mxl_cache[key]

    promoted_rows: List[Dict[str, Any]] = []
    diagnostics: List[Dict[str, Any]] = []
    reject_hist: collections.Counter[str] = collections.Counter()

    for idx, prow in enumerate(pseudo_rows, 1):
        img_str = prow["image"]
        img_path = pathlib.Path(img_str)
        img_key = os.path.normpath(img_str).lower()
        bekern_paths = [pathlib.Path(b) for b in prow.get("bekerns", [])]
        n_sys = len(bekern_paths)
        composer = prow.get("composer", "")
        title = prow.get("title", "")
        archive = prow.get("archive", "")
        license_str = prow.get("license", "")

        diag: Dict[str, Any] = {
            "idx": idx,
            "image": str(img_path),
            "page_stem": img_path.stem,
            "n_systems": n_sys,
            "composer": composer,
            "title": title,
            "archive": archive,
            "license": license_str,
            "status": "REJECTED",
            "reject_reason": None,
        }

        # Gate 1: Commercial-clean archive & license
        if not is_commercial_clean(
            archive,
            license_str,
            digital_license=prow.get("digital_license", ""),
            image_path=str(img_path),
        ):
            diag["reject_reason"] = f"non_commercial_or_blocked_archive:{archive}"
            reject_hist["non_commercial_or_blocked_archive"] += 1
            diagnostics.append(diag)
            continue

        # Gate 2: n_systems >= 2
        if n_sys < 2:
            diag["reject_reason"] = f"too_few_systems:{n_sys}"
            reject_hist["too_few_systems"] += 1
            diagnostics.append(diag)
            continue

        # Gate 3: EvalBlocklist metadata check
        meta_hit = blocklist.check_metadata(img_path.stem, composer, title)
        if meta_hit:
            diag["reject_reason"] = meta_hit
            reject_hist["eval_blocklist_meta"] += 1
            diagnostics.append(diag)
            continue

        # Gate 4: Candidate MXLs
        cands = cand_map.get(img_key, [])
        if not cands:
            diag["reject_reason"] = "no_mxl_candidates"
            reject_hist["no_mxl_candidates"] += 1
            diagnostics.append(diag)
            continue

        # Parse predicted system bekern signatures
        sys_sigs: List[SystemSignature] = []
        missing_b = False
        for s_i, bp in enumerate(bekern_paths):
            if not bp.is_file():
                missing_b = True
                break
            sys_sigs.append(parse_bekern_system_signature(bp.read_text(encoding="utf-8"), s_i))
        if missing_b:
            diag["reject_reason"] = "missing_pred_bekern"
            reject_hist["missing_pred_bekern"] += 1
            diagnostics.append(diag)
            continue

        # Run monotonic DP across all candidate MXLs for this page; keep best
        # Enforce strict staff-count parity (prevents 2-staff arrangement vs 5-staff score poisoning)
        pred_staves_per_sys = sorted(s.n_staves for s in sys_sigs)[len(sys_sigs) // 2]
        diag["pred_staves_per_sys"] = pred_staves_per_sys
        best_cand: Optional[Dict[str, Any]] = None
        best_mxl: Optional[Dict[str, Any]] = None
        best_align: Optional[AlignmentResult] = None
        fp_rejected_any = False
        staff_mismatch_any = False

        for c in cands:
            c_dig_lic = str(c.get("digital_license") or prow.get("digital_license") or "")
            c_score_path = str(c.get("score_path") or "")
            if not is_commercial_clean(
                archive,
                license_str,
                digital_license=c_dig_lic,
                image_path=str(img_path),
                score_path=c_score_path,
            ):
                continue
            mxl_info = _get_mxl(c_score_path)
            if mxl_info.get("error"):
                continue
            if mxl_info.get("fp_hit"):
                fp_rejected_any = True
                continue
            # Also check candidate work metadata against blocklist
            if blocklist.check_metadata(
                c.get("work_id", ""),
                c.get("catalog_key", ""),
                mxl_info["meta"].get("work_title", ""),
            ):
                fp_rejected_any = True
                continue
            if int(mxl_info["meta"].get("n_staves", 0)) != pred_staves_per_sys:
                staff_mismatch_any = True
                continue

            aln = align_systems_to_measures(
                sys_sigs,
                mxl_info["measures"],
                top_k_starts=40 if len(mxl_info["measures"]) > 200 else None,
                range_cache=mxl_info.setdefault("_range_cache", {}),
            )
            if aln is None:
                continue
            if best_align is None or (aln.min_sys_score, aln.mean_sys_score) > (
                best_align.min_sys_score,
                best_align.mean_sys_score,
            ):
                best_align = aln
                best_cand = c
                best_mxl = mxl_info

        if best_align is None or best_cand is None or best_mxl is None:
            if fp_rejected_any:
                reason = "eval_blocklist_fp"
            elif staff_mismatch_any:
                reason = "staff_count_mismatch"
            else:
                reason = "dp_no_feasible_alignment"
            diag["reject_reason"] = reason
            reject_hist[reason] += 1
            diagnostics.append(diag)
            continue

        diag.update(
            {
                "source_mxl": best_cand["score_path"],
                "work_id": best_cand.get("work_id", ""),
                "catalog_key": best_cand.get("catalog_key", ""),
                "measure_ranges": best_align.measure_ranges,
                "per_system_scores": best_align.per_system_scores,
                "per_system_pitch_scores": best_align.per_system_pitch_scores,
                "min_sys_score": best_align.min_sys_score,
                "min_pitch_score": best_align.min_pitch_score,
                "mean_sys_score": best_align.mean_sys_score,
                "dp_margin": best_align.dp_margin,
            }
        )

        # Gate 5: Strict score gate (min_sys_score >= 0.72 AND min_pitch_score >= 0.72)
        if best_align.min_sys_score < min_sys_score or best_align.min_pitch_score < min_sys_score:
            if best_align.min_sys_score < min_sys_score:
                diag["reject_reason"] = f"low_min_sys_score:{best_align.min_sys_score:.4f}<{min_sys_score}"
                reject_hist["low_min_sys_score"] += 1
            else:
                diag["reject_reason"] = f"low_min_pitch_score:{best_align.min_pitch_score:.4f}<{min_sys_score}"
                reject_hist["low_min_pitch_score"] += 1
            diagnostics.append(diag)
            print(
                f"  [{idx:02d}/{len(pseudo_rows)}] REJECT {img_path.name:36s} "
                f"min={best_align.min_sys_score:.3f} pitch={best_align.min_pitch_score:.3f} "
                f"mean={best_align.mean_sys_score:.3f} ranges={best_align.measure_ranges}"
            )
            continue

        # Gate 6: Export ground-truth digital `bekern --full` via assembly-serialize.exe
        page_stem = f"gold_dp_{img_path.stem}"
        gt_paths, gt_texts, exp_err = export_page_bekerns_full(
            xml_path=best_mxl["xml_path"],
            measure_ranges=best_align.measure_ranges,
            out_dir=bekerns_dir,
            page_stem=page_stem,
            aser_bin=aser_bin,
        )
        if exp_err or not gt_paths or not gt_texts:
            diag["reject_reason"] = f"export_err:{exp_err}"
            reject_hist["export_err"] += 1
            diagnostics.append(diag)
            continue

        # Gate 7: Gate 5.3 validation (0 OOV, <= 3950 dual-head, FSA strict=False)
        ok_53, g53_meta, g53_err = validate_gate_5_3(gt_texts)
        if not ok_53:
            for gp in gt_paths:
                gp.unlink(missing_ok=True)
            diag["reject_reason"] = f"gate_5_3_fail:{g53_err}"
            reject_hist["gate_5_3_fail"] += 1
            diagnostics.append(diag)
            continue

        # PROMOTED!
        rec: Dict[str, Any] = {
            "page_stem": page_stem,
            "image": str(img_path).replace("\\", "/"),
            "bekerns": [str(p).replace("\\", "/") for p in gt_paths],
            "domain": "real_hw",
            "source": "gold_dp_bekern_v1",
            "bekern_version": "full",
            "layer_mask": 14,  # L0+L1+L2 supervised; Layer-3 masked off for archival HW safety
            "n_systems": n_sys,
            "n_measures_gt": sum(b - a + 1 for a, b in best_align.measure_ranges),
            "n_staves_mxl": best_mxl["meta"]["n_staves"],
            "n_music_ids": g53_meta["n_music_ids"],
            "n_text_bytes": g53_meta["n_text_bytes"],
            "source_mxl": str(best_cand["score_path"]).replace("\\", "/"),
            "work_id": best_cand.get("work_id", ""),
            "canonical_xml_sha256": best_mxl["sha256"],
            "measure_ranges": best_align.measure_ranges,
            "measure_range_indexing": "xml_ordinal_1based_inclusive",
            "per_system_scores": best_align.per_system_scores,
            "per_system_pitch_scores": best_align.per_system_pitch_scores,
            "min_sys_score": best_align.min_sys_score,
            "min_pitch_score": best_align.min_pitch_score,
            "mean_sys_score": best_align.mean_sys_score,
            "dp_margin": best_align.dp_margin,
            "composer": composer,
            "title": title,
            "catalog_key": best_cand.get("catalog_key", ""),
            "rism_id": best_cand.get("rism_id", ""),
            "archive": archive,
            "license": license_str,
            "iiif_manifest": best_cand.get("iiif_manifest", ""),
            "mscz_rs_commit": mscz_commit,
        }
        promoted_rows.append(rec)

        diag["status"] = "PROMOTED"
        diag["reject_reason"] = None
        diag["n_music_ids"] = g53_meta["n_music_ids"]
        diag["n_text_bytes"] = g53_meta["n_text_bytes"]
        diag["layer_mask"] = 14
        diag["sample_gt_tokens"] = gt_texts[0][:180]
        diagnostics.append(diag)
        print(
            f"  [{idx:02d}/{len(pseudo_rows)}] PROMOTED {img_path.name:34s} "
            f"min={best_align.min_sys_score:.3f} pitch={best_align.min_pitch_score:.3f} "
            f"mean={best_align.mean_sys_score:.3f} ranges={best_align.measure_ranges} "
            f"toks={g53_meta['n_music_ids']}/{g53_meta['n_text_bytes']}"
        )

    # Write manifest_gold_dp.jsonl
    manifest_out = out_dir / "manifest_gold_dp.jsonl"
    tmp_m = manifest_out.with_suffix(".tmp")
    with tmp_m.open("w", encoding="utf-8") as f:
        for rec in promoted_rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp_m, manifest_out)

    # Write summary.json
    summary = {
        "total_input_pages": len(pseudo_rows),
        "promoted_count": len(promoted_rows),
        "rejected_count": len(pseudo_rows) - len(promoted_rows),
        "min_sys_score_threshold": min_sys_score,
        "rejection_histogram": dict(reject_hist),
        "eval_blocklist_stats": dict(blocklist.stats),
        "mscz_rs_commit": mscz_commit,
        "manifest_path": str(manifest_out),
        "eyeball_montage_path": str(eyeball_path),
        "per_page": diagnostics,
    }
    summary_out = out_dir / "summary.json"
    tmp_s = summary_out.with_suffix(".tmp")
    tmp_s.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_s, summary_out)

    # Render eyeball montage: all promoted pages + top near-misses if promoted < 8
    montage_cards: List[Dict[str, Any]] = [
        d for d in diagnostics if d["status"] == "PROMOTED"
    ]
    if len(montage_cards) < 8:
        near = sorted(
            [d for d in diagnostics if d["status"] != "PROMOTED" and d.get("min_sys_score") is not None],
            key=lambda x: (x.get("min_sys_score", 0.0), x.get("mean_sys_score", 0.0)),
            reverse=True,
        )
        montage_cards.extend(near[: max(0, 8 - len(montage_cards))])
    render_eyeball_montage(montage_cards, eyeball_path, max_cards=max(8, len(promoted_rows)))

    print(
        f"[gold-dp] DONE: promoted={len(promoted_rows)}/{len(pseudo_rows)}, "
        f"rejections={dict(reject_hist)}"
    )
    print(f"[gold-dp] Manifest: {manifest_out}")
    print(f"[gold-dp] Summary:  {summary_out}")
    print(f"[gold-dp] Montage:  {eyeball_path}")
    return summary


def load_ranked_candidates(
    ranked_path: pathlib.Path,
) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """Load `gold_candidates_ranked.jsonl` grouped by normalized manuscript page path.

    Returns:
      - `by_img`: mapping `norm_image_path -> list[candidate_row]` sorted by `tier_sort_key`
      - `all_rows`: raw list of parsed rows
    """
    by_img: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    all_rows: List[Dict[str, Any]] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    if not ranked_path.is_file():
        return by_img, all_rows

    for line in ranked_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        all_rows.append(rec)
        img_p = rec.get("manuscript_page_path") or rec.get("image_path") or ""
        score_p = rec.get("matched_digital_score_path") or rec.get("work_source_path") or rec.get("score_path") or ""
        if not img_p:
            continue
        img_key = os.path.normpath(img_p).lower()
        sp_norm = os.path.normpath(score_p).lower() if score_p else ""
        pk = (img_key, sp_norm)
        if pk in seen_pairs:
            continue
        seen_pairs.add(pk)
        # Normalize keys so downstream aligner works uniformly with ranked & legacy candidates
        norm_rec = dict(rec)
        norm_rec["image_path"] = img_p
        norm_rec["score_path"] = score_p
        norm_rec["is_xml_parseable"] = (
            bool(rec.get("is_file_on_disk"))
            and bool(score_p)
            and pathlib.Path(score_p).suffix.lower() in XML_SCORE_EXTS
            and os.path.isfile(score_p)
        )
        by_img[img_key].append(norm_rec)

    for k in by_img:
        by_img[k].sort(key=tier_sort_key)
    return by_img, all_rows


def load_pooled_pseudo_manifests(
    manifest_paths: Sequence[pathlib.Path],
) -> Dict[str, Dict[str, Any]]:
    """Pool multiple pseudolabel manifests, deduplicating by normalized image path.

    Keeps the highest-confidence decode per image path using
    `(ckpt_step, mtp_acc, mean_token_logprob)`.
    """
    best_by_img: Dict[str, Tuple[Tuple[int, float, float], Dict[str, Any]]] = {}
    for mp in manifest_paths:
        if not mp.is_file():
            continue
        src_name = mp.parent.name
        for line in mp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            img = rec.get("image") or ""
            if not img:
                continue
            key = os.path.normpath(img).lower()
            rank = (
                int(rec.get("ckpt_step") or 0),
                float(rec.get("mtp_acc") or 0.0),
                float(rec.get("mean_token_logprob") or -999.0),
            )
            if key not in best_by_img or rank > best_by_img[key][0]:
                enriched = dict(rec)
                enriched["_pseudo_manifest_source"] = src_name
                best_by_img[key] = (rank, enriched)
    return {k: v[1] for k, v in best_by_img.items()}


def run_ranked_pipeline(
    ranked_candidates_path: pathlib.Path,
    pseudo_manifests: Sequence[pathlib.Path] = DEFAULT_PSEUDO_MANIFESTS_ALL7,
    out_dir: pathlib.Path = pathlib.Path(r"D:\tmp\hw_scale_100x\gold_dp_ranked"),
    eyeball_path: pathlib.Path = pathlib.Path(r"D:\tmp\hw_scale_100x\gold_dp_ranked_eyeball.png"),
    min_sys_score: float = DEFAULT_MIN_SYS_SCORE,
    aser_bin: pathlib.Path = ASER_BIN,
    photo_degrade_bin: pathlib.Path = PHOTO_DEGRADE_BIN,
    load_eval_fingerprints: bool = True,
    max_per_work: int = 12,
    max_per_composer: int = 40,
    max_composer_frac: float = 0.15,
    min_pool_for_frac_cap: int = 20,
    generate_photo_variants: bool = True,
    allow_vetted_pd_archives: bool = False,
) -> Dict[str, Any]:
    """Run monotonic DP GOLD alignment on `gold_candidates_ranked.jsonl` against pooled pseudolabels.

    Processes pages in strict priority order:
      `T4_string_quartet -> T5_vocal_piano_lieder -> T3_keyboard_piano -> T_other_multistaff`.
    Also writes `unlabelled_priority_queue.jsonl` of remaining `is_file_on_disk=true`
    manuscript pages sorted by priority tier & rank for GPU/Colab decoding.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    bekerns_dir = out_dir / "bekerns"
    xml_cache_dir = out_dir / "_xml_cache"
    bekerns_dir.mkdir(parents=True, exist_ok=True)
    xml_cache_dir.mkdir(parents=True, exist_ok=True)
    for stale in bekerns_dir.glob("gold_dp_*.txt"):
        stale.unlink(missing_ok=True)

    print(f"[gold-dp-ranked] Loading Global EvalBlocklist (fingerprints={load_eval_fingerprints})...")
    blocklist = EvalBlocklist.from_manifests(load_fingerprints=load_eval_fingerprints)
    print(
        f"[gold-dp-ranked] EvalBlocklist ready: meta={blocklist.stats['meta_tokens_loaded']}, "
        f"gt_xmls={blocklist.stats['eval_gt_fingerprinted']}, "
        f"ng12={blocklist.stats['eval_ng12_loaded']}, ng10={blocklist.stats['eval_ng10_loaded']}"
    )

    ranked_by_img, all_ranked_rows = load_ranked_candidates(ranked_candidates_path)
    pseudo_by_img = load_pooled_pseudo_manifests(pseudo_manifests)
    mscz_commit = get_mscz_rs_commit()

    # Partition ranked unique pages into (a) already decoded vs (b) unlabelled queue
    overlap_keys = sorted(
        set(ranked_by_img.keys()) & set(pseudo_by_img.keys()),
        key=lambda k: tier_sort_key(ranked_by_img[k][0]),
    )
    unlabelled_keys = sorted(
        set(ranked_by_img.keys()) - set(pseudo_by_img.keys()),
        key=lambda k: tier_sort_key(ranked_by_img[k][0]),
    )

    # Emit unlabelled_priority_queue.jsonl (remaining is_file_on_disk=true pages, sorted by priority)
    queue_rows: List[Dict[str, Any]] = []
    queue_tier_counts: collections.Counter[str] = collections.Counter()
    queue_xml_count = 0
    queue_rejected_license = 0
    queue_rejected_eval = 0
    for k in unlabelled_keys:
        cands = ranked_by_img[k]
        on_disk_cands = [c for c in cands if c.get("is_file_on_disk")]
        if not on_disk_cands:
            continue
        clean_cands: List[Dict[str, Any]] = []
        saw_lic_reject = False
        saw_eval_reject = False
        for c in on_disk_cands:
            if not is_commercial_clean(
                str(c.get("archive_source", "")),
                str(c.get("manuscript_license", "")),
                str(c.get("digital_license", "")),
                image_path=str(c.get("image_path", "")),
                score_path=str(c.get("score_path", "")),
                allow_vetted_pd_archives=allow_vetted_pd_archives,
            ):
                saw_lic_reject = True
                continue
            if blocklist.check_metadata(
                str(c.get("rism_id", "")),
                str(c.get("composer", "")),
                str(c.get("title", "")),
                str(c.get("catalog_key", "")),
                str(c.get("image_path", "")),
                str(c.get("score_path", "")),
            ) is not None:
                saw_eval_reject = True
                continue
            clean_cands.append(c)
        if not clean_cands:
            if saw_eval_reject:
                queue_rejected_eval += 1
            elif saw_lic_reject:
                queue_rejected_license += 1
            continue
        top = clean_cands[0]
        img_p = top["image_path"]
        if not os.path.isfile(img_p):
            continue
        has_xml = any(c.get("is_xml_parseable") for c in clean_cands)
        if has_xml:
            queue_xml_count += 1
        tier = str(top.get("priority_tier") or "T_other_multistaff")
        queue_tier_counts[tier] += 1
        queue_rows.append(
            {
                "image": img_p,
                "rism_id": top.get("rism_id", ""),
                "archive_source": top.get("archive_source", ""),
                "composer": top.get("composer", ""),
                "title": top.get("title", ""),
                "catalog_key": top.get("catalog_key", ""),
                "priority_tier": tier,
                "priority_rank": int(top.get("priority_rank") or 999999),
                "match_confidence": float(top.get("match_confidence") or 0.0),
                "work_n_staves": top.get("work_n_staves"),
                "ms_n_staves": top.get("ms_n_staves"),
                "has_xml_score": has_xml,
                "n_on_disk_scores": len(clean_cands),
                "top_score_path": top.get("score_path", ""),
                "manuscript_license": top.get("manuscript_license", ""),
                "digital_license": top.get("digital_license", ""),
            }
        )

    # Apply VARIANCE.md §7 <= 15% per-composer cap to the GPU decode priority queue
    queue_rows, queue_cap_stats = cap_rows_by_composer_frac(
        queue_rows,
        max_composer_frac=max_composer_frac,
        min_pool_for_frac_cap=min_pool_for_frac_cap,
    )
    queue_tier_counts = collections.Counter(str(r.get("priority_tier") or "T_other_multistaff") for r in queue_rows)
    queue_xml_count = sum(1 for r in queue_rows if r.get("has_xml_score"))

    queue_out = out_dir / "unlabelled_priority_queue.jsonl"
    tmp_q = queue_out.with_suffix(".tmp")
    with tmp_q.open("w", encoding="utf-8") as fq:
        for qr in queue_rows:
            fq.write(json.dumps(qr, ensure_ascii=False) + "\n")
    os.replace(tmp_q, queue_out)
    print(
        f"[gold-dp-ranked] Ranked pages={len(ranked_by_img)}, pooled_pseudo={len(pseudo_by_img)}, "
        f"overlap={len(overlap_keys)}, unlabelled_on_disk_queue={len(queue_rows)} "
        f"(dropped_composer_cap={queue_cap_stats['dropped_count']}, "
        f"top_composer={queue_cap_stats['top_composer']}:{queue_cap_stats['top_composer_frac']:.3f}, "
        f"with_xml={queue_xml_count}, tiers={dict(queue_tier_counts)})"
    )

    # Cache parsed MXL/MusicXML measures
    mxl_cache: Dict[str, Dict[str, Any]] = {}

    def _get_mxl(score_path_str: str) -> Dict[str, Any]:
        key = os.path.normpath(score_path_str).lower()
        if key in mxl_cache:
            return mxl_cache[key]
        sp = pathlib.Path(score_path_str)
        if not sp.is_file():
            mxl_cache[key] = {"error": f"missing_score:{sp.name}"}
            return mxl_cache[key]
        if sp.suffix.lower() not in XML_SCORE_EXTS:
            mxl_cache[key] = {"error": f"non_xml_ext:{sp.suffix.lower()}"}
            return mxl_cache[key]
        try:
            xml_bytes = read_mxl_xml_bytes(sp, cache_dir=xml_cache_dir)
            sha = hashlib.sha256(xml_bytes).hexdigest()
            fp_hit = blocklist.check_xml_fingerprint(xml_bytes)
            measures, meta = extract_mxl_measures(xml_bytes)
            if meta.get("part_measure_mismatch"):
                mxl_cache[key] = {
                    "error": f"part_measure_mismatch:{meta.get('part_measure_counts')}",
                }
                return mxl_cache[key]
            xml_out = xml_cache_dir / f"{sp.stem}_{sha[:12]}.musicxml"
            if not xml_out.is_file():
                tmp_x = xml_out.with_suffix(".tmp")
                tmp_x.write_bytes(xml_bytes)
                os.replace(tmp_x, xml_out)
            mxl_cache[key] = {
                "error": None,
                "xml_path": xml_out,
                "sha256": sha,
                "fp_hit": fp_hit,
                "measures": measures,
                "meta": meta,
            }
        except Exception as e:
            mxl_cache[key] = {"error": f"parse_xml_err:{str(e)[:100]}"}
        return mxl_cache[key]

    promoted_rows: List[Dict[str, Any]] = []
    seen_promoted_dedup: Set[Tuple[str, str]] = set()
    work_counts: collections.Counter[str] = collections.Counter()
    composer_counts: collections.Counter[str] = collections.Counter()
    diagnostics: List[Dict[str, Any]] = []
    reject_hist: collections.Counter[str] = collections.Counter()

    for idx, img_key in enumerate(overlap_keys, 1):
        prow = pseudo_by_img[img_key]
        cands = ranked_by_img[img_key]
        top_c = cands[0]
        img_str = prow["image"]
        img_path = pathlib.Path(img_str)
        bekern_paths = [pathlib.Path(b) for b in prow.get("bekerns", [])]
        n_sys = len(bekern_paths)
        composer = prow.get("composer") or top_c.get("composer", "")
        title = prow.get("title") or top_c.get("title", "")
        archive = prow.get("archive") or top_c.get("archive_source", "")
        license_str = prow.get("license") or top_c.get("manuscript_license", "")
        digital_lic = top_c.get("digital_license", "")
        tier = str(top_c.get("priority_tier") or "T_other_multistaff")

        diag: Dict[str, Any] = {
            "idx": idx,
            "image": str(img_path),
            "page_stem": img_path.stem,
            "priority_tier": tier,
            "priority_rank": top_c.get("priority_rank"),
            "pseudo_source": prow.get("_pseudo_manifest_source", ""),
            "n_systems": n_sys,
            "composer": composer,
            "title": title,
            "archive": archive,
            "license": license_str,
            "status": "REJECTED",
            "reject_reason": None,
        }

        if not is_commercial_clean(
            archive,
            license_str,
            digital_lic,
            str(img_path),
            allow_vetted_pd_archives=allow_vetted_pd_archives,
        ):
            diag["reject_reason"] = f"non_commercial_or_blocked_archive:{archive}"
            reject_hist["non_commercial_or_blocked_archive"] += 1
            diagnostics.append(diag)
            continue

        if n_sys < 2:
            diag["reject_reason"] = f"too_few_systems:{n_sys}"
            reject_hist["too_few_systems"] += 1
            diagnostics.append(diag)
            continue

        meta_hit = blocklist.check_metadata(img_path.stem, img_path.parent.name, composer, title)
        if meta_hit:
            diag["reject_reason"] = meta_hit
            reject_hist["eval_blocklist_meta"] += 1
            diagnostics.append(diag)
            continue

        xml_cands = [c for c in cands if c.get("is_xml_parseable")]
        if not xml_cands:
            diag["reject_reason"] = "no_on_disk_xml_candidates"
            reject_hist["no_on_disk_xml_candidates"] += 1
            diagnostics.append(diag)
            continue

        sys_sigs: List[SystemSignature] = []
        missing_b = False
        for s_i, bp in enumerate(bekern_paths):
            if not bp.is_file():
                missing_b = True
                break
            sys_sigs.append(parse_bekern_system_signature(bp.read_text(encoding="utf-8"), s_i))
        if missing_b:
            diag["reject_reason"] = "missing_pred_bekern"
            reject_hist["missing_pred_bekern"] += 1
            diagnostics.append(diag)
            continue

        pred_staves_per_sys = sorted(s.n_staves for s in sys_sigs)[len(sys_sigs) // 2]
        diag["pred_staves_per_sys"] = pred_staves_per_sys
        best_cand: Optional[Dict[str, Any]] = None
        best_mxl: Optional[Dict[str, Any]] = None
        best_align: Optional[AlignmentResult] = None
        fp_rejected_any = False
        staff_mismatch_any = False

        for c in xml_cands:
            c_arch = str(c.get("archive_source") or archive)
            c_lic = str(c.get("manuscript_license") or license_str)
            c_dig_lic = str(c.get("digital_license") or "")
            c_score_path = str(c.get("score_path") or "")
            if not is_commercial_clean(
                c_arch,
                c_lic,
                digital_license=c_dig_lic,
                image_path=str(img_path),
                score_path=c_score_path,
                allow_vetted_pd_archives=allow_vetted_pd_archives,
            ):
                continue
            mxl_info = _get_mxl(c_score_path)
            if mxl_info.get("error"):
                continue
            if mxl_info.get("fp_hit"):
                fp_rejected_any = True
                continue
            if blocklist.check_metadata(
                c.get("work_id", ""),
                c.get("catalog_key", ""),
                mxl_info["meta"].get("work_title", ""),
            ):
                fp_rejected_any = True
                continue
            if int(mxl_info["meta"].get("n_staves", 0)) != pred_staves_per_sys:
                staff_mismatch_any = True
                continue

            aln = align_systems_to_measures(
                sys_sigs,
                mxl_info["measures"],
                top_k_starts=40 if len(mxl_info["measures"]) > 200 else None,
                range_cache=mxl_info.setdefault("_range_cache", {}),
            )
            if aln is None:
                continue
            if best_align is None or (aln.min_sys_score, aln.mean_sys_score) > (
                best_align.min_sys_score,
                best_align.mean_sys_score,
            ):
                best_align = aln
                best_cand = c
                best_mxl = mxl_info

        if best_align is None or best_cand is None or best_mxl is None:
            if fp_rejected_any:
                reason = "eval_blocklist_fp"
            elif staff_mismatch_any:
                reason = "staff_count_mismatch"
            else:
                reason = "dp_no_feasible_alignment"
            diag["reject_reason"] = reason
            reject_hist[reason] += 1
            diagnostics.append(diag)
            continue

        diag.update(
            {
                "source_mxl": best_cand["score_path"],
                "work_id": best_cand.get("work_id", ""),
                "catalog_key": best_cand.get("catalog_key", ""),
                "measure_ranges": best_align.measure_ranges,
                "per_system_scores": best_align.per_system_scores,
                "per_system_pitch_scores": best_align.per_system_pitch_scores,
                "min_sys_score": best_align.min_sys_score,
                "min_pitch_score": best_align.min_pitch_score,
                "mean_sys_score": best_align.mean_sys_score,
                "dp_margin": best_align.dp_margin,
            }
        )

        if best_align.min_sys_score < min_sys_score or best_align.min_pitch_score < min_sys_score:
            if best_align.min_sys_score < min_sys_score:
                diag["reject_reason"] = f"low_min_sys_score:{best_align.min_sys_score:.4f}<{min_sys_score}"
                reject_hist["low_min_sys_score"] += 1
            else:
                diag["reject_reason"] = f"low_min_pitch_score:{best_align.min_pitch_score:.4f}<{min_sys_score}"
                reject_hist["low_min_pitch_score"] += 1
            diagnostics.append(diag)
            print(
                f"  [{idx:02d}/{len(overlap_keys)}] REJECT [{tier[:10]}] {img_path.parent.name}/{img_path.name} "
                f"min={best_align.min_sys_score:.3f} pitch={best_align.min_pitch_score:.3f} "
                f"mean={best_align.mean_sys_score:.3f} ranges={best_align.measure_ranges}"
            )
            continue

        # Deduplicate identical underlying (work XML sha, measure_ranges) across duplicate archive copies
        dedup_k = (best_mxl["sha256"], json.dumps(best_align.measure_ranges))
        if dedup_k in seen_promoted_dedup:
            diag["reject_reason"] = "duplicate_promoted_canvas"
            reject_hist["duplicate_promoted_canvas"] += 1
            diagnostics.append(diag)
            continue

        # VARIANCE.md §1, §4.6 diversity caps: --max-per-work & --max-per-composer
        work_key = best_cand.get("work_id") or best_mxl["sha256"][:16]
        comp_key = canonical_composer_key(composer, title, str(img_path))
        if max_per_work > 0 and work_counts[work_key] >= max_per_work:
            diag["reject_reason"] = f"diversity_cap_work:{work_key}:{max_per_work}"
            reject_hist["diversity_cap_work"] += 1
            diagnostics.append(diag)
            continue
        if max_per_composer > 0 and composer_counts[comp_key] >= max_per_composer:
            diag["reject_reason"] = f"diversity_cap_composer:{comp_key}:{max_per_composer}"
            reject_hist["diversity_cap_composer"] += 1
            diagnostics.append(diag)
            continue

        path_hash = hashlib.sha1(img_key.encode("utf-8")).hexdigest()[:8]
        safe_parent = re.sub(r"[^a-zA-Z0-9_-]+", "_", img_path.parent.name)[:28]
        safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", img_path.stem)[:32]
        page_stem = f"gold_dp_{safe_parent}_{safe_stem}_{path_hash}"

        gt_paths, gt_texts, exp_err = export_page_bekerns_full(
            xml_path=best_mxl["xml_path"],
            measure_ranges=best_align.measure_ranges,
            out_dir=bekerns_dir,
            page_stem=page_stem,
            aser_bin=aser_bin,
        )
        if exp_err or not gt_paths or not gt_texts:
            diag["reject_reason"] = f"export_err:{exp_err}"
            reject_hist["export_err"] += 1
            diagnostics.append(diag)
            continue

        ok_53, g53_meta, g53_err = validate_gate_5_3(gt_texts)
        if not ok_53:
            for gp in gt_paths:
                gp.unlink(missing_ok=True)
            diag["reject_reason"] = f"gate_5_3_fail:{g53_err}"
            reject_hist["gate_5_3_fail"] += 1
            diagnostics.append(diag)
            continue

        seen_promoted_dedup.add(dedup_k)
        work_counts[work_key] += 1
        composer_counts[comp_key] += 1

        era_bucket = classify_era_bucket(composer, title, str(img_path))
        style_bucket, purpose_bucket = classify_style_and_purpose(
            tier, composer, title, best_mxl["meta"]["n_staves"], str(img_path)
        )
        orientation, img_w, img_h = detect_orientation(img_path)

        rec: Dict[str, Any] = {
            "page_stem": page_stem,
            "image": str(img_path).replace("\\", "/"),
            "bekerns": [str(p).replace("\\", "/") for p in gt_paths],
            "domain": "real_hw",
            "source": "gold_dp_bekern_ranked_v1",
            "priority_tier": tier,
            "instrumentation_tier": tier,
            "priority_rank": top_c.get("priority_rank"),
            "era_bucket": era_bucket,
            "style_bucket": style_bucket,
            "purpose_bucket": purpose_bucket,
            "orientation": orientation,
            "width": img_w,
            "height": img_h,
            "degraded": False,
            "photo_ready": False,
            "bekern_version": "full",
            "layer_mask": 14,
            "n_systems": n_sys,
            "n_measures_gt": sum(b - a + 1 for a, b in best_align.measure_ranges),
            "n_staves_mxl": best_mxl["meta"]["n_staves"],
            "n_music_ids": g53_meta["n_music_ids"],
            "n_text_bytes": g53_meta["n_text_bytes"],
            "source_mxl": str(best_cand["score_path"]).replace("\\", "/"),
            "work_id": best_cand.get("work_id", ""),
            "canonical_xml_sha256": best_mxl["sha256"],
            "measure_ranges": best_align.measure_ranges,
            "measure_range_indexing": "xml_ordinal_1based_inclusive",
            "per_system_scores": best_align.per_system_scores,
            "per_system_pitch_scores": best_align.per_system_pitch_scores,
            "min_sys_score": best_align.min_sys_score,
            "min_pitch_score": best_align.min_pitch_score,
            "mean_sys_score": best_align.mean_sys_score,
            "dp_margin": best_align.dp_margin,
            "composer": composer,
            "composer_key": comp_key,
            "title": title,
            "catalog_key": best_cand.get("catalog_key", ""),
            "rism_id": best_cand.get("rism_id", ""),
            "archive": archive,
            "license": license_str,
            "digital_license": str(best_cand.get("digital_license") or ""),
            "pseudo_manifest_source": prow.get("_pseudo_manifest_source", ""),
            "mscz_rs_commit": mscz_commit,
        }
        promoted_rows.append(rec)

        diag["status"] = "PROMOTED"
        diag["reject_reason"] = None
        diag["n_music_ids"] = g53_meta["n_music_ids"]
        diag["n_text_bytes"] = g53_meta["n_text_bytes"]
        diag["layer_mask"] = 14
        diag["era_bucket"] = era_bucket
        diag["style_bucket"] = style_bucket
        diag["purpose_bucket"] = purpose_bucket
        diag["orientation"] = orientation
        diag["sample_gt_tokens"] = gt_texts[0][:180]
        diagnostics.append(diag)
        print(
            f"  [{idx:02d}/{len(overlap_keys)}] PROMOTED [{tier[:10]}] {img_path.parent.name}/{img_path.name} "
            f"min={best_align.min_sys_score:.3f} pitch={best_align.min_pitch_score:.3f} "
            f"mean={best_align.mean_sys_score:.3f} era={era_bucket} style={style_bucket} "
            f"ranges={best_align.measure_ranges} toks={g53_meta['n_music_ids']}/{g53_meta['n_text_bytes']}"
        )

    # Enforce VARIANCE.md §7 <= 15% per-composer fraction cap on promoted pool when >= min_pool_for_frac_cap
    promoted_rows, promoted_cap_stats = cap_rows_by_composer_frac(
        promoted_rows,
        max_composer_frac=max_composer_frac,
        min_pool_for_frac_cap=min_pool_for_frac_cap,
    )

    # VARIANCE.md §3.1: 65/35 photo/clean parity via photo-degrade.exe --cpu
    if generate_photo_variants and promoted_rows:
        final_manifest_rows, photo_stats = generate_photo_variants_for_gold(
            promoted_rows,
            out_dir=out_dir,
            photo_degrade_bin=photo_degrade_bin,
            target_photo_ratio=0.65,
        )
    else:
        final_manifest_rows = list(promoted_rows)
        photo_stats = {
            "n_clean": len(promoted_rows),
            "n_photo": 0,
            "total_rows": len(promoted_rows),
            "photo_frac": 0.0,
            "clean_frac": 1.0 if promoted_rows else 0.0,
            "errors": 0,
        }

    manifest_out = out_dir / "manifest_gold_dp.jsonl"
    tmp_m = manifest_out.with_suffix(".tmp")
    with tmp_m.open("w", encoding="utf-8") as f:
        for rec in final_manifest_rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp_m, manifest_out)

    # Compute VARIANCE.md histograms on clean promoted pages & total manifest rows
    variance_histograms = {
        "era_bucket": dict(collections.Counter(r["era_bucket"] for r in promoted_rows)),
        "instrumentation_tier": dict(collections.Counter(r["instrumentation_tier"] for r in promoted_rows)),
        "style_bucket": dict(collections.Counter(r["style_bucket"] for r in promoted_rows)),
        "purpose_bucket": dict(collections.Counter(r["purpose_bucket"] for r in promoted_rows)),
        "orientation": dict(collections.Counter(r["orientation"] for r in promoted_rows)),
        "composer_key": dict(collections.Counter(r["composer_key"] for r in promoted_rows)),
        "photo_parity": photo_stats,
    }

    summary = {
        "ranked_candidates_path": str(ranked_candidates_path),
        "total_ranked_rows": len(all_ranked_rows),
        "unique_ranked_pages": len(ranked_by_img),
        "pooled_pseudo_pages": len(pseudo_by_img),
        "overlap_pages": len(overlap_keys),
        "unlabelled_on_disk_queue_pages": len(queue_rows),
        "unlabelled_on_disk_with_xml": queue_xml_count,
        "unlabelled_queue_by_tier": dict(queue_tier_counts),
        "unlabelled_priority_queue_path": str(queue_out),
        "promoted_count": len(promoted_rows),
        "manifest_total_rows": len(final_manifest_rows),
        "rejected_count": len(overlap_keys) - len(promoted_rows),
        "min_sys_score_threshold": min_sys_score,
        "max_per_work": max_per_work,
        "max_per_composer": max_per_composer,
        "max_composer_frac": max_composer_frac,
        "min_pool_for_frac_cap": min_pool_for_frac_cap,
        "queue_composer_cap_stats": queue_cap_stats,
        "promoted_composer_cap_stats": promoted_cap_stats,
        "generate_photo_variants": generate_photo_variants,
        "variance_histograms": variance_histograms,
        "rejection_histogram": dict(reject_hist),
        "eval_blocklist_stats": dict(blocklist.stats),
        "mscz_rs_commit": mscz_commit,
        "manifest_path": str(manifest_out),
        "eyeball_montage_path": str(eyeball_path),
        "per_page": diagnostics,
    }
    summary_out = out_dir / "summary.json"
    tmp_s = summary_out.with_suffix(".tmp")
    tmp_s.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_s, summary_out)

    montage_cards: List[Dict[str, Any]] = [
        d for d in diagnostics if d["status"] == "PROMOTED"
    ]
    if len(montage_cards) < 8:
        near = sorted(
            [d for d in diagnostics if d["status"] != "PROMOTED" and d.get("min_sys_score") is not None],
            key=lambda x: (x.get("min_sys_score", 0.0), x.get("mean_sys_score", 0.0)),
            reverse=True,
        )
        montage_cards.extend(near[: max(0, 8 - len(montage_cards))])
    render_eyeball_montage(montage_cards, eyeball_path, max_cards=max(12, len(promoted_rows)))

    print(
        f"[gold-dp-ranked] DONE: promoted={len(promoted_rows)}/{len(overlap_keys)} overlap pages, "
        f"queue={len(queue_rows)}, rejections={dict(reject_hist)}"
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="bekern-guided monotonic DP GOLD slicer")
    ap.add_argument("--pseudo-manifest", type=pathlib.Path, default=DEFAULT_PSEUDO_MANIFEST)
    ap.add_argument(
        "--pseudo-manifests",
        type=pathlib.Path,
        nargs="+",
        default=None,
        help="Pool multiple pseudolabel manifests (keeps highest ckpt_step/mtp_acc per image).",
    )
    ap.add_argument(
        "--ranked-candidates",
        type=pathlib.Path,
        default=None,
        help="Ranked candidates JSONL (e.g. gold_candidates_ranked.jsonl).",
    )
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--eyeball-path", type=pathlib.Path, default=DEFAULT_EYEBALL_PATH)
    ap.add_argument("--min-sys-score", type=float, default=DEFAULT_MIN_SYS_SCORE)
    ap.add_argument("--max-per-work", type=int, default=12, help="VARIANCE.md cap: max promoted pages per work (0=unlimited)")
    ap.add_argument("--max-per-composer", type=int, default=40, help="VARIANCE.md cap: max promoted pages per composer (0=unlimited)")
    ap.add_argument("--max-composer-frac", type=float, default=0.15, help="VARIANCE.md §7 cap: max fraction per composer (0..1)")
    ap.add_argument("--min-pool-for-frac-cap", type=int, default=20, help="Minimum pool size before enforcing --max-composer-frac")
    ap.add_argument("--generate-photo-variants", dest="generate_photo_variants", action="store_true", default=True)
    ap.add_argument("--no-generate-photo-variants", dest="generate_photo_variants", action="store_false")
    ap.add_argument("--no-eval-fingerprints", action="store_true")
    ap.add_argument(
        "--allow-vetted-pd-archives",
        action="store_true",
        default=False,
        help="Opt-in: allow pre-vetted Public Domain archives (Wikimedia/IA/unlabeled_10k_real) while keeping Gallica/NC/openewld hard-blocked.",
    )
    args = ap.parse_args(argv)

    if args.ranked_candidates is not None:
        p_list = list(args.pseudo_manifests) if args.pseudo_manifests else list(DEFAULT_PSEUDO_MANIFESTS_ALL7)
        run_ranked_pipeline(
            ranked_candidates_path=args.ranked_candidates,
            pseudo_manifests=p_list,
            out_dir=args.out_dir,
            eyeball_path=args.eyeball_path,
            min_sys_score=args.min_sys_score,
            load_eval_fingerprints=not args.no_eval_fingerprints,
            max_per_work=args.max_per_work,
            max_per_composer=args.max_per_composer,
            max_composer_frac=args.max_composer_frac,
            min_pool_for_frac_cap=args.min_pool_for_frac_cap,
            generate_photo_variants=args.generate_photo_variants,
            allow_vetted_pd_archives=args.allow_vetted_pd_archives,
        )
    else:
        run_pipeline(
            pseudo_manifest=args.pseudo_manifest,
            out_dir=args.out_dir,
            eyeball_path=args.eyeball_path,
            min_sys_score=args.min_sys_score,
            load_eval_fingerprints=not args.no_eval_fingerprints,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

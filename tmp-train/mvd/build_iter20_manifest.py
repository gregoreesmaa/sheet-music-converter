#!/usr/bin/env python3
"""Build, sanitize, balance, and pack the Iter 20 / Iter 21 pure `bekern-full` unified manifest.

Strictly enforces VARIANCE.md v3 + zero pre-`bekern-full` poisoning:
  1. Pure `bekern-full` (`bekern_version == "full"`, `layer_mask == 15`, `<schema:full>` on
     `bekerns[0]` only) for all music rows; `bekerns == []` & `layer_mask == 15` for `neg_control`.
  2. 100% Unicode NFC normalization on all `<schema:full>` text spans (writes NFC copies into
     `work_dir/nfc_bekerns/` if any input file is non-NFC).
  3. Hard exclusions:
     - `D:/tmp/northstar-eval-pack-v0.3/v03_eval_blocklist.json`
     - `D:/tmp/real_hw_train_diag/pruned_bad_real_hw_blocklist.json`
     - Quarantined licenses/sources (`DoReMi`, `Debussy`, `Gallica`, `CVC-MUSCIMA`, `CC-BY-3.0`,
       `CC-BY-NC`, `openewld`, `rism-pdm-hw-intl`, `mozart-k458`).
  4. Full 14-field Canonical Row Schema (§6.2) backfill for all legacy `lm=15` rows.
  5. Image hygiene: `max_width <= 2480` (clamps/downscales clean overshoots to `work_dir/clamped/`),
     `sp@1024 >= 4.5`, `min_staff_space_px >= 6.5`, CPU-only `photo-degrade.exe --cpu` to hit
     per-domain `p_off` in `[0.58, 0.65]` (never `--gpu`!).
  6. Quota balancing:
     - Printed `<harm>` page rate in `[0.06, 0.10]` (target ~0.080)
     - `neg_control` share in `[0.020, 0.035]` (target ~0.028, 50/50 clean/photo)
     - `real_hw_pseudo <= 15.0%`
     - Real-HW era floors (`<=18c <= 45%`, `19c >= 20%`, `20c_21c >= 35%`, `unknown <= 5%`)
     - Synth-HW era band (`20c_21c in [50%, 65%]`, `unknown <= 5%`)
     - Composer `<= 15%`, Work `<= 5%`
  7. Optional self-contained `.tar` shard packing + HF upload to
     `gregoreesmaa/sheet-music-converter-omr` under `datasets/iter20/`.

CPU-only. Never touches GPU or `C:` temp/cache dirs.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zlib
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from PIL import Image, ImageOps

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

PHOTO_DEGRADE_BIN = (
    REPO_ROOT
    / "data-gen"
    / "photo-degrade"
    / "target"
    / "release"
    / ("photo-degrade.exe" if os.name == "nt" else "photo-degrade")
)

DEFAULT_V03_BLOCKLIST = pathlib.Path(r"D:\tmp\northstar-eval-pack-v0.3\v03_eval_blocklist.json")
DEFAULT_BAD_HW_BLOCKLIST = pathlib.Path(r"D:\tmp\real_hw_train_diag\pruned_bad_real_hw_blocklist.json")

# Exact `_PRE_DEGRADED_RE` from `uni_omr.py` / `audit_hw_variance.py` (§4.2)
PRE_DEGRADED_RE = re.compile(r"(?:degraded|photo|_d\d+)", re.I)
MAX_TOKENS_PER_HEAD = 3950

try:
    import bekern_canon as _bekern_canon  # type: ignore
except Exception:
    _bekern_canon = None

QUARANTINE_SUBSTRINGS = (
    "cvc-muscima",
    "corpus10x-nc",
    "debussy-omr",
    "debussy",
    "gallica",
    "bnf.fr",
    "openewld",
    "doremi",
    "rism-pdm-hw-intl",
    "hw-sim-train-v03-clean/stage2_strips",
    "mozart-k458",
    "hw-mozart-k458",
    "suite31_hw",
    "suite31",
    "northstar",
    "gate20",
    "btv1b",
    "deb_",
)

QUARANTINE_LICENSES = (
    "cc-by-nc",
    "cc-by-3.0",
    "cc by-nc",
    "cc by 3.0",
    "non-commercial",
    "noncommercial",
    "all rights reserved",
    "unknown",
)

ALLOWED_LICENSES = frozenset({
    "CC0-1.0",
    "CC0 1.0",
    "PDM-1.0",
    "PDM 1.0",
    "CC-BY-4.0",
    "CC-BY 4.0",
    "MIT",
    "Apache-2.0",
})

CANONICAL_DOMAINS = frozenset({
    "printed",
    "pre_engraved",
    "hw_sim",
    "real_hw_gold",
    "real_hw_pseudo",
    "real_hw_stitched",
    "neg_control",
})

CLEAN_SOURCE_DOMAINS = frozenset({
    "printed",
    "pre_engraved",
    "hw_sim",
    "real_hw_gold",
    "real_hw_pseudo",
    "real_hw_stitched",
})

DOMAIN_MAP = {
    "printed": "printed",
    "multi_renderer_printed": "printed",
    "rare_printed": "printed",
    "legacy_printed": "printed",
    "pre_engraved": "pre_engraved",
    "pre_engraved_pseudo": "pre_engraved",
    "archival_print": "pre_engraved",
    "hw_sim": "hw_sim",
    "synth_hw": "hw_sim",
    "real_hw_gold": "real_hw_gold",
    "real_hw": "real_hw_gold",
    "real_hw_archival": "real_hw_gold",
    "real_hw_pseudo": "real_hw_pseudo",
    "real_hw_stitched": "real_hw_stitched",
    "neg_control": "neg_control",
}

DEFAULT_SOURCES: List[Tuple[str, pathlib.Path]] = [
    ("iter19_lm15", pathlib.Path(r"D:\tmp\iter19_bekern_full\manifest_bekern_full_text.jsonl")),
    ("phase1_printed_10k", pathlib.Path(r"D:\tmp\rerender_full\phase1_printed_10k\manifest.jsonl")),
    ("variance_boost_1200", pathlib.Path(r"D:\tmp\rerender_full\variance_boost_1200\manifest.jsonl")),
    ("nonlatin_unicode", pathlib.Path(r"D:\tmp\rerender_full\nonlatin_unicode_boost\manifest.jsonl")),
    ("nonlatin_unicode_v2", pathlib.Path(r"D:\tmp\rerender_full\nonlatin_unicode_boost_v2\manifest.jsonl")),
    ("instruments_5k", pathlib.Path(r"D:\tmp\rerender_full\instruments_5k\manifest.jsonl")),
    ("jazz_slash_600", pathlib.Path(r"D:\tmp\rerender_full\jazz_slash_600\manifest.jsonl")),
    ("multilingual_l3_500", pathlib.Path(r"D:\tmp\rerender_full\multilingual_l3_500\manifest.jsonl")),
    ("intl_pd_1500", pathlib.Path(r"D:\tmp\rerender_full\intl_pd_1500\manifest.jsonl")),
    ("pd_landscape_600", pathlib.Path(r"D:\tmp\rerender_full\pd_landscape_600\manifest.jsonl")),
    ("t4_bach_fb_240", pathlib.Path(r"D:\tmp\rerender_full\t4_bach_fb_240\manifest.jsonl")),
    ("perc_tab_rare_500", pathlib.Path(r"D:\tmp\rerender_full\perc_tab_rare_500\manifest.jsonl")),
    ("neg_controls_v3", pathlib.Path(r"D:\tmp\neg-controls-v3\manifest.jsonl")),
    ("neg_control_chord_lyric_hard", pathlib.Path(r"D:\tmp\neg-controls-v3\chord_lyric_hard_200\manifest.jsonl")),
    ("neg_control_program_notes_hard", pathlib.Path(r"D:\tmp\neg-controls-v3\program_notes_hard_200\manifest.jsonl")),
]

IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"})


def norm_path(p: str) -> str:
    return str(p).replace("\\", "/")


def load_blocklists(
    v03_path: Optional[pathlib.Path],
    bad_hw_path: Optional[pathlib.Path],
) -> Dict[str, Set[str]]:
    bl: Dict[str, Set[str]] = {
        "work_ids": set(),
        "titles": set(),
        "source_paths": set(),
        "sha256s": set(),
        "stems": set(),
        "images": set(),
        "page_ids": set(),
    }
    if v03_path and v03_path.is_file():
        d = json.loads(v03_path.read_text(encoding="utf-8"))
        for x in d.get("work_ids") or []:
            bl["work_ids"].add(str(x).strip().lower())
        for x in d.get("normalized_titles") or []:
            s = str(x).strip().lower()
            if len(s) >= 5:
                bl["titles"].add(s)
        for x in d.get("source_paths") or []:
            bl["source_paths"].add(norm_path(str(x)).lower())
        for k in ("source_sha256s", "image_sha256s", "gt_sha256s"):
            for x in d.get(k) or []:
                bl["sha256s"].add(str(x).strip().lower())
    if bad_hw_path and bad_hw_path.is_file():
        d = json.loads(bad_hw_path.read_text(encoding="utf-8"))
        for x in d.get("blocked_page_ids") or []:
            bl["page_ids"].add(str(x).strip().lower())
        for x in d.get("blocked_images") or []:
            bl["images"].add(norm_path(str(x)).lower())
        for x in d.get("blocked_stems") or []:
            bl["stems"].add(str(x).strip().lower())
        for x in d.get("blocked_sha256s") or []:
            bl["sha256s"].add(str(x).strip().lower())
    return bl


def is_blocked_or_quarantined(row: Dict[str, Any], bl: Dict[str, Set[str]]) -> Optional[str]:
    img = norm_path(row.get("image", ""))
    img_low = img.lower()
    stem_low = pathlib.Path(img).stem.lower()
    stem_clean = re.sub(r"_photo$", "", stem_low)

    prov = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}
    src_id = str(row.get("source_id") or prov.get("source_id") or row.get("source") or "").lower()
    src_score = str(row.get("source_score") or prov.get("source_score") or "").lower()
    grp = str(row.get("group") or "").lower()
    lic = str(row.get("license") or prov.get("license") or "").strip()
    lic_low = lic.lower()

    haystack = " ".join([img_low, src_id, src_score, grp, lic_low])
    for q in QUARANTINE_SUBSTRINGS:
        if q in haystack:
            return f"quarantine:{q}"
    if lic_low:
        for ql in QUARANTINE_LICENSES:
            if ql in lic_low:
                return f"quarantine_license:{lic}"

    if img_low in bl["images"] or stem_low in bl["stems"] or stem_clean in bl["stems"]:
        return "bad_real_hw_blocklist"
    if stem_low in bl["page_ids"] or stem_clean in bl["page_ids"]:
        return "bad_real_hw_page_id"

    for cand_sha in (
        prov.get("source_sha256"),
        prov.get("canonical_xml_sha256"),
        (row.get("xml_ref") or {}).get("sha256") if isinstance(row.get("xml_ref"), dict) else None,
        row.get("source_sha256"),
    ):
        if cand_sha and str(cand_sha).strip().lower() in bl["sha256s"]:
            return "v03_eval_sha256"

    if src_score and norm_path(src_score) in bl["source_paths"]:
        return "v03_eval_source_path"
    for wid in bl["work_ids"]:
        if wid and len(wid) >= 6 and (wid in src_score or wid in grp or wid in stem_low):
            return f"v03_eval_work_id:{wid}"
    return None


def infer_license(row: Dict[str, Any]) -> str:
    prov = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}
    raw = str(row.get("license") or prov.get("license") or "").strip()
    if raw in ALLOWED_LICENSES:
        return raw.replace(" ", "-")
    raw_up = raw.upper().replace(" ", "-")
    if "CC0" in raw_up:
        return "CC0-1.0"
    if "PDM" in raw_up or "PUBLIC-DOMAIN" in raw_up or raw_up == "PD":
        return "PDM-1.0"
    if "CC-BY-4.0" in raw_up:
        return "CC-BY-4.0"
    if raw_up == "MIT":
        return "MIT"
    if "APACHE" in raw_up:
        return "Apache-2.0"

    src = str(row.get("source_id") or prov.get("source_id") or row.get("source") or "").lower()
    if any(k in src for k in ("lieder", "openscore", "quartet", "dcml", "bach", "pdmx", "t32farm", "verovio", "osmd", "neg_control", "nonlatin", "jazz", "multilingual")):
        return "CC0-1.0"
    if any(k in src for k in ("rism", "gold", "slub", "bsb", "onb", "loc", "hwsim", "exp_d", "redecode")):
        return "PDM-1.0"
    return "UNKNOWN"


def infer_era(row: Dict[str, Any], domain: str) -> str:
    raw = str(row.get("era") or "").strip()
    if raw in ("<=18c", "19c", "20c_21c"):
        return raw
    prov = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}
    p_era = str(row.get("era_bucket") or prov.get("era") or prov.get("era_bucket") or "").strip()
    if p_era in ("<=18c", "19c", "20c_21c"):
        return p_era
    p_era_low = p_era.lower()
    if p_era_low in ("folk_choral_jazz", "stage_salon_pedagogy", "early20c_modernist", "contemporary_21c", "modern_20c21c"):
        return "20c_21c"
    if p_era_low in ("18c", "18c19c", "baroque", "classical"):
        return "<=18c"
    if domain == "neg_control":
        return "unknown"

    src = (
        str(row.get("source_id") or "")
        + " "
        + str(row.get("source") or "")
        + " "
        + str(row.get("archive") or "")
        + " "
        + str(row.get("source_score") or "")
        + " "
        + str(row.get("group") or "")
    ).lower()
    if any(k in src for k in ("20c21c", "jazz", "modern", "20c", "21c", "pdmx", "real_book", "swing", "nonlatin", "multilingual", "pop", "contemporary")):
        return "20c_21c"
    if any(k in src for k in ("bach", "bwv", "mozart", "haydn", "handel", "vivaldi", "baroque", "18c", "rism", "slub", "onb", "bsb")):
        return "<=18c"
    if any(k in src for k in ("lieder", "schubert", "schumann", "brahms", "chopin", "beethoven", "mendelssohn", "quartet", "romantic", "19c", "viardot", "polona", "pdm-openscore")):
        return "19c"
    return "19c"


def infer_generator(row: Dict[str, Any], domain: str) -> str:
    gen = str(row.get("generator") or "").strip()
    if "@" in gen and gen.split("@", 1)[0].strip() and gen.split("@", 1)[1].strip():
        return gen
    prov = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}
    eng = str(prov.get("engraver") or "").strip()
    eng_v = str(prov.get("engraver_version") or "1.0").strip()
    if eng:
        return f"{eng}@{eng_v}"
    src = str(row.get("source") or row.get("source_id") or "").lower()
    if domain == "neg_control":
        return "neg-control-v3@1.0"
    if domain == "hw_sim":
        hv = str(row.get("hw_sim_commit") or prov.get("hw_sim_version") or "0.10.14")
        return f"hw-score-sim@{hv}"
    if domain in ("real_hw_gold", "real_hw_pseudo", "real_hw_stitched"):
        return "real-hw-harvest@v4"
    if "osmd" in src:
        return "osmd@1.8.x"
    if "verovio" in src or "vrv" in src:
        return "verovio@4.x"
    return "musescore4@4.4"


def infer_tier(row: Dict[str, Any], domain: str, bekern_text_s0: str) -> str:
    raw = str(row.get("tier") or "").strip()
    if raw in ("T1_solo", "T3_keyboard", "T4_quartet_satb", "T5_vocal_ensemble", "neg_control"):
        return raw
    if raw in ("T1", "T3", "T4", "T5"):
        return {"T1": "T1_solo", "T3": "T3_keyboard", "T4": "T4_quartet_satb", "T5": "T5_vocal_ensemble"}[raw]
    if domain == "neg_control":
        return "neg_control"
    n_staves = row.get("n_staves")
    if not isinstance(n_staves, int) or n_staves <= 0:
        # Count staves in s00 header (number of clef- tokens before first barline or <staff> markers)
        if bekern_text_s0:
            n_staves = max(1, bekern_text_s0.count("<staff>") or len(re.findall(r"\bclef-[A-Za-z0-9-]+\b", bekern_text_s0.split("\n")[0][:300])))
        else:
            n_staves = 2
    if n_staves <= 1:
        return "T1_solo"
    if n_staves == 2:
        return "T3_keyboard"
    if n_staves == 4:
        return "T4_quartet_satb"
    return "T5_vocal_ensemble"


def infer_style_purpose(row: Dict[str, Any], domain: str, era: str, tier: str) -> Tuple[str, str]:
    style = str(row.get("style") or "").strip()
    purpose = str(row.get("purpose") or "").strip()
    if style and purpose:
        return style, purpose
    if domain == "neg_control":
        return style or "neg_control", purpose or "neg_control"
    src = str(row.get("source_id") or row.get("source") or "").lower()
    if not style:
        if "jazz" in src or "swing" in src:
            style = "jazz_swing_realbook"
        elif era == "<=18c" or "bach" in src or "baroque" in src:
            style = "baroque_classical"
        elif era == "19c" or "lieder" in src or "quartet" in src:
            style = "romantic_art_song"
        elif "folk" in src or "hymn" in src or "chorale" in src:
            style = "folk_pop_hymnal"
        else:
            style = "contemporary_band_stage"
    if not purpose:
        if "lieder" in src or "vocal" in src or "chorale" in src:
            purpose = "vocal_pvg_choral"
        elif "quartet" in src or tier == "T4_quartet_satb":
            purpose = "chamber_quartet"
        elif "jazz" in src:
            purpose = "lead_sheet_slash"
        elif tier == "T1_solo":
            purpose = "performance_part"
        elif tier == "T3_keyboard":
            purpose = "solo_piano_keyboard"
        else:
            purpose = "conductor_ensemble"
    return style, purpose


LEGACY_SCHEMA_TOKENS = frozenset({"<schema:v1>", "<schema:v2>", "<schema:v2a>"})
NFC_CACHE_SALT = "v2_strict_full"


def check_and_nfc_bekerns(
    bekern_paths: List[str],
    nfc_dir: pathlib.Path,
    *,
    strip_s01_schema_full: bool = True,
) -> Tuple[Optional[List[str]], bool, str, Optional[str]]:
    """Strict `bekern-full` validator + `bekern_canon` idempotency + Unicode NFC + `<= 3950` token budget.

    NEVER blindly prepends `<schema:full>` onto flat-header v1/v2a files!
    Hard-rejects:
      - missing `<schema:full>` as `toks[0]` on `s00`
      - ANY legacy `<schema:v1>`/`<schema:v2>`/`<schema:v2a>` token
      - ANY duplicate `<schema:full>` token (except leading `<schema:full>` on `s01+` when `strip_s01_schema_full=True`)
      - missing `<staff-def>` in `s00` header (before first `=` / `voice-` / `<sys>`)
      - `>= 2` `clef-*` tokens in `s00` header with zero `<staff>` delimiters in body

    Returns (final_paths_or_None, has_harm, s0_head, error_reason).
    """
    if not bekern_paths:
        return None, False, "", "empty_bekerns"
    out_paths: List[str] = []
    has_harm = False
    s0_head = ""
    total_tokens = 0
    sys_texts: List[str] = []

    for idx, bp in enumerate(bekern_paths):
        p = pathlib.Path(bp)
        if not p.is_file():
            return None, False, "", "missing_bekern_file"
        orig_txt = p.read_text(encoding="utf-8")
        txt = orig_txt

        # Reject ANY legacy schema token outright (never silently mask v1/v2a as full!)
        raw_toks = txt.split()
        if any(t in LEGACY_SCHEMA_TOKENS for t in raw_toks):
            return None, False, "", "legacy_schema_token"

        if idx == 0:
            if not raw_toks or raw_toks[0] != "<schema:full>":
                return None, False, "", "missing_schema_full_on_s00"
            if "<schema:full>" in raw_toks[1:]:
                return None, False, "", "duplicate_schema_full_on_s00"
        else:
            if "<schema:full>" in txt:
                if strip_s01_schema_full:
                    txt = re.sub(r"^\s*<schema:full>\s*", "", txt)
                    if "<schema:full>" in txt:
                        return None, False, "", "schema_full_leak_outside_s00"
                else:
                    return None, False, "", "schema_full_leak_outside_s00"

        if _bekern_canon is not None:
            try:
                txt = _bekern_canon.canonicalize_bekern_text(txt)
            except Exception:
                return None, False, "", "bekern_canon_error"

        txt = unicodedata.normalize("NFC", txt)
        toks = txt.split()

        if idx == 0:
            if not toks or toks[0] != "<schema:full>":
                return None, False, "", "missing_schema_full_after_canon"
            # Strict header check: `<staff-def>` MUST be present before first `=` / `voice-` / `<sys>`
            hdr: List[str] = []
            for tok in toks[1:]:
                if tok.startswith("=") or tok.startswith("voice-") or tok == "<sys>":
                    break
                hdr.append(tok)
            if "<staff-def>" not in hdr:
                return None, False, "", "missing_staff_def_in_header"
            s0_head = txt[:800]

        total_tokens += len(toks)
        if total_tokens > MAX_TOKENS_PER_HEAD:
            return None, False, "", "token_budget_exceeded"

        if "<harm>" in txt:
            has_harm = True
        sys_texts.append(txt)

        if txt != orig_txt:
            # Salted with NFC_CACHE_SALT so stale pre-FixWave-D cached files are never reused!
            h = hashlib.sha256((NFC_CACHE_SALT + "\0" + norm_path(bp) + "\0" + txt[:64]).encode("utf-8")).hexdigest()[:12]
            dst = nfc_dir / h[:2] / f"{p.stem}_v2h{h}.txt"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.is_file():
                dst.write_text(txt, encoding="utf-8")
            out_paths.append(norm_path(str(dst)))
        else:
            out_paths.append(norm_path(str(p)))

    # Cross-system multi-clef `<staff>` body check on system 0 header
    toks0 = sys_texts[0].split()
    hdr0: List[str] = []
    for tok in toks0[1:]:
        if tok.startswith("=") or tok.startswith("voice-") or tok == "<sys>":
            break
        hdr0.append(tok)
    clefs0 = [t for t in hdr0 if t.startswith("clef-")]
    if len(clefs0) >= 2:
        all_body_toks = " ".join(sys_texts).split()
        if "<staff>" not in all_body_toks:
            return None, False, "", "multi_clef_missing_staff_delim"

    return out_paths, has_harm, s0_head, None


def get_image_dims(img_path: pathlib.Path, row: Dict[str, Any]) -> Tuple[int, int]:
    w = row.get("width")
    h = row.get("height")
    if isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0:
        return w, h
    with Image.open(img_path) as im:
        return im.size


def ensure_photo_jpg_path(
    img_path: pathlib.Path,
    photo_rename_dir: pathlib.Path,
    max_width: int = 2480,
) -> Tuple[pathlib.Path, int, int]:
    """Ensure an already-photo-degraded image ends in `*_photo.jpg` and has width <= max_width."""
    h = hashlib.sha256(norm_path(str(img_path)).encode("utf-8")).hexdigest()[:12]
    safe_stem = re.sub(r"(?:degraded|photo|_d\d+)", "_p", img_path.stem, flags=re.I)
    dst = photo_rename_dir / h[:2] / f"{safe_stem}_h{h}_photo.jpg"
    if dst.is_file():
        with Image.open(dst) as im:
            return dst, im.width, im.height
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im)
        w, ht = im.size
        if img_path.suffix.lower() in (".jpg", ".jpeg") and w <= max_width and im.mode == "RGB":
            try:
                os.link(img_path, dst)
                return dst, w, ht
            except OSError:
                pass
        im = im.convert("RGB")
        if w > max_width:
            scale = max_width / float(w)
            ht = max(1, int(round(ht * scale)))
            im = im.resize((max_width, ht), Image.Resampling.LANCZOS)
            w = max_width
        tmp = dst.with_suffix(".tmp.jpg")
        im.save(tmp, format="JPEG", quality=86, subsampling=2)
        tmp.replace(dst)
        return dst, w, ht


def clamp_clean_image_to_2480(
    img_path: pathlib.Path,
    clamp_dir: pathlib.Path,
    max_width: int = 2480,
) -> Tuple[pathlib.Path, int, int]:
    """Downscale clean image if width > max_width, bake EXIF, composite RGBA onto white."""
    h = hashlib.sha256(norm_path(str(img_path)).encode("utf-8")).hexdigest()[:12]
    # Keep stem free of _PRE_DEGRADED_RE markers (degraded|photo|_d\d+)!
    # Prefix hash with `_h` so hex hashes starting with `d[0-9]` NEVER match `_d\d+`!
    safe_stem = re.sub(r"(?:degraded|photo|_d\d+)", "_cln", img_path.stem, flags=re.I)
    dst = clamp_dir / h[:2] / f"{safe_stem}_h{h}.jpg"
    if dst.is_file():
        with Image.open(dst) as im:
            return dst, im.width, im.height
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im.convert("RGBA"), mask=im.convert("RGBA").split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
        w, ht = im.size
        if w > max_width:
            scale = max_width / float(w)
            new_h = max(1, int(round(ht * scale)))
            im = im.resize((max_width, new_h), Image.Resampling.LANCZOS)
        tmp = dst.with_suffix(".tmp.jpg")
        im.save(tmp, format="JPEG", quality=88, subsampling=2)
        tmp.replace(dst)
        return dst, im.width, im.height


def run_photo_degrade_cpu_batch(
    rows_to_degrade: List[Dict[str, Any]],
    out_dir: pathlib.Path,
    seed: int,
) -> Dict[int, Tuple[str, int, int]]:
    """Run `photo-degrade.exe --cpu` on a batch of clean rows (NEVER GPU!).

    Returns mapping `{row_idx: (photo_jpg_path, width, height)}`.
    """
    if not rows_to_degrade:
        return {}
    if not PHOTO_DEGRADE_BIN.is_file():
        raise FileNotFoundError(f"photo-degrade binary not found at {PHOTO_DEGRADE_BIN}")

    staging_in = out_dir / "_pd_in"
    staging_out = out_dir / "photo_pages"
    staging_out.mkdir(parents=True, exist_ok=True)

    results: Dict[int, Tuple[str, int, int]] = {}
    pending: List[Tuple[int, pathlib.Path, str]] = []

    def _ensure_max_width_2480(jpg_path: pathlib.Path) -> Tuple[str, int, int]:
        with Image.open(jpg_path) as im:
            w, h = im.size
            if w > 2480:
                scale = 2480.0 / float(w)
                new_h = max(1, int(round(h * scale)))
                resized = im.convert("RGB").resize((2480, new_h), Image.Resampling.LANCZOS)
                tmp = jpg_path.with_suffix(".tmp.jpg")
                resized.save(tmp, format="JPEG", quality=86, subsampling=2)
                tmp.replace(jpg_path)
                return norm_path(str(jpg_path)), 2480, new_h
            return norm_path(str(jpg_path)), w, h

    for idx, r in enumerate(rows_to_degrade):
        src = pathlib.Path(r["image"])
        h = hashlib.sha256(f"{norm_path(str(src))}:{seed}".encode("utf-8")).hexdigest()[:12]
        # Content-addressed + `_h` prefix so hex hashes starting with `d[0-9]` NEVER match `_d\d+` / `_DOUBLE_DEG_NAME_RE`!
        base_stem = f"i20_h{h}"
        expected = staging_out / f"{base_stem}_photo.jpg"
        if expected.is_file():
            results[idx] = _ensure_max_width_2480(expected)
        else:
            pending.append((idx, src, base_stem))

    if not pending:
        return results

    # Process in chunks of 400 so directory scans stay fast and resumable
    chunk_size = 400
    for c_start in range(0, len(pending), chunk_size):
        chunk = pending[c_start : c_start + chunk_size]
        if staging_in.exists():
            shutil.rmtree(staging_in)
        staging_in.mkdir(parents=True, exist_ok=True)

        stem_to_idx: Dict[str, int] = {}
        for idx, src, base_stem in chunk:
            ext = src.suffix.lower() if src.suffix.lower() in (".png", ".jpg", ".jpeg") else ".png"
            dst_in = staging_in / f"{base_stem}{ext}"
            if not dst_in.exists():
                try:
                    os.link(src, dst_in)
                except OSError:
                    shutil.copy2(src, dst_in)
            stem_to_idx[base_stem] = idx

        cmd = [
            str(PHOTO_DEGRADE_BIN),
            "--cpu",
            "--input", str(staging_in),
            "--out-dir", str(staging_out),
            "--format", "jpeg",
            "--max-width", "2480",
            "--suffix", "_photo",
            "--seed", str(seed + c_start),
        ]
        print(
            f"[PHOTO-DEGRADE-CPU] Chunk {c_start // chunk_size + 1}/{(len(pending) + chunk_size - 1) // chunk_size}: "
            f"{len(chunk)} pages...",
            flush=True,
        )
        subprocess.run(cmd, check=True)
        for base_stem, idx in stem_to_idx.items():
            out_jpg = staging_out / f"{base_stem}_photo.jpg"
            if out_jpg.is_file():
                results[idx] = _ensure_max_width_2480(out_jpg)

    if staging_in.exists():
        shutil.rmtree(staging_in, ignore_errors=True)
    return results


def canonicalize_row(
    raw: Dict[str, Any],
    source_tag: str,
    bl: Dict[str, Set[str]],
    nfc_dir: pathlib.Path,
    clamp_dir: pathlib.Path,
    stats: collections.Counter,
    *,
    require_v01019_hwsim: bool = False,
) -> Optional[Dict[str, Any]]:
    rej = is_blocked_or_quarantined(raw, bl)
    if rej:
        stats[f"rej:{rej.split(':')[0]}"] += 1
        return None

    raw_dom = str(raw.get("domain") or "").strip().lower()
    domain = DOMAIN_MAP.get(raw_dom)
    if not domain:
        stats[f"rej:unknown_domain:{raw_dom}"] += 1
        return None

    lm = raw.get("layer_mask")
    # Verified real_hw_gold XML-aligned slices with bekern_version=="full" and real L3 text (n_text_bytes > 0)
    # may carry legacy layer_mask=14 from align_gold_via_bekern.py; promote to 15 when verified full.
    if (
        lm == 14
        and domain in ("real_hw_gold", "pre_engraved")
        and str(raw.get("bekern_version") or "").lower() == "full"
        and int(raw.get("n_text_bytes") or 0) > 0
    ):
        lm = 15
    if lm != 15:
        stats[f"rej:layer_mask_{lm}"] += 1
        return None

    img_raw = str(raw.get("image") or "").strip()
    if not img_raw:
        stats["rej:no_image"] += 1
        return None
    img_path = pathlib.Path(img_raw)
    if img_path.suffix.lower() not in IMAGE_EXTS:
        stats["rej:non_image_ext"] += 1
        return None
    if not img_path.is_file():
        stats["rej:missing_image"] += 1
        return None

    # Hard quarantine for 0%-PASS legacy pixel-DP real_hw_gold waves (HWSplit-QA 10-agent audit):
    # exp_u01_interior_gold_promoted/wave2, gold_dp_bekern_ranked_v1, iter26_ng_hw,
    # rism_gold_modelfree_v2, megacorpus_gold_harvest, Near-GOLD fixed_a, nifc_wave4_partbooks.
    if domain == "real_hw_gold":
        _hwg_blob = " ".join(
            str(raw.get(k) or "")
            for k in ("image", "source", "source_id", "generator", "neargold_merge_source", "group")
        ).lower().replace("\\", "/")
        _HWSPLIT_QA_QUARANTINE_TOKENS = (
            "exp_u01_interior_gold_promoted",
            "exp_u01_interior_gold_wave2",
            "gold_dp_bekern_ranked_v1",
            "iter26_ng_hw",
            "rism_gold_modelfree_v2",
            "megacorpus_gold_harvest",
            "nifc_wave4_partbooks",
            "nifc_wave4/",
            "promoted_fixed_a",
            "/fixed_a/",
        )
        if str(raw.get("neargold_merge_source") or "").strip().lower() == "fixed_a" or any(
            tok in _hwg_blob for tok in _HWSPLIT_QA_QUARANTINE_TOKENS
        ):
            stats["rej:hwsplit_qa_pixel_dp_quarantined"] += 1
            return None

    # Check bekern-full purity
    has_harm = False
    s0_head = ""
    if domain == "neg_control":
        if raw.get("bekerns"):
            stats["rej:nc_nonempty_bekerns"] += 1
            return None
        final_bekerns: List[str] = []
    else:
        bv = str(raw.get("bekern_version") or "").strip().lower()
        schema = str(raw.get("schema") or "").strip().lower()
        if bv != "full" and schema != "bekern-full":
            stats[f"rej:bekern_version_{bv or schema or 'unset'}"] += 1
            return None
        final_bekerns_opt, has_harm, s0_head, bk_err = check_and_nfc_bekerns(
            list(raw.get("bekerns") or []), nfc_dir
        )
        if bk_err or not final_bekerns_opt:
            stats[f"rej:bekern_{bk_err}"] += 1
            return None
        final_bekerns = final_bekerns_opt

    # Check staff-space floor if recorded
    prov = raw.get("provenance") if isinstance(raw.get("provenance"), dict) else {}
    sp_raw = raw.get("min_staff_space_px", prov.get("min_staff_space_px"))
    try:
        w, h = get_image_dims(img_path, raw)
    except Exception:
        stats["rej:corrupt_image"] += 1
        return None
    if w <= 0 or h <= 0:
        stats["rej:invalid_dims"] += 1
        return None

    # Capture detection (match audit_hw_variance.py: check basename against _PRE_DEGRADED_RE, provenance.degraded, or explicit capture=='photo')
    img_name = img_path.name
    is_photo = (
        str(raw.get("capture") or "").lower() == "photo"
        or bool(prov.get("degraded"))
        or bool(raw.get("double_degraded"))
        or img_name.lower().endswith("_photo.jpg")
    )
    if bool(raw.get("double_degraded")) or bool(prov.get("double_degraded")):
        stats["rej:double_degraded"] += 1
        return None
    capture = "photo" if is_photo else "clean"

    # Enforce photo naming hygiene; defer clean >2480 or false _PRE_DEGRADED_RE match clamping until after balance
    final_img = norm_path(str(img_path))
    needs_clamp = False
    needs_photo_rename = False
    if capture == "photo":
        if not final_img.lower().endswith("_photo.jpg") or w > 2480:
            needs_photo_rename = True
    else:
        if PRE_DEGRADED_RE.search(img_name) or w > 2480:
            needs_clamp = True

    if sp_raw is not None:
        try:
            sp_f = float(sp_raw)
            if sp_f < 6.5:
                stats["rej:sp_raw_lt_6.5"] += 1
                return None
            sp_1024 = sp_f * (1024.0 / float(max(w, h)))
            if sp_1024 < 4.5:
                stats["rej:sp_1024_lt_4.5"] += 1
                return None
        except (TypeError, ValueError):
            pass

    sp_1024_rec = raw.get("sp_1024", prov.get("sp_1024"))
    if sp_1024_rec is not None:
        try:
            if float(sp_1024_rec) < 4.5:
                stats["rej:sp_1024_rec_lt_4.5"] += 1
                return None
        except (TypeError, ValueError):
            pass

    lic = infer_license(raw)
    if lic not in ALLOWED_LICENSES:
        stats[f"rej:license_{lic}"] += 1
        return None

    source_id = str(raw.get("source_id") or prov.get("source_id") or raw.get("source") or source_tag).strip() or source_tag
    era = infer_era(raw, domain)
    gen = infer_generator(raw, domain)
    # Hard quarantine for hw-score-sim Bug B (commit 461f8b55 through Round 44:
    # `if ev.dots > 0:` indented inside `if pending_accs:` -> zero augmentation
    # dots on non-accidental notes in EXP-D17..D24). Wait for post-Round-45 EXP-D25+.
    if domain == "hw_sim":
        _gen_l = gen.lower()
        _img_l = str(img_path).lower().replace("\\", "/")
        _BUG_B_QUARANTINED_TOKENS = (
            "461f8b5",
            "7f25422",
            "9ccd127",
            "286d532",
            "ee34a46",
            "fbe2926",
            "73e90bb",
            "/exp_d17",
            "/exp_d18",
            "/exp_d19",
            "/exp_d20",
            "/exp_d21",
            "/exp_d22",
            "/exp_d23",
            "/exp_d24",
        )
        if any(tok in _gen_l or tok in _img_l for tok in _BUG_B_QUARANTINED_TOKENS):
            stats[f"rej:hwsim_bug_b_quarantined:{gen}"] += 1
            return None
    if require_v01019_hwsim and domain == "hw_sim" and not (
        gen == "hw-score-sim@0.10.19"
        or "@v4+" in gen
        or "+dc3d9d3" in gen
        or "+1874f2c" in gen
        or "+5e9be3a" in gen
        or "+6b6a4cd" in gen
        or "+e0d1210" in gen
        or "0.10.19" in gen
        or "0.10.2" in gen
    ):
        stats[f"rej:pre_v01019_hwsim:{gen}"] += 1
        return None
    tier = infer_tier(raw, domain, s0_head)
    style, purpose = infer_style_purpose(raw, domain, era, tier)
    orientation = "landscape" if w > h else "portrait"

    # Count header <staff-def> tokens for staff-count balancing
    n_staves_hdr = 0
    if s0_head:
        hdr_toks: List[str] = []
        for tok in s0_head.split()[1:]:
            if tok.startswith("=") or tok.startswith("voice-") or tok == "<sys>":
                break
            hdr_toks.append(tok)
        n_staves_hdr = hdr_toks.count("<staff-def>")

    # Categorize neg_control rows for category-stratified sampling (0 eviction of program_notes_hard_200)
    nc_bucket = ""
    nc_priority = False
    if domain == "neg_control":
        neg_cat = str(raw.get("neg_category") or "").strip().lower()
        neg_sub = str(raw.get("neg_subtype") or "").strip().lower()
        sid_l = source_id.lower()
        if "program_notes" in source_tag.lower() or "program_notes" in sid_l:
            nc_bucket = "prose_program"
            nc_priority = True
        elif neg_cat == "prose_text" or neg_sub in ("program_notes", "title_page", "multilingual_text"):
            nc_bucket = "prose_program"
        elif neg_cat == "blank_staves" or "blank_staves" in neg_sub:
            nc_bucket = "blank_staves"
        elif "chord_lyric" in source_tag.lower() or "chord_lyric" in sid_l or neg_sub == "chord_lyric_sheet":
            nc_bucket = "chord_lyric"
            # Learn23-06: Protect ALL graphical fretboard chord_lyric_sheet (90 rows) AND chord_lyric_hard!
            nc_priority = (
                neg_sub == "chord_lyric_sheet"
                or "chord_lyric_hard" in source_tag.lower()
                or "chord_lyric_hard" in sid_l
            )
        else:
            nc_bucket = "confounders"

    # xml_ref canonicalization
    xr = raw.get("xml_ref")
    if xr is None and prov.get("canonical_xml_sha256") and prov.get("xml_entry"):
        xr = {
            "sha256": str(prov["canonical_xml_sha256"]),
            "xml_entry": str(prov["xml_entry"]),
            "page": [int(prov.get("page_idx_1based") or 1), int(prov.get("n_pages_in_score") or 1)],
            "measures": list(prov.get("measure_ranges") or []),
        }
    elif isinstance(xr, dict):
        pg = xr.get("page")
        if not (isinstance(pg, list) and len(pg) == 2 and all(isinstance(v, int) for v in pg)):
            pg = [1, 1]
        xr = {
            "sha256": str(xr.get("sha256") or ""),
            "xml_entry": str(xr.get("xml_entry") or ""),
            "page": pg,
            "measures": list(xr.get("measures") or []),
        }
    else:
        xr = None

    out_row: Dict[str, Any] = {
        # 14-field Canonical Row Schema (VARIANCE.md §6.2)
        "image": final_img,
        "bekerns": final_bekerns,
        "layer_mask": 15,
        "domain": domain,
        "license": lic,
        "source_id": source_id,
        "xml_ref": xr,
        "generator": gen,
        "capture": capture,
        "era": era,
        "style": style,
        "purpose": purpose,
        "tier": tier,
        "orientation": orientation,
        # Additional metadata preserved for training & auditing
        "bekern_version": "full",
        "width": int(w),
        "height": int(h),
        "source": str(raw.get("source") or source_tag),
        "group": str(raw.get("group") or f"{source_id}__{pathlib.Path(final_img).stem}"),
        "_origin_stream": source_tag,
        "_has_harm": has_harm,
        "_needs_clamp": needs_clamp,
        "_needs_photo_rename": needs_photo_rename,
        "_n_staves": n_staves_hdr,
        "_nc_bucket": nc_bucket,
        "_nc_priority": nc_priority,
    }
    if raw.get("neg_category"):
        out_row["neg_category"] = str(raw["neg_category"])
    if raw.get("neg_subtype"):
        out_row["neg_subtype"] = str(raw["neg_subtype"])
    if prov:
        out_row["provenance"] = prov
    if raw.get("min_staff_space_px") is not None:
        out_row["min_staff_space_px"] = raw["min_staff_space_px"]
    # Preserve VARIANCE.md v4 provenance & audit fields (fixes VarAudit-09 provenance-stripping bug)
    hw_meta = raw.get("hw_meta") if raw.get("hw_meta") is not None else prov.get("hw_meta")
    if hw_meta is not None:
        out_row["hw_meta"] = hw_meta
    if "has_chord_diagrams" in raw and raw["has_chord_diagrams"] is not None:
        out_row["has_chord_diagrams"] = bool(raw["has_chord_diagrams"])
    elif "has_chord_diagrams" in prov and prov["has_chord_diagrams"] is not None:
        out_row["has_chord_diagrams"] = bool(prov["has_chord_diagrams"])
    for meta_key in ("capture_profile", "binding_mode", "font"):
        val = raw.get(meta_key) if raw.get(meta_key) is not None else prov.get(meta_key)
        if val is not None and val != "":
            out_row[meta_key] = val
    return out_row


def pack_iter20_shards(
    manifest_rows: List[Dict[str, Any]],
    shards_dir: pathlib.Path,
    colab_manifest_out: pathlib.Path,
    shard_size: int = 2000,
    colab_root: str = "/content/data/iter20",
) -> List[pathlib.Path]:
    """Pack manifest into self-contained .tar shards + Colab-path JSONL."""
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_paths: List[pathlib.Path] = []
    colab_rows: List[Dict[str, Any]] = []

    n_shards = (len(manifest_rows) + shard_size - 1) // shard_size
    for s_idx in range(n_shards):
        chunk = manifest_rows[s_idx * shard_size : (s_idx + 1) * shard_size]
        tar_path = shards_dir / f"iter20_shard_{s_idx:02d}.tar"
        tmp_tar = tar_path.with_suffix(".tar.tmp")
        with tarfile.open(tmp_tar, "w") as tf:
            for r_i, row in enumerate(chunk):
                gid = s_idx * shard_size + r_i
                img_src = pathlib.Path(row["image"])
                is_photo = row["capture"] == "photo"
                ext = ".jpg" if is_photo else (img_src.suffix.lower() or ".jpg")
                suffix = "_photo" if is_photo else ""
                img_arc = f"pages/s{s_idx:02d}/p_{gid:06d}{suffix}{ext}"
                tf.add(img_src, arcname=img_arc)

                bk_arcs: List[str] = []
                for b_i, bp in enumerate(row["bekerns"]):
                    bk_arc = f"bekerns/s{s_idx:02d}/p_{gid:06d}_s{b_i:02d}.txt"
                    tf.add(pathlib.Path(bp), arcname=bk_arc)
                    bk_arcs.append(f"{colab_root}/{bk_arc}")

                crow = dict(row)
                crow["image"] = f"{colab_root}/{img_arc}"
                crow["bekerns"] = bk_arcs
                colab_rows.append(crow)
        tmp_tar.replace(tar_path)
        shard_paths.append(tar_path)
        print(
            f"[PACK] {tar_path.name}: {len(chunk)} rows, {tar_path.stat().st_size / (1024**2):.1f} MB",
            flush=True,
        )

    colab_manifest_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_m = colab_manifest_out.with_suffix(".jsonl.tmp")
    with tmp_m.open("w", encoding="utf-8") as f:
        for cr in colab_rows:
            f.write(json.dumps(cr, ensure_ascii=False) + "\n")
    tmp_m.replace(colab_manifest_out)
    return shard_paths


def balance_and_assemble(
    all_rows: List[Dict[str, Any]],
    *,
    work_dir: pathlib.Path,
    seed: int = 20261203,
    target_photo_rate: float = 0.63,
    target_nc_rate: float = 0.028,
    target_harm_rate: float = 0.080,
    max_iter19_legacy_nonharm: int = 3500,
    cap_hwsim_12_staff: int = 0,
    apply_photo_degrade: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = random.Random(seed)
    by_dom: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    seen_input_img: Set[str] = set()
    for r in all_rows:
        ik = r["image"].lower()
        if ik in seen_input_img:
            continue
        seen_input_img.add(ik)
        by_dom[r["domain"]].append(r)

    # 1. Balance printed pool so `<harm>` rate lands inside [0.06, 0.10] (target ~0.080)
    #    Keep 100% of new high-variance streams (phase1_printed_10k, instruments_5k, jazz_slash_shape,
    #    multilingual_l3, variance_boost_1200, nonlatin_unicode) and all `<harm>` rows from iter19_lm15,
    #    then fill non-harm iter19_lm15 up to hit target_harm_rate without exceeding max_iter19_legacy_nonharm.
    pr_rows = by_dom.get("printed", [])
    pr_priority = [r for r in pr_rows if r["_origin_stream"] != "iter19_lm15" or r["_has_harm"]]
    pr_legacy_nonharm = [r for r in pr_rows if r["_origin_stream"] == "iter19_lm15" and not r["_has_harm"]]
    rng.shuffle(pr_legacy_nonharm)

    n_harm_pr = sum(1 for r in pr_priority if r["_has_harm"])
    # Desired total printed rows so n_harm_pr / total_pr ~= target_harm_rate (staying inside [0.065, 0.095])
    if n_harm_pr > 0:
        desired_total_pr = int(round(n_harm_pr / target_harm_rate))
        need_legacy = max(0, min(len(pr_legacy_nonharm), max_iter19_legacy_nonharm, desired_total_pr - len(pr_priority)))
    else:
        need_legacy = min(len(pr_legacy_nonharm), max_iter19_legacy_nonharm)

    kept_printed = pr_priority + pr_legacy_nonharm[:need_legacy]
    by_dom["printed"] = kept_printed

    # 1b-0. Optional staff-count balancing on hw_sim: keep 100% of 3/4/5+ staves, cap 1-staff & 2-staff each
    if cap_hwsim_12_staff > 0 and by_dom.get("hw_sim"):
        hs_all = by_dom["hw_sim"]
        hs_1 = [r for r in hs_all if int(r.get("_n_staves") or 0) == 1]
        hs_2 = [r for r in hs_all if int(r.get("_n_staves") or 0) == 2]
        hs_3p = [r for r in hs_all if int(r.get("_n_staves") or 0) >= 3 or int(r.get("_n_staves") or 0) == 0]
        rng.shuffle(hs_1)
        rng.shuffle(hs_2)
        by_dom["hw_sim"] = hs_1[:cap_hwsim_12_staff] + hs_2[:cap_hwsim_12_staff] + hs_3p

    # 1b. Enforce VARIANCE.md §3.1 [P0] synth_hw era band: 20c_21c in [50%, 65%] (target ~57%), unknown <= 5%
    hw_sim_rows = by_dom.get("hw_sim", [])
    if len(hw_sim_rows) >= 20:
        s_20 = [r for r in hw_sim_rows if r["era"] == "20c_21c"]
        s_hist = [r for r in hw_sim_rows if r["era"] in ("<=18c", "19c")]
        s_unk = [r for r in hw_sim_rows if r["era"] == "unknown"]
        rng.shuffle(s_20)
        rng.shuffle(s_hist)
        rng.shuffle(s_unk)
        if s_20 and s_hist:
            # Target 57% 20c_21c, 43% historical (<=18c + 19c)
            max_hist_for_20 = int(round(len(s_20) * (0.43 / 0.57)))
            max_20_for_hist = int(round(len(s_hist) * (0.57 / 0.43)))
            kept_20 = s_20[: min(len(s_20), max_20_for_hist)] if len(s_20) / (len(s_20) + len(s_hist)) > 0.64 else s_20
            kept_hist = s_hist[: min(len(s_hist), max_hist_for_20)] if len(s_20) / (len(s_20) + len(s_hist)) < 0.51 else s_hist
            known_n = len(kept_20) + len(kept_hist)
            kept_unk = s_unk[: int(known_n * 0.04)]
            by_dom["hw_sim"] = kept_20 + kept_hist + kept_unk

    # 1c. Enforce VARIANCE.md §3.1 [P0] real_hw era floors: <=18c <= 45%, 19c >= 20%, 20c_21c >= 35%, unknown <= 5%
    real_hw_all = [r for k in ("real_hw_gold", "real_hw_pseudo", "real_hw_stitched") for r in by_dom.get(k, [])]
    if len(real_hw_all) >= 20:
        r_18 = [r for r in real_hw_all if r["era"] == "<=18c"]
        r_19 = [r for r in real_hw_all if r["era"] == "19c"]
        r_20 = [r for r in real_hw_all if r["era"] == "20c_21c"]
        r_unk = [r for r in real_hw_all if r["era"] == "unknown"]
        # Only rebalance if we have rows in all required eras and a P0 floor/cap would otherwise trip
        known_tot = len(r_18) + len(r_19) + len(r_20)
        if known_tot >= 20 and r_19 and r_20:
            if (len(r_18) / known_tot > 0.44) or (len(r_19) / known_tot < 0.21) or (len(r_20) / known_tot < 0.36):
                # Cap each era against the tightest bottleneck so <=18c <= 42%, 19c >= 21%, 20c_21c >= 37%
                max_total_by_19 = int(len(r_19) / 0.21)
                max_total_by_20 = int(len(r_20) / 0.37)
                target_known = min(known_tot, max_total_by_19, max_total_by_20)
                if target_known >= 20:
                    rng.shuffle(r_18)
                    rng.shuffle(r_19)
                    rng.shuffle(r_20)
                    rng.shuffle(r_unk)
                    k_18 = min(len(r_18), int(target_known * 0.40))
                    k_20 = min(len(r_20), max(int(target_known * 0.38), target_known - k_18 - len(r_19)))
                    k_19 = min(len(r_19), target_known - k_18 - k_20)
                    kept_real = r_18[:k_18] + r_19[:k_19] + r_20[:k_20] + r_unk[: int(target_known * 0.04)]
                    for k in ("real_hw_gold", "real_hw_pseudo", "real_hw_stitched"):
                        by_dom[k] = [r for r in kept_real if r["domain"] == k]

    # 2. Enforce real_hw_pseudo <= 15% of total non-NC music rows (preliminary)
    music_non_pseudo = sum(len(v) for k, v in by_dom.items() if k not in ("neg_control", "real_hw_pseudo"))
    max_pseudo = int(music_non_pseudo * 0.14 / 0.86)
    if len(by_dom.get("real_hw_pseudo", [])) > max_pseudo:
        rng.shuffle(by_dom["real_hw_pseudo"])
        by_dom["real_hw_pseudo"] = by_dom["real_hw_pseudo"][:max_pseudo]

    # 3. Balance neg_control to target_nc_rate (strictly inside [2.0%, 3.5%]) with category stratification
    #    (42% prose/program-notes with ZERO eviction of program_notes_hard_200, 30% blank staves,
    #     15% chord-lyric, 13% confounders; 50/50 clean/photo within each bucket).
    n_music = sum(len(v) for k, v in by_dom.items() if k != "neg_control")
    nc_pool = by_dom.get("neg_control", [])
    if n_music > 0 and nc_pool:
        desired_nc = min(len(nc_pool), int(round(n_music * target_nc_rate / (1.0 - target_nc_rate))))

        def _pick_5050(rows_in: List[Dict[str, Any]], quota: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
            if quota <= 0 or not rows_in:
                return [], list(rows_in)
            # Learn23-06: Within priority rows, put graphical `chord_lyric_sheet` FIRST so it is NEVER evicted!
            pri_gfx = [r for r in rows_in if r.get("_nc_priority") and str(r.get("neg_subtype") or "").lower() == "chord_lyric_sheet"]
            pri_other = [r for r in rows_in if r.get("_nc_priority") and str(r.get("neg_subtype") or "").lower() != "chord_lyric_sheet"]
            reg = [r for r in rows_in if not r.get("_nc_priority")]
            rng.shuffle(pri_gfx)
            rng.shuffle(pri_other)
            rng.shuffle(reg)
            pri = pri_gfx + pri_other
            # Take priority rows first (0 eviction for program_notes_hard_200!)
            chosen = pri[:quota]
            rem_pri = pri[quota:]
            need = quota - len(chosen)
            if need <= 0:
                return chosen, rem_pri + reg
            cur_clean = sum(1 for r in chosen if r["capture"] == "clean")
            cur_photo = sum(1 for r in chosen if r["capture"] == "photo")
            target_clean = quota // 2
            target_photo = quota - target_clean
            reg_clean = [r for r in reg if r["capture"] == "clean"]
            reg_photo = [r for r in reg if r["capture"] == "photo"]
            take_c = min(len(reg_clean), max(0, target_clean - cur_clean))
            take_p = min(len(reg_photo), max(0, target_photo - cur_photo))
            chosen.extend(reg_clean[:take_c])
            chosen.extend(reg_photo[:take_p])
            leftover = rem_pri + reg_clean[take_c:] + reg_photo[take_p:]
            if len(chosen) < quota and leftover:
                still = quota - len(chosen)
                chosen.extend(leftover[:still])
                leftover = leftover[still:]
            return chosen, leftover

        nc_weights = [
            ("prose_program", 0.32),
            ("chord_lyric", 0.28),
            ("blank_staves", 0.25),
            ("confounders", 0.15),
        ]
        by_nc_cat: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in nc_pool:
            by_nc_cat[r.get("_nc_bucket") or "confounders"].append(r)

        kept_nc: List[Dict[str, Any]] = []
        leftovers: List[Dict[str, Any]] = []
        for cat, wt in nc_weights:
            q = int(round(desired_nc * wt))
            # Never evict priority hard NC rows (program_notes_hard_200 & chord_lyric_hard_200)
            if cat in ("prose_program", "chord_lyric"):
                n_pri = sum(1 for r in by_nc_cat.get(cat, []) if r.get("_nc_priority"))
                q = max(q, min(desired_nc, n_pri))
            picked, rem = _pick_5050(by_nc_cat.get(cat, []), q)
            kept_nc.extend(picked)
            leftovers.extend(rem)
        if len(kept_nc) < desired_nc and leftovers:
            picked_extra, _ = _pick_5050(leftovers, desired_nc - len(kept_nc))
            kept_nc.extend(picked_extra)
        elif len(kept_nc) > desired_nc:
            # Trim non-priority rows only
            pri_k = [r for r in kept_nc if r.get("_nc_priority")]
            reg_k = [r for r in kept_nc if not r.get("_nc_priority")]
            rng.shuffle(reg_k)
            kept_nc = (pri_k + reg_k)[:desired_nc]
        by_dom["neg_control"] = kept_nc

    # 4. Per-domain photo/clean parity: bring every CLEAN_SOURCE_DOMAIN with >= 20 rows into [0.58, 0.65]
    pd_upgraded = 0
    if apply_photo_degrade:
        for dom in sorted(CLEAN_SOURCE_DOMAINS):
            drows = by_dom.get(dom, [])
            if len(drows) < 20:
                continue
            n_photo = sum(1 for r in drows if r["capture"] == "photo")
            cur_rate = n_photo / len(drows)
            if cur_rate < 0.57:
                need = int(round(target_photo_rate * len(drows))) - n_photo
                clean_indices = [
                    i
                    for i, r in enumerate(drows)
                    if r["capture"] == "clean"
                    and not (isinstance(r.get("provenance"), dict) and r["provenance"].get("degraded"))
                    and not PRE_DEGRADED_RE.search(pathlib.Path(r["image"]).name)
                ]
                rng.shuffle(clean_indices)
                pick = clean_indices[: max(0, min(need, len(clean_indices)))]
                if pick:
                    batch = [drows[i] for i in pick]
                    res = run_photo_degrade_cpu_batch(
                        batch, work_dir / f"pd_{dom}", seed=seed + zlib.crc32(dom.encode("utf-8")) % 10000
                    )
                    for b_i, row_i in enumerate(pick):
                        if b_i in res:
                            p_img, pw, ph = res[b_i]
                            drows[row_i]["image"] = p_img
                            drows[row_i]["width"] = pw
                            drows[row_i]["height"] = ph
                            drows[row_i]["capture"] = "photo"
                            drows[row_i]["orientation"] = "landscape" if pw > ph else "portrait"
                            pd_upgraded += 1

    # 4b. Clamp any remaining kept clean rows that had w > 2480, false _PRE_DEGRADED_RE match, or RGBA/alpha PNG (in parallel!)
    clamp_dir = work_dir / "clamped_clean"
    to_clamp: List[Dict[str, Any]] = []
    for drows in by_dom.values():
        for r in drows:
            if r.get("capture") != "clean":
                continue
            if r.get("_needs_clamp"):
                to_clamp.append(r)
                continue
            p_str = r.get("image", "")
            if p_str.lower().endswith(".png"):
                try:
                    with Image.open(p_str) as im:
                        if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
                            to_clamp.append(r)
                except Exception:
                    pass
    if to_clamp:
        print(f"[CLAMP] Downscaling/sanitizing {len(to_clamp)} kept clean images to <=2480px RGB (8 threads)...", flush=True)
        def _do_clamp(row: Dict[str, Any]) -> None:
            dst, cw, ch = clamp_clean_image_to_2480(pathlib.Path(row["image"]), clamp_dir, max_width=2480)
            row["image"] = norm_path(str(dst))
            row["width"] = int(cw)
            row["height"] = int(ch)
            row["orientation"] = "landscape" if cw > ch else "portrait"
            row["_needs_clamp"] = False

        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(_do_clamp, to_clamp))

    # 4c. Rename/clamp any kept photo rows missing `*_photo.jpg` suffix or width > 2480 (e.g. EXP-D8)
    photo_rename_dir = work_dir / "photo_renamed"
    to_photo_rename: List[Dict[str, Any]] = [
        r
        for drows in by_dom.values()
        for r in drows
        if r.get("capture") == "photo" and r.get("_needs_photo_rename")
    ]
    if to_photo_rename:
        print(f"[PHOTO-RENAME] Normalizing {len(to_photo_rename)} photo paths to *_photo.jpg (<=2480px)...", flush=True)
        def _do_photo_rename(row: Dict[str, Any]) -> None:
            dst, pw, ph = ensure_photo_jpg_path(pathlib.Path(row["image"]), photo_rename_dir, max_width=2480)
            row["image"] = norm_path(str(dst))
            row["width"] = int(pw)
            row["height"] = int(ph)
            row["orientation"] = "landscape" if pw > ph else "portrait"
            row["_needs_photo_rename"] = False

        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(_do_photo_rename, to_photo_rename))

    # 5. Flatten, strip internal keys, deduplicate by image path
    final_rows: List[Dict[str, Any]] = []
    seen_img: Set[str] = set()
    for dom in sorted(by_dom.keys()):
        for r in by_dom[dom]:
            key = r["image"].lower()
            if key in seen_img:
                continue
            seen_img.add(key)
            clean_r = {k: v for k, v in r.items() if not k.startswith("_")}
            final_rows.append(clean_r)

    rng.shuffle(final_rows)
    summary = {
        "total_rows": len(final_rows),
        "by_domain": dict(collections.Counter(r["domain"] for r in final_rows)),
        "by_capture": dict(collections.Counter(r["capture"] for r in final_rows)),
        "by_era": dict(collections.Counter(r["era"] for r in final_rows)),
        "by_tier": dict(collections.Counter(r["tier"] for r in final_rows)),
        "by_orientation": dict(collections.Counter(r["orientation"] for r in final_rows)),
        "printed_harm_pages": n_harm_pr,
        "printed_total": len(by_dom.get("printed", [])),
        "printed_harm_rate": round(n_harm_pr / max(1, len(by_dom.get("printed", []))), 4),
        "photo_degrade_cpu_upgraded": pd_upgraded,
    }
    return final_rows, summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & gate Iter 20/21 pure bekern-full manifest (VARIANCE.md v3).")
    ap.add_argument("--out", default=r"D:\tmp\uni_fullpage_iter20.jsonl")
    ap.add_argument("--summary-out", default=r"D:\tmp\uni_fullpage_iter20_summary.json")
    ap.add_argument("--work-dir", default=r"D:\tmp\iter20_prep")
    ap.add_argument("--extra-manifest", action="append", default=[], help="Extra manifest JSONL(s) (EXP-D8, Wave 5, 738 real-HW, etc.)")
    ap.add_argument("--bigband-wave-jsonl", default=None, help="Optional VARIANCE.md v4 Big Band / Concert Band / Brass Band wave JSONL")
    ap.add_argument("--pvg-wave-jsonl", default=None, help="Optional VARIANCE.md v4 PVG / Lead Sheet / chord-box wave JSONL")
    ap.add_argument("--perc-tab-wave-jsonl", default=None, help="Optional VARIANCE.md v4 1-line percussion + Dual Standard/TAB wave JSONL")
    ap.add_argument("--cutaway-parts-wave-jsonl", default=None, help="Optional VARIANCE.md v4 cutaway + 1-staff stand-parts wave JSONL")
    ap.add_argument("--no-defaults", action="store_true", help="Only load --extra-manifest paths")
    ap.add_argument("--v03-blocklist", default=str(DEFAULT_V03_BLOCKLIST))
    ap.add_argument("--bad-hw-blocklist", default=str(DEFAULT_BAD_HW_BLOCKLIST))
    ap.add_argument("--target-photo-rate", type=float, default=0.63)
    ap.add_argument("--target-nc-rate", type=float, default=0.028)
    ap.add_argument("--target-harm-rate", type=float, default=0.080)
    ap.add_argument("--max-iter19-legacy-nonharm", type=int, default=3500)
    ap.add_argument("--require-v01019-hwsim", action="store_true", help="Reject any hw_sim row whose generator != hw-score-sim@0.10.19")
    ap.add_argument("--cap-hwsim-12-staff", type=int, default=0, help="If >0, keep 100%% of 3/4/5+ staff hw_sim and cap 1-staff & 2-staff at <=N each")
    ap.add_argument("--no-photo-degrade", action="store_true")
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--pack-shards", action="store_true")
    ap.add_argument("--shards-dir", default=r"D:\tmp\iter20_shards")
    ap.add_argument("--shard-size", type=int, default=2000)
    ap.add_argument("--upload-hf", action="store_true", help="Upload packed shards + Colab manifest to HF datasets/iter20/")
    ap.add_argument("--hf-repo", default="gregoreesmaa/sheet-music-converter-omr")
    ap.add_argument("--hf-prefix", default="datasets/iter20")
    args = ap.parse_args()

    t0 = time.time()
    work_dir = pathlib.Path(args.work_dir)
    nfc_dir = work_dir / "nfc_bekerns"
    clamp_dir = work_dir / "clamped_clean"
    work_dir.mkdir(parents=True, exist_ok=True)

    bl = load_blocklists(
        pathlib.Path(args.v03_blocklist) if args.v03_blocklist else None,
        pathlib.Path(args.bad_hw_blocklist) if args.bad_hw_blocklist else None,
    )

    sources: List[Tuple[str, pathlib.Path]] = []
    if not args.no_defaults:
        sources.extend(DEFAULT_SOURCES)
    for ep in args.extra_manifest:
        p = pathlib.Path(ep)
        sources.append((p.parent.name + "_" + p.stem, p))
    for wave_tag, wave_path in (
        ("v4_bigband_wave", args.bigband_wave_jsonl),
        ("v4_pvg_wave", args.pvg_wave_jsonl),
        ("v4_perc_tab_wave", args.perc_tab_wave_jsonl),
        ("v4_cutaway_parts_wave", args.cutaway_parts_wave_jsonl),
    ):
        if wave_path:
            sources.append((wave_tag, pathlib.Path(wave_path)))

    stats: collections.Counter = collections.Counter()
    canonical_rows: List[Dict[str, Any]] = []

    for tag, path in sources:
        if not path.is_file():
            print(f"[SKIP] Missing manifest: {tag} ({path})", flush=True)
            continue
        kept_here = 0
        total_here = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                total_here += 1
                raw = json.loads(line)
                crow = canonicalize_row(
                    raw, tag, bl, nfc_dir, clamp_dir, stats,
                    require_v01019_hwsim=args.require_v01019_hwsim,
                )
                if crow is not None:
                    canonical_rows.append(crow)
                    kept_here += 1
        print(f"[LOAD] {tag:24s}: kept={kept_here:6d} / {total_here:6d}", flush=True)

    final_rows, summary = balance_and_assemble(
        canonical_rows,
        work_dir=work_dir,
        seed=args.seed,
        target_photo_rate=args.target_photo_rate,
        target_nc_rate=args.target_nc_rate,
        target_harm_rate=args.target_harm_rate,
        max_iter19_legacy_nonharm=args.max_iter19_legacy_nonharm,
        cap_hwsim_12_staff=args.cap_hwsim_12_staff,
        apply_photo_degrade=not args.no_photo_degrade,
    )
    summary["filter_stats"] = dict(stats.most_common())
    summary["elapsed_s"] = round(time.time() - t0, 1)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".jsonl.tmp")
    with tmp_out.open("w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_out.replace(out_path)

    sum_path = pathlib.Path(args.summary_out)
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {len(final_rows)} rows -> {out_path} in {summary['elapsed_s']}s", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    if args.pack_shards:
        shards_dir = pathlib.Path(args.shards_dir)
        colab_m = shards_dir / "uni_fullpage_iter20_colab.jsonl"
        shard_paths = pack_iter20_shards(final_rows, shards_dir, colab_m, shard_size=args.shard_size)
        print(f"[PACKED] Colab manifest -> {colab_m} ({len(shard_paths)} shards)", flush=True)
        if args.upload_hf:
            from huggingface_hub import HfApi  # type: ignore

            api = HfApi()
            pfx = args.hf_prefix.strip("/")
            to_upload: List[Tuple[pathlib.Path, str]] = [
                (colab_m, f"{pfx}/uni_fullpage_iter20_colab.jsonl"),
                (sum_path, f"{pfx}/manifest_summary.json"),
            ]
            for sp in shard_paths:
                to_upload.append((sp, f"{pfx}/shards/{sp.name}"))
            total_mb = sum(p.stat().st_size for p, _ in to_upload) / (1024**2)
            print(f"[HF-UPLOAD] Uploading {len(to_upload)} files ({total_mb:.1f} MB) -> {args.hf_repo}/{pfx}/ ...", flush=True)
            for local_p, remote_p in to_upload:
                api.upload_file(
                    path_or_fileobj=str(local_p),
                    path_in_repo=remote_p,
                    repo_id=args.hf_repo,
                    repo_type="dataset",
                )
                print(f"[HF-UPLOAD] Uploaded {remote_p} ({local_p.stat().st_size / (1024**2):.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

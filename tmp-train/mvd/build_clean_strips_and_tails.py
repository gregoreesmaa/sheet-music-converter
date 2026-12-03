#!/usr/bin/env python3
"""
Gap-T6 (`clean-strips-and-repertoire`):
Fixes 3 major training-data gaps from Audit-Train-Data (CPU-only, zero bytes on C:):
  1. Purge quarantined `deb_*` (and any NC/eval-overlapping) strips from
     `D:\\tmp\\real-hw-strips-iter7\\` -> `D:\\tmp\\real-hw-strips-clean-v2\\`.
  2. Deterministic composer/date/archive/catalog `era` metadata backfill across
     `hw_scale_100x` manifests (`26.2% -> <=5%` unknown) ->
     `D:\\tmp\\hw_scale_100x\\era_backfill_report.json` + sidecar JSONLs.
  3. Curate missing repertoire tails from already-banked permissive PD digital
     score pools -> `D:\\tmp\\hw_scale_100x\\repertoire_tails\\manifest.jsonl`.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import time
import zipfile
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

# Ensure all temp files stay on D: (zero bytes on C:)
os.environ["TEMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TMPDIR"] = r"D:\tmp\rerender_full\tmp"
os.makedirs(r"D:\tmp\rerender_full\tmp", exist_ok=True)

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_MVD_DIR = pathlib.Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import bekern_canon  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Policy Lists
# ---------------------------------------------------------------------------

QUARANTINE_SUBSTRINGS = (
    "deb_",
    "debussy",
    "cvc-muscima",
    "muscima",
    "hw-mozart-k458",
    "mozart-k458",
    "k458",
    "openewld",
    "doremi",
    "gallica",
    "bnf",
    "btv1b",
    "rism-pdm-hw-intl",
)

PERMISSIVE_LICENSE_TOKENS = (
    "cc0",
    "pdm",
    "public domain",
    "cc-by-4.0",
    "cc-by-3.0",
    "cc-by",
    "mit",
    "bsd",
    "apache",
    "pd",
)

FORBIDDEN_LICENSE_TOKENS = (
    "nc",
    "non-commercial",
    "noncommercial",
    "nd",
    "no-derivatives",
    "all rights reserved",
    "arr",
    "copyrighted",
    "gallica",
)

SUITE31_MANIFEST = REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"
NORTHSTAR_MANIFEST = pathlib.Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json")
GATE20_EXCLUSION = REPO_ROOT / "data-gen" / "score-corpus" / "gate20" / "exclusion.json"

STRIPS_SRC_DIR = pathlib.Path(r"D:\tmp\real-hw-strips-iter7")
STRIPS_OUT_DIR = pathlib.Path(r"D:\tmp\real-hw-strips-clean-v2")

HW_SCALE_DIR = pathlib.Path(r"D:\tmp\hw_scale_100x")
ERA_REPORT_PATH = HW_SCALE_DIR / "era_backfill_report.json"
REPERTOIRE_OUT_DIR = HW_SCALE_DIR / "repertoire_tails"
PRE_ENGRAVED_DIR = HW_SCALE_DIR / "pre_engraved"

RE_XML_RIGHTS = re.compile(r"<rights[^>]*>(.*?)</rights>", re.I | re.S)
RE_XML_COPYRIGHT = re.compile(r"(?:©|\bcopyright\b|\ball\s+rights\s+reserved\b)", re.I)


def normalize_allowlist_license(lic: str) -> Optional[str]:
    """Map license string to strict VARIANCE.md §6.1 allowlist or return None."""
    if not lic:
        return None
    low = lic.lower().strip()
    if re.search(r"(^|[^a-z])(nc|nd|arr)([^a-z]|$)", low):
        return None
    for bad in (
        "non-commercial",
        "noncommercial",
        "no-derivatives",
        "all rights reserved",
        "copyrighted",
        "in copyright",
        "gallica",
        "cc-by-3.0",
        "cc-by 3.0",
        "cc by 3.0",
        "licenses/by/3.0",
    ):
        if bad in low:
            return None
    if any(k in low for k in ("cc0", "cc-zero", "publicdomain/zero/1.0")):
        return "CC0 1.0"
    if any(k in low for k in ("pdm", "public domain mark", "publicdomain/mark/1.0")):
        return "PDM 1.0"
    if any(k in low for k in ("cc-by-4.0", "cc-by 4.0", "cc by 4.0", "licenses/by/4.0")):
        return "CC-BY 4.0"
    if re.search(r"(^|[^a-z])mit([^a-z]|$)", low):
        return "MIT"
    if "apache-2.0" in low or "apache 2.0" in low:
        return "Apache-2.0"
    return None


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_quarantined_name(text: str) -> Optional[str]:
    low = (text or "").lower()
    for q in QUARANTINE_SUBSTRINGS:
        if q in low:
            return q
    return None


def is_permissive_license(lic: str) -> bool:
    return normalize_allowlist_license(lic) is not None


_CATALOG_SLUG_RE = re.compile(
    r"(?:^|[^a-z0-9])((?:op|bwv|kv?|d|hwv|hob|woo)[-._\s]?\d+)(?:[^a-z0-9]|$)",
    re.I,
)
_COMPACT_CATALOG_RE = re.compile(r"\b(op|bwv|kv?|d|hwv|hob|woo)[-._\s]+(\d+)", re.I)


def _norm_eval_token(s: str) -> str:
    return re.sub(r"[-_\s]+", "-", (s or "").strip().lower()).strip("-")


def _add_eval_slug(slugs: Set[str], raw: str) -> None:
    v = (raw or "").strip().lower()
    if not v:
        return
    slugs.add(v)
    norm = _norm_eval_token(v)
    if norm:
        slugs.add(norm)
    for prefix in ("work-", "hw-", "hw_", "cdr-", "rwp-", "als-", "hwm-", "anchor-"):
        if v.startswith(prefix):
            stripped = v[len(prefix) :]
            if stripped:
                slugs.add(stripped)
                sn = _norm_eval_token(stripped)
                if sn:
                    slugs.add(sn)
    # Extract >=4-char catalog slugs (e.g. d810, op133, op135, k464, bwv66)
    for m in _CATALOG_SLUG_RE.finditer(v):
        compact = re.sub(r"[-._\s]+", "", m.group(1).lower())
        if len(compact) >= 4:
            slugs.add(compact)


def match_eval_slug(eval_tokens: Set[str], *fields: str) -> Optional[str]:
    """Check raw, hyphen/underscore-normalized, and compact-catalog fields against eval_tokens."""
    for f in fields:
        if not f:
            continue
        low = f.lower()
        norm = _norm_eval_token(f)
        compact = _COMPACT_CATALOG_RE.sub(r"\1\2", low)
        for tok in eval_tokens:
            if len(tok) < 4:
                continue
            if len(tok) < 6:
                pat = rf"(?:^|[^a-z0-9]){re.escape(tok)}(?:[^a-z0-9]|$)"
                if re.search(pat, low) or re.search(pat, compact):
                    return tok
            else:
                if tok in low or tok in norm or tok in compact:
                    return tok
    return None


def load_eval_exclusion_sets() -> Tuple[Set[str], Set[str]]:
    """Return (eval_slugs_and_work_ids_lower, eval_image_sha256s)."""
    slugs: Set[str] = set()
    hashes: Set[str] = set()

    if SUITE31_MANIFEST.exists():
        data = json.loads(SUITE31_MANIFEST.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else data.get("pieces", data.get("items", []))
        for item in items:
            if not isinstance(item, dict):
                continue
            for k in ("slug", "work_id", "id", "piece_id"):
                _add_eval_slug(slugs, str(item.get(k) or ""))
            for sub_k in ("clean", "photo"):
                sub = item.get(sub_k)
                if isinstance(sub, dict):
                    s_sha = str(sub.get("sha256") or "").strip().lower()
                    if s_sha:
                        hashes.add(s_sha)
                    f_rel = str(sub.get("file") or "").strip()
                    if f_rel:
                        fp = SUITE31_MANIFEST.parent / f_rel
                        if fp.exists() and not s_sha:
                            hashes.add(sha256_file(fp))
            for k in ("clean_img", "photo_img", "image_path", "image"):
                p = str(item.get(k) or "").strip()
                if p:
                    fp = pathlib.Path(p)
                    if not fp.is_absolute():
                        fp = SUITE31_MANIFEST.parent / fp
                    if fp.exists():
                        hashes.add(sha256_file(fp))

    if GATE20_EXCLUSION.exists():
        try:
            g20 = json.loads(GATE20_EXCLUSION.read_text(encoding="utf-8"))
            vals: Iterable[Any] = (
                (item for v in g20.values() if isinstance(v, list) for item in v)
                if isinstance(g20, dict)
                else (g20 if isinstance(g20, list) else ())
            )
            for item in vals:
                _add_eval_slug(slugs, str(item or ""))
        except Exception:
            pass

    if NORTHSTAR_MANIFEST.exists():
        data = json.loads(NORTHSTAR_MANIFEST.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else data.get("items", data.get("pages", data.get("pieces", [])))
        for item in items:
            if not isinstance(item, dict):
                continue
            for k in ("work_id", "page_id", "slug", "paired_anchor_id"):
                _add_eval_slug(slugs, str(item.get(k) or ""))
            s_sha = str(item.get("sha256") or item.get("image_sha256") or "").strip().lower()
            if s_sha:
                hashes.add(s_sha)
            p = str(item.get("image_path") or "").strip()
            if p:
                fp = pathlib.Path(p)
                if not fp.is_absolute():
                    fp = NORTHSTAR_MANIFEST.parent / fp
                if fp.exists() and not s_sha:
                    hashes.add(sha256_file(fp))

    return slugs, hashes


# ---------------------------------------------------------------------------
# PART 1: Purge Quarantined `deb_*` Strips -> D:\tmp\real-hw-strips-clean-v2\
# ---------------------------------------------------------------------------

def build_clean_strips(
    src_dir: pathlib.Path = STRIPS_SRC_DIR,
    out_dir: pathlib.Path = STRIPS_OUT_DIR,
) -> Dict[str, Any]:
    t0 = time.time()
    eval_slugs, eval_hashes = load_eval_exclusion_sets()

    # Build clean output directory (remove stale files from previous runs of this script)
    out_dir.mkdir(parents=True, exist_ok=True)
    for existing in out_dir.iterdir():
        if existing.is_file():
            existing.unlink()

    img_exts = {".png", ".jpg", ".jpeg"}
    images = sorted(f for f in src_dir.iterdir() if f.is_file() and f.suffix.lower() in img_exts)

    purged_by_reason: Dict[str, int] = collections.Counter()
    kept_by_family: Dict[str, int] = collections.Counter()
    manifest_rows: List[Dict[str, Any]] = []
    quarantined_kept = 0
    eval_overlap_kept = 0
    missing_pair = 0

    # Extract specific work identifiers from eval_slugs that could collide with strips (>=4-char catalog slugs)
    eval_tokens = {s for s in eval_slugs if len(s) >= 4}
    seen_image_shas: Set[str] = set()
    canonicalized_count = 0

    for img_path in images:
        stem = img_path.stem
        bekern_path = src_dir / f"{stem}-bekern.txt"

        q_hit = is_quarantined_name(img_path.name)
        if q_hit is not None:
            purged_by_reason[f"quarantine:{q_hit}"] += 1
            continue

        # Check eval slug overlap (e.g. hw-mozart-k464, hw-mozart-k387, hw-mozart-k421, mozart-k458)
        ev_hit = match_eval_slug(eval_tokens, stem, img_path.name)
        if ev_hit is not None:
            purged_by_reason[f"eval_slug:{ev_hit}"] += 1
            continue

        if not bekern_path.exists() or bekern_path.stat().st_size == 0 or img_path.stat().st_size == 0:
            missing_pair += 1
            purged_by_reason["missing_or_empty_pair"] += 1
            continue

        img_sha = sha256_file(img_path)
        if img_sha in eval_hashes:
            purged_by_reason["eval_sha256"] += 1
            continue

        # Deduplicate bit-identical strips (e.g. 16x Mozart moz_r00..moz_r15 copies)
        if img_sha in seen_image_shas:
            purged_by_reason["duplicate_image_sha256"] += 1
            continue
        seen_image_shas.add(img_sha)

        # Offline degraded strips (_d0/_d1.jpg) MUST end in *_photo.jpg without _d\d+_photo (VARIANCE.md §4.2)
        m_deg = re.search(r"_d(\d+)$", stem)
        is_degraded = bool(m_deg) or stem.endswith("_photo")
        if m_deg:
            # Replace _d0/_d1 with _v0_photo/_v1_photo so _DOUBLE_DEG_NAME_RE never fires and d0/d1 never collide
            out_stem = re.sub(r"_d(\d+)$", r"_v\1_photo", stem)
            out_ext = ".jpg" if img_path.suffix.lower() in (".jpg", ".jpeg") else img_path.suffix.lower()
            dst_img = out_dir / f"{out_stem}{out_ext}"
            dst_bek = out_dir / f"{out_stem}-bekern.txt"
        else:
            out_stem = stem
            dst_img = out_dir / img_path.name
            dst_bek = out_dir / bekern_path.name

        # Hardlink image into out_dir (0 extra bytes on D:) and write canonicalized bekern as a fresh file
        try:
            os.link(img_path, dst_img)
        except OSError:
            shutil.copy2(img_path, dst_img)
        raw_bek = bekern_path.read_text(encoding="utf-8", errors="replace")
        canon_bek = bekern_canon.canonicalize_bekern_text(raw_bek)
        if canon_bek != raw_bek.strip():
            canonicalized_count += 1
        dst_bek.write_text(canon_bek + "\n", encoding="utf-8")

        fam = stem.split("_")[0].lower()
        kept_by_family[fam] += 1

        try:
            with Image.open(img_path) as im:
                w, h = im.size
            orient = "landscape" if w >= h else "portrait"
        except Exception:
            orient = "landscape"

        if fam == "moz":
            src_name = "real_hw_mozart_sq_bl_pd"
            lic = "PDM 1.0"
            domain = "real_hw_stitched"
            generator = "real_archive@v1"
            era = "<=18c"
            style = "classical_chamber"
            purpose = "autograph_strip"
            tier = "T4_quartet_satb"
        elif fam == "hwsim":
            src_name = "hw_score_sim_pd"
            lic = "CC0 1.0"
            domain = "hw_sim"
            generator = "hw_score_sim@v1"
            era = "19c"
            style = "synthetic_strip"
            purpose = "strip_training"
            tier = "T3_keyboard"
        else:
            src_name = f"strips_{fam}"
            lic = "PDM 1.0"
            domain = "real_hw_stitched"
            generator = "real_archive@v1"
            era = "19c"
            style = "historical_strip"
            purpose = "strip_training"
            tier = "T3_keyboard"

        manifest_rows.append(
            {
                # 14-field Canonical Row Schema (VARIANCE.md §6.2)
                "image": str(dst_img),
                "bekerns": [str(dst_bek)],
                "layer_mask": 14,
                "domain": domain,
                "license": lic,
                "source_id": f"{src_name}:{out_stem}",
                "xml_ref": None,
                "generator": generator,
                "capture": "photo" if is_degraded else "clean",
                "era": era,
                "style": style,
                "purpose": purpose,
                "tier": tier,
                "orientation": orient,
                # Legacy convenience metadata
                "stem": out_stem,
                "image_path": str(dst_img),
                "bekern_path": str(dst_bek),
                "family": fam,
                "source": src_name,
                "image_sha256": img_sha,
                "bekern_bytes": dst_bek.stat().st_size,
            }
        )

    # Independent post-write verification pass on out_dir
    out_imgs = [f for f in out_dir.iterdir() if f.is_file() and f.suffix.lower() in img_exts]
    for f in out_imgs:
        if is_quarantined_name(f.name) is not None:
            quarantined_kept += 1
        if match_eval_slug(eval_tokens, f.stem, f.name) is not None:
            eval_overlap_kept += 1

    manifest_path = out_dir / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        for row in manifest_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "source_dir": str(src_dir),
        "output_dir": str(out_dir),
        "manifest_path": str(manifest_path),
        "input_strip_count": len(images),
        "kept_strip_count": len(manifest_rows),
        "verified_output_image_count": len(out_imgs),
        "purged_total": len(images) - len(manifest_rows),
        "purged_by_reason": dict(sorted(purged_by_reason.items())),
        "kept_by_family": dict(sorted(kept_by_family.items())),
        "quarantined_rows_in_output": quarantined_kept,
        "eval_overlap_rows_in_output": eval_overlap_kept,
        "missing_pair_rows": missing_pair,
        "canonicalized_bekern_count": canonicalized_count,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    report_path = out_dir / "clean_strips_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# PART 2: Deterministic `era` Metadata Backfill (26.2% -> <=5% unknown)
# ---------------------------------------------------------------------------

# Deterministic musicological composer -> era map based on birth/death dates:
#   <=18c   : death <= 1810 (or Baroque/Classical active primarily <=1800)
#   19c     : Romantic / 19th-century (1811 <= death <= 1915 and birth < 1865)
#   20c_21c : Late-19c/20c/21c (death > 1915 or birth >= 1865)
COMPOSER_ERA_MAP: Dict[str, str] = {
    # <=18c (Renaissance / Baroque / Classical)
    "bach": "<=18c",
    "j. s. bach": "<=18c",
    "johann sebastian bach": "<=18c",
    "cpe_bach": "<=18c",
    "c. p. e. bach": "<=18c",
    "carl philipp emanuel bach": "<=18c",
    "jc_bach": "<=18c",
    "johann christian bach": "<=18c",
    "wf_bach": "<=18c",
    "wilhelm friedemann bach": "<=18c",
    "mozart": "<=18c",
    "w. a. mozart": "<=18c",
    "wolfgang amadeus mozart": "<=18c",
    "leopold mozart": "<=18c",
    "haydn": "<=18c",
    "joseph haydn": "<=18c",
    "michael haydn": "<=18c",
    "handel": "<=18c",
    "händel": "<=18c",
    "haendel": "<=18c",
    "vivaldi": "<=18c",
    "scarlatti": "<=18c",
    "domenico scarlatti": "<=18c",
    "alessandro scarlatti": "<=18c",
    "telemann": "<=18c",
    "corelli": "<=18c",
    "purcell": "<=18c",
    "monteverdi": "<=18c",
    "lully": "<=18c",
    "rameau": "<=18c",
    "couperin": "<=18c",
    "charpentier": "<=18c",
    "zelenka": "<=18c",
    "heinichen": "<=18c",
    "pisendel": "<=18c",
    "hasse": "<=18c",
    "graun": "<=18c",
    "fasch": "<=18c",
    "quantz": "<=18c",
    "buxtehude": "<=18c",
    "pachelbel": "<=18c",
    "pergolesi": "<=18c",
    "gluck": "<=18c",
    "boccherini": "<=18c",
    "cimarosa": "<=18c",
    "paisiello": "<=18c",
    "salieri": "<=18c",
    "dittersdorf": "<=18c",
    "stamitz": "<=18c",
    "sammartini": "<=18c",
    "tartini": "<=18c",
    "albinoni": "<=18c",
    "marcello": "<=18c",
    "galuppi": "<=18c",
    "jommelli": "<=18c",
    "caldar": "<=18c",
    "caldara": "<=18c",
    "fux": "<=18c",
    "albrechtsberger": "<=18c",
    "palestrina": "<=18c",
    "lasso": "<=18c",
    "lassus": "<=18c",
    "victoria": "<=18c",
    "byrd": "<=18c",
    "tallis": "<=18c",
    "desprez": "<=18c",
    "josquin": "<=18c",
    "senfl": "<=18c",
    "isaac": "<=18c",
    "schütz": "<=18c",
    "schutz": "<=18c",
    "schein": "<=18c",
    "scheidt": "<=18c",
    "praetorius": "<=18c",
    "frescobaldi": "<=18c",
    "froberger": "<=18c",
    "biber": "<=18c",
    "muffat": "<=18c",
    "mattheson": "<=18c",
    "kirnberger": "<=18c",
    "marpurg": "<=18c",
    "benda": "<=18c",
    "myslivecek": "<=18c",
    "mysliveček": "<=18c",
    "vanhal": "<=18c",
    "wanhal": "<=18c",
    "kozeluch": "<=18c",
    "koželuch": "<=18c",
    "pleyel": "<=18c",
    "viotti": "<=18c",
    "kuhlau": "<=18c",
    "piccinni": "<=18c",
    "sacchini": "<=18c",
    "traetta": "<=18c",
    "anfossi": "<=18c",
    "sarti": "<=18c",
    "gretry": "<=18c",
    "grétry": "<=18c",
    "gossec": "<=18c",
    "méhul": "<=18c",
    "mehul": "<=18c",
    "soler": "<=18c",
    "duran": "<=18c",
    "dankowski": "<=18c",  # Wojciech Dankowski (c.1760-c.1810)
    "żebrowski": "<=18c",  # Marcin Józef Żebrowski (1710-1792)
    "zebrowski": "<=18c",
    "zeidler": "<=18c",    # Józef Zeidler (c.1744-1806)
    "gołąbek": "<=18c",    # Jakub Gołąbek (1739-1789)
    "golabek": "<=18c",
    "wański": "<=18c",     # Jan Wański (1756-1830) -> classical
    "wanski": "<=18c",
    "gorczycki": "<=18c",  # Grzegorz Gerwazy Gorczycki (c.1665-1734)
    "mielczewski": "<=18c",
    "pękiel": "<=18c",
    "pekiel": "<=18c",
    "szarzyński": "<=18c",
    "szarzynski": "<=18c",
    "rodowski": "<=18c",   # 18c Polish monastery manuscripts (Jasna Góra / Częstochowa)
    "pakulski": "<=18c",   # Jakub Pakulski (18c Polish composer)
    "nowakiewicz": "<=18c",  # 18c Polish monastery composer
    "gessel": "<=18c",     # 18c Silesian/Polish composer
    "anhalt": "<=18c",     # J. G. Anhalt (18c)
    "schwerdtner": "<=18c",  # Ignaz Schwerdtner (18c)
    "leone": "<=18c",
    "vinders": "<=18c",
    "gascongne": "<=18c",
    "courtois": "<=18c",
    "perckhover": "<=18c",
    "grosse": "<=18c",
    "homilius": "<=18c",
    "krebs": "<=18c",
    "stölzel": "<=18c",
    "stolzel": "<=18c",
    "porpora": "<=18c",
    "leo": "<=18c",
    "vinci": "<=18c",
    "durante": "<=18c",
    "lotti": "<=18c",
    "bononcini": "<=18c",
    "cont": "<=18c",
    "conti": "<=18c",
    "keiser": "<=18c",
    "kuhnau": "<=18c",
    "fischer": "<=18c",
    "walther": "<=18c",
    "tunder": "<=18c",
    "weisse": "<=18c",
    "weiss": "<=18c",
    "reichardt": "<=18c",
    "zelter": "<=18c",
    "eybler": "<=18c",
    "süssmayr": "<=18c",
    "sussmayr": "<=18c",
    "krommer": "<=18c",
    "reicha": "<=18c",
    "cambini": "<=18c",
    "giardini": "<=18c",
    "abel": "<=18c",
    "cannabich": "<=18c",
    "holzbauer": "<=18c",
    "richter": "<=18c",
    "filt": "<=18c",
    "filtz": "<=18c",
    "wagenseil": "<=18c",
    "monn": "<=18c",
    "gassmann": "<=18c",
    "starzer": "<=18c",
    "hofmann": "<=18c",
    "ordonez": "<=18c",
    "poglietti": "<=18c",
    "kerll": "<=18c",
    "schmelzer": "<=18c",
    "draghi": "<=18c",
    "stradella": "<=18c",
    "legrenzi": "<=18c",
    "cavalli": "<=18c",
    "cesti": "<=18c",
    "carissimi": "<=18c",
    "rossi": "<=18c",
    "merula": "<=18c",
    "gabrieli": "<=18c",
    "marenzio": "<=18c",
    "gesualdo": "<=18c",
    "morales": "<=18c",
    "guerrero": "<=18c",
    "cabezón": "<=18c",
    "sweelinck": "<=18c",
    "hassler": "<=18c",
    "ecard": "<=18c",
    "eccard": "<=18c",
    "lechner": "<=18c",
    "hofhaimer": "<=18c",
    "finck": "<=18c",
    "stoltzer": "<=18c",
    "walter": "<=18c",

    # 19c (Romantic / 19th-century)
    "beethoven": "19c",
    "schubert": "19c",
    "chopin": "19c",
    "schumann": "19c",
    "cschumann": "19c",
    "clara schumann": "19c",
    "mendelssohn": "19c",
    "hensel": "19c",
    "fanny hensel": "19c",
    "brahms": "19c",
    "liszt": "19c",
    "wagner": "19c",
    "verdi": "19c",
    "rossini": "19c",
    "bellini": "19c",
    "donizetti": "19c",
    "weber": "19c",
    "cherubini": "19c",
    "clementi": "19c",
    "hummel": "19c",
    "czerny": "19c",
    "spohr": "19c",
    "paganini": "19c",
    "berlioz": "19c",
    "meyerbeer": "19c",
    "auber": "19c",
    "halévy": "19c",
    "halevy": "19c",
    "boieldieu": "19c",
    "herold": "19c",
    "hérold": "19c",
    "adam": "19c",
    "gounod": "19c",
    "bizet": "19c",
    "offenbach": "19c",
    "delibes": "19c",
    "franck": "19c",
    "lalo": "19c",
    "chabrier": "19c",
    "chausson": "19c",
    "massenet": "19c",
    "saint-saëns": "19c",
    "saint-saens": "19c",
    "fauré": "19c",
    "faure": "19c",
    "bruckner": "19c",
    "mahler": "19c",
    "wolf": "19c",
    "cornelius": "19c",
    "rheinberger": "19c",
    "reger": "19c",
    "bruch": "19c",
    "raff": "19c",
    "reinecke": "19c",
    "lortzing": "19c",
    "marschner": "19c",
    "nicolai": "19c",
    "flotow": "19c",
    "humperdinck": "19c",
    "strauss": "19c",
    "lanner": "19c",
    "suppé": "19c",
    "suppe": "19c",
    "millöcker": "19c",
    "dvořák": "19c",
    "dvorak": "19c",
    "smetana": "19c",
    "fibich": "19c",
    "grieg": "19c",
    "svendsen": "19c",
    "gade": "19c",
    "tchaikovsky": "19c",
    "tschaikowsky": "19c",
    "mussorgsky": "19c",
    "borodin": "19c",
    "rimsky-korsakov": "19c",
    "balakirev": "19c",
    "glinka": "19c",
    "rubinstein": "19c",
    "glazunov": "19c",
    "lyadov": "19c",
    "arensky": "19c",
    "sullivan": "19c",
    "parry": "19c",
    "stanford": "19c",
    "elgar": "19c",
    "field": "19c",
    "moscheles": "19c",
    "kalkbrenner": "19c",
    "thalberg": "19c",
    "alkan": "19c",
    "heller": "19c",
    "kullak": "19c",
    "gottschalk": "19c",
    "foster": "19c",
    "macdowell": "19c",
    "sousa": "19c",
    "sor": "19c",
    "giuliani": "19c",
    "carcassi": "19c",
    "carulli": "19c",
    "aguado": "19c",
    "legnani": "19c",
    "mertz": "19c",
    "tárrega": "19c",
    "tarrega": "19c",
    "albéniz": "19c",
    "albeniz": "19c",
    "granados": "19c",
    "sarasate": "19c",
    "ponchielli": "19c",
    "boito": "19c",
    "catalani": "19c",
    "leoncavallo": "19c",
    "mascăgni": "19c",
    "mascagni": "19c",
    "puccini": "19c",
    "mercădan": "19c",
    "mercadante": "19c",
    "pacini": "19c",
    "spontini": "19c",
    "paer": "19c",
    "mayr": "19c",
    "kurpinski": "19c",     # Karol Kurpiński (1785-1857)
    "kurpiński": "19c",
    "moniuszko": "19c",     # Stanisław Moniuszko (1819-1872)
    "elsner": "19c",        # Józef Elsner (1769-1854)
    "dobrzynski": "19c",    # Ignacy Feliks Dobrzyński (1807-1867)
    "dobrzyński": "19c",
    "ogiński": "19c",       # Michał Kleofas Ogiński (1765-1833)
    "oginski": "19c",
    "lipiński": "19c",      # Karol Lipiński (1790-1861)
    "lipinski": "19c",
    "wieniawski": "19c",    # Henryk Wieniawski (1835-1880)
    "noskowski": "19c",     # Zygmunt Noskowski (1846-1909)
    "żeleński": "19c",      # Władysław Żeleński (1837-1921)
    "zelenski": "19c",
    "zarzycki": "19c",      # Aleksander Zarzycki (1834-1895)
    "karłowicz": "19c",     # Mieczysław Karłowicz (1876-1909)
    "karlowicz": "19c",
    "lessel": "19c",        # Franciszek Lessel (1780-1838)
    "szymanowska": "19c",   # Maria Szymanowska (1789-1831)
    "nowakowski": "19c",    # Józef Nowakowski (1800-1865)
    "krogulski": "19c",     # Józef Władysław Krogulski (1815-1842)
    "mirecki": "19c",       # Franciszek Mirecki (1791-1862)
    "stefani": "19c",       # Józef Stefani (1800-1876)
    "brzowski": "19c",      # Józef Brzowski (1805-1888)
    "fontana": "19c",       # Julian Fontana (1810-1869)
    "soliva": "19c",        # Carlo Evasio Soliva (1791-1853)
    "franz": "19c",         # Robert Franz (1815-1892)
    "loewe": "19c",         # Carl Loewe (1796-1869)
    "lachner": "19c",       # Franz Lachner (1803-1890)
    "goldmark": "19c",
    "volkmann": "19c",
    "kiel": "19c",
    "hiller": "19c",
    "jadassohn": "19c",
    "bargiel": "19c",
    "jens": "19c",
    "jensen": "19c",
    "herz": "19c",
    "diabelli": "19c",
    "kuhlau": "19c",
    "onslow": "19c",
    "ries": "19c",
    "dussek": "19c",
    "field": "19c",
    "vorisek": "19c",
    "voříšek": "19c",
    "tomášek": "19c",
    "tomasek": "19c",
    "neukomm": "19c",
    "lindpaintner": "19c",
    "kreutzer": "19c",
    "rode": "19c",
    "baillot": "19c",
    "dancla": "19c",
    "beriot": "19c",
    "bériot": "19c",
    "vieuxtemps": "19c",
    "ernst": "19c",
    "david": "19c",
    "joachim": "19c",
    "servais": "19c",
    "popper": "19c",
    "dotzauer": "19c",
    "kummer": "19c",
    "romberg": "19c",
    "goltermann": "19c",
    "bottesini": "19c",
    "boehm": "19c",
    "böhm": "19c",
    "furstenau": "19c",
    "fürstenau": "19c",
    "baermann": "19c",
    "crusell": "19c",
    "danzi": "19c",
    "gallay": "19c",
    "arban": "19c",
    "merkel": "19c",
    "ritter": "19c",
    "widor": "19c",
    "guilmant": "19c",
    "boëllmann": "19c",
    "boellmann": "19c",
    "lefebure-wely": "19c",
    "smart": "19c",
    "wesley": "19c",
    "stainer": "19c",
    "barnby": "19c",
    "dykes": "19c",

    # 20c_21c (Early-20c PD & Modern)
    "paderewski": "20c_21c",   # Ignacy Jan Paderewski (1860-1941)
    "szymanowski": "20c_21c",  # Karol Szymanowski (1882-1937)
    "adamus": "20c_21c",       # Henryk Adamus (1880-1950)
    "surzynski": "20c_21c",    # Mieczysław Surzyński (1866-1924)
    "surzyński": "20c_21c",
    "nowowiejski": "20c_21c",  # Feliks Nowowiejski (1877-1946)
    "melcer": "20c_21c",       # Henryk Melcer (1869-1928)
    "stojs": "20c_21c",
    "stojowski": "20c_21c",    # Zygmunt Stojowski (1870-1946)
    "rozycki": "20c_21c",      # Ludomir Różycki (1883-1953)
    "różycki": "20c_21c",
    "statkowski": "20c_21c",   # Roman Statkowski (1859-1925)
    "niewiadomski": "20c_21c", # Stanisław Niewiadomski (1859-1936)
    "mlodziejowski": "20c_21c",
    "gall": "20c_21c",         # Jan Gall (1856-1912)
    "tobias": "20c_21c",       # Rudolf Tobias (1873-1918)
    "kapp": "20c_21c",         # Artur Kapp (1878-1952)
    "saar": "20c_21c",         # Mart Saar (1882-1963)
    "satie": "20c_21c",        # Erik Satie (1866-1925)
    "ravel": "20c_21c",        # Maurice Ravel (1875-1937)
    "scriabin": "20c_21c",     # Alexander Scriabin (1872-1915)
    "skryabin": "20c_21c",
    "rachmaninoff": "20c_21c", # Sergei Rachmaninoff (1873-1943)
    "rachmaninov": "20c_21c",
    "bartok": "20c_21c",       # Béla Bartók (1881-1945)
    "bartók": "20c_21c",
    "schoenberg": "20c_21c",
    "schönberg": "20c_21c",
    "webern": "20c_21c",
    "berg": "20c_21c",
    "busoni": "20c_21c",
    "nielsen": "20c_21c",
    "sibelius": "20c_21c",
    "janáček": "20c_21c",
    "janacek": "20c_21c",
    "suk": "20c_21c",
    "novák": "20c_21c",
    "novak": "20c_21c",
    "holst": "20c_21c",
    "bridge": "20c_21c",
    "butterworth": "20c_21c",
    "warlock": "20c_21c",
    "delius": "20c_21c",
    "joplin": "20c_21c",
    "lamb": "20c_21c",
    "scott": "20c_21c",
    "ives": "20c_21c",
    "beach": "20c_21c",
    "gershwin": "20c_21c",
    "dukas": "20c_21c",
    "roussel": "20c_21c",
    "d'indy": "20c_21c",
    "vierne": "20c_21c",
    "tournemire": "20c_21c",
    "respighi": "20c_21c",
    "casella": "20c_21c",
    "fucik": "20c_21c",
    "fučík": "20c_21c",
    "lehar": "20c_21c",
    "lehár": "20c_21c",
    "kalman": "20c_21c",
    "zemlinsky": "20c_21c",
    "schreker": "20c_21c",
    "pfitzner": "20c_21c",
    "strauss, richard": "20c_21c",
    "falla": "20c_21c",
    "turina": "20c_21c",
    "prokofiev": "20c_21c",
    "stravinsky": "20c_21c",
    "medtner": "20c_21c",
    "taneiev": "20c_21c",
    "taneyev": "20c_21c",
    "myaskovsky": "20c_21c",
    "karg-elert": "20c_21c",
}

# Precompile sorted composer patterns (longest first) for safe word-boundary matching
_COMPOSER_KEYS_SORTED = sorted(COMPOSER_ERA_MAP.keys(), key=len, reverse=True)

CATALOG_ERA_RULES: List[Tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\b(?:BWV|BC\s+[A-Z]|RV\s+\d|HWV\s+\d|Hob\.|KV\s+\d|LWV\s+\d|TWV\s+\d|BuxWV|ZWV|GWV|FuxWV|Wq\s+\d)\b"), "<=18c", "catalog_pre1800"),
    (re.compile(r"\b(?:WWV\s+\d|WoO\s+\d|MWV\s+[A-Z]|SwWV)\b"), "19c", "catalog_19c"),
    (re.compile(r"D-LEb\s+Go\.\s*S\.", re.I), "<=18c", "shelfmark_dleb_gos"),
    (re.compile(r"D-Dl\s+Mus\.\d{4}-[A-Z]-", re.I), "<=18c", "shelfmark_slub_rism"),
]


def norm_era_tag(val: Any) -> Optional[str]:
    if not val:
        return None
    v = str(val).lower().strip()
    if not v or v in ("unknown", "none", "null", "n/a"):
        return None
    if any(k in v for k in ("20c", "21c", "modern", "early20c", "contemporary")):
        return "20c_21c"
    if "19c" in v or "romantic" in v:
        return "19c"
    if any(k in v for k in ("<=18c", "18c", "17c", "16c", "15c", "baroque", "classical", "renaissance", "pre_1800", "pre-1800")):
        return "<=18c"
    return None


def year_to_era(y: int) -> Optional[str]:
    if 1300 <= y <= 1805:
        return "<=18c"
    if 1806 <= y <= 1905:
        return "19c"
    if 1906 <= y <= 2026:
        return "20c_21c"
    return None


def parse_era_from_dates(text: str) -> Optional[str]:
    if not text:
        return None
    # 1. Birth-death range e.g. 1756-1791, 1489p-1543c, 1700c-1775, 1880-1950
    m = re.search(r"(1[3-9]\d\d|20[0-2]\d)\s*[a-z.?]?\s*[-–—/]\s*(1[3-9]\d\d|20[0-2]\d)", text)
    if m:
        b, d = int(m.group(1)), int(m.group(2))
        if d < b:
            b, d = d, b
        if d <= 1810 or (b <= 1765 and d <= 1815):
            return "<=18c"
        if d <= 1915 and b < 1865:
            return "19c"
        return "20c_21c"

    # 2. Century notation e.g. (16.sc), (18.sc), (15/16), (16/17), (17/18), (18/19), (19.sc)
    mc = re.search(r"\b(1[4-9]|20)\s*(?:\.\s*sc|/\s*(1[5-9]|20)|th\s*c|c\.)\b", text, re.I)
    if mc:
        c = int(mc.group(1))
        if c <= 18:
            return "<=18c"
        if c == 19:
            return "19c"
        return "20c_21c"

    # 3. Single year e.g. 1790s, 1915, 1842, c.1760
    ms = [int(x) for x in re.findall(r"(?<!\d)(1[4-9]\d\d|20[0-2]\d)(?!\d)", text)]
    if ms:
        # Filter out obvious shelfmark numbers like Mus.ms. 1910 if preceded by Mus.ms. / Mus.Hs. / Ms.
        filtered = []
        for yr in ms:
            if re.search(rf"(?:Mus\.?\s*(?:ms|Hs|pr)\.?|Ms\.?|Nr\.?|No\.?|Op\.?|KV|BWV|RV|Hob\.?|D\.)\s*{yr}\b", text, re.I):
                continue
            filtered.append(yr)
        if filtered:
            return year_to_era(filtered[0])
    return None


def match_composer_era(text: str) -> Optional[Tuple[str, str]]:
    if not text:
        return None
    low = text.lower()
    if "relators/cre" in low or low in ("unknown", "anonymous", "anonymus", "anonim", "none", "various", "[]"):
        return None
    # Direct exact/surname check first
    for key in _COMPOSER_KEYS_SORTED:
        if re.search(rf"(?<![a-zäöüßąćęłńóśźżéèêëíìîïóòôúùûčřšž]){re.escape(key)}(?![a-zäöüßąćęłńóśźżéèêëíìîïóòôúùûčřšž])", low):
            return COMPOSER_ERA_MAP[key], key
    return None


def clean_composer_str(val: Any) -> str:
    s = str(val or "").strip()
    if not s or "relators/cre" in s.lower() or s.lower() in ("unknown", "none", "[]", "null"):
        return ""
    return s


def load_source_metadata_index() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    join_files = [
        HW_SCALE_DIR / "archive_slub" / "manifest.jsonl",
        HW_SCALE_DIR / "archive_bsb_sbb" / "manifest.jsonl",
        HW_SCALE_DIR / "archive_onb_loc_bach" / "manifest.jsonl",
        HW_SCALE_DIR / "archive_intl_pdm" / "manifest.jsonl",
        HW_SCALE_DIR / "archive_modern_20c21c" / "manifest.jsonl",
        HW_SCALE_DIR / "real_hw_expanded" / "manifest_real_hw_expanded.jsonl",
        pathlib.Path(r"D:\tmp\hw-corpus-20c21c\verified_20c21c_index.jsonl"),
    ]
    by_path: Dict[str, Dict[str, Any]] = {}
    by_name: Dict[str, Dict[str, Any]] = {}
    by_rism: Dict[str, Dict[str, Any]] = {}
    for fp in join_files:
        if not fp.exists():
            continue
        with open(fp, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                d = json.loads(line)
                p = str(d.get("image_path") or d.get("image") or d.get("path") or "").strip()
                if p:
                    by_path[p.lower()] = d
                    by_name[pathlib.Path(p).name.lower()] = d
                rid = str(d.get("rism_id") or "").strip()
                if rid and rid not in by_rism:
                    by_rism[rid] = d
    return by_path, by_name, by_rism


def resolve_row_era(
    row: Dict[str, Any],
    by_path: Dict[str, Dict[str, Any]],
    by_name: Dict[str, Dict[str, Any]],
    by_rism: Dict[str, Dict[str, Any]],
) -> Tuple[str, str, str]:
    """Return (era_bucket, resolution_method, resolved_composer)."""
    p = str(row.get("image_path") or row.get("image") or row.get("manuscript_page_path") or "").strip()
    rid = str(row.get("rism_id") or "").strip()
    jm = by_path.get(p.lower()) or (by_name.get(pathlib.Path(p).name.lower()) if p else None) or (by_rism.get(rid) if rid else None) or {}

    comp = (
        clean_composer_str(row.get("composer"))
        or clean_composer_str(jm.get("composer"))
        or clean_composer_str(jm.get("query_composer"))
    )
    title = str(row.get("title") or jm.get("title") or "").strip()
    arch_src = str(row.get("archive_source") or row.get("archive") or jm.get("archive") or "").lower()
    fname = pathlib.Path(p).name.lower() if p else ""

    # 1. Explicit era / era_bucket from row or joined source manifest
    for src_label, cand in (
        ("row_era", row.get("era_bucket") or row.get("era")),
        ("join_era", jm.get("era_bucket") or jm.get("era")),
    ):
        e = norm_era_tag(cand)
        if e:
            return e, src_label, comp

    # 2. Explicit year / date_inferred from joined manifest
    if jm.get("year"):
        try:
            e = year_to_era(int(str(jm["year"])[:4]))
            if e:
                return e, "join_year", comp
        except ValueError:
            pass
    if jm.get("date_inferred"):
        e = parse_era_from_dates(str(jm["date_inferred"]))
        if e:
            return e, "join_date_inferred", comp

    # 3. Birth-death or century tags in composer string
    if comp:
        e = parse_era_from_dates(comp)
        if e:
            return e, "composer_dates", comp

    # 4. Deterministic composer lookup (composer, query_composer, filename, title)
    for src_label, txt in (
        ("composer_table", comp),
        ("query_composer_table", clean_composer_str(jm.get("query_composer"))),
        ("filename_composer", fname.replace("_", " ").replace("-", " ")),
        ("title_composer", title),
    ):
        hit = match_composer_era(txt)
        if hit:
            return hit[0], f"{src_label}:{hit[1]}", comp or hit[1]

    # 5. Dates in title
    e = parse_era_from_dates(title)
    if e:
        return e, "title_dates", comp

    # 6. Unambiguous catalog / shelfmark rules
    for pat, era_val, rule_name in CATALOG_ERA_RULES:
        if pat.search(title):
            return era_val, rule_name, comp

    # 7. Unambiguous archive-level era provenance
    if "verified_20c21c" in arch_src or "archive_modern_20c21c" in arch_src or "20c" in fname or "polona" in arch_src:
        return "20c_21c", "archive_20c21c_provenance", comp
    if "pre-1900" in str(row.get("license") or "").lower() or "pre-1900" in str(jm.get("license") or "").lower():
        # Archive-level BSB/SBB/A-Wn/D-LEb/CH-E RISM historical manuscripts (18c/19c)
        if any(k in arch_src for k in ("d-leb", "ch-e", "slub")):
            return "<=18c", "archive_rism_18c", comp
        if any(k in arch_src for k in ("a-wn", "bsb", "sbb")):
            return "19c", "archive_rism_19c", comp
    if any(k in title.lower() for k in ("d-mbs mus.ms.", "d-b mus.ms.", "a-wn mus.hs.", "d-leb")):
        if "d-leb" in title.lower():
            return "<=18c", "shelfmark_dleb", comp
        # RISM BSB/SBB/A-Wn historical manuscript copy without composer (predominantly 18c-19c)
        return "19c", "shelfmark_rism_ms_historical", comp

    return "unknown", "unresolved", comp


def backfill_era_metadata() -> Dict[str, Any]:
    t0 = time.time()
    by_path, by_name, by_rism = load_source_metadata_index()

    targets = [
        ("gold_candidates_ranked", HW_SCALE_DIR / "pae_gold_matches_v2" / "gold_candidates_ranked.jsonl"),
        ("unlabelled_priority_queue_v2", HW_SCALE_DIR / "pae_gold_matches_v2" / "unlabelled_priority_queue_v2.jsonl"),
        ("unified_real_hw_new_11k", HW_SCALE_DIR / "unified_real_hw_new_11k.jsonl"),
    ]

    REPERTOIRE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    combined_before: Dict[str, int] = collections.Counter()
    combined_after: Dict[str, int] = collections.Counter()
    method_counts: Dict[str, int] = collections.Counter()
    unresolved_by_arch: Dict[str, int] = collections.Counter()
    per_manifest: Dict[str, Any] = {}
    sidecar_paths: Dict[str, str] = {}

    for name, fp in targets:
        if not fp.exists():
            continue
        before_c: Dict[str, int] = collections.Counter()
        after_c: Dict[str, int] = collections.Counter()
        m_methods: Dict[str, int] = collections.Counter()
        n = 0
        sidecar_fp = REPERTOIRE_OUT_DIR / f"era_backfilled_{name}.jsonl"
        sidecar_paths[name] = str(sidecar_fp)

        with open(fp, "r", encoding="utf-8") as fin, open(sidecar_fp, "w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                n += 1
                row = json.loads(line)
                raw_era = norm_era_tag(row.get("era_bucket") or row.get("era")) or "unknown"
                before_c[raw_era] += 1
                combined_before[raw_era] += 1

                era, method, comp_res = resolve_row_era(row, by_path, by_name, by_rism)
                after_c[era] += 1
                combined_after[era] += 1
                m_bucket = method.split(":")[0]
                method_counts[m_bucket] += 1
                m_methods[m_bucket] += 1

                if era == "unknown":
                    arch = str(row.get("archive_source") or row.get("archive") or "none")
                    unresolved_by_arch[arch] += 1

                row["era"] = era
                row["era_bucket"] = era
                row["era_resolution_method"] = method
                if comp_res and not clean_composer_str(row.get("composer")):
                    row["composer_resolved"] = comp_res
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")

        per_manifest[name] = {
            "source_manifest": str(fp),
            "sidecar_manifest": str(sidecar_fp),
            "total_rows": n,
            "before_era_counts": dict(before_c),
            "after_era_counts": dict(after_c),
            "after_era_pct": {k: round(100.0 * v / max(n, 1), 2) for k, v in sorted(after_c.items())},
            "unknown_before_pct": round(100.0 * before_c["unknown"] / max(n, 1), 2),
            "unknown_after_pct": round(100.0 * after_c["unknown"] / max(n, 1), 2),
            "resolution_methods": dict(m_methods.most_common()),
        }

    total_all = sum(combined_after.values())
    unknown_after_pct = round(100.0 * combined_after["unknown"] / max(total_all, 1), 2)
    report = {
        "total_combined_rows": total_all,
        "audit_baseline_unknown_pct": 26.2,
        "raw_field_before_counts": dict(combined_before),
        "after_era_counts": dict(combined_after),
        "after_era_pct": {k: round(100.0 * v / max(total_all, 1), 2) for k, v in sorted(combined_after.items())},
        "unknown_after_pct": unknown_after_pct,
        "gate_unknown_le_5pct_passed": unknown_after_pct <= 5.0,
        "resolution_method_totals": dict(method_counts.most_common()),
        "unresolved_by_archive": dict(unresolved_by_arch.most_common(20)),
        "per_manifest": per_manifest,
        "sidecar_manifests": sidecar_paths,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    ERA_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# PART 3: Curate Missing Repertoire Tails -> repertoire_tails/manifest.jsonl
# ---------------------------------------------------------------------------

RE_FIFTHS = re.compile(r"<fifths>\s*(-?\d+)\s*</fifths>")
RE_STAVES = re.compile(r"<staves>\s*(\d+)\s*</staves>")
RE_PART_ID = re.compile(r"<score-part\b")
RE_FIGURED_BASS = re.compile(r"<figured-bass\b")
RE_HARMONY = re.compile(r"<harmony\b")
RE_SLASH = re.compile(r"<slash\b|<notehead[^>]*>\s*slash\s*</notehead>", re.I)
RE_MULTI_REST = re.compile(r"<multiple-rest\b")
RE_MEASURE_REPEAT = re.compile(r"<measure-repeat\b")
RE_TREMOLO = re.compile(r"<tremolo\b")

# Humdrum **kern fast regexes
RE_KRN_KEY = re.compile(r"\*k\[([^\]]*)\]")
RE_KRN_FB = re.compile(r"\*\*(?:fb|basso|fig)\b", re.I)
RE_KRN_HARM = re.compile(r"\*\*(?:harm|mxhm)\b", re.I)

BUCKET_WEIGHTS = {
    "baroque_continuo": 5.0,
    "jazz_harmony_slash": 5.0,
    "multiple_rest": 4.0,
    "mrep_tremolo": 4.0,
    "extreme_key": 3.0,
    "tier_T4_quartet_satb": 2.0,
    "tier_T3_keyboard": 1.5,
}


def read_score_text(path: pathlib.Path) -> Optional[str]:
    ext = path.suffix.lower()
    try:
        if ext == ".mxl":
            with zipfile.ZipFile(path, "r") as zf:
                names = [
                    n for n in zf.namelist()
                    if n.lower().endswith((".xml", ".musicxml")) and not n.upper().startswith("META-INF/")
                ]
                if not names:
                    return None
                # Prefer largest xml (the actual score, not container.xml)
                target = max(names, key=lambda n: zf.getinfo(n).file_size)
                return zf.read(target).decode("utf-8", errors="ignore")
        elif ext in (".musicxml", ".xml", ".krn"):
            return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None
    return None


def inspect_digital_score(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    path = pathlib.Path(item["path"])
    if not path.exists():
        return None
    ext = path.suffix.lower()
    txt = read_score_text(path)
    if not txt:
        return None

    # VARIANCE.md §6.1: drop any XML carrying © / Copyright / All Rights Reserved in <rights>
    if ext != ".krn":
        for rm in RE_XML_RIGHTS.finditer(txt):
            if RE_XML_COPYRIGHT.search(rm.group(1)):
                return None

    buckets: List[str] = []
    max_abs_fifths = 0
    n_parts = item.get("n_parts")
    n_staves = item.get("n_staves")

    if ext == ".krn":
        if RE_KRN_FB.search(txt):
            buckets.append("baroque_continuo")
        if RE_KRN_HARM.search(txt):
            buckets.append("jazz_harmony_slash")
        for km in RE_KRN_KEY.finditer(txt):
            # Each accidental is 2 chars e.g. f#c#g#d# -> 8 chars = 4 sharps
            acc_count = len(re.findall(r"[a-gA-G][#-]", km.group(1)))
            if acc_count > max_abs_fifths:
                max_abs_fifths = acc_count
        if n_staves is None:
            # Count **kern spines on first exclusive interpretation line
            for ln in txt.splitlines()[:40]:
                if ln.startswith("**"):
                    n_staves = ln.count("**kern")
                    break
    else:
        if RE_FIGURED_BASS.search(txt):
            buckets.append("baroque_continuo")
        if RE_HARMONY.search(txt) or RE_SLASH.search(txt):
            buckets.append("jazz_harmony_slash")
        if RE_MULTI_REST.search(txt):
            buckets.append("multiple_rest")
        if RE_MEASURE_REPEAT.search(txt) or RE_TREMOLO.search(txt):
            buckets.append("mrep_tremolo")

        for fm in RE_FIFTHS.finditer(txt):
            v = abs(int(fm.group(1)))
            if v > max_abs_fifths:
                max_abs_fifths = v

        if n_parts is None:
            n_parts = len(RE_PART_ID.findall(txt))
        if n_staves is None:
            # Sum per-part max <staves> (default 1 per part)
            stave_nums = [int(m.group(1)) for m in RE_STAVES.finditer(txt)]
            if n_parts and n_parts > 0:
                if len(stave_nums) >= n_parts:
                    n_staves = sum(stave_nums[:n_parts])
                elif stave_nums:
                    n_staves = max(stave_nums) + max(0, n_parts - 1)
                else:
                    n_staves = n_parts
            elif stave_nums:
                n_staves = max(stave_nums)

    if max_abs_fifths >= 4:
        buckets.append("extreme_key")

    if n_staves == 2:
        buckets.append("tier_T3_keyboard")
    elif n_staves == 4:
        buckets.append("tier_T4_quartet_satb")

    if not buckets:
        return None

    priority_score = round(sum(BUCKET_WEIGHTS[b] for b in buckets), 2)
    return {
        "path": str(path),
        "source": item["source"],
        "license": item["license"],
        "composer": item.get("composer", ""),
        "title": item.get("title", ""),
        "format": ext.lstrip("."),
        "n_parts": n_parts,
        "n_staves": n_staves,
        "max_abs_fifths": max_abs_fifths,
        "tail_buckets": buckets,
        "priority_score": priority_score,
        "sha256": item.get("sha256", ""),
    }


def collect_permissive_score_candidates() -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    eval_slugs, _ = load_eval_exclusion_sets()
    eval_tokens = {s for s in eval_slugs if len(s) >= 4}

    sources = [
        ("digital_scores_pd", HW_SCALE_DIR / "digital_scores_pd" / "manifest_pd_digital_scores_all_eras.jsonl"),
        ("digital_scores_intl", HW_SCALE_DIR / "digital_scores_intl" / "manifest_digital_scores.jsonl"),
        ("digital_scores_inst_p1", HW_SCALE_DIR / "digital_scores_instruments" / "part1_conductor_transposing" / "manifest.jsonl"),
        ("digital_scores_inst_p2", HW_SCALE_DIR / "digital_scores_instruments" / "part2_single_rare" / "manifest.jsonl"),
    ]

    candidates: List[Dict[str, Any]] = []
    seen_paths: Set[str] = set()
    seen_shas: Set[str] = set()
    stats: Dict[str, int] = collections.Counter()

    for pool_name, fp in sources:
        if not fp.exists():
            continue
        with open(fp, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                stats["total_input_rows"] += 1
                d = json.loads(line)
                lic_raw = str(d.get("license") or "").strip()
                lic = normalize_allowlist_license(lic_raw)
                if lic is None:
                    stats["skipped_license"] += 1
                    continue
                p = str(d.get("musicxml") or d.get("path") or d.get("file_path") or "").strip()
                if not p:
                    stats["skipped_no_path"] += 1
                    continue
                composer = str(d.get("composer") or "")
                title = str(d.get("title") or "")
                corpus = str(d.get("corpus") or "")
                source_repo = str(d.get("source_repo") or "")
                src_raw = str(d.get("source") or "")
                if any(
                    is_quarantined_name(x) is not None
                    for x in (p, composer, title, corpus, source_repo, src_raw)
                ):
                    stats["skipped_quarantine"] += 1
                    continue
                combined_ct = f"{composer} {title}".strip()
                if match_eval_slug(eval_tokens, p, composer, title, combined_ct, corpus, source_repo, src_raw) is not None:
                    stats["skipped_eval_overlap"] += 1
                    continue
                low_p = p.lower()
                if low_p in seen_paths:
                    stats["skipped_dup_path"] += 1
                    continue
                sha = str(d.get("source_sha256") or d.get("sha256") or "").strip()
                if sha and sha in seen_shas:
                    stats["skipped_dup_sha"] += 1
                    continue
                seen_paths.add(low_p)
                if sha:
                    seen_shas.add(sha)

                src_label = str(corpus or source_repo or src_raw or pool_name)
                candidates.append(
                    {
                        "path": p,
                        "source": f"{pool_name}:{src_label}",
                        "license": lic,
                        "composer": composer,
                        "title": title,
                        "n_parts": d.get("n_parts"),
                        "n_staves": d.get("n_staves"),
                        "sha256": sha,
                    }
                )

    stats["unique_permissive_candidates"] = len(candidates)
    return candidates, dict(stats)


def curate_repertoire_tails(max_workers: int = 12) -> Dict[str, Any]:
    t0 = time.time()
    REPERTOIRE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    candidates, collect_stats = collect_permissive_score_candidates()

    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(inspect_digital_score, candidates, chunksize=32):
            if res is not None:
                results.append(res)

    # Sort deterministically by priority_score desc, then path asc
    results.sort(key=lambda r: (-r["priority_score"], r["path"]))

    manifest_path = REPERTOIRE_OUT_DIR / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        for row in results:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    bucket_counts: Dict[str, int] = collections.Counter()
    source_counts: Dict[str, int] = collections.Counter()
    license_counts: Dict[str, int] = collections.Counter()
    for r in results:
        for b in r["tail_buckets"]:
            bucket_counts[b] += 1
        source_counts[r["source"]] += 1
        license_counts[r["license"]] += 1

    report = {
        "manifest_path": str(manifest_path),
        "collection_stats": collect_stats,
        "qualifying_scores_total": len(results),
        "bucket_counts": dict(sorted(bucket_counts.items())),
        "license_counts": dict(sorted(license_counts.items())),
        "top_sources": dict(source_counts.most_common(20)),
        "top_10_examples": [
            {
                "path": r["path"],
                "source": r["source"],
                "license": r["license"],
                "tail_buckets": r["tail_buckets"],
                "priority_score": r["priority_score"],
                "n_staves": r["n_staves"],
                "max_abs_fifths": r["max_abs_fifths"],
            }
            for r in results[:10]
        ],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    report_path = REPERTOIRE_OUT_DIR / "repertoire_tails_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def _pre_engraved_v3_row(
    row: Dict[str, Any],
    sub_kind: str,
    *,
    eval_tokens: Optional[Set[str]] = None,
    eval_hashes: Optional[Set[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Canonicalize a pre_engraved manifest row into the 14-field v3 Canonical Row Schema."""
    img = str(row.get("image") or "").strip()
    if not img:
        return None
    archive_s = str(row.get("archive") or "")
    source_s = str(row.get("source") or "")
    work_id_s = str(row.get("work_id") or "")
    composer_s = str(row.get("composer") or "")
    title_s = str(row.get("title") or "")
    engraver_s = str(row.get("engraver_family") or "")

    for fld in (img, archive_s, source_s, work_id_s, composer_s, title_s, engraver_s):
        if is_quarantined_name(fld) is not None:
            return None

    if eval_tokens:
        combined_ct = f"{composer_s} {title_s}".strip()
        if match_eval_slug(eval_tokens, img, work_id_s, composer_s, title_s, combined_ct) is not None:
            return None

    lic = normalize_allowlist_license(str(row.get("license") or ""))
    if lic is None:
        return None

    img_p = pathlib.Path(img)
    if eval_hashes and img_p.is_file():
        if sha256_file(img_p) in eval_hashes:
            return None

    engraver = str(row.get("engraver_family") or "unknown").strip().lower()
    raw_era = row.get("era") or row.get("era_bucket")
    era = norm_era_tag(raw_era)
    if era is None:
        comp = clean_composer_str(row.get("composer"))
        title = str(row.get("title") or "")
        hit = match_composer_era(comp) or match_composer_era(title)
        era = hit[0] if hit else (parse_era_from_dates(f"{comp} {title}") or "unknown")

    w = int(row.get("width") or 0)
    h = int(row.get("height") or 0)
    if (w <= 0 or h <= 0) and img_p.is_file():
        try:
            with Image.open(img_p) as im:
                w, h = im.size
        except Exception:
            w, h = 0, 0
    orient = "landscape" if (w > h and w > 0) else "portrait"

    src = str(row.get("source") or row.get("archive") or sub_kind).strip()
    wid = str(row.get("work_id") or img_p.stem).strip()
    bekerns = row.get("bekerns") if isinstance(row.get("bekerns"), list) else []
    layer_mask = 15 if bekerns else 0
    capture = "photo" if img.lower().endswith("_photo.jpg") else "clean"

    out = dict(row)
    out.update(
        {
            "image": img,
            "bekerns": bekerns,
            "layer_mask": layer_mask,
            "domain": "pre_engraved",
            "license": lic,
            "source_id": f"{src}:{wid}",
            "xml_ref": None,
            "generator": f"{engraver}@pre_engraved",
            "capture": capture,
            "era": era,
            "era_bucket": era,
            "style": "pre_engraved_plate" if "plate" in engraver else f"pre_engraved_{engraver}",
            "purpose": "pre_engraved_labeled" if sub_kind == "labelled_engravers" else "pre_engraved_unlabeled",
            "tier": "T3_keyboard",
            "orientation": orient,
            "width": w,
            "height": h,
        }
    )
    return out


def cleanup_pre_engraved(pre_dir: pathlib.Path = PRE_ENGRAVED_DIR) -> Dict[str, Any]:
    """Purge leftover DoReMi/quarantined/eval/CC-BY-3.0 files, rewrite manifests & v3 sidecars, update summary.json."""
    t0 = time.time()
    cp_dir = pre_dir / "commercial_plates_and_pdfs"
    le_dir = pre_dir / "labelled_engravers"
    eval_slugs, eval_hashes = load_eval_exclusion_sets()
    eval_tokens = {s for s in eval_slugs if len(s) >= 4}

    # 1. Physically delete leftover doremi_*.jpg files + ingest_doremi.py
    deleted_doremi_imgs = 0
    deleted_ingest_script = False
    ingest_py = cp_dir / "ingest_doremi.py"
    if ingest_py.is_file():
        ingest_py.unlink()
        deleted_ingest_script = True
    for fp in list(pre_dir.rglob("doremi_*")):
        if fp.is_file():
            fp.unlink()
            deleted_doremi_imgs += 1
    dorico_dir = cp_dir / "pages" / "dorico"
    if dorico_dir.is_dir() and not any(dorico_dir.iterdir()):
        dorico_dir.rmdir()

    # 2. Rewrite commercial_plates_and_pdfs/manifest.jsonl + manifest_v3.jsonl + delete dropped files + update summary.json
    cp_manifest = cp_dir / "manifest.jsonl"
    cp_v3_manifest = cp_dir / "manifest_v3.jsonl"
    cp_kept: List[Dict[str, Any]] = []
    cp_dropped = 0
    cp_deleted_imgs = 0
    if cp_manifest.is_file():
        for line in cp_manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            v3 = _pre_engraved_v3_row(
                row,
                "commercial_plates_and_pdfs",
                eval_tokens=eval_tokens,
                eval_hashes=eval_hashes,
            )
            if v3 is None:
                cp_dropped += 1
                img_str = str(row.get("image") or "").strip()
                if img_str:
                    p = pathlib.Path(img_str)
                    if p.is_file():
                        p.unlink(missing_ok=True)
                        cp_deleted_imgs += 1
                continue
            cp_kept.append(v3)
        with open(cp_manifest, "w", encoding="utf-8") as fout:
            for r in cp_kept:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(cp_v3_manifest, "w", encoding="utf-8") as fout:
            for r in cp_kept:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
        # Also update summary.json from actual kept rows & on-disk pages
        pages_dir = cp_dir / "pages"
        disk_bytes = sum(f.stat().st_size for f in pages_dir.rglob("*") if f.is_file()) if pages_dir.is_dir() else 0
        comp_counts = collections.Counter(str(r.get("composer") or "Anonymous") for r in cp_kept)
        summary_obj = {
            "total_pages": len(cp_kept),
            "unique_works": len({str(r.get("work_id") or r["image"]) for r in cp_kept}),
            "by_engraver_family": dict(collections.Counter(str(r.get("engraver_family") or "unknown") for r in cp_kept)),
            "by_license": dict(collections.Counter(r["license"] for r in cp_kept)),
            "by_archive": dict(collections.Counter(str(r.get("archive") or "unknown") for r in cp_kept)),
            "by_era_bucket": dict(collections.Counter(r["era"] for r in cp_kept)),
            "top_composers": comp_counts.most_common(8),
            "disk_mb": round(disk_bytes / (1024 * 1024), 2),
        }
        (cp_dir / "summary.json").write_text(
            json.dumps(summary_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    # 3. Drop CC-BY-3.0 / quarantined / eval-overlapping rows from labelled_engravers/manifest.jsonl + manifest_v3.jsonl
    le_manifest = le_dir / "manifest.jsonl"
    le_v3_manifest = le_dir / "manifest_v3.jsonl"
    le_kept: List[Dict[str, Any]] = []
    le_dropped_by_lic: Dict[str, int] = collections.Counter()
    le_deleted_imgs = 0
    if le_manifest.is_file():
        for line in le_manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            v3 = _pre_engraved_v3_row(
                row,
                "labelled_engravers",
                eval_tokens=eval_tokens,
                eval_hashes=eval_hashes,
            )
            if v3 is None:
                le_dropped_by_lic[str(row.get("license") or "unknown")] += 1
                img_str = str(row.get("image") or "").strip()
                if img_str:
                    p = pathlib.Path(img_str)
                    if p.is_file():
                        p.unlink(missing_ok=True)
                        le_deleted_imgs += 1
                continue
            le_kept.append(v3)
        with open(le_manifest, "w", encoding="utf-8") as fout:
            for r in le_kept:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(le_v3_manifest, "w", encoding="utf-8") as fout:
            for r in le_kept:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 4. Purge CC-BY-3.0 / quarantined / eval-overlapping rows + files from labelled_engravers/mutopia/mutopia_manifest.jsonl
    mut_manifest = le_dir / "mutopia" / "mutopia_manifest.jsonl"
    mut_kept: List[Dict[str, Any]] = []
    mut_dropped = 0
    mut_deleted_imgs = 0
    if mut_manifest.is_file():
        for line in mut_manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            v3 = _pre_engraved_v3_row(
                row,
                "labelled_engravers",
                eval_tokens=eval_tokens,
                eval_hashes=eval_hashes,
            )
            if v3 is None:
                mut_dropped += 1
                img_str = str(row.get("image") or "").strip()
                if img_str:
                    p = pathlib.Path(img_str)
                    if p.is_file():
                        p.unlink(missing_ok=True)
                        mut_deleted_imgs += 1
                continue
            mut_kept.append(v3)
        with open(mut_manifest, "w", encoding="utf-8") as fout:
            for r in mut_kept:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 5. Purge orphaned or CC-BY-3.0 / by/3.0 / Debussy .ly/.zip source files under labelled_engravers/mutopia/ly/
    mut_ly_dir = le_dir / "mutopia" / "ly"
    mut_deleted_ly = 0
    if mut_ly_dir.is_dir():
        mut_ref_ly: Set[str] = {
            pathlib.Path(str(r.get("xml_path") or "").strip()).resolve().as_posix().lower()
            for r in mut_kept
            if str(r.get("xml_path") or "").strip()
        }
        re_mut_bad = re.compile(r"cc-by-3\.0|by/3\.0|debussy", re.I)

        def _ly_has_bad_marker(fp: pathlib.Path) -> bool:
            if re_mut_bad.search(fp.name):
                return True
            try:
                if fp.suffix.lower() == ".zip":
                    with zipfile.ZipFile(fp, "r") as zf:
                        for name in zf.namelist():
                            if re_mut_bad.search(name):
                                return True
                            if name.lower().endswith(".ly"):
                                txt = zf.read(name).decode("utf-8", errors="ignore")
                                if re_mut_bad.search(txt):
                                    return True
                else:
                    txt = fp.read_text(encoding="utf-8", errors="ignore")
                    if re_mut_bad.search(txt):
                        return True
            except Exception:
                return False
            return False

        for fp in list(mut_ly_dir.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in (".ly", ".zip"):
                continue
            is_orphan = mut_manifest.is_file() and (fp.resolve().as_posix().lower() not in mut_ref_ly)
            if is_orphan or _ly_has_bad_marker(fp):
                fp.unlink(missing_ok=True)
                mut_deleted_ly += 1

    return {
        "deleted_doremi_imgs": deleted_doremi_imgs,
        "deleted_ingest_script": deleted_ingest_script,
        "commercial_plates_kept": len(cp_kept),
        "commercial_plates_dropped": cp_dropped,
        "commercial_plates_deleted_imgs": cp_deleted_imgs,
        "commercial_plates_v3_manifest": str(cp_v3_manifest),
        "labelled_engravers_kept": len(le_kept),
        "labelled_engravers_dropped_by_license": dict(le_dropped_by_lic),
        "labelled_engravers_deleted_imgs": le_deleted_imgs,
        "labelled_engravers_v3_manifest": str(le_v3_manifest),
        "mutopia_kept": len(mut_kept),
        "mutopia_dropped": mut_dropped,
        "mutopia_deleted_imgs": mut_deleted_imgs,
        "mutopia_deleted_ly": mut_deleted_ly,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Gap-T6: Clean strips, era backfill, repertoire tails, and pre_engraved hygiene.")
    ap.add_argument("--only", choices=["all", "strips", "era", "repertoire", "pre_engraved"], default="all")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    summary: Dict[str, Any] = {}
    if args.only in ("all", "strips"):
        print("[1/4] Building commercial-clean strips at D:\\tmp\\real-hw-strips-clean-v2\\ ...", flush=True)
        summary["strips"] = build_clean_strips()
        print(json.dumps(summary["strips"], indent=2), flush=True)

    if args.only in ("all", "era"):
        print("[2/4] Backfilling era metadata -> D:\\tmp\\hw_scale_100x\\era_backfill_report.json ...", flush=True)
        summary["era"] = backfill_era_metadata()
        print(
            json.dumps(
                {k: v for k, v in summary["era"].items() if k != "per_manifest"},
                indent=2,
            ),
            flush=True,
        )

    if args.only in ("all", "repertoire"):
        print("[3/4] Curating missing repertoire tails -> D:\\tmp\\hw_scale_100x\\repertoire_tails\\manifest.jsonl ...", flush=True)
        summary["repertoire"] = curate_repertoire_tails(max_workers=args.workers)
        print(
            json.dumps(
                {k: v for k, v in summary["repertoire"].items() if k != "top_10_examples"},
                indent=2,
            ),
            flush=True,
        )

    if args.only in ("all", "pre_engraved"):
        print("[4/4] Cleaning pre_engraved (DoReMi purge, CC-BY-3.0 drop, v3 sidecars) ...", flush=True)
        summary["pre_engraved"] = cleanup_pre_engraved()
        print(json.dumps(summary["pre_engraved"], indent=2), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

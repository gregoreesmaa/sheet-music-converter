#!/usr/bin/env python3
"""Variance & commercial-hygiene auditor for GOLD & real-HW OMR manifests.

Enforces VARIANCE.md §7 across GOLD candidate/aligned manifests and normal real-HW
harvests (IIIF crawls, Noisy-Student pseudo-label pools, real_hw_stitched).

100% CPU, stdlib + optional Pillow only (zero torch).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from PIL import Image  # type: ignore
except Exception:  # pragma: no cover
    Image = None


# ---------------------------------------------------------------------------
# Constants & Thresholds (VARIANCE.md §1, §3, §5, §6, §7)
# ---------------------------------------------------------------------------

COMPOSER_CAP = 0.15
WORK_CAP = 0.05
ERA_19_21_FLOOR = 0.35
ERA_18C_CEILING = 0.65
PHOTO_TARGET_MIN = 0.60
LANDSCAPE_TARGET_MIN = 0.25
LANDSCAPE_TARGET_MAX = 0.45

QUARANTINED_SUBSTRINGS = (
    "cvc-muscima",
    "corpus10x-nc",
    "debussy-omr",
    "gallica",
    "bnf.fr",
    "openewld",
)

BLOCKED_LICENSE_RE = re.compile(
    r"(?:\bnc\b|non[- ]?commercial|cc[- ]?by[- ]?nc|all rights reserved|copyright|gallica|restricted|in copyright)",
    re.IGNORECASE,
)

ALLOWED_LICENSE_RE = re.compile(
    r"(?:"
    r"^(?:cc0|cc[\s\-]*zero)(?:[\s\-]*1\.0)?(?:\s*\([^)]*\))?$"
    r"|^pdm(?:[\s\-]*1\.0)?(?:\s*\([^)]*\))?$"
    r"|^domena\s+publiczna(?:\s*\([^)]*pdm[^)]*\))?$"
    r"|^public\s*domain(?:\s+mark(?:\s+1\.0)?)?(?:\s*\([^)]*\))?$"
    r"|creativecommons\.org/publicdomain/(?:mark|zero)/1\.0"
    r"|^pd(?:\s*\((?:pre-\d{4}_ms|author_death<=19[0-5]\d|verified[^)]*)\))$"
    r"|^eu-popc2-pd-art14$"
    r"|^cc[\s\-]*by(?:[\s\-]*4\.0)?(?:\s*\([^)]*\))?$"
    r"|^mit(?:\s*\([^)]*\))?$"
    r"|^apache[\s\-]*2\.0(?:\s*\([^)]*\))?$"
    r")",
    re.IGNORECASE,
)

PHOTO_PATH_RE = re.compile(r"(?:_photo(?:_\d+)?\.(?:jpg|jpeg|png|webp)$|[/\\]photo[/\\])", re.IGNORECASE)
YEAR_RANGE_RE = re.compile(r"\b(1[5-9]\d{2}|20[0-2]\d)c?\s*[-–—]\s*(1[5-9]\d{2}|20[0-2]\d)c?\b")
SINGLE_YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20[0-2]\d)\b")
STRIP_CANVAS_RE = re.compile(r"(?:_c\d+|_p\d+|_page_\d+|_s\d+|_clean|_photo)$", re.IGNORECASE)

# Curated composer -> era_bucket mapping (lowercase last name or full key)
COMPOSER_ERA_MAP: Dict[str, str] = {
    # <= 18c (Baroque & Classical, death <= 1805 or primary activity 17c-18c)
    "bach": "<=18c",
    "handel": "<=18c",
    "händel": "<=18c",
    "vivaldi": "<=18c",
    "telemann": "<=18c",
    "corelli": "<=18c",
    "scarlatti": "<=18c",
    "pergolesi": "<=18c",
    "sammartini": "<=18c",
    "haydn": "<=18c",
    "mozart": "<=18c",
    "gluck": "<=18c",
    "boccherini": "<=18c",
    "saint-georges": "<=18c",
    "purcell": "<=18c",
    "rameau": "<=18c",
    "couperin": "<=18c",
    "albinoni": "<=18c",
    "tartini": "<=18c",
    "salieri": "<=18c",
    "stamitz": "<=18c",
    "myslivecek": "<=18c",
    "mysliveček": "<=18c",
    "hasse": "<=18c",
    "graun": "<=18c",
    "zelenka": "<=18c",
    "buxtehude": "<=18c",
    "pachelbel": "<=18c",
    "monteverdi": "<=18c",
    "lully": "<=18c",
    "quantz": "<=18c",
    "dittersdorf": "<=18c",
    "vanhal": "<=18c",
    "pleyel": "<=18c",
    "paisiello": "<=18c",
    "cimarosa": "<=18c",
    "cherubini": "<=18c",
    "clementi": "<=18c",
    "galuppi": "<=18c",
    "jommelli": "<=18c",
    "porpora": "<=18c",
    "caldera": "<=18c",
    "caldara": "<=18c",
    "fux": "<=18c",
    "heinichen": "<=18c",
    "fasch": "<=18c",
    "pisendel": "<=18c",
    "benda": "<=18c",
    "albrechtsberger": "<=18c",
    "naumann": "<=18c",
    "schuster": "<=18c",
    "kraus": "<=18c",
    "viotti": "<=18c",
    "cambini": "<=18c",
    "gossec": "<=18c",
    "gretry": "<=18c",
    "grétry": "<=18c",
    # 19c (Late Classical / Romantic)
    "beethoven": "19c",
    "schubert": "19c",
    "schumann": "19c",
    "mendelssohn": "19c",
    "chopin": "19c",
    "liszt": "19c",
    "brahms": "19c",
    "wagner": "19c",
    "verdi": "19c",
    "berlioz": "19c",
    "rossini": "19c",
    "bellini": "19c",
    "donizetti": "19c",
    "paganini": "19c",
    "weber": "19c",
    "bruckner": "19c",
    "dvorak": "19c",
    "dvořák": "19c",
    "tchaikovsky": "19c",
    "tschaikowsky": "19c",
    "mussorgsky": "19c",
    "rimsky-korsakov": "19c",
    "borodin": "19c",
    "grieg": "19c",
    "franck": "19c",
    "bizet": "19c",
    "saint-saens": "19c",
    "saint-saëns": "19c",
    "faure": "19c",
    "fauré": "19c",
    "offenbach": "19c",
    "strauss": "19c",
    "czerny": "19c",
    "hummel": "19c",
    "moscheles": "19c",
    "field": "19c",
    "alkan": "19c",
    "smetana": "19c",
    "wolf": "19c",
    "puccini": "19c",
    "meyerbeer": "19c",
    "gounod": "19c",
    "massenet": "19c",
    "delibes": "19c",
    "chabrier": "19c",
    "lalo": "19c",
    "rubinstein": "19c",
    "balakirev": "19c",
    "spohr": "19c",
    "hensel": "19c",
    "heller": "19c",
    "kalkbrenner": "19c",
    "lortzing": "19c",
    "marschner": "19c",
    "nicolai": "19c",
    "reinecke": "19c",
    "rheinberger": "19c",
    "wieniawski": "19c",
    "sarasate": "19c",
    "moniuszko": "19c",
    "karlowicz": "19c",
    "paderewski": "19c",
    "glazunov": "19c",
    "chausson": "19c",
    "dukas": "19c",
    "humperdinck": "19c",
    "gottchalk": "19c",
    "gottschalk": "19c",
    "macdowell": "19c",
    "sousa": "19c",
    # 20c_21c (Early 20c PD & Contemporary)
    "mahler": "20c_21c",
    "debussy": "20c_21c",
    "ravel": "20c_21c",
    "bartok": "20c_21c",
    "bartók": "20c_21c",
    "rachmaninoff": "20c_21c",
    "rachmaninov": "20c_21c",
    "scriabin": "20c_21c",
    "stravinsky": "20c_21c",
    "schoenberg": "20c_21c",
    "schönberg": "20c_21c",
    "webern": "20c_21c",
    "berg": "20c_21c",
    "elgar": "20c_21c",
    "holst": "20c_21c",
    "vaughan williams": "20c_21c",
    "sibelius": "20c_21c",
    "nielsen": "20c_21c",
    "janacek": "20c_21c",
    "janáček": "20c_21c",
    "prokofiev": "20c_21c",
    "shostakovich": "20c_21c",
    "gershwin": "20c_21c",
    "joplin": "20c_21c",
    "ives": "20c_21c",
    "copland": "20c_21c",
    "satie": "20c_21c",
    "poulenc": "20c_21c",
    "milhaud": "20c_21c",
    "hindemith": "20c_21c",
    "reger": "20c_21c",
    "busoni": "20c_21c",
    "respighi": "20c_21c",
    "falla": "20c_21c",
    "granados": "20c_21c",
    "albeniz": "20c_21c",
    "albéniz": "20c_21c",
    "szymanowski": "20c_21c",
    "kodaly": "20c_21c",
    "kodály": "20c_21c",
    "enescu": "20c_21c",
    "villa-lobos": "20c_21c",
    "bridge": "20c_21c",
    "bax": "20c_21c",
    "warlock": "20c_21c",
    "delius": "20c_21c",
    "zemlinsky": "20c_21c",
    "korngold": "20c_21c",
    "kreisler": "20c_21c",
    "tobias": "20c_21c",
    "saar": "20c_21c",
    "kreek": "20c_21c",
    "eller": "20c_21c",
    "tubin": "20c_21c",
    "kapp": "20c_21c",
    "härma": "20c_21c",
    "harma": "20c_21c",
    "lüdig": "20c_21c",
    "ludig": "20c_21c",
    "läte": "20c_21c",
    "late": "20c_21c",
    "ponce": "20c_21c",
    "revueltas": "20c_21c",
    "chavez": "20c_21c",
    "chávez": "20c_21c",
    "castro": "20c_21c",
}


# ---------------------------------------------------------------------------
# Normalization & Inference Helpers
# ---------------------------------------------------------------------------

def _is_garbage_composer(val: str) -> bool:
    s = val.strip().lower()
    if not s:
        return True
    if s.startswith("http://") or s.startswith("https://"):
        return True
    if s in {
        "unknown",
        "anonymous",
        "anonymus",
        "anonyme",
        "anonimo",
        "anon",
        "anon.",
        "various",
        "n/a",
        "none",
        "null",
    }:
        return True
    # Looks like a work title rather than composer (e.g., "2 Singspiele (Excerpts)")
    if re.match(r"^\d+\s+", s):
        return True
    return False


def _clean_composer_name(raw: str) -> str:
    s = raw.strip()
    # Strip parenthetical dates like "(1653-1713)" or "(1797-1828)"
    s = re.sub(r"\([^)]*\)", "", s).strip()
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip(" ,;-")
    if "," in s:
        last = s.split(",", 1)[0].strip()
    else:
        parts = s.split()
        last = parts[-1] if parts else s
    return last.lower()


def extract_composer(row: Dict[str, Any]) -> Tuple[str, str]:
    """Return (normalized_composer_key, raw_composer_text) or ('unknown', '')."""
    raw_candidates: List[str] = []
    for k in ("composer", "query_composer"):
        v = row.get(k)
        if isinstance(v, str) and not _is_garbage_composer(v):
            raw_candidates.append(v.strip())

    # Extract from matched_digital_score_path / work_source_path (e.g. OpenScore paths)
    for k in ("matched_digital_score_path", "work_source_path", "source_score"):
        p = row.get(k)
        if isinstance(p, str) and p:
            parts = re.split(r"[/\\]", p)
            for idx, part in enumerate(parts):
                if part.lower() in {"scores", "lieder", "quartets", "sq"} and idx + 1 < len(parts):
                    cand = parts[idx + 1]
                    if cand and not _is_garbage_composer(cand):
                        raw_candidates.append(cand)
                        break

    # Check constituent_strips source_page for known composer tokens in stitched rows
    if not raw_candidates and isinstance(row.get("constituent_strips"), list):
        for st in row["constituent_strips"]:
            sp = str(st.get("source_page", "")).lower()
            for comp in COMPOSER_ERA_MAP:
                if len(comp) >= 5 and comp in sp:
                    return comp, comp

    if raw_candidates:
        raw = raw_candidates[0]
        norm = _clean_composer_name(raw)
        if norm and not _is_garbage_composer(norm):
            return norm, raw
    return "unknown", ""


def extract_work_id(row: Dict[str, Any]) -> str:
    """Return a canonical work-level identifier for per-work concentration checks."""
    for k in ("archive_work_id", "work_id", "digital_work_id", "rism_id", "catalog_id", "slub_id"):
        v = row.get(k)
        if v is not None and str(v).strip():
            return f"{k}:{str(v).strip()}"
    if row.get("group"):
        return f"group:{str(row['group']).strip()}"
    if row.get("slug"):
        base = STRIP_CANVAS_RE.sub("", str(row["slug"]).strip())
        return f"slug:{base}"
    img = get_image_path(row)
    if img:
        stem = Path(img).stem
        base = STRIP_CANVAS_RE.sub("", stem)
        return f"img:{base}"
    return "unknown_work"


def get_image_path(row: Dict[str, Any]) -> str:
    for k in ("image", "image_path", "manuscript_page_path", "path"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _year_to_era(year: int) -> str:
    if year <= 1805:
        return "<=18c"
    if year <= 1905:
        return "19c"
    return "20c_21c"


def infer_era(row: Dict[str, Any], composer_key: str, composer_raw: str) -> str:
    """Return one of '<=18c', '19c', '20c_21c', 'unknown'."""
    for k in ("era_bucket", "era"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            s = v.strip().lower()
            if s in {"<=18c", "18c", "17c", "16c", "baroque", "classical"}:
                return "<=18c"
            if s in {"19c", "romantic"}:
                return "19c"
            if s in {"20c_21c", "20c", "21c", "modern", "modern_20c_21c", "contemporary"}:
                return "20c_21c"

    # 1. Explicit date range in composer or license_evidence or date/year
    text_for_dates = " ".join(
        str(row.get(k, "") or "")
        for k in ("composer", "license_evidence", "date", "year", "title")
    )
    m_range = YEAR_RANGE_RE.search(text_for_dates)
    if m_range:
        birth, death = int(m_range.group(1)), int(m_range.group(2))
        if 1500 <= birth <= death <= 2026:
            return _year_to_era(death)

    # 2. Explicit composer dictionary lookup
    if composer_key in COMPOSER_ERA_MAP:
        return COMPOSER_ERA_MAP[composer_key]
    low_raw = (composer_raw + " " + str(row.get("title", ""))).lower()
    for comp, era in COMPOSER_ERA_MAP.items():
        if len(comp) >= 5 and re.search(rf"\b{re.escape(comp)}\b", low_raw):
            return era

    # 3. Single year fallback (from license_evidence / date / year, avoiding catalog numbers)
    for k in ("license_evidence", "date", "year"):
        v = str(row.get(k, "") or "")
        m_yr = SINGLE_YEAR_RE.search(v)
        if m_yr:
            return _year_to_era(int(m_yr.group(1)))

    # 4. Archive/country hints for 20c-21c international modern collections
    archive_low = str(row.get("archive", "") or "").lower()
    if any(tok in archive_low for tok in ("estonian", "etmm", "gaylord", "contemporary", "20c", "21c")):
        return "20c_21c"

    return "unknown"


def infer_instrumentation_tier(row: Dict[str, Any]) -> str:
    """Return one of 'T4', 'T5', 'T3', 'other_multistaff', 'single_or_unknown'."""
    for k in ("instrumentation_tier", "priority_tier"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            up = v.strip().upper()
            if up.startswith("T4"):
                return "T4"
            if up.startswith("T5"):
                return "T5"
            if up.startswith("T3"):
                return "T3"
            if up in {"OTHER_MULTISTAFF", "MULTISTAFF"}:
                return "other_multistaff"
            if up in {"SINGLE_OR_UNKNOWN", "SINGLE"}:
                return "single_or_unknown"

    corpus = str(row.get("digital_corpus", "") or "").lower()
    if "openscore_sq" in corpus or "quartet" in corpus:
        return "T4"
    if "openscore_lieder" in corpus or "lieder" in corpus:
        return "T5"

    title_blob = " ".join(
        str(row.get(k, "") or "")
        for k in ("title", "work_source_path", "matched_digital_score_path")
    ).lower()

    if any(w in title_blob for w in ("quartet", "quartett", "quatuor", "satb", "string_quartet")):
        return "T4"
    if any(
        w in title_blob
        for w in (
            "lied",
            "song",
            "vocal",
            "voice",
            "cantata",
            "mass",
            "messe",
            "missa",
            "opera",
            "singspiel",
            "requiem",
            "choir",
            "choral",
            "chorus",
            "symphon",
            "sinfonia",
            "orchestr",
            "concerto",
            "oratorio",
            "band",
        )
    ):
        return "T5"
    if any(w in title_blob for w in ("piano", "klavier", "clavier", "harpsichord", "cembalo", "organ", "orgel", "keyboard")):
        return "T3"

    n_staves = None
    for k in ("work_n_staves", "n_staves", "n_staves_est", "ms_n_staves"):
        v = row.get(k)
        if isinstance(v, (int, float)) and v > 0:
            n_staves = int(v)
            break

    if n_staves is not None:
        if n_staves == 4:
            return "T4"
        if n_staves >= 5:
            return "T5"
        if n_staves == 2:
            return "T3"
        if n_staves >= 2:
            return "other_multistaff"
    return "single_or_unknown"


def infer_style_bucket(row: Dict[str, Any], era: str) -> str:
    for k in ("style_bucket", "style"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip().lower()

    blob = " ".join(
        str(row.get(k, "") or "")
        for k in ("title", "archive", "digital_corpus", "source", "work_source_path")
    ).lower()

    if any(w in blob for w in ("jazz", "swing", "ragtime", "blues", "lead sheet", "real book", "big band")):
        return "jazz_lead_sheet"
    if any(w in blob for w in ("folk", "hymn", "choral", "mass", "messe", "missa", "requiem", "psalm", "liturg", "sacred", "traditional")):
        return "folk_hymnal_liturgical"
    if any(w in blob for w in ("band", "march", "wind ensemble", "symphon", "sinfonia", "orchestr", "overture", "ouvert")):
        return "band_orchestral"
    if era == "20c_21c":
        return "contemporary_20c_21c"
    if era == "19c":
        return "romantic"
    if era == "<=18c":
        return "baroque_classical"
    return "unknown"


def infer_purpose_bucket(row: Dict[str, Any], tier: str) -> str:
    for k in ("purpose_bucket", "purpose"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip().lower()

    blob = " ".join(
        str(row.get(k, "") or "")
        for k in ("title", "archive", "digital_corpus", "work_source_path")
    ).lower()

    if any(w in blob for w in ("lead sheet", "fake book", "chord chart")):
        return "lead_sheet"
    if any(w in blob for w in ("etude", "étude", "exercise", "method", "school", "study", "studies", "solfeg")):
        return "pedagogical"
    if any(w in blob for w in ("sketch", "draft", "skizze", "autograph")):
        return "composer_draft"
    if any(w in blob for w in ("part", "stimme", "parte", "violino i", "violino ii", "basso")):
        return "performance_part"
    if tier == "T4":
        return "chamber_quartet"
    if tier == "T3":
        return "solo_piano"
    if tier == "T5":
        if any(w in blob for w in ("symphon", "sinfonia", "orchestr", "band", "overture", "opera", "singspiel")):
            return "conductor_full_score"
        return "vocal_pvg_choral"
    return "unknown"


def infer_orientation(row: Dict[str, Any], read_image_dims: bool = False) -> str:
    for k in ("orientation", "aspect_orientation"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            s = v.strip().lower()
            if s in {"portrait", "landscape", "square"}:
                return s

    w = row.get("width")
    h = row.get("height")
    if (not isinstance(w, (int, float)) or not isinstance(h, (int, float))) and read_image_dims and Image is not None:
        p = get_image_path(row)
        if p and os.path.exists(p):
            try:
                with Image.open(p) as im:
                    w, h = im.size
            except Exception:
                w, h = None, None

    if isinstance(w, (int, float)) and isinstance(h, (int, float)) and w > 0 and h > 0:
        if w > h * 1.02:
            return "landscape"
        if h > w * 1.02:
            return "portrait"
        return "square"
    return "unknown"


def infer_photo_or_clean(row: Dict[str, Any]) -> str:
    for k in ("photo_or_clean", "variation"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            s = v.strip().lower()
            if "photo" in s:
                return "photo"
            if "clean" in s or "scan" in s:
                return "clean"

    img = get_image_path(row)
    if img:
        if PHOTO_PATH_RE.search(img):
            return "photo"
        return "clean"
    return "unknown"


def check_license_compliance(row: Dict[str, Any]) -> Tuple[bool, str]:
    """Return (is_compliant, reason_or_license)."""
    # Check paths/archives/sources for quarantined sources first
    quarantine_blob = " ".join(
        str(row.get(k, "") or "")
        for k in (
            "image",
            "image_path",
            "manuscript_page_path",
            "path",
            "archive",
            "archive_source",
            "source",
            "digital_corpus",
            "iiif_manifest",
            "manifest_url",
        )
    ).lower()
    for bad in QUARANTINED_SUBSTRINGS:
        if bad in quarantine_blob:
            return False, f"quarantined_source:{bad}"

    licenses_found: List[str] = []
    for k in ("license", "manuscript_license", "digital_license"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            licenses_found.append(v.strip())

    # Also check constituent_strips for real_hw_stitched manifests
    strips = row.get("constituent_strips")
    if isinstance(strips, list):
        for st in strips:
            if isinstance(st, dict):
                st_blob = f"{st.get('source_pool', '')} {st.get('source_page', '')} {st.get('archive', '')}".lower()
                for bad in QUARANTINED_SUBSTRINGS:
                    if bad in st_blob:
                        return False, f"quarantined_strip:{bad}"
                sl = st.get("license")
                if isinstance(sl, str) and sl.strip():
                    licenses_found.append(sl.strip())

    if not licenses_found:
        return False, "missing_or_unknown_license"

    for lic in licenses_found:
        if BLOCKED_LICENSE_RE.search(lic):
            return False, f"blocked_license:{lic}"
        if not ALLOWED_LICENSE_RE.match(lic.strip()):
            return False, f"non_allowlisted_license:{lic}"

    return True, licenses_found[0]


# ---------------------------------------------------------------------------
# Core Audit Engine
# ---------------------------------------------------------------------------

def _pct(count: int, total: int) -> float:
    return round(count / total, 4) if total > 0 else 0.0


def _dist_dict(counter: Counter, total: int) -> Dict[str, Dict[str, Any]]:
    return {
        k: {"count": v, "share": _pct(v, total)}
        for k, v in counter.most_common()
    }


def build_gap_report(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Produce prioritized, actionable variance gap items for the next harvest wave."""
    gaps: List[Dict[str, Any]] = []
    total = summary["row_count"]
    if total == 0:
        return [{"priority": "HIGH", "category": "empty", "message": "Manifest has 0 rows."}]

    # 1. License / quarantine blockers
    lic = summary["license_compliance"]
    if lic["non_compliant_count"] > 0:
        gaps.append({
            "priority": "CRITICAL",
            "category": "license_allowlist",
            "message": (
                f"{lic['non_compliant_count']} rows ({lic['non_compliant_share']*100:.1f}%) failed "
                f"commercial allowlist / quarantine checks: {lic['violation_reasons']}. "
                "Purge before merging into training."
            ),
        })

    # 2. Era gaps
    era = summary["era_distribution"]
    s_18 = era.get("<=18c", {}).get("share", 0.0)
    s_19 = era.get("19c", {}).get("share", 0.0)
    s_20 = era.get("20c_21c", {}).get("share", 0.0)
    s_unk = era.get("unknown", {}).get("share", 0.0)
    s_19_21 = round(s_19 + s_20, 4)
    if s_19_21 < ERA_19_21_FLOOR:
        gaps.append({
            "priority": "HIGH",
            "category": "era_19c_21c_floor",
            "message": (
                f"19c+20c_21c share is {s_19_21*100:.1f}% (19c={s_19*100:.1f}%, 20c_21c={s_20*100:.1f}%, "
                f"unknown={s_unk*100:.1f}%), below the >=35% VARIANCE.md floor. "
                "Prioritize 19c Romantic & 20c-21c PD/CC0/CC-BY harvests (Polona, e-manuscripta, ETMM, LOC, Stanford, modern CC0/CC-BY)."
            ),
        })
    if s_20 < 0.15:
        gaps.append({
            "priority": "HIGH",
            "category": "era_20c_21c_shortfall",
            "message": (
                f"20c_21c real-HW share is only {s_20*100:.1f}%. Target early-20c PD (death<=1950), "
                "folk/band/choral notebooks, and 21c CC0/CC-BY handwritten manuscripts."
            ),
        })
    if s_18 > ERA_18C_CEILING:
        gaps.append({
            "priority": "MEDIUM",
            "category": "era_18c_overconcentration",
            "message": f"<=18c share is {s_18*100:.1f}% (>65% ceiling). Down-weight 18c Baroque in next harvest wave.",
        })

    # 3. Composer & work concentration caps
    if summary["composer_cap_flagged"]:
        top_c = summary["top_composers"][0] if summary["top_composers"] else {}
        gaps.append({
            "priority": "HIGH",
            "category": "composer_cap",
            "message": (
                f"Top composer '{top_c.get('name')}' accounts for {top_c.get('share', 0)*100:.1f}% "
                f"(exceeds <=15% cap). Cap per-composer rows before promotion."
            ),
        })
    if summary["work_cap_flagged"]:
        top_w = summary["top_works"][0] if summary["top_works"] else {}
        gaps.append({
            "priority": "HIGH",
            "category": "work_cap",
            "message": (
                f"Top work '{top_w.get('work_id')}' accounts for {top_w.get('share', 0)*100:.1f}% "
                f"(exceeds <=5% cap). Subsample canvases per work before promotion."
            ),
        })

    # 4. Instrumentation tier gaps
    tiers = summary["instrumentation_tier_distribution"]
    underrep_tiers = [t for t in ("T4", "T5", "T3") if tiers.get(t, {}).get("share", 0.0) < 0.10]
    if underrep_tiers:
        gaps.append({
            "priority": "MEDIUM",
            "category": "instrumentation_tiers",
            "message": (
                f"Underrepresented priority tiers (<10% each): {', '.join(underrep_tiers)}. "
                "Boost T4 (string quartets/SATB), T5 (vocal+piano/choral/orchestral), and T3 (piano) in GOLD/IIIF queries."
            ),
        })

    # 5. Style & purpose coverage
    styles = summary["style_distribution"]
    missing_styles = [
        s for s in ("jazz_lead_sheet", "folk_hymnal_liturgical", "contemporary_20c_21c", "band_orchestral", "romantic")
        if styles.get(s, {}).get("share", 0.0) < 0.05
    ]
    if missing_styles:
        gaps.append({
            "priority": "MEDIUM",
            "category": "style_breadth",
            "message": f"Missing/sparse styles (<5%): {', '.join(missing_styles)}.",
        })

    purposes = summary["purpose_distribution"]
    missing_purposes = [
        p for p in ("chamber_quartet", "vocal_pvg_choral", "solo_piano", "conductor_full_score", "lead_sheet", "pedagogical")
        if purposes.get(p, {}).get("share", 0.0) < 0.05
    ]
    if missing_purposes:
        gaps.append({
            "priority": "MEDIUM",
            "category": "purpose_breadth",
            "message": f"Missing/sparse functional purposes (<5%): {', '.join(missing_purposes)}.",
        })

    # 6. Photo vs clean parity
    photo_dist = summary["photo_or_clean_distribution"]
    photo_share = photo_dist.get("photo", {}).get("share", 0.0)
    if photo_share < PHOTO_TARGET_MIN:
        gaps.append({
            "priority": "HIGH",
            "category": "photo_clean_parity",
            "message": (
                f"Offline phone-photo share is {photo_share*100:.1f}% (<60% target). "
                "Pair clean archival scans with `photo-degrade.exe --cpu --suffix _photo` OR ensure "
                "online phone-photo aug p>=0.60 (never do_archival double-degradation)."
            ),
        })

    # 7. Orientation parity
    ori = summary["orientation_distribution"]
    land_share = ori.get("landscape", {}).get("share", 0.0)
    unk_ori = ori.get("unknown", {}).get("share", 0.0)
    if unk_ori > 0.25:
        gaps.append({
            "priority": "LOW",
            "category": "orientation_metadata",
            "message": f"{unk_ori*100:.1f}% of rows lack width/height/orientation metadata. Populate orientation in provenance.",
        })
    elif land_share < LANDSCAPE_TARGET_MIN or land_share > LANDSCAPE_TARGET_MAX:
        gaps.append({
            "priority": "LOW",
            "category": "orientation_balance",
            "message": f"Landscape share is {land_share*100:.1f}% (target ~30-38% landscape / 62-70% portrait).",
        })

    return gaps


def audit_rows(
    rows: Iterable[Dict[str, Any]],
    name: str = "manifest",
    read_image_dims: bool = False,
) -> Dict[str, Any]:
    """Audit an iterable of manifest row dicts and return a structured report."""
    total = 0
    composer_counts: Counter = Counter()
    work_counts: Counter = Counter()
    era_counts: Counter = Counter()
    tier_counts: Counter = Counter()
    style_counts: Counter = Counter()
    purpose_counts: Counter = Counter()
    orientation_counts: Counter = Counter()
    photo_counts: Counter = Counter()
    archive_counts: Counter = Counter()
    license_ok = 0
    license_bad = 0
    violation_reasons: Counter = Counter()
    provenance_present: Counter = Counter()

    prov_fields = (
        "era_bucket",
        "instrumentation_tier",
        "style_bucket",
        "purpose_bucket",
        "orientation",
        "license",
        "archive",
        "photo_or_clean",
    )

    for row in rows:
        total += 1
        comp_key, comp_raw = extract_composer(row)
        composer_counts[comp_key] += 1

        work_id = extract_work_id(row)
        work_counts[work_id] += 1

        era = infer_era(row, comp_key, comp_raw)
        era_counts[era] += 1

        tier = infer_instrumentation_tier(row)
        tier_counts[tier] += 1

        style = infer_style_bucket(row, era)
        style_counts[style] += 1

        purpose = infer_purpose_bucket(row, tier)
        purpose_counts[purpose] += 1

        orientation = infer_orientation(row, read_image_dims=read_image_dims)
        orientation_counts[orientation] += 1

        p_or_c = infer_photo_or_clean(row)
        photo_counts[p_or_c] += 1

        arch = str(row.get("archive") or row.get("archive_source") or row.get("source") or "unknown")
        archive_counts[arch] += 1

        ok, reason = check_license_compliance(row)
        if ok:
            license_ok += 1
        else:
            license_bad += 1
            violation_reasons[reason] += 1

        for pf in prov_fields:
            if row.get(pf) not in (None, ""):
                provenance_present[pf] += 1

    known_composers = [(k, v) for k, v in composer_counts.most_common() if k != "unknown"]
    top_composers = [
        {"name": k, "count": v, "share": _pct(v, total)}
        for k, v in known_composers[:10]
    ]
    top_composer_share = top_composers[0]["share"] if top_composers else 0.0
    unknown_composer_share = _pct(composer_counts.get("unknown", 0), total)

    top_works = [
        {"work_id": k, "count": v, "share": _pct(v, total)}
        for k, v in work_counts.most_common(10)
    ]
    top_work_share = top_works[0]["share"] if top_works else 0.0

    summary: Dict[str, Any] = {
        "name": name,
        "row_count": total,
        "unique_works": len(work_counts),
        "unique_composers_known": len(known_composers),
        "unknown_composer_share": unknown_composer_share,
        "top_composer_share": top_composer_share,
        "composer_cap_flagged": top_composer_share > COMPOSER_CAP,
        "top_composers": top_composers,
        "top_work_share": top_work_share,
        "work_cap_flagged": top_work_share > WORK_CAP,
        "top_works": top_works,
        "era_distribution": _dist_dict(era_counts, total),
        "instrumentation_tier_distribution": _dist_dict(tier_counts, total),
        "style_distribution": _dist_dict(style_counts, total),
        "purpose_distribution": _dist_dict(purpose_counts, total),
        "orientation_distribution": _dist_dict(orientation_counts, total),
        "photo_or_clean_distribution": _dist_dict(photo_counts, total),
        "archive_distribution": _dist_dict(archive_counts, total),
        "license_compliance": {
            "compliant_count": license_ok,
            "non_compliant_count": license_bad,
            "non_compliant_share": _pct(license_bad, total),
            "pass": license_bad == 0,
            "violation_reasons": dict(violation_reasons.most_common(20)),
        },
        "explicit_provenance_coverage": {
            pf: _pct(provenance_present.get(pf, 0), total) for pf in prov_fields
        },
    }
    summary["gap_report"] = build_gap_report(summary)
    return summary


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def render_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = ["# HW & GOLD Variance Audit Report", ""]
    sections = list(report["manifests"].values())
    if "combined" in report and report["combined"]:
        sections.append(report["combined"])

    for sec in sections:
        lines.append(f"## {sec['name']} (`{sec['row_count']:,}` rows)")
        lines.append(
            f"- **Works / Composers:** {sec['unique_works']:,} unique works | "
            f"{sec['unique_composers_known']:,} known composers "
            f"(unknown composer: {sec['unknown_composer_share']*100:.1f}%)"
        )
        tc = sec["top_composers"][0] if sec["top_composers"] else {"name": "none", "share": 0.0}
        tw = sec["top_works"][0] if sec["top_works"] else {"work_id": "none", "share": 0.0}
        lines.append(
            f"- **Concentration Caps:** top composer `{tc['name']}` = {tc['share']*100:.1f}% "
            f"({'FLAG >15%' if sec['composer_cap_flagged'] else 'OK <=15%'}) | "
            f"top work `{tw['work_id']}` = {tw['share']*100:.1f}% "
            f"({'FLAG >5%' if sec['work_cap_flagged'] else 'OK <=5%'})"
        )
        era_str = ", ".join(
            f"{k}={sec['era_distribution'].get(k, {}).get('share', 0)*100:.1f}%"
            for k in ("<=18c", "19c", "20c_21c", "unknown")
        )
        lines.append(f"- **Era:** {era_str}")
        tier_str = ", ".join(
            f"{k}={sec['instrumentation_tier_distribution'].get(k, {}).get('share', 0)*100:.1f}%"
            for k in ("T4", "T5", "T3", "other_multistaff", "single_or_unknown")
        )
        lines.append(f"- **Instrumentation Tiers:** {tier_str}")
        ori_str = ", ".join(
            f"{k}={sec['orientation_distribution'].get(k, {}).get('share', 0)*100:.1f}%"
            for k in ("portrait", "landscape", "square", "unknown")
        )
        lines.append(f"- **Orientation:** {ori_str}")
        pc_str = ", ".join(
            f"{k}={sec['photo_or_clean_distribution'].get(k, {}).get('share', 0)*100:.1f}%"
            for k in ("photo", "clean", "unknown")
        )
        lines.append(f"- **Photo / Clean:** {pc_str}")
        lic = sec["license_compliance"]
        lines.append(
            f"- **License Allowlist:** {'PASS' if lic['pass'] else 'FAIL'} "
            f"({lic['compliant_count']:,} ok, {lic['non_compliant_count']:,} violations)"
        )
        if sec["gap_report"]:
            lines.append("- **Actionable Gaps:**")
            for g in sec["gap_report"]:
                lines.append(f"  - **[{g['priority']}] `{g['category']}`:** {g['message']}")
        lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Audit GOLD & real-HW manifests against VARIANCE.md §7.")
    ap.add_argument("manifests", nargs="+", help="One or more .jsonl manifest paths.")
    ap.add_argument("--out", type=str, default="", help="Write structured JSON report to this path.")
    ap.add_argument("--md-out", type=str, default="", help="Write markdown summary to this path.")
    ap.add_argument(
        "--read-image-dims",
        action="store_true",
        help="Read image headers via PIL when width/height are missing.",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 2 if any license allowlist violation is detected.",
    )
    args = ap.parse_args(argv)

    manifest_reports: Dict[str, Any] = {}
    all_rows: List[Dict[str, Any]] = []
    any_license_fail = False

    for mpath_str in args.manifests:
        p = Path(mpath_str)
        if not p.exists():
            print(f"[ERROR] Manifest not found: {p}", file=sys.stderr)
            return 1
        rows = load_jsonl(p)
        label = f"{p.parent.name}/{p.name}"
        rep = audit_rows(rows, name=label, read_image_dims=args.read_image_dims)
        manifest_reports[str(p)] = rep
        all_rows.extend(rows)
        if not rep["license_compliance"]["pass"]:
            any_license_fail = True

    combined = (
        audit_rows(all_rows, name="COMBINED_ALL_MANIFESTS", read_image_dims=args.read_image_dims)
        if len(args.manifests) > 1
        else None
    )

    full_report = {
        "manifests": manifest_reports,
        "combined": combined,
    }

    md = render_markdown(full_report)
    print(md)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.md_out:
        md_p = Path(args.md_out)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(md, encoding="utf-8")

    if args.strict and any_license_fail:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Wienbibliothek 19c Schubert / Hugo Wolf / Brahms Paired Real-HW Harvester.

Queries Wienbibliothek im Rathaus OAI-PMH (``set=Musik``) + IIIF Presentation v2
manifests, verifies ``PDM 1.0`` + ``music_autograph`` per record, enforces strict
eval/Vault-60/MHc-5391 exclusion, performs automated 1:1 D-number / Opus / Title
pairing against local commercial-clean digital scores (OpenScore Lieder CC0,
OpenScore StringQuartets CC0, PDMX-CC0, Hauptstimme MIT, and optional SQLite
index), and downloads medium-high-res (~1800 px wide) IIIF canvases + staged
MusicXMLs + ``jobs.jsonl`` into ``D:\\tmp\\wien_gold_w2\\`` ready for
``scripts/align_cached_hw_symbolic.py``.

CPU-only. ZERO C:\\ writes (all temp/cache forced to D:\\tmp\\).
"""
from __future__ import annotations

import os
from pathlib import Path

if os.name == "nt" and Path("D:/").exists():
    _TMP_DIR = r"D:\tmp\wien_gold_w2\tmp"
    os.environ["TEMP"] = _TMP_DIR
    os.environ["TMP"] = _TMP_DIR
    os.environ["TMPDIR"] = _TMP_DIR
    try:
        os.makedirs(_TMP_DIR, exist_ok=True)
    except OSError:
        pass

import argparse
import concurrent.futures
import json
import re
import shutil
import sqlite3
import sys
import time
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import audit_hw_variance as awv  # noqa: E402

OAI_MUSIK_URL = (
    "https://www.digital.wienbibliothek.at/oai/"
    "?verb=ListRecords&metadataPrefix=oai_dc&set=Musik"
)
IIIF_MANIFEST_TMPL = "https://www.digital.wienbibliothek.at/i3f/v20/{vlid}/manifest"
USER_AGENT = "sheet-music-converter/1.0 (+https://github.com/gregoreesmaa)"

DEFAULT_OUT_DIR = Path(r"D:\tmp\wien_gold_w2")
DEFAULT_OPENSCORE_LIEDER = Path(r"D:\tmp\openscore-lieder\scores")
DEFAULT_OPENSCORE_SQ = Path(r"D:\tmp\openscore-sq-repo\scores")
DEFAULT_DIGITAL_MANIFEST = Path(r"D:\tmp\mega_corpus_200gb\digital_sources\manifest.jsonl")
DEFAULT_DIGITAL_SQLITE = Path(r"D:\tmp\mega_corpus_200gb\digital_97k_meta_index.sqlite")

ALLOW_DIGITAL_SOURCES = {
    "openscore_lieder",
    "openscore_sq",
    "pdmx_curated",
    "zenodo_hauptstimme",
    "github_musetrainer",
}
SOURCE_PRIORITY = {
    "openscore_lieder": 0,
    "openscore_sq": 1,
    "pdmx_curated": 2,
    "zenodo_hauptstimme": 3,
    "github_musetrainer": 4,
}

ALLOWED_LIC_SUBS: Tuple[str, ...] = (
    "cc0",
    "pdm",
    "public domain",
    "cc-by-4",
    "cc-by 4",
    "mit",
    "apache",
    "bsd",
)

QUARANTINE_SUBS: Tuple[str, ...] = (
    "gallica",
    "bnf.fr",
    "btv1b",
    "debussy-omr",
    "cvc-muscima",
    "corpus10x-nc",
    "openewld",
    "doremi",
    "cc-by-nc",
    "cc-by-sa",
    "cc-by-nd",
    "cc-by-3.0",
    "by-nc",
    "noc-nc",
    "mozart-k458",
)


def _is_commercial_clean_license(lic: str) -> bool:
    low = (lic or "").strip().lower()
    if not low:
        return False
    if any(q in low for q in QUARANTINE_SUBS):
        return False
    if re.search(r"\b(?:by-nc|noc-nc|nc-nd|nc-sa|by-sa|by-nd)\b|non-?commercial|in copyright|inc/1\.0|3\.0", low):
        return False
    return any(a in low for a in ALLOWED_LIC_SUBS)

# Already harvested Winterreise MHc-5391 (68 canvases, 63 GOLD rows)
EXCLUDED_VLIDS = {"435712"}
EXCLUDED_TITLE_SUBSTRS = ("winterreise", "mhc-5391", "mhc 5391")

# Solo-instrument arrangement markers that must not pair with voice+piano Lieder
ARRANGEMENT_MARKERS = (
    "ubertrag",
    "fuer cello alleine",
    "fur cello alleine",
    "cello alleine",
    "accompaniment for guitar",
    "solo piano arrg",
)

D_RE = re.compile(r"(?<![a-z0-9])(?:d\.?\s*|dv\.?\s*)(\d{1,4}[a-z]?)(?![a-z0-9])", re.I)
OP_RE = re.compile(r"(?<![a-z0-9])op\.?\s*(\d{1,3}[a-z]?)(?![a-z0-9])", re.I)
HEX_STEM_RE = re.compile(r"^[0-9a-f]{10,}$", re.I)
HEX_SHARD_RE = re.compile(r"^[0-9a-f]{2}$", re.I)

GENERIC_TITLES = {
    "sonatina",
    "sonata",
    "sonate",
    "impromptu",
    "symphony",
    "symphonie",
    "ecossaise",
    "waltz",
    "walzer",
    "landler",
    "minuet",
    "menuett",
    "allegretto",
    "adagio",
    "andante",
    "serenade",
    "standchen",
    "sehnsucht",
    "lieder",
    "lied",
    "skizzenbuch",
}


# ---------------------------------------------------------------------------
# Normalization & Extraction Helpers
# ---------------------------------------------------------------------------

def norm_text(s: str) -> str:
    """Fold diacritics/punctuation to lowercase ASCII tokens."""
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def slugify(s: str, max_len: int = 64) -> str:
    n = norm_text(s).replace(" ", "_")
    n = re.sub(r"_+", "_", n).strip("_")
    return n[:max_len] or "work"


def extract_d_numbers(text: str) -> Set[str]:
    """Extract Schubert Deutsch numbers (ignoring D.2 edition marker)."""
    out: Set[str] = set()
    for m in D_RE.finditer(text or ""):
        val = m.group(1).lower()
        if val == "2":
            # 'D.2' is commonly used for Deutsch 2nd edition in library catalogs
            continue
        out.add(val)
    return out


def extract_op_numbers(text: str) -> Set[str]:
    """Extract Opus numbers (e.g. '46', '91', '56b')."""
    out: Set[str] = set()
    for m in OP_RE.finditer(text or ""):
        out.add(m.group(1).lower())
    return out


def is_hex_filename(name: str) -> bool:
    stem = Path(name).stem
    return bool(HEX_STEM_RE.match(stem))


def parse_page_count_hint(formats: Sequence[str]) -> int:
    """Best-effort page count from Wienbibliothek dc:format strings."""
    best = 0
    for f in formats or []:
        for m in re.finditer(r"\((\d+)\s*S\.?\)", f):
            best = max(best, int(m.group(1)))
        for m in re.finditer(r"(\d+)\s*S\.?\b", f):
            best = max(best, int(m.group(1)))
        for m in re.finditer(r"(\d+)\s*Bl\.?\b", f):
            best = max(best, int(m.group(1)) * 2)
    return best


def is_pdm_rights(rights: Sequence[str]) -> bool:
    for rg in rights or []:
        up = (rg or "").upper()
        if "PDM 1.0" in up or "PDM-1.0" in up or "PUBLICDOMAIN/MARK/1.0" in up:
            return True
    return False


def classify_target_composer(creators: Sequence[str], allowed: Set[str]) -> Optional[str]:
    joined = " | ".join(creators or []).lower()
    if "schubert" in allowed and "schubert" in joined:
        return "schubert"
    if "wolf" in allowed and ("wolf, hugo" in joined or "hugo wolf" in joined):
        return "wolf"
    if "brahms" in allowed and "brahms" in joined:
        return "brahms"
    return None


def is_blocked_work(
    *,
    vlid: str,
    composer: str,
    titles: Sequence[str],
    descriptions: Sequence[str],
    vault_bl: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Enforce MHc-5391 / Winterreise + suite31_hw / NorthStar / Vault-60 exclusions."""
    if str(vlid) in EXCLUDED_VLIDS:
        return f"excluded_vlid:{vlid}"
    joined = " | ".join(list(titles or []) + list(descriptions or []))
    joined_low = joined.lower()
    for tok in EXCLUDED_TITLE_SUBSTRS:
        if tok in joined_low:
            return f"excluded_title:{tok}"
    probe = {
        "image": f"wien_{vlid}",
        "group": f"wien_{composer}_{vlid}",
        "title": " | ".join(titles or []),
        "source_id": str(vlid),
        "work_id": f"wien_{vlid}",
    }
    ev = awv.check_eval_blocklist(probe)
    if ev:
        return f"eval_blocklist:{ev}"
    vb = awv.check_vault60_blocklist(probe, vault_bl)
    if vb:
        return f"vault60_blocklist:{vb}"
    return None


# ---------------------------------------------------------------------------
# Local Digital Score Indexer
# ---------------------------------------------------------------------------

def index_local_digital_scores(
    *,
    openscore_lieder_dir: Path = DEFAULT_OPENSCORE_LIEDER,
    openscore_sq_dir: Path = DEFAULT_OPENSCORE_SQ,
    digital_manifest: Path = DEFAULT_DIGITAL_MANIFEST,
    digital_sqlite: Path = DEFAULT_DIGITAL_SQLITE,
    vault_bl: Optional[Dict[str, Any]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Index commercial-clean Schubert, Hugo Wolf, and Brahms MusicXML/MXL scores."""
    digital: Dict[str, List[Dict[str, Any]]] = {"schubert": [], "wolf": [], "brahms": []}
    seen_paths: Set[str] = set()

    def _add(comp: str, src: str, title: str, path_str: str, lic: str) -> None:
        src_norm = (src or "").strip().lower()
        if src_norm not in ALLOW_DIGITAL_SOURCES:
            return
        if not _is_commercial_clean_license(lic):
            return
        if not path_str or any(q in path_str.lower() for q in QUARANTINE_SUBS):
            return
        p = Path(path_str)
        if not p.is_file() or p.suffix.lower() not in (".mxl", ".musicxml", ".xml"):
            return
        if "_melody" in p.stem.lower():
            return
        key = str(p.resolve()).lower()
        if key in seen_paths:
            return
        probe = {"image": p.name, "group": p.parent.name, "title": title, "matched_digital_score_path": str(p)}
        if awv.check_eval_blocklist(probe) or awv.check_vault60_blocklist(probe, vault_bl):
            return
        seen_paths.add(key)

        # Avoid matching hex hash filenames or 2-char hex shard dirs (e.g. pdmx_curated/d8/...) as D-numbers
        name_part = "" if is_hex_filename(p.name) else p.stem
        parent_part = "" if HEX_SHARD_RE.match(p.parent.name) else p.parent.name
        gparent_part = "" if (HEX_SHARD_RE.match(p.parent.parent.name) or p.parent.parent.name == "pdmx_curated") else p.parent.parent.name
        meta_text = f"{title} {gparent_part} {parent_part} {name_part}"
        d_nums = extract_d_numbers(meta_text)
        op_nums = extract_op_numbers(meta_text)
        norm_title = norm_text(re.sub(r"\b(franz|schubert|johannes|brahms|hugo|wolf|d\.?\s*\d+[a-z]?|op\.?\s*\d+[a-z]?)\b", "", title, flags=re.I))
        song_folder = norm_text(re.sub(r"^\d+[_\s]+", "", p.parent.name))
        song_folder_clean = norm_text(re.sub(r",?\s*d\.?\s*\d+[a-z]?.*$", "", re.sub(r"^\d+[_\s]+", "", p.parent.name), flags=re.I))

        digital[comp].append({
            "source": src_norm,
            "license": lic,
            "title": title,
            "path": str(p),
            "parent": p.parent.name,
            "grandparent": p.parent.parent.name,
            "d_nums": d_nums,
            "op_nums": op_nums,
            "norm_title": norm_title,
            "song_folder": song_folder,
            "song_folder_clean": song_folder_clean,
            "norm_meta": norm_text(meta_text),
        })

    # 1. Direct walk of OpenScore Lieder & OpenScore StringQuartets (highest priority CC0)
    for src, root in (("openscore_lieder", openscore_lieder_dir), ("openscore_sq", openscore_sq_dir)):
        if not root.is_dir():
            continue
        for comp, folder in (
            ("schubert", "Schubert,_Franz"),
            ("wolf", "Wolf,_Hugo"),
            ("brahms", "Brahms,_Johannes"),
        ):
            cdir = root / folder
            if not cdir.is_dir():
                continue
            for mxl in sorted(cdir.rglob("*.mxl")):
                _add(comp, src, f"{mxl.parent.parent.name} / {mxl.parent.name}", str(mxl), "CC0-1.0")

    # 2. Digital manifest JSONL (PDMX-CC0, Hauptstimme MIT, etc.)
    if digital_manifest.is_file():
        with digital_manifest.open("r", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                low = ln.lower()
                if not any(k in low for k in ("schubert", "brahms", "wolf")):
                    continue
                try:
                    r = json.loads(ln)
                except Exception:
                    continue
                if r.get("commercial_use_allowed") is False:
                    continue
                src = str(r.get("source") or "").strip().lower()
                if src not in ALLOW_DIGITAL_SOURCES:
                    continue
                if str(r.get("format") or "").strip().lower() not in ("mxl", "musicxml", "xml"):
                    continue
                comp_s = (r.get("composer") or "").lower()
                p_s = str(r.get("path") or "").strip()
                t_s = str(r.get("title") or "")
                lic = str(r.get("license_spdx") or r.get("license") or "").strip()
                if not _is_commercial_clean_license(lic):
                    continue
                combo_low = f"{comp_s} {p_s}".lower()
                if "schubert" in combo_low:
                    _add("schubert", src, t_s, p_s, lic)
                elif "wolf, hugo" in combo_low or "hugo wolf" in combo_low or "wolf,_hugo" in combo_low:
                    _add("wolf", src, t_s, p_s, lic)
                elif "brahms" in combo_low:
                    _add("brahms", src, t_s, p_s, lic)

    # 3. Optional SQLite index (if present and non-empty; strictly fail-closed)
    if digital_sqlite.is_file() and digital_sqlite.stat().st_size > 0:
        conn = None
        try:
            conn = sqlite3.connect(str(digital_sqlite))
            cur = conn.cursor()
            tables = [row[0] for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            if tables:
                tbl = "works" if "works" in tables else tables[0]
                cols = [c[1] for c in cur.execute(f"PRAGMA table_info({tbl})").fetchall()]
                col_set = set(cols)
                if {"commercial_clean", "eval_excluded", "path", "source"}.issubset(col_set) and (
                    "license_spdx" in col_set or "license" in col_set
                ):
                    for row in cur.execute(
                        f"SELECT * FROM {tbl} WHERE commercial_clean = 1 AND eval_excluded = 0"
                    ):
                        r = dict(zip(cols, row))
                        src_s = str(r.get("source") or "").strip().lower()
                        if src_s not in ALLOW_DIGITAL_SOURCES:
                            continue
                        lic_s = str(r.get("license_spdx") or r.get("license") or "").strip()
                        if not _is_commercial_clean_license(lic_s):
                            continue
                        path_s = str(r.get("path") or "").strip()
                        comp_s = str(
                            r.get("xml_composer")
                            or r.get("raw_composer")
                            or r.get("composer")
                            or r.get("composer_canon")
                            or ""
                        )
                        title_s = str(r.get("xml_title") or r.get("raw_title") or r.get("title") or "")
                        cl = f"{comp_s} {path_s}".lower()
                        if "schubert" in cl:
                            _add("schubert", src_s, title_s, path_s, lic_s)
                        elif "wolf, hugo" in cl or "hugo wolf" in cl or "wolf,_hugo" in cl or ("wolf" in comp_s.lower() and "hugo" in comp_s.lower()):
                            _add("wolf", src_s, title_s, path_s, lic_s)
                        elif "brahms" in cl:
                            _add("brahms", src_s, title_s, path_s, lic_s)
        except Exception:
            pass
        finally:
            if conn is not None:
                conn.close()

    for comp in digital:
        digital[comp].sort(key=lambda d: (SOURCE_PRIORITY.get(d["source"], 99), d["path"]))
    return digital


# ---------------------------------------------------------------------------
# 1:1 Pairing Logic
# ---------------------------------------------------------------------------

def _narrow_cycle_candidates(
    cands: List[Dict[str, Any]],
    wien_titles: Sequence[str],
) -> List[Dict[str, Any]]:
    """When a Wienbibliothek manuscript is a single song from a cycle/opus, narrow to that exact song."""
    if len(cands) <= 1:
        return cands
    w_norm = norm_text(" | ".join(wien_titles))
    # Try matching song folder names directly inside the Wienbibliothek title
    narrowed = [
        c for c in cands
        if len(c["song_folder_clean"]) >= 6 and c["song_folder_clean"] in w_norm
    ]
    if narrowed:
        return narrowed
    # Try matching explicit song number (e.g. 'op. 46, N° 4', 'D 957/14', 'op. 91, Nr. 2')
    m_num = re.search(r"(?:/|nr\.?\s*|no\.?\s*|n°\s*|,\s*)(\d{1,2})\b", " | ".join(wien_titles), re.I)
    if m_num:
        num = int(m_num.group(1))
        by_num = [
            c for c in cands
            if re.match(rf"^0?{num}[_\s]", c["parent"])
        ]
        if by_num:
            return by_num
    return cands


def match_wien_record(
    rec: Dict[str, Any],
    composer: str,
    digital_index: Dict[str, List[Dict[str, Any]]],
) -> Tuple[List[Dict[str, Any]], str]:
    """Pair one Wienbibliothek OAI record with 1+ verified local digital scores."""
    titles = rec.get("titles") or []
    t_join = " | ".join(titles)
    t_norm = norm_text(t_join)

    # Reject solo-instrument arrangements (e.g. cello-alone Erlkönig)
    if any(mk in t_norm for mk in ARRANGEMENT_MARKERS):
        return [], ""

    pool = digital_index.get(composer) or []
    matched: List[Dict[str, Any]] = []
    reason = ""

    if composer == "schubert":
        # 1. Primary: exact Deutsch number
        w_dnums = extract_d_numbers(t_join)
        if w_dnums:
            cands = [d for d in pool if w_dnums & d["d_nums"]]
            if cands:
                # Prefer OpenScore CC0 if present, narrow single-song excerpts
                os_cands = [c for c in cands if c["source"] in ("openscore_lieder", "openscore_sq")]
                chosen = _narrow_cycle_candidates(os_cands or cands, titles)
                matched = chosen
                reason = f"D.{sorted(w_dnums)[0]}"

        # 2. Secondary: exact work/cycle title (e.g. Die schöne Müllerin, Deutsche Messe, Psalm 23)
        if not matched:
            if "die schone mullerin" in t_norm:
                os_dm = [d for d in pool if d["source"] == "openscore_lieder" and "795" in d["d_nums"]]
                if os_dm:
                    matched = os_dm
                    reason = "title:die_schone_mullerin(D.795)"
            else:
                title_hits = []
                for d in pool:
                    nt = d["norm_title"]
                    if len(nt) >= 7 and nt not in GENERIC_TITLES:
                        if f" {nt} " in f" {t_norm} ":
                            if not any(mk in d["norm_meta"] for mk in ARRANGEMENT_MARKERS):
                                title_hits.append(d)
                if title_hits:
                    matched = title_hits[:6]
                    reason = f"title:{title_hits[0]['norm_title']}"

    elif composer == "wolf":
        w_titles: List[str] = []
        for t in titles:
            m_ang = re.search(r"<([^>]+)>", t)
            if m_ang:
                w_titles.append(norm_text(m_ang.group(1)))
            w_titles.append(norm_text(re.sub(r"[:\[\(].*", "", t)))
        w_titles = [wt for wt in w_titles if len(wt) >= 5 and wt not in GENERIC_TITLES]
        for d in pool:
            ds = d["song_folder_clean"]
            dt = d["norm_title"]
            if any(
                wt == ds or (len(wt) >= 7 and (wt in ds or wt in dt))
                for wt in w_titles
            ):
                matched.append(d)
        if matched:
            reason = f"title:{w_titles[0]}"

    elif composer == "brahms":
        # 1. Primary: exact Opus number
        w_ops = extract_op_numbers(t_join)
        if w_ops:
            cands = [d for d in pool if w_ops & d["op_nums"]]
            if cands:
                os_cands = [c for c in cands if c["source"] in ("openscore_lieder", "openscore_sq")]
                chosen = _narrow_cycle_candidates(os_cands or cands, titles)
                matched = chosen
                reason = f"Op.{sorted(w_ops)[0]}"
        # 2. Secondary: named Symphonies (e.g. '2. Symphonie : D-Dur' -> Op. 73)
        if not matched:
            sym_map = {
                "1 symphonie": "68",
                "2 symphonie": "73",
                "3 symphonie": "90",
                "4 symphonie": "98",
            }
            for sym_k, op_v in sym_map.items():
                if sym_k in t_norm:
                    cands = [d for d in pool if op_v in d["op_nums"]]
                    if cands:
                        matched = cands
                        reason = f"symphony:Op.{op_v}"
                        break

    # Deduplicate by path and cap to 24 candidates (e.g. full song cycles like D.795)
    dedup: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for d in matched:
        if d["path"] not in seen:
            seen.add(d["path"])
            dedup.append(d)
    return dedup[:24], reason


# ---------------------------------------------------------------------------
# OAI-PMH & IIIF Network Operations
# ---------------------------------------------------------------------------

def _http_get(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(1.2 * (attempt + 1))
    raise RuntimeError(f"HTTP GET failed ({url}): {last_err}")


def harvest_oai_musik(cache_path: Path, refresh: bool = False) -> List[Dict[str, Any]]:
    """Fetch (or load cached) Wienbibliothek OAI-PMH ``set=Musik`` records."""
    if cache_path.is_file() and not refresh:
        return [
            json.loads(ln)
            for ln in cache_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    ns = {"o": "http://www.openarchives.org/OAI/2.0/", "dc": "http://purl.org/dc/elements/1.1/"}
    url: Optional[str] = OAI_MUSIK_URL
    records: List[Dict[str, Any]] = []
    while url:
        xml_txt = _http_get(url, timeout=30).decode("utf-8", errors="ignore")
        root = ET.fromstring(xml_txt)
        for rec in root.findall(".//o:record", ns):
            hdr = rec.find("o:header", ns)
            if hdr is None or hdr.attrib.get("status") == "deleted":
                continue
            ident = hdr.findtext("o:identifier", "", ns)
            vlid = ident.rsplit(":", 1)[-1]
            records.append({
                "vlid": vlid,
                "identifier": ident,
                "sets": [s.text for s in hdr.findall("o:setSpec", ns) if s.text],
                "titles": [t.text for t in rec.findall(".//dc:title", ns) if t.text],
                "creators": [c.text for c in rec.findall(".//dc:creator", ns) if c.text],
                "descriptions": [d.text for d in rec.findall(".//dc:description", ns) if d.text],
                "dates": [d.text for d in rec.findall(".//dc:date", ns) if d.text],
                "formats": [f.text for f in rec.findall(".//dc:format", ns) if f.text],
                "rights": [rg.text for rg in rec.findall(".//dc:rights", ns) if rg.text],
                "identifiers": [i.text for i in rec.findall(".//dc:identifier", ns) if i.text],
            })
        rt = root.findtext(".//o:resumptionToken", "", ns)
        url = (
            f"https://www.digital.wienbibliothek.at/oai/?verb=ListRecords&resumptionToken={rt}"
            if rt else None
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(cache_path)
    return records


def extract_iiif_canvases(manifest: Dict[str, Any], target_width: int = 1800) -> List[Dict[str, Any]]:
    """Extract ordered IIIF canvas download specs (~target_width px wide, never upscaled)."""
    seqs = manifest.get("sequences") or []
    if not seqs:
        return []
    out: List[Dict[str, Any]] = []
    for idx, cv in enumerate(seqs[0].get("canvases") or []):
        imgs = cv.get("images") or []
        if not imgs:
            continue
        res = imgs[0].get("resource") or {}
        svc = res.get("service") or {}
        svc_id = svc.get("@id") or ""
        w = int(cv.get("width") or res.get("width") or 0)
        h = int(cv.get("height") or res.get("height") or 0)
        if svc_id:
            if w > 0 and w > target_width:
                img_url = f"{svc_id.rstrip('/')}/full/{target_width},/0/default.jpg"
            else:
                img_url = f"{svc_id.rstrip('/')}/full/full/0/default.jpg"
        else:
            img_url = res.get("@id") or ""
        if not img_url:
            continue
        out.append({
            "canvas_idx": idx,
            "label": str(cv.get("label") or f"p{idx + 1:03d}"),
            "width": w,
            "height": h,
            "image_url": img_url,
            "service_id": svc_id,
        })
    return out


def _download_one_canvas(url: str, dest: Path) -> Tuple[bool, str]:
    if dest.is_file() and dest.stat().st_size > 2048:
        try:
            with Image.open(dest) as im:
                im.verify()
            return True, "cached"
        except Exception:
            dest.unlink(missing_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = _http_get(url, timeout=45, retries=3)
    tmp = dest.with_suffix(".jpg.tmp")
    tmp.write_bytes(data)
    try:
        with Image.open(tmp) as im:
            im.verify()
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        return False, f"invalid_image:{exc}"
    tmp.replace(dest)
    return True, "downloaded"


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def run_harvest(
    *,
    out_dir: Path,
    composers: Set[str],
    target_width: int = 1800,
    workers: int = 4,
    max_works: int = 100,
    max_canvases_per_work: int = 80,
    refresh_oai: bool = False,
    dry_run: bool = False,
    openscore_lieder_dir: Path = DEFAULT_OPENSCORE_LIEDER,
    openscore_sq_dir: Path = DEFAULT_OPENSCORE_SQ,
    digital_manifest: Path = DEFAULT_DIGITAL_MANIFEST,
    digital_sqlite: Path = DEFAULT_DIGITAL_SQLITE,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    vault_bl = awv.load_vault60_blocklist()

    digital_idx = index_local_digital_scores(
        openscore_lieder_dir=openscore_lieder_dir,
        openscore_sq_dir=openscore_sq_dir,
        digital_manifest=digital_manifest,
        digital_sqlite=digital_sqlite,
        vault_bl=vault_bl,
    )

    oai_cache = out_dir / "oai_musik_cache.jsonl"
    oai_records = harvest_oai_musik(oai_cache, refresh=refresh_oai)

    matched_works: List[Dict[str, Any]] = []
    blocked_works: List[Dict[str, Any]] = []

    for rec in oai_records:
        if "music_autograph" not in (rec.get("sets") or []):
            continue
        if not is_pdm_rights(rec.get("rights") or []):
            continue
        comp = classify_target_composer(rec.get("creators") or [], composers)
        if comp is None:
            continue

        blk = is_blocked_work(
            vlid=str(rec["vlid"]),
            composer=comp,
            titles=rec.get("titles") or [],
            descriptions=rec.get("descriptions") or [],
            vault_bl=vault_bl,
        )
        if blk:
            blocked_works.append({"vlid": rec["vlid"], "composer": comp, "titles": rec.get("titles", [])[:2], "reason": blk})
            continue

        cands, match_reason = match_wien_record(rec, comp, digital_idx)
        if not cands:
            continue

        title_main = (rec.get("titles") or [f"vlid_{rec['vlid']}"])[0]
        work_slug = f"wien_{comp}_{rec['vlid']}_{slugify(title_main, 36)}"
        matched_works.append({
            "vlid": str(rec["vlid"]),
            "composer": comp,
            "work_slug": work_slug,
            "titles": rec.get("titles") or [],
            "dates": rec.get("dates") or [],
            "formats": rec.get("formats") or [],
            "page_hint": parse_page_count_hint(rec.get("formats") or []),
            "rights": rec.get("rights") or [],
            "iiif_manifest_url": IIIF_MANIFEST_TMPL.format(vlid=rec["vlid"]),
            "match_reason": match_reason,
            "candidates": cands,
        })

    # Prioritize multi-page 19c works (Schubert Lieder/SQ, Wolf Lieder, Brahms)
    matched_works.sort(
        key=lambda w: (
            0 if any(c["source"] in ("openscore_lieder", "openscore_sq") for c in w["candidates"]) else 1,
            -int(w["page_hint"]),
            w["vlid"],
        )
    )
    selected_works = matched_works[:max_works]

    summary: Dict[str, Any] = {
        "out_dir": str(out_dir),
        "dry_run": dry_run,
        "oai_records_scanned": len(oai_records),
        "digital_index_counts": {k: len(v) for k, v in digital_idx.items()},
        "blocked_count": len(blocked_works),
        "matched_works_count": len(selected_works),
        "total_canvases_downloaded": 0,
        "total_canvases_failed": 0,
        "jobs_count": 0,
        "works": [],
    }

    if dry_run:
        summary["works"] = [
            {
                "vlid": w["vlid"],
                "composer": w["composer"],
                "work_slug": w["work_slug"],
                "title": w["titles"][0] if w["titles"] else "",
                "page_hint": w["page_hint"],
                "match_reason": w["match_reason"],
                "n_candidates": len(w["candidates"]),
                "candidate_sources": sorted(set(c["source"] for c in w["candidates"])),
            }
            for w in selected_works
        ]
        return summary

    canvases_root = out_dir / "canvases"
    scores_root = out_dir / "scores"
    manifests_root = out_dir / "manifests"
    manifests_root.mkdir(parents=True, exist_ok=True)

    jobs: List[Dict[str, Any]] = []

    for w in selected_works:
        vlid = w["vlid"]
        work_slug = w["work_slug"]
        m_cache = manifests_root / f"{vlid}.json"
        if m_cache.is_file():
            manifest = json.loads(m_cache.read_text(encoding="utf-8"))
        else:
            m_bytes = _http_get(w["iiif_manifest_url"], timeout=30, retries=3)
            manifest = json.loads(m_bytes.decode("utf-8"))
            tmp_m = m_cache.with_suffix(".json.tmp")
            tmp_m.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_m, m_cache)

        canvases = extract_iiif_canvases(manifest, target_width=target_width)[:max_canvases_per_work]
        work_img_dir = canvases_root / work_slug
        work_score_dir = scores_root / work_slug
        work_score_dir.mkdir(parents=True, exist_ok=True)

        # Stage paired MusicXML/MXL files locally so D:\tmp\wien_gold_w2\ is self-contained
        staged_cands: List[Dict[str, Any]] = []
        for c_idx, c in enumerate(w["candidates"]):
            src_p = Path(c["path"])
            dst_name = f"{c_idx:02d}_{slugify(c['parent'], 32)}_{src_p.name}"
            dst_p = work_score_dir / dst_name
            if not dst_p.is_file():
                shutil.copy2(src_p, dst_p)
            staged_cands.append({
                "cand_id": f"{work_slug}_c{c_idx:02d}_{src_p.stem}",
                "part_id": None,
                "title": c["title"],
                "digital_path": str(dst_p),
                "orig_digital_path": str(src_p),
                "source": c["source"],
                "license": c["license"],
            })

        # Download IIIF canvases in parallel (polite thread pool)
        dl_ok: List[Tuple[Dict[str, Any], Path]] = []
        dl_fail = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            fut_map = {}
            for cv in canvases:
                dst_img = work_img_dir / f"c{cv['canvas_idx']:04d}.jpg"
                fut = ex.submit(_download_one_canvas, cv["image_url"], dst_img)
                fut_map[fut] = (cv, dst_img)
            for fut in concurrent.futures.as_completed(fut_map):
                cv, dst_img = fut_map[fut]
                try:
                    ok, _msg = fut.result()
                except Exception:
                    ok = False
                if ok:
                    dl_ok.append((cv, dst_img))
                else:
                    dl_fail += 1

        dl_ok.sort(key=lambda pair: pair[0]["canvas_idx"])
        summary["total_canvases_downloaded"] += len(dl_ok)
        summary["total_canvases_failed"] += dl_fail

        for cv, dst_img in dl_ok:
            jobs.append({
                "stem": f"{work_slug}_{dst_img.stem}",
                "image": str(dst_img),
                "candidates": staged_cands,
                "source_archive": "wienbibliothek_pdm",
                "era": "19c",
                "license": "PDM-1.0",
                "work_group": work_slug,
                "vlid": vlid,
                "composer": w["composer"],
                "work_title": w["titles"][0] if w["titles"] else work_slug,
                "match_reason": w["match_reason"],
                "canvas_idx": cv["canvas_idx"],
                "canvas_label": cv["label"],
                "iiif_manifest_url": w["iiif_manifest_url"],
            })

        summary["works"].append({
            "vlid": vlid,
            "composer": w["composer"],
            "work_slug": work_slug,
            "title": w["titles"][0] if w["titles"] else "",
            "match_reason": w["match_reason"],
            "canvases_in_manifest": len(canvases),
            "canvases_downloaded": len(dl_ok),
            "canvases_failed": dl_fail,
            "n_candidates": len(staged_cands),
            "candidate_sources": sorted(set(c["source"] for c in staged_cands)),
            "staged_scores": [c["digital_path"] for c in staged_cands],
        })

    # Write atomic jobs.jsonl & manifest_works.json
    jobs_path = out_dir / "jobs.jsonl"
    tmp_jobs = jobs_path.with_suffix(".jsonl.tmp")
    with tmp_jobs.open("w", encoding="utf-8") as fh:
        for j in jobs:
            fh.write(json.dumps(j, ensure_ascii=False) + "\n")
    tmp_jobs.replace(jobs_path)

    summary["jobs_count"] = len(jobs)
    summary["jobs_jsonl"] = str(jobs_path)

    works_path = out_dir / "manifest_works.json"
    tmp_works = works_path.with_suffix(".json.tmp")
    tmp_works.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_works.replace(works_path)

    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Harvest Wienbibliothek 19c Schubert / Hugo Wolf / Brahms PDM 1.0 autographs paired with local MusicXMLs."
    )
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--composers", type=str, default="schubert,wolf,brahms")
    ap.add_argument("--target-width", type=int, default=1800, help="Target IIIF canvas width in px (1600-2000)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel IIIF canvas download workers")
    ap.add_argument("--max-works", type=int, default=100)
    ap.add_argument("--max-canvases-per-work", type=int, default=80)
    ap.add_argument("--refresh-oai", action="store_true", help="Re-fetch OAI-PMH Musik catalog instead of using cache")
    ap.add_argument("--dry-run", action="store_true", help="Match and inventory without downloading IIIF canvases")
    args = ap.parse_args(argv)

    composers = {c.strip().lower() for c in args.composers.split(",") if c.strip()}
    summary = run_harvest(
        out_dir=args.out_dir,
        composers=composers,
        target_width=args.target_width,
        workers=args.workers,
        max_works=args.max_works,
        max_canvases_per_work=args.max_canvases_per_work,
        refresh_oai=args.refresh_oai,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

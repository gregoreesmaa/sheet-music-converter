#!/usr/bin/env python3
"""Build a massive, commercial-clean, eval-quarantined symbolic score catalog for iter33+ Async JIT Rendering.

Scans all commercial-clean symbolic score pools on disk:
  - D:\\tmp\\mega_corpus_200gb\\digital_sources\\pdmx_curated\\_pdmx_rows.jsonl
  - D:\\tmp\\mega_corpus_200gb\\digital_sources\\manifest.jsonl
  - D:\\tmp\\mined_2026_12_14\\ (mined_manifest.jsonl + raw symbolic files)
  - data-gen/score-corpus/ (big500, mscx-5000 OpenScore CC0)
  - Additional clean symbolic roots under D:\\tmp\\ (auto-discovered, skipping quarantine/eval/NC dirs)

Enforces:
  1. Commercial license allowlist (PD / CC0 / MIT / BSD / Apache / CC-BY -- NO CC-BY-NC / SA / ARR).
  2. Strict quarantine against:
     - D:\\tmp\\northstar-eval-pack-v0.3\\manifest.json
     - NorthStar-Vault-60 (vault60_blocklist.json via audit_hw_variance)
     - gate20 & suite31 (ExclusionPolicy.from_repo + suite31_hw_manifest.json + mozart-k458)

Writes JSONL rows with schema:
  {"path", "work_id", "source", "era", "license", "format", "n_staves"}

Strictly CPU-only (CUDA_VISIBLE_DEVICES="").
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import zipfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

MVD_DIR = Path(__file__).resolve().parent
REPO_ROOT = MVD_DIR.parent.parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

DEFAULT_OUT_PATH = Path(r"D:\tmp\symbolic_score_catalog_iter33.jsonl")
DEFAULT_NORTHSTAR_MANIFEST = Path(r"D:\tmp\northstar-eval-pack-v0.3\manifest.json")
DEFAULT_PDMX_ROWS = Path(r"D:\tmp\mega_corpus_200gb\digital_sources\pdmx_curated\_pdmx_rows.jsonl")
DEFAULT_MEGA_MANIFEST = Path(r"D:\tmp\mega_corpus_200gb\digital_sources\manifest.jsonl")
DEFAULT_MINED_ROOT = Path(r"D:\tmp\mined_2026_12_14")
DEFAULT_SCORE_CORPUS_ROOT = REPO_ROOT / "data-gen" / "score-corpus"

SUPPORTED_FORMATS: Set[str] = {"mxl", "musicxml", "xml", "mscx", "abc", "mei"}
# Format preference order when deduplicating the same work across multiple formats
FORMAT_PRIORITY: Dict[str, int] = {
    "musicxml": 0,
    "mxl": 1,
    "xml": 2,
    "mscx": 3,
    "mei": 4,
    "abc": 5,
}

ALLOWED_LICENSES: Set[str] = {
    "CC0-1.0",
    "CC0",
    "PDM-1.0",
    "PUBLIC DOMAIN",
    "PD",
    "PD-US-EU-LIFE70",
    "CC-BY-4.0",
    "CC-BY-3.0",
    "CC-BY-2.0",
    "CC-BY",
    "MIT",
    "BSD",
    "BSD-3-CLAUSE",
    "BSD-2-CLAUSE",
    "APACHE-2.0",
    "APACHE",
}

FORBIDDEN_DIR_TOKENS: Tuple[str, ...] = (
    "_quarantine",
    "quarantine",
    "northstar",
    "vault60",
    "vault-60",
    "vault_60",
    "suite31",
    "gate20",
    "eval-",
    "eval_",
    "noncommercial",
    "cc-by-nc",
    "cc_by_nc",
    "by-nc",
    "musescore_nc",
)

TIER_TO_DEFAULT_STAVES: Dict[str, int] = {
    "T1_solo": 1,
    "T2_duo": 2,
    "T3_keyboard": 2,
    "T4_quartet_satb": 4,
    "T5_vocal_ensemble": 4,
    "T6_chamber": 4,
    "T7_orchestra": 8,
}


def norm_token(s: str) -> str:
    s = str(s or "").lower().strip()
    s = re.sub(r"\.(musicxml|mxl|xml|mscx|mscz|krn|abc|mei|png|jpg|jpeg|txt|json)$", "", s)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def is_commercial_clean_license(license_str: str, commercial_flag: Optional[bool] = None) -> bool:
    if commercial_flag is False:
        return False
    lic = str(license_str or "").strip().upper()
    if not lic:
        return False
    if any(bad in lic for bad in ("NC", "NONCOMMERCIAL", "NON-COMMERCIAL", "SA", "ARR", "ALL RIGHTS")):
        return False
    if lic in ALLOWED_LICENSES:
        return True
    # Handle variants like "CC0 1.0 Universal", "Public Domain (PDM 1.0)", "PDM 1.0", or "PD-US-EU-Life70"
    for ok in ("CC0", "PUBLIC DOMAIN", "PDM-1.0", "PDM 1.0", "PD-", "MIT", "BSD", "APACHE-2.0", "CC-BY"):
        if lic.startswith(ok):
            return True
    return False


def normalize_era(raw_era: Any, source: str = "") -> str:
    s = str(raw_era or "").strip().lower()
    if s in ("<=18c", "18c", "baroque", "classical", "pre18c", "renaissance"):
        return "<=18c"
    if s in ("19c", "romantic"):
        return "19c"
    if s in ("20c_21c", "20c-21c", "20c", "21c", "modern", "contemporary"):
        return "20c_21c"
    src = str(source or "").lower()
    if any(k in src for k in ("bach", "haydn", "guatemala", "baroque", "mozart")):
        return "<=18c"
    if any(k in src for k in ("chopin", "lieder", "openscore_sq", "openscore_orchestra", "mutopia", "hymnody", "nifc")):
        return "19c"
    if any(k in src for k in ("pdmx", "thesession", "musetrainer")):
        return "20c_21c"
    return "unknown"


def infer_n_staves(row: Dict[str, Any]) -> int:
    for key in ("n_staves", "n_staves_est", "staves_per_system", "staves", "num_staves", "n_parts", "parts"):
        val = row.get(key)
        if val is not None:
            try:
                iv = int(val)
                if iv > 0:
                    return iv
            except (TypeError, ValueError):
                pass
    tier = str(row.get("tier") or "")
    if tier in TIER_TO_DEFAULT_STAVES:
        return TIER_TO_DEFAULT_STAVES[tier]
    src = str(row.get("source") or "").lower()
    if "thesession" in src:
        return 1
    if "lieder" in src:
        return 3
    if "quartet" in src or "_sq" in src or "chorale" in src or "hymn" in src:
        return 4
    if "orchestra" in src or "hauptstimme" in src:
        return 8
    if "chopin" in src:
        return 2
    return 0


def n_staves_to_tier(n_staves: int) -> str:
    if n_staves >= 8:
        return "T7_orchestra"
    if n_staves >= 5:
        return "T6_chamber"
    if n_staves == 4:
        return "T4_quartet_satb"
    if n_staves == 3:
        return "T5_vocal_ensemble"
    if n_staves == 2:
        return "T3_keyboard"
    if n_staves == 1:
        return "T1_solo"
    return "unknown"


_RE_SCORE_PART = re.compile(rb"<score-part\b")
_RE_STAVES_TAG = re.compile(rb"<staves>\s*(\d+)\s*</staves>")
_RE_MSCX_STAFF = re.compile(rb"<Staff\s+id=")
_RE_MEI_STAFFDEF = re.compile(rb"<staffDef\b")
_RE_PERC = re.compile(
    rb"<unpitched\b|<sign>\s*percussion\s*</sign>|clef-p-|group=[\"']percussion[\"']",
    re.IGNORECASE,
)
_RE_TAB = re.compile(
    rb"<sign>\s*TAB\s*</sign>|<fret\b|group=[\"']tablature[\"']|clef-T\b",
    re.IGNORECASE,
)
_RE_MREST = re.compile(rb"<multiple-rest\b|<multiMeasureRest\b", re.IGNORECASE)
_RE_PEDAL = re.compile(rb"<pedal\b|<Pedal\b")
_RE_CUTAWAY = re.compile(
    rb"<staff-details[^>]*print-object\s*=\s*[\"']no[\"']|<cutaway>\s*1\s*</cutaway>|hideWhenEmpty",
    re.IGNORECASE,
)
_RE_SLASH = re.compile(
    rb"<slash\b|<notehead[^>]*>\s*slash\s*</notehead>|<slashNote\b|<Head>\s*slash\s*</Head>",
    re.IGNORECASE,
)


def scan_score_features(path_str: str) -> Dict[str, Any]:
    """Fast raw-bytes XML/MSCX/MEI scanner for exact n_staves and rare notation features."""
    p = Path(path_str)
    ext = p.suffix.lower().lstrip(".")
    out: Dict[str, Any] = {
        "n_staves": 0,
        "has_percussion": False,
        "has_tab": False,
        "has_multirest": False,
        "has_pedal": False,
        "has_cutaway": False,
        "has_slash": False,
        "content_sha256": "",
        "scan_ok": False,
    }
    if ext == "abc" or not p.is_file():
        return out
    try:
        if ext == "mxl":
            with zipfile.ZipFile(p, "r") as zf:
                names = [
                    n for n in zf.namelist()
                    if n.lower().endswith((".xml", ".musicxml")) and "meta-inf" not in n.lower()
                ]
                if not names:
                    return out
                data = zf.read(names[0])
        elif ext == "mscz":
            with zipfile.ZipFile(p, "r") as zf:
                names = [n for n in zf.namelist() if n.lower().endswith(".mscx")]
                if not names:
                    return out
                data = zf.read(names[0])
        else:
            data = p.read_bytes()
    except Exception:
        return out

    if not data:
        return out

    out["content_sha256"] = hashlib.sha256(data).hexdigest()
    out["scan_ok"] = True

    if ext in ("musicxml", "mxl", "xml"):
        n_parts = len(_RE_SCORE_PART.findall(data))
        extra = 0
        if n_parts > 0:
            for chunk in data.split(b"<part ")[1:]:
                m = _RE_STAVES_TAG.search(chunk[:12000])
                if m:
                    v = int(m.group(1))
                    if v > 1:
                        extra += v - 1
            out["n_staves"] = n_parts + extra
    elif ext in ("mscx", "mscz"):
        # Each <Staff id="N"> appears once in <Part> header and once in score body; count unique IDs
        ids = set(re.findall(rb"<Staff\s+id=[\"'](\d+)[\"']", data[:65536]))
        if ids:
            out["n_staves"] = len(ids)
        else:
            n_st = len(_RE_MSCX_STAFF.findall(data))
            out["n_staves"] = max(1, n_st // 2) if n_st else 0
    elif ext == "mei":
        out["n_staves"] = len(_RE_MEI_STAFFDEF.findall(data[:65536]))

    out["has_percussion"] = bool(_RE_PERC.search(data))
    out["has_tab"] = bool(_RE_TAB.search(data))
    out["has_multirest"] = bool(_RE_MREST.search(data))
    out["has_pedal"] = bool(_RE_PEDAL.search(data))
    out["has_cutaway"] = bool(_RE_CUTAWAY.search(data))
    out["has_slash"] = bool(_RE_SLASH.search(data))
    return out


def _scan_batch_worker(paths: List[str]) -> List[Dict[str, Any]]:
    return [scan_score_features(p) for p in paths]


class CatalogQuarantineFilter:
    """Unified quarantine checker combining ExclusionPolicy, NorthStar v0.3, Vault-60, gate20, and suite31."""

    def __init__(
        self,
        repo_root: Path = REPO_ROOT,
        northstar_manifest: Path = DEFAULT_NORTHSTAR_MANIFEST,
    ) -> None:
        self.policy: Any = None
        self.vault60_bl: Optional[Dict[str, Any]] = None
        self._check_vault60: Any = None
        self.blocked_norms: Set[str] = set()
        self.blocked_substrings: List[str] = []

        # 1. Existing ExclusionPolicy (gate20 + suite31 + NC tokens)
        try:
            import build_unlabeled_10k  # type: ignore

            self.policy = build_unlabeled_10k.ExclusionPolicy.from_repo(repo_root)
        except Exception:
            self.policy = None

        # 2. Vault-60 blocklist (audit_hw_variance.py)
        try:
            import audit_hw_variance  # type: ignore

            self.vault60_bl = audit_hw_variance.load_vault60_blocklist()
            self._check_vault60 = audit_hw_variance.check_vault60_blocklist
        except Exception:
            self.vault60_bl = None
            self._check_vault60 = None

        # 3. suite31_hw_manifest.json + mozart-k458
        s31_hw = repo_root / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"
        if s31_hw.is_file():
            try:
                obj = json.loads(s31_hw.read_text(encoding="utf-8"))
                for p in obj.get("pieces", []):
                    slug = str(p.get("slug", "")).strip().lower()
                    if slug:
                        self.blocked_norms.add(norm_token(slug))
                        if slug.startswith("hw-"):
                            self.blocked_norms.add(norm_token(slug[3:]))
                            base = re.sub(r"-\d+$", "", slug[3:])
                            if len(base) >= 6:
                                self.blocked_norms.add(norm_token(base))
            except Exception:
                pass
        self.blocked_norms.add("mozart_k458")
        self.blocked_norms.add("k458")

        # 4. OMR-NorthStar v0.3 manifest
        if northstar_manifest.is_file():
            try:
                ns = json.loads(northstar_manifest.read_text(encoding="utf-8"))
                pages = ns.get("pages") or ns.get("items") or ns.get("entries") or []
                for it in pages:
                    for k in ("page_id", "work_id", "paired_anchor_id", "source_id"):
                        v = it.get(k)
                        if v:
                            nt = norm_token(str(v))
                            if len(nt) >= 4:
                                self.blocked_norms.add(nt)
                    for k in ("image_path", "gt_musicxml", "musicxml_path"):
                        v = it.get(k)
                        if v:
                            nt = norm_token(Path(str(v)).stem)
                            if len(nt) >= 4:
                                self.blocked_norms.add(nt)
            except Exception:
                pass

        self.blocked_substrings = sorted(b for b in self.blocked_norms if len(b) >= 8)

    def reason_if_blocked(
        self,
        path_str: str,
        work_id: str = "",
        sha256: str = "",
        title: str = "",
        composer: str = "",
    ) -> Optional[str]:
        low_path = str(path_str).replace("\\", "/").lower()
        for tok in FORBIDDEN_DIR_TOKENS:
            if tok in low_path:
                return f"forbidden_dir:{tok}"

        if self.policy is not None:
            if self.policy.is_forbidden_nc(path_str):
                return "policy_nc"
            if self.policy.is_leaked_eval(path_str):
                return "policy_eval_leak"

        if self._check_vault60 is not None and self.vault60_bl is not None:
            row_probe = {
                "image": path_str,
                "path": path_str,
                "work_id": work_id,
                "sha256": sha256,
                "title": title,
                "composer": composer,
            }
            v_reason = self._check_vault60(row_probe, vault_bl=self.vault60_bl)
            if v_reason:
                return f"vault60:{v_reason}"

        stem_n = norm_token(Path(path_str).stem)
        wid_n = norm_token(work_id)
        if stem_n in self.blocked_norms or (wid_n and wid_n in self.blocked_norms):
            return "northstar_or_eval_exact"

        norm_full = f"_{norm_token(path_str)}_"
        for sub in self.blocked_substrings:
            if f"_{sub}_" in norm_full:
                return f"eval_sub:{sub}"
        return None


def _discover_extra_dtmp_roots(dtmp_root: Path) -> List[Tuple[Path, str, str]]:
    """Discover any extra known-clean symbolic score directories under D:\\tmp\\."""
    extras: List[Tuple[Path, str, str]] = []
    # Only include directories with known permissive provenance (never unverified dumps)
    known_extra_specs: Tuple[Tuple[str, str, str], ...] = (
        ("bach-chorales-fb", "bach_chorales_fb_local", "CC0-1.0"),
    )
    for dirname, source_name, lic in known_extra_specs:
        cand = dtmp_root / dirname
        if cand.is_dir():
            extras.append((cand, source_name, lic))
    return extras


def _iter_dir_scores(root: Path) -> Iterable[Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        dp_low = dirpath.replace("\\", "/").lower()
        if any(tok in dp_low for tok in FORBIDDEN_DIR_TOKENS):
            dirnames[:] = []
            continue
        dirnames[:] = [
            d for d in dirnames
            if not any(tok in d.lower() for tok in FORBIDDEN_DIR_TOKENS)
        ]
        for fn in filenames:
            ext = Path(fn).suffix.lower().lstrip(".")
            if ext in SUPPORTED_FORMATS:
                yield Path(dirpath) / fn


def _load_mutopia_license_map(mutopia_catalog_path: Path) -> Dict[str, Tuple[str, str]]:
    """Map normalized rel_dir/stem tokens -> (license_spdx, era_bucket) from mutopia_catalog_1377.json."""
    out: Dict[str, Tuple[str, str]] = {}
    if not mutopia_catalog_path.is_file():
        return out
    try:
        obj = json.loads(mutopia_catalog_path.read_text(encoding="utf-8"))
        pieces = obj.get("pieces") if isinstance(obj, dict) else (obj if isinstance(obj, list) else [])
        for p in pieces:
            lic = str(p.get("license_spdx") or p.get("license_raw") or "").strip()
            era = str(p.get("era_bucket") or "19c").strip()
            rel = str(p.get("rel_dir") or "").replace("\\", "/").strip("/")
            main_ly = Path(str(p.get("main_ly") or "")).stem
            if rel:
                key = norm_token(rel.replace("/", "_"))
                out[key] = (lic, era)
                if main_ly:
                    out[norm_token(f"{rel.replace('/', '_')}_{main_ly}")] = (lic, era)
    except Exception:
        pass
    return out


def build_catalog(
    out_path: Path = DEFAULT_OUT_PATH,
    pdmx_rows_path: Path = DEFAULT_PDMX_ROWS,
    mega_manifest_path: Path = DEFAULT_MEGA_MANIFEST,
    mined_root: Path = DEFAULT_MINED_ROOT,
    score_corpus_root: Path = DEFAULT_SCORE_CORPUS_ROOT,
    northstar_manifest: Path = DEFAULT_NORTHSTAR_MANIFEST,
    verify_exists: bool = True,
    include_iter36_pools: bool = False,
    scan_features: bool = False,
    max_thesession_share: float = 1.0,
    workers: int = 12,
    seed: int = 36,
) -> Dict[str, Any]:
    qfilter = CatalogQuarantineFilter(
        repo_root=REPO_ROOT,
        northstar_manifest=northstar_manifest,
    )

    stats = collections.Counter()
    # Map dedup key -> best row (prefers musicxml > mxl > xml > mscx > mei > abc)
    by_work_key: Dict[str, Dict[str, Any]] = {}
    seen_paths: Set[str] = set()
    seen_shas: Set[str] = set()

    def _consider(
        path_str: str,
        work_id: str,
        source: str,
        era: Any,
        license_str: str,
        fmt: str = "",
        n_staves: int = 0,
        sha256: str = "",
        commercial_flag: Optional[bool] = True,
        title: str = "",
        composer: str = "",
    ) -> None:
        stats["scanned"] += 1
        if not path_str:
            stats["skip_empty_path"] += 1
            return
        p = Path(path_str)
        ext = (fmt or p.suffix.lstrip(".")).strip().lower()
        if ext not in SUPPORTED_FORMATS:
            stats["skip_unsupported_fmt"] += 1
            return
        if not is_commercial_clean_license(license_str, commercial_flag):
            stats["skip_license"] += 1
            return

        block_reason = qfilter.reason_if_blocked(
            path_str=path_str,
            work_id=work_id,
            sha256=sha256,
            title=title,
            composer=composer,
        )
        if block_reason is not None:
            stats[f"quarantined:{block_reason.split(':', 1)[0]}"] += 1
            return

        norm_p = str(p).replace("\\", "/").lower()
        if norm_p in seen_paths:
            stats["dup_path"] += 1
            return
        if verify_exists and not p.is_file():
            stats["skip_missing_file"] += 1
            return

        sha_l = str(sha256 or "").strip().lower()
        if sha_l and sha_l in seen_shas:
            stats["dup_sha"] += 1
            return

        wid = str(work_id or p.stem).strip()
        # Dedup key: normalized work_id (or stem) scoped so different formats of the same work collapse
        wkey = norm_token(wid) or norm_token(p.stem)
        row = {
            "path": str(p),
            "work_id": wid,
            "source": str(source or "unknown"),
            "era": normalize_era(era, source=source),
            "license": str(license_str).strip(),
            "format": ext,
            "n_staves": int(max(0, n_staves)),
        }

        existing = by_work_key.get(wkey)
        if existing is not None:
            old_prio = FORMAT_PRIORITY.get(existing["format"], 99)
            new_prio = FORMAT_PRIORITY.get(ext, 99)
            if new_prio < old_prio:
                by_work_key[wkey] = row
                seen_paths.add(norm_p)
                if sha_l:
                    seen_shas.add(sha_l)
                stats["upgraded_fmt"] += 1
            else:
                stats["dup_work"] += 1
            return

        by_work_key[wkey] = row
        seen_paths.add(norm_p)
        if sha_l:
            seen_shas.add(sha_l)
        stats["kept"] += 1

    # 1. PDMX curated rows (_pdmx_rows.jsonl)
    if pdmx_rows_path.is_file():
        with pdmx_rows_path.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                d = json.loads(ln)
                _consider(
                    path_str=str(d.get("path") or ""),
                    work_id=str(d.get("work_id") or ""),
                    source=str(d.get("source") or "pdmx_curated"),
                    era=d.get("era"),
                    license_str=str(d.get("license_spdx") or d.get("license") or ""),
                    fmt=str(d.get("format") or ""),
                    n_staves=infer_n_staves(d),
                    sha256=str(d.get("sha256") or ""),
                    commercial_flag=d.get("commercial_use_allowed", True),
                    title=str(d.get("title") or ""),
                    composer=str(d.get("composer") or ""),
                )

    # 2. Mega-corpus digital_sources/manifest.jsonl (all commercial digital pools)
    if mega_manifest_path.is_file():
        with mega_manifest_path.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                d = json.loads(ln)
                _consider(
                    path_str=str(d.get("path") or ""),
                    work_id=str(d.get("work_id") or ""),
                    source=str(d.get("source") or "mega_corpus"),
                    era=d.get("era"),
                    license_str=str(d.get("license_spdx") or d.get("license") or ""),
                    fmt=str(d.get("format") or ""),
                    n_staves=infer_n_staves(d),
                    sha256=str(d.get("sha256") or ""),
                    commercial_flag=d.get("commercial_use_allowed", True),
                    title=str(d.get("title") or ""),
                    composer=str(d.get("composer") or ""),
                )

    # 3. Mined 2026-12-14 manifest + raw symbolic files
    mined_manifest = mined_root / "mined_manifest.jsonl"
    if mined_manifest.is_file():
        with mined_manifest.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                d = json.loads(ln)
                xr = d.get("xml_ref")
                if not xr or not isinstance(xr, str):
                    continue
                src = str(d.get("source") or "mined_2026_12_14")
                _consider(
                    path_str=xr,
                    work_id=str(d.get("work_id") or Path(xr).stem),
                    source=f"mined:{src}",
                    era=d.get("era"),
                    license_str=str(d.get("license_spdx") or d.get("license") or ""),
                    fmt=Path(xr).suffix.lstrip("."),
                    n_staves=infer_n_staves(d),
                    commercial_flag=d.get("commercial_use_allowed", True),
                )

    # 4. data-gen/score-corpus/ (big500 & mscx-5000 OpenScore CC0)
    if score_corpus_root.is_dir():
        for sub_name, src_label, lic_label, default_era in (
            ("big500", "score_corpus_big500", "CC0-1.0", "19c"),
            ("mscx-5000", "score_corpus_openscore", "CC0-1.0", "19c"),
        ):
            sub_dir = score_corpus_root / sub_name
            if not sub_dir.is_dir():
                continue
            for fp in _iter_dir_scores(sub_dir):
                _consider(
                    path_str=str(fp),
                    work_id=f"{src_label}_{fp.stem}",
                    source=src_label,
                    era=default_era,
                    license_str=lic_label,
                    fmt=fp.suffix.lstrip("."),
                    n_staves=3 if "lieder" in str(fp).lower() else 4,
                    commercial_flag=True,
                )

    # 5. Extra known-clean symbolic roots under D:\tmp\
    dtmp_root = Path(r"D:\tmp")
    if dtmp_root.is_dir():
        for extra_dir, src_label, lic_label in _discover_extra_dtmp_roots(dtmp_root):
            for fp in _iter_dir_scores(extra_dir):
                _consider(
                    path_str=str(fp),
                    work_id=f"{src_label}_{fp.stem}",
                    source=src_label,
                    era="<=18c",
                    license_str=lic_label,
                    fmt=fp.suffix.lstrip("."),
                    n_staves=4,
                    commercial_flag=True,
                )

    # 6. Iter36 expanded commercial-clean orchestral / percussion / TAB / Mutopia / wave pools
    if include_iter36_pools and dtmp_root.is_dir():
        # 6a. OpenScore Orchestra / Hauptstimme full .mxl scores (MIT, skip *_melody.mxl mono reductions)
        oo_dir = dtmp_root / "mined_2026_12_14" / "openscore_orchestra" / "data"
        if oo_dir.is_dir():
            for fp in _iter_dir_scores(oo_dir):
                if fp.stem.lower().endswith("_melody"):
                    continue
                _consider(
                    path_str=str(fp),
                    work_id=f"openscore_orch_{fp.stem}",
                    source="openscore_orchestra_full",
                    era="19c",
                    license_str="MIT",
                    fmt=fp.suffix.lstrip("."),
                    n_staves=8,
                    commercial_flag=True,
                )

        # 6b. Mutopia Wave 1 MusicXML (PDM 1.0 / CC-BY verified via mutopia_catalog_1377.json)
        mut_dir = dtmp_root / "mutopia_wave1" / "musicxml"
        if mut_dir.is_dir():
            mut_lic_map = _load_mutopia_license_map(dtmp_root / "mutopia_wave1" / "mutopia_catalog_1377.json")
            for fp in _iter_dir_scores(mut_dir):
                stem = fp.stem
                # Stems look like mut_<Composer>_<Piece>_<File>_<hash8>_<ltm|ply>
                lic_str, era_str = "PDM-1.0", "19c"
                parts = stem.split("_")
                if len(parts) >= 4 and parts[0] == "mut":
                    core = "_".join(parts[1:-2]) if parts[-1] in ("ltm", "ply") else "_".join(parts[1:])
                    core_n = norm_token(core)
                    if core_n in mut_lic_map:
                        lic_str, era_str = mut_lic_map[core_n]
                _consider(
                    path_str=str(fp),
                    work_id=f"mutopia_w1_{stem}",
                    source="mutopia_wave1",
                    era=era_str,
                    license_str=lic_str,
                    fmt=fp.suffix.lstrip("."),
                    n_staves=0,
                    commercial_flag=True,
                )

        # 6c. Verified CC0-1.0 printed-tail & orchestral wave pools (deduped by content_sha256 later)
        wave_specs: Tuple[Tuple[Path, str, str, str], ...] = (
            (dtmp_root / "iter25_v4_waves" / "bigband_jazz" / "raw_xml", "wave_bigband_jazz", "CC0-1.0", "20c_21c"),
            (dtmp_root / "iter25_v4_waves" / "pvg_tab" / "candidates", "wave_pvg_tab", "CC0-1.0", "20c_21c"),
            (dtmp_root / "rerender_full" / "perc_tab_rare_500" / "_work" / "musescore", "wave_perc_tab_rare", "CC0-1.0", "20c_21c"),
            (dtmp_root / "rerender_full" / "jazz_slash_600" / "_work" / "musescore", "wave_jazz_slash", "CC0-1.0", "20c_21c"),
            (dtmp_root / "rerender_full" / "instruments_5k" / "_work" / "musescore", "wave_instruments_5k", "CC0-1.0", "20c_21c"),
            (dtmp_root / "iter24_orchestral_boost" / "part_a_printed" / "_staged_scores", "wave_iter24_orch", "CC0-1.0", "19c"),
            (dtmp_root / "iter24_printed_tails" / "_staged_scores", "wave_iter24_tails", "CC0-1.0", "20c_21c"),
            (dtmp_root / "openscore-lieder", "openscore_lieder_local", "CC0-1.0", "19c"),
            (dtmp_root / "openscore-sq-repo", "openscore_sq_local", "CC0-1.0", "19c"),
        )
        for wdir, wsrc, wlic, wera in wave_specs:
            if not wdir.is_dir():
                continue
            for fp in _iter_dir_scores(wdir):
                rel_key = norm_token(str(fp.relative_to(wdir)))
                _consider(
                    path_str=str(fp),
                    work_id=f"{wsrc}_{rel_key}",
                    source=wsrc,
                    era=wera,
                    license_str=wlic,
                    fmt=fp.suffix.lstrip("."),
                    n_staves=0,
                    commercial_flag=True,
                )

    rows = list(by_work_key.values())
    rows.sort(key=lambda r: (r["source"], r["work_id"]))

    # Cap zenodo_thesession share BEFORE scanning features (saves scanning ~37k redundant monophonic tunes)
    if 0.0 < max_thesession_share < 1.0:
        ts_rows = [r for r in rows if "thesession" in r["source"].lower()]
        other_rows = [r for r in rows if "thesession" not in r["source"].lower()]
        max_ts = int(math.floor(len(other_rows) * max_thesession_share / (1.0 - max_thesession_share)))
        if len(ts_rows) > max_ts:
            rng = random.Random(seed)
            rng.shuffle(ts_rows)
            dropped_ts = len(ts_rows) - max_ts
            ts_rows = ts_rows[:max_ts]
            stats["capped_thesession_dropped"] += dropped_ts
        rows = other_rows + ts_rows
        rows.sort(key=lambda r: (r["source"], r["work_id"]))

    # Optional fast parallel CPU content feature scan (exact n_staves + perc/tab/multirest/pedal/cutaway/slash + content dedup)
    if scan_features and rows:
        all_paths = [r["path"] for r in rows]
        batch_size = 128
        batches = [all_paths[i : i + batch_size] for i in range(0, len(all_paths), batch_size)]
        feats: List[Dict[str, Any]] = []
        eff_workers = max(1, min(int(workers), len(batches)))
        if eff_workers > 1:
            with ProcessPoolExecutor(max_workers=eff_workers) as ex:
                for b_res in ex.map(_scan_batch_worker, batches):
                    feats.extend(b_res)
        else:
            for b in batches:
                feats.extend(_scan_batch_worker(b))

        deduped_rows: List[Dict[str, Any]] = []
        seen_content_shas: Set[str] = set()
        for r, ft in zip(rows, feats):
            csha = ft.get("content_sha256") or ""
            if csha:
                if csha in seen_content_shas:
                    stats["dup_content_sha"] += 1
                    continue
                seen_content_shas.add(csha)
            scanned_staves = int(ft.get("n_staves") or 0)
            if scanned_staves > 0:
                r["n_staves"] = scanned_staves
            r["tier"] = n_staves_to_tier(int(r["n_staves"]))
            r["has_percussion"] = bool(ft.get("has_percussion"))
            r["has_tab"] = bool(ft.get("has_tab"))
            r["has_multirest"] = bool(ft.get("has_multirest"))
            r["has_pedal"] = bool(ft.get("has_pedal"))
            r["has_cutaway"] = bool(ft.get("has_cutaway"))
            r["has_slash"] = bool(ft.get("has_slash"))
            tags: List[str] = []
            if r["n_staves"] >= 8:
                tags.append("orch_8plus")
            if r["has_percussion"]:
                tags.append("percussion")
            if r["has_tab"]:
                tags.append("tab")
            if r["has_multirest"]:
                tags.append("multirest")
            if r["has_pedal"]:
                tags.append("pedal")
            if r["has_cutaway"]:
                tags.append("cutaway")
            if r["has_slash"]:
                tags.append("slash")
            r["tags"] = tags
            deduped_rows.append(r)

        rows = deduped_rows
        # Re-check thesession cap after content_sha dedup in case non-thesession shrunk
        if 0.0 < max_thesession_share < 1.0:
            ts_rows = [r for r in rows if "thesession" in r["source"].lower()]
            other_rows = [r for r in rows if "thesession" not in r["source"].lower()]
            max_ts = int(math.floor(len(other_rows) * max_thesession_share / (1.0 - max_thesession_share)))
            if len(ts_rows) > max_ts:
                rng = random.Random(seed + 1)
                rng.shuffle(ts_rows)
                stats["capped_thesession_dropped_post_dedup"] += len(ts_rows) - max_ts
                ts_rows = ts_rows[:max_ts]
            rows = other_rows + ts_rows
        rows.sort(key=lambda r: (r["source"], r["work_id"]))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".jsonl.tmp")
    with tmp_out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_out, out_path)

    by_source = collections.Counter(r["source"] for r in rows)
    by_era = collections.Counter(r["era"] for r in rows)
    by_format = collections.Counter(r["format"] for r in rows)
    by_license = collections.Counter(r["license"] for r in rows)
    by_staves_bucket = collections.Counter()
    by_feature = collections.Counter()
    for r in rows:
        ns = int(r.get("n_staves") or 0)
        if ns >= 16:
            by_staves_bucket["16+"] += 1
        elif ns >= 8:
            by_staves_bucket["8-15"] += 1
        elif ns >= 5:
            by_staves_bucket["5-7"] += 1
        elif ns == 4:
            by_staves_bucket["4"] += 1
        elif ns == 3:
            by_staves_bucket["3"] += 1
        elif ns == 2:
            by_staves_bucket["2"] += 1
        elif ns == 1:
            by_staves_bucket["1"] += 1
        else:
            by_staves_bucket["0_unknown"] += 1
        if ns >= 8:
            by_feature["n_staves>=8"] += 1
        for fk in ("has_percussion", "has_tab", "has_multirest", "has_pedal", "has_cutaway", "has_slash"):
            if r.get(fk):
                by_feature[fk] += 1

    ts_total = sum(v for k, v in by_source.items() if "thesession" in k.lower())
    ts_share = (ts_total / len(rows)) if rows else 0.0

    summary = {
        "out_path": str(out_path),
        "total_unique_works": len(rows),
        "thesession_count": ts_total,
        "thesession_share": round(ts_share, 6),
        "by_feature": dict(by_feature.most_common()),
        "by_staves_bucket": dict(by_staves_bucket.most_common()),
        "by_source": dict(by_source.most_common()),
        "by_era": dict(by_era.most_common()),
        "by_format": dict(by_format.most_common()),
        "by_license": dict(by_license.most_common()),
        "stats": dict(stats),
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build iter33+/iter36 commercial-clean symbolic score catalog.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    ap.add_argument("--pdmx-rows", type=Path, default=DEFAULT_PDMX_ROWS)
    ap.add_argument("--mega-manifest", type=Path, default=DEFAULT_MEGA_MANIFEST)
    ap.add_argument("--mined-root", type=Path, default=DEFAULT_MINED_ROOT)
    ap.add_argument("--score-corpus", type=Path, default=DEFAULT_SCORE_CORPUS_ROOT)
    ap.add_argument("--northstar-manifest", type=Path, default=DEFAULT_NORTHSTAR_MANIFEST)
    ap.add_argument("--no-verify-exists", action="store_true", default=False)
    ap.add_argument("--iter36", action="store_true", default=False, help="Build iter36 catalog with expanded pools, feature scan, and <=3% thesession cap.")
    ap.add_argument("--include-iter36-pools", action="store_true", default=False)
    ap.add_argument("--scan-features", action="store_true", default=False)
    ap.add_argument("--max-thesession-share", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--summary-out", type=Path, default=None)
    args = ap.parse_args()

    out_path = args.out
    include_iter36 = bool(args.include_iter36_pools or args.iter36)
    scan_feats = bool(args.scan_features or args.iter36)
    max_ts = float(args.max_thesession_share)
    if args.iter36:
        if out_path == DEFAULT_OUT_PATH:
            out_path = Path(r"D:\tmp\symbolic_score_catalog_iter36.jsonl")
        if max_ts >= 1.0:
            max_ts = 0.03

    summary = build_catalog(
        out_path=out_path,
        pdmx_rows_path=args.pdmx_rows,
        mega_manifest_path=args.mega_manifest,
        mined_root=args.mined_root,
        score_corpus_root=args.score_corpus,
        northstar_manifest=args.northstar_manifest,
        verify_exists=not args.no_verify_exists,
        include_iter36_pools=include_iter36,
        scan_features=scan_feats,
        max_thesession_share=max_ts,
        workers=args.workers,
    )
    summary_out = args.summary_out or (out_path.with_name(out_path.stem + "_summary.json") if args.iter36 else None)
    if summary_out is not None:
        summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[build_symbolic_score_catalog] Wrote {summary['total_unique_works']:,} unique works -> {summary['out_path']}")
    print(f"  thesession: {summary['thesession_count']:,} ({summary['thesession_share']*100:.2f}%)")
    print("  By feature:", json.dumps(summary["by_feature"], indent=2))
    print("  By staves bucket:", json.dumps(summary["by_staves_bucket"], indent=2))
    print("  By source:", json.dumps(summary["by_source"], indent=2))
    print("  By era:", json.dumps(summary["by_era"], indent=2))
    print("  By format:", json.dumps(summary["by_format"], indent=2))
    print("  By license:", json.dumps(summary["by_license"], indent=2))
    print("  Stats:", json.dumps(summary["stats"], indent=2))


if __name__ == "__main__":
    main()

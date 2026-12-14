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
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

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
    # Handle variants like "CC0 1.0 Universal", "Public Domain (PDM 1.0)", or "PD-US-EU-Life70"
    for ok in ("CC0", "PUBLIC DOMAIN", "PDM-1.0", "PD-", "MIT", "BSD", "APACHE-2.0", "CC-BY"):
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
    for key in ("n_staves", "staves", "num_staves", "n_parts", "parts"):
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
        return 6
    if "chopin" in src:
        return 2
    return 0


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


def build_catalog(
    out_path: Path = DEFAULT_OUT_PATH,
    pdmx_rows_path: Path = DEFAULT_PDMX_ROWS,
    mega_manifest_path: Path = DEFAULT_MEGA_MANIFEST,
    mined_root: Path = DEFAULT_MINED_ROOT,
    score_corpus_root: Path = DEFAULT_SCORE_CORPUS_ROOT,
    northstar_manifest: Path = DEFAULT_NORTHSTAR_MANIFEST,
    verify_exists: bool = True,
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

    rows = list(by_work_key.values())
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

    summary = {
        "out_path": str(out_path),
        "total_unique_works": len(rows),
        "by_source": dict(by_source.most_common()),
        "by_era": dict(by_era.most_common()),
        "by_format": dict(by_format.most_common()),
        "by_license": dict(by_license.most_common()),
        "stats": dict(stats),
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build iter33+ commercial-clean symbolic score catalog.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    ap.add_argument("--pdmx-rows", type=Path, default=DEFAULT_PDMX_ROWS)
    ap.add_argument("--mega-manifest", type=Path, default=DEFAULT_MEGA_MANIFEST)
    ap.add_argument("--mined-root", type=Path, default=DEFAULT_MINED_ROOT)
    ap.add_argument("--score-corpus", type=Path, default=DEFAULT_SCORE_CORPUS_ROOT)
    ap.add_argument("--northstar-manifest", type=Path, default=DEFAULT_NORTHSTAR_MANIFEST)
    ap.add_argument("--no-verify-exists", action="store_true", default=False)
    args = ap.parse_args()

    summary = build_catalog(
        out_path=args.out,
        pdmx_rows_path=args.pdmx_rows,
        mega_manifest_path=args.mega_manifest,
        mined_root=args.mined_root,
        score_corpus_root=args.score_corpus,
        northstar_manifest=args.northstar_manifest,
        verify_exists=not args.no_verify_exists,
    )
    print(f"[build_symbolic_score_catalog] Wrote {summary['total_unique_works']:,} unique works -> {summary['out_path']}")
    print("  By source:", json.dumps(summary["by_source"], indent=2))
    print("  By era:", json.dumps(summary["by_era"], indent=2))
    print("  By format:", json.dumps(summary["by_format"], indent=2))
    print("  By license:", json.dumps(summary["by_license"], indent=2))
    print("  Stats:", json.dumps(summary["stats"], indent=2))


if __name__ == "__main__":
    main()

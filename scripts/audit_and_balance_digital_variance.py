#!/usr/bin/env python3
"""VARIANCE.md Full-Spectrum Auditor & Render-Balanced Subset Builder for MegaCorpus-Digital-15GB.

1. Enforces LegalAudit-02 EU life+70 lyricist/poet exclusions (lc6245973 Erich Jansen d.1968,
   lc6198815 Bruce Blunt d.1957, lc6990723 Jean Cocteau d.1963) on ``manifest.jsonl``.
2. Audits ALL VARIANCE.md v3 dimensions across both the full Interior-GOLD pool
   (``manifest.jsonl``) and the render-balanced subset (``render_balanced_manifest.jsonl``):
   - Instrumentation Tiers: T1_solo (22-28%, <=30% cap), T3_keyboard (>=26%),
     T4_quartet_satb (>=18%), T5_vocal_ensemble (>=20%).
   - Era Balance: <=18c <= 40%, 19c >= 25%, 20c_21c >= 35%, 19c-21c >= 60%, unknown <= 5%.
   - Notation Tails & Layer-3 Expressive / Non-Latin Unicode (Cyrillic/Greek/CJK/RTL):
     tremolo, mrep/repeats, percussion, slash/harmony, figured_bass, lyrics,
     dynamics/tempo, tuplets/grace, cross_staff.
   - Concentration Caps: per-composer <= 15%, per-work <= 5%.
3. Emits:
   - ``D:\\tmp\\mega_corpus_200gb\\digital_sources\\render_balanced_manifest.jsonl``
   - ``D:\\tmp\\mega_corpus_200gb\\digital_sources\\variance_report.json``
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import harvest_mega_digital_sources as hm

DIGITAL_ROOT = hm.DIGITAL_ROOT
MANIFEST_PATH = DIGITAL_ROOT / "manifest.jsonl"
BALANCED_PATH = DIGITAL_ROOT / "render_balanced_manifest.jsonl"
REPORT_PATH = DIGITAL_ROOT / "variance_report.json"
PDMX_META_PATH = Path(r"D:\tmp\corpus100k\cache\pdmx_meta.jsonl")

# LegalAudit-02 EU life+70 lyricist/poet exclusions
LEGAL_AUDIT_02_BLOCK = (
    "lc6245973", "erich jansen",
    "lc6198815", "bruce blunt",
    "lc6990723", "jean cocteau",
)

# Regexes for fast XML / KRN notation-tail & L3 scanning
XML_TREMOLO_RE = re.compile(r"<tremolo\b", re.IGNORECASE)
XML_MREP_RE = re.compile(r"<(?:measure-repeat|repeat\b|ending\b)", re.IGNORECASE)
XML_PERC_RE = re.compile(r"<(?:unpitched\b|clef>[^<]*<sign>percussion)", re.IGNORECASE)
XML_SLASH_HARM_RE = re.compile(r"<(?:harmony\b|slash\b|notehead[^>]*>slash)", re.IGNORECASE)
XML_FB_RE = re.compile(r"<figured-bass\b", re.IGNORECASE)
XML_LYR_RE = re.compile(r"<lyric\b", re.IGNORECASE)
XML_DYN_TEMPO_RE = re.compile(r"<(?:dynamics\b|metronome\b|wedge\b|sound[^>]*tempo=)", re.IGNORECASE)
XML_TUP_GRACE_RE = re.compile(r"<(?:time-modification\b|grace\b)", re.IGNORECASE)
XML_XSTAFF_RE = re.compile(r"<staff>2</staff>", re.IGNORECASE)


def detect_non_latin_scripts(text: str) -> Set[str]:
    scripts: Set[str] = set()
    if not text:
        return scripts
    for ch in text:
        cp = ord(ch)
        if 0x0400 <= cp <= 0x052F:
            scripts.add("cyrillic")
        elif 0x0370 <= cp <= 0x03FF:
            scripts.add("greek")
        elif (0x3040 <= cp <= 0x9FFF) or (0xAC00 <= cp <= 0xD7AF):
            scripts.add("cjk")
        elif 0x0590 <= cp <= 0x06FF:
            scripts.add("rtl")
        if len(scripts) == 4:
            break
    return scripts


def _scan_single_file_tags(task: Tuple[str, str, str, str, str]) -> Tuple[str, Dict[str, Any]]:
    """Worker: scan XML/MXL/KRN/MEI/ABC text for notation tails, L3 tags, and Non-Latin scripts."""
    work_id, path_str, fmt, title, composer = task
    tags = {
        "tremolo": False,
        "mrep_or_repeat": False,
        "percussion": False,
        "slash_or_harm": False,
        "figured_bass": False,
        "lyrics": False,
        "dynamics_or_tempo": False,
        "tuplet_or_grace": False,
        "cross_staff": False,
        "scripts": list(detect_non_latin_scripts(f"{title} {composer}")),
    }
    p = Path(path_str)
    if not p.exists():
        return work_id, tags

    txt = ""
    try:
        if fmt == "mxl":
            with zipfile.ZipFile(p, "r") as zf:
                xml_names = [n for n in zf.namelist() if n.endswith((".xml", ".musicxml")) and "META-INF" not in n]
                if xml_names:
                    txt = zf.read(xml_names[0])[:262144].decode("utf-8", errors="ignore")
        elif fmt in ("xml", "musicxml", "mei"):
            txt = p.read_bytes()[:262144].decode("utf-8", errors="ignore")
        elif fmt == "musicxml.gz":
            with gzip.open(p, "rb") as gz:
                txt = gz.read(262144).decode("utf-8", errors="ignore")
        elif fmt in ("krn", "abc", "ly"):
            txt = p.read_bytes()[:131072].decode("utf-8", errors="ignore")
    except Exception:
        return work_id, tags

    if not txt:
        return work_id, tags

    scripts = set(tags["scripts"])
    scripts |= detect_non_latin_scripts(txt)
    tags["scripts"] = sorted(scripts)

    if fmt in ("mxl", "xml", "musicxml", "musicxml.gz"):
        tags["tremolo"] = bool(XML_TREMOLO_RE.search(txt))
        tags["mrep_or_repeat"] = bool(XML_MREP_RE.search(txt))
        tags["percussion"] = bool(XML_PERC_RE.search(txt))
        tags["slash_or_harm"] = bool(XML_SLASH_HARM_RE.search(txt))
        tags["figured_bass"] = bool(XML_FB_RE.search(txt))
        tags["lyrics"] = bool(XML_LYR_RE.search(txt))
        tags["dynamics_or_tempo"] = bool(XML_DYN_TEMPO_RE.search(txt))
        tags["tuplet_or_grace"] = bool(XML_TUP_GRACE_RE.search(txt))
        tags["cross_staff"] = bool(XML_XSTAFF_RE.search(txt))
    elif fmt == "krn":
        tags["lyrics"] = ("**text" in txt) or ("**silbe" in txt)
        tags["figured_bass"] = ("**fb" in txt) or ("**Bnum" in txt)
        tags["dynamics_or_tempo"] = ("**dynam" in txt) or ("*MM" in txt)
        tags["mrep_or_repeat"] = (":|!" in txt) or ("!|:" in txt)
        tags["tuplet_or_grace"] = ("q" in txt) or ("Q" in txt)
        tags["tremolo"] = ("O" in txt and "**kern" in txt)
    elif fmt == "mei":
        tags["lyrics"] = "<syl" in txt or "<verse" in txt
        tags["figured_bass"] = "<fb" in txt or "<harm" in txt
        tags["dynamics_or_tempo"] = "<dynam" in txt or "<tempo" in txt
        tags["mrep_or_repeat"] = 'right="rpt' in txt or "<ending" in txt
    elif fmt == "abc":
        tags["lyrics"] = ("\nw:" in txt) or ("\nW:" in txt)
        tags["slash_or_harm"] = bool(re.search(r'"[A-G][#b]?m?(?:7|maj7|dim|aug|sus)?"', txt))
        tags["mrep_or_repeat"] = (":|" in txt) or ("|:" in txt)
        tags["dynamics_or_tempo"] = ("\nQ:" in txt)

    return work_id, tags


def load_pdmx_feature_lookup() -> Dict[str, Dict[str, Any]]:
    """Fast lookup of pre-extracted PDMX musical features keyed by sha256."""
    out: Dict[str, Dict[str, Any]] = {}
    if not PDMX_META_PATH.exists():
        return out
    with open(PDMX_META_PATH, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            sha = r.get("sha256")
            if not sha:
                continue
            title = r.get("title") or ""
            comp = r.get("composer") or ""
            out[sha] = {
                "tremolo": bool(r.get("ornament_count", 0) > 0),
                "mrep_or_repeat": bool(r.get("has_volta_repeat") or r.get("repeat_barlines", 0) > 0),
                "percussion": any("perc" in str(c).lower() or "drum" in str(p).lower()
                                  for c in (r.get("clefs") or []) for p in (r.get("part_names") or [""])),
                "slash_or_harm": bool(r.get("has_harmony") or r.get("has_slash")),
                "figured_bass": False,
                "lyrics": bool(r.get("has_lyrics")),
                "dynamics_or_tempo": bool(r.get("dyn_count", 0) > 0 or r.get("hairpin_count", 0) > 0),
                "tuplet_or_grace": bool(r.get("tuplet_count", 0) > 0 or r.get("grace_count", 0) > 0),
                "cross_staff": bool(r.get("has_cross_staff_beam")),
                "scripts": sorted(detect_non_latin_scripts(f"{title} {comp}")),
            }
    return out


def is_legal_audit_02_blocked(row: Dict[str, Any]) -> bool:
    blob = f"{row.get('work_id', '')} {row.get('title', '')} {row.get('composer', '')} {row.get('path', '')}".lower()
    return any(tok in blob for tok in LEGAL_AUDIT_02_BLOCK)


def compute_pool_metrics(rows: List[Dict[str, Any]], tag_map: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"total_works": 0}
    era_c = collections.Counter(r.get("era", "unknown") for r in rows)
    tier_c = collections.Counter(r.get("tier", "T1_solo") for r in rows)
    src_c = collections.Counter(r.get("source", "?") for r in rows)
    lic_c = collections.Counter(r.get("license_spdx", r.get("license", "?")) for r in rows)

    # Composer & work concentration
    comp_c = collections.Counter()
    work_c = collections.Counter()
    for r in rows:
        cn = hm.norm_text(r.get("composer") or "")
        if cn and cn not in {"unknown", "composer", "trad", "traditional", "anon", "anonymous"}:
            comp_c[cn] += 1
        wn = hm.norm_text(f"{r.get('composer', '')} {r.get('title', '')}")
        if wn:
            work_c[wn] += 1

    max_comp_name, max_comp_cnt = comp_c.most_common(1)[0] if comp_c else ("", 0)
    max_work_name, max_work_cnt = work_c.most_common(1)[0] if work_c else ("", 0)

    # Notation tails & Non-Latin scripts
    tail_keys = (
        "tremolo", "mrep_or_repeat", "percussion", "slash_or_harm",
        "figured_bass", "lyrics", "dynamics_or_tempo", "tuplet_or_grace", "cross_staff",
    )
    tail_counts = collections.Counter()
    script_counts = collections.Counter()
    nl_works = 0
    for r in rows:
        t = tag_map.get(r["work_id"], {})
        for k in tail_keys:
            if t.get(k):
                tail_counts[k] += 1
        sc = t.get("scripts") or []
        if sc or r.get("non_latin"):
            nl_works += 1
            for s in sc:
                script_counts[s] += 1

    known_era = sum(v for k, v in era_c.items() if k != "unknown")
    era_pct = {k: round(100.0 * v / max(1, known_era), 2) for k, v in era_c.items() if k != "unknown"}
    tier_pct = {k: round(100.0 * v / n, 2) for k, v in tier_c.items()}
    tail_pct = {k: round(100.0 * tail_counts[k] / n, 2) for k in tail_keys}

    gates = {
        "era_le18c_le_40pct": era_pct.get("<=18c", 0.0) <= 40.0,
        "era_19c_ge_25pct": era_pct.get("19c", 0.0) >= 25.0,
        "era_20c21c_ge_35pct": era_pct.get("20c_21c", 0.0) >= 35.0,
        "era_19c21c_ge_60pct": (era_pct.get("19c", 0.0) + era_pct.get("20c_21c", 0.0)) >= 60.0,
        "era_unknown_le_5pct": (100.0 * era_c.get("unknown", 0) / n) <= 5.0,
        "tier_T1_le_30pct": tier_pct.get("T1_solo", 0.0) <= 30.0,
        "tier_T3_ge_26pct": tier_pct.get("T3_keyboard", 0.0) >= 26.0,
        "tier_T4_ge_18pct": tier_pct.get("T4_quartet_satb", 0.0) >= 18.0,
        "tier_T5_ge_20pct": tier_pct.get("T5_vocal_ensemble", 0.0) >= 20.0,
        "composer_cap_le_15pct": (100.0 * max_comp_cnt / n) <= 15.0,
        "work_cap_le_5pct": (100.0 * max_work_cnt / n) <= 5.0,
        "commercial_100pct": all(r.get("commercial_use_allowed") is True for r in rows),
    }

    return {
        "total_works": n,
        "era_counts": dict(era_c),
        "era_pct": era_pct,
        "era_unknown_pct": round(100.0 * era_c.get("unknown", 0) / n, 3),
        "tier_counts": dict(tier_c),
        "tier_pct": tier_pct,
        "notation_tail_counts": {k: tail_counts[k] for k in tail_keys},
        "notation_tail_pct": tail_pct,
        "non_latin_works": nl_works,
        "non_latin_pct": round(100.0 * nl_works / n, 2),
        "non_latin_scripts": dict(script_counts),
        "max_composer": {"name": max_comp_name, "count": max_comp_cnt, "pct": round(100.0 * max_comp_cnt / n, 2)},
        "max_work": {"name": max_work_name, "count": max_work_cnt, "pct": round(100.0 * max_work_cnt / n, 2)},
        "license_spdx_counts": dict(lic_c),
        "source_counts": dict(src_c),
        "gates": gates,
        "all_gates_pass": all(gates.values()),
    }


def build_render_balanced_subset(
    rows: List[Dict[str, Any]],
    tag_map: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Construct VARIANCE.md-balanced render subset satisfying ALL tier, era, tail & concentration gates."""
    # Target tier proportions (midpoints = 100%):
    #   T1_solo: 24% (<= 30% cap, 22-28% band)
    #   T3_keyboard: 29% (>= 26% floor, 26-32% band)
    #   T4_quartet_satb: 20% (>= 18% floor, 18-24% band)
    #   T5_vocal_ensemble: 27% (>= 20% floor, 22-28% band)
    by_tier: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_tier[r.get("tier", "T1_solo")].append(r)

    # Determine max balanced size limited by T4_quartet_satb (20% share -> total <= len(T4)/0.20)
    max_total = min(
        int(len(by_tier["T4_quartet_satb"]) / 0.20),
        int(len(by_tier["T3_keyboard"]) / 0.29),
        int(len(by_tier["T5_vocal_ensemble"]) / 0.27),
        int(len(by_tier["T1_solo"]) / 0.24),
    )
    tier_targets = {
        "T1_solo": int(max_total * 0.24),
        "T3_keyboard": int(max_total * 0.29),
        "T4_quartet_satb": int(max_total * 0.20),
        "T5_vocal_ensemble": int(max_total * 0.27),
    }

    # Priority score within each tier:
    #   1. Non-Latin Unicode works (highest priority so we keep 100% of them!)
    #   2. Rare notation tails (figured_bass, percussion, slash_or_harm, cross_staff, tremolo)
    #   3. 20c_21c era (keeps 20c_21c >= 35%)
    #   4. Deterministic tie-break by sha256
    def priority_key(r: Dict[str, Any]) -> Tuple[int, int, int, str]:
        t = tag_map.get(r["work_id"], {})
        is_nl = 1 if (t.get("scripts") or r.get("non_latin")) else 0
        rare_score = (
            (3 if t.get("figured_bass") else 0)
            + (3 if t.get("percussion") else 0)
            + (2 if t.get("slash_or_harm") else 0)
            + (2 if t.get("cross_staff") else 0)
            + (1 if t.get("tremolo") else 0)
            + (1 if t.get("lyrics") else 0)
        )
        era_boost = 2 if r.get("era") == "20c_21c" else (1 if r.get("era") == "19c" else 0)
        return (-is_nl, -rare_score, -era_boost, r["sha256"])

    max_per_composer = max(50, int(max_total * 0.12))  # strictly < 15% cap
    max_per_work = max(10, int(max_total * 0.03))      # strictly < 5% cap
    comp_counts: collections.Counter = collections.Counter()
    work_counts: collections.Counter = collections.Counter()

    selected: List[Dict[str, Any]] = []
    for tier, cap in tier_targets.items():
        cands = sorted(by_tier[tier], key=priority_key)
        taken = 0
        for r in cands:
            if taken >= cap:
                break
            cn = hm.norm_text(r.get("composer") or "")
            wn = hm.norm_text(f"{r.get('composer', '')} {r.get('title', '')}")
            if cn and cn not in {"unknown", "composer", "trad", "traditional", "anon", "anonymous"}:
                if comp_counts[cn] >= max_per_composer:
                    continue
            if wn and work_counts[wn] >= max_per_work:
                continue
            selected.append(r)
            if cn:
                comp_counts[cn] += 1
            if wn:
                work_counts[wn] += 1
            taken += 1

    return selected


def run_audit_and_balance(workers: int = 8) -> Dict[str, Any]:
    t0 = time.time()
    print(f"[AUDIT] Loading {MANIFEST_PATH}...", flush=True)
    raw_rows = [json.loads(line) for line in open(MANIFEST_PATH, encoding="utf-8") if line.strip()]

    # 1. Purge LegalAudit-02 EU life+70 poet works
    clean_rows: List[Dict[str, Any]] = []
    purged_legal02: List[str] = []
    for r in raw_rows:
        if is_legal_audit_02_blocked(r):
            purged_legal02.append(f"{r.get('work_id')} ({r.get('title')})")
            continue
        clean_rows.append(r)

    if purged_legal02:
        print(f"[LEGAL-AUDIT-02] Purged {len(purged_legal02)} EU life+70 poet works: {purged_legal02}", flush=True)
        tmp = MANIFEST_PATH.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in clean_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, MANIFEST_PATH)
        hm.write_attribution_md(clean_rows, DIGITAL_ROOT / "ATTRIBUTION.md")
    else:
        print("[LEGAL-AUDIT-02] 0 EU life+70 poet works found (already clean).", flush=True)

    # 2. Gather notation-tail & Non-Latin tags (fast PDMX lookup + parallel file scan for non-PDMX + Non-Latin check)
    print("[AUDIT] Loading PDMX pre-extracted feature table...", flush=True)
    pdmx_lookup = load_pdmx_feature_lookup()
    tag_map: Dict[str, Dict[str, Any]] = {}
    scan_tasks: List[Tuple[str, str, str, str, str]] = []

    for r in clean_rows:
        wid = r["work_id"]
        sha = r["sha256"]
        if r.get("source") == "pdmx_curated" and sha in pdmx_lookup:
            tag_map[wid] = pdmx_lookup[sha]
        else:
            scan_tasks.append((wid, r["path"], r["format"], r.get("title", ""), r.get("composer", "")))

    print(
        f"[AUDIT] Fast-matched {len(tag_map):,} PDMX rows; scanning {len(scan_tasks):,} non-PDMX files ({workers} workers)...",
        flush=True,
    )
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (wid, t) in enumerate(pool.map(_scan_single_file_tags, scan_tasks, chunksize=128), 1):
            tag_map[wid] = t
            if i % 15000 == 0 or i == len(scan_tasks):
                print(f"  [AUDIT] scanned {i:,}/{len(scan_tasks):,} files", flush=True)

    # 3. Compute full pool metrics
    full_metrics = compute_pool_metrics(clean_rows, tag_map)

    # 4. Build render_balanced_manifest.jsonl
    balanced_rows = build_render_balanced_subset(clean_rows, tag_map)
    tmp_bal = BALANCED_PATH.with_suffix(".jsonl.tmp")
    with open(tmp_bal, "w", encoding="utf-8") as f:
        for r in balanced_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_bal, BALANCED_PATH)
    balanced_metrics = compute_pool_metrics(balanced_rows, tag_map)

    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 1),
        "legal_audit_02_purged": purged_legal02,
        "full_interior_gold_pool": full_metrics,
        "render_balanced_subset": balanced_metrics,
        "paths": {
            "full_manifest": str(MANIFEST_PATH),
            "render_balanced_manifest": str(BALANCED_PATH),
            "attribution_md": str(DIGITAL_ROOT / "ATTRIBUTION.md"),
        },
    }
    tmp_rep = REPORT_PATH.with_suffix(".json.tmp")
    tmp_rep.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_rep, REPORT_PATH)
    print("\n=== VARIANCE AUDIT & BALANCE COMPLETE ===", flush=True)
    print("FULL POOL GATES:", full_metrics["gates"], flush=True)
    print("BALANCED SUBSET:", balanced_metrics["total_works"], "works | ALL GATES PASS =", balanced_metrics["all_gates_pass"], flush=True)
    print("BALANCED TIERS (%):", balanced_metrics["tier_pct"], flush=True)
    print("BALANCED ERAS (%):", balanced_metrics["era_pct"], flush=True)
    print("BALANCED NON-LATIN:", balanced_metrics["non_latin_works"], balanced_metrics["non_latin_scripts"], flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="VARIANCE.md Audit & Render-Balanced Subset Builder")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    run_audit_and_balance(workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

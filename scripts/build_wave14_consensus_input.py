#!/usr/bin/env python3
r"""Wave 14 Consensus Pseudo-Label Input Selector (5,000 fresh 19c-21c multi-staff pure-HW pages).

Samples a disjoint 5,000-page pool from `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets_music_only.jsonl`
strictly excluding:
  - ALL Wave 1..13 pseudolabel/gold manifests & datasets (`D:\tmp\*wave*`, `uni_fullpage_iter26.jsonl`,
    and optionally `rlvr_megacorp_unlabeled_10k.jsonl`)
  - ALL eval blocklists (`EvalBlocklist` + `Vault-60` + `v03_eval_blocklist.json`) & commercial quarantines
  - Printed/engraved editions (uses strict `is_pure_hw_strict` archive & title filter)
  - Non-19c/21c eras and single-staff (`n_staves < 2`) pages

Writes ONLY a lightweight JSONL manifest + summary JSON (< 3 MB; does NOT pack a multi-GB tarball).
Always run with `--dry-run` first to inspect pool sizes and era/staff/archive distributions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
_MVD_DIR = _REPO_ROOT / "tmp-train" / "mvd"
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import audit_hw_variance as ahv  # noqa: E402
import pseudo_consensus_filter as pcf  # noqa: E402

DEFAULT_MEGACORP_MANIFEST = Path(
    r"D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets_music_only.jsonl"
)
DEFAULT_OUT_MANIFEST = Path(r"D:\tmp\wave14_consensus_input_5000.jsonl")
DEFAULT_OUT_SUMMARY = Path(r"D:\tmp\wave14_consensus_input_5000_summary.json")
DEFAULT_DTMP = Path(r"D:\tmp")

# Proven strict pure-HW filter (mirrors repack_rlvr_10k.py)
PRINT_EXCLUDE_SUBS: Tuple[str, ...] = (
    "fleet_07_wikimedia", "fleet_06_ia", "wikimedia", "commons.wikimedia", "wc_",
    "ia_imslp", "imslp-", "imslp_", "internet_archive", "archive.org", "ndl",
    "erstdruck", "erstausgabe", "klavierauszug", "printed", "engraved",
    "edition peters", "breitkopf", "schott's söhne", "b. schott", "simrock",
    "novello", "ricordi", "durand", "heugel", "schirmer", "dover", "henle",
    "bärenreiter", "universal edition", "verlag", "druck", "stich",
    "edición", "edition", "imprenta", "litografía", "lithogr",
)
HW_CUES: Tuple[str, ...] = (
    "autograph", "manuscript", "handschrift", "mus.ms", "mus.hs", "mus.schott.ha",
    "mus-ms-", "rism_", "rękopis", "rekopis", "autograf", "manuscrit", "holograph",
    "copia manuscrita", "partitura manuscrita",
)
HW_WORD_RE = re.compile(r"\b(?:ms|hs)\.", re.I)
MIXED_ARCHIVES: Tuple[str, ...] = (
    "polona", "fleet_09_central_eu", "nifc", "kramerius",
    "e-manuscripta", "emanuscripta", "alvin", "fleet_08_nordic",
)
PURE_HW_FLEET_HINTS: Tuple[str, ...] = (
    "fleet_01_bsb", "fleet_02_slub", "fleet_03_onb", "fleet_04_sbb",
    "fleet_05_de_leipzig_darmstadt", "fleet_05_wien_us", "fleet_10_anglo_med",
)


def is_pure_hw_strict(r: Dict[str, Any]) -> bool:
    img = str(r.get("image") or r.get("orig_image") or "").lower()
    title = str(r.get("title") or "").lower()
    repo = str(r.get("source_repo") or r.get("source") or "").lower()
    blob = f"{img} {title} {repo}"
    if any(ex in blob for ex in PRINT_EXCLUDE_SUBS):
        return False
    if any(m in blob for m in MIXED_ARCHIVES):
        return any(c in blob for c in HW_CUES) or bool(HW_WORD_RE.search(blob))
    if any(c in blob for c in HW_CUES) or bool(HW_WORD_RE.search(blob)):
        return True
    if any(fl in img for fl in PURE_HW_FLEET_HINTS):
        return True
    return False


def parse_n_staves(r: Dict[str, Any]) -> int:
    ns = r.get("n_staves")
    if isinstance(ns, int) and ns > 0:
        return ns
    if isinstance(ns, str) and ns.isdigit():
        return int(ns)
    sb = str(r.get("staff_bucket") or "").strip()
    return {"5+": 6, "3-4": 4, "1-2": 2}.get(sb, int(sb) if sb.isdigit() else 0)


def _extract_stem_keys(path_str: str) -> List[str]:
    if not path_str:
        return []
    p = Path(path_str)
    stem = p.stem.lower()
    norm = path_str.replace("\\", "/").lower()
    out = [norm]
    if stem and len(stem) >= 6:
        out.append(stem)
    return out


def collect_excluded_stems(
    dtmp: Path = DEFAULT_DTMP,
    *,
    exclude_rlvr10k: bool = True,
    extra_exclude_manifests: Sequence[Path] = (),
) -> Tuple[Set[str], List[str]]:
    """Scan Wave 1..13 manifests, iter26, and optional RLVR-10k to build an exclusion set."""
    excluded: Set[str] = set()
    scanned_files: List[str] = []
    candidates: List[Path] = list(extra_exclude_manifests)

    if dtmp.is_dir():
        for pat in (
            "uni_fullpage_iter26.jsonl",
            "wave*_manifest*.jsonl",
            "wave*_queue*.jsonl",
            "real-hw-pseudolabels-v4-wave*/*.jsonl",
            "pre-engraved-pseudolabels-v4-wave*/*.jsonl",
            "gold_harvest_wave*/*.jsonl",
            "kaggle_ds_wave*/*.jsonl",
            "kaggle-ns-v4-wave*/*.jsonl",
            "near_gold_eyeball_audit/*.jsonl",
        ):
            candidates.extend(sorted(dtmp.glob(pat)))
        if exclude_rlvr10k:
            rlvr10k = dtmp / "mega_corpus_200gb" / "rlvr_megacorp_unlabeled_10k.jsonl"
            if rlvr10k.is_file():
                candidates.append(rlvr10k)

    seen_paths: Set[str] = set()
    for path in candidates:
        sp = str(path.resolve()) if path.exists() else str(path)
        if sp in seen_paths or not path.is_file():
            continue
        seen_paths.add(sp)
        scanned_files.append(path.name)
        try:
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    for k in ("image", "orig_image", "rel_path", "page_id", "stem"):
                        val = r.get(k)
                        if isinstance(val, str) and val:
                            excluded.update(_extract_stem_keys(val))
        except Exception:
            continue

    return excluded, scanned_files


def select_wave14_pool(
    rows: Iterable[Dict[str, Any]],
    *,
    excluded_keys: Set[str],
    target_total: int = 5000,
    frac_20c21c: float = 0.60,
    min_staves: int = 2,
    prefer_3plus_frac: float = 0.80,
    max_per_work: int = 4,
    seed: int = 2026120514,
    vault60: Optional[Dict[str, Any]] = None,
    v03_bl: Optional[Dict[str, Set[str]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Filter and sample a fresh, disjoint 19c-21c multi-staff pure-HW pool."""
    stats: Counter[str] = Counter()
    pools: Dict[Tuple[str, bool], List[Dict[str, Any]]] = defaultdict(list)

    for r in rows:
        stats["scanned"] += 1
        if not is_pure_hw_strict(r):
            stats["skip_not_pure_hw"] += 1
            continue

        era = pcf.normalize_era(r.get("era"))
        if era not in ("19c", "20c_21c"):
            stats[f"skip_era_{era}"] += 1
            continue

        n_staves = parse_n_staves(r)
        if n_staves < min_staves:
            stats["skip_low_staves"] += 1
            continue

        img = str(r.get("image") or r.get("orig_image") or "")
        keys = _extract_stem_keys(img)
        if any(k in excluded_keys for k in keys):
            stats["skip_prev_wave_or_iter26"] += 1
            continue

        leak = pcf.check_eval_and_quarantine(r, vault60=vault60, v03_bl=v03_bl)
        if leak is not None:
            stats["skip_eval_or_quarantine"] += 1
            continue

        r_out = dict(r)
        r_out["era"] = era
        r_out["n_staves"] = n_staves
        r_out["domain"] = "real_hw"
        pools[(era, n_staves >= 3)].append(r_out)
        stats["eligible_pool"] += 1

    rng = random.Random(seed)
    n_20c = int(round(target_total * frac_20c21c))
    n_19c = target_total - n_20c
    era_targets = {"20c_21c": n_20c, "19c": n_19c}

    selected: List[Dict[str, Any]] = []
    work_counts: Counter[str] = Counter()

    def _pick_from(bucket: List[Dict[str, Any]], need: int) -> List[Dict[str, Any]]:
        rng.shuffle(bucket)
        picked: List[Dict[str, Any]] = []
        overflow: List[Dict[str, Any]] = []
        for r in bucket:
            if len(picked) >= need:
                break
            wk = str(r.get("work_id") or Path(str(r.get("image") or "")).parent.name)
            if work_counts[wk] < max_per_work:
                work_counts[wk] += 1
                picked.append(r)
            else:
                overflow.append(r)
        if len(picked) < need:
            for r in overflow:
                if len(picked) >= need:
                    break
                picked.append(r)
        return picked

    for era, need_era in era_targets.items():
        need_3p = int(round(need_era * prefer_3plus_frac))
        picked_3p = _pick_from(pools[(era, True)], need_3p)
        rem = need_era - len(picked_3p)
        picked_2 = _pick_from(pools[(era, False)], rem)
        # If 2-staff bucket is short, top up from remaining 3+ bucket
        still_rem = need_era - len(picked_3p) - len(picked_2)
        extra_3p: List[Dict[str, Any]] = []
        if still_rem > 0:
            used_imgs = {str(x.get("image")) for x in picked_3p}
            leftover = [x for x in pools[(era, True)] if str(x.get("image")) not in used_imgs]
            extra_3p = _pick_from(leftover, still_rem)
        selected.extend(picked_3p)
        selected.extend(picked_2)
        selected.extend(extra_3p)

    # Assign stable page_ids
    for idx, r in enumerate(selected):
        r["page_id"] = f"w14_{idx:05d}_{Path(str(r.get('image') or 'p')).stem}"

    era_dist = Counter(r["era"] for r in selected)
    stave_dist = Counter("3+" if r["n_staves"] >= 3 else "2" for r in selected)
    repo_dist = Counter(str(r.get("source_repo") or "unknown") for r in selected)
    summary = {
        "target_total": target_total,
        "selected_total": len(selected),
        "unique_works": len({str(r.get("work_id") or Path(str(r.get("image") or "")).parent.name) for r in selected}),
        "selected_by_era": dict(era_dist),
        "selected_by_staves": dict(stave_dist),
        "top_repos": dict(repo_dist.most_common(12)),
        "eligible_by_bucket": {f"{k[0]}_{'3p' if k[1] else '2'}": len(v) for k, v in sorted(pools.items())},
        "filter_stats": dict(stats),
    }
    return selected, summary


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Select fresh 5,000-page 19c-21c multi-staff pure-HW pool for Wave 14")
    ap.add_argument("--input-manifest", type=Path, default=DEFAULT_MEGACORP_MANIFEST)
    ap.add_argument("--out-manifest", type=Path, default=DEFAULT_OUT_MANIFEST)
    ap.add_argument("--out-summary", type=Path, default=DEFAULT_OUT_SUMMARY)
    ap.add_argument("--dtmp", type=Path, default=DEFAULT_DTMP)
    ap.add_argument("--target", type=int, default=5000)
    ap.add_argument("--frac-20c21c", type=float, default=0.60)
    ap.add_argument("--min-staves", type=int, default=2)
    ap.add_argument("--max-per-work", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026120514)
    ap.add_argument("--include-rlvr10k", action="store_true", help="Do not exclude rlvr_megacorp_unlabeled_10k.jsonl")
    ap.add_argument("--v03-blocklist", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="Print stats only; write no files")
    args = ap.parse_args(argv)

    if not args.input_manifest.is_file():
        print(f"ERROR: input manifest not found: {args.input_manifest}", file=sys.stderr)
        return 1

    excluded, scanned_excl = collect_excluded_stems(
        args.dtmp, exclude_rlvr10k=not args.include_rlvr10k
    )
    vault60 = ahv.load_vault60_blocklist()
    v03_bl = pcf.load_v03_eval_blocklist(args.v03_blocklist)

    selected, summary = select_wave14_pool(
        _iter_jsonl(args.input_manifest),
        excluded_keys=excluded,
        target_total=args.target,
        frac_20c21c=args.frac_20c21c,
        min_staves=args.min_staves,
        max_per_work=args.max_per_work,
        seed=args.seed,
        vault60=vault60,
        v03_bl=v03_bl,
    )
    summary["dry_run"] = bool(args.dry_run)
    summary["excluded_manifest_count"] = len(scanned_excl)
    summary["excluded_key_count"] = len(excluded)

    if not args.dry_run:
        args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.out_manifest.open("w", encoding="utf-8") as fout:
            for r in selected:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
        args.out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary["out_manifest"] = str(args.out_manifest)
        summary["out_summary"] = str(args.out_summary)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

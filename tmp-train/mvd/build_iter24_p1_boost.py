#!/usr/bin/env python3
"""Generate a targeted 1,500-page `hw-score-sim@0.10.19` + `photo-degrade@bcd03ad` (--cpu)
boost batch (`D:\\tmp\\iter24_p1_boost\\`) to close remaining VARIANCE.md v3 [P1] quotas for iter24:

  - T3_keyboard (`~750` pages, pushing overall T3 21.7% -> ~25-26%+)
  - T4_quartet_satb (`~450` pages, pushing overall T4 16.1% -> ~18%+)
  - Rare notation tails (`~300` pages + T3/T4 tail-prioritized XMLs: tremolo, mrep, percussion, slash)
  - Landscape >= 50% (pushing overall landscape 29.6% -> 31%+)
  - Era balance: 57% 20c_21c (all 5 MODERN_PRESETS) / 25% 19c / 18% <=18c (0% unknown)
  - Photo/Clean: 65% photo-degrade.exe --cpu / 35% clean lossless PNG
  - Purity: Commercial-clean XML only, 0 v03_eval_blocklist overlap, 100% strict
    `<schema:full> <part> <staff-def>` + multi-clef `<staff>` gate, ZERO writes to C:.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import pathlib
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Set, Tuple

MVD_DIR = pathlib.Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import audit_hw_variance as ahv  # type: ignore
import build_hwsim_v01019_5k as b5k  # type: ignore

XML_POOLS: List[Tuple[str, pathlib.Path]] = [
    ("perc_tab_rare", pathlib.Path(r"D:\tmp\rerender_full\perc_tab_rare_500")),
    ("jazz_slash", pathlib.Path(r"D:\tmp\rerender_full\jazz_slash_600")),
    ("pd_landscape", pathlib.Path(r"D:\tmp\rerender_full\pd_landscape_600")),
    ("t4_bach_fb", pathlib.Path(r"D:\tmp\rerender_full\t4_bach_fb_240")),
    ("instruments_5k", pathlib.Path(r"D:\tmp\rerender_full\instruments_5k")),
]


def _classify_xml(path: pathlib.Path) -> Tuple[str, List[str]]:
    """Return (tier_hint, tail_tags) from lightweight XML text scan."""
    try:
        txt = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return "other", []
    if len(txt) < 200 or "<score-partwise" not in txt:
        return "other", []
    tails: List[str] = []
    if "<tremolo" in txt:
        tails.append("tremolo")
    if "<measure-repeat" in txt:
        tails.append("mrep")
    if "<unpitched" in txt or "percussion" in txt.lower():
        tails.append("percussion")
    if "<slash" in txt or "<beat-repeat" in txt:
        tails.append("slash")

    n_parts = txt.count("<score-part ")
    n_st2 = txt.count("<staves>2</staves>")
    total_staves = n_parts + n_st2
    if n_parts == 1 and n_st2 >= 1:
        tier = "T3_keyboard"
    elif total_staves == 4 or n_parts == 4:
        tier = "T4_quartet_satb"
    elif total_staves == 2:
        tier = "T3_keyboard"
    elif total_staves >= 5:
        tier = "T5_vocal_ensemble"
    else:
        tier = "T1_solo"
    return tier, tails


def _is_blocked(p: pathlib.Path, work_ids: Set[str]) -> bool:
    low = str(p).lower()
    if any(q in low for q in b5k.QUARANTINE_SUBSTRINGS):
        return True
    if any(w in low for w in work_ids):
        return True
    return False


def _collect_candidates(work_ids: Set[str]) -> Dict[str, List[Tuple[str, pathlib.Path, List[str]]]]:
    buckets: Dict[str, List[Tuple[str, pathlib.Path, List[str]]]] = {
        "T3_tail": [],
        "T3_plain": [],
        "T4_tail": [],
        "T4_plain": [],
        "rare_tail": [],
    }
    seen_stems: Set[str] = set()
    for pool_tag, root in XML_POOLS:
        if not root.exists():
            continue
        for ext in ("*.musicxml", "*.xml"):
            for p in root.rglob(ext):
                if "strips" in p.parts:
                    continue
                if _is_blocked(p, work_ids):
                    continue
                stem_k = f"{pool_tag}__{p.stem.lower()}"
                if stem_k in seen_stems:
                    continue
                seen_stems.add(stem_k)
                tier, tails = _classify_xml(p)
                if tier == "other":
                    continue
                if tier == "T3_keyboard":
                    buckets["T3_tail" if tails else "T3_plain"].append((pool_tag, p, tails))
                elif tier == "T4_quartet_satb":
                    buckets["T4_tail" if tails else "T4_plain"].append((pool_tag, p, tails))
                elif tails:
                    buckets["rare_tail"].append((pool_tag, p, tails))
    return buckets


def _sample_era_preset(rng: random.Random) -> Tuple[str, str | None]:
    u = rng.random()
    if u < 0.57:
        return "20c_21c", rng.choice(b5k.MODERN_PRESETS)
    if u < 0.82:
        return "19c", None
    return "<=18c", None


def main() -> int:
    ap = argparse.ArgumentParser(description="Build iter24 [P1] T3/T4/Landscape + Notation-Tail hw-score-sim@0.10.19 boost.")
    ap.add_argument("--out-dir", default=r"D:\tmp\iter24_p1_boost")
    ap.add_argument("--target", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--photo-rate", type=float, default=0.65)
    ap.add_argument("--landscape-rate", type=float, default=0.52)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    rng = random.Random(args.seed)
    work_ids, _ = b5k.load_eval_blocklist()
    buckets = _collect_candidates(work_ids)
    print(
        "[SCAN] Candidates: "
        + ", ".join(f"{k}={len(v)}" for k, v in buckets.items()),
        flush=True,
    )

    existing_rows: List[Dict[str, Any]] = []
    done_stems: Set[str] = set()
    if args.resume and manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    existing_rows.append(r)
                    done_stems.add(pathlib.Path(r["image"]).stem.replace("_photo", ""))
        print(f"[RESUME] Loaded {len(existing_rows)} existing rows.", flush=True)

    need = max(0, args.target - len(existing_rows))
    if need == 0:
        print(f"[DONE] Already at {len(existing_rows)} >= {args.target} rows.", flush=True)
        return 0

    # Oversample jobs by 1.8x to account for any sp<6.5 / sp@1024<4.5 / token-budget skips
    plan_total = int(need * 1.80) + 80
    # Target mix: 50% T3, 30% T4, 20% rare_tail
    q_t3 = int(plan_total * 0.50)
    q_t4 = int(plan_total * 0.30)
    q_rare = plan_total - q_t3 - q_t4

    def _pick_from(primary: List, secondary: List, n: int) -> List[Tuple[str, pathlib.Path, List[str]]]:
        p1 = list(primary)
        p2 = list(secondary)
        rng.shuffle(p1)
        rng.shuffle(p2)
        out = []
        # Take up to 2x passes on tail-rich XMLs (distinct random seeds/styles/orientations)
        pool = p1 + p2
        if not pool:
            return []
        idx = 0
        while len(out) < n:
            if idx < len(p1):
                out.append(p1[idx])
            else:
                out.append(pool[(idx - len(p1)) % len(pool)])
            idx += 1
        return out

    selected: List[Tuple[str, pathlib.Path, List[str]]] = []
    selected.extend(_pick_from(buckets["T3_tail"], buckets["T3_plain"], q_t3))
    selected.extend(_pick_from(buckets["T4_tail"], buckets["T4_plain"], q_t4))
    selected.extend(_pick_from(buckets["rare_tail"], buckets["T3_tail"] + buckets["T4_tail"], q_rare))
    rng.shuffle(selected)

    jobs: List[Dict[str, Any]] = []
    max_prev_idx = max(
        (int(s.split("_")[-1]) for s in done_stems if s.startswith("i24p1_") and s.split("_")[-1].isdigit()),
        default=-1,
    )
    start_idx = max_prev_idx + 1
    for j_i, (pool_tag, score_p, tails) in enumerate(selected):
        stem = f"i24p1_{start_idx + j_i:05d}"
        if stem in done_stems:
            continue
        era, preset = _sample_era_preset(rng)
        jobs.append(
            {
                "stem": stem,
                "score_path": str(score_p),
                "pool_tag": f"i24p1_{pool_tag}",
                "era": era,
                "preset": preset,
                "out_dir": str(out_dir),
                "seed": args.seed + (start_idx + j_i) * 7919 + 17,
                "do_photo": rng.random() < args.photo_rate,
            }
        )

    print(f"[LAUNCH] Generating {need} pages (queued {len(jobs)} jobs, workers={args.workers}, photo={args.photo_rate:.2f}, land={args.landscape_rate:.2f})...", flush=True)
    t0 = time.time()
    kept = len(existing_rows)
    err_counts: collections.Counter = collections.Counter()
    tier_counts: collections.Counter = collections.Counter()
    tail_counts: collections.Counter = collections.Counter()
    land_count = sum(1 for r in existing_rows if r.get("orientation") == "landscape")
    photo_count = sum(1 for r in existing_rows if r.get("capture") == "photo")

    ex = ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=b5k._init_worker,
        initargs=(str(b5k.ASER_BIN), str(b5k.PHOTO_BIN), args.photo_rate, args.landscape_rate),
    )
    try:
        futs = [ex.submit(b5k._render_one, j) for j in jobs]
        with manifest_path.open("a", encoding="utf-8") as mf:
            for fut in as_completed(futs):
                try:
                    res = fut.result()
                except Exception as exc:
                    err_counts[f"exc:{type(exc).__name__}"] += 1
                    continue
                if not res.get("ok"):
                    err_counts[str(res.get("error", "unknown")).split(":")[0]] += 1
                    continue
                row = res["row"]
                # Strict FixWave-D bekern-full gate before persisting!
                bks = row.get("bekerns") or []
                try:
                    txts = [pathlib.Path(p).read_text(encoding="utf-8") for p in bks]
                except Exception:
                    err_counts["bekern_read_fail"] += 1
                    continue
                if not txts or ahv.validate_strict_bekern_full_system(txts[0], txts):
                    err_counts["strict_bekern_full_fail"] += 1
                    continue
                row["source_id"] = f"iter24_p1_boost_{row.get('source_id', 'hwsim')}"
                row["license"] = b5k.infer_upstream_license(row["source_id"], row.get("group", ""))
                mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                mf.flush()
                kept += 1
                tier_counts[row.get("tier", "?")] += 1
                if row.get("orientation") == "landscape":
                    land_count += 1
                if row.get("capture") == "photo":
                    photo_count += 1
                joined = " ".join(txts)
                if "tremolo" in joined:
                    tail_counts["tremolo"] += 1
                if "mrep-" in joined:
                    tail_counts["mrep"] += 1
                if "clef-perc" in joined or "percussion" in joined:
                    tail_counts["percussion"] += 1
                if "slash" in joined:
                    tail_counts["slash"] += 1
                if kept % 50 == 0 or kept >= args.target:
                    el = time.time() - t0
                    rate = (kept - len(existing_rows)) / max(1e-3, el)
                    print(
                        f"[PROG] {kept}/{args.target} ({rate:.2f} pg/s, {el:.0f}s) | "
                        f"land={land_count/kept:.1%} photo={photo_count/kept:.1%} | "
                        f"tiers={dict(tier_counts)} tails={dict(tail_counts)} errs={dict(err_counts.most_common(4))}",
                        flush=True,
                    )
                if kept >= args.target:
                    break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    print(f"[DONE] Built {kept} rows -> {manifest_path} in {time.time()-t0:.1f}s", flush=True)
    # Run strict VARIANCE.md v3 + bekern-full audit
    audit_cmd = [
        sys.executable,
        str(MVD_DIR / "audit_hw_variance.py"),
        str(manifest_path),
        "--read-image-dims",
        "--strict",
        "--require-v3-schema",
        "--require-bekern-full",
        "--out", str(out_dir / "audit_v3.json"),
        "--md-out", str(out_dir / "audit_v3.md"),
    ]
    proc = subprocess.run(audit_cmd, check=False)
    print(f"[AUDIT] exit_code={proc.returncode}", flush=True)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())

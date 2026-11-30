"""Iter 16 full-page manifest builder (CPU only, no eval data).

Input : Iter 15 full-page manifest (per-system bekern files, anonymised paths).
Output: canonical-label (`bekern_canon`) manifest with de-duplicated / capped
        real-HW and synthetic-HW groups, optional hw-score-sim v0.8 rows, a
        stats JSON (strata, repeat factors, proposed weights) and a leakage audit.

Safety:
  * canonicalisation is idempotent; changed files are written to `--out-dir`
    (unchanged files keep their original path), a sample (all real-HW + N random)
    is verified with `recanon_i1.verify_equivalence` (identical decoded note
    multiset); a failed verification falls back to the original text.
  * leakage audit = path/slug overlap (build_iter14_manifest) + content audit:
    eval GT bekern (assembly-serialize `bekern --page 1`, v1 and v2) is turned
    into hashed token windows, every training row is scanned for shared windows.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

import bekern_canon  # noqa: E402

DEFAULT_BASE = Path(r"D:\tmp\iter15_local_data\uni_fullpage_iter15_v2a_local.jsonl")
DEFAULT_OUT = Path(r"D:\tmp\uni_fullpage_iter16.jsonl")
DEFAULT_OUT_DIR = Path(r"D:\tmp\iter16_data")
DEFAULT_VOCAB = REPO_ROOT / "web" / "models" / "iter15" / "vocab.json"
DEFAULT_HWSIM_INDEX = Path(r"D:\tmp\hwsim-v08-train\index.jsonl")
ASER = REPO_ROOT / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize.exe"
SUITE31_HW_MANIFEST = REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"

REAL_STRATA = ("real_hw_archival", "real_hw_stitched", "real_hw_pseudo")
SYNTH_STRATA = ("synth_hw",)
TOTAL_PRESENTATIONS = 64_000 * 16  # Iter 15 budget: 64k steps x eff. batch 16
WINDOW = 64
SPECIALS = ("<pad>", "<bos>", "<eos>", "<sys>", "<staff>")

ITER15_WEIGHTS = {
    "legacy_printed": 0.132, "multi_renderer_printed": 0.132, "rare_printed": 0.036,
    "synth_hw": 0.250, "real_hw_archival": 0.180, "real_hw_pseudo": 0.200,
    "real_hw_stitched": 0.065, "neg_control": 0.005,
}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def page_text(texts: Sequence[str]) -> str:
    return " <sys> ".join(" ".join(t.split()) for t in texts)


def group_id(texts: Sequence[str]) -> str:
    return hashlib.md5(page_text(texts).encode("utf-8")).hexdigest()


def canon_text(text: str) -> str:
    """Canonicalise one system file; keeps trailing newline convention."""
    out = bekern_canon.canonicalize_bekern_text(text)
    if text.endswith("\n") and not out.endswith("\n"):
        out += "\n"
    return out


def cap_groups(rows: List[Dict[str, Any]], strata: Iterable[str], cap: int) -> Tuple[List[Dict[str, Any]], int]:
    """Keep at most `cap` rows per (stratum, label-group); originals first, then others."""
    strata = set(strata)
    order = {"iter14_base": 0}
    kept: List[Dict[str, Any]] = []
    seen: Dict[Tuple[str, str], int] = collections.defaultdict(int)
    dropped = 0
    for r in sorted(rows, key=lambda r: (order.get(r.get("source", ""), 1), r.get("image", ""))):
        if r["domain"] in strata:
            k = (r["domain"], r["group"])
            if seen[k] >= cap:
                dropped += 1
                continue
            seen[k] += 1
        kept.append(r)
    return kept, dropped


def repeat_stats(rows: Sequence[Dict[str, Any]], weights: Dict[str, float]) -> Dict[str, Any]:
    by_dom: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_dom[r["domain"]].append(r)
    live = {d: w for d, w in weights.items() if by_dom.get(d)}
    z = sum(live.values()) or 1.0
    out = {}
    for d, rs in sorted(by_dom.items()):
        groups = len({r["group"] for r in rs})
        w = live.get(d, 0.0) / z
        pres = w * TOTAL_PRESENTATIONS
        out[d] = {
            "rows": len(rs), "distinct_label_groups": groups, "weight": round(w, 4),
            "presentations": int(pres),
            "epochs_per_row": round(pres / max(len(rs), 1), 2),
            "repeats_per_distinct_page": round(pres / max(groups, 1), 2),
        }
    return out


def propose_weights(rows: Sequence[Dict[str, Any]], max_repeat_real: float = 80.0,
                    max_repeat_synth: float = 30.0, hw_total: float = 0.55) -> Dict[str, float]:
    """Stratum weights with bounded repeats per distinct page, HW share ~hw_total.

    Real strata get weight proportional to distinct groups but never more than
    `max_repeat_real` repeats; synth HW takes the rest of the HW share (bounded
    by `max_repeat_synth` when enough distinct pages exist); printed gets the rest.
    """
    groups = collections.Counter()
    seen = set()
    for r in rows:
        k = (r["domain"], r["group"])
        if k not in seen:
            seen.add(k)
            groups[r["domain"]] += 1
    w: Dict[str, float] = {}
    for d in REAL_STRATA:
        w[d] = min(groups[d] * max_repeat_real / TOTAL_PRESENTATIONS, 0.20)
    w["neg_control"] = 0.005
    real_total = sum(w[d] for d in REAL_STRATA)
    synth_cap = groups["synth_hw"] * max_repeat_synth / TOTAL_PRESENTATIONS
    w["synth_hw"] = min(max(hw_total - real_total, 0.0), synth_cap)
    printed = 1.0 - sum(w.values())
    base = {"legacy_printed": 0.132, "multi_renderer_printed": 0.132, "rare_printed": 0.036}
    zb = sum(base.values())
    for d, v in base.items():
        w[d] = printed * v / zb
    return {d: round(v, 4) for d, v in w.items()}


# --------------------------------------------------------------------------
# leakage audit
# --------------------------------------------------------------------------
def windows(tokens: Sequence[str], n: int = WINDOW) -> Set[int]:
    if len(tokens) < n:
        return set()
    return {hash(tuple(tokens[i:i + n])) for i in range(0, len(tokens) - n + 1)}


def build_eval_windows(out_dir: Path, aser: Path = ASER, manifest: Path = SUITE31_HW_MANIFEST) -> Tuple[Set[int], int]:
    d = json.loads(manifest.read_text(encoding="utf-8"))
    sigs: Set[int] = set()
    n_ok = 0
    gt_dir = out_dir / "eval_gt_bekern"
    gt_dir.mkdir(parents=True, exist_ok=True)
    for p in d["pieces"]:
        xml = (manifest.parent / p["gt"]["file"])
        if not xml.is_file():
            continue
        for tag, extra in (("v1", []), ("v2", ["--v2"])):
            stem = f"{p['slug']}-{tag}"
            cmd = [str(aser), "bekern", "--input", str(xml), "--out", str(gt_dir), "--page", "1", "--stem", stem] + extra
            if subprocess.run(cmd, capture_output=True, timeout=120).returncode != 0:
                continue
            f = gt_dir / f"{stem}-bekern.txt"
            if f.is_file():
                sigs |= windows(f.read_text(encoding="utf-8").split())
                n_ok += 1
    return sigs, n_ok


def content_overlap(texts: Sequence[str], eval_windows: Set[int]) -> int:
    toks: List[str] = []
    for t in texts:
        toks.extend(t.split())
        toks.append("<sys>")
    return len(windows(toks) & eval_windows)


def load_vocab(path: Path) -> Set[str]:
    return set(json.loads(path.read_text(encoding="utf-8"))["vocab"]) | set(SPECIALS)


# --------------------------------------------------------------------------
# main build
# --------------------------------------------------------------------------
def build(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.out_dir)
    (out_dir / "bekerns").mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(args.base, encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    vocab = load_vocab(Path(args.vocab))
    rng = random.Random(args.seed)
    stats: Dict[str, Any] = {"base_rows": len(rows), "seed": args.seed}

    # -- (b1) canonicalise labels --------------------------------------
    changed = verified = failed = files = 0
    verify_idx = {i for i, r in enumerate(rows) if r["domain"] in REAL_STRATA}
    pool = [i for i in range(len(rows)) if i not in verify_idx and rows[i]["domain"] != "neg_control"]
    verify_idx |= set(rng.sample(pool, min(args.verify_sample, len(pool))))
    sys.path.insert(0, str(HERE))
    import recanon_i1 as rc  # noqa: E402
    scratch = Path(tempfile.mkdtemp(prefix="iter16v_", dir=str(out_dir)))
    new_rows: List[Dict[str, Any]] = []
    orig_texts: Dict[int, List[str]] = {}
    for i, r in enumerate(rows):
        r = dict(r)
        texts, new_paths = [], []
        for bp in r["bekerns"]:
            t = Path(bp).read_text(encoding="utf-8")
            files += 1
            c = canon_text(t)
            assert canon_text(c) == c, f"non-idempotent canonicalisation: {bp}"
            if c != t:
                np_ = out_dir / "bekerns" / (Path(r["shard"]).stem if "shard" in r else "x") / Path(bp).name
                np_.parent.mkdir(parents=True, exist_ok=True)
                np_.write_text(c, encoding="utf-8")
                ok = True
                if i in verify_idx and ASER.is_file():
                    ok, _ = rc.verify_equivalence(Path(bp), np_, ASER, scratch, f"{i}_{Path(bp).stem}")
                    verified += 1
                if ok:
                    changed += 1
                    new_paths.append(str(np_).replace("\\", "/"))
                    texts.append(c)
                    continue
                failed += 1
                np_.unlink(missing_ok=True)
            new_paths.append(bp)
            texts.append(t)
        r["bekerns"] = new_paths
        r["group"] = group_id(texts)
        r["bekern_canon"] = True
        orig_texts[i] = texts
        new_rows.append(r)
    stats["canon"] = {"files": files, "files_changed": changed, "verified": verified, "verify_failed_fallback": failed}
    before = repeat_stats(new_rows, ITER15_WEIGHTS)

    # -- (b2) cap repeats ------------------------------------------------
    rows2, d_real = cap_groups(new_rows, REAL_STRATA, args.real_cap)
    rows2, d_syn = cap_groups(rows2, SYNTH_STRATA, args.synth_cap)
    stats["cap"] = {"real_cap": args.real_cap, "synth_cap": args.synth_cap,
                    "dropped_real_variants": d_real, "dropped_synth_variants": d_syn}

    # -- (b3) synthetic v0.8 rows ---------------------------------------
    hw = hwsim_rows(Path(args.hwsim_index))
    rows2.extend(hw)
    added = len(hw)
    stats["hwsim_v08_rows_added"] = added

    # -- (b4) filters: OOV, missing, leakage ----------------------------
    sys.path.insert(0, str(HERE))
    import build_iter14_manifest as b14  # noqa: E402
    suite_slugs = b14.load_suite31_hw_slugs()
    ns_idx = b14.load_northstar_eval_index()
    eval_windows, n_gt = build_eval_windows(out_dir)
    final: List[Dict[str, Any]] = []
    drops = collections.Counter()
    max_overlap = collections.Counter()
    leaks: List[Dict[str, Any]] = []
    oov_tokens = path_hits = 0
    for r in rows2:
        if r["domain"] == "neg_control":
            final.append(r)
            continue
        texts = [Path(p).read_text(encoding="utf-8") for p in r["bekerns"]]
        if any(not Path(p).is_file() for p in [r["image"]]):
            drops["missing_image"] += 1
            continue
        toks = {t for tx in texts for t in tx.split()}
        if toks - vocab:
            drops["oov"] += 1
            oov_tokens += len(toks - vocab)
            continue
        hit = b14._match_eval_overlap(r["image"], suite_slugs, ns_idx) or next(
            (h for p in r["bekerns"] if (h := b14._match_eval_overlap(p, suite_slugs, ns_idx))), None)
        if hit:
            drops["eval_slug_overlap"] += 1
            path_hits += 1
            continue
        ov = content_overlap(texts, eval_windows)
        max_overlap[r["domain"]] = max(max_overlap[r["domain"]], ov)
        if ov >= args.leak_windows:
            drops["eval_content_overlap"] += 1
            leaks.append({"image": r["image"], "domain": r["domain"], "windows": ov})
            continue
        final.append(r)
    stats["filters"] = dict(drops)
    stats["leakage_audit"] = {
        "suite31_hw_slugs": len(suite_slugs), "northstar_pages": ns_idx["n_pages"],
        "eval_gt_bekern_files": n_gt, "window_tokens": WINDOW, "leak_threshold_windows": args.leak_windows,
        "content_leaks_dropped": len(leaks), "slug_hits_dropped": path_hits,
        "max_shared_windows_per_stratum": dict(max_overlap), "leaks": leaks[:20],
        "gate20_note": "gate20 is a subset of suite31_hw/NorthStar slugs; covered by the same slug+content checks",
    }
    stats["oov_tokens"] = oov_tokens

    # -- (d) stats / weights ---------------------------------------------
    stats["final_rows"] = len(final)
    stats["strata_before_cap_iter15_weights"] = before
    stats["strata_after_iter15_weights"] = repeat_stats(final, ITER15_WEIGHTS)
    prop = propose_weights(final)
    stats["proposed_weights"] = prop
    stats["strata_after_proposed_weights"] = repeat_stats(final, prop)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(args.out) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, args.out)
    sp = Path(args.stats)
    sp.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def hwsim_rows(index: Path) -> List[Dict[str, Any]]:
    """Rows for hw-score-sim v0.8 pages (dedupe by stem, all labels present)."""
    out, seen = [], set()
    if not index.is_file():
        return out
    for line in index.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        labs = e.get("bekerns") or e.get("label_paths") or e.get("labels") or []
        img = e.get("image") or e.get("page") or e.get("png")
        stem = Path(str(img)).stem if img else None
        if not labs or not img or stem in seen:
            continue
        if not Path(img).is_file() or not all(Path(p).is_file() for p in labs):
            continue
        seen.add(stem)
        texts = [canon_text(Path(p).read_text(encoding="utf-8")) for p in labs]
        w = e.get("width"); h = e.get("height")
        if not (w and h):
            from PIL import Image
            with Image.open(img) as im:
                w, h = im.size
        out.append({
            "image": str(img).replace("\\", "/"), "bekerns": [str(p).replace("\\", "/") for p in labs],
            "domain": "synth_hw", "bekern_version": "v2a", "source": "hw_sim_v08_iter16",
            "width": w, "height": h, "shard": "iter16_hwsim_v08", "group": group_id(texts),
            "bekern_canon": True, "slug": e.get("source_slug"), "score": e.get("source_score"), "staff_sp_px": e.get("sp_gt_mean"),
        })
    return out


def merge_hwsim(args: argparse.Namespace) -> Dict[str, Any]:
    """Append hw-sim v0.8 rows to an already built manifest (no re-canonicalisation)."""
    pre = [json.loads(l) for l in open(args.merge_hwsim, encoding="utf-8") if l.strip()]
    pre = [r for r in pre if r.get("source") != "hw_sim_v08_iter16"]
    stats = json.loads(Path(args.merge_stats).read_text(encoding="utf-8"))
    vocab = load_vocab(Path(args.vocab))
    import build_iter14_manifest as b14  # noqa: E402
    suite_slugs = b14.load_suite31_hw_slugs()
    ns_idx = b14.load_northstar_eval_index()
    ew, n_gt = build_eval_windows(Path(args.out_dir))
    drops: collections.Counter = collections.Counter()
    kept = []
    mx = 0
    for r in hwsim_rows(Path(args.hwsim_index)):
        texts = [Path(p).read_text(encoding="utf-8") for p in r["bekerns"]]
        if {t for tx in texts for t in tx.split()} - vocab:
            drops["oov"] += 1
            continue
        if b14._match_eval_overlap(r["image"], suite_slugs, ns_idx) or (
                r.get("slug") and b14._match_eval_overlap(str(r["slug"]), suite_slugs, ns_idx)):
            drops["eval_slug_overlap"] += 1
            continue
        ov = content_overlap(texts, ew)
        mx = max(mx, ov)
        if ov >= args.leak_windows:
            drops["eval_content_overlap"] += 1
            continue
        kept.append(r)
    final = pre + kept
    stats["hwsim_v08"] = {"rows_added": len(kept), "drops": dict(drops), "max_shared_windows": mx}
    stats["final_rows"] = len(final)
    stats["strata_after_iter15_weights"] = repeat_stats(final, ITER15_WEIGHTS)
    prop = propose_weights(final)
    stats["proposed_weights"] = prop
    stats["strata_after_proposed_weights"] = repeat_stats(final, prop)
    tmp = Path(str(args.out) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, args.out)
    Path(args.stats).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=str(DEFAULT_BASE))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--stats", default=str(DEFAULT_OUT).replace(".jsonl", "_stats.json"))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--vocab", default=str(DEFAULT_VOCAB))
    ap.add_argument("--hwsim-index", default=str(DEFAULT_HWSIM_INDEX))
    ap.add_argument("--real-cap", type=int, default=2)
    ap.add_argument("--synth-cap", type=int, default=3)
    ap.add_argument("--verify-sample", type=int, default=1500)
    ap.add_argument("--leak-windows", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--merge-hwsim", default=None, help="already-built manifest to append hw-sim rows to")
    ap.add_argument("--merge-stats", default=None)
    a = ap.parse_args(argv)
    if a.merge_hwsim:
        s = merge_hwsim(a)
        print(json.dumps({k: s[k] for k in ("final_rows", "hwsim_v08", "proposed_weights")}, indent=1))
        return 0
    s = build(a)
    print(json.dumps({k: s[k] for k in ("final_rows", "canon", "cap", "filters", "proposed_weights")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

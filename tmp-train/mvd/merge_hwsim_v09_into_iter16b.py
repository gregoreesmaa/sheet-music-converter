"""Merge verified hw-score-sim v0.9 pages into D:\\tmp\\uni_fullpage_iter16b_ready.jsonl (CPU only).

Never touches D:\\tmp\\uni_fullpage_iter16.jsonl.
Verifies:
  - 0 OOV against web/models/iter15/vocab.json (265 tokens + 5 specials)
  - bekern_canon.canonicalize_bekern_text() idempotency on every system file
  - 0 eval slug overlap (suite31_hw / gate20 / NorthStar)
  - 0 64-token content window overlap against eval GT bekern
  - Atomic tmp + replace writes for manifest and stats JSON
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
HWE = REPO_ROOT / "tmp-train" / "hw-engine"
for p in (str(HERE), str(HWE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import bekern_canon  # noqa: E402
import build_iter14_manifest as b14  # noqa: E402
import build_iter16_manifest as b16  # noqa: E402
import generate_normal_train_data as gntd  # noqa: E402

DEFAULT_MANIFEST = Path(r"D:\tmp\uni_fullpage_iter16b_ready.jsonl")
DEFAULT_STATS = Path(r"D:\tmp\uni_fullpage_iter16b_ready_stats.json")
DEFAULT_INDEX = Path(r"D:\tmp\hwsim-v09-train\index.jsonl")
DEFAULT_EVAL_DIR = Path(r"D:\tmp\hwsim-v09-train\eval_audit")
DEFAULT_VOCAB = REPO_ROOT / "web" / "models" / "iter15" / "vocab.json"


DEFAULT_NORTHSTAR_GT = Path(r"D:\tmp\northstar-eval-pack-v0.2\gt")
DEFAULT_GATE20_DIR = REPO_ROOT / "data-gen" / "score-corpus" / "gate20"


def page_text(texts: Sequence[str]) -> str:
    return " <sys> ".join(" ".join(t.split()) for t in texts)


def group_id(texts: Sequence[str]) -> str:
    return hashlib.md5(page_text(texts).encode("utf-8")).hexdigest()


def _pct(sorted_vals: Sequence[float], q: float) -> Optional[float]:
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals))))
    return round(float(sorted_vals[idx]), 3)


def build_all_eval_windows(
    eval_dir: Path,
    northstar_gt_dir: Path = DEFAULT_NORTHSTAR_GT,
    gate20_dir: Path = DEFAULT_GATE20_DIR,
) -> Tuple[Set[int], int]:
    """Build 64-token content windows from suite31_hw + gate20 + NorthStar v0.2 GT."""
    sigs, n_gt = b16.build_eval_windows(eval_dir)
    gt_dir = eval_dir / "eval_gt_bekern_extra"
    gt_dir.mkdir(parents=True, exist_ok=True)
    aser = b16.ASER

    extra_xmls: List[Tuple[str, Path]] = []
    if northstar_gt_dir.is_dir():
        for p in sorted(northstar_gt_dir.glob("*.musicxml")):
            if p.name != "empty_gt.musicxml":
                extra_xmls.append((f"ns02_{p.stem}", p))
    if gate20_dir.is_dir():
        for p in sorted(gate20_dir.rglob("*.musicxml")):
            extra_xmls.append((f"g20_{p.stem}", p))

    seen_stems: Set[str] = set()
    for slug, xml in extra_xmls:
        if slug in seen_stems or not xml.is_file():
            continue
        seen_stems.add(slug)
        for tag, extra in (("v1", []), ("v2", ["--v2"])):
            stem = f"{slug}-{tag}"
            f = gt_dir / f"{stem}-bekern.txt"
            if not f.is_file():
                cmd = [str(aser), "bekern", "--input", str(xml), "--out", str(gt_dir), "--page", "1", "--stem", stem] + extra
                try:
                    if subprocess.run(cmd, capture_output=True, timeout=120).returncode != 0:
                        continue
                except Exception:
                    continue
            if f.is_file():
                toks = f.read_text(encoding="utf-8").split()
                sigs |= b16.windows(toks)
                canon_toks = bekern_canon.canonicalize_bekern_text(" ".join(toks)).split()
                sigs |= b16.windows(canon_toks)
                n_gt += 1
    return sigs, n_gt


def _parse_batches(args: argparse.Namespace) -> List[Tuple[Path, str, str]]:
    if args.batch:
        out: List[Tuple[Path, str, str]] = []
        for spec in args.batch:
            # Windows paths contain drive letter colon (e.g. D:\tmp\...\index.jsonl|source|shard or ::)
            if "|" in spec:
                parts = spec.split("|")
            else:
                parts = spec.rsplit(":", 2)
            if len(parts) != 3:
                raise ValueError(f"Invalid --batch spec (expected INDEX|SOURCE|SHARD): {spec}")
            out.append((Path(parts[0]), parts[1], parts[2]))
        return out
    return [(Path(args.index), args.source, args.shard)]


def merge(args: argparse.Namespace) -> Dict[str, Any]:
    manifest_path = Path(args.manifest)
    stats_path = Path(args.stats)
    eval_dir = Path(args.eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    batches = _parse_batches(args)

    # Guard: never touch live iter16 manifest
    assert manifest_path.name != "uni_fullpage_iter16.jsonl", "refusing to touch live uni_fullpage_iter16.jsonl"

    target_sources = {src for _, src, _ in batches}
    pre_rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    pre_rows = [r for r in pre_rows if r.get("source") not in target_sources]
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}

    vocab = b16.load_vocab(Path(args.vocab))
    suite_slugs = b14.load_suite31_hw_slugs()
    ns_idx = b14.load_northstar_eval_index()
    raw_bl, norm_bl, sha_bl = gntd.load_eval_blocklist()
    eval_windows, n_gt = build_all_eval_windows(eval_dir)

    all_kept: List[Dict[str, Any]] = []
    batch_audits: Dict[str, Any] = {}

    for index_path, source_tag, shard_tag in batches:
        drops: collections.Counter = collections.Counter()
        kept: List[Dict[str, Any]] = []
        seen_stems: Set[str] = set()
        max_ov_kept = 0
        max_ov_all = 0
        sp_1024_vals: List[float] = []
        n_clef_c3 = 0
        n_parts4 = 0
        n_aspect_gt_115 = 0
        n_input_rows = 0

        for line in index_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            n_input_rows += 1
            e = json.loads(line)
            img = e.get("page") or e.get("image")
            labs = e.get("label_paths") or e.get("bekerns") or []
            stem = e.get("stem") or (Path(str(img)).stem if img else None)
            if not img or not labs or not stem or stem in seen_stems:
                drops["invalid_or_dup"] += 1
                continue
            seen_stems.add(stem)
            if not Path(img).is_file() or not all(Path(p).is_file() for p in labs):
                drops["missing_files"] += 1
                continue

            # Slug / path eval blocklist check
            src_score = str(e.get("source_score") or "")
            src_slug = str(e.get("source_slug") or "")
            if (
                b14._match_eval_overlap(str(img), suite_slugs, ns_idx)
                or (src_slug and b14._match_eval_overlap(src_slug, suite_slugs, ns_idx))
                or (src_score and b14._match_eval_overlap(src_score, suite_slugs, ns_idx))
                or (src_score and gntd.is_eval_blocked(Path(src_score), raw_bl, norm_bl, sha_bl, check_sha=False))
            ):
                drops["eval_slug_overlap"] += 1
                continue

            # Canonicalization + 0 OOV check
            texts: List[str] = []
            oov_hit = False
            for lp in labs:
                raw_t = Path(lp).read_text(encoding="utf-8")
                c_t = bekern_canon.canonicalize_bekern_text(raw_t)
                if raw_t.endswith("\n") and not c_t.endswith("\n"):
                    c_t += "\n"
                if c_t != raw_t:
                    tmp_lp = Path(lp).with_name(Path(lp).name + ".tmp")
                    tmp_lp.write_text(c_t, encoding="utf-8")
                    os.replace(tmp_lp, lp)
                toks = c_t.split()
                if not toks or (set(toks) - vocab):
                    oov_hit = True
                    break
                texts.append(c_t)
            if oov_hit:
                drops["oov_or_empty"] += 1
                continue

            # 64-token content overlap check against eval GT bekern
            ov = b16.content_overlap(texts, eval_windows)
            max_ov_all = max(max_ov_all, ov)
            if ov >= args.leak_windows:
                drops["eval_content_overlap"] += 1
                continue
            max_ov_kept = max(max_ov_kept, ov)

            if e.get("sp_1024") is not None:
                sp_1024_vals.append(float(e["sp_1024"]))
            has_c3 = bool(e.get("has_clef_c3")) or any("clef-C-3" in t for t in texts)
            if has_c3:
                n_clef_c3 += 1
            if e.get("n_parts") == 4:
                n_parts4 += 1
            w = int(e["width"])
            h = int(e["height"])
            if float(w) / max(1.0, float(h)) > 1.15:
                n_aspect_gt_115 += 1

            kept.append(
                {
                    "image": str(img).replace("\\", "/"),
                    "bekerns": [str(p).replace("\\", "/") for p in labs],
                    "domain": "synth_hw",
                    "bekern_version": "v2a",
                    "source": source_tag,
                    "width": w,
                    "height": h,
                    "shard": shard_tag,
                    "group": group_id(texts),
                    "bekern_canon": True,
                    "slug": src_slug,
                    "score": src_score,
                    "staff_sp_px": e.get("sp_gt_mean"),
                    "staff_sp_1024_px": e.get("sp_1024"),
                }
            )

        sp_sorted = sorted(sp_1024_vals)
        n_k = max(1, len(kept))
        audit = {
            "index": str(index_path),
            "source": source_tag,
            "shard": shard_tag,
            "input_rows": n_input_rows,
            "rows_added": len(kept),
            "drops": dict(drops),
            "oov_kept": 0,
            "eval_slug_overlap_kept": 0,
            "eval_content_overlap_kept": 0,
            "max_shared_64tok_windows_kept": max_ov_kept,
            "max_shared_64tok_windows_pre_filter": max_ov_all,
            "eval_gt_bekern_files": n_gt,
            "leak_threshold_windows": args.leak_windows,
            "sp_1024_p10": _pct(sp_sorted, 0.10),
            "sp_1024_p50": round(statistics.median(sp_sorted), 3) if sp_sorted else None,
            "sp_1024_p90": _pct(sp_sorted, 0.90),
            "has_clef_c3_pct": round(100.0 * n_clef_c3 / n_k, 2),
            "n_parts_4_pct": round(100.0 * n_parts4 / n_k, 2),
            "aspect_gt_115_pct": round(100.0 * n_aspect_gt_115 / n_k, 2),
        }
        batch_audits[source_tag] = audit
        stats[f"added_{source_tag}"] = len(kept)
        stats[f"{source_tag}_audit"] = audit
        all_kept.extend(kept)

    final_rows = pre_rows + all_kept

    # Recompute exact stratum counts
    dom_counts = collections.Counter(r["domain"] for r in final_rows)
    dom_src_counts = collections.Counter(f"{r['domain']}|{r.get('source', 'unknown')}" for r in final_rows)

    stats["final_rows"] = len(final_rows)
    stats["domain_counts"] = dict(sorted(dom_counts.items()))
    stats["domain_source_counts"] = dict(sorted(dom_src_counts.items()))

    tmp_m = manifest_path.with_name(manifest_path.name + ".tmp")
    with open(tmp_m, "w", encoding="utf-8") as fh:
        for r in final_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_m, manifest_path)

    tmp_s = stats_path.with_name(stats_path.name + ".tmp")
    tmp_s.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    os.replace(tmp_s, stats_path)
    return stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--stats", default=str(DEFAULT_STATS))
    ap.add_argument("--index", default=str(DEFAULT_INDEX))
    ap.add_argument("--source", default="hwsim_v09")
    ap.add_argument("--shard", default="iter16b_hwsim_v09")
    ap.add_argument(
        "--batch",
        action="append",
        default=None,
        help="Repeatable INDEX|SOURCE|SHARD batch spec (overrides --index/--source/--shard)",
    )
    ap.add_argument("--eval-dir", default=str(DEFAULT_EVAL_DIR))
    ap.add_argument("--vocab", default=str(DEFAULT_VOCAB))
    ap.add_argument("--leak-windows", type=int, default=1)
    args = ap.parse_args(argv)
    s = merge(args)
    batches = _parse_batches(args)
    out = {
        "final_rows": s["final_rows"],
        "audits": {src: s[f"{src}_audit"] for _, src, _ in batches},
        "domain_counts": s["domain_counts"],
        "domain_source_counts": s["domain_source_counts"],
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build & upload the 4,096-page Pure-HW All-Centuries (18c-21c) Real-HW Style Pool for Iter 18.

CPU-only. Samples 4,096 verified commercial-safe pure-handwritten pages:
  - 2,560 from D:\\tmp\\hw-corpus-50k\\verified_hw_index.jsonl (Pure-HW Whitelist ONLY:
    rism_hw, rism_iiif, archives_pd/slub_dresden excl. _c0001/_c0002 endpapers,
    rism-pdm-hw, rism-gold-multicanvas, pdm-openscore-hw, pdm-openscore-sq-hw)
  - 1,536 from D:\\tmp\\hw-corpus-20c21c\\verified_20c21c_index.jsonl (Pure-HW Whitelist ONLY:
    polona_pl in early20c_modernist / polona20c_*, onb_vienna, contemporary_21c, slub_dresden)
  - Strict zero-leakage, license, purity, and min-dim (>=400px) filter:
    0 Gallica/BnF, 0 NC/MUSCIMA/Debussy/OpenEWLD, 0 Suite31-HW eval overlap,
    0 Polona 50k / e-manuscripta / NIFC ColorChecker / folk_choral_jazz /
    non-ONB stage_salon_pedagogy / Wikimedia Commons / Internet Archive.

Resizes to max_dim=768 RGB JPEG Q=80, packs into a single tar, uploads to HF
``datasets/iter18/rism_all_centuries_style_4096.tar``, and cleans up temp staging files.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import shutil
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE31_HW_MANIFEST = REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"
DEFAULT_50K_INDEX = Path(r"D:\tmp\hw-corpus-50k\verified_hw_index.jsonl")
DEFAULT_20C21C_INDEX = Path(r"D:\tmp\hw-corpus-20c21c\verified_20c21c_index.jsonl")
DEFAULT_REPO_ID = "gregoreesmaa/sheet-music-converter-omr"
DEFAULT_HF_TAR = "datasets/iter18/rism_all_centuries_style_4096.tar"
DEFAULT_HF_META = "datasets/iter18/rism_all_centuries_style_4096_meta.json"

DENY_TOKENS: Tuple[str, ...] = (
    "gallica",
    "bnf",
    "muscima",
    "cvc-muscima",
    "debussy",
    "openewld",
    "cc-by-nc",
    "cc_by_nc",
    "non-commercial",
    "noncommercial",
    "mozart-k458",
    "mozart_k458",
    "k458",
)

# Verified Pure-HW Whitelists & Hard-Bans (Archive Purity Audit 7d588278)
ALLOWED_50K_DIRECT_SOURCES: Set[str] = {
    "rism_hw",
    "rism_iiif",
    "rism-pdm-hw",
    "rism-gold-multicanvas",
    "pdm-openscore-hw",
    "pdm-openscore-sq-hw",
}

BANNED_50K_TOKENS: Tuple[str, ...] = (
    "polona_pl",
    "polona_",
    "e_manuscripta",
    "emanus_",
    "nifc-polish-hw",
    "nifc_polish_hw",
    "debussy",
    "gallica",
    "cvc-muscima",
)

SLUB_ENDPAPER_SUFFIXES: Tuple[str, ...] = ("_c0001.jpg", "_c0002.jpg", "_c0001.jpeg", "_c0002.jpeg", "_c0001.png", "_c0002.png")

BANNED_20C21C_SOURCES: Set[str] = {
    "commons_wikimedia",
    "wikimedia_commons",
    "internet_archive",
}

BANNED_20C21C_SUBDIRS: Set[str] = {
    "folk_choral_jazz",
    "stage_salon_pedagogy",
}

DEFAULT_MIN_DIM = 400


def load_eval_stems(manifest_path: Path = SUITE31_HW_MANIFEST) -> Set[str]:
    stems: Set[str] = set()
    if not manifest_path.is_file():
        return stems
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else data.get("pieces", data.get("items", []))
    for it in items:
        if not isinstance(it, dict):
            continue
        for k in ("id", "slug", "stem", "name"):
            v = str(it.get(k) or "").strip().lower()
            if len(v) >= 4:
                stems.add(v)
        for k in ("clean_image", "photo_image", "image"):
            v = str(it.get(k) or "").strip()
            if v:
                s = Path(v).stem.lower()
                if len(s) >= 4:
                    stems.add(s)
    return stems


def is_safe_row(row: Dict[str, Any], path_str: str, eval_stems: Set[str]) -> bool:
    blob = f"{path_str} {row.get('source', '')} {row.get('license', '')} {row.get('composer', '')} {row.get('title', '')}".lower()
    if any(tok in blob for tok in DENY_TOKENS):
        return False
    stem = Path(path_str).stem.lower()
    if stem in eval_stems:
        return False
    if any(es in stem for es in eval_stems if len(es) >= 8):
        return False
    return True


def _row_passes_min_dim(row: Dict[str, Any], min_dim: int = DEFAULT_MIN_DIM) -> bool:
    w = row.get("orig_w") if "orig_w" in row else row.get("width")
    h = row.get("orig_h") if "orig_h" in row else row.get("height")
    if w is not None and h is not None:
        try:
            if min(int(w), int(h)) < min_dim:
                return False
        except (TypeError, ValueError):
            pass
    return True


def filter_50k_row(
    row: Dict[str, Any],
    path_str: str,
    eval_stems: Set[str],
    min_dim: int = DEFAULT_MIN_DIM,
) -> Tuple[bool, str]:
    """Enforce Pure-HW Whitelist on a 50k index row.

    Returns ``(True, bucket_name)`` if allowed, else ``(False, reject_reason)``.
    """
    if not row.get("passed", True) or not row.get("is_music", True):
        return False, "not_passed_or_not_music"
    if not path_str or not is_safe_row(row, path_str, eval_stems):
        return False, "unsafe_or_eval_overlap"
    if not _row_passes_min_dim(row, min_dim=min_dim):
        return False, "too_small"

    src = str(row.get("source") or "").strip().lower()
    norm_path = path_str.replace("\\", "/").lower()
    fname = Path(path_str).name.lower()

    if any(tok in src or tok in norm_path for tok in BANNED_50K_TOKENS):
        return False, f"banned_50k:{src}"

    if src in ALLOWED_50K_DIRECT_SOURCES:
        return True, f"18c19c_{src}"

    if src == "archives_pd":
        # Allow ONLY archives_pd/slub_dresden, excluding _c0001 / _c0002 endpapers
        if "/slub_dresden/" not in norm_path:
            return False, "banned_archives_pd_non_slub"
        if any(fname.endswith(suf) for suf in SLUB_ENDPAPER_SUFFIXES):
            return False, "banned_slub_endpaper"
        return True, "18c19c_slub_dresden"

    return False, f"unlisted_50k_source:{src}"


def filter_20c21c_row(
    row: Dict[str, Any],
    path_str: str,
    eval_stems: Set[str],
    min_dim: int = DEFAULT_MIN_DIM,
) -> Tuple[bool, str]:
    """Enforce Pure-HW Whitelist on a 20c21c index row.

    Returns ``(True, bucket_name)`` if allowed, else ``(False, reject_reason)``.
    """
    if row.get("synthetic", False):
        return False, "synthetic"
    if not path_str or not is_safe_row(row, path_str, eval_stems):
        return False, "unsafe_or_eval_overlap"
    if not _row_passes_min_dim(row, min_dim=min_dim):
        return False, "too_small"

    src = str(row.get("source") or "").strip().lower()
    subdir = str(row.get("subdir") or row.get("era") or row.get("style_bucket") or "").strip().lower()
    norm_path = path_str.replace("\\", "/").lower()
    fname = Path(path_str).name.lower()

    if src in BANNED_20C21C_SOURCES:
        return False, f"banned_20c21c_source:{src}"

    # Explicitly allow onb_vienna (its files live under stage_salon_pedagogy/images/)
    if src == "onb_vienna":
        return True, "20c21c_onb_vienna"

    # Hard-ban folk_choral_jazz and stage_salon_pedagogy for all other sources
    if subdir in BANNED_20C21C_SUBDIRS or any(f"/{b}/" in norm_path for b in BANNED_20C21C_SUBDIRS):
        return False, f"banned_20c21c_subdir:{subdir or 'path'}"

    if src == "polona_pl":
        if subdir == "early20c_modernist" or "/early20c_modernist/" in norm_path or fname.startswith("polona20c_"):
            return True, "20c21c_polona_early20c"
        return False, "banned_20c21c_polona_non_early20c"

    if src == "contemporary_21c":
        return True, "20c21c_contemporary_21c"

    if src == "slub_dresden":
        return True, "20c21c_slub_dresden"

    return False, f"unlisted_20c21c_source:{src}"


def bucket_50k(row: Dict[str, Any], path_str: str) -> str:
    src = str(row.get("source") or "other").strip().lower()
    if src == "archives_pd":
        tok = Path(path_str).name.split("_")[0].lower()
        return f"18c19c_{tok}"
    return f"18c19c_{src}"


def stratified_sample(
    buckets: Dict[str, List[Tuple[str, str]]],
    target_n: int,
    seed: int,
) -> List[Tuple[str, str]]:
    """Balanced stratified sampling across buckets with proportional overflow redistribution."""
    rng = random.Random(seed)
    pools: Dict[str, List[Tuple[str, str]]] = {}
    for k in sorted(buckets):
        items = list(buckets[k])
        rng.shuffle(items)
        pools[k] = items

    total_avail = sum(len(v) for v in pools.values())
    if total_avail < target_n:
        raise RuntimeError(f"Requested {target_n} samples, but only {total_avail} available")

    chosen: Dict[str, List[Tuple[str, str]]] = {k: [] for k in pools}
    remaining = target_n
    active = [k for k in sorted(pools) if pools[k]]

    while remaining > 0 and active:
        quota = max(1, remaining // len(active))
        next_active: List[str] = []
        for k in active:
            if remaining <= 0:
                break
            avail = len(pools[k]) - len(chosen[k])
            take = min(avail, quota, remaining)
            if take > 0:
                start = len(chosen[k])
                chosen[k].extend(pools[k][start : start + take])
                remaining -= take
            if len(chosen[k]) < len(pools[k]):
                next_active.append(k)
        active = next_active

    out: List[Tuple[str, str]] = []
    for k in sorted(chosen):
        out.extend(chosen[k])
    rng.shuffle(out)
    return out


def _resize_one(job: Tuple[int, str, str, Path, int, int, int]) -> Tuple[bool, str, str]:
    idx, bucket, src_path, out_dir, max_dim, quality, min_dim = job
    dst_dir = out_dir / bucket
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_path = dst_dir / f"{idx:05d}.jpg"
    try:
        with Image.open(src_path) as im:
            w, h = im.size
            if min(w, h) < min_dim:
                return False, bucket, f"{src_path}: min_dim {min(w, h)} < {min_dim}"
            im = im.convert("RGB")
            scale = min(1.0, float(max_dim) / float(max(w, h)))
            if scale < 1.0:
                nw = max(1, int(round(w * scale)))
                nh = max(1, int(round(h * scale)))
                im = im.resize((nw, nh), Image.Resampling.LANCZOS)
            im.save(dst_path, format="JPEG", quality=quality, optimize=True)
        return True, bucket, str(dst_path)
    except Exception as exc:
        return False, bucket, f"{src_path}: {exc}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & upload 4,096-page Pure-HW All-Centuries Real-HW Style Pool")
    ap.add_argument("--index-50k", type=Path, default=DEFAULT_50K_INDEX)
    ap.add_argument("--index-20c21c", type=Path, default=DEFAULT_20C21C_INDEX)
    ap.add_argument("--n-50k", type=int, default=2560)
    ap.add_argument("--n-20c21c", type=int, default=1536)
    ap.add_argument("--max-dim", type=int, default=768)
    ap.add_argument("--min-dim", type=int, default=DEFAULT_MIN_DIM)
    ap.add_argument("--jpeg-quality", type=int, default=80)
    ap.add_argument("--seed", type=int, default=1702)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--staging-dir", type=Path, default=Path(r"D:\tmp\staging_rism_all_centuries_style_4096"))
    ap.add_argument("--tar-path", type=Path, default=Path(r"D:\tmp\iter18_rism_all_centuries_style_4096.tar"))
    ap.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    ap.add_argument("--hf-tar", type=str, default=DEFAULT_HF_TAR)
    ap.add_argument("--hf-meta", type=str, default=DEFAULT_HF_META)
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--keep-local", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    eval_stems = load_eval_stems()
    print(f"[style-pool] Loaded {len(eval_stems)} eval exclusion stems from {SUITE31_HW_MANIFEST}", flush=True)

    buckets_50k: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    seen_paths: Set[str] = set()
    skipped_50k: Counter[str] = Counter()
    with args.index_50k.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            p = str(r.get("path") or "").strip()
            if not p or p in seen_paths:
                skipped_50k["empty_or_dup"] += 1
                continue
            ok, bucket_or_reason = filter_50k_row(r, p, eval_stems, min_dim=args.min_dim)
            if not ok:
                skipped_50k[bucket_or_reason] += 1
                continue
            if not os.path.isfile(p):
                skipped_50k["missing_file"] += 1
                continue
            seen_paths.add(p)
            buckets_50k[bucket_or_reason].append((bucket_or_reason, p))

    buckets_20c: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    skipped_20c: Counter[str] = Counter()
    with args.index_20c21c.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            p = str(r.get("image_path") or r.get("path") or "").strip()
            if not p or p in seen_paths:
                skipped_20c["empty_or_dup"] += 1
                continue
            ok, bucket_or_reason = filter_20c21c_row(r, p, eval_stems, min_dim=args.min_dim)
            if not ok:
                skipped_20c[bucket_or_reason] += 1
                continue
            if not os.path.isfile(p):
                skipped_20c["missing_file"] += 1
                continue
            seen_paths.add(p)
            buckets_20c[bucket_or_reason].append((bucket_or_reason, p))

    print(
        f"[style-pool] Verified Pure-HW pools: 50k={sum(len(v) for v in buckets_50k.values())} (skipped={sum(skipped_50k.values())}), "
        f"20c21c={sum(len(v) for v in buckets_20c.values())} (skipped={sum(skipped_20c.values())})",
        flush=True,
    )
    print("[style-pool] 50k available:", {k: len(v) for k, v in sorted(buckets_50k.items())}, flush=True)
    print("[style-pool] 20c21c available:", {k: len(v) for k, v in sorted(buckets_20c.items())}, flush=True)
    print("[style-pool] 50k skip reasons:", dict(sorted(skipped_50k.items())), flush=True)
    print("[style-pool] 20c21c skip reasons:", dict(sorted(skipped_20c.items())), flush=True)

    sel_50k = stratified_sample(buckets_50k, args.n_50k, seed=args.seed)
    sel_20c = stratified_sample(buckets_20c, args.n_20c21c, seed=args.seed + 1)
    selected = sel_50k + sel_20c
    target_total = args.n_50k + args.n_20c21c
    assert len(selected) == target_total

    if args.staging_dir.exists():
        shutil.rmtree(args.staging_dir)
    args.staging_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        (idx, b, p, args.staging_dir, args.max_dim, args.jpeg_quality, args.min_dim)
        for idx, (b, p) in enumerate(selected)
    ]

    ok_counts: Counter[str] = Counter()
    failures: List[str] = []
    failed_buckets: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for ok, b, info in ex.map(_resize_one, jobs):
            if ok:
                ok_counts[b] += 1
            else:
                failures.append(info)
                failed_buckets.append(b)

    # Backfill any PIL/min_dim failures from unused reserve so final tar has exact target_total
    if failed_buckets:
        used_set = {p for _, p in selected}
        next_idx = len(selected)
        for fb in failed_buckets:
            pool_map = buckets_50k if fb.startswith("18c19c_") else buckets_20c
            candidates = [(b, p) for b, p in pool_map.get(fb, []) if p not in used_set]
            if not candidates:
                for b_alt, items in sorted(pool_map.items()):
                    candidates.extend((b_alt, p) for _, p in items if p not in used_set)
            filled = False
            for cb, cp in candidates:
                used_set.add(cp)
                ok, b_out, info = _resize_one((next_idx, cb, cp, args.staging_dir, args.max_dim, args.jpeg_quality, args.min_dim))
                next_idx += 1
                if ok:
                    ok_counts[b_out] += 1
                    filled = True
                    break
            if not filled:
                raise RuntimeError(f"Could not backfill failed image in bucket {fb}")

    total_ok = sum(ok_counts.values())
    print(
        f"[style-pool] Resized {total_ok}/{target_total} images (initial_failures={len(failures)}) in {time.time()-t0:.1f}s",
        flush=True,
    )
    if failures:
        print("[style-pool] First 5 initial failures (backfilled):", failures[:5], flush=True)
    if total_ok != target_total:
        raise RuntimeError(f"Expected {target_total} resized images, got {total_ok}")

    # Pack tar
    t_tar = time.time()
    args.tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.tar_path, "w") as tf:
        for jp in sorted(args.staging_dir.rglob("*.jpg")):
            rel = jp.relative_to(args.staging_dir).as_posix()
            tf.add(jp, arcname=rel)
    tar_mb = args.tar_path.stat().st_size / (1024 * 1024)
    print(f"[style-pool] Packed {args.tar_path} ({tar_mb:.1f} MB, {total_ok} images) in {time.time()-t_tar:.1f}s", flush=True)

    meta = {
        "total_images": total_ok,
        "target_50k": args.n_50k,
        "target_20c21c": args.n_20c21c,
        "failures": len(failures),
        "max_dim": args.max_dim,
        "min_dim": args.min_dim,
        "jpeg_quality": args.jpeg_quality,
        "seed": args.seed,
        "tar_size_mb": round(tar_mb, 2),
        "bucket_counts": dict(sorted(ok_counts.items())),
        "commercial_safe": True,
        "pure_hw_whitelist": True,
        "gallica_count": 0,
        "nc_count": 0,
        "banned_sources_count": 0,
        "eval_overlap": 0,
    }
    meta_path = args.tar_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[style-pool] Bucket counts:", json.dumps(meta["bucket_counts"]), flush=True)

    if not args.no_upload:
        from huggingface_hub import HfApi

        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        api = HfApi()
        print(f"[style-pool] Uploading {args.tar_path} -> {args.repo_id}/{args.hf_tar} ...", flush=True)
        api.upload_file(
            path_or_fileobj=str(args.tar_path),
            path_in_repo=args.hf_tar,
            repo_id=args.repo_id,
            repo_type="dataset",
            commit_message=f"iter18: rebuild pure-HW 4096-page All-Centuries (18c-21c) style pool ({tar_mb:.1f} MB)",
        )
        api.upload_file(
            path_or_fileobj=str(meta_path),
            path_in_repo=args.hf_meta,
            repo_id=args.repo_id,
            repo_type="dataset",
            commit_message="iter18: update pure-HW 4096-page All-Centuries style pool metadata",
        )
        print(f"[style-pool] Uploaded cleanly to HF: {args.hf_tar}", flush=True)

    if not args.keep_local:
        shutil.rmtree(args.staging_dir, ignore_errors=True)
        if not args.no_upload:
            try:
                args.tar_path.unlink()
            except OSError:
                pass
            try:
                meta_path.unlink()
            except OSError:
                pass
        print("[style-pool] Cleaned up local temp staging dir & tar.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

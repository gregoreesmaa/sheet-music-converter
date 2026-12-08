#!/usr/bin/env python3
"""Pack iter29 delta tar shards + Colab-path JSONL and upload to HF Private Hub.

Reuses existing Colab paths from:
  - /content/data/iter25       (via iter27 1:1 local<->colab map)
  - /content/data/iter26_delta (via iter27 1:1 local<->colab map)
  - /content/data/iter27_delta (via iter27 1:1 local<->colab map)
  - /content/data/iter28_delta (via iter28 verified unique-key map, ONLY when bekerns unchanged!)

Any row with new image OR newly scrubbed bekerns (e.g. iter29_scrubbed_bekerns)
is packed into uncompressed `shards/iter29_delta_shard_XX.tar` mapped to
`/content/data/iter29_delta/...`. Single-core, zero multiprocessing, zero C:\\ writes.
"""
from __future__ import annotations

import argparse
import json
import os
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["TMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TEMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TMPDIR"] = r"D:\tmp\rerender_full\tmp"

HF_REPO_ID = "gregoreesmaa/sheet-music-converter-omr"
HF_ITER27_COLAB_PATH = "datasets/iter27_delta_shards/uni_fullpage_iter27_colab.jsonl"
HF_ITER28_COLAB_PATH = "datasets/iter28_delta_shards/uni_fullpage_iter28_colab.jsonl"
HF_ITER29_DEST_PREFIX = "datasets/iter29_delta_shards"


def _norm_key(p: str) -> str:
    return p.strip().replace("\\", "/").lower()


def _extract_beks(row: Dict[str, Any]) -> List[str]:
    for k in ("bekerns", "bekern_paths", "bekern_files"):
        v = row.get(k)
        if isinstance(v, list) and v:
            return [str(x) for x in v]
    return []


def _iter28_match_key(r: Dict[str, Any]) -> Tuple[Any, ...]:
    xr = r.get("xml_ref") if isinstance(r.get("xml_ref"), dict) else {}
    return (
        str(r.get("domain") or ""),
        str(r.get("source_id") or ""),
        str(r.get("group") or ""),
        str(r.get("capture") or ""),
        str(r.get("era") or ""),
        int(r.get("width") or 0),
        int(r.get("height") or 0),
        len(_extract_beks(r)),
        str(xr.get("page") or ""),
        str(xr.get("measures") or ""),
    )


def build_reuse_maps(
    iter27_local_path: Path,
    iter27_colab_path: Path,
    iter28_local_path: Optional[Path] = None,
    iter28_colab_path: Optional[Path] = None,
) -> Tuple[Dict[Tuple[str, Tuple[str, ...]], Tuple[str, List[str]]], Dict[Tuple[str, Tuple[str, ...]], Tuple[str, List[str]]]]:
    """Build exact (norm_img, norm_beks) -> (colab_img, colab_beks) reuse maps for iter27 and iter28_delta."""
    # 1. Exact 1:1 map from iter27 local <-> iter27 colab
    loc27 = [l for l in iter27_local_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    col27 = [l for l in iter27_colab_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(loc27) != len(col27):
        raise ValueError(f"iter27 line mismatch: local={len(loc27)} vs colab={len(col27)}")
    map27: Dict[Tuple[str, Tuple[str, ...]], Tuple[str, List[str]]] = {}
    for ll, cl in zip(loc27, col27):
        lr = json.loads(ll)
        cr = json.loads(cl)
        lk = _norm_key(str(lr.get("image") or ""))
        lb = tuple(_norm_key(b) for b in _extract_beks(lr))
        if lk:
            map27[(lk, lb)] = (str(cr.get("image") or ""), _extract_beks(cr))

    # 2. Safe unique-key reuse map for iter28_delta rows (only where key is 100% unique in both local & colab!)
    map28: Dict[Tuple[str, Tuple[str, ...]], Tuple[str, List[str]]] = {}
    if iter28_local_path and iter28_colab_path and iter28_local_path.is_file() and iter28_colab_path.is_file():
        loc28_rows = [json.loads(l) for l in iter28_local_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        col28_rows = [json.loads(l) for l in iter28_colab_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        # Index only iter28_delta colab rows with strictly unique match keys
        col_by_k: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
        for cr in col28_rows:
            if str(cr.get("image") or "").startswith("/content/data/iter28_delta/"):
                col_by_k.setdefault(_iter28_match_key(cr), []).append(cr)
        loc_by_k: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
        for lr in loc28_rows:
            lk = _norm_key(str(lr.get("image") or ""))
            lb = tuple(_norm_key(b) for b in _extract_beks(lr))
            if (lk, lb) not in map27:
                loc_by_k.setdefault(_iter28_match_key(lr), []).append(lr)
        for k, llist in loc_by_k.items():
            clist = col_by_k.get(k)
            if len(llist) == 1 and clist and len(clist) == 1:
                lr, cr = llist[0], clist[0]
                lk = _norm_key(str(lr.get("image") or ""))
                lb = tuple(_norm_key(b) for b in _extract_beks(lr))
                map28[(lk, lb)] = (str(cr.get("image") or ""), _extract_beks(cr))
    return map27, map28


def pack_iter29_delta(
    *,
    iter29_manifest_path: Path,
    iter27_local_path: Path,
    iter27_colab_path: Path,
    iter28_local_path: Optional[Path],
    iter28_colab_path: Optional[Path],
    out_dir: Path,
    shard_size: int = 2000,
    colab_delta_root: str = "/content/data/iter29_delta",
) -> Dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    for old_tar in shards_dir.glob("iter29_delta_shard_*.tar"):
        old_tar.unlink()

    map27, map28 = build_reuse_maps(
        iter27_local_path, iter27_colab_path, iter28_local_path, iter28_colab_path
    )
    rows_29 = [
        json.loads(l)
        for l in iter29_manifest_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    reused_idxs: Dict[int, Tuple[str, List[str]]] = {}
    delta_indices: List[int] = []
    for idx, r in enumerate(rows_29):
        lk = _norm_key(str(r.get("image") or ""))
        lb = tuple(_norm_key(b) for b in _extract_beks(r))
        # Never reuse if bekerns were scrubbed for iter29!
        if any("iter29_scrubbed_bekerns" in b for b in lb):
            delta_indices.append(idx)
        elif (lk, lb) in map27:
            reused_idxs[idx] = map27[(lk, lb)]
        elif (lk, lb) in map28:
            reused_idxs[idx] = map28[(lk, lb)]
        else:
            delta_indices.append(idx)

    delta_colab_map: Dict[int, Tuple[str, List[str]]] = {}
    shard_infos: List[Dict[str, Any]] = []
    n_delta = len(delta_indices)
    n_shards = (n_delta + shard_size - 1) // shard_size if n_delta > 0 else 0
    delta_root_clean = colab_delta_root.rstrip("/")

    for s_idx in range(n_shards):
        chunk_idxs = delta_indices[s_idx * shard_size : (s_idx + 1) * shard_size]
        s_tag = f"s{s_idx:02d}"
        tar_path = shards_dir / f"iter29_delta_shard_{s_idx:02d}.tar"
        tmp_tar = tar_path.with_suffix(".tar.tmp")
        with tarfile.open(tmp_tar, "w") as tf:
            for local_i, row_idx in enumerate(chunk_idxs):
                g_idx = s_idx * shard_size + local_i
                r = rows_29[row_idx]
                img_src = Path(str(r["image"]))
                if not img_src.is_file():
                    raise FileNotFoundError(f"Missing delta image: {img_src}")
                ext = img_src.suffix.lower() or ".jpg"
                is_photo = str(r.get("capture") or "").lower() == "photo" or img_src.name.lower().endswith("_photo.jpg")
                fname = f"p_{g_idx:06d}_photo{ext}" if is_photo else f"p_{g_idx:06d}{ext}"
                arc_img = f"pages/{s_tag}/{fname}"
                tf.add(str(img_src), arcname=arc_img)

                colab_beks: List[str] = []
                for bk_i, bk_str in enumerate(_extract_beks(r)):
                    bk_src = Path(bk_str)
                    if not bk_src.is_file():
                        raise FileNotFoundError(f"Missing delta bekern: {bk_src}")
                    arc_bk = f"bekerns/{s_tag}/p_{g_idx:06d}_s{bk_i:02d}.txt"
                    tf.add(str(bk_src), arcname=arc_bk)
                    colab_beks.append(f"{delta_root_clean}/{arc_bk}")

                delta_colab_map[row_idx] = (f"{delta_root_clean}/{arc_img}", colab_beks)
        tmp_tar.replace(tar_path)
        shard_infos.append({
            "shard": tar_path.name,
            "rows": len(chunk_idxs),
            "bytes": tar_path.stat().st_size,
        })
        print(
            f"[pack-iter29] Wrote {tar_path.name}: {len(chunk_idxs)} rows ({tar_path.stat().st_size / 1e6:.1f} MB)",
            flush=True,
        )

    colab_rows: List[Dict[str, Any]] = []
    prefix_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    mask_expr_cnt = 0
    for idx, r in enumerate(rows_29):
        rec = dict(r)
        if idx in reused_idxs:
            c_img, c_beks = reused_idxs[idx]
        else:
            c_img, c_beks = delta_colab_map[idx]
        if ":" in c_img or "\\" in c_img:
            raise ValueError(f"Non-POSIX Colab image path detected: {c_img}")
        for cb in c_beks:
            if ":" in cb or "\\" in cb:
                raise ValueError(f"Non-POSIX Colab bekern path detected: {cb}")
        rec["image"] = c_img
        rec["bekerns"] = c_beks
        rec["bekern_version"] = "full"
        rec.pop("bekern_paths", None)
        rec.pop("bekern_files", None)
        if rec.get("mask_expressive_ce"):
            mask_expr_cnt += 1
        colab_rows.append(rec)
        prefix_counts["/".join(c_img.split("/")[:4])] += 1
        domain_counts[str(rec.get("domain") or "unknown")] += 1

    colab_jsonl = out_dir / "uni_fullpage_iter29_colab.jsonl"
    tmp_j = colab_jsonl.with_suffix(".jsonl.tmp")
    tmp_j.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in colab_rows) + "\n",
        encoding="utf-8",
    )
    tmp_j.replace(colab_jsonl)

    summary = {
        "total_rows": len(colab_rows),
        "reused_rows": len(reused_idxs),
        "delta_rows": n_delta,
        "n_shards": n_shards,
        "total_delta_bytes": sum(s["bytes"] for s in shard_infos),
        "total_delta_gb": round(sum(s["bytes"] for s in shard_infos) / 1e9, 3),
        "mask_expressive_ce_rows": mask_expr_cnt,
        "prefix_counts": dict(prefix_counts),
        "domain_counts": dict(domain_counts),
        "shards": shard_infos,
        "colab_manifest": str(colab_jsonl),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "manifest_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def upload_to_hf(out_dir: Path, repo_id: str = HF_REPO_ID, dest_prefix: str = HF_ITER29_DEST_PREFIX) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    print(f"[pack-iter29] Uploading {out_dir} -> hf://datasets/{repo_id}/{dest_prefix} ...", flush=True)
    api.upload_folder(
        folder_path=str(out_dir),
        path_in_repo=dest_prefix,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload iter29 delta shards & Colab manifest (Round-1/2 hardened + EXP-D25..D30)",
    )
    print(f"[pack-iter29] Upload COMPLETE -> {dest_prefix}", flush=True)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pack iter29 delta shards and optionally upload to HF")
    ap.add_argument("--iter29-manifest", type=Path, default=Path(r"D:\tmp\uni_fullpage_iter29.jsonl"))
    ap.add_argument("--iter27-local", type=Path, default=Path(r"D:\tmp\uni_fullpage_iter27.jsonl"))
    ap.add_argument("--iter27-colab", type=Path, default=None)
    ap.add_argument("--iter28-local", type=Path, default=Path(r"D:\tmp\uni_fullpage_iter28.jsonl"))
    ap.add_argument("--iter28-colab", type=Path, default=Path(r"D:\tmp\iter28_delta_shards\uni_fullpage_iter28_colab.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path(r"D:\tmp\iter29_delta_shards"))
    ap.add_argument("--shard-size", type=int, default=2000)
    ap.add_argument("--upload-hf", action="store_true")
    args = ap.parse_args(argv)

    iter27_colab = args.iter27_colab
    if iter27_colab is None:
        from huggingface_hub import hf_hub_download

        iter27_colab = Path(hf_hub_download(HF_REPO_ID, HF_ITER27_COLAB_PATH, repo_type="dataset"))

    summary = pack_iter29_delta(
        iter29_manifest_path=args.iter29_manifest,
        iter27_local_path=args.iter27_local,
        iter27_colab_path=iter27_colab,
        iter28_local_path=args.iter28_local,
        iter28_colab_path=args.iter28_colab,
        out_dir=args.out_dir,
        shard_size=args.shard_size,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.upload_hf:
        upload_to_hf(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

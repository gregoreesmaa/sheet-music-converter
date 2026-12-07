#!/usr/bin/env python3
"""Pack iter28 delta tar shards + Colab-path JSONL and optionally upload to HF Private Hub.

Reuses existing Colab paths (/content/data/iter25, /content/data/iter26_delta,
/content/data/iter27_delta) for all unchanged rows from uni_fullpage_iter27.jsonl,
and packs ONLY brand-new iter28 delta rows into uncompressed .tar shards under
`shards/iter28_delta_shard_XX.tar` mapped to `/content/data/iter28_delta/...`.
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

HF_REPO_ID = "gregoreesmaa/sheet-music-converter-omr"
HF_ITER27_COLAB_PATH = "datasets/iter27_delta_shards/uni_fullpage_iter27_colab.jsonl"
HF_ITER28_DEST_PREFIX = "datasets/iter28_delta_shards"


def _pin_windows_d_tmp_env() -> None:
    """Pin temp & HF cache env vars to D:\\tmp on Windows only (called inside main, never at import time)."""
    if os.name != "nt" or not Path("D:/").exists():
        return
    tmp_dir = Path(r"D:\tmp\rerender_full\tmp")
    hf_home = Path(r"D:\tmp\hf_cache")
    hf_hub = hf_home / "hub"
    hf_xet = hf_home / "xet"
    for d in (tmp_dir, hf_home, hf_hub, hf_xet):
        d.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)
    os.environ["TMPDIR"] = str(tmp_dir)
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_HUB_CACHE"] = str(hf_hub)
    os.environ["HF_XET_CACHE"] = str(hf_xet)


def _norm_key(p: str) -> str:
    return p.strip().replace("\\", "/").lower()


def _extract_beks(row: Dict[str, Any]) -> List[str]:
    for k in ("bekerns", "bekern_canon", "bekern_paths", "bekern_files"):
        v = row.get(k)
        if isinstance(v, list):
            out = [str(x).strip() for x in v if str(x).strip()]
            if out:
                return out
        elif isinstance(v, str) and v.strip():
            return [v.strip()]
    return []


def _extract_sha256(row: Dict[str, Any]) -> str:
    return str(row.get("sha256") or row.get("image_sha256") or "").strip().lower()


def build_iter27_local_to_colab_map(
    iter27_local_path: Path,
    iter27_colab_path: Path,
) -> Dict[Tuple[str, Tuple[str, ...], str], Tuple[str, List[str]]]:
    """Build (norm_local_image, tuple(norm_local_bekerns), sha256) -> (colab_image, colab_bekerns) map
    from 1:1 iter27 manifests, verifying per-row (domain, len(beks)) alignment.
    """
    loc_lines = [l for l in iter27_local_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    col_lines = [l for l in iter27_colab_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(loc_lines) != len(col_lines):
        raise ValueError(
            f"Line count mismatch between iter27 local ({len(loc_lines)}) and colab ({len(col_lines)})"
        )
    mapping: Dict[Tuple[str, Tuple[str, ...], str], Tuple[str, List[str]]] = {}
    for row_idx, (ll, cl) in enumerate(zip(loc_lines, col_lines)):
        lr = json.loads(ll)
        cr = json.loads(cl)
        l_dom = str(lr.get("domain") or "").strip().lower()
        c_dom = str(cr.get("domain") or "").strip().lower()
        l_beks = _extract_beks(lr)
        c_beks = _extract_beks(cr)
        if l_dom != c_dom or len(l_beks) != len(c_beks):
            raise ValueError(
                f"iter27 local/colab alignment mismatch at row {row_idx}: "
                f"local=(domain={l_dom!r}, n_beks={len(l_beks)}) vs "
                f"colab=(domain={c_dom!r}, n_beks={len(c_beks)})"
            )
        if l_dom != "neg_control" and not l_beks:
            raise ValueError(
                f"Empty bekerns on non-neg_control iter27 row {row_idx} (domain={l_dom!r}, image={lr.get('image')!r})"
            )
        lk = _norm_key(str(lr.get("image") or ""))
        if lk:
            reuse_key = (lk, tuple(_norm_key(b) for b in l_beks), _extract_sha256(lr))
            mapping[reuse_key] = (str(cr.get("image") or ""), c_beks)
    return mapping


def pack_iter28_delta(
    *,
    iter28_manifest_path: Path,
    iter27_local_path: Path,
    iter27_colab_path: Path,
    out_dir: Path,
    shard_size: int = 2000,
    colab_delta_root: str = "/content/data/iter28_delta",
) -> Dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    # Clean any stale shards, partial tmp files, or prior manifests from earlier runs
    for old_tar in list(shards_dir.glob("iter28_delta_shard_*.tar")) + list(shards_dir.glob("*.tar.tmp")):
        old_tar.unlink(missing_ok=True)
    for stale_meta in (
        out_dir / "uni_fullpage_iter28_colab.jsonl",
        out_dir / "uni_fullpage_iter28_colab.jsonl.tmp",
        out_dir / "manifest_summary.json",
        out_dir / "manifest_summary.json.tmp",
    ):
        stale_meta.unlink(missing_ok=True)

    loc_to_col = build_iter27_local_to_colab_map(iter27_local_path, iter27_colab_path)
    rows_28 = [
        json.loads(l)
        for l in iter28_manifest_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    reused_idxs: Dict[int, Tuple[str, List[str]]] = {}
    delta_indices: List[int] = []
    for idx, r in enumerate(rows_28):
        dom = str(r.get("domain") or "").strip().lower()
        loc_beks = _extract_beks(r)
        if dom != "neg_control" and not loc_beks:
            raise ValueError(
                f"Empty bekerns on non-neg_control iter28 row {idx} (domain={dom!r}, image={r.get('image')!r})"
            )
        lk = _norm_key(str(r.get("image") or ""))
        reuse_key = (lk, tuple(_norm_key(b) for b in loc_beks), _extract_sha256(r))
        if reuse_key in loc_to_col:
            reused_idxs[idx] = loc_to_col[reuse_key]
        else:
            delta_indices.append(idx)

    # Pack delta rows into uncompressed .tar shards
    delta_colab_map: Dict[int, Tuple[str, List[str]]] = {}
    shard_infos: List[Dict[str, Any]] = []
    n_delta = len(delta_indices)
    n_shards = (n_delta + shard_size - 1) // shard_size if n_delta > 0 else 0
    delta_root_clean = colab_delta_root.rstrip("/")

    for s_idx in range(n_shards):
        chunk_idxs = delta_indices[s_idx * shard_size : (s_idx + 1) * shard_size]
        s_tag = f"s{s_idx:02d}"
        tar_path = shards_dir / f"iter28_delta_shard_{s_idx:02d}.tar"
        tmp_tar = tar_path.with_suffix(".tar.tmp")
        try:
            with tarfile.open(tmp_tar, "w") as tf:
                for local_i, row_idx in enumerate(chunk_idxs):
                    g_idx = s_idx * shard_size + local_i
                    r = rows_28[row_idx]
                    img_src = Path(str(r["image"]))
                    if not img_src.is_file():
                        raise FileNotFoundError(f"Missing delta image: {img_src}")
                    ext = img_src.suffix.lower() or ".jpg"
                    # Preserve _photo.jpg suffix if photo-captured (for downstream capture hygiene)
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
        except Exception:
            tmp_tar.unlink(missing_ok=True)
            raise
        shard_infos.append({
            "shard": tar_path.name,
            "rows": len(chunk_idxs),
            "bytes": tar_path.stat().st_size,
        })
        print(
            f"[pack-iter28] Wrote {tar_path.name}: {len(chunk_idxs)} rows ({tar_path.stat().st_size / 1e6:.1f} MB)",
            flush=True,
        )

    # Assemble final Colab-path JSONL preserving exact row order
    colab_rows: List[Dict[str, Any]] = []
    prefix_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    for idx, r in enumerate(rows_28):
        rec = dict(r)
        dom = str(rec.get("domain") or "").strip().lower()
        if idx in reused_idxs:
            c_img, c_beks = reused_idxs[idx]
        else:
            c_img, c_beks = delta_colab_map[idx]
        if dom != "neg_control" and not c_beks:
            raise ValueError(
                f"Empty Colab bekerns on non-neg_control row {idx} (domain={dom!r}, image={c_img!r})"
            )
        # Strict check: zero Windows drive paths or backslashes in Colab manifest
        if ":" in c_img or "\\" in c_img:
            raise ValueError(f"Non-POSIX Colab image path detected: {c_img}")
        for cb in c_beks:
            if ":" in cb or "\\" in cb:
                raise ValueError(f"Non-POSIX Colab bekern path detected: {cb}")
        rec["image"] = c_img
        rec["bekerns"] = c_beks
        # Normalize alternate legacy bekern keys so Colab never sees stale Windows paths
        rec.pop("bekern_canon", None)
        rec.pop("bekern_paths", None)
        rec.pop("bekern_files", None)
        colab_rows.append(rec)
        prefix_counts["/".join(c_img.split("/")[:4])] += 1
        domain_counts[str(rec.get("domain") or "unknown")] += 1

    colab_jsonl = out_dir / "uni_fullpage_iter28_colab.jsonl"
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
        "prefix_counts": dict(prefix_counts),
        "domain_counts": dict(domain_counts),
        "shards": shard_infos,
        "colab_manifest": str(colab_jsonl),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    summary_path = out_dir / "manifest_summary.json"
    tmp_s = summary_path.with_suffix(".json.tmp")
    tmp_s.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp_s.replace(summary_path)
    return summary


def upload_to_hf(out_dir: Path, repo_id: str = HF_REPO_ID, dest_prefix: str = HF_ITER28_DEST_PREFIX) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    print(f"[pack-iter28] Uploading {out_dir} -> hf://datasets/{repo_id}/{dest_prefix} ...", flush=True)
    api.upload_folder(
        folder_path=str(out_dir),
        path_in_repo=dest_prefix,
        repo_id=repo_id,
        repo_type="dataset",
        ignore_patterns=["*.tmp"],
        delete_patterns=["shards/iter28_delta_shard_*.tar"],
        commit_message="Upload iter28 delta shards & Colab manifest",
    )
    print(f"[pack-iter28] Upload COMPLETE -> datasets/{dest_prefix}", flush=True)


def main(argv: Optional[List[str]] = None) -> int:
    _pin_windows_d_tmp_env()
    ap = argparse.ArgumentParser(description="Pack iter28 delta shards and optionally upload to HF")
    ap.add_argument("--iter28-manifest", type=Path, default=Path(r"D:\tmp\uni_fullpage_iter28.jsonl"))
    ap.add_argument("--iter27-local", type=Path, default=Path(r"D:\tmp\uni_fullpage_iter27.jsonl"))
    ap.add_argument("--iter27-colab", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path(r"D:\tmp\iter28_delta_shards"))
    ap.add_argument("--shard-size", type=int, default=2000)
    ap.add_argument("--upload-hf", action="store_true")
    args = ap.parse_args(argv)

    iter27_colab = args.iter27_colab
    if iter27_colab is None:
        from huggingface_hub import hf_hub_download

        iter27_colab = Path(
            hf_hub_download(HF_REPO_ID, HF_ITER27_COLAB_PATH, repo_type="dataset")
        )

    summary = pack_iter28_delta(
        iter28_manifest_path=args.iter28_manifest,
        iter27_local_path=args.iter27_local,
        iter27_colab_path=iter27_colab,
        out_dir=args.out_dir,
        shard_size=args.shard_size,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.upload_hf:
        upload_to_hf(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

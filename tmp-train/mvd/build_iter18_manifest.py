#!/usr/bin/env python3
"""Build & upload the Iter 18 Colab full-page manifest (iter16b + EXP-D2 + optional EXP-D3).

CPU-only. Re-runnable: auto-detects whether EXP-D3 (datasets/iter17a/exp_d3_hwsim_v0104/manifest_exp_d3.jsonl)
is present on HF and includes it cleanly when available.

Outputs uploaded to HF ``gregoreesmaa/sheet-music-converter-omr`` (dataset):
  - ``datasets/iter18/iter18_manifest.tar.gz`` (contains ``iter18_data/uni_fullpage_iter18_colab.jsonl``)
  - ``datasets/iter18/uni_fullpage_iter18_colab.jsonl``
  - ``datasets/iter18/manifest_summary.json``
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
sys.path.insert(0, str(MVD_DIR))

import data as mvd_data  # noqa: E402
import train_uni_v2  # noqa: E402

SUITE31_HW_MANIFEST = REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"
DEFAULT_REPO_ID = "gregoreesmaa/sheet-music-converter-omr"
HF_ITER16B_MANIFEST = "datasets/iter16b/uni_fullpage_iter16b_colab.jsonl"
HF_EXP_D2_MANIFEST = "datasets/iter17a/exp_d2_hwsim_v098/manifest_exp_d2.jsonl"
HF_EXP_D3_MANIFEST = "datasets/iter17a/exp_d3_hwsim_v0104/manifest_exp_d3.jsonl"
HF_OUT_TAR = "datasets/iter18/iter18_manifest.tar.gz"
HF_OUT_JSONL = "datasets/iter18/uni_fullpage_iter18_colab.jsonl"
HF_OUT_SUMMARY = "datasets/iter18/manifest_summary.json"

DENY_TOKENS: Tuple[str, ...] = (
    "gallica",
    "muscima",
    "debussy",
    "openewld",
    "mozart-k458",
    "mozart_k458",
)


def load_eval_stems(manifest_path: Path = SUITE31_HW_MANIFEST) -> Set[str]:
    stems: Set[str] = set()
    if not manifest_path.is_file():
        return stems
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("pieces", raw.get("items", []))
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


def check_eval_overlap(row: Dict[str, Any], eval_stems: Set[str]) -> bool:
    slug = str(row.get("slug") or "").strip().lower()
    stem = str(row.get("stem") or "").strip().lower()
    img = str(row.get("image") or row.get("image_rel") or "").strip().lower()
    blob = f"{slug} {stem} {img}"
    if any(tok in blob for tok in DENY_TOKENS):
        return True
    for es in eval_stems:
        if es == slug or es == stem:
            return True
        if len(es) >= 8 and (es in slug or es in stem):
            return True
    return False


def convert_exp_row(row: Dict[str, Any], colab_subdir: str, default_source_prefix: str) -> Dict[str, Any]:
    img_rel = str(row.get("image_rel") or row.get("image") or "").lstrip("/")
    beks_rel = row.get("bekerns_rel") or row.get("bekerns") or []
    if not img_rel or not beks_rel:
        raise ValueError(f"Row missing image_rel or bekerns_rel: {row}")
    image = f"/content/data/{colab_subdir}/{img_rel}"
    bekerns = [f"/content/data/{colab_subdir}/{str(b).lstrip('/')}" for b in beks_rel]
    slug = str(row.get("slug") or row.get("stem") or "")
    group = hashlib.md5(slug.encode("utf-8")).hexdigest() if slug else ""
    out: Dict[str, Any] = {
        "image": image,
        "bekerns": bekerns,
        "domain": "synth_hw",
        "bekern_version": "v2a",
        "bekern_canon": True,
        "source": str(row.get("source") or default_source_prefix),
        "width": int(row.get("width") or 0),
        "height": int(row.get("height") or 0),
        "shard": str(row.get("shard") or colab_subdir),
        "group": group,
        "slug": slug,
    }
    for opt in ("cluster", "n_systems", "n_staves", "n_parts", "n_tokens", "sp_1024", "archival_layout"):
        if opt in row:
            out[opt] = row[opt]
    return out


def verify_shards_oov(
    repo_id: str,
    hf_prefix: str,
    shard_names: List[str],
    valid_vocab: Set[str],
) -> Tuple[int, int, Counter[str]]:
    """Download tar shards and check every *-bekern.txt file for OOV tokens vs data.VOCAB."""
    from huggingface_hub import hf_hub_download

    n_files = 0
    n_tokens = 0
    oov: Counter[str] = Counter()
    for sname in sorted(set(shard_names)):
        hf_path = f"{hf_prefix}/{sname}" if not sname.startswith("datasets/") else sname
        tp = hf_hub_download(repo_id=repo_id, filename=hf_path, repo_type="dataset")
        with tarfile.open(tp, "r") as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.endswith("-bekern.txt"):
                    continue
                f = tf.extractfile(m)
                if f is None:
                    continue
                txt = f.read().decode("utf-8", errors="replace")
                n_files += 1
                for tok in txt.split():
                    n_tokens += 1
                    if tok not in valid_vocab:
                        oov[tok] += 1
    return n_files, n_tokens, oov


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & upload Iter 18 Colab full-page manifest")
    ap.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    ap.add_argument("--skip-oov-scan", action="store_true", help="Skip downloading tar shards for token OOV scan")
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    api = HfApi()
    repo_files = set(api.list_repo_files(args.repo_id, repo_type="dataset"))
    eval_stems = load_eval_stems()
    valid_vocab = set(mvd_data.VOCAB) | {"<sys>"}
    print(f"[iter18-manifest] Vocab size={len(valid_vocab)}, eval exclusion stems={len(eval_stems)}", flush=True)

    # 1. Load iter16b base manifest
    p16b = hf_hub_download(args.repo_id, HF_ITER16B_MANIFEST, repo_type="dataset")
    base_rows = [json.loads(l) for l in open(p16b, encoding="utf-8") if l.strip()]
    print(f"[iter18-manifest] Loaded iter16b base: {len(base_rows)} rows", flush=True)

    # 2. Load EXP-D2 manifest
    pd2 = hf_hub_download(args.repo_id, HF_EXP_D2_MANIFEST, repo_type="dataset")
    raw_d2 = [json.loads(l) for l in open(pd2, encoding="utf-8") if l.strip()]
    d2_rows: List[Dict[str, Any]] = []
    d2_overlap = 0
    d2_shards: List[str] = []
    for r in raw_d2:
        if r.get("ok") is False:
            continue
        if check_eval_overlap(r, eval_stems):
            d2_overlap += 1
            continue
        d2_rows.append(convert_exp_row(r, "exp_d2_hwsim_v098", "hwsim_v098"))
        if r.get("shard"):
            d2_shards.append(str(r["shard"]))
    print(f"[iter18-manifest] EXP-D2: {len(d2_rows)} kept (raw={len(raw_d2)}, eval_overlap={d2_overlap})", flush=True)

    # 3. Check EXP-D3 manifests (optional; supports manifest_exp_d3.jsonl + per-shard manifest_shard_*.jsonl)
    d3_prefix = "datasets/iter17a/exp_d3_hwsim_v0104"
    d3_manifest_files: List[str] = []
    if HF_EXP_D3_MANIFEST in repo_files:
        d3_manifest_files.append(HF_EXP_D3_MANIFEST)
    for p in sorted(repo_files):
        if p.startswith(f"{d3_prefix}/manifest_shard_") and p.endswith(".jsonl") and p not in d3_manifest_files:
            d3_manifest_files.append(p)
    has_d3 = bool(d3_manifest_files)
    d3_rows: List[Dict[str, Any]] = []
    d3_overlap = 0
    d3_shards: List[str] = []
    if has_d3:
        raw_d3: List[Dict[str, Any]] = []
        seen_d3_keys: Set[Tuple[str, str]] = set()
        for mf in d3_manifest_files:
            pd3 = hf_hub_download(args.repo_id, mf, repo_type="dataset")
            for l in open(pd3, encoding="utf-8"):
                if not l.strip():
                    continue
                r = json.loads(l)
                shard_name = str(r.get("shard") or "")
                img_rel = str(r.get("image_rel") or r.get("image") or "")
                if shard_name and f"{d3_prefix}/{shard_name}" not in repo_files:
                    continue
                key = (shard_name, img_rel)
                if key in seen_d3_keys:
                    continue
                seen_d3_keys.add(key)
                raw_d3.append(r)
        for r in raw_d3:
            if r.get("ok") is False:
                continue
            if check_eval_overlap(r, eval_stems):
                d3_overlap += 1
                continue
            d3_rows.append(convert_exp_row(r, "exp_d3_hwsim_v0104", "hwsim_v0104"))
            if r.get("shard"):
                d3_shards.append(str(r["shard"]))
        print(
            f"[iter18-manifest] EXP-D3 ({len(d3_manifest_files)} manifests, {len(set(d3_shards))} shards): "
            f"{len(d3_rows)} kept (raw={len(raw_d3)}, eval_overlap={d3_overlap})",
            flush=True,
        )
    else:
        print(
            "[iter18-manifest] EXP-D3 manifest not yet on HF; building Iter 18 manifest with iter16b + EXP-D2 "
            "(re-run this script once EXP-D3 finishes to append EXP-D3 automatically).",
            flush=True,
        )

    # 4. OOV check on EXP-D2 (and EXP-D3 if present) shards
    oov_report: Dict[str, Any] = {}
    if not args.skip_oov_scan:
        n_f, n_t, oov_d2 = verify_shards_oov(
            args.repo_id, "datasets/iter17a/exp_d2_hwsim_v098", d2_shards, valid_vocab
        )
        print(f"[iter18-manifest] EXP-D2 OOV scan: {n_f} bekern files, {n_t} tokens, {sum(oov_d2.values())} OOV", flush=True)
        oov_report["exp_d2"] = {"files": n_f, "tokens": n_t, "oov_total": sum(oov_d2.values()), "oov_top": oov_d2.most_common(10)}
        if oov_d2:
            raise RuntimeError(f"EXP-D2 has OOV tokens: {oov_d2.most_common(10)}")
        if has_d3 and d3_shards:
            n_f3, n_t3, oov_d3 = verify_shards_oov(
                args.repo_id, "datasets/iter17a/exp_d3_hwsim_v0104", d3_shards, valid_vocab
            )
            print(f"[iter18-manifest] EXP-D3 OOV scan: {n_f3} bekern files, {n_t3} tokens, {sum(oov_d3.values())} OOV", flush=True)
            oov_report["exp_d3"] = {"files": n_f3, "tokens": n_t3, "oov_total": sum(oov_d3.values()), "oov_top": oov_d3.most_common(10)}
            if oov_d3:
                raise RuntimeError(f"EXP-D3 has OOV tokens: {oov_d3.most_common(10)}")

    merged = base_rows + d2_rows + d3_rows
    # Verify stratification under v6_hw85
    pairs = [(r["image"], "", r.get("domain", "")) for r in merged]
    sampler = train_uni_v2.ArchivalStratifiedFullPageSampler(pairs, preset="v6_hw85")
    bucket_counts = sampler.bucket_counts()
    active_weights = {k: round(v, 4) for k, v in sampler.active_weights.items()}
    print(f"[iter18-manifest] Merged total: {len(merged)} rows", flush=True)
    print(f"[iter18-manifest] v6_hw85 buckets: {bucket_counts}", flush=True)
    print(f"[iter18-manifest] v6_hw85 active_weights: {active_weights}", flush=True)

    summary = {
        "total_rows": len(merged),
        "iter16b_rows": len(base_rows),
        "exp_d2_rows": len(d2_rows),
        "exp_d2_eval_overlap_dropped": d2_overlap,
        "exp_d3_included": has_d3,
        "exp_d3_rows": len(d3_rows),
        "exp_d3_eval_overlap_dropped": d3_overlap,
        "v6_hw85_bucket_counts": bucket_counts,
        "v6_hw85_active_weights": active_weights,
        "oov_report": oov_report,
    }

    with tempfile.TemporaryDirectory(prefix="iter18_manifest_") as td:
        tdir = Path(td)
        jsonl_path = tdir / "uni_fullpage_iter18_colab.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for r in merged:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        tar_path = tdir / "iter18_manifest.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(jsonl_path, arcname="iter18_data/uni_fullpage_iter18_colab.jsonl")

        summary_path = tdir / "manifest_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        tar_mb = tar_path.stat().st_size / (1024 * 1024)
        print(f"[iter18-manifest] Packed {tar_path.name} ({tar_mb:.2f} MB)", flush=True)

        if not args.no_upload:
            api.upload_file(
                path_or_fileobj=str(tar_path),
                path_in_repo=HF_OUT_TAR,
                repo_id=args.repo_id,
                repo_type="dataset",
                commit_message=f"iter18: upload iter18_manifest.tar.gz ({len(merged)} rows; EXP-D2={len(d2_rows)}, EXP-D3={len(d3_rows)})",
            )
            api.upload_file(
                path_or_fileobj=str(jsonl_path),
                path_in_repo=HF_OUT_JSONL,
                repo_id=args.repo_id,
                repo_type="dataset",
                commit_message=f"iter18: upload uni_fullpage_iter18_colab.jsonl ({len(merged)} rows)",
            )
            api.upload_file(
                path_or_fileobj=str(summary_path),
                path_in_repo=HF_OUT_SUMMARY,
                repo_id=args.repo_id,
                repo_type="dataset",
                commit_message="iter18: upload manifest_summary.json",
            )
            print(f"[iter18-manifest] Uploaded cleanly to HF: {HF_OUT_TAR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

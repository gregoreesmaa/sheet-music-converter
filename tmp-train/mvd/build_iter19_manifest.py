#!/usr/bin/env python3
"""Build & upload the Iter 19 (bekern-full 746-vocab) Colab full-page manifest.

CPU-only. Zero bytes on C: (uses HF_HOME / TEMP on D: when invoked with D: env vars).
Combines:
  1. PD-verified bekern --full pages from ``datasets/iter19/iter19_bekern_full_labels.tar.gz``
     whose images exist in the unpacked Colab shards (14.5k+ printed pages with layer_mask=15
     folded into multi_renderer_printed + 3k+ synth_hw pages with layer_mask=14).
  2. EXP-D4 (4,500 synth_hw pages, layer_mask=14).
  3. EXP-D5 (3,887 expressive synth_hw pages, layer_mask=14).
  4. Gold real-HW pseudo-labels v3.2 + v4 (``datasets/iter19/real_hw_gold_v32_v4/``, layer_mask=14).
  5. Existing iter18 archival/stitched real-HW, non-upgraded synth_hw, rare_printed (layer_mask=14),
     and neg_control (bekerns=[], layer_mask=15).

Outputs uploaded to HF ``gregoreesmaa/sheet-music-converter-omr`` (dataset):
  - ``datasets/iter19/iter19_manifest.tar.gz`` (contains ``iter19_data/uni_fullpage_iter19_colab.jsonl``)
  - ``datasets/iter19/uni_fullpage_iter19_colab.jsonl``
  - ``datasets/iter19/manifest_summary.json``
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set

REPO_ROOT = Path(__file__).resolve().parents[2]
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
sys.path.insert(0, str(MVD_DIR))

import bekern_full  # noqa: E402
import build_iter18_manifest as b18  # noqa: E402
import train_uni_v2  # noqa: E402

DEFAULT_REPO_ID = "gregoreesmaa/sheet-music-converter-omr"
HF_ITER18_MANIFEST = "datasets/iter18/uni_fullpage_iter18_colab.jsonl"
HF_BEKERN_FULL_TAR = "datasets/iter19/iter19_bekern_full_labels.tar.gz"
HF_RERENDER_FULL_PREFIX = "datasets/iter19/rerender_full_v1"
HF_RERENDER_FULL_MANIFEST = f"{HF_RERENDER_FULL_PREFIX}/manifest.jsonl"
HF_EXP_D4_MANIFEST = "datasets/iter19/exp_d4_hwsim_v0106/manifest_exp_d4.jsonl"
HF_EXP_D5_MANIFEST = "datasets/iter19/exp_d5_hwsim_v01010/manifest_exp_d5.jsonl"
HF_EXP_D6_PREFIX = "datasets/iter19/exp_d6_hwsim_v01012_full"
HF_GOLD_V32_V4_MANIFEST = "datasets/iter19/real_hw_gold_v32_v4/manifest_real_hw_gold_v32_v4.jsonl"
HF_GOLD_V2_FULL_MANIFEST = "datasets/iter19/real_hw_gold_v2_full/manifest_real_hw_gold_v2_full.jsonl"
HF_PSEUDO_V4_T4_PREFIX = "datasets/iter19/real_hw_pseudo_v4_t4"
HF_PSEUDO_V4_T4_MANIFEST = f"{HF_PSEUDO_V4_T4_PREFIX}/manifest_real_hw_pseudo_v4_t4.jsonl"

HF_OUT_TAR = "datasets/iter19/iter19_manifest.tar.gz"
HF_OUT_JSONL = "datasets/iter19/uni_fullpage_iter19_colab.jsonl"
HF_OUT_SUMMARY = "datasets/iter19/manifest_summary.json"

LOCAL_ITER14_MANIFEST = Path(r"D:\tmp\uni_fullpage_iter14_v2a_rism.jsonl")
LOCAL_ITER15_MANIFEST = Path(r"D:\tmp\iter15-shards-1536\uni_fullpage_iter15_v2a.jsonl")

DIRECT_PREFIX_MAP: Dict[str, str] = {
    "d:/tmp/hwsim-v08-train/": "/content/data/hwsim-v08-train/",
    "d:/tmp/hwsim-v09-train/": "/content/data/hwsim-v09-train/",
    "d:/tmp/hwsim-v091-sq-train/": "/content/data/hwsim-v091-sq-train/",
    "d:/tmp/hwsim-v091-archival-train/": "/content/data/hwsim-v091-archival-train/",
    "d:/tmp/real-hw-gold-modelfree-iter16b-v2.4/": "/content/data/real-hw-gold-modelfree-iter16b-v2.4/",
}


def build_local_to_colab_map() -> Dict[str, str]:
    i14 = [json.loads(l) for l in LOCAL_ITER14_MANIFEST.open(encoding="utf-8") if l.strip()]
    i15 = [json.loads(l) for l in LOCAL_ITER15_MANIFEST.open(encoding="utf-8") if l.strip()]
    by_idx = {int(Path(r["image"]).stem.split("_")[1]): r for r in i15}
    mapping: Dict[str, str] = {}
    for idx, sr in enumerate(i14):
        ir = by_idx[idx]
        if ir["source"] != "iter14_base" or len(ir["bekerns"]) != len(sr.get("bekerns", [])):
            raise RuntimeError(f"iter14->iter15 alignment mismatch at idx={idx}")
        key = str(sr["image"]).replace("\\", "/").lower()
        mapping[key] = "/content/data/iter15_local_data/" + ir["image"]
    return mapping


def map_local_image_to_colab(img: str, local_to_colab: Dict[str, str]) -> str | None:
    norm = str(img).replace("\\", "/")
    low = norm.lower()
    if low in local_to_colab:
        return local_to_colab[low]
    for dpfx, cpfx in DIRECT_PREFIX_MAP.items():
        if low.startswith(dpfx):
            return cpfx + norm[len(dpfx) :]
    return None


def map_bekern_full_path(bek: str) -> str:
    norm = str(bek).replace("\\", "/")
    low = norm.lower()
    pfx = "d:/tmp/iter19_bekern_full/"
    if low.startswith(pfx):
        return "/content/data/iter19_bekern_full/" + norm[len(pfx) :]
    if norm.startswith("bekerns/"):
        return "/content/data/iter19_bekern_full/" + norm
    raise ValueError(f"Unexpected bekern-full path: {bek}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & upload Iter 19 Colab full-page manifest")
    ap.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    token_path = os.environ.get("HF_TOKEN_PATH", "")
    token = Path(token_path).read_text(encoding="utf-8").strip() if token_path and Path(token_path).is_file() else None
    api = HfApi(token=token)
    repo_files = set(api.list_repo_files(args.repo_id, repo_type="dataset"))
    eval_stems = b18.load_eval_stems()
    local_to_colab = build_local_to_colab_map()
    print(f"[iter19-manifest] local->colab map={len(local_to_colab)}, eval_stems={len(eval_stems)}", flush=True)

    # 1. Download iter18 base manifest + iter19 bekern-full tarball
    p18 = hf_hub_download(args.repo_id, HF_ITER18_MANIFEST, repo_type="dataset", token=token)
    i18_rows = [json.loads(l) for l in open(p18, encoding="utf-8") if l.strip()]
    i18_by_img = {r["image"]: r for r in i18_rows}
    print(f"[iter19-manifest] Loaded iter18 base: {len(i18_rows)} rows", flush=True)

    pbf = hf_hub_download(args.repo_id, HF_BEKERN_FULL_TAR, repo_type="dataset", token=token)
    with tarfile.open(pbf, "r:gz") as tf:
        tar_members = set(tf.getnames())
        mf_f = tf.extractfile("manifest_bekern_full_text.jsonl")
        assert mf_f is not None, "manifest_bekern_full_text.jsonl missing from tarball"
        bf_rows = [json.loads(l) for l in mf_f.read().decode("utf-8").splitlines() if l.strip()]
    print(f"[iter19-manifest] Loaded bekern-full manifest: {len(bf_rows)} rows ({len(tar_members)} tar members)", flush=True)

    # 2. Build upgraded bekern-full rows mapped to verified Colab shard images & tar-verified bekerns
    upgraded_imgs: Set[str] = set()
    full_rows: List[Dict[str, Any]] = []
    bf_stats = Counter()
    l3_spans = Counter()
    for r in bf_rows:
        if b18.check_eval_overlap(r, eval_stems):
            bf_stats["eval_overlap"] += 1
            continue
        cpath = map_local_image_to_colab(r["image"], local_to_colab)
        if cpath is None or cpath not in i18_by_img:
            bf_stats["unmapped_not_on_colab"] += 1
            continue
        beks = [map_bekern_full_path(b) for b in (r.get("bekerns") or [])]
        if not beks:
            bf_stats["empty_bekerns"] += 1
            continue
        # Verify every bekern file exists inside iter19_bekern_full_labels.tar.gz
        rel_beks = [b.replace("/content/data/iter19_bekern_full/", "") for b in beks]
        if not all(rb in tar_members for rb in rel_beks):
            bf_stats["missing_bekern_in_tar"] += 1
            continue

        base_r = i18_by_img[cpath]
        orig_dom = str(base_r.get("domain") or "").strip().lower()
        if orig_dom in ("legacy_printed", "multi_renderer_printed"):
            new_dom = "multi_renderer_printed"
            lm = 15
        elif orig_dom == "rare_printed":
            new_dom = "rare_printed"
            lm = 15
        elif orig_dom == "synth_hw":
            new_dom = "synth_hw"
            lm = 14
        elif orig_dom == "real_hw_archival":
            new_dom = "real_hw_archival"
            lm = 14  # Never poison Layer 3 with archival HW digital-edition text
        else:
            new_dom = orig_dom or "multi_renderer_printed"
            lm = 14

        out = dict(base_r)
        out["bekerns"] = beks
        out["domain"] = new_dom
        out["bekern_version"] = "full"
        out["bekern_canon"] = True
        out["layer_mask"] = lm
        out["has_layer3"] = bool(r.get("has_layer3", False)) and (lm == 15)
        if r.get("layer3_counts"):
            out["layer3_counts"] = r["layer3_counts"]
            if lm == 15:
                for k, v in r["layer3_counts"].items():
                    l3_spans[k] += int(v)
        full_rows.append(out)
        upgraded_imgs.add(cpath)
        bf_stats[f"kept_{new_dom}_lm{lm}"] += 1

    print(f"[iter19-manifest] Upgraded bekern-full kept={len(full_rows)}, stats={dict(bf_stats)}", flush=True)
    print(f"[iter19-manifest] Active Layer-3 spans (lm=15): {dict(l3_spans)}", flush=True)

    # 3. Keep non-upgraded iter18 rows: real_hw_archival, real_hw_stitched, synth_hw, rare_printed (all lm=14)
    #    and neg_control (bekerns=[], lm=15). Drop non-upgraded legacy_printed/multi_renderer_printed
    #    so multi_renderer_printed is 100% pure bekern-full (lm=15)!
    carry_rows: List[Dict[str, Any]] = []
    carry_stats = Counter()
    for r in i18_rows:
        img = r["image"]
        if img in upgraded_imgs:
            continue
        if b18.check_eval_overlap(r, eval_stems):
            carry_stats["eval_overlap"] += 1
            continue
        dom = str(r.get("domain") or "").strip().lower()
        if dom in ("legacy_printed", "multi_renderer_printed"):
            carry_stats[f"dropped_v2_{dom}"] += 1
            continue
        out = dict(r)
        if dom == "neg_control":
            out["layer_mask"] = 15
            out["bekerns"] = []
        else:
            out["layer_mask"] = 14
        carry_rows.append(out)
        carry_stats[f"kept_{dom}_lm{out['layer_mask']}"] += 1

    print(f"[iter19-manifest] Carried iter18 rows={len(carry_rows)}, stats={dict(carry_stats)}", flush=True)

    # 4. Append EXP-D4 (4,500 synth_hw, lm=14)
    pd4 = hf_hub_download(args.repo_id, HF_EXP_D4_MANIFEST, repo_type="dataset", token=token)
    d4_rows: List[Dict[str, Any]] = []
    d4_overlap = 0
    for l in open(pd4, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("ok") is False:
            continue
        if b18.check_eval_overlap(r, eval_stems):
            d4_overlap += 1
            continue
        out = b18.convert_exp_row(r, "exp_d4_hwsim_v0106", "hwsim_v0106")
        out["layer_mask"] = 14
        d4_rows.append(out)
    print(f"[iter19-manifest] EXP-D4 kept={len(d4_rows)} (eval_overlap={d4_overlap})", flush=True)

    # 5. Append EXP-D5 (3,887 expressive synth_hw, lm=14)
    pd5 = hf_hub_download(args.repo_id, HF_EXP_D5_MANIFEST, repo_type="dataset", token=token)
    d5_rows: List[Dict[str, Any]] = []
    d5_overlap = 0
    for l in open(pd5, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("ok") is False:
            continue
        if b18.check_eval_overlap(r, eval_stems):
            d5_overlap += 1
            continue
        out = b18.convert_exp_row(r, "exp_d5_hwsim_v01010", "hwsim_v01010")
        out["layer_mask"] = 14
        d5_rows.append(out)
    print(f"[iter19-manifest] EXP-D5 kept={len(d5_rows)} (eval_overlap={d5_overlap})", flush=True)

    # 6. Append rerender_full_v1 (fresh multi-DPI native --full printed + neg_control, lm=15)
    rr_rows: List[Dict[str, Any]] = []
    rr_stats = Counter()
    if HF_RERENDER_FULL_MANIFEST in repo_files:
        prr = hf_hub_download(args.repo_id, HF_RERENDER_FULL_MANIFEST, repo_type="dataset", token=token)
        for l in open(prr, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            if b18.check_eval_overlap(r, eval_stems):
                rr_stats["eval_overlap"] += 1
                continue
            dom = str(r.get("domain") or "multi_renderer_printed").strip().lower()
            img_name = Path(str(r["image"]).replace("\\", "/")).name
            beks = [
                f"/content/data/rerender_full_v1/bekerns/{Path(str(b).replace('\\', '/')).name}"
                for b in (r.get("bekerns") or [])
            ]
            if dom != "neg_control" and not beks:
                rr_stats["empty_bekerns"] += 1
                continue
            out: Dict[str, Any] = {
                "image": f"/content/data/rerender_full_v1/images/{img_name}",
                "bekerns": [] if dom == "neg_control" else beks,
                "domain": dom,
                "source": str(r.get("source") or "rerender_full_v1"),
                "bekern_version": "full",
                "bekern_canon": True,
                "layer_mask": 15,
                "width": int(r.get("width") or 0),
                "height": int(r.get("height") or 0),
                "group": str(r.get("group") or img_name),
            }
            prov = r.get("provenance") or {}
            l3c = r.get("layer3_counts") or prov.get("layer3_counts")
            if l3c:
                out["layer3_counts"] = l3c
                for k, v in l3c.items():
                    l3_spans[k] += int(v)
            out["has_layer3"] = bool(r.get("has_layer3") or prov.get("has_layer3_text"))
            rr_rows.append(out)
            rr_stats[f"kept_{dom}_lm15"] += 1
    print(f"[iter19-manifest] rerender_full_v1 kept={len(rr_rows)}, stats={dict(rr_stats)}", flush=True)

    # 7. Append EXP-D6 (all uploaded hwsim v0.10.12 --full shards, preserving exact per-row layer_mask 15 / 14)
    d6_rows: List[Dict[str, Any]] = []
    d6_stats = Counter()
    d6_manifest_files = sorted(
        f for f in repo_files
        if f.startswith(f"{HF_EXP_D6_PREFIX}/manifest_shard_") and f.endswith(".jsonl")
    )
    for mf_hf in d6_manifest_files:
        shard_num = mf_hf.rsplit("manifest_shard_", 1)[1].replace(".jsonl", "")
        tar_hf = f"{HF_EXP_D6_PREFIX}/exp_d6_hwsim_v01012_full_shard_{shard_num}.tar"
        if tar_hf not in repo_files:
            d6_stats["skipped_missing_tar"] += 1
            continue
        pd6 = hf_hub_download(args.repo_id, mf_hf, repo_type="dataset", token=token)
        for l in open(pd6, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("ok") is False:
                d6_stats["not_ok"] += 1
                continue
            if b18.check_eval_overlap(r, eval_stems):
                d6_stats["eval_overlap"] += 1
                continue
            out = b18.convert_exp_row(r, "exp_d6_hwsim_v01012_full", "hwsim_v01012_full")
            lm = int(r.get("layer_mask", 14))
            if lm not in (14, 15):
                lm = 14
            out["bekern_version"] = "full"
            out["layer_mask"] = lm
            out["has_layer3"] = bool(r.get("has_layer3_text", False)) and (lm == 15)
            if r.get("layer3_counts"):
                out["layer3_counts"] = r["layer3_counts"]
                if lm == 15:
                    for k, v in r["layer3_counts"].items():
                        l3_spans[k] += int(v)
            d6_rows.append(out)
            d6_stats[f"kept_lm{lm}"] += 1
    print(f"[iter19-manifest] EXP-D6 shards={len(d6_manifest_files)}, kept={len(d6_rows)}, stats={dict(d6_stats)}", flush=True)

    # 8. Append Gold real-HW pseudo-labels v3.2 + v4 (lm=14)
    gold_rows: List[Dict[str, Any]] = []
    gold_overlap = 0
    seen_pseudo_img_stems: Set[str] = set()
    if HF_GOLD_V32_V4_MANIFEST in repo_files:
        pgold = hf_hub_download(args.repo_id, HF_GOLD_V32_V4_MANIFEST, repo_type="dataset", token=token)
        for l in open(pgold, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            if b18.check_eval_overlap(r, eval_stems):
                gold_overlap += 1
                continue
            r["domain"] = "real_hw_pseudo"
            r["layer_mask"] = 14
            gold_rows.append(r)
            # Track base stem without trailing _<12hex> uid so v4_t4 deduplicates cleanly
            stem = Path(r["image"]).stem
            base_stem = stem.rsplit("_", 1)[0] if len(stem.rsplit("_", 1)[-1]) == 12 else stem
            seen_pseudo_img_stems.add(base_stem.lower())
    print(f"[iter19-manifest] real_hw_gold_v32_v4 kept={len(gold_rows)} (eval_overlap={gold_overlap})", flush=True)

    # 9. Append Kaggle T4 Wave-1 Gold real-HW pseudo-labels (real_hw_pseudo_v4_t4, lm=14)
    t4_rows: List[Dict[str, Any]] = []
    t4_stats = Counter()
    if (
        HF_PSEUDO_V4_T4_MANIFEST in repo_files
        and f"{HF_PSEUDO_V4_T4_PREFIX}/images_v4_t4.tar" in repo_files
    ):
        # Verify every bekern file exists in the chunk tarballs and passes bekern_full OOV check
        t4_bek_members: Set[str] = set()
        t4_oov_beks: Set[str] = set()
        chunk_tars = sorted(
            f for f in repo_files
            if f.startswith(f"{HF_PSEUDO_V4_T4_PREFIX}/bekerns_chunk_") and f.endswith(".tar.gz")
        )
        for ct in chunk_tars:
            pct = hf_hub_download(args.repo_id, ct, repo_type="dataset", token=token)
            with tarfile.open(pct, "r:gz") as tf:
                for m in tf.getmembers():
                    if not m.isfile():
                        continue
                    bn = Path(m.name).name
                    t4_bek_members.add(bn)
                    fobj = tf.extractfile(m)
                    if fobj is not None:
                        txt = fobj.read().decode("utf-8", errors="replace")
                        try:
                            bekern_full.encode_bekern_full_sequence(txt)
                        except ValueError:
                            t4_oov_beks.add(bn)

        pt4 = hf_hub_download(args.repo_id, HF_PSEUDO_V4_T4_MANIFEST, repo_type="dataset", token=token)
        for l in open(pt4, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            if b18.check_eval_overlap(r, eval_stems):
                t4_stats["eval_overlap"] += 1
                continue
            img_name = Path(str(r["image"]).replace("\\", "/")).name
            img_stem = Path(img_name).stem.lower()
            if img_stem in seen_pseudo_img_stems:
                t4_stats["dup_with_v32_v4"] += 1
                continue
            bek_names = [Path(str(b).replace("\\", "/")).name for b in (r.get("bekerns") or [])]
            if not bek_names or not all(bn in t4_bek_members for bn in bek_names):
                t4_stats["missing_bekern_in_tar"] += 1
                continue
            if any(bn in t4_oov_beks for bn in bek_names):
                t4_stats["oov_dropped"] += 1
                continue
            out = {
                "image": f"/content/data/real_hw_pseudo_v4_t4/images/{img_name}",
                "bekerns": [f"/content/data/real_hw_pseudo_v4_t4/{bn}" for bn in bek_names],
                "domain": "real_hw_pseudo",
                "source": str(r.get("source") or "noisy_student_iter18s2_4k_v4_t4"),
                "bekern_version": "v2a",
                "bekern_canon": True,
                "layer_mask": 14,
                "license": r.get("license", "PDM 1.0"),
                "archive": r.get("archive", ""),
                "width": int(r.get("width") or 0),
                "height": int(r.get("height") or 0),
                "n_systems": len(bek_names),
                "n_notes": int(r.get("n_notes") or 0),
                "mtp_acc": float(r.get("mtp_acc") or 0.0),
                "mean_token_logprob": float(r.get("mean_token_logprob") or 0.0),
                "group": img_stem,
            }
            seen_pseudo_img_stems.add(img_stem)
            t4_rows.append(out)
            t4_stats["kept"] += 1
    print(f"[iter19-manifest] real_hw_pseudo_v4_t4 kept={len(t4_rows)}, stats={dict(t4_stats)}", flush=True)

    # 10. Append eyeball-verified promoted GOLD --full real-HW pages (real_hw_gold_v2_full, lm=14)
    gold_v2_rows: List[Dict[str, Any]] = []
    gold_v2_overlap = 0
    if HF_GOLD_V2_FULL_MANIFEST in repo_files:
        pg2 = hf_hub_download(args.repo_id, HF_GOLD_V2_FULL_MANIFEST, repo_type="dataset", token=token)
        for l in open(pg2, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            if b18.check_eval_overlap(r, eval_stems):
                gold_v2_overlap += 1
                continue
            r["domain"] = "real_hw_archival"
            r["bekern_version"] = "full"
            r["layer_mask"] = 14
            gold_v2_rows.append(r)
    print(f"[iter19-manifest] real_hw_gold_v2_full kept={len(gold_v2_rows)} (eval_overlap={gold_v2_overlap})", flush=True)

    merged = (
        full_rows
        + carry_rows
        + rr_rows
        + d4_rows
        + d5_rows
        + d6_rows
        + gold_rows
        + t4_rows
        + gold_v2_rows
    )

    # 11. Hard safety invariants: zero Layer-3 poisoning, zero eval overlap, exact v7_hw85_full buckets
    lm_by_dom = Counter()
    for r in merged:
        dom = str(r.get("domain") or "")
        lm = int(r["layer_mask"])
        lm_by_dom[(dom, lm)] += 1
        is_clean_d6 = (
            dom == "synth_hw"
            and r.get("bekern_version") == "full"
            and str(r.get("source") or "").startswith("hwsim_v01012_full")
        )
        if lm == 15 and dom not in ("multi_renderer_printed", "rare_printed", "neg_control") and not is_clean_d6:
            raise RuntimeError(f"LAYER-3 POISONING GUARD FAILED: domain={dom}, layer_mask={lm}, img={r['image']}")
        if lm == 15 and dom != "neg_control" and r.get("bekern_version") != "full":
            raise RuntimeError(f"LAYER-3 NON-FULL GUARD FAILED: domain={dom}, version={r.get('bekern_version')}")
        if b18.check_eval_overlap(r, eval_stems):
            raise RuntimeError(f"EVAL OVERLAP GUARD FAILED: {r['image']}")

    pairs = [(r["image"], "", r.get("domain", "")) for r in merged]
    sampler = train_uni_v2.ArchivalStratifiedFullPageSampler(pairs, preset="v7_hw85_full")
    bucket_counts = sampler.bucket_counts()
    active_weights = {k: round(v, 4) for k, v in sampler.active_weights.items()}
    print(f"[iter19-manifest] Merged total={len(merged)} rows", flush=True)
    print(f"[iter19-manifest] (domain, layer_mask) counts: {dict(lm_by_dom)}", flush=True)
    print(f"[iter19-manifest] v7_hw85_full buckets: {bucket_counts}", flush=True)
    print(f"[iter19-manifest] v7_hw85_full active_weights: {active_weights}", flush=True)

    # Verify all 7 active v7_hw85_full buckets are populated
    for bkt in (
        "real_hw_archival",
        "real_hw_stitched",
        "real_hw_pseudo",
        "synth_hw",
        "multi_renderer_printed",
        "rare_printed",
        "neg_control",
    ):
        assert bucket_counts.get(bkt, 0) > 0, f"Empty required v7_hw85_full bucket: {bkt}"

    total_lm15 = sum(c for (_, lm), c in lm_by_dom.items() if lm == 15)
    total_lm14 = sum(c for (_, lm), c in lm_by_dom.items() if lm == 14)

    summary = {
        "total_rows": len(merged),
        "total_lm15": total_lm15,
        "total_lm14": total_lm14,
        "bekern_full_upgraded_rows": len(full_rows),
        "iter18_carried_rows": len(carry_rows),
        "rerender_full_v1_rows": len(rr_rows),
        "exp_d4_rows": len(d4_rows),
        "exp_d5_rows": len(d5_rows),
        "exp_d6_rows": len(d6_rows),
        "exp_d6_shards": len(d6_manifest_files),
        "real_hw_gold_v32_v4_rows": len(gold_rows),
        "real_hw_pseudo_v4_t4_rows": len(t4_rows),
        "real_hw_gold_v2_full_rows": len(gold_v2_rows),
        "eval_overlap_count": 0,
        "layer3_spans_lm15": dict(l3_spans),
        "domain_layer_mask_counts": {f"{d}:lm{lm}": c for (d, lm), c in sorted(lm_by_dom.items())},
        "v7_hw85_full_bucket_counts": bucket_counts,
        "v7_hw85_full_active_weights": active_weights,
    }

    with tempfile.TemporaryDirectory(prefix="iter19_manifest_") as td:
        tdir = Path(td)
        jsonl_path = tdir / "uni_fullpage_iter19_colab.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for r in merged:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        tar_path = tdir / "iter19_manifest.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(jsonl_path, arcname="iter19_data/uni_fullpage_iter19_colab.jsonl")

        summary_path = tdir / "manifest_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        tar_mb = tar_path.stat().st_size / (1024 * 1024)
        print(f"[iter19-manifest] Packed {tar_path.name} ({tar_mb:.2f} MB)", flush=True)

        if not args.no_upload:
            api.upload_file(
                path_or_fileobj=str(tar_path),
                path_in_repo=HF_OUT_TAR,
                repo_id=args.repo_id,
                repo_type="dataset",
                commit_message=f"iter19 Stage-2: upload iter19_manifest.tar.gz ({len(merged)} rows; lm15={total_lm15}, lm14={total_lm14}, rr={len(rr_rows)}, D6={len(d6_rows)}, gold_v32_v4={len(gold_rows)}, t4={len(t4_rows)}, gold_v2_full={len(gold_v2_rows)})",
            )
            api.upload_file(
                path_or_fileobj=str(jsonl_path),
                path_in_repo=HF_OUT_JSONL,
                repo_id=args.repo_id,
                repo_type="dataset",
                commit_message=f"iter19: upload uni_fullpage_iter19_colab.jsonl ({len(merged)} rows)",
            )
            api.upload_file(
                path_or_fileobj=str(summary_path),
                path_in_repo=HF_OUT_SUMMARY,
                repo_id=args.repo_id,
                repo_type="dataset",
                commit_message="iter19: upload manifest_summary.json",
            )
            print(f"[iter19-manifest] Uploaded cleanly to HF: {HF_OUT_TAR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

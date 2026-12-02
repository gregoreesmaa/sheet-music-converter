#!/usr/bin/env python3
"""Build compact 5,000-page Wave 4 input tar for Kaggle 2x T4 (`omr-ns-v4-wave4-gold-11k-t4`).

Mix (VARIANCE.md-compliant, 0 overlap with Waves 1-3 & local runs, 0 eval leakage, 100% commercial-clean):
  - Priority 1 (~2,000 pages): XML/score-backed GOLD candidates from
    `D:\\tmp\\hw_scale_100x\\pae_gold_matches_v2\\gold_candidates_ranked.jsonl`
    (prioritizing T4 string quartets, T5 lieder/choral, T3 piano, 19c-20c, bach <= 15%).
  - Priority 2 (~3,000 pages): Fresh real-HW pages from
    `D:\\tmp\\hw_scale_100x\\unified_real_hw_new_11k.jsonl`
    (prioritizing ALL 20c_21c + balanced 19c across archives).

Writes strictly to D:\\tmp (ZERO bytes on C:) and resizes any huge scan (> 1800 px long side)
to JPEG q=88 so the 5,000-page tar stays ~1.2-2.0 GB while preserving full 1536 px model input.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tmp-train" / "mvd"))
import harvest_real_hw_pseudolabels as h  # noqa: E402

P1_JSONL = Path(r"D:\tmp\hw_scale_100x\pae_gold_matches_v2\gold_candidates_ranked.jsonl")
P2_JSONL = Path(r"D:\tmp\hw_scale_100x\unified_real_hw_new_11k.jsonl")
OUT_TAR = Path(r"D:\tmp\ns_v4_wave4_input.tar")
OUT_META = Path(r"D:\tmp\ns_v4_wave4_input.meta.json")

TARGET_TOTAL = 5000
TARGET_P1 = 2000
MAX_BACH_P1 = 300  # <= 15% of 2,000
MAX_LONG_SIDE = 1800
JPEG_QUALITY = 88

# XML/MSCX first, then .krn
XML_EXTS = {".musicxml", ".mxl", ".mscx"}
SCORE_EXTS = {".musicxml", ".mxl", ".mscx", ".krn"}

TIER_ORDER = {
    "T4_string_quartet": 0,
    "T5_vocal_piano_lieder": 1,
    "T3_keyboard_piano": 2,
    "T_other_multistaff": 3,
    "T_single_or_unknown": 4,
}


def _collect_excluded_keys() -> Tuple[Set[str], Set[str]]:
    """Collect normalized filenames & stems already decoded/packed in Waves 1-3 and local runs."""
    excl_names: Set[str] = set()
    excl_stems: Set[str] = set()

    def _add(path_str: str) -> None:
        if not path_str:
            return
        p = Path(path_str)
        excl_names.add(p.name.lower())
        excl_stems.add(p.stem.lower())
        # Also strip numeric prefix like 00001_foo.jpg if present
        stem = p.stem.lower()
        if len(stem) > 6 and stem[:5].isdigit() and stem[5] == "_":
            excl_stems.add(stem[6:])

    # Wave 1: D:\tmp\unlabeled-10k-real\rism_hw
    w1_dir = Path(r"D:\tmp\unlabeled-10k-real\rism_hw")
    if w1_dir.is_dir():
        for p in w1_dir.rglob("*"):
            if p.is_file():
                _add(str(p))

    # Wave 3: D:\tmp\unlabeled_wave3_5000.tar
    w3_tar = Path(r"D:\tmp\unlabeled_wave3_5000.tar")
    if w3_tar.is_file():
        with tarfile.open(w3_tar, "r:*") as tf:
            try:
                m = tf.getmember("wave3_index.jsonl")
                for line in tf.extractfile(m).read().decode("utf-8").splitlines():  # type: ignore[union-attr]
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    for k in ("orig_path", "source_path", "image_path", "image_rel"):
                        if r.get(k):
                            _add(str(r[k]))
            except KeyError:
                pass

    # Local pseudo-label ledgers & manifests
    for d in Path(r"D:\tmp").glob("real-hw-pseudolabels-*"):
        for jf in list(d.glob("*.jsonl")) + list(d.glob("**/progress*.jsonl")):
            for line in jf.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    for k in ("image", "image_path", "image_rel"):
                        if r.get(k):
                            _add(str(r[k]))
                except Exception:
                    continue

    return excl_names, excl_stems


def _is_excluded(path_str: str, excl_names: Set[str], excl_stems: Set[str]) -> bool:
    p = Path(path_str)
    return p.name.lower() in excl_names or p.stem.lower() in excl_stems


def _is_bach(composer: str, title: str, path_str: str) -> bool:
    blob = f"{composer} {title} {path_str}".lower()
    return "bach" in blob


def _infer_p1_era(composer: str, archive: str) -> str:
    c = composer.lower()
    if "20c21c" in archive.lower() or any(
        k in c for k in ("paderewski", "ravel", "debussy", "stravinsky", "bartok", "prokofiev", "shostakovich", "szymanowski", "mahler", "elgar", "sibelius", "holst", "vaughan")
    ):
        return "20c_21c"
    if any(
        k in c for k in ("chopin", "beethoven", "schubert", "brahms", "mendelssohn", "schumann", "liszt", "verdi", "wagner", "dvorak", "tchaikovsky", "grieg", "franck", "faure", "saint-saens", "kurpinski", "moniuszko", "cornelius", "wolf", "bruckner", "berlioz", "rossini", "donizetti", "bellini", "weber")
    ):
        return "19c"
    return "18c19c"


def _select_priority1(
    excl_names: Set[str],
    excl_stems: Set[str],
    guard: h.EvalLeakageGuard,
) -> List[Dict[str, Any]]:
    raw_rows = [
        json.loads(l)
        for l in P1_JSONL.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    cands: List[Tuple[Tuple[int, int, int, float], Dict[str, Any]]] = []
    seen_paths: Set[str] = set()

    for r in raw_rows:
        if not r.get("is_file_on_disk"):
            continue
        img_str = str(r.get("image_path") or r.get("manuscript_page_path") or "").strip()
        score_str = str(r.get("matched_digital_score_path") or r.get("work_source_path") or "").strip()
        if not img_str or not score_str:
            continue
        if Path(score_str).suffix.lower() not in SCORE_EXTS:
            continue
        norm_img = img_str.replace("\\", "/").lower()
        if norm_img in seen_paths:
            continue
        if _is_excluded(img_str, excl_names, excl_stems):
            continue
        img_p = Path(img_str)
        if not img_p.is_file():
            continue

        arch = str(r.get("archive_source") or "rism_gold").strip()
        lic = str(r.get("manuscript_license") or "PDM 1.0").strip()
        comp = str(r.get("composer") or "").strip()
        title = str(r.get("title") or img_p.stem).strip()
        era = _infer_p1_era(comp, arch)

        ic = h.IndexCandidate(
            image_path=img_str,
            archive=arch,
            license=lic,
            composer=comp,
            title=title,
            era=era,
            style_bucket=f"gold_p1_{r.get('priority_tier') or 'other'}",
            eval_min_dhash_dist=r.get("eval_min_dhash_dist"),
        )
        ok_c, _ = h.check_commercial_purity(ic)
        if not ok_c:
            continue
        ok_e, _ = h.check_eval_leakage(ic, guard)
        if not ok_e:
            continue

        seen_paths.add(norm_img)
        tier = str(r.get("priority_tier") or "T_other_multistaff")
        tier_rank = TIER_ORDER.get(tier, 9)
        is_xml = 0 if Path(score_str).suffix.lower() in XML_EXTS else 1
        era_rank = 0 if era == "20c_21c" else (1 if era == "19c" else 2)
        conf = -float(r.get("match_confidence") or 0.0)
        cands.append(((tier_rank, is_xml, era_rank, conf), {
            "orig_path": img_str,
            "priority_group": "P1_gold_xml",
            "priority_tier": tier,
            "matched_digital_score_path": score_str,
            "digital_corpus": str(r.get("digital_corpus") or ""),
            "rism_id": str(r.get("rism_id") or ""),
            "canvas_idx": r.get("canvas_idx"),
            "archive": arch,
            "license": lic,
            "composer": comp,
            "title": title,
            "era": era,
            "style_bucket": f"gold_p1_{tier}",
        }))

    cands.sort(key=lambda x: x[0])

    selected: List[Dict[str, Any]] = []
    bach_count = 0
    for _, row in cands:
        if len(selected) >= TARGET_P1:
            break
        if _is_bach(row["composer"], row["title"], row["orig_path"]):
            if bach_count >= MAX_BACH_P1:
                continue
            bach_count += 1
        selected.append(row)
        excl_names.add(Path(row["orig_path"]).name.lower())
        excl_stems.add(Path(row["orig_path"]).stem.lower())

    print(
        f"[P1] Selected {len(selected)} / {len(cands)} eligible GOLD candidates "
        f"(bach={bach_count} = {100.0 * bach_count / max(1, len(selected)):.1f}%)"
    )
    return selected


def _select_priority2(
    target_n: int,
    excl_names: Set[str],
    excl_stems: Set[str],
    guard: h.EvalLeakageGuard,
) -> List[Dict[str, Any]]:
    raw_rows = [
        json.loads(l)
        for l in P2_JSONL.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    by_era_arch: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "20c_21c": defaultdict(list),
        "19c": defaultdict(list),
        "other": defaultdict(list),
    }
    seen_paths: Set[str] = set()
    seen_dhashes: Set[str] = set()

    for r in raw_rows:
        img_str = str(r.get("image_path") or r.get("image") or "").strip()
        if not img_str:
            continue
        norm_img = img_str.replace("\\", "/").lower()
        if norm_img in seen_paths:
            continue
        if _is_excluded(img_str, excl_names, excl_stems):
            continue
        dh = str(r.get("dhash") or "").strip().lower()
        if dh and dh in seen_dhashes:
            continue
        img_p = Path(img_str)
        if not img_p.is_file():
            continue

        arch_src = str(r.get("archive_source") or r.get("archive") or "unknown").strip()
        lic = str(r.get("license") or "PDM 1.0").strip()
        comp = str(r.get("composer") or "").strip()
        title = str(r.get("title") or img_p.stem).strip()
        era = str(r.get("era_bucket") or "unknown").strip()
        style = str(r.get("style_bucket") or arch_src).strip()
        tier = str(r.get("instrumentation_tier") or "unknown").strip()

        ic = h.IndexCandidate(
            image_path=img_str,
            archive=arch_src,
            license=lic,
            composer=comp,
            title=title,
            era=era,
            style_bucket=style,
            dhash=dh or None,
        )
        ok_c, _ = h.check_commercial_purity(ic)
        if not ok_c:
            continue
        ok_e, _ = h.check_eval_leakage(ic, guard)
        if not ok_e:
            continue

        seen_paths.add(norm_img)
        if dh:
            seen_dhashes.add(dh)

        bucket_key = "20c_21c" if era == "20c_21c" else ("19c" if era == "19c" else "other")
        by_era_arch[bucket_key][arch_src].append({
            "orig_path": img_str,
            "priority_group": f"P2_new11k_{bucket_key}",
            "priority_tier": tier,
            "matched_digital_score_path": "",
            "digital_corpus": "",
            "rism_id": str(r.get("rism_id") or ""),
            "canvas_idx": r.get("canvas_idx"),
            "archive": arch_src,
            "license": lic,
            "composer": comp,
            "title": title,
            "era": era,
            "style_bucket": style,
        })

    selected: List[Dict[str, Any]] = []

    def _round_robin_take(arch_map: Dict[str, List[Dict[str, Any]]], need: int) -> None:
        # Sort within each archive so T4/T3/T5 come before unknown
        tier_prio = {"T4": 0, "T3": 1, "T5": 2, "other_multistaff": 3}
        queues = {
            a: sorted(lst, key=lambda x: (tier_prio.get(x["priority_tier"], 9), x["orig_path"]))
            for a, lst in sorted(arch_map.items())
        }
        ptrs = {a: 0 for a in queues}
        keys = list(queues.keys())
        while len(selected) < need and keys:
            progressed = False
            for a in list(keys):
                if len(selected) >= need:
                    break
                if ptrs[a] < len(queues[a]):
                    selected.append(queues[a][ptrs[a]])
                    ptrs[a] += 1
                    progressed = True
                else:
                    keys.remove(a)
            if not progressed:
                break

    # 1) Take ALL eligible 20c_21c first
    _round_robin_take(by_era_arch["20c_21c"], target_n)
    n_20 = len(selected)
    # 2) Fill with balanced 19c across all 6 archive sources
    _round_robin_take(by_era_arch["19c"], target_n)
    n_19 = len(selected) - n_20
    # 3) If still under target_n, fill from other
    if len(selected) < target_n:
        _round_robin_take(by_era_arch["other"], target_n)
    n_oth = len(selected) - n_20 - n_19

    print(f"[P2] Selected {len(selected)} fresh 11k pages (20c_21c={n_20}, 19c={n_19}, other={n_oth})")
    return selected


def _encode_one(args: Tuple[int, Dict[str, Any]]) -> Tuple[int, Optional[bytes], str, Dict[str, Any]]:
    idx, row = args
    src = Path(row["orig_path"])
    group = row["priority_group"]
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in src.stem)[:60]
    rel = f"{group}/{idx:05d}_{safe_stem}.jpg"
    try:
        with Image.open(src) as im:
            im = im.convert("RGB")
            w, h_px = im.size
            if max(w, h_px) > MAX_LONG_SIDE:
                scale = MAX_LONG_SIDE / float(max(w, h_px))
                im = im.resize(
                    (max(1, int(round(w * scale))), max(1, int(round(h_px * scale)))),
                    Image.Resampling.LANCZOS,
                )
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
                data = buf.getvalue()
            elif src.suffix.lower() in (".jpg", ".jpeg"):
                data = src.read_bytes()
            else:
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
                data = buf.getvalue()
        out_row = dict(row)
        out_row["image_rel"] = rel
        return idx, data, rel, out_row
    except Exception as exc:  # noqa: BLE001
        print(f"WARN: failed image {src}: {exc}", flush=True)
        return idx, None, rel, row


def main() -> int:
    t0 = time.monotonic()
    guard = h.EvalLeakageGuard()
    excl_names, excl_stems = _collect_excluded_keys()
    print(f"[Dedup] Loaded {len(excl_names)} excluded filenames, {len(excl_stems)} stems from Waves 1-3 + local runs.")

    p1 = _select_priority1(excl_names, excl_stems, guard)
    p2 = _select_priority2(TARGET_TOTAL - len(p1), excl_names, excl_stems, guard)

    # Interleave P1 and P2 evenly across chunks so every 500-page chunk has both GOLD & 20c21c/19c!
    combined: List[Dict[str, Any]] = []
    i1 = i2 = 0
    while i1 < len(p1) or i2 < len(p2):
        for _ in range(2):
            if i1 < len(p1):
                combined.append(p1[i1])
                i1 += 1
        for _ in range(3):
            if i2 < len(p2):
                combined.append(p2[i2])
                i2 += 1

    print(f"[Pack] Encoding & packing {len(combined)} images -> {OUT_TAR} ...")
    tmp_tar = OUT_TAR.with_suffix(".tar.tmp")
    kept_rows: List[Dict[str, Any]] = []

    with tarfile.open(tmp_tar, "w") as tf:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for idx, data, rel, out_row in ex.map(_encode_one, enumerate(combined)):
                if data is None:
                    continue
                ti = tarfile.TarInfo(name=rel)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
                kept_rows.append(out_row)
                if len(kept_rows) % 1000 == 0:
                    print(f"  packed {len(kept_rows)}/{len(combined)} ({time.monotonic() - t0:.1f}s)", flush=True)

        idx_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in kept_rows) + "\n").encode("utf-8")
        ti = tarfile.TarInfo(name="wave4_index.jsonl")
        ti.size = len(idx_bytes)
        tf.addfile(ti, io.BytesIO(idx_bytes))

    os.replace(tmp_tar, OUT_TAR)
    size_mb = OUT_TAR.stat().st_size / (1024**2)

    meta = {
        "total_images": len(kept_rows),
        "tar_path": str(OUT_TAR),
        "tar_size_mb": round(size_mb, 2),
        "priority_groups": dict(Counter(r["priority_group"] for r in kept_rows)),
        "eras": dict(Counter(r["era"] for r in kept_rows)),
        "priority_tiers": dict(Counter(r["priority_tier"] for r in kept_rows)),
        "archives": dict(Counter(r["archive"] for r in kept_rows).most_common(20)),
        "licenses": dict(Counter(r["license"] for r in kept_rows)),
        "p1_bach_count": sum(
            1 for r in kept_rows
            if r["priority_group"] == "P1_gold_xml"
            and _is_bach(r["composer"], r["title"], r["orig_path"])
        ),
        "elapsed_secs": round(time.monotonic() - t0, 1),
    }
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] {OUT_TAR} ({size_mb:.1f} MB) in {time.monotonic() - t0:.1f}s")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

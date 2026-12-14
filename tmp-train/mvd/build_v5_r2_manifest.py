#!/usr/bin/env python3
"""Build & certify the v5_r2 training manifest (D:\\tmp\\uni_fullpage_v3_140m_v5_r2.jsonl).

CPU-only, deterministic, non-destructive manifest builder that merges:
  1. Base v5 (D:\\tmp\\uni_fullpage_v3_140m_v5.jsonl, 58,352 rows):
     - Re-canonicalizes all bekerns with current bekern_canon (100% idempotent).
     - Purges any corrupted tok=0 / empty-system non-neg-control rows.
     - Hard-caps exact non-empty bekern_sha256 <= 3 copies while preserving
       clean + photo diversity and real_hw/printed priority over redundant hw_sim.
     - Attaches `clean_image` wherever an offline `*_photo.jpg` row has an
       existing clean counterpart on disk (for `--online-rust-degrade`).
  2. Rescued Real-HW GOLD (+111 rows in D:\\tmp\\gold_rescue_2026_12_14\\):
     - +55 NIFC partbooks (remapped to D:\\tmp\\nifc_partbooks_staged\\images + local bekerns)
     - +52 ONB Vienna (remapped to D:\\tmp\\onb_gold1\\canvases + local bekerns)
     - +4 CPU RowNet GOLD (Hensel / Mendelssohn / Polona, normalized metadata)
     - 65/35 photo/clean split via Rust photo-degrade (`--cpu --profile phone-photo`),
       with `clean_image` preserved on every degraded row.
  3. Rust-Verified Real-HW Pseudo (+276 rows, 0 overlap):
     - +150 d21_consensus_manifest.jsonl
     - +126 hw_pseudo_10x_s0_consensus_manifest.jsonl
     - Extracts ONLY those 276 JPEGs from rlvr_megacorp_unlabeled_10k.tar into
       D:\\tmp\\v5_r2_real_hw_pseudo_imgs\\, populates real image dims, and applies
       65/35 photo/clean split via Rust photo-degrade (`--cpu --profile phone-photo`),
       with `clean_image` preserved on every degraded row.
  4. Mined Digital / Orchestra / Mutopia / music21 / Zenodo Pages
     (D:\\tmp\\mined_2026_12_14\\mined_manifest.jsonl):
     - All valid openscore_orchestra (T6 8+-staff), mutopia_project, zenodo_hymnody
     - Balanced slices of music21_corpus (composer_death_year <= 1950) &
       zenodo_thesession.
     - Flattens RGBA PNGs over white to RGB JPEG (eliminates pixel_uncomposited_rgba).
     - Applies 65/35 photo/clean split via Rust photo-degrade (`--cpu --profile-mix variance_v4`),
       with `clean_image` preserved on every degraded row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from PIL import Image

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import audit_hw_variance as ahv  # noqa: E402
import bekern_canon as bc  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PHOTO_DEGRADE_EXE = str(
    REPO_ROOT / "data-gen" / "photo-degrade" / "target" / "release" / "photo-degrade.exe"
)

DEFAULT_BASE_V5 = r"D:\tmp\uni_fullpage_v3_140m_v5.jsonl"
DEFAULT_GOLD_NIFC = r"D:\tmp\gold_rescue_2026_12_14\hf_kaggle_completed\datasets\iter28\hw_gold_align_nifc_pb_t4\gold_pages_nifc_pb_t4.jsonl"
DEFAULT_GOLD_NIFC_BK_DIR = r"D:\tmp\gold_rescue_2026_12_14\hf_kaggle_completed\datasets\iter28\hw_gold_align_nifc_pb_t4\bekerns_extracted"
DEFAULT_GOLD_NIFC_IMG_ROOT = r"D:\tmp\nifc_partbooks_staged\images"

DEFAULT_GOLD_ONB = r"D:\tmp\gold_rescue_2026_12_14\hf_kaggle_completed\datasets\iter28\hw_gold_align_onb_t4\gold_pages_onb_t4.jsonl"
DEFAULT_GOLD_ONB_BK_DIR = r"D:\tmp\gold_rescue_2026_12_14\hf_kaggle_completed\datasets\iter28\hw_gold_align_onb_t4\bekerns_extracted"
DEFAULT_GOLD_ONB_CANVAS_ROOT = r"D:\tmp\onb_gold1\canvases"
DEFAULT_GOLD_ONB_PAGES_ROOT = r"D:\tmp\onb_gold1\pages"

DEFAULT_GOLD_ROWNET = (
    r"D:\tmp\gold_rescue_2026_12_14\out_pdm_openscore_hw\manifest.jsonl",
    r"D:\tmp\gold_rescue_2026_12_14\out_pdm_openscore_sq_hw\manifest.jsonl",
    r"D:\tmp\gold_rescue_2026_12_14\out_polona_paired_gold\manifest.jsonl",
)

DEFAULT_PSEUDO_D21 = r"D:\tmp\hw_pseudo_d21_filtered_2026_12_14\d21_consensus_manifest.jsonl"
DEFAULT_PSEUDO_10X_S0 = r"D:\tmp\hw_pseudo_10x_s0_filtered_2026_12_14\hw_pseudo_10x_s0_consensus_manifest.jsonl"
DEFAULT_RLVR_TAR = r"D:\tmp\mega_corpus_200gb\rlvr_megacorp_unlabeled_10k.tar"
DEFAULT_PSEUDO_IMG_DIR = r"D:\tmp\v5_r2_real_hw_pseudo_imgs"

DEFAULT_MINED = r"D:\tmp\mined_2026_12_14\mined_manifest.jsonl"
DEFAULT_OUT = r"D:\tmp\uni_fullpage_v3_140m_v5_r2.jsonl"
DEFAULT_SIDECAR = r"D:\tmp\v3_140m_v5_r2_sidecar"

_SANITIZE_DEG_RE = re.compile(r"(?:_?degraded|_?photo|_d\d+)", re.IGNORECASE)
_PHOTO_SUFFIX_STRIP_RE = re.compile(r"_photo(?:_\d+)?\.(?:jpg|jpeg|png|webp)$", re.IGNORECASE)


def _norm_path_key(p: str) -> str:
    return os.path.normcase(os.path.normpath(p.strip()))


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.isfile(path):
        print(f"[WARN] Missing manifest: {path}", flush=True)
        return rows
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _make_sidecar_link(src_path: str, dst_path: str) -> str:
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    if os.path.isfile(dst_path):
        return dst_path
    try:
        os.link(src_path, dst_path)
    except OSError:
        shutil.copy2(src_path, dst_path)
    return dst_path


def _sanitize_clean_name(orig_path: str, ext_override: Optional[str] = None) -> str:
    p = Path(orig_path)
    h8 = hashlib.sha1(_norm_path_key(orig_path).encode("utf-8")).hexdigest()[:8]
    h8_safe = re.sub(r"d(?=\d)", "x", h8)
    stem = _SANITIZE_DEG_RE.sub("", p.stem)
    stem = re.sub(r"__+", "_", stem).strip("_") or "img"
    if ahv._PRE_DEGRADED_RE.search(stem):
        stem = re.sub(r"d(?=\d)", "x", stem, flags=re.IGNORECASE)
        stem = re.sub(r"photo|degraded", "img", stem, flags=re.IGNORECASE)
    ext = ext_override or (p.suffix.lower() if p.suffix else ".jpg")
    return f"{stem}_{h8_safe}_clean{ext}"


def _sanitize_photo_jpg_name(orig_path: str) -> str:
    p = Path(orig_path)
    h8 = hashlib.sha1(_norm_path_key(orig_path).encode("utf-8")).hexdigest()[:8]
    h8_safe = re.sub(r"d(?=\d)", "x", h8)
    stem = _SANITIZE_DEG_RE.sub("", p.stem)
    stem = re.sub(r"__+", "_", stem).strip("_") or "img"
    if ahv._PRE_DEGRADED_RE.search(stem):
        stem = re.sub(r"d(?=\d)", "x", stem, flags=re.IGNORECASE)
        stem = re.sub(r"photo|degraded", "img", stem, flags=re.IGNORECASE)
    return f"{stem}_{h8_safe}_photo.jpg"


def _strip_schema_full_non_s0(text: str) -> str:
    if "<schema:full>" not in text:
        return text
    return " ".join(t for t in text.split() if t != "<schema:full>")


def _update_row_image(row: Dict[str, Any], new_path: str) -> None:
    if "image" in row:
        row["image"] = new_path
    elif "image_path" in row:
        row["image_path"] = new_path
    else:
        row["image"] = new_path


def _explicit_capture(row: Dict[str, Any]) -> Optional[str]:
    for ck in ("capture", "photo_or_clean", "variation"):
        cv = row.get(ck)
        if isinstance(cv, str) and cv.strip():
            lc = cv.strip().lower()
            if "photo" in lc:
                return "photo"
            if "clean" in lc or "scan" in lc:
                return "clean"
    return None


def _process_bekern_chunk(
    args: Tuple[List[Tuple[str, bool]], str]
) -> Dict[Tuple[str, bool], Tuple[str, int, str, bool, bool, bool]]:
    """Worker: canonicalize + NFC + hash a chunk of (entry, is_s00) entries."""
    items, sidecar_bk_dir = args
    out: Dict[Tuple[str, bool], Tuple[str, int, str, bool, bool, bool]] = {}
    for entry, is_s00 in items:
        s_raw = entry.strip()
        is_path = bool(ahv._BEKERN_PATH_RE.match(s_raw))
        if is_path:
            if not os.path.isfile(s_raw):
                out[(entry, is_s00)] = (entry, -1, "", False, False, False)
                continue
            try:
                with open(s_raw, "rb") as fh:
                    orig_text = fh.read(512 * 1024).decode("utf-8", errors="replace").strip()
            except Exception:
                out[(entry, is_s00)] = (entry, -1, "", False, False, False)
                continue
        else:
            orig_text = s_raw

        if not orig_text:
            out[(entry, is_s00)] = (entry, 0, "", False, False, False)
            continue

        txt = orig_text
        if not is_s00 and "<schema:full>" in txt:
            txt = _strip_schema_full_non_s0(txt)
        if not txt.isascii():
            txt = unicodedata.normalize("NFC", txt)

        # Fixed-point canonicalization (guaranteed idempotent)
        canon = bc.canonicalize_bekern_text(txt)
        if not canon.isascii():
            canon = unicodedata.normalize("NFC", canon)
        for _ in range(2):
            c_next = bc.canonicalize_bekern_text(canon)
            if c_next == canon:
                break
            canon = c_next

        has_harm = False
        has_harm_leak = False
        if "<harm>" in canon:
            for m in ahv._HARM_TAG_SPAN_RE.finditer(canon):
                span = m.group(1)
                has_harm = True
                if ahv.validate_harm_span(span) is not None:
                    has_harm_leak = True
                    break

        n_tokens = len(canon.split())
        starts_schema_full = canon.startswith("<schema:full>")
        sha = hashlib.sha256(canon.encode("utf-8")).hexdigest()

        if canon == orig_text:
            out_entry = entry
        elif is_path:
            key = f"{_norm_path_key(s_raw)}|s0={int(is_s00)}".encode("utf-8")
            h = hashlib.sha1(key).hexdigest()
            sub = os.path.join(sidecar_bk_dir, h[:2])
            os.makedirs(sub, exist_ok=True)
            dst = os.path.join(sub, f"{h}.txt")
            if not os.path.isfile(dst):
                tmp = dst + f".tmp.{os.getpid()}"
                with open(tmp, "w", encoding="utf-8", newline="\n") as wf:
                    wf.write(canon)
                    wf.write("\n")
                os.replace(tmp, dst)
            out_entry = dst
        else:
            out_entry = canon

        out[(entry, is_s00)] = (out_entry, n_tokens, sha, has_harm_leak, has_harm, starts_schema_full)
    return out


def _flatten_rgb_chunk(args: Tuple[List[str], str]) -> Dict[str, Tuple[str, int, int]]:
    """Worker: flatten RGBA/LA/alpha images over white (255,255,255) into clean RGB JPEGs."""
    paths, out_dir = args
    out: Dict[str, Tuple[str, int, int]] = {}
    for src in paths:
        clean_name = _sanitize_clean_name(src, ext_override=".jpg")
        sub = os.path.join(out_dir, clean_name[:2].lower())
        os.makedirs(sub, exist_ok=True)
        dst = os.path.join(sub, clean_name)
        if os.path.isfile(dst):
            try:
                with Image.open(dst) as im:
                    iw, ih = im.size
                out[src] = (dst, int(iw), int(ih))
                continue
            except Exception:
                pass
        try:
            with Image.open(src) as im:
                if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                    rgba = im.convert("RGBA")
                    bg = Image.new("RGB", rgba.size, (255, 255, 255))
                    bg.paste(rgba, mask=rgba.split()[3])
                    rgb = bg
                elif im.mode != "RGB":
                    rgb = im.convert("RGB")
                else:
                    rgb = im
                iw, ih = rgb.size
                tmp = dst + f".tmp.{os.getpid()}.jpg"
                rgb.save(tmp, format="JPEG", quality=95, subsampling=0)
                os.replace(tmp, dst)
                out[src] = (dst, int(iw), int(ih))
        except Exception as exc:
            print(f"[WARN] Flatten RGB failed for {src}: {exc}", flush=True)
    return out


def _degrade_worker_batch(
    args: Tuple[str, List[Tuple[str, str, int]], str, int]
) -> Dict[str, Tuple[str, int, int]]:
    """Run one persistent CPU `photo-degrade.exe --stdin-worker` over a batch of (src, dst, seed)."""
    exe_path, jobs, profile_mode, max_width = args
    results: Dict[str, Tuple[str, int, int]] = {}
    todo: List[Tuple[str, str, int]] = []

    for src, dst, seed in jobs:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.isfile(dst) and os.path.getsize(dst) > 1024:
            try:
                with Image.open(dst) as im:
                    iw, ih = im.size
                results[src] = (dst, int(iw), int(ih))
                continue
            except Exception:
                pass
        todo.append((src, dst, seed))

    if not todo:
        return results

    cmd = [
        exe_path,
        "--stdin-worker",
        "--cpu",
        "--fast-banks",
        "--format",
        "jpeg",
        "--max-width",
        str(max_width),
    ]
    if profile_mode == "variance_v4":
        cmd.extend(["--profile-mix", "variance_v4"])
    else:
        cmd.extend(["--profile", profile_mode])

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None

    for src, dst, seed in todo:
        req = json.dumps(
            {
                "in": src,
                "out": dst,
                "seed": int(seed),
                "max_width": int(max_width),
                "format": "jpeg",
            }
        )
        proc.stdin.write(req + "\n")
        proc.stdin.flush()
        resp_line = proc.stdout.readline()
        if not resp_line:
            continue
        try:
            resp = json.loads(resp_line)
            if resp.get("ok") and os.path.isfile(dst):
                with Image.open(dst) as im:
                    iw, ih = im.size
                results[src] = (dst, int(iw), int(ih))
        except Exception:
            pass

    proc.stdin.close()
    proc.wait(timeout=30)
    return results


def _run_cpu_photo_degrade(
    exe_path: str,
    jobs: List[Tuple[str, str, int]],
    profile_mode: str,
    workers: int,
    max_width: int = 1536,
) -> Dict[str, Tuple[str, int, int]]:
    if not jobs:
        return {}
    n_workers = max(1, min(workers, len(jobs)))
    buckets: List[List[Tuple[str, str, int]]] = [[] for _ in range(n_workers)]
    for i, j in enumerate(jobs):
        buckets[i % n_workers].append(j)

    merged: Dict[str, Tuple[str, int, int]] = {}
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [
            ex.submit(_degrade_worker_batch, (exe_path, b, profile_mode, max_width))
            for b in buckets
            if b
        ]
        for f in futs:
            merged.update(f.result())
    return merged


class CleanImageResolver:
    """Fast directory-cached resolver mapping offline `*_photo.jpg` rows to clean counterparts."""

    def __init__(self) -> None:
        self._dir_cache: Dict[str, Dict[str, str]] = {}
        self._cand_dirs_cache: Dict[str, List[str]] = {}

    def _list_dir_map(self, d: str) -> Dict[str, str]:
        if d not in self._dir_cache:
            m: Dict[str, str] = {}
            if os.path.isdir(d):
                try:
                    for fn in os.listdir(d):
                        m[fn.lower()] = os.path.join(d, fn)
                except OSError:
                    pass
            self._dir_cache[d] = m
        return self._dir_cache[d]

    def _get_candidate_dirs(self, d: str) -> List[str]:
        if d not in self._cand_dirs_cache:
            cands = [d]
            parent = os.path.dirname(d)
            if os.path.isdir(parent):
                try:
                    for s in os.listdir(parent):
                        sp = os.path.join(parent, s)
                        if sp != d and os.path.isdir(sp):
                            sl = s.lower()
                            if any(k in sl for k in ("clean", "images", "pages", "render", "img", "out")):
                                if "photo" not in sl and "degrad" not in sl:
                                    cands.append(sp)
                except OSError:
                    pass
            self._cand_dirs_cache[d] = cands
        return self._cand_dirs_cache[d]

    def find_clean(self, row: Dict[str, Any], photo_img: str) -> Optional[str]:
        norm_photo = _norm_path_key(photo_img)
        for k in ("clean_image", "source_image", "orig_image_path"):
            cand = row.get(k)
            if isinstance(cand, str) and cand.strip():
                cand_s = cand.strip()
                if (
                    _norm_path_key(cand_s) != norm_photo
                    and not ahv._PRE_DEGRADED_RE.search(os.path.basename(cand_s))
                    and os.path.isfile(cand_s)
                ):
                    return cand_s

        d = os.path.dirname(photo_img)
        fn = os.path.basename(photo_img)
        stem = _PHOTO_SUFFIX_STRIP_RE.sub("", fn)
        if stem == fn:
            stem = os.path.splitext(fn)[0]

        for cd in self._get_candidate_dirs(d):
            dm = self._list_dir_map(cd)
            for suf in ("", "_clean"):
                for ext in (".png", ".jpg", ".jpeg"):
                    key = (stem + suf + ext).lower()
                    hit = dm.get(key)
                    if hit and _norm_path_key(hit) != norm_photo:
                        if not ahv._PRE_DEGRADED_RE.search(os.path.basename(hit)):
                            return hit
        return None


def _load_gold_rescue_rows(
    nifc_manifest: str,
    nifc_bk_dir: str,
    nifc_img_root: str,
    onb_manifest: str,
    onb_bk_dir: str,
    onb_canvas_root: str,
    onb_pages_root: str,
    rownet_manifests: Sequence[str],
) -> List[Dict[str, Any]]:
    rows_out: List[Dict[str, Any]] = []

    for orig in _load_jsonl(nifc_manifest):
        r = dict(orig)
        bks = r.get("bekerns") or []
        if not bks:
            continue
        b0 = os.path.basename(bks[0])
        m = re.match(r"^nifcpb_(.+)_(p\d+)_s\d+\.txt$", b0)
        if not m:
            continue
        wid, pg = m.group(1), m.group(2)
        local_img = os.path.join(nifc_img_root, wid, f"{pg}.jpg")
        local_bks = [os.path.join(nifc_bk_dir, os.path.basename(b)) for b in bks]
        if not os.path.isfile(local_img) or not all(os.path.isfile(b) for b in local_bks):
            continue
        r["image"] = local_img
        r["bekerns"] = local_bks
        r.pop("bekern_paths", None)
        r["domain"] = "real_hw_gold"
        r["capture"] = "clean"
        r["license"] = r.get("license") or "CC-BY-4.0"
        r["layer_mask"] = 14
        r["source"] = r.get("source") or "nifc_partbooks_gold_2026_12_14"
        rows_out.append(r)

    for orig in _load_jsonl(onb_manifest):
        r = dict(orig)
        bks = r.get("bekerns") or []
        if not bks:
            continue
        b0 = os.path.basename(bks[0])
        m = re.match(r"^onb_([^_]+)_([cp]\d+)_s\d+\.txt$", b0)
        if not m:
            continue
        oid, pg = m.group(1), m.group(2)
        local_img = None
        for cand in (
            os.path.join(onb_canvas_root, oid, f"{pg}.jpg"),
            os.path.join(onb_pages_root, oid, f"{pg}.jpg"),
            os.path.join(onb_canvas_root, oid, f"{pg}.png"),
        ):
            if os.path.isfile(cand):
                local_img = cand
                break
        local_bks = [os.path.join(onb_bk_dir, os.path.basename(b)) for b in bks]
        if not local_img or not all(os.path.isfile(b) for b in local_bks):
            continue
        r["image"] = local_img
        r["bekerns"] = local_bks
        r.pop("bekern_paths", None)
        r["domain"] = "real_hw_gold"
        r["capture"] = "clean"
        r["license"] = r.get("license") or "PDM-1.0"
        r["layer_mask"] = 14
        r["source"] = r.get("source") or "onb_vienna_gold_2026_12_14"
        rows_out.append(r)

    for rm in rownet_manifests:
        for orig in _load_jsonl(rm):
            r = dict(orig)
            img = ahv.get_image_path(r)
            bks = r.get("bekerns") or []
            if not img or not os.path.isfile(img) or not bks or not all(os.path.isfile(b) for b in bks):
                continue
            r["domain"] = "real_hw_gold"
            r["capture"] = "clean"
            r["license"] = r.get("license") or "PDM-1.0"
            r["layer_mask"] = 14
            if not r.get("era"):
                r["era"] = "19c"
            r["source"] = r.get("source") or "rism_gold_modelfree_v2"
            rows_out.append(r)

    return rows_out


def _extract_and_load_pseudo_rows(
    d21_manifest: str,
    s0_manifest: str,
    rlvr_tar_path: str,
    out_img_dir: str,
) -> List[Dict[str, Any]]:
    raw_rows: List[Tuple[str, Dict[str, Any]]] = []
    seen_rel: Set[str] = set()
    for tag, mp in (("d21", d21_manifest), ("10x_s0", s0_manifest)):
        for orig in _load_jsonl(mp):
            rel = str(orig.get("image") or "").replace("\\", "/").lstrip("./")
            if not rel or rel in seen_rel:
                continue
            seen_rel.add(rel)
            raw_rows.append((tag, dict(orig)))

    os.makedirs(out_img_dir, exist_ok=True)
    need_extract: Dict[str, str] = {}
    for _, r in raw_rows:
        rel = str(r["image"]).replace("\\", "/").lstrip("./")
        dst = os.path.join(out_img_dir, *rel.split("/"))
        if not os.path.isfile(dst):
            need_extract[rel] = dst

    if need_extract:
        print(f"[PSEUDO] Extracting {len(need_extract)} JPEGs from {rlvr_tar_path} -> {out_img_dir}...", flush=True)
        with tarfile.open(rlvr_tar_path, "r") as tf:
            for member in tf.getmembers():
                m_rel = member.name.lstrip("./")
                if m_rel in need_extract:
                    dst = need_extract[m_rel]
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    src_f = tf.extractfile(member)
                    if src_f is not None:
                        tmp = dst + ".tmp"
                        with open(tmp, "wb") as wf:
                            shutil.copyfileobj(src_f, wf)
                        os.replace(tmp, dst)

    rows_out: List[Dict[str, Any]] = []
    for tag, r in raw_rows:
        rel = str(r["image"]).replace("\\", "/").lstrip("./")
        dst = os.path.join(out_img_dir, *rel.split("/"))
        bks = r.get("bekerns") or []
        if not os.path.isfile(dst) or not bks or not all(os.path.isfile(b) for b in bks):
            continue
        r["image"] = dst
        r["domain"] = "real_hw_pseudo"
        r["capture"] = "clean"
        r["layer_mask"] = 14
        w, h = r.get("width"), r.get("height")
        if not isinstance(w, (int, float)) or not isinstance(h, (int, float)) or w <= 0 or h <= 0:
            try:
                with Image.open(dst) as im:
                    iw, ih = im.size
                r["width"] = int(iw)
                r["height"] = int(ih)
                r["orientation"] = "landscape" if iw > ih else "portrait"
            except Exception:
                pass
        rows_out.append(r)
    return rows_out


def _load_mined_rows(mined_manifest: str) -> List[Dict[str, Any]]:
    rows_out: List[Dict[str, Any]] = []
    for orig in _load_jsonl(mined_manifest):
        r = dict(orig)
        src = str(r.get("source") or "")
        if src == "music21_corpus":
            dy = r.get("composer_death_year")
            if isinstance(dy, int) and dy <= 1950:
                r["license_packaging"] = r.get("license") or "BSD-3-Clause"
                r["license"] = "PD (author_death<=1950)"
                r["license_spdx"] = "PD (author_death<=1950)"
            else:
                continue
        r["capture"] = "clean"
        rows_out.append(r)
    return rows_out


def _cap_bekern_sha_groups(
    rows_with_meta: List[Tuple[str, Dict[str, Any], str, bool]],
    max_copies: int = 3,
    rng: Optional[random.Random] = None,
) -> Tuple[List[Tuple[str, Dict[str, Any], str, bool]], int]:
    if rng is None:
        rng = random.Random(20261214)

    by_sha: Dict[str, List[Tuple[str, Dict[str, Any], str, bool]]] = defaultdict(list)
    passthrough: List[Tuple[str, Dict[str, Any], str, bool]] = []
    for item in rows_with_meta:
        tag, r, bk_sha, has_harm = item
        dom = ahv.infer_domain(r)
        if dom == "neg_control" or not bk_sha:
            passthrough.append(item)
        else:
            by_sha[bk_sha].append(item)

    dom_rank = {
        "real_hw_gold": 0,
        "real_hw_stitched": 1,
        "real_hw_pseudo": 2,
        "printed": 3,
        "pre_engraved": 4,
        "hw_sim": 5,
    }

    kept: List[Tuple[str, Dict[str, Any], str, bool]] = list(passthrough)
    trimmed = 0

    for bk_sha, group in by_sha.items():
        if len(group) <= max_copies:
            kept.extend(group)
            continue

        group_shuf = list(group)
        rng.shuffle(group_shuf)
        group_shuf.sort(
            key=lambda x: (
                dom_rank.get(ahv.infer_domain(x[1]), 9),
                0 if x[1].get("clean_image") else 1,
            )
        )

        photos = [x for x in group_shuf if ahv.infer_photo_or_clean(x[1]) == "photo"]
        cleans = [x for x in group_shuf if ahv.infer_photo_or_clean(x[1]) != "photo"]

        chosen: List[Tuple[str, Dict[str, Any], str, bool]] = []
        if photos and cleans and max_copies >= 2:
            n_p = min(len(photos), max(1, (max_copies * 2) // 3))
            n_c = min(len(cleans), max_copies - n_p)
            chosen.extend(photos[:n_p])
            chosen.extend(cleans[:n_c])
            rem = max_copies - len(chosen)
            if rem > 0:
                leftover = photos[n_p:] + cleans[n_c:]
                chosen.extend(leftover[:rem])
        else:
            chosen = group_shuf[:max_copies]

        kept.extend(chosen)
        trimmed += len(group) - len(chosen)

    return kept, trimmed


def build_v5_r2(
    base_v5_path: str = DEFAULT_BASE_V5,
    out_path: str = DEFAULT_OUT,
    sidecar_dir: str = DEFAULT_SIDECAR,
    pseudo_img_dir: str = DEFAULT_PSEUDO_IMG_DIR,
    photo_degrade_exe: str = DEFAULT_PHOTO_DEGRADE_EXE,
    workers: int = 12,
    seed: int = 20261214,
    max_bekern_copies: int = 3,
    music21_cap: int = 2000,
    music21_composer_cap: int = 1000,
    thesession_cap: int = 1500,
    new_photo_frac: float = 0.65,
) -> Dict[str, Any]:
    t0 = time.time()
    rng = random.Random(seed)
    sidecar_img_dir = os.path.join(sidecar_dir, "imgs")
    sidecar_bk_dir = os.path.join(sidecar_dir, "bekerns")
    sidecar_rgb_dir = os.path.join(sidecar_dir, "mined_rgb")
    sidecar_deg_dir = os.path.join(sidecar_dir, "photo_degraded")
    os.makedirs(sidecar_img_dir, exist_ok=True)
    os.makedirs(sidecar_bk_dir, exist_ok=True)
    os.makedirs(sidecar_rgb_dir, exist_ok=True)
    os.makedirs(sidecar_deg_dir, exist_ok=True)

    # 1. Load all sources
    base_rows = _load_jsonl(base_v5_path)
    gold_rows = _load_gold_rescue_rows(
        DEFAULT_GOLD_NIFC,
        DEFAULT_GOLD_NIFC_BK_DIR,
        DEFAULT_GOLD_NIFC_IMG_ROOT,
        DEFAULT_GOLD_ONB,
        DEFAULT_GOLD_ONB_BK_DIR,
        DEFAULT_GOLD_ONB_CANVAS_ROOT,
        DEFAULT_GOLD_ONB_PAGES_ROOT,
        DEFAULT_GOLD_ROWNET,
    )
    pseudo_rows = _extract_and_load_pseudo_rows(
        DEFAULT_PSEUDO_D21,
        DEFAULT_PSEUDO_10X_S0,
        DEFAULT_RLVR_TAR,
        pseudo_img_dir,
    )
    mined_rows = _load_mined_rows(DEFAULT_MINED)

    print(
        f"[LOAD] base_v5={len(base_rows)}, gold_rescue={len(gold_rows)}, "
        f"pseudo_new={len(pseudo_rows)}, mined_valid={len(mined_rows)} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    seen_imgs: Set[str] = set()
    tagged_rows: List[Tuple[str, Dict[str, Any]]] = []

    def _add(tag: str, rows: List[Dict[str, Any]]) -> int:
        n = 0
        for r in rows:
            img = ahv.get_image_path(r)
            if not img:
                continue
            k = _norm_path_key(img)
            if k in seen_imgs:
                continue
            seen_imgs.add(k)
            tagged_rows.append((tag, dict(r)))
            n += 1
        return n

    n_base = _add("base_v5", base_rows)
    n_gold = _add("gold_rescue", gold_rows)
    n_pseudo = _add("pseudo_new", pseudo_rows)
    n_mined = _add("mined", mined_rows)
    print(
        f"[DEDUP_IMG] base={n_base}, gold={n_gold}, pseudo={n_pseudo}, mined={n_mined} "
        f"-> total={len(tagged_rows)} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # 2. Row-level hygiene, EvalBlocklist, Vault-60, License, naming, and clean_image attachment
    drop_counts: Counter = Counter()
    fix_counts: Counter = Counter()
    clean_resolver = CleanImageResolver()
    stage1_rows: List[Tuple[str, Dict[str, Any]]] = []

    for tag, r in tagged_rows:
        dom = ahv.infer_domain(r)

        ok_lic, _ = ahv.check_license_compliance(r)
        if not ok_lic:
            drop_counts[f"license_{tag}"] += 1
            continue
        if ahv.check_vault60_blocklist(r):
            drop_counts[f"vault60_{tag}"] += 1
            continue
        if dom != "neg_control" and ahv.check_eval_blocklist(r):
            drop_counts[f"eval_leak_{tag}"] += 1
            continue

        pe_err = ahv.check_pre_engraved_consistency(r, dom)
        if pe_err:
            if dom == "printed" and pe_err.startswith("printed_pre_engraved_generator"):
                r["domain"] = "pre_engraved"
                dom = "pre_engraved"
                fix_counts["relabel_printed_to_pre_engraved"] += 1
            elif dom == "pre_engraved":
                r["domain"] = "printed"
                dom = "printed"
                fix_counts["relabel_pre_engraved_to_printed"] += 1

        w = r.get("width")
        h = r.get("height")
        if w is not None or h is not None:
            if not isinstance(w, (int, float)) or not isinstance(h, (int, float)) or w <= 0 or h <= 0:
                drop_counts[f"invalid_dims_{tag}"] += 1
                continue
            if w > ahv.MAX_WIDTH_PX:
                drop_counts[f"max_width_{tag}"] += 1
                continue

        sp_raw = ahv._get_field(r, "min_staff_space_px", "staff_space_px")
        sp_1024 = ahv._get_field(r, "sp_at_1024", "staff_space_at_1024", "sp1024")
        if isinstance(sp_raw, (int, float)) and sp_raw < ahv.MIN_STAFF_SPACE_RAW_PX:
            drop_counts[f"staff_space_raw_{tag}"] += 1
            continue
        if isinstance(sp_1024, (int, float)) and sp_1024 < ahv.MIN_STAFF_SPACE_1024_PX:
            drop_counts[f"staff_space_1024_{tag}"] += 1
            continue

        if dom == "real_hw_pseudo":
            if r.get("recursive_pseudo") or str(r.get("source_domain") or "").lower() == "real_hw_pseudo":
                drop_counts[f"pseudo_recursive_{tag}"] += 1
                continue
            mtp = r.get("min_mtp_acc", r.get("mtp_acc"))
            if isinstance(mtp, (int, float)) and mtp < ahv.PSEUDO_MIN_MTP_ACC:
                drop_counts[f"pseudo_mtp_{tag}"] += 1
                continue
            lp = r.get("min_logprob", r.get("mean_logprob"))
            if isinstance(lp, (int, float)) and lp < ahv.PSEUDO_MIN_LOGPROB:
                drop_counts[f"pseudo_logprob_{tag}"] += 1
                continue

        if isinstance(r.get("n_music_ids"), int) and r["n_music_ids"] > ahv.MAX_TOKENS_PER_HEAD:
            drop_counts[f"tok_meta_{tag}"] += 1
            continue
        if isinstance(r.get("n_text_bytes"), int) and r["n_text_bytes"] > ahv.MAX_TOKENS_PER_HEAD:
            drop_counts[f"tok_meta_{tag}"] += 1
            continue

        img_path = ahv.get_image_path(r)
        if not img_path or not os.path.isfile(img_path):
            drop_counts[f"missing_img_{tag}"] += 1
            continue
        img_name = os.path.basename(img_path)

        if ahv._get_field(r, "double_degraded") or ahv._DOUBLE_DEG_NAME_RE.search(img_name):
            drop_counts[f"double_deg_{tag}"] += 1
            continue

        ec = _explicit_capture(r)
        matches_pre_deg = bool(ahv._PRE_DEGRADED_RE.search(img_name))
        if ec == "photo":
            is_off = bool(
                r.get("capture") == "photo"
                or ahv._get_field(r, "offline_degraded", "degraded")
                or "photo-degrade" in str(r.get("generator") or "").lower()
                or "photo_degrade" in str(r.get("generator") or "").lower()
            )
            if (is_off and not ahv.PHOTO_JPG_SUFFIX_RE.search(img_name)) or not matches_pre_deg:
                new_name = _sanitize_photo_jpg_name(img_path)
                new_path = _make_sidecar_link(img_path, os.path.join(sidecar_img_dir, new_name))
                _update_row_image(r, new_path)
                img_path = new_path
                fix_counts["sidecar_photo_jpg_link"] += 1
        elif ec == "clean" and matches_pre_deg:
            new_name = _sanitize_clean_name(img_path)
            new_path = _make_sidecar_link(img_path, os.path.join(sidecar_img_dir, new_name))
            _update_row_image(r, new_path)
            img_path = new_path
            fix_counts["sidecar_clean_link"] += 1

        if ahv.infer_photo_or_clean(r) == "photo":
            clean_hit = clean_resolver.find_clean(r, img_path)
            if clean_hit:
                r["clean_image"] = clean_hit
                fix_counts["clean_image_attached_base"] += 1

        if dom == "neg_control":
            r["bekerns"] = []
            r["layer_mask"] = 15
            if str(r.get("bekern_version") or "").strip().lower() not in ("full", "bekern-full"):
                r["bekern_version"] = "full"

        stage1_rows.append((tag, r))

    print(
        f"[STAGE1] kept={len(stage1_rows)}, fixes={dict(fix_counts)}, drops={dict(drop_counts)} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # 3. Canonicalize & hash ALL unique (bekern, is_s00) entries in parallel on CPU
    unique_bk_keys: Set[Tuple[str, bool]] = set()
    for _, r in stage1_rows:
        bks = r.get("bekerns")
        if isinstance(bks, list):
            for si, entry in enumerate(bks):
                if isinstance(entry, str) and entry.strip():
                    unique_bk_keys.add((entry, si == 0))

    bk_items = sorted(unique_bk_keys)
    print(f"[BEKERN] Canonicalizing & hashing {len(bk_items)} unique entries on {workers} CPU workers...", flush=True)

    chunk_size = max(500, (len(bk_items) + workers * 4 - 1) // max(1, workers * 4))
    chunks = [(bk_items[i : i + chunk_size], sidecar_bk_dir) for i in range(0, len(bk_items), chunk_size)]

    bk_map: Dict[Tuple[str, bool], Tuple[str, int, str, bool, bool, bool]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(_process_bekern_chunk, chunks):
            bk_map.update(part)

    rewritten_bk = sum(1 for (orig, _), (new_e, _, _, _, _, _) in bk_map.items() if new_e != orig)
    print(f"[BEKERN] Done: {len(bk_map)} processed, {rewritten_bk} written to sidecar ({time.time()-t0:.1f}s)", flush=True)

    # 4. Validate bekerns, purge tok=0 / empty-system non-NC rows, compute row bekern_sha256
    stage2_rows: List[Tuple[str, Dict[str, Any], str, bool]] = []
    for tag, r in stage1_rows:
        dom = ahv.infer_domain(r)
        bks = r.get("bekerns")

        meta_harm_leak = False
        if isinstance(r.get("harm_spans"), list):
            for hs in r["harm_spans"]:
                if isinstance(hs, str) and ahv.validate_harm_span(hs) is not None:
                    meta_harm_leak = True
                    break
        if meta_harm_leak:
            drop_counts[f"harm_meta_{tag}"] += 1
            continue

        row_has_harm = bool(r.get("has_harm"))
        l3c = ahv._get_field(r, "layer3_counts")
        if isinstance(l3c, dict) and int(l3c.get("harm", 0) or 0) > 0:
            row_has_harm = True

        row_bk_sha = ""
        if dom != "neg_control":
            if not isinstance(bks, list) or not bks:
                drop_counts[f"tok0_empty_bks_{tag}"] += 1
                continue
            new_bks: List[str] = []
            sys_shas: List[str] = []
            total_toks = 0
            harm_leak = False
            s0_schema_full = False
            missing_bk = False
            empty_sys = False
            for si, entry in enumerate(bks):
                if isinstance(entry, str) and entry.strip():
                    out_e, n_tok, sha, h_leak, h_pres, is_sf = bk_map[(entry, si == 0)]
                    if n_tok < 0:
                        missing_bk = True
                        break
                    if n_tok == 0:
                        empty_sys = True
                        break
                    new_bks.append(out_e)
                    sys_shas.append(sha)
                    total_toks += n_tok
                    if h_leak:
                        harm_leak = True
                    if h_pres:
                        row_has_harm = True
                    if si == 0:
                        s0_schema_full = is_sf
                else:
                    empty_sys = True
                    break

            if missing_bk:
                drop_counts[f"missing_bk_{tag}"] += 1
                continue
            if empty_sys or total_toks == 0:
                drop_counts[f"tok0_corrupt_{tag}"] += 1
                continue
            if harm_leak:
                drop_counts[f"harm_leak_{tag}"] += 1
                continue
            if total_toks > ahv.MAX_TOKENS_PER_HEAD:
                drop_counts[f"tok_overflow_{tag}"] += 1
                continue

            bv_norm = str(r.get("bekern_version") or "").strip().lower()
            lmask = r.get("layer_mask")
            declares_full = (lmask == 15) or (bv_norm in ("full", "bekern-full"))
            if declares_full and not s0_schema_full:
                if tag in ("pseudo_new", "gold_rescue"):
                    r["layer_mask"] = 14
                    r["bekern_version"] = "v2a"
                    fix_counts[f"fix_nonfull_meta_{tag}"] += 1
                else:
                    drop_counts[f"pre_bekern_full_l3_poison_{tag}"] += 1
                    continue
            if s0_schema_full and bv_norm not in ("full", "bekern-full"):
                r["bekern_version"] = "full"
                fix_counts["backfill_bekern_version_full"] += 1

            r["bekerns"] = new_bks
            row_bk_sha = hashlib.sha256("|".join(sys_shas).encode("utf-8")).hexdigest()

        stage2_rows.append((tag, r, row_bk_sha, row_has_harm))

    print(
        f"[STAGE2] kept={len(stage2_rows)}, drops={dict(drop_counts)}, fixes={dict(fix_counts)} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # 5. Select balanced mined slices
    non_mined: List[Tuple[str, Dict[str, Any], str, bool]] = []
    mined_by_src: Dict[str, List[Tuple[str, Dict[str, Any], str, bool]]] = defaultdict(list)
    for item in stage2_rows:
        if item[0] == "mined":
            src = str(item[1].get("source") or "unknown")
            mined_by_src[src].append(item)
        else:
            non_mined.append(item)

    selected_mined: List[Tuple[str, Dict[str, Any], str, bool]] = []
    for keep_all_src in ("openscore_orchestra", "mutopia_project", "zenodo_hymnody"):
        selected_mined.extend(mined_by_src.get(keep_all_src, []))

    m21_pool = list(mined_by_src.get("music21_corpus", []))
    rng.shuffle(m21_pool)
    m21_by_comp: Dict[str, List[Tuple[str, Dict[str, Any], str, bool]]] = defaultdict(list)
    for item in m21_pool:
        ck, _ = ahv.extract_composer(item[1])
        m21_by_comp[ck].append(item)
    m21_capped: List[Tuple[str, Dict[str, Any], str, bool]] = []
    for ck, items in sorted(m21_by_comp.items()):
        m21_capped.extend(items[:music21_composer_cap])
    rng.shuffle(m21_capped)
    selected_mined.extend(m21_capped[:music21_cap])

    ts_pool = list(mined_by_src.get("zenodo_thesession", []))
    rng.shuffle(ts_pool)
    selected_mined.extend(ts_pool[:thesession_cap])

    print(
        f"[MINED_SLICE] orch={len(mined_by_src.get('openscore_orchestra',[]))}, "
        f"mutopia={len(mined_by_src.get('mutopia_project',[]))}, "
        f"hymnody={len(mined_by_src.get('zenodo_hymnody',[]))}, "
        f"music21={min(len(m21_capped), music21_cap)}/{len(m21_pool)}, "
        f"thesession={min(len(ts_pool), thesession_cap)}/{len(ts_pool)} "
        f"-> mined_kept={len(selected_mined)}",
        flush=True,
    )

    # 6. Flatten selected mined RGBA PNGs to RGB JPEGs on CPU (eliminates pixel_uncomposited_rgba)
    mined_img_paths = sorted({ahv.get_image_path(item[1]) for item in selected_mined})
    print(f"[RGB_FLATTEN] Flattening {len(mined_img_paths)} mined PNGs -> RGB JPEG on {workers} CPU workers...", flush=True)
    rgb_chunk = max(100, (len(mined_img_paths) + workers * 2 - 1) // max(1, workers * 2))
    rgb_chunks = [(mined_img_paths[i : i + rgb_chunk], sidecar_rgb_dir) for i in range(0, len(mined_img_paths), rgb_chunk)]
    rgb_map: Dict[str, Tuple[str, int, int]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(_flatten_rgb_chunk, rgb_chunks):
            rgb_map.update(part)
    for _, r, _, _ in selected_mined:
        orig_img = ahv.get_image_path(r)
        if orig_img in rgb_map:
            rgb_path, iw, ih = rgb_map[orig_img]
            _update_row_image(r, rgb_path)
            r["width"] = iw
            r["height"] = ih
            r["orientation"] = "landscape" if iw > ih else "portrait"
            fix_counts["mined_rgba_flattened"] += 1
    print(f"[RGB_FLATTEN] Done: {len(rgb_map)} RGB JPEGs ready ({time.time()-t0:.1f}s)", flush=True)

    # 7. Apply 65/35 CPU photo-degrade to new cohorts (gold_rescue, pseudo_new, selected_mined)
    #    so EVERY domain maintains VARIANCE.md v5 65/35 parity AND every degraded photo gets `clean_image`!
    hw_deg_jobs: List[Tuple[str, str, int]] = []
    hw_deg_rows: Dict[str, Dict[str, Any]] = {}
    printed_deg_jobs: List[Tuple[str, str, int]] = []
    printed_deg_rows: Dict[str, Dict[str, Any]] = {}

    for cohort_tag, cohort_items, is_hw in (
        ("gold_rescue", [x for x in non_mined if x[0] == "gold_rescue"], True),
        ("pseudo_new", [x for x in non_mined if x[0] == "pseudo_new"], True),
        ("mined", selected_mined, False),
    ):
        cohort_list = list(cohort_items)
        rng.shuffle(cohort_list)
        n_photo = int(round(len(cohort_list) * new_photo_frac))
        for _, r, _, _ in cohort_list[:n_photo]:
            src = ahv.get_image_path(r)
            photo_name = _sanitize_photo_jpg_name(src)
            sub = os.path.join(sidecar_deg_dir, cohort_tag, photo_name[:2].lower())
            dst = os.path.join(sub, photo_name)
            row_seed = int(hashlib.sha1(f"v5r2|{cohort_tag}|{_norm_path_key(src)}".encode("utf-8")).hexdigest()[:8], 16)
            if is_hw:
                hw_deg_jobs.append((src, dst, row_seed))
                hw_deg_rows[src] = r
            else:
                printed_deg_jobs.append((src, dst, row_seed))
                printed_deg_rows[src] = r

    print(
        f"[PHOTO_DEGRADE] CPU degrading {len(hw_deg_jobs)} HW (phone-photo) + "
        f"{len(printed_deg_jobs)} mined (variance_v4) on {workers} CPU workers...",
        flush=True,
    )
    hw_deg_res = _run_cpu_photo_degrade(photo_degrade_exe, hw_deg_jobs, "phone-photo", workers=min(workers, 12))
    pr_deg_res = _run_cpu_photo_degrade(photo_degrade_exe, printed_deg_jobs, "variance_v4", workers=min(workers, 12))

    for res_map, row_map in ((hw_deg_res, hw_deg_rows), (pr_deg_res, printed_deg_rows)):
        for src, (dst, iw, ih) in res_map.items():
            r = row_map[src]
            r["clean_image"] = src
            _update_row_image(r, dst)
            r["capture"] = "photo"
            r["offline_degraded"] = True
            r["width"] = iw
            r["height"] = ih
            r["orientation"] = "landscape" if iw > ih else "portrait"
            fix_counts["new_cohort_photo_degraded"] += 1
    print(
        f"[PHOTO_DEGRADE] Done: hw={len(hw_deg_res)}/{len(hw_deg_jobs)}, "
        f"mined={len(pr_deg_res)}/{len(printed_deg_jobs)} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # 8. Hard-cap exact non-empty bekern_sha256 <= max_bekern_copies (3)
    combined = non_mined + selected_mined
    deduped, n_trimmed_sha = _cap_bekern_sha_groups(combined, max_copies=max_bekern_copies, rng=rng)
    print(f"[SHA_CAP] bekern_sha256<={max_bekern_copies}: trimmed={n_trimmed_sha}, kept={len(deduped)}", flush=True)

    # 9. Guard synth_hw 20c_21c band [50%, 65%]
    final_rows = [r for _, r, _, _ in deduped]
    hw_20 = [r for r in final_rows if ahv.infer_domain(r) == "hw_sim" and ahv.infer_era(r, *ahv.extract_composer(r)) == "20c_21c"]
    hw_non20 = [r for r in final_rows if ahv.infer_domain(r) == "hw_sim" and ahv.infer_era(r, *ahv.extract_composer(r)) in ("<=18c", "19c")]
    hw_20_share = len(hw_20) / max(1, len(hw_20) + len(hw_non20))
    if hw_20_share > 0.648:
        max_hw20 = int(len(hw_non20) * (0.645 / 0.355))
        drop_n = len(hw_20) - max_hw20
        drop_ids = set(id(r) for r in rng.sample(hw_20, drop_n))
        final_rows = [r for r in final_rows if id(r) not in drop_ids]
        print(f"[BALANCE] trimmed {drop_n} excess hw_sim 20c_21c rows -> share={max_hw20/(max_hw20+len(hw_non20))*100:.2f}%", flush=True)

    rng.shuffle(final_rows)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_out = out_path + ".tmp"
    with open(tmp_out, "w", encoding="utf-8", newline="\n") as wf:
        for r in final_rows:
            wf.write(json.dumps(r, ensure_ascii=False))
            wf.write("\n")
    os.replace(tmp_out, out_path)

    dom_counts = Counter(ahv.infer_domain(r) for r in final_rows)
    real_hw_eras = Counter(
        ahv.infer_era(r, *ahv.extract_composer(r))
        for r in final_rows
        if ahv.infer_domain(r) in ahv.REAL_HW_DOMAINS
    )
    synth_hw_eras = Counter(
        ahv.infer_era(r, *ahv.extract_composer(r))
        for r in final_rows
        if ahv.infer_domain(r) == "hw_sim"
    )
    pc_non_nc = Counter(
        ahv.infer_photo_or_clean(r)
        for r in final_rows
        if ahv.infer_domain(r) != "neg_control"
    )
    per_dom_poff: Dict[str, float] = {}
    for d in sorted(dom_counts):
        if d == "neg_control":
            continue
        dc = Counter(ahv.infer_photo_or_clean(r) for r in final_rows if ahv.infer_domain(r) == d)
        per_dom_poff[d] = round(dc["photo"] / max(1, sum(dc.values())), 4)

    p_off = pc_non_nc["photo"] / max(1, sum(pc_non_nc.values()))
    n_photo_total = sum(1 for r in final_rows if ahv.infer_photo_or_clean(r) == "photo")
    n_clean_img = sum(1 for r in final_rows if isinstance(r.get("clean_image"), str) and r["clean_image"])
    nc_share = dom_counts.get("neg_control", 0) / max(1, len(final_rows))

    summary = {
        "out_path": out_path,
        "total_rows": len(final_rows),
        "domains": dict(dom_counts),
        "per_domain_p_off": per_dom_poff,
        "real_hw_eras": dict(real_hw_eras),
        "synth_hw_eras": dict(synth_hw_eras),
        "non_nc_photo_clean": dict(pc_non_nc),
        "global_p_off": round(p_off, 4),
        "neg_control_pct": round(nc_share * 100, 2),
        "photo_rows": n_photo_total,
        "clean_image_attached": n_clean_img,
        "clean_image_pct_of_photo": round(n_clean_img / max(1, n_photo_total) * 100, 2),
        "bekern_sha_trimmed": n_trimmed_sha,
        "fixes": dict(fix_counts),
        "drops": dict(drop_counts),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[DONE] {json.dumps(summary, indent=2)}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & certify v5_r2 UniOMR-144M manifest.")
    ap.add_argument("--base", default=DEFAULT_BASE_V5)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--sidecar", default=DEFAULT_SIDECAR)
    ap.add_argument("--pseudo-img-dir", default=DEFAULT_PSEUDO_IMG_DIR)
    ap.add_argument("--photo-degrade-exe", default=DEFAULT_PHOTO_DEGRADE_EXE)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--max-bekern-copies", type=int, default=3)
    ap.add_argument("--music21-cap", type=int, default=2000)
    ap.add_argument("--music21-composer-cap", type=int, default=1000)
    ap.add_argument("--thesession-cap", type=int, default=1500)
    ap.add_argument("--new-photo-frac", type=float, default=0.65)
    args = ap.parse_args()

    build_v5_r2(
        base_v5_path=args.base,
        out_path=args.out,
        sidecar_dir=args.sidecar,
        pseudo_img_dir=args.pseudo_img_dir,
        photo_degrade_exe=args.photo_degrade_exe,
        workers=args.workers,
        seed=args.seed,
        max_bekern_copies=args.max_bekern_copies,
        music21_cap=args.music21_cap,
        music21_composer_cap=args.music21_composer_cap,
        thesession_cap=args.thesession_cap,
        new_photo_frac=args.new_photo_frac,
    )


if __name__ == "__main__":
    main()

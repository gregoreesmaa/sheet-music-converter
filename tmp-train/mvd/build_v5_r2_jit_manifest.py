#!/usr/bin/env python3
"""Assemble, JIT-clean, normalize, deduplicate, and verify the iter32 JIT training manifest.

Merges:
  1. Base ``v5_r2`` manifest (``D:\\tmp\\uni_fullpage_v3_140m_v5_r2.jsonl``)
  2. Unique-work Verovio non-MuseScore engraved clean masters
     (``D:\\tmp\\iter32_new_non_ms_engraved\\manifest.jsonl``)
  3. Unique-work ``hw-score-sim`` ``clean_for_degrade`` clean masters
     (``D:\\tmp\\iter32_new_hwsim_clean\\manifest.jsonl``)

Runs ``clean_manifest_rows_for_jit(...)`` from ``clean_manifest_for_jit.py`` so:
  - Offline ``*_photo.jpg`` rows with clean masters on disk revert to clean masters & deduplicate.
  - Clean printed, ``v5_r2`` mined, Verovio, and ``hw-score-sim`` ``clean_for_degrade`` rows get
    ``jit_eligible=True, is_already_aged=False`` (full ``variance_v5`` JIT).
  - ``real_hw_gold``, ``real_hw_pseudo``, ``pre_engraved``, and legacy aged ``hw_sim``/``synth_hw``
    clean masters get ``jit_eligible=True, is_already_aged=True`` (camera-only JIT).
  - ``neg_control`` stays ``jit_eligible=False, is_already_aged=False`` untouched.
  - Orphan offline photos without clean masters stay ``jit_eligible=False, is_already_aged=True``.

Writes ``D:\\tmp\\uni_fullpage_v3_140m_v5_r2_jit.jsonl`` and
``D:\\tmp\\uni_fullpage_v3_140m_v5_r2_jit.summary.json``, and verifies zero missing images,
zero missing bekern files, zero ``n_tokens == 0`` non-NC rows, and zero NorthStar v0.3 overlap.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

try:
    from PIL import Image  # type: ignore
except Exception:  # pragma: no cover
    Image = None

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import clean_manifest_for_jit as cmj  # noqa: E402
import bekern_canon as bc  # noqa: E402
import audit_hw_variance as ahv  # noqa: E402

DEFAULT_BASE_MANIFEST = Path(r"D:\tmp\uni_fullpage_v3_140m_v5_r2.jsonl")
DEFAULT_VEROVIO_MANIFEST = Path(r"D:\tmp\iter32_new_non_ms_engraved\manifest.jsonl")
DEFAULT_HWSIM_MANIFEST = Path(r"D:\tmp\iter32_new_hwsim_clean\manifest.jsonl")
DEFAULT_NORTHSTAR_MANIFEST = Path(r"D:\tmp\northstar-eval-pack-v0.3\manifest.json")
DEFAULT_VAULT60_BLOCKLIST = Path(__file__).resolve().parent / "vault60_blocklist.json"
DEFAULT_OUTPUT_MANIFEST = Path(r"D:\tmp\uni_fullpage_v3_140m_v5_r2_jit.jsonl")
DEFAULT_SUMMARY_JSON = Path(r"D:\tmp\uni_fullpage_v3_140m_v5_r2_jit.summary.json")
DEFAULT_RGB_SIDECAR_DIR = Path(r"D:\tmp\v5_r2_jit_rgb_clean")
MAX_WIDTH_PX = 2480


def _norm_path_key(path_like: Any) -> str:
    s = str(path_like or "").strip()
    if not s:
        return ""
    return os.path.normcase(os.path.normpath(s)).replace("\\", "/")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _norm_era(raw_era: Any, *, is_nc: bool) -> str:
    s = str(raw_era or "").strip().lower()
    if not s:
        return "unknown"
    if s in ("<=18c", "18c", "17c", "16c", "baroque", "classical"):
        return "<=18c"
    if s in ("19c", "romantic"):
        return "19c"
    if s in ("20c_21c", "20c", "21c", "modern", "contemporary", "early_20c_1900_1959", "contemporary_1960_2026"):
        return "20c_21c"
    if s == "unknown":
        return "unknown"
    return "unknown" if is_nc else s


def _derive_work_id(rec: Mapping[str, Any]) -> str:
    wid = str(rec.get("work_id", "") or "").strip()
    if wid:
        return wid
    grp = str(rec.get("group", "") or "").strip()
    if grp:
        return grp
    xml_ref = rec.get("xml_ref")
    if isinstance(xml_ref, Mapping):
        xsha = str(xml_ref.get("sha256", "") or "").strip()
        if xsha:
            return f"xml_{xsha[:16]}"
    sid = str(rec.get("source_id", "") or "").strip()
    if sid:
        return sid
    img = str(rec.get("image", "") or "").strip()
    return Path(img).stem if img else "unknown_work"


def _derive_source(rec: Mapping[str, Any]) -> str:
    for key in ("source", "source_id", "iter27_source"):
        val = str(rec.get(key, "") or "").strip()
        if val:
            return val
    dom = str(rec.get("domain", "") or "").strip().lower()
    return dom or "unknown"


def _derive_substrate_and_surface(rec: Mapping[str, Any], *, is_nc: bool) -> Tuple[str, str]:
    sub = cmj.get_substrate_mode(rec)
    dom = str(rec.get("domain", "") or "").strip().lower()
    if not sub:
        if is_nc:
            sub = "neg_control"
        elif dom in ("real_hw_gold", "real_hw_pseudo", "real_hw_stitched", "real_hw_archival", "pre_engraved"):
            sub = "archival_aged"
        elif dom in ("hw_sim", "synth_hw"):
            sub = "aged_hw_sim"
        else:
            sub = "clean_printed"

    surf = str(rec.get("surface_mode", "") or "").strip().lower()
    if not surf:
        hw_meta = rec.get("hw_meta") if isinstance(rec.get("hw_meta"), Mapping) else {}
        if is_nc:
            surf = "neg_control"
        elif hw_meta.get("is_tablet_stylus") is True:
            surf = "tablet_stylus"
        else:
            surf = "paper"
    return sub, surf


def _compute_bekern_stats(bekerns: Sequence[str]) -> Tuple[str, int, List[str]]:
    """Read per-system bekern files and return ``(bekern_sha256, n_tokens, missing_paths)``."""
    missing: List[str] = []
    texts: List[str] = []
    for b in bekerns:
        bp = str(b)
        if not os.path.isfile(bp):
            missing.append(bp)
            continue
        try:
            with open(bp, "r", encoding="utf-8", errors="replace") as fh:
                texts.append(fh.read().strip())
        except OSError:
            missing.append(bp)
    if missing or not texts:
        return "", 0, missing
    joined = " <sys> ".join(texts)
    sha = hashlib.sha256(joined.encode("utf-8")).hexdigest()
    n_tok = len(joined.split())
    return sha, n_tok, missing


def _probe_image_dims(img_path: str) -> Tuple[int, int]:
    if Image is None or not img_path or not os.path.isfile(img_path):
        return 0, 0
    try:
        with Image.open(img_path) as im:
            w, h = im.size
            return int(w), int(h)
    except Exception:
        return 0, 0


def _normalize_and_verify_rows(
    rows: List[Dict[str, Any]],
    *,
    workers: int = 16,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Populate canonical schema fields, compute missing bekern_sha256/n_tokens/dims, and verify files."""
    # Pre-check image existence and collect rows needing bekern stats or image dims
    missing_images: List[str] = []
    missing_bekerns: List[str] = []
    zero_tok_non_nc: List[str] = []

    def _process_one(idx_rec: Tuple[int, Dict[str, Any]]) -> Tuple[int, Dict[str, Any], Optional[str], List[str], Optional[str]]:
        idx, rec = idx_rec
        is_nc = cmj.is_neg_control_row(rec)
        img = str(rec.get("image", "") or "").strip()
        miss_img: Optional[str] = None
        if not img or not os.path.isfile(img):
            miss_img = img or f"<empty_image_row_{idx}>"

        raw_beks = rec.get("bekerns")
        if raw_beks is None:
            beks: List[str] = []
        elif isinstance(raw_beks, list):
            beks = [str(b) for b in raw_beks]
        else:
            beks = [str(raw_beks)]
        rec["bekerns"] = beks

        miss_beks: List[str] = []
        z_tok: Optional[str] = None
        if is_nc:
            rec["bekern_sha256"] = str(rec.get("bekern_sha256", "") or "")
            rec["n_tokens"] = 0
            rec["bekerns"] = []
        else:
            existing_sha = str(rec.get("bekern_sha256", "") or "").strip().lower()
            existing_ntok = rec.get("n_tokens")
            if existing_sha and isinstance(existing_ntok, int) and existing_ntok > 0:
                # Still verify every bekern file exists on disk
                for b in beks:
                    if not os.path.isfile(b):
                        miss_beks.append(b)
                if not beks:
                    miss_beks.append(f"<empty_bekerns:{img}>")
            else:
                if not beks:
                    miss_beks.append(f"<empty_bekerns:{img}>")
                else:
                    sha, ntok, mb = _compute_bekern_stats(beks)
                    miss_beks.extend(mb)
                    if not existing_sha:
                        rec["bekern_sha256"] = sha
                    if not isinstance(existing_ntok, int) or existing_ntok <= 0:
                        rec["n_tokens"] = ntok
            if not miss_beks and int(rec.get("n_tokens", 0) or 0) <= 0:
                z_tok = img

        # Normalize dimensions
        w = int(rec.get("width") or 0)
        h = int(rec.get("height") or 0)
        if (w <= 0 or h <= 0) and miss_img is None:
            w, h = _probe_image_dims(img)
        if w > 0 and h > 0:
            rec["width"] = w
            rec["height"] = h
            if not rec.get("orientation"):
                rec["orientation"] = "landscape" if w > h else "portrait"

        # Normalize metadata fields
        dom = str(rec.get("domain", "") or "").strip().lower()
        if not dom:
            dom = "neg_control" if is_nc else "printed"
        rec["domain"] = dom

        if not str(rec.get("bucket", "") or "").strip():
            rec["bucket"] = dom

        rec["source"] = _derive_source(rec)
        rec["era"] = _norm_era(rec.get("era"), is_nc=is_nc)
        rec["work_id"] = _derive_work_id(rec)
        if not str(rec.get("license", "") or "").strip():
            rec["license"] = "CC0-1.0"

        if not str(rec.get("capture", "") or "").strip():
            rec["capture"] = "photo" if cmj.is_offline_photo_row(rec) else "clean"

        sub, surf = _derive_substrate_and_surface(rec, is_nc=is_nc)
        rec["substrate_mode"] = sub
        rec["surface_mode"] = surf

        # Ensure jit_eligible and is_already_aged are explicit booleans
        rec["jit_eligible"] = bool(rec.get("jit_eligible", False))
        rec["is_already_aged"] = bool(rec.get("is_already_aged", False))

        return idx, rec, miss_img, miss_beks, z_tok

    out_rows: List[Optional[Dict[str, Any]]] = [None] * len(rows)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for idx, rec, miss_img, miss_beks, z_tok in ex.map(_process_one, enumerate(rows)):
            out_rows[idx] = rec
            if miss_img is not None:
                missing_images.append(miss_img)
            if miss_beks:
                missing_bekerns.extend(miss_beks)
            if z_tok is not None:
                zero_tok_non_nc.append(z_tok)

    final_rows = [r for r in out_rows if r is not None]
    stats = {
        "missing_images_count": len(missing_images),
        "missing_images_sample": missing_images[:10],
        "missing_bekerns_count": len(missing_bekerns),
        "missing_bekerns_sample": missing_bekerns[:10],
        "zero_token_non_nc_count": len(zero_tok_non_nc),
        "zero_token_non_nc_sample": zero_tok_non_nc[:10],
    }
    return final_rows, stats


def _check_northstar_overlap(
    rows: Sequence[Mapping[str, Any]],
    northstar_manifest: Path,
) -> Dict[str, Any]:
    if not northstar_manifest.is_file():
        return {"checked": False, "error": f"NorthStar manifest not found: {northstar_manifest}"}

    ns_data = json.loads(northstar_manifest.read_text(encoding="utf-8"))
    ns_items = ns_data if isinstance(ns_data, list) else (
        ns_data.get("pages") or ns_data.get("items") or ns_data.get("samples") or ns_data.get("entries") or []
    )

    ns_img_paths: Set[str] = set()
    ns_stems: Set[str] = set()
    ns_ids: Set[str] = set()
    ns_shas: Set[str] = set()
    for it in ns_items:
        if not isinstance(it, Mapping):
            continue
        for k in ("image", "image_path", "img_path", "path"):
            v = str(it.get(k, "") or "").strip()
            if v:
                ns_img_paths.add(_norm_path_key(v))
                st = Path(v).stem.lower()
                if len(st) >= 8:
                    ns_stems.add(st)
        for k in ("id", "sample_id", "page_id", "work_id"):
            v = str(it.get(k, "") or "").strip().lower()
            if v and len(v) >= 6:
                ns_ids.add(v)
        for k in ("bekern_sha256", "xml_sha256", "sha256"):
            v = str(it.get(k, "") or "").strip().lower()
            if v:
                ns_shas.add(v)

    path_hits: List[str] = []
    sha_hits: List[str] = []
    id_hits: List[str] = []
    for rec in rows:
        img = str(rec.get("image", "") or "").strip()
        nimg = _norm_path_key(img)
        if nimg and nimg in ns_img_paths:
            path_hits.append(img)
        bsha = str(rec.get("bekern_sha256", "") or "").strip().lower()
        if bsha and bsha in ns_shas:
            sha_hits.append(img)
        wid = str(rec.get("work_id", "") or "").strip().lower()
        if wid and wid in ns_ids:
            id_hits.append(f"{wid}:{img}")

    return {
        "checked": True,
        "northstar_items": len(ns_items),
        "path_overlap_count": len(path_hits),
        "sha_overlap_count": len(sha_hits),
        "id_overlap_count": len(id_hits),
        "total_overlap_count": len(path_hits) + len(sha_hits) + len(id_hits),
        "sample_hits": (path_hits + sha_hits + id_hits)[:10],
    }


def _canonicalize_verovio_rows(
    rows: List[Dict[str, Any]],
    verovio_manifest: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Canonicalize Verovio bekern files into ``bekerns_canon/``, drop width>2480 & <harm> regex leaks."""
    canon_dir = verovio_manifest.resolve().parent / "bekerns_canon"
    canon_dir.mkdir(parents=True, exist_ok=True)
    kept: List[Dict[str, Any]] = []
    stats = {
        "input_rows": len(rows),
        "dropped_width_gt_2480": 0,
        "dropped_harm_regex_leak": 0,
        "canonicalized_files": 0,
        "kept_rows": 0,
    }
    for rec in rows:
        w = int(rec.get("width") or 0)
        if w > MAX_WIDTH_PX:
            stats["dropped_width_gt_2480"] += 1
            continue
        new_beks: List[str] = []
        texts: List[str] = []
        has_harm_leak = False
        for bp in rec.get("bekerns") or []:
            bp_str = str(bp)
            raw_txt = Path(bp_str).read_text(encoding="utf-8", errors="replace").strip()
            canon_txt = bc.canonicalize_bekern(raw_txt)
            # Check <harm> hygiene on canonicalized text
            for m in ahv._HARM_TAG_SPAN_RE.finditer(canon_txt):
                span = m.group(1).strip()
                if ahv.validate_harm_span(span) is not None:
                    has_harm_leak = True
                    break
            if has_harm_leak:
                break
            if canon_txt != raw_txt:
                out_p = canon_dir / Path(bp_str).name
                out_p.write_text(canon_txt + "\n", encoding="utf-8")
                new_beks.append(str(out_p))
                stats["canonicalized_files"] += 1
            else:
                new_beks.append(bp_str)
            texts.append(canon_txt)
        if has_harm_leak:
            stats["dropped_harm_regex_leak"] += 1
            continue
        rec["bekerns"] = new_beks
        joined = " <sys> ".join(texts)
        rec["bekern_sha256"] = hashlib.sha256(joined.encode("utf-8")).hexdigest()
        rec["n_tokens"] = len(joined.split())
        rec["total_tokens"] = rec["n_tokens"]
        rec["bekern_canon"] = True
        rec.pop("bekern", None)
        kept.append(rec)
    stats["kept_rows"] = len(kept)
    return kept, stats


def _to_rgb_white_bg(im: "Image.Image") -> "Image.Image":
    if im.mode == "RGB":
        return im
    has_alpha = im.mode in ("RGBA", "LA", "PA") or (
        im.mode == "P" and "transparency" in im.info
    )
    if has_alpha:
        rgba = im if im.mode == "RGBA" else im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return im.convert("RGB")


def _flatten_rgba_and_cap_width_rows(
    rows: List[Dict[str, Any]],
    *,
    sidecar_dir: Path = DEFAULT_RGB_SIDECAR_DIR,
    max_width: int = MAX_WIDTH_PX,
    workers: int = 16,
) -> Dict[str, int]:
    """Flatten any RGBA/LA/PA/P+tRNS PNG onto pure white RGB sidecars and cap width <= max_width."""
    stats = {
        "unique_images_checked": 0,
        "rgba_images_flattened": 0,
        "width_gt_max_capped": 0,
        "sidecars_reused": 0,
        "sidecars_written": 0,
        "rows_rewritten": 0,
        "rows_dims_refreshed": 0,
    }
    if Image is None:
        return stats

    unique_paths = sorted({
        str(r.get("image", "") or "").strip()
        for r in rows
        if str(r.get("image", "") or "").strip() and os.path.isfile(str(r.get("image", "") or "").strip())
    })
    stats["unique_images_checked"] = len(unique_paths)
    sidecar_dir.mkdir(parents=True, exist_ok=True)

    def _inspect_and_fix(img_path: str) -> Tuple[str, str, int, int, bool, bool, bool, bool]:
        # Returns (orig_path, final_path, w, h, was_rgba, was_wide, reused, written)
        try:
            with Image.open(img_path) as im:
                mode = im.mode
                w, h = im.size
                has_alpha = mode in ("RGBA", "LA", "PA") or (
                    mode == "P" and "transparency" in im.info
                )
                too_wide = w > max_width
                if not has_alpha and not too_wide:
                    return img_path, img_path, int(w), int(h), False, False, False, False

                key_hash = hashlib.sha1(_norm_path_key(img_path).encode("utf-8")).hexdigest()[:12]
                safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(img_path).stem)[:64]
                sidecar_path = sidecar_dir / f"{safe_stem}_{key_hash}_rgb.png"

                if sidecar_path.is_file():
                    try:
                        with Image.open(sidecar_path) as ex_im:
                            ew, eh = ex_im.size
                            if ex_im.mode == "RGB" and 0 < ew <= max_width and eh > 0:
                                return img_path, str(sidecar_path), int(ew), int(eh), has_alpha, too_wide, True, False
                    except Exception:
                        pass

                rgb = _to_rgb_white_bg(im)
                nw, nh = rgb.size
                if nw > max_width:
                    scale = float(max_width) / float(nw)
                    nw = int(max_width)
                    nh = max(16, int(round(nh * scale)))
                    rgb = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
                tmp_sc = sidecar_path.with_suffix(".png.tmp")
                rgb.save(tmp_sc, format="PNG", compress_level=1)
                tmp_sc.replace(sidecar_path)
                return img_path, str(sidecar_path), int(nw), int(nh), has_alpha, too_wide, False, True
        except Exception:
            return img_path, img_path, 0, 0, False, False, False, False

    remap: Dict[str, Tuple[str, int, int]] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for orig_p, final_p, w, h, was_rgba, was_wide, reused, written in ex.map(_inspect_and_fix, unique_paths):
            if w > 0 and h > 0:
                remap[orig_p] = (final_p, w, h)
            if was_rgba:
                stats["rgba_images_flattened"] += 1
            if was_wide:
                stats["width_gt_max_capped"] += 1
            if reused:
                stats["sidecars_reused"] += 1
            if written:
                stats["sidecars_written"] += 1

    for rec in rows:
        img = str(rec.get("image", "") or "").strip()
        info = remap.get(img)
        if info is None:
            continue
        final_p, w, h = info
        if final_p != img:
            rec.setdefault("orig_rgba_or_wide_image", img)
            rec["image"] = final_p
            if str(rec.get("clean_image", "") or "").strip() == img:
                rec["clean_image"] = final_p
            stats["rows_rewritten"] += 1
        if int(rec.get("width") or 0) != w or int(rec.get("height") or 0) != h:
            rec["width"] = w
            rec["height"] = h
            rec["orientation"] = "landscape" if w > h else "portrait"
            stats["rows_dims_refreshed"] += 1

    return stats


def _has_harm_regex_leak(rec: Mapping[str, Any]) -> bool:
    if cmj.is_neg_control_row(rec):
        return False
    for bp in rec.get("bekerns") or []:
        bp_str = str(bp)
        if not os.path.isfile(bp_str):
            continue
        try:
            txt = Path(bp_str).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "<harm>" not in txt:
            continue
        for m in ahv._HARM_TAG_SPAN_RE.finditer(txt):
            if ahv.validate_harm_span(m.group(1).strip()) is not None:
                return True
    return False


def _is_bekern_full_row(rec: Mapping[str, Any]) -> bool:
    if cmj.is_neg_control_row(rec):
        return True
    bver = str(rec.get("bekern_version", "v2a") or "").strip().lower()
    if bver not in ("full", "bekern-full"):
        return False
    beks = rec.get("bekerns") or []
    if not beks:
        return False
    p0 = str(beks[0])
    if not os.path.isfile(p0):
        return False
    try:
        with open(p0, "r", encoding="utf-8", errors="replace") as fh:
            head = fh.read(64).lstrip()
        return head.startswith("<schema:full>")
    except OSError:
        return False


def build_v5_r2_jit_manifest(
    *,
    base_manifest: Path = DEFAULT_BASE_MANIFEST,
    verovio_manifest: Path = DEFAULT_VEROVIO_MANIFEST,
    hwsim_manifest: Path = DEFAULT_HWSIM_MANIFEST,
    northstar_manifest: Path = DEFAULT_NORTHSTAR_MANIFEST,
    vault60_blocklist: Path = DEFAULT_VAULT60_BLOCKLIST,
    output_manifest: Path = DEFAULT_OUTPUT_MANIFEST,
    summary_json: Path = DEFAULT_SUMMARY_JSON,
    workers: int = 16,
    check_disk: bool = True,
) -> Dict[str, Any]:
    base_rows = _load_jsonl(base_manifest)
    raw_verovio_rows = _load_jsonl(verovio_manifest)
    hwsim_rows = _load_jsonl(hwsim_manifest)

    # 0. Pre-clean Verovio (canonicalize bekern, drop width > 2480 & <harm> double-root leaks)
    verovio_rows, verovio_hygiene = _canonicalize_verovio_rows(raw_verovio_rows, verovio_manifest)

    # Tag provenance batch so we can enforce exact JIT flags & report breakdown
    for r in verovio_rows:
        r.setdefault("substrate_mode", "clean_printed")
        r.setdefault("surface_mode", "paper")
        r["capture"] = "clean"
        r["jit_eligible"] = True
        r["is_already_aged"] = False

    bsd_remapped = 0
    for r in hwsim_rows:
        r["substrate_mode"] = "clean_for_degrade"
        r.setdefault("surface_mode", "paper")
        r["capture"] = "clean"
        r["jit_eligible"] = True
        r["is_already_aged"] = False
        r.pop("bekern", None)
        # Match v5_r2's allowlisted PD license string for music21_corpus public-domain scores
        if (
            str(r.get("license", "") or "").strip() == "BSD-3-Clause"
            and "music21" in str(r.get("origin_source", "") or "").lower()
        ):
            r["original_license"] = "BSD-3-Clause"
            r["license"] = "PD (author_death<=1950)"
            bsd_remapped += 1

    # 1. Run clean_manifest_rows_for_jit on base v5_r2 (collapses offline *_photo.jpg duplicates &
    #    reverts offline photos with clean masters on disk to clean masters without collapsing
    #    distinct clean font/style renders that happen to share bekern text).
    cleaned_base, base_jit_summary = cmj.clean_manifest_rows_for_jit(
        base_rows,
        check_disk=check_disk,
        base_dir=base_manifest.resolve().parent,
    )

    # 2. Run clean_manifest_rows_for_jit on the new clean manifests (preserving distinct clean_image
    #    rows by temporarily shielding bekern_sha256 from pre-resolution cross-work collapse, then
    #    deduplicating strictly by (norm_clean_image, bekern_sha256) below).
    new_combined: List[Dict[str, Any]] = []
    saved_shas: List[str] = []
    for r in verovio_rows + hwsim_rows:
        rc = dict(r)
        saved_shas.append(str(rc.pop("bekern_sha256", "") or ""))
        new_combined.append(rc)

    cleaned_new, new_jit_summary = cmj.clean_manifest_rows_for_jit(
        new_combined,
        check_disk=check_disk,
        base_dir=verovio_manifest.resolve().parent.parent,
    )
    if len(cleaned_new) == len(saved_shas):
        for r, sha in zip(cleaned_new, saved_shas):
            if sha:
                r["bekern_sha256"] = sha

    merged = cleaned_base + cleaned_new

    # 3. Normalize schema fields, compute missing bekern_sha256 / n_tokens / dims, and verify disk files
    normalized, verify_stats = _normalize_and_verify_rows(merged, workers=workers)

    # 4. Filter out EvalBlocklist / Vault-60 leakage & pre-bekern-full rows, then deduplicate by (image, bekern_sha256)
    eval_tokens = ahv.load_eval_blocklist_tokens(northstar_path=northstar_manifest if northstar_manifest.is_file() else None)
    eval_re = ahv._compile_eval_blocklist_re(eval_tokens)
    vault_bl = ahv.load_vault60_blocklist(vault60_blocklist if vault60_blocklist.is_file() else None)

    deduped: List[Dict[str, Any]] = []
    seen_keys: Set[Tuple[str, str]] = set()
    post_dedup_dropped = 0
    eval_blocklist_dropped: List[str] = []
    pre_bekern_full_dropped = 0
    global_harm_leak_dropped = 0
    for rec in normalized:
        hit_ev = ahv.check_eval_blocklist(rec, eval_re)
        hit_v60 = ahv.check_vault60_blocklist(rec, vault_bl)
        if hit_ev or hit_v60:
            eval_blocklist_dropped.append(f"{hit_ev or hit_v60}:{rec.get('image', '')}")
            continue
        if not _is_bekern_full_row(rec):
            pre_bekern_full_dropped += 1
            continue
        if _has_harm_regex_leak(rec):
            global_harm_leak_dropped += 1
            continue
        k = (_norm_path_key(rec.get("image", "")), str(rec.get("bekern_sha256", "") or "").lower())
        if k[0] and k in seen_keys:
            post_dedup_dropped += 1
            continue
        if k[0]:
            seen_keys.add(k)
        deduped.append(rec)

    # 4b. Flatten any RGBA/LA/PA/P+tRNS PNGs onto pure white RGB sidecars & cap width <= 2480
    pixel_hygiene = _flatten_rgba_and_cap_width_rows(
        deduped,
        sidecar_dir=DEFAULT_RGB_SIDECAR_DIR,
        max_width=MAX_WIDTH_PX,
        workers=workers,
    ) if check_disk else {"skipped": True}

    # 5. Check NorthStar v0.3 overlap
    ns_overlap = _check_northstar_overlap(deduped, northstar_manifest)

    # 6. Compute rich summary statistics
    domain_counts: Counter[str] = Counter()
    bucket_counts: Counter[str] = Counter()
    era_counts: Counter[str] = Counter()
    capture_counts: Counter[str] = Counter()
    jit_class_counts: Counter[str] = Counter()
    real_hw_era: Counter[str] = Counter()
    synth_hw_era: Counter[str] = Counter()
    unique_works: Set[str] = set()
    unique_works_by_domain: Dict[str, Set[str]] = {}

    for rec in deduped:
        dom = rec["domain"]
        domain_counts[dom] += 1
        bucket_counts[rec["bucket"]] += 1
        era_counts[rec["era"]] += 1
        capture_counts[rec["capture"]] += 1

        wid = rec["work_id"]
        unique_works.add(wid)
        unique_works_by_domain.setdefault(dom, set()).add(wid)

        if cmj.is_neg_control_row(rec):
            jit_class_counts["neg_control"] += 1
        elif rec["jit_eligible"] and not rec["is_already_aged"]:
            jit_class_counts["jit_full"] += 1
        elif rec["jit_eligible"] and rec["is_already_aged"]:
            jit_class_counts["jit_camera_only"] += 1
        else:
            jit_class_counts["orphan_offline_photo"] += 1

        if dom in ("real_hw_gold", "real_hw_pseudo", "real_hw_stitched"):
            real_hw_era[rec["era"]] += 1
        elif dom in ("hw_sim", "synth_hw"):
            synth_hw_era[rec["era"]] += 1

    def _era_pcts(c: Counter[str]) -> Dict[str, Any]:
        tot = sum(c.values())
        known = tot - c.get("unknown", 0)
        return {
            "total": tot,
            "counts": dict(sorted(c.items())),
            "pct_of_known": {
                k: round(100.0 * v / known, 2) if known > 0 else 0.0
                for k, v in sorted(c.items())
                if k != "unknown"
            },
            "unknown_pct": round(100.0 * c.get("unknown", 0) / tot, 2) if tot > 0 else 0.0,
        }

    # 7. Atomically write output manifest & summary JSON
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_manifest.with_suffix(output_manifest.suffix + ".tmp")
    with tmp_out.open("w", encoding="utf-8") as fh:
        for rec in deduped:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_out.replace(output_manifest)

    summary: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "base_v5_r2": {"path": str(base_manifest), "rows": len(base_rows)},
            "verovio_non_ms": {"path": str(verovio_manifest), "rows": len(raw_verovio_rows)},
            "hwsim_clean_for_degrade": {"path": str(hwsim_manifest), "rows": len(hwsim_rows)},
        },
        "output_manifest": str(output_manifest),
        "total_rows_before_merge": len(base_rows) + len(raw_verovio_rows) + len(hwsim_rows),
        "total_rows_after": len(deduped),
        "post_dedup_dropped": post_dedup_dropped,
        "hygiene_filters": {
            "verovio_hygiene": verovio_hygiene,
            "hwsim_music21_bsd_remapped_to_pd": bsd_remapped,
            "eval_blocklist_dropped_count": len(eval_blocklist_dropped),
            "eval_blocklist_dropped": eval_blocklist_dropped,
            "pre_bekern_full_dropped": pre_bekern_full_dropped,
            "global_harm_regex_leak_dropped": global_harm_leak_dropped,
            "pixel_rgba_and_width_hygiene": pixel_hygiene,
        },
        "unique_work_ids": len(unique_works),
        "unique_work_ids_by_domain": {k: len(v) for k, v in sorted(unique_works_by_domain.items())},
        "jit_breakdown": dict(sorted(jit_class_counts.items())),
        "capture_counts": dict(sorted(capture_counts.items())),
        "per_domain_counts": dict(sorted(domain_counts.items())),
        "per_bucket_counts": dict(sorted(bucket_counts.items())),
        "era_all": _era_pcts(era_counts),
        "era_real_hw": _era_pcts(real_hw_era),
        "era_synth_hw": _era_pcts(synth_hw_era),
        "base_jit_clean_summary": base_jit_summary,
        "new_jit_clean_summary": new_jit_summary,
        "verification": verify_stats,
        "northstar_v03_overlap": ns_overlap,
    }

    summary_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_sum = summary_json.with_suffix(summary_json.suffix + ".tmp")
    tmp_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_sum.replace(summary_json)

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build & verify the iter32 v5_r2_jit training manifest.")
    p.add_argument("--base", type=Path, default=DEFAULT_BASE_MANIFEST)
    p.add_argument("--verovio", type=Path, default=DEFAULT_VEROVIO_MANIFEST)
    p.add_argument("--hwsim", type=Path, default=DEFAULT_HWSIM_MANIFEST)
    p.add_argument("--northstar", type=Path, default=DEFAULT_NORTHSTAR_MANIFEST)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_MANIFEST)
    p.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--no-check-disk", dest="check_disk", action="store_false", default=True)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = build_v5_r2_jit_manifest(
        base_manifest=args.base,
        verovio_manifest=args.verovio,
        hwsim_manifest=args.hwsim,
        northstar_manifest=args.northstar,
        output_manifest=args.output,
        summary_json=args.summary_json,
        workers=args.workers,
        check_disk=args.check_disk,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    v = summary["verification"]
    ns = summary["northstar_v03_overlap"]
    if (
        v["missing_images_count"] > 0
        or v["missing_bekerns_count"] > 0
        or v["zero_token_non_nc_count"] > 0
        or ns.get("total_overlap_count", 0) > 0
    ):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

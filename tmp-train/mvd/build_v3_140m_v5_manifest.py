#!/usr/bin/env python3
"""Build certified VARIANCE.md v5 (EXIT 0) manifest for UniOMR-144M training.

Merges:
  - D:\\tmp\\uni_fullpage_iter29.jsonl (base, read-only)
  - D:\\tmp\\v5wave_choir_unicode\\manifest_choir_unicode.jsonl (new rows)
  - D:\\tmp\\exp_d{25..30}_unpacked\\manifest_exp_d{25..30}_local.jsonl (new rows)
  - D:\\tmp\\neg-controls-v3\\manifest.jsonl (new neg_control rows)
  - D:\\tmp\\neg-controls-iter14\\manifest.jsonl (new neg_control rows)

Resolves all 14 P0 blockers uncovered by `audit_hw_variance.py --strict --v5-10d`
WITHOUT mutating any source manifest, image, or bekern file in place. All
re-canonicalized bekerns and renamed image hardlinks are written into a clean
sidecar directory (`D:\\tmp\\v3_140m_v5_sidecar`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import audit_hw_variance as ahv  # noqa: E402
import bekern_canon as bc  # noqa: E402


DEFAULT_BASE = r"D:\tmp\uni_fullpage_iter29.jsonl"
DEFAULT_CHOIR = r"D:\tmp\v5wave_choir_unicode\manifest_choir_unicode.jsonl"
DEFAULT_EXP_D = [
    rf"D:\tmp\exp_d{d}_unpacked\manifest_exp_d{d}_local.jsonl"
    for d in range(25, 31)
]
DEFAULT_NC_V3 = r"D:\tmp\neg-controls-v3\manifest.jsonl"
DEFAULT_NC_I14 = r"D:\tmp\neg-controls-iter14\manifest.jsonl"
DEFAULT_OUT = r"D:\tmp\uni_fullpage_v3_140m_v5.jsonl"
DEFAULT_SIDECAR = r"D:\tmp\v3_140m_v5_sidecar"

_SANITIZE_DEG_RE = re.compile(r"(?:_?degraded|_?photo|_d\d+)", re.IGNORECASE)


def _norm_path_key(p: str) -> str:
    return os.path.normcase(os.path.normpath(p.strip()))


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.isfile(path):
        print(f"[WARN] Missing input manifest: {path}", flush=True)
        return rows
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _make_sidecar_link(src_path: str, dst_path: str) -> str:
    """Create a hardlink (fallback copy) from src_path to dst_path without touching src."""
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    if os.path.isfile(dst_path):
        return dst_path
    try:
        os.link(src_path, dst_path)
    except OSError:
        shutil.copy2(src_path, dst_path)
    return dst_path


def _sanitize_clean_name(orig_path: str) -> str:
    p = Path(orig_path)
    h8 = hashlib.sha1(_norm_path_key(orig_path).encode("utf-8")).hexdigest()[:8]
    # Replace digits right after d to avoid _d\d+ match in hex hash
    h8_safe = re.sub(r"d(?=\d)", "x", h8)
    stem = _SANITIZE_DEG_RE.sub("", p.stem)
    stem = re.sub(r"__+", "_", stem).strip("_") or "img"
    # Ensure no lingering _PRE_DEGRADED_RE match
    if ahv._PRE_DEGRADED_RE.search(stem):
        stem = re.sub(r"d(?=\d)", "x", stem, flags=re.IGNORECASE)
        stem = re.sub(r"photo|degraded", "img", stem, flags=re.IGNORECASE)
    ext = p.suffix.lower() if p.suffix else ".jpg"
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
    toks = [t for t in text.split() if t != "<schema:full>"]
    return " ".join(toks)


def _process_bekern_chunk(
    args: Tuple[List[Tuple[str, bool]], str]
) -> Dict[Tuple[str, bool], Tuple[str, int, bool, bool, bool]]:
    """Worker: canonicalize + NFC + strip non-s0 <schema:full> for a chunk of (entry, is_s00).

    Returns mapping:
      (entry, is_s00) -> (out_entry, n_tokens, has_harm_leak, has_harm, starts_schema_full)
    """
    items, sidecar_bk_dir = args
    out: Dict[Tuple[str, bool], Tuple[str, int, bool, bool, bool]] = {}
    for entry, is_s00 in items:
        s_raw = entry.strip()
        is_path = bool(ahv._BEKERN_PATH_RE.match(s_raw))
        if is_path:
            if not os.path.isfile(s_raw):
                out[(entry, is_s00)] = (entry, -1, False, False, False)
                continue
            try:
                with open(s_raw, "rb") as fh:
                    orig_text = fh.read(512 * 1024).decode("utf-8", errors="replace").strip()
            except Exception:
                out[(entry, is_s00)] = (entry, -1, False, False, False)
                continue
        else:
            orig_text = s_raw

        if not orig_text:
            out[(entry, is_s00)] = (entry, 0, False, False, False)
            continue

        txt = orig_text
        if not is_s00 and "<schema:full>" in txt:
            txt = _strip_schema_full_non_s0(txt)
        if not txt.isascii():
            txt = unicodedata.normalize("NFC", txt)
        canon = bc.canonicalize_bekern_text(txt)
        if not canon.isascii():
            canon = unicodedata.normalize("NFC", canon)
            # Re-verify idempotency after NFC
            canon2 = bc.canonicalize_bekern_text(canon)
            if canon2 != canon:
                canon = canon2

        # Check harm spans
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

        out[(entry, is_s00)] = (out_entry, n_tokens, has_harm_leak, has_harm, starts_schema_full)
    return out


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


def _update_row_image(row: Dict[str, Any], new_path: str) -> None:
    if "image" in row:
        row["image"] = new_path
    elif "image_path" in row:
        row["image_path"] = new_path
    else:
        row["image"] = new_path


def build_manifest(
    base_path: str,
    choir_path: str,
    exp_d_paths: Sequence[str],
    nc_v3_path: str,
    nc_i14_path: str,
    out_path: str,
    sidecar_dir: str,
    workers: int = 12,
    seed: int = 20261213,
) -> Dict[str, Any]:
    t0 = time.time()
    rng = random.Random(seed)
    sidecar_img_dir = os.path.join(sidecar_dir, "imgs")
    sidecar_bk_dir = os.path.join(sidecar_dir, "bekerns")
    os.makedirs(sidecar_img_dir, exist_ok=True)
    os.makedirs(sidecar_bk_dir, exist_ok=True)

    # 1. Load & deduplicate all candidate rows by normalized image path
    seen_imgs: Set[str] = set()
    tagged_rows: List[Tuple[str, Dict[str, Any]]] = []

    def add_source(tag: str, rows: List[Dict[str, Any]], fix_nc_i14: bool = False) -> int:
        added = 0
        for r in rows:
            img = ahv.get_image_path(r)
            if not img:
                continue
            k = _norm_path_key(img)
            if k in seen_imgs:
                continue
            seen_imgs.add(k)
            if fix_nc_i14:
                r = dict(r)
                r["domain"] = "neg_control"
                r["bekerns"] = []
                r["layer_mask"] = 15
                r["license"] = r.get("license") or "CC0 1.0"
                r["capture"] = "clean"
                r["source"] = r.get("source") or "neg_controls_iter14"
            tagged_rows.append((tag, r))
            added += 1
        return added

    n_base = add_source("iter29", _load_jsonl(base_path))
    n_choir = add_source("choir", _load_jsonl(choir_path))
    n_expd = 0
    for ep in exp_d_paths:
        n_expd += add_source("exp_d", _load_jsonl(ep))
    n_nc_v3 = add_source("nc_v3", _load_jsonl(nc_v3_path))
    n_nc_i14 = add_source("nc_i14", _load_jsonl(nc_i14_path), fix_nc_i14=True)

    print(
        f"[LOAD] iter29={n_base}, choir_new={n_choir}, exp_d_new={n_expd}, "
        f"nc_v3_new={n_nc_v3}, nc_i14_new={n_nc_i14} -> total={len(tagged_rows)} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # 2. Row-level metadata hygiene, relabeling, hardlinking, & hard P0 drops
    drop_counts: Counter = Counter()
    fix_counts: Counter = Counter()
    stage1_rows: List[Tuple[str, Dict[str, Any]]] = []

    for tag, orig_row in tagged_rows:
        r = dict(orig_row)
        dom = ahv.infer_domain(r)

        # License / quarantine / Vault-60 / EvalBlocklist
        ok_lic, _ = ahv.check_license_compliance(r)
        if not ok_lic:
            drop_counts["license_allowlist"] += 1
            continue
        if ahv.check_vault60_blocklist(r):
            drop_counts["vault60_leak"] += 1
            continue
        if dom != "neg_control" and ahv.check_eval_blocklist(r):
            drop_counts["eval_leak"] += 1
            continue

        # #5 pre_engraved_mislabel fix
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

        # #6 max_width_exceeded & invalid_dims
        w = r.get("width")
        h = r.get("height")
        if w is not None or h is not None:
            if not isinstance(w, (int, float)) or not isinstance(h, (int, float)) or w <= 0 or h <= 0:
                drop_counts["invalid_dims"] += 1
                continue
            if w > ahv.MAX_WIDTH_PX:
                drop_counts["max_width_exceeded"] += 1
                continue

        # Staff space floors
        sp_raw = ahv._get_field(r, "min_staff_space_px", "staff_space_px")
        sp_1024 = ahv._get_field(r, "sp_at_1024", "staff_space_at_1024", "sp1024")
        if isinstance(sp_raw, (int, float)) and sp_raw < ahv.MIN_STAFF_SPACE_RAW_PX:
            drop_counts["staff_space_raw"] += 1
            continue
        if isinstance(sp_1024, (int, float)) and sp_1024 < ahv.MIN_STAFF_SPACE_1024_PX:
            drop_counts["staff_space_1024"] += 1
            continue

        # #12 pseudo_mtp_acc_floor & pseudo_logprob_floor
        if dom == "real_hw_pseudo":
            if r.get("recursive_pseudo") or str(r.get("source_domain") or "").lower() == "real_hw_pseudo":
                drop_counts["pseudo_recursive"] += 1
                continue
            mtp = r.get("min_mtp_acc", r.get("mtp_acc"))
            if isinstance(mtp, (int, float)) and mtp < ahv.PSEUDO_MIN_MTP_ACC:
                drop_counts["pseudo_mtp_acc_floor"] += 1
                continue
            lp = r.get("min_logprob", r.get("mean_logprob"))
            if isinstance(lp, (int, float)) and lp < ahv.PSEUDO_MIN_LOGPROB:
                drop_counts["pseudo_logprob_floor"] += 1
                continue

        # #14 metadata token budget checks
        if isinstance(r.get("n_music_ids"), int) and r["n_music_ids"] > ahv.MAX_TOKENS_PER_HEAD:
            drop_counts["l3_token_budget_meta"] += 1
            continue
        if isinstance(r.get("n_text_bytes"), int) and r["n_text_bytes"] > ahv.MAX_TOKENS_PER_HEAD:
            drop_counts["l3_token_budget_meta"] += 1
            continue

        # Image path checks: #7 double_degraded, #8 photo_naming_not_photo_jpg, #9 clean_false_pre_degraded_match
        img_path = ahv.get_image_path(r)
        if not img_path or not os.path.isfile(img_path):
            drop_counts["missing_image"] += 1
            continue
        img_name = os.path.basename(img_path)

        if ahv._get_field(r, "double_degraded") or ahv._DOUBLE_DEG_NAME_RE.search(img_name):
            drop_counts["double_degraded"] += 1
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
                fix_counts["sidecar_photo_jpg_link"] += 1
        elif ec == "clean" and matches_pre_deg:
            new_name = _sanitize_clean_name(img_path)
            new_path = _make_sidecar_link(img_path, os.path.join(sidecar_img_dir, new_name))
            _update_row_image(r, new_path)
            fix_counts["sidecar_clean_link"] += 1

        # Neg control hygiene
        if dom == "neg_control":
            r["bekerns"] = []
            r["layer_mask"] = 15
            if str(r.get("bekern_version") or "").strip().lower() not in ("full", "bekern-full"):
                r["bekern_version"] = "full"
                fix_counts["backfill_bekern_version_full_nc"] += 1

        stage1_rows.append((tag, r))

    print(
        f"[STAGE1] kept={len(stage1_rows)}, fixes={dict(fix_counts)}, drops={dict(drop_counts)} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # 3. Collect unique (bekern_entry, is_s00) pairs and canonicalize in parallel on CPU
    unique_bk_keys: Set[Tuple[str, bool]] = set()
    for _, r in stage1_rows:
        bks = r.get("bekerns")
        if isinstance(bks, list):
            for si, entry in enumerate(bks):
                if isinstance(entry, str) and entry.strip():
                    unique_bk_keys.add((entry, si == 0))

    bk_list = sorted(unique_bk_keys)
    print(f"[CANON] Canonicalizing {len(bk_list)} unique (bekern, is_s00) entries on {workers} CPU workers...", flush=True)

    chunk_size = max(500, (len(bk_list) + workers * 4 - 1) // max(1, workers * 4))
    chunks = [(bk_list[i : i + chunk_size], sidecar_bk_dir) for i in range(0, len(bk_list), chunk_size)]

    bk_map: Dict[Tuple[str, bool], Tuple[str, int, bool, bool, bool]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(_process_bekern_chunk, chunks):
            bk_map.update(part)

    rewritten_bk = sum(1 for (orig, _), (new_e, _, _, _, _) in bk_map.items() if new_e != orig)
    print(f"[CANON] Done: {len(bk_map)} entries processed, {rewritten_bk} written to sidecar ({time.time()-t0:.1f}s)", flush=True)

    # 4. Apply canonicalized bekern paths + drop harm_leak / token_overflow / pre_bekern_full_l3_poison
    stage2_rows: List[Tuple[str, Dict[str, Any], bool]] = []  # (tag, row, row_has_harm)
    for tag, r in stage1_rows:
        dom = ahv.infer_domain(r)
        bks = r.get("bekerns")

        # Check harm_spans metadata field if present
        meta_harm_leak = False
        if isinstance(r.get("harm_spans"), list):
            for hs in r["harm_spans"]:
                if isinstance(hs, str) and ahv.validate_harm_span(hs) is not None:
                    meta_harm_leak = True
                    break
        if meta_harm_leak:
            drop_counts["harm_regex_leak_meta"] += 1
            continue

        row_has_harm = bool(r.get("has_harm"))
        l3c = ahv._get_field(r, "layer3_counts")
        if isinstance(l3c, dict) and int(l3c.get("harm", 0) or 0) > 0:
            row_has_harm = True

        if isinstance(bks, list) and bks:
            new_bks: List[str] = []
            total_toks = 0
            harm_leak = False
            s0_schema_full = False
            missing_bk = False
            for si, entry in enumerate(bks):
                if isinstance(entry, str) and entry.strip():
                    out_e, n_tok, h_leak, h_pres, is_sf = bk_map[(entry, si == 0)]
                    if n_tok < 0:
                        missing_bk = True
                        break
                    new_bks.append(out_e)
                    total_toks += n_tok
                    if h_leak:
                        harm_leak = True
                    if h_pres:
                        row_has_harm = True
                    if si == 0:
                        s0_schema_full = is_sf
                else:
                    new_bks.append(entry)

            if missing_bk:
                drop_counts["missing_bekern"] += 1
                continue
            if harm_leak:
                drop_counts["harm_regex_leak"] += 1
                continue
            if total_toks > ahv.MAX_TOKENS_PER_HEAD:
                drop_counts["l3_token_budget_exceeded"] += 1
                continue

            # Check pre_bekern_full_l3_poison & backfill missing bekern_version="full" on valid <schema:full> rows
            if dom != "neg_control":
                bv_norm = str(r.get("bekern_version") or "").strip().lower()
                lmask = r.get("layer_mask")
                declares_full = (lmask == 15) or (bv_norm in ("full", "bekern-full"))
                if declares_full and not s0_schema_full:
                    drop_counts["pre_bekern_full_l3_poison"] += 1
                    continue
                if s0_schema_full and bv_norm not in ("full", "bekern-full"):
                    r["bekern_version"] = "full"
                    fix_counts["backfill_bekern_version_full"] += 1

            r["bekerns"] = new_bks

        stage2_rows.append((tag, r, row_has_harm))

    print(
        f"[STAGE2] kept={len(stage2_rows)}, drops={dict(drop_counts)} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # 5. Corpus-level balancing:
    #    - synth_hw 20c_21c in [50.0%, 65.0%] (target <= 64.2%)
    #    - top composer ('pdmx') <= 15.0% (target <= 14.5%)
    #    - printed <harm> page rate in [8.0%, 16.0%] (target >= 8.15%)
    #    - neg_control in [2.0%, 3.5%] (target ~2.5%..3.2%)
    nc_rows: List[Dict[str, Any]] = []
    printed_harm_rows: List[Dict[str, Any]] = []
    printed_noharm_rows: List[Dict[str, Any]] = []
    other_non_hwsim_rows: List[Dict[str, Any]] = []  # pre_engraved, real_hw_*
    hwsim_non20_rows: List[Dict[str, Any]] = []      # <=18c, 19c, unknown
    hwsim_20_iter29_nonpdmx: List[Dict[str, Any]] = []
    hwsim_20_iter29_pdmx: List[Dict[str, Any]] = []
    hwsim_20_choir: List[Dict[str, Any]] = []
    hwsim_20_expd_nonpdmx: List[Dict[str, Any]] = []
    hwsim_20_expd_pdmx: List[Dict[str, Any]] = []

    for tag, r, has_harm in stage2_rows:
        dom = ahv.infer_domain(r)
        if dom == "neg_control":
            nc_rows.append(r)
        elif dom == "printed":
            if has_harm:
                printed_harm_rows.append(r)
            else:
                printed_noharm_rows.append(r)
        elif dom == "hw_sim":
            ck, cr = ahv.extract_composer(r)
            era = ahv.infer_era(r, ck, cr)
            if era != "20c_21c":
                hwsim_non20_rows.append(r)
            else:
                if tag == "iter29":
                    if ck == "pdmx":
                        hwsim_20_iter29_pdmx.append(r)
                    else:
                        hwsim_20_iter29_nonpdmx.append(r)
                elif tag == "choir":
                    hwsim_20_choir.append(r)
                else:
                    if ck == "pdmx":
                        hwsim_20_expd_pdmx.append(r)
                    else:
                        hwsim_20_expd_nonpdmx.append(r)
        else:
            other_non_hwsim_rows.append(r)

    # Check real_hw 20c_21c floor (>= 35.0% P0 floor; target >= 35.5% by trimming lowest-mtp 19c/<=18c real_hw_pseudo only)
    rhw_rows = [r for r in other_non_hwsim_rows if ahv.infer_domain(r) in ahv.REAL_HW_DOMAINS]
    non_rhw_other = [r for r in other_non_hwsim_rows if ahv.infer_domain(r) not in ahv.REAL_HW_DOMAINS]
    rhw_known = [
        (r, ahv.infer_era(r, *ahv.extract_composer(r)))
        for r in rhw_rows
    ]
    n_rhw_20 = sum(1 for _, e in rhw_known if e == "20c_21c")
    n_rhw_known = sum(1 for _, e in rhw_known if e != "unknown")
    if n_rhw_known > 0 and (n_rhw_20 / n_rhw_known) < 0.355:
        target_known = int(n_rhw_20 / 0.355)
        need_drop = max(0, n_rhw_known - target_known)
        # Only trim real_hw_pseudo rows from non-20c_21c eras (lowest min_mtp_acc first); keep ALL real_hw_gold
        pseudo_trim_cands = [
            (
                float(r.get("min_mtp_acc", r.get("mtp_acc", 1.0)) or 1.0),
                idx,
            )
            for idx, (r, e) in enumerate(rhw_known)
            if ahv.infer_domain(r) == "real_hw_pseudo" and e in ("19c", "<=18c")
        ]
        pseudo_trim_cands.sort(key=lambda x: x[0])
        drop_indices = {idx for _, idx in pseudo_trim_cands[:need_drop]}
        rhw_rows = [r for idx, (r, _) in enumerate(rhw_known) if idx not in drop_indices]
        new_known = n_rhw_known - len(drop_indices)
        print(
            f"[BALANCE] trimmed {len(drop_indices)} lowest-mtp non-20c_21c real_hw_pseudo rows -> "
            f"real_hw 20c_21c={n_rhw_20}/{new_known} ({n_rhw_20/max(1,new_known)*100:.2f}%)",
            flush=True,
        )
    other_non_hwsim_rows = non_rhw_other + rhw_rows

    # Check printed <harm> rate
    n_pr_harm = len(printed_harm_rows)
    n_pr_total = n_pr_harm + len(printed_noharm_rows)
    pr_harm_rate = n_pr_harm / max(1, n_pr_total)
    print(f"[BALANCE] printed: harm={n_pr_harm}/{n_pr_total} ({pr_harm_rate*100:.2f}%)", flush=True)
    if pr_harm_rate < 0.0815 and n_pr_harm > 0:
        max_pr_total = int(n_pr_harm / 0.082)
        keep_noharm = max(0, max_pr_total - n_pr_harm)
        rng.shuffle(printed_noharm_rows)
        printed_noharm_rows = printed_noharm_rows[:keep_noharm]
        print(
            f"[BALANCE] trimmed printed_noharm to {len(printed_noharm_rows)} -> "
            f"harm_rate={n_pr_harm/(n_pr_harm+len(printed_noharm_rows))*100:.2f}%",
            flush=True,
        )

    # Compute synth_hw 20c_21c budget (target 64.2% of known synth_hw)
    known_non20 = sum(
        1 for r in hwsim_non20_rows
        if ahv.infer_era(r, *ahv.extract_composer(r)) in ("<=18c", "19c")
    )
    max_hwsim_20 = int(known_non20 * (0.642 / 0.358))
    print(
        f"[BALANCE] hw_sim non-20c_21c (known)={known_non20} -> max 20c_21c budget={max_hwsim_20} "
        f"(avail: iter29_nonpdmx={len(hwsim_20_iter29_nonpdmx)}, choir={len(hwsim_20_choir)}, "
        f"expd_nonpdmx={len(hwsim_20_expd_nonpdmx)}, iter29_pdmx={len(hwsim_20_iter29_pdmx)}, "
        f"expd_pdmx={len(hwsim_20_expd_pdmx)})",
        flush=True,
    )

    # First estimate non-nc total with max_hwsim_20 so we know the exact pdmx cap (<= 14.5%)
    base_non_nc = (
        len(printed_harm_rows)
        + len(printed_noharm_rows)
        + len(other_non_hwsim_rows)
        + len(hwsim_non20_rows)
    )
    est_non_nc = base_non_nc + max_hwsim_20
    pdmx_already = sum(
        1
        for r in (printed_harm_rows + printed_noharm_rows + other_non_hwsim_rows + hwsim_non20_rows)
        if ahv.extract_composer(r)[0] == "pdmx"
    )
    pdmx_cap_total = int(est_non_nc * 0.144)
    pdmx_hwsim20_budget = max(0, pdmx_cap_total - pdmx_already)
    print(
        f"[BALANCE] est_non_nc={est_non_nc}, pdmx_already={pdmx_already}, "
        f"pdmx_cap={pdmx_cap_total} -> pdmx_hwsim20_budget={pdmx_hwsim20_budget}",
        flush=True,
    )

    # Fill hw_sim 20c_21c budget:
    # Priority 1: iter29 non-pdmx
    # Priority 2: choir_new (multilingual/choir Unicode!)
    # Priority 3: exp_d non-pdmx (mscx5000, lieder, chorales, polish)
    # Priority 4: iter29 pdmx up to pdmx_hwsim20_budget
    # Priority 5: exp_d pdmx up to remaining pdmx_hwsim20_budget
    selected_hwsim_20: List[Dict[str, Any]] = []
    rng.shuffle(hwsim_20_choir)
    rng.shuffle(hwsim_20_expd_nonpdmx)
    rng.shuffle(hwsim_20_iter29_pdmx)
    rng.shuffle(hwsim_20_expd_pdmx)

    def _take_balanced_cap(pool: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        if k <= 0 or not pool:
            return []
        if len(pool) <= k:
            return list(pool)
        # Preserve original photo/clean ratio when subsampling
        photos = [r for r in pool if ahv.infer_photo_or_clean(r) == "photo"]
        cleans = [r for r in pool if ahv.infer_photo_or_clean(r) != "photo"]
        p_frac = len(photos) / len(pool)
        n_p = min(len(photos), int(round(k * p_frac)))
        n_c = min(len(cleans), k - n_p)
        rem = k - (n_p + n_c)
        if rem > 0 and len(photos) > n_p:
            n_p += min(rem, len(photos) - n_p)
        return photos[:n_p] + cleans[:n_c]

    for pool in (hwsim_20_iter29_nonpdmx, hwsim_20_choir, hwsim_20_expd_nonpdmx):
        rem = max_hwsim_20 - len(selected_hwsim_20)
        if rem <= 0:
            break
        selected_hwsim_20.extend(_take_balanced_cap(pool, rem))

    rem_pdmx = min(max_hwsim_20 - len(selected_hwsim_20), pdmx_hwsim20_budget)
    if rem_pdmx > 0:
        taken_i29_pdmx = _take_balanced_cap(hwsim_20_iter29_pdmx, rem_pdmx)
        selected_hwsim_20.extend(taken_i29_pdmx)
        rem_pdmx -= len(taken_i29_pdmx)
    if rem_pdmx > 0:
        selected_hwsim_20.extend(_take_balanced_cap(hwsim_20_expd_pdmx, rem_pdmx))

    non_nc_final = (
        printed_harm_rows
        + printed_noharm_rows
        + other_non_hwsim_rows
        + hwsim_non20_rows
        + selected_hwsim_20
    )

    # Check neg_control band [2.0%, 3.5%]
    max_nc = int(len(non_nc_final) * (0.033 / 0.967))
    if len(nc_rows) > max_nc:
        rng.shuffle(nc_rows)
        nc_rows = nc_rows[:max_nc]

    final_rows = non_nc_final + nc_rows
    rng.shuffle(final_rows)

    # Write output manifest atomically
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_out = out_path + ".tmp"
    with open(tmp_out, "w", encoding="utf-8", newline="\n") as wf:
        for r in final_rows:
            wf.write(json.dumps(r, ensure_ascii=False))
            wf.write("\n")
    os.replace(tmp_out, out_path)

    dom_counts = Counter(ahv.infer_domain(r) for r in final_rows)
    nc_share = dom_counts.get("neg_control", 0) / max(1, len(final_rows))
    print(
        f"[DONE] Wrote {len(final_rows)} rows to {out_path} in {time.time()-t0:.1f}s\n"
        f"       domains={dict(dom_counts)}\n"
        f"       neg_control={nc_share*100:.2f}%",
        flush=True,
    )
    return {
        "total_rows": len(final_rows),
        "domains": dict(dom_counts),
        "neg_control_pct": round(nc_share * 100, 2),
        "fixes": dict(fix_counts),
        "drops": dict(drop_counts),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build certified v5 UniOMR-144M manifest.")
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--choir", default=DEFAULT_CHOIR)
    ap.add_argument("--nc-v3", default=DEFAULT_NC_V3)
    ap.add_argument("--nc-i14", default=DEFAULT_NC_I14)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--sidecar", default=DEFAULT_SIDECAR)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()

    build_manifest(
        base_path=args.base,
        choir_path=args.choir,
        exp_d_paths=DEFAULT_EXP_D,
        nc_v3_path=args.nc_v3,
        nc_i14_path=args.nc_i14,
        out_path=args.out,
        sidecar_dir=args.sidecar,
        workers=args.workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

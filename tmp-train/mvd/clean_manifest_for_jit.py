#!/usr/bin/env python3
"""Collapse offline pre-degraded ``*_photo.jpg`` manifest rows for Just-In-Time (JIT) degradation.

Reads any UniOMR full-page training JSONL manifest (e.g. ``v5`` or ``v5_r2``), identifies all
offline pre-degraded rows (``*_photo.jpg`` / ``photo_degraded=True`` / ``is_photo=True`` /
``capture="photo"``), and:

  1. When a clean sibling row for the same sheet exists in the manifest (matched by
     ``bekern_sha256``, ``bekerns`` tuple, ``clean_image``, or normalized clean stem), drops the
     offline photo duplicate(s) so exactly **1 unique clean/source row per sheet** remains.
  2. When no clean sibling exists in the manifest, resolves a clean source file from
     ``clean_image``, ``orig_path``, or sibling clean directories on disk (unless
     ``--no-check-disk``), reverting the row to the clean master and setting ``jit_eligible=True``.
  3. When a sheet exists ONLY as an orphan offline pre-degraded photo (no clean master in the
     manifest or on disk), keeps 1 unique row with ``jit_eligible=False`` (zero data loss, zero
     double-degradation).
  4. Leaves ``neg_control`` rows untouched (``jit_eligible=False``).
  5. Annotates every kept row with ``jit_eligible`` and ``is_already_aged`` so ``UniFullPageDataset``
     routes clean printed & ``clean_for_degrade`` ``hw_sim`` masters to full ``variance_v4`` JIT
     degradation and real HW / already-aged ``hw_sim`` sheets to ``camera_only`` phone-photo JIT.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_PHOTO_STEM_RE = re.compile(r"(_photo|_degraded|_phone|_deg)(?:_v\d+)?$", re.IGNORECASE)
_PHOTO_NAME_RE = re.compile(r"(_photo|_degraded|_phone|_deg)(?:_v\d+)?(?:\.[^.]+)?$", re.IGNORECASE)
_PHOTO_DIR_RE = re.compile(
    r"(?:photo[-_]?degrade|degraded\d*|images_photo|pages_photo|photo_variants|photo_pages|photo_renamed)",
    re.IGNORECASE,
)

_NEG_CONTROL_MARKERS: Tuple[str, ...] = ("neg_control", "neg-control", "negative_control")

_REAL_HW_DOMAINS = frozenset(
    (
        "real_hw_archival",
        "real_hw_stitched",
        "real_hw_pseudo",
        "real_hw_gold",
        "real_hw",
        "rism_pseudo",
        "pseudo_hw",
    )
)
_ARCHIVAL_AGED_DOMAINS = _REAL_HW_DOMAINS | frozenset(("pre_engraved",))
_SYNTH_HW_DOMAINS = frozenset(
    ("synth_hw", "synth_hw_8plus", "synth_hw_3plus", "synth_hw_1_2", "hw_sim", "hw")
)

_CLEAN_EXTS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp")


def is_neg_control_row(row: Mapping[str, Any]) -> bool:
    """Return True if ``row`` is a negative-control sample (must stay untouched by JIT)."""
    dom = str(row.get("domain", "") or "").strip().lower()
    if any(m in dom for m in _NEG_CONTROL_MARKERS):
        return True
    img = str(row.get("image", "") or "").replace("\\", "/").lower()
    if any(m in img for m in _NEG_CONTROL_MARKERS):
        return True
    return False


def is_offline_photo_path(path_like: Any) -> bool:
    """Return True if a path looks like an offline pre-degraded photo file."""
    norm = str(path_like or "").replace("\\", "/")
    if not norm:
        return False
    slash = norm.rfind("/")
    parent, name = (norm[:slash], norm[slash + 1 :]) if slash >= 0 else ("", norm)
    if _PHOTO_NAME_RE.search(name):
        return True
    if parent and _PHOTO_DIR_RE.search(parent):
        return True
    return False


def is_offline_photo_row(row: Mapping[str, Any]) -> bool:
    """Return True if ``row`` represents an offline pre-degraded photo variant."""
    if row.get("photo_degraded") is True or row.get("is_photo") is True:
        return True
    cap = str(row.get("capture", "") or "").strip().lower()
    if cap == "photo":
        return True
    cap_mode = str(row.get("capture_mode", "") or "").strip().lower()
    if cap_mode.startswith("photo"):
        return True
    return is_offline_photo_path(row.get("image", ""))


def get_substrate_mode(row: Mapping[str, Any]) -> str:
    """Extract normalized ``substrate_mode`` from top-level row or nested ``hw_meta``."""
    sm = row.get("substrate_mode")
    if sm is None and isinstance(row.get("hw_meta"), Mapping):
        sm = row["hw_meta"].get("substrate_mode")
    return str(sm or "").strip().lower()


def classify_is_already_aged(row: Mapping[str, Any]) -> bool:
    """Classify whether a sheet already has real or baked-in paper aging.

    - ``False``: clean printed sheets & ``hw_sim``/``synth_hw`` with
      ``substrate_mode == "clean_for_degrade"`` (eligible for FULL ``doc-photo-degrade``).
    - ``True``: real HW archival scans (``real_hw_*``, ``pre_engraved``) and legacy already-aged
      ``hw_sim`` PNGs (eligible for ``camera_only`` phone-photo JIT without double-aging).
    """
    if is_neg_control_row(row):
        return False
    if row.get("is_already_aged") is not None:
        return bool(row["is_already_aged"])
    dom = str(row.get("domain", "") or "").strip().lower()
    if dom in _ARCHIVAL_AGED_DOMAINS:
        return True
    if dom in _SYNTH_HW_DOMAINS:
        return get_substrate_mode(row) != "clean_for_degrade"
    return False


def _strip_photo_stem(path_str: str) -> str:
    stem = Path(path_str).stem
    return _PHOTO_STEM_RE.sub("", stem).lower()


def resolve_clean_source_path(
    row: Mapping[str, Any],
    *,
    check_disk: bool = True,
    base_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Resolve a clean master image path for an offline photo row, if available."""
    for key in ("clean_image", "orig_path"):
        val = row.get(key)
        if not val:
            continue
        cand = Path(str(val))
        if not cand.is_absolute() and base_dir is not None:
            cand = base_dir / cand
        if is_offline_photo_path(cand):
            continue
        if not check_disk or cand.is_file():
            return cand

    if not check_disk:
        return None

    img_raw = str(row.get("image", "") or "")
    if not img_raw:
        return None
    img_p = Path(img_raw)
    if not img_p.is_absolute() and base_dir is not None:
        img_p = base_dir / img_p
    clean_stem = _PHOTO_STEM_RE.sub("", img_p.stem)
    if not clean_stem or clean_stem == img_p.stem:
        return None

    parent = img_p.parent
    pname = parent.name.lower()
    cand_dirs: List[Path] = [parent]
    if pname in ("images_photo", "pages_photo", "photo", "photos", "photo_variants", "photo_pages"):
        gp = parent.parent
        mapped = pname.replace("_photo", "").replace("photo_variants", "pages").replace("photo_pages", "pages")
        for sub in (mapped, "images", "pages", "clean", "images_clean", "pages_clean"):
            d = gp / sub
            if d not in cand_dirs:
                cand_dirs.append(d)
        if gp not in cand_dirs:
            cand_dirs.append(gp)

    for d in cand_dirs:
        if not d.is_dir():
            continue
        for ext in _CLEAN_EXTS:
            c = d / f"{clean_stem}{ext}"
            if c.is_file():
                return c
    return None


def sheet_dedup_key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
    """Compute a canonical sheet identity key pairing clean & offline-photo rows of the same sheet."""
    bsha = str(row.get("bekern_sha256", "") or "").strip().lower()
    if bsha:
        return ("bsha", bsha)
    bekerns = row.get("bekerns")
    if isinstance(bekerns, (list, tuple)) and len(bekerns) > 0:
        norm_beks = tuple(str(b).replace("\\", "/").lower() for b in bekerns)
        return ("bekerns", norm_beks)
    clean_img = str(row.get("clean_image", "") or "").strip()
    if clean_img:
        return ("clean_image", clean_img.replace("\\", "/").lower())
    dom = str(row.get("domain", "") or "").strip().lower()
    img = str(row.get("image", "") or "")
    return ("stem", dom, _strip_photo_stem(img))


def clean_manifest_rows_for_jit(
    rows: Sequence[Mapping[str, Any]],
    *,
    check_disk: bool = True,
    base_dir: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Collapse offline photo duplicates and annotate rows for domain-aware JIT degradation.

    Returns ``(cleaned_rows, summary_dict)``.
    """
    rows_before = len(rows)
    offline_photo_rows_before = 0
    per_domain_before: Counter[str] = Counter()
    per_domain_after: Counter[str] = Counter()
    per_domain_photo_dropped: Counter[str] = Counter()
    per_domain_reverted: Counter[str] = Counter()
    per_domain_orphan: Counter[str] = Counter()
    per_domain_jit_full: Counter[str] = Counter()
    per_domain_jit_cam: Counter[str] = Counter()

    neg_rows: List[Dict[str, Any]] = []
    # Preserve deterministic insertion order across sheet groups
    groups: Dict[Tuple[Any, ...], List[Tuple[int, Dict[str, Any], bool]]] = defaultdict(list)

    for idx, raw in enumerate(rows):
        rec = dict(raw)
        dom = str(rec.get("domain", "") or "").strip().lower() or "unknown"
        per_domain_before[dom] += 1
        if is_neg_control_row(rec):
            rec["jit_eligible"] = False
            rec["is_already_aged"] = False
            neg_rows.append(rec)
            continue
        is_ph = is_offline_photo_row(rec)
        if is_ph:
            offline_photo_rows_before += 1
        key = sheet_dedup_key(rec)
        groups[key].append((idx, rec, is_ph))

    cleaned: List[Dict[str, Any]] = []
    photo_dups_dropped = 0
    photo_reverted_to_clean = 0
    orphan_photo_kept = 0
    jit_full_count = 0
    jit_cam_count = 0

    for _key, items in groups.items():
        cleans = [(i, r) for (i, r, is_ph) in items if not is_ph]
        photos = [(i, r) for (i, r, is_ph) in items if is_ph]

        if cleans:
            # Keep 1 unique clean row per sheet (first clean row wins; collapse all photo duplicates)
            _, keep_rec = cleans[0]
            dom = str(keep_rec.get("domain", "") or "").strip().lower() or "unknown"
            aged = classify_is_already_aged(keep_rec)
            keep_rec["jit_eligible"] = True
            keep_rec["is_already_aged"] = aged
            cleaned.append(keep_rec)
            per_domain_after[dom] += 1
            if aged:
                jit_cam_count += 1
                per_domain_jit_cam[dom] += 1
            else:
                jit_full_count += 1
                per_domain_jit_full[dom] += 1

            dropped_ph = len(photos)
            if dropped_ph > 0:
                photo_dups_dropped += dropped_ph
                per_domain_photo_dropped[dom] += dropped_ph
            continue

        # No clean sibling in manifest: check if any photo row resolves to a clean master
        _, first_ph = photos[0]
        dom = str(first_ph.get("domain", "") or "").strip().lower() or "unknown"
        clean_src: Optional[Path] = None
        chosen_rec = first_ph
        for _, cand_rec in photos:
            resolved = resolve_clean_source_path(cand_rec, check_disk=check_disk, base_dir=base_dir)
            if resolved is not None:
                clean_src = resolved
                chosen_rec = cand_rec
                break

        if clean_src is not None:
            orig_photo_img = str(chosen_rec.get("image", ""))
            chosen_rec["image"] = str(clean_src)
            chosen_rec["capture"] = "clean"
            if "capture_mode" in chosen_rec:
                chosen_rec["capture_mode"] = "clean"
            if "is_photo" in chosen_rec:
                chosen_rec["is_photo"] = False
            if "photo_degraded" in chosen_rec:
                chosen_rec["photo_degraded"] = False
            chosen_rec["replaced_offline_photo"] = orig_photo_img
            aged = classify_is_already_aged(chosen_rec)
            chosen_rec["jit_eligible"] = True
            chosen_rec["is_already_aged"] = aged
            cleaned.append(chosen_rec)
            per_domain_after[dom] += 1
            photo_reverted_to_clean += 1
            per_domain_reverted[dom] += 1
            if aged:
                jit_cam_count += 1
                per_domain_jit_cam[dom] += 1
            else:
                jit_full_count += 1
                per_domain_jit_full[dom] += 1
            if len(photos) > 1:
                extra_dropped = len(photos) - 1
                photo_dups_dropped += extra_dropped
                per_domain_photo_dropped[dom] += extra_dropped
        else:
            # Orphan offline photo (no clean master anywhere): keep 1 row with jit_eligible=False
            chosen_rec["jit_eligible"] = False
            chosen_rec["is_already_aged"] = True
            cleaned.append(chosen_rec)
            per_domain_after[dom] += 1
            orphan_photo_kept += 1
            per_domain_orphan[dom] += 1
            if len(photos) > 1:
                extra_dropped = len(photos) - 1
                photo_dups_dropped += extra_dropped
                per_domain_photo_dropped[dom] += extra_dropped

    # Append neg_control rows untouched
    for nr in neg_rows:
        dom = str(nr.get("domain", "") or "").strip().lower() or "neg_control"
        per_domain_after[dom] += 1
        cleaned.append(nr)

    all_doms = sorted(set(per_domain_before.keys()) | set(per_domain_after.keys()))
    per_domain_summary = {
        d: {
            "rows_before": int(per_domain_before[d]),
            "rows_after": int(per_domain_after[d]),
            "offline_photo_duplicates_dropped": int(per_domain_photo_dropped[d]),
            "reverted_to_clean": int(per_domain_reverted[d]),
            "orphan_offline_photo_kept": int(per_domain_orphan[d]),
            "jit_full": int(per_domain_jit_full[d]),
            "jit_camera_only": int(per_domain_jit_cam[d]),
        }
        for d in all_doms
    }

    summary: Dict[str, Any] = {
        "rows_before": int(rows_before),
        "rows_after": int(len(cleaned)),
        "unique_sheets_after": int(len(cleaned)),
        "offline_photo_rows_before": int(offline_photo_rows_before),
        "offline_photo_duplicates_dropped": int(photo_dups_dropped),
        "offline_photo_rows_reverted_to_clean": int(photo_reverted_to_clean),
        "orphan_offline_photo_rows_kept": int(orphan_photo_kept),
        "jit_eligible_rows": int(jit_full_count + jit_cam_count),
        "jit_full_rows": int(jit_full_count),
        "jit_camera_only_rows": int(jit_cam_count),
        "neg_control_rows": int(len(neg_rows)),
        "per_domain": per_domain_summary,
    }
    return cleaned, summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Collapse offline *_photo.jpg manifest rows back to unique clean/source sheets for JIT degradation."
    )
    p.add_argument("--input", required=True, type=Path, help="Input training JSONL manifest path.")
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output cleaned JIT JSONL manifest path (omit or pass --dry-run to inspect stats only).",
    )
    p.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional path to write the JSON summary report.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Compute and print summary stats without writing the cleaned JSONL.",
    )
    p.add_argument(
        "--no-check-disk",
        dest="check_disk",
        action="store_false",
        default=True,
        help="Do not stat disk paths when resolving clean_image/orig_path/sibling clean files.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    inp: Path = args.input
    if not inp.is_file():
        raise FileNotFoundError(f"Input manifest not found: {inp}")

    rows: List[Dict[str, Any]] = []
    with inp.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))

    cleaned, summary = clean_manifest_rows_for_jit(
        rows,
        check_disk=bool(args.check_disk),
        base_dir=inp.resolve().parent,
    )
    summary["input"] = str(inp)
    if args.output and not args.dry_run:
        out_p: Path = args.output
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
        with tmp_p.open("w", encoding="utf-8") as fh:
            for rec in cleaned:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp_p.replace(out_p)
        summary["output"] = str(out_p)

    if args.summary_json:
        sp: Path = args.summary_json
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

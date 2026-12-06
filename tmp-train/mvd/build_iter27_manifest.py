#!/usr/bin/env python3
"""Build the iter27 unified full-page training manifest (VARIANCE.md v5 compliant).

Cleanly merges:
  - Base sanitized iter26 manifest (`D:\\tmp\\uni_fullpage_iter26_clean_nhslash.jsonl`)
  - Wave 13 pruned pure-HW 19c-21c pseudo-labels (`layer_mask=14` enforced)
  - Wave 14a 20c_21c consensus pseudo-labels (`layer_mask=14` enforced)
  - Optional Wave 15b landscape pure-HW pseudo-labels (`layer_mask=14` enforced)
  - Optional EXP-D17..D20 strict-v4 synth_hw manifests (balanced/capped)

Enforces:
  1. Deduplication by normalized `(image, sha256)`
  2. Zero overlap with Global EvalBlocklist & sealed NorthStar-Vault-60
  3. Zero pure-pitched `nh-slash` leaks (`variance_v5_10d._RE_NH_SLASH_PITCHED`)
  4. Zero offending rows under `train_uni_v2.validate_bekern_full_gt_rows`
  5. Full `VARIANCE.md v5` era / domain / capture / orientation / layer_mask audit
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import audit_hw_variance as ahv  # noqa: E402
import train_uni_v2 as tuv  # noqa: E402
import variance_v5_10d as vv5  # noqa: E402


DEFAULT_BASE_MANIFEST = Path(r"D:\tmp\uni_fullpage_iter26_clean_nhslash.jsonl")
DEFAULT_WAVE13_MANIFEST = Path(r"D:\tmp\real-hw-pseudolabels-v4-wave13\manifest_wave13_pruned.jsonl")
DEFAULT_WAVE14A_MANIFEST = Path(r"D:\tmp\real-hw-pseudolabels-v4-wave14a\manifest_wave14a_consensus_local.jsonl")
DEFAULT_OUT_MANIFEST = Path(r"D:\tmp\uni_fullpage_iter27.jsonl")


def _norm_path(p: str) -> str:
    return str(p).strip().replace("\\", "/").lower()


def _extract_bekern_list(row: Dict[str, Any]) -> List[str]:
    bks = row.get("bekerns")
    if isinstance(bks, list):
        return [str(x) for x in bks if str(x).strip()]
    if isinstance(bks, str) and bks.strip():
        return [bks]
    bc = row.get("bekern_canon")
    if isinstance(bc, str) and bc.strip():
        return [bc]
    return []


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    return rows


def _check_eval_blocklist(row: Dict[str, Any]) -> Optional[str]:
    """Return matched Global EvalBlocklist token if row leaks any eval work."""
    hay_parts = [
        str(row.get("image", "")),
        str(row.get("group", "")),
        str(row.get("work_id", "")),
        str(row.get("archive_work_id", "")),
        str(row.get("title", "")),
    ]
    hay = " ".join(hay_parts).lower().replace("\\", "/")
    tokens = getattr(ahv, "EXPLICIT_EVAL_SUBSTRINGS", ())
    for tok in tokens:
        t = str(tok).strip().lower()
        if t and t in hay:
            return f"eval_blocklist:{t}"
    return None


def _text_has_nh_slash_pitched_leak(text: str) -> bool:
    """True iff `text` contains a pitched `nh-slash` note NOT preceded by `unpitched`."""
    if "nh-slash" not in text:
        return False
    toks = text.split()
    steps = {"A", "B", "C", "D", "E", "F", "G"}
    for i, tok in enumerate(toks):
        if tok != "nh-slash":
            continue
        # Canonical unpitched slash notation (`unpitched <dur> [dot] B 4 nh-slash`) is valid.
        pre = toks[max(0, i - 5) : i]
        if "unpitched" in pre:
            continue
        # Check pitched note immediately before (`... [A-G] <oct> [acc] nh-slash`) or after (`nh-slash [dot] [A-G] <oct>`).
        for j in range(max(0, i - 3), i):
            if toks[j] in steps and j + 1 < i and toks[j + 1].lstrip("-").isdigit():
                return True
        for j in range(i + 1, min(len(toks) - 1, i + 3)):
            if toks[j] in steps and toks[j + 1].lstrip("-").isdigit():
                return True
    return False


def _has_nh_slash_pitched_leak(bekerns: Sequence[str]) -> bool:
    for b in bekerns:
        text = b
        if "\n" not in b and " " not in b and (b.endswith(".txt") or b.endswith(".bekern")):
            p = Path(b)
            if p.is_file():
                try:
                    text = p.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    text = b
        if _text_has_nh_slash_pitched_leak(text):
            return True
    return False


def _orientation_bucket(row: Dict[str, Any]) -> str:
    w = row.get("width")
    h = row.get("height")
    if isinstance(w, (int, float)) and isinstance(h, (int, float)) and w > 0 and h > 0:
        return "landscape" if float(w) > float(h) * 1.05 else "portrait"
    orient = str(row.get("orientation", "")).strip().lower()
    if orient in ("landscape", "portrait"):
        return orient
    return "unknown"


def _normalize_era(era: Any) -> str:
    s = str(era or "").strip().lower()
    if s in ("<=18c", "18c", "17c", "16c", "pre19c", "baroque", "classical"):
        return "<=18c"
    if s in ("19c", "romantic"):
        return "19c"
    if s in ("20c", "21c", "20c_21c", "20c-21c", "modern", "contemporary"):
        return "20c_21c"
    return "unknown"


def _summarize_variance_v5(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    domain_ctr: Counter[str] = Counter()
    capture_ctr: Counter[str] = Counter()
    orient_ctr: Counter[str] = Counter()
    lm_ctr: Counter[str] = Counter()
    real_hw_era_ctr: Counter[str] = Counter()
    all_era_ctr: Counter[str] = Counter()

    for r in rows:
        dom = str(r.get("domain") or "unknown")
        cap = str(r.get("capture") or "unknown").lower()
        era = _normalize_era(r.get("era"))
        ori = _orientation_bucket(r)
        lm = str(r.get("layer_mask", "none"))

        domain_ctr[dom] += 1
        capture_ctr[cap] += 1
        orient_ctr[ori] += 1
        lm_ctr[lm] += 1
        all_era_ctr[era] += 1
        if dom in ("real_hw_gold", "real_hw_pseudo", "real_hw"):
            real_hw_era_ctr[era] += 1

    real_hw_total = sum(real_hw_era_ctr.values())
    real_hw_era_pct = {
        k: round(100.0 * real_hw_era_ctr.get(k, 0) / max(1, real_hw_total), 2)
        for k in ("<=18c", "19c", "20c_21c", "unknown")
    }
    photo_n = capture_ctr.get("photo", 0)
    clean_n = capture_ctr.get("clean", 0)
    cap_denom = max(1, photo_n + clean_n)

    return {
        "total_rows": len(rows),
        "domain_counts": dict(domain_ctr.most_common()),
        "capture_counts": dict(capture_ctr.most_common()),
        "photo_pct": round(100.0 * photo_n / cap_denom, 2),
        "clean_pct": round(100.0 * clean_n / cap_denom, 2),
        "orientation_counts": dict(orient_ctr.most_common()),
        "layer_mask_counts": dict(lm_ctr.most_common()),
        "all_era_counts": dict(all_era_ctr.most_common()),
        "real_hw_total": real_hw_total,
        "real_hw_era_counts": dict(real_hw_era_ctr.most_common()),
        "real_hw_era_pct": real_hw_era_pct,
        "real_hw_era_gates_pass": (
            real_hw_total == 0
            or (
                real_hw_era_pct["<=18c"] <= 45.0
                and real_hw_era_pct["19c"] >= 20.0
                and real_hw_era_pct["20c_21c"] >= 35.0
                and (real_hw_era_pct["19c"] + real_hw_era_pct["20c_21c"]) >= 55.0
                and real_hw_era_pct["unknown"] <= 5.0
            )
        ),
    }


def build_iter27_manifest(
    *,
    base_manifest: Optional[Path] = DEFAULT_BASE_MANIFEST,
    wave13_manifest: Optional[Path] = DEFAULT_WAVE13_MANIFEST,
    wave14a_manifest: Optional[Path] = DEFAULT_WAVE14A_MANIFEST,
    wave15b_manifest: Optional[Path] = None,
    exp_d17_d20_manifests: Sequence[Path] = (),
    max_synth_hw_extra: int = 8000,
    seed: int = 20261206,
    validate_gt: bool = True,
    vault60_blocklist_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Merge, deduplicate, sanitize, blocklist-check, and validate iter27 rows."""
    vault_bl = (
        ahv.load_vault60_blocklist(vault60_blocklist_path)
        if vault60_blocklist_path is not None
        else ahv.load_vault60_blocklist()
    )

    sources: List[Tuple[str, Path, Optional[int], Optional[str]]] = []
    if base_manifest is not None:
        sources.append(("base_iter26_clean", Path(base_manifest), None, None))
    if wave13_manifest is not None:
        sources.append(("wave13_pruned", Path(wave13_manifest), 14, "real_hw_pseudo"))
    if wave14a_manifest is not None:
        sources.append(("wave14a_consensus", Path(wave14a_manifest), 14, "real_hw_pseudo"))
    if wave15b_manifest is not None:
        sources.append(("wave15b_landscape", Path(wave15b_manifest), 14, "real_hw_pseudo"))

    seen_images: set[str] = set()
    seen_sha256: set[str] = set()
    kept: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {
        "sources": {},
        "dedup_image": 0,
        "dedup_sha256": 0,
        "vault60_blocked": 0,
        "eval_blocklist_blocked": 0,
        "nh_slash_pitched_blocked": 0,
        "empty_bekern_blocked": 0,
        "gt_validation_offending": 0,
        "layer_mask_forced_14": 0,
    }

    def _ingest_rows(
        src_name: str,
        raw_rows: Iterable[Dict[str, Any]],
        force_layer_mask: Optional[int],
        default_domain: Optional[str],
    ) -> None:
        added = 0
        total = 0
        for orig in raw_rows:
            total += 1
            row = dict(orig)
            img = str(row.get("image") or "").strip()
            if not img:
                stats["empty_bekern_blocked"] += 1
                continue
            bks = _extract_bekern_list(row)
            is_nc = str(row.get("domain") or "").lower() == "neg_control" or bool(row.get("is_neg_control", False))
            if not bks and not is_nc:
                stats["empty_bekern_blocked"] += 1
                continue
            if bks:
                row["bekerns"] = bks

            if default_domain and not row.get("domain"):
                row["domain"] = default_domain

            img_key = _norm_path(img)
            if img_key in seen_images:
                stats["dedup_image"] += 1
                continue

            sha = str(row.get("sha256") or row.get("image_sha256") or "").strip().lower()
            if sha and sha in seen_sha256:
                stats["dedup_sha256"] += 1
                continue

            if ahv.check_vault60_blocklist(row, vault_bl=vault_bl) is not None:
                stats["vault60_blocked"] += 1
                continue

            if _check_eval_blocklist(row) is not None:
                stats["eval_blocklist_blocked"] += 1
                continue

            if bks and _has_nh_slash_pitched_leak(bks):
                stats["nh_slash_pitched_blocked"] += 1
                continue

            if force_layer_mask is not None:
                if row.get("layer_mask") != force_layer_mask:
                    stats["layer_mask_forced_14"] += 1
                row["layer_mask"] = int(force_layer_mask)

            seen_images.add(img_key)
            if sha:
                seen_sha256.add(sha)
            row.setdefault("iter27_source", src_name)
            kept.append(row)
            added += 1
        stats["sources"][src_name] = {"raw": total, "added": added}

    for src_name, src_path, force_lm, def_dom in sources:
        if not src_path.is_file():
            raise FileNotFoundError(f"Required manifest missing: {src_path}")
        _ingest_rows(src_name, _load_jsonl(src_path), force_lm, def_dom)

    # Optional EXP-D17..D20 strict-v4 synth_hw pool (deterministically capped for era/domain balance).
    if exp_d17_d20_manifests:
        synth_pool: List[Tuple[str, Dict[str, Any]]] = []
        for mp in exp_d17_d20_manifests:
            p = Path(mp)
            if not p.is_file():
                raise FileNotFoundError(f"EXP-D17..D20 manifest missing: {p}")
            for r in _load_jsonl(p):
                synth_pool.append((p.stem, r))
        if max_synth_hw_extra > 0 and len(synth_pool) > int(max_synth_hw_extra):
            rng = random.Random(int(seed))
            rng.shuffle(synth_pool)
            synth_pool = synth_pool[: int(max_synth_hw_extra)]
        by_src: Dict[str, List[Dict[str, Any]]] = {}
        for sname, r in synth_pool:
            by_src.setdefault(sname, []).append(r)
        for sname, rlist in by_src.items():
            _ingest_rows(f"synth_extra:{sname}", rlist, None, "synth_hw")

    # Canonical bekern-full GT validation gate (`train_uni_v2.validate_bekern_full_gt_rows`).
    if validate_gt and kept:
        gt_pairs = [
            (str(r["image"]), list(r.get("bekerns") or []))
            for r in kept
            if str(r.get("domain") or "").lower() != "neg_control"
            and not bool(r.get("is_neg_control", False))
            and r.get("bekerns")
        ]
        try:
            tuv.validate_bekern_full_gt_rows(gt_pairs, context="build_iter27_manifest")
        except Exception as exc:
            stats["gt_validation_offending"] = 1
            raise RuntimeError(f"validate_bekern_full_gt_rows failed: {exc}") from exc

    summary = {
        "stats": stats,
        "variance_v5": _summarize_variance_v5(kept),
    }
    return kept, summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build VARIANCE.md v5 compliant iter27 manifest.")
    ap.add_argument("--base-manifest", type=Path, default=DEFAULT_BASE_MANIFEST)
    ap.add_argument("--wave13-manifest", type=Path, default=DEFAULT_WAVE13_MANIFEST)
    ap.add_argument("--wave14a-manifest", type=Path, default=DEFAULT_WAVE14A_MANIFEST)
    ap.add_argument("--wave15b-manifest", type=Path, default=None)
    ap.add_argument("--exp-d17-d20-manifests", type=Path, nargs="*", default=[])
    ap.add_argument("--max-synth-hw-extra", type=int, default=8000)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_MANIFEST)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--dry-run", action="store_true", help="Validate and print summary without writing --out.")
    args = ap.parse_args(argv)

    rows, summary = build_iter27_manifest(
        base_manifest=args.base_manifest,
        wave13_manifest=args.wave13_manifest,
        wave14a_manifest=args.wave14a_manifest,
        wave15b_manifest=args.wave15b_manifest,
        exp_d17_d20_manifests=args.exp_d17_d20_manifests,
        max_synth_hw_extra=args.max_synth_hw_extra,
        seed=args.seed,
        validate_gt=True,
    )
    print(json.dumps(summary, indent=2))
    if args.dry_run:
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_suffix(args.out.suffix + ".tmp")
    with tmp_out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_out.replace(args.out)
    print(f"[build-iter27] Wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

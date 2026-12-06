#!/usr/bin/env python3
"""Build the clean, house-balanced pre_engraved unlabeled RLVR pool for EXP-L8.

Reads ``megacorp_archival_prints_music_only.jsonl`` (or any compatible JSONL) and:
1. Strictly enforces ``VARIANCE.md §6.1`` commercial-clean license allowlist
   (``PDM-1.0``, ``CC0-1.0``, ``CC-BY-4.0``, ``MIT``, ``Apache-2.0``), quarantine
   exclusions (``cvc-muscima``, ``debussy-omr``/BnF Gallica, ``DoReMi``,
   ``openewld`` unless death <= 1950, EU banned poets), and 20c PD death-year gate.
2. Enforces ``Global EvalBlocklist`` + sealed ``NorthStar-Vault-60`` zero-overlap
   filtering (SHA-256, perceptual dHash/pHash Hamming <= 6, composer+title, and IDs).
3. Deduplicates on ``image``, ``sha256``, and exact ``dhash``.
4. House-balances across engraving archives/houses by capping oversized sources
   (e.g. ``polona_pl`` <= 6,000 pages) using deterministic stratified + work-spread
   sampling across ``(era, orientation, staff_tier)`` while preserving 100% of
   smaller distinct houses (``internet_archive``, ``mzk_czech_hw``,
   ``wikimedia_commons``, ``alvin_se``, ``ub_frankfurt``, ``wienbibliothek``, etc.).
5. Writes the balanced JSONL manifest and a comprehensive summary JSON atomically.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Counter, DefaultDict, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import audit_hw_variance as ahv  # noqa: E402

DEFAULT_INPUT = Path(r"D:\tmp\mega_corpus_200gb\unlabeled_hw\megacorp_archival_prints_music_only.jsonl")
DEFAULT_OUTPUT = Path(r"D:\tmp\exp_l8_pre_engraved_house_balanced.jsonl")
DEFAULT_SUMMARY = Path(r"D:\tmp\exp_l8_pre_engraved_house_balanced_summary.json")

_UNKNOWN_TOKENS = frozenset({"", "unk", "unknown", "none", "null", "n/a", "na", "unspecified"})
_UNKNOWN_COMPOSER_TOKENS = frozenset(
    {"", "unk", "unknown", "none", "null", "anon", "anonymous", "anonymus", "various"}
)

# Creator-granted permissive licenses that do not depend on author death <= 1950.
_PERMISSIVE_GRANT_RE = re.compile(
    r"^(?:cc0|cc[\s\-]*zero|cc[\s\-]*by|mit|apache[\s\-]*2\.0)\b",
    re.IGNORECASE,
)

# Canonicalize SPDX / allowlisted license strings to clean labels.
_CANONICAL_LICENSE_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(?:pdm(?:[\s\-]*1\.0)?|public\s*domain(?:\s+mark(?:\s+1\.0)?)?|domena\s+publiczna)$", re.I), "PDM-1.0"),
    (re.compile(r"creativecommons\.org/publicdomain/mark/1\.0", re.I), "PDM-1.0"),
    (re.compile(r"^(?:cc0|cc[\s\-]*zero)(?:[\s\-]*1\.0)?$", re.I), "CC0-1.0"),
    (re.compile(r"creativecommons\.org/publicdomain/zero/1\.0", re.I), "CC0-1.0"),
    (re.compile(r"^cc[\s\-]*by(?:[\s\-]*4\.0)?$", re.I), "CC-BY-4.0"),
    (re.compile(r"^mit$", re.I), "MIT"),
    (re.compile(r"^apache[\s\-]*2\.0$", re.I), "Apache-2.0"),
)

_SOURCE_REPO_ALIASES: Tuple[Tuple[str, str], ...] = (
    ("bavarian state library", "bsb_munich"),
    ("bsb munich", "bsb_munich"),
    ("wienbibliothek", "wienbibliothek"),
    ("ulb darmstadt", "ulb_darmstadt"),
    ("e-manuscripta", "e_manuscripta"),
    ("polona", "polona_pl"),
    ("internet archive", "internet_archive"),
    ("moravian library", "mzk_czech_hw"),
    ("wikimedia commons", "wikimedia_commons"),
    ("alvin portal", "alvin_se"),
    ("senckenberg frankfurt", "ub_frankfurt"),
    ("catalonia", "mdc_catalonia"),
    ("karlsruhe", "blb_karlsruhe"),
    ("staatsbibliothek zu berlin", "rism_sbb"),
    ("austrian national library", "rism_onb"),
)


def _is_missing_token(val: Any) -> bool:
    if val is None:
        return True
    return str(val).strip().lower() in _UNKNOWN_TOKENS


def _canonicalize_license(raw: str) -> str:
    s = raw.strip()
    for pat, canon in _CANONICAL_LICENSE_PATTERNS:
        if pat.search(s):
            return canon
    return s


def _parse_int_year(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    s = str(val).strip()
    if not s:
        return None
    m = re.search(r"\b(\d{4})\b", s)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _normalize_house(row: Dict[str, Any]) -> str:
    src = str(row.get("source") or "").strip()
    if src and src.lower() not in _UNKNOWN_TOKENS:
        return src
    repo = str(row.get("source_repo") or "").strip()
    repo_low = repo.lower()
    for needle, slug in _SOURCE_REPO_ALIASES:
        if needle in repo_low:
            return slug
    if repo:
        slug = re.sub(r"[^a-z0-9]+", "_", repo_low).strip("_")
        if slug:
            return slug[:40]
    return "unknown_house"


def _staff_tier(row: Dict[str, Any]) -> str:
    ns = row.get("n_staves")
    try:
        n = int(ns)
    except (TypeError, ValueError):
        return "T_unk"
    if n <= 1:
        return "T1_solo"
    if n == 2:
        return "T3_keyboard"
    if n == 4:
        return "T4_quartet_satb"
    if n in (3, 5, 6, 7):
        return "T5_ensemble"
    return "T6_large_band_orch"


def _normalize_era(row: Dict[str, Any]) -> str:
    era = str(row.get("era") or "").strip()
    return era if era else "unknown"


def _normalize_orientation(row: Dict[str, Any]) -> str:
    ori = str(row.get("orientation") or "").strip().lower()
    if ori in ("portrait", "landscape"):
        return ori
    try:
        w = int(row.get("width") or 0)
        h = int(row.get("height") or 0)
        if w > 0 and h > 0:
            return "landscape" if w > h else "portrait"
    except (TypeError, ValueError):
        pass
    return "unknown"


def _normalize_composer_key(row: Dict[str, Any]) -> str:
    raw = str(row.get("composer") or "").strip().lower()
    if raw in _UNKNOWN_COMPOSER_TOKENS:
        return "unknown"
    norm = re.sub(r"[^a-z0-9]+", " ", raw).strip()
    return norm if norm and norm not in _UNKNOWN_COMPOSER_TOKENS else "unknown"


def validate_row_license_and_quarantine(
    row: Dict[str, Any],
    *,
    require_explicit_license_field: bool = False,
) -> Tuple[bool, str, Optional[str], bool]:
    """Validate a single row against VARIANCE.md §6.1 commercial & quarantine rules.

    Returns ``(ok, reason, canonical_license, verified_via_spdx_fallback)``.
    """
    # 1. Hard quarantine & EU banned poets check
    # Note: intentionally exclude ``tos_audit_note`` because audit notes document
    # excluded sources (e.g. "all ... / Gallica / ... excluded").
    q_fields = (
        row.get("image"),
        row.get("source"),
        row.get("source_repo"),
        row.get("source_url"),
        row.get("download_url"),
        row.get("work_id"),
        row.get("title"),
        row.get("rights_statement_raw"),
    )
    q_blob = " ".join(str(x) for x in q_fields if x)
    if ahv._QUARANTINE_HARD_RE.search(q_blob):
        return False, "quarantine", None, False
    if ahv._EU_BANNED_POET_RE.search(q_blob):
        return False, "quarantine", None, False

    death_year = _parse_int_year(row.get("composer_death_year"))
    if death_year is None:
        death_year = _parse_int_year(row.get("death_year"))

    if ahv._OPENEWLD_RE.search(q_blob):
        if death_year is None or death_year > 1950:
            return False, "quarantine", None, False

    # 2. Explicit commercial_use_allowed check
    comm = row.get("commercial_use_allowed")
    if comm is False or (isinstance(comm, str) and comm.strip().lower() in ("false", "0", "no")):
        return False, "commercial_use_disallowed", None, False

    # 3. Blocked license / rights patterns (NC, All Rights Reserved, Copyright, etc.)
    raw_lic = "" if _is_missing_token(row.get("license")) else str(row.get("license")).strip()
    raw_spdx = "" if _is_missing_token(row.get("license_spdx")) else str(row.get("license_spdx")).strip()
    rights_raw = str(row.get("rights_statement_raw") or "").strip()
    lic_url = str(row.get("license_url") or "").strip()

    # Strip benign "no (known) copyright (restrictions)" phrasing before checking blocked tokens.
    rights_check = re.sub(
        r"\b(?:no\s+(?:known\s+)?copyright(?:\s+restrictions)?|free\s+of\s+known\s+copyright)\b",
        "",
        rights_raw,
        flags=re.IGNORECASE,
    )
    for txt in (raw_lic, raw_spdx, rights_check):
        if txt and ahv.BLOCKED_LICENSE_RE.search(txt):
            return False, "blocked_license", None, False

    # 4. Resolve allowlisted commercial license
    verified_via_spdx = False
    resolved = ""
    if raw_lic:
        if not ahv.ALLOWED_LICENSE_RE.search(raw_lic):
            return False, "unknown_or_disallowed_license", None, False
        if raw_spdx and not ahv.ALLOWED_LICENSE_RE.search(raw_spdx):
            return False, "unknown_or_disallowed_license", None, False
        resolved = _canonicalize_license(raw_lic)
    else:
        if require_explicit_license_field:
            return False, "unknown_or_disallowed_license", None, False
        # Verified fallback to canonical license_spdx ONLY when explicitly marked
        # commercial_use_allowed=True and backed by license_url or rights_statement_raw.
        if (
            raw_spdx
            and ahv.ALLOWED_LICENSE_RE.search(raw_spdx)
            and (comm is True)
            and (bool(lic_url) or bool(rights_raw))
        ):
            resolved = _canonicalize_license(raw_spdx)
            verified_via_spdx = True
        else:
            return False, "unknown_or_disallowed_license", None, False

    # 5. 20c PD gate (VARIANCE.md §6.1): author death <= 1950 for PD/PDM works
    if death_year is not None and death_year > 1950:
        if not _PERMISSIVE_GRANT_RE.search(resolved):
            return False, "death_year_gt_1950", None, False

    return True, "ok", resolved, verified_via_spdx


def _evenly_spaced_indices(n: int, k: int) -> List[int]:
    if k >= n:
        return list(range(n))
    if k <= 0:
        return []
    if k == 1:
        return [0]
    return [int(round(i * (n - 1) / (k - 1))) for i in range(k)]


def _cap_rows_per_work(
    rows: List[Dict[str, Any]],
    max_per_work: int,
) -> Tuple[List[Dict[str, Any]], int]:
    """Deterministically cap pages per work_id using evenly spaced page selection."""
    if max_per_work <= 0:
        return rows, 0
    by_work: DefaultDict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        wid = str(r.get("work_id") or r.get("image") or "")
        by_work[wid].append(r)

    kept: List[Dict[str, Any]] = []
    trimmed = 0
    for wid in sorted(by_work.keys()):
        wrows = sorted(
            by_work[wid],
            key=lambda x: (
                int(x.get("page_idx") or 0) if str(x.get("page_idx") or "").lstrip("-").isdigit() else 0,
                str(x.get("image") or ""),
            ),
        )
        if len(wrows) <= max_per_work:
            kept.extend(wrows)
        else:
            idxs = _evenly_spaced_indices(len(wrows), max_per_work)
            kept.extend(wrows[i] for i in idxs)
            trimmed += len(wrows) - len(idxs)
    return kept, trimmed


def _stratified_work_spread_sample(
    rows: List[Dict[str, Any]],
    target: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Sample ``target`` rows from an oversized source with (era, orientation, staff_tier)
    stratification and round-robin work spread so no single work dominates."""
    if target <= 0 or not rows:
        return []
    if len(rows) <= target:
        return list(rows)

    rng = random.Random(seed)
    strata: DefaultDict[Tuple[str, str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        key = (_normalize_era(r), _normalize_orientation(r), _staff_tier(r))
        strata[key].append(r)

    # Largest-remainder proportional allocation across strata (floor >= 1 if stratum non-empty)
    total = len(rows)
    sorted_keys = sorted(strata.keys())
    alloc: Dict[Tuple[str, str, str], int] = {}
    remainders: List[Tuple[float, Tuple[str, str, str]]] = []
    used = 0
    for k in sorted_keys:
        exact = target * (len(strata[k]) / total)
        base = min(len(strata[k]), int(exact))
        alloc[k] = base
        used += base
        remainders.append((exact - base, k))

    # Give remaining quota to strata with largest fractional remainder
    rem = target - used
    remainders.sort(key=lambda x: (-x[0], x[1]))
    for _, k in remainders:
        if rem <= 0:
            break
        if alloc[k] < len(strata[k]):
            alloc[k] += 1
            rem -= 1

    # Round-robin across works inside each stratum so pages spread evenly across works
    selected: List[Dict[str, Any]] = []
    for k in sorted_keys:
        want = alloc[k]
        if want <= 0:
            continue
        srows = strata[k]
        if want >= len(srows):
            selected.extend(srows)
            continue
        by_work: DefaultDict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in srows:
            wid = str(r.get("work_id") or r.get("image") or "")
            by_work[wid].append(r)
        work_ids = sorted(by_work.keys())
        rng.shuffle(work_ids)
        queues: List[List[Dict[str, Any]]] = []
        for wid in work_ids:
            wrows = sorted(by_work[wid], key=lambda x: str(x.get("image") or ""))
            rng.shuffle(wrows)
            queues.append(wrows)

        picked: List[Dict[str, Any]] = []
        idx = 0
        while len(picked) < want and queues:
            q = queues[idx]
            picked.append(q.pop())
            if not q:
                queues.pop(idx)
                if queues:
                    idx %= len(queues)
            else:
                idx = (idx + 1) % len(queues)
        selected.extend(picked)

    return selected


def _enforce_composer_cap(
    rows: List[Dict[str, Any]],
    max_composer_share: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], int]:
    """Ensure no known composer exceeds ``max_composer_share`` of the pool."""
    if max_composer_share <= 0.0 or max_composer_share >= 1.0 or not rows:
        return rows, 0
    rng = random.Random(seed + 9973)
    kept = list(rows)
    total_trimmed = 0
    # Iterate until fixed point (at most a few passes)
    for _ in range(5):
        n = len(kept)
        if n == 0:
            break
        cap = max(1, int(n * max_composer_share))
        by_comp: DefaultDict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in kept:
            by_comp[_normalize_composer_key(r)].append(r)
        over = [c for c, crows in by_comp.items() if c != "unknown" and len(crows) > cap]
        if not over:
            break
        new_kept: List[Dict[str, Any]] = []
        for c in sorted(by_comp.keys()):
            crows = by_comp[c]
            if c != "unknown" and len(crows) > cap:
                crows = sorted(crows, key=lambda x: str(x.get("image") or ""))
                rng.shuffle(crows)
                new_kept.extend(crows[:cap])
                total_trimmed += len(crows) - cap
            else:
                new_kept.extend(crows)
        kept = new_kept
    return kept, total_trimmed


def _house_stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    total = max(len(rows), 1)
    by_house: DefaultDict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_house[_normalize_house(r)].append(r)
    out: Dict[str, Dict[str, Any]] = {}
    for h, hrows in sorted(by_house.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        wc = collections.Counter(str(r.get("work_id") or r.get("image") or "") for r in hrows)
        out[h] = {
            "pages": len(hrows),
            "share": round(len(hrows) / total, 6),
            "unique_works": len(wc),
            "max_pages_per_work": max(wc.values()) if wc else 0,
        }
    return out


def build_pre_engraved_l8_pool(
    input_path: Path,
    output_path: Path,
    summary_path: Path,
    *,
    max_per_source: int = 6000,
    max_per_work: int = 0,
    max_composer_share: float = 0.15,
    phash_max_hamming: int = 6,
    seed: int = 42,
    require_explicit_license_field: bool = False,
    vault60_blocklist_path: Optional[Path] = None,
    suite31_manifest: Optional[Path] = None,
    northstar_manifest: Optional[Path] = None,
    gate20_manifest: Optional[Path] = None,
) -> Dict[str, Any]:
    """Filter, deduplicate, house-balance, and write the EXP-L8 pre_engraved pool."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input manifest not found: {input_path}")

    extra_tokens = ahv.load_eval_blocklist_tokens(
        suite31_path=suite31_manifest,
        northstar_path=northstar_manifest,
        gate20_path=gate20_manifest,
    )
    eval_bl_re = (
        ahv._compile_eval_blocklist_re(extra_tokens)
        if extra_tokens
        else ahv._DEFAULT_EVAL_BLOCKLIST_RE
    )
    vault60_bl = (
        ahv.load_vault60_blocklist(vault60_blocklist_path)
        if vault60_blocklist_path is not None
        else ahv._DEFAULT_VAULT60_BLOCKLIST
    )

    drop_reasons: Counter[str] = collections.Counter()
    drop_samples: DefaultDict[str, List[str]] = collections.defaultdict(list)
    raw_total = 0
    raw_missing_license_field = 0
    verified_via_license_spdx = 0

    seen_images: Set[str] = set()
    seen_sha256s: Set[str] = set()
    seen_dhashes: Set[str] = set()

    raw_house_counts: Counter[str] = collections.Counter()
    hygiene_rows: List[Dict[str, Any]] = []

    def _record_drop(reason: str, sample: str) -> None:
        drop_reasons[reason] += 1
        if len(drop_samples[reason]) < 10:
            drop_samples[reason].append(sample)

    with input_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, 1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                _record_drop("non_dict_row", f"line:{line_no}")
                continue
            raw_total += 1
            house = _normalize_house(row)
            raw_house_counts[house] += 1

            if _is_missing_token(row.get("license")):
                raw_missing_license_field += 1

            img = str(row.get("image") or "").strip()
            if not img:
                _record_drop("missing_image_field", f"line:{line_no}")
                continue

            # 1. Commercial license + quarantine + 20c PD gate
            lic_ok, lic_reason, canon_lic, used_spdx = validate_row_license_and_quarantine(
                row,
                require_explicit_license_field=require_explicit_license_field,
            )
            if not lic_ok or not canon_lic:
                _record_drop(lic_reason, f"{house}:{row.get('work_id')}:{img}")
                continue
            if used_spdx:
                verified_via_license_spdx += 1

            # 2. Sealed Vault-60 + Global EvalBlocklist check
            v60_hit = ahv.check_vault60_blocklist(
                row,
                vault_bl=vault60_bl,
                phash_max_hamming=phash_max_hamming,
            )
            if v60_hit:
                _record_drop("vault60_overlap", f"{v60_hit}|{img}")
                continue

            eval_hit = ahv.check_eval_blocklist(row, blocklist_re=eval_bl_re)
            if eval_hit:
                _record_drop("eval_blocklist_overlap", f"{eval_hit}|{img}")
                continue

            # 3. Exact deduplication (image path, sha256, exact dhash)
            img_norm = img.replace("\\", "/").lower()
            if img_norm in seen_images:
                _record_drop("duplicate_image", img)
                continue
            sha = str(row.get("sha256") or "").strip().lower()
            if sha and sha in seen_sha256s:
                _record_drop("duplicate_sha256", f"{sha[:12]}|{img}")
                continue
            dh = str(row.get("dhash") or "").strip().lower()
            if dh and dh in seen_dhashes:
                _record_drop("duplicate_dhash", f"{dh}|{img}")
                continue

            seen_images.add(img_norm)
            if sha:
                seen_sha256s.add(sha)
            if dh:
                seen_dhashes.add(dh)

            # Emit normalized copy with canonical non-null license, source, house, domain
            out_row = dict(row)
            out_row["license"] = canon_lic
            out_row["license_spdx"] = canon_lic
            out_row["source"] = house
            out_row["house"] = house
            out_row["domain"] = "pre_engraved"
            out_row["staff_tier"] = _staff_tier(out_row)
            hygiene_rows.append(out_row)

    house_breakdown_after_hygiene = _house_stats(hygiene_rows)

    # 4. Optional global per-work cap
    work_capped_rows, work_cap_trimmed = _cap_rows_per_work(hygiene_rows, max_per_work)
    if work_cap_trimmed:
        drop_reasons["work_cap_trimmed"] += work_cap_trimmed

    # 5. House-balancing cap across sources/houses
    by_house: DefaultDict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in work_capped_rows:
        by_house[_normalize_house(r)].append(r)

    balanced_rows: List[Dict[str, Any]] = []
    source_cap_trimmed = 0
    for house in sorted(by_house.keys()):
        hrows = by_house[house]
        if max_per_source > 0 and len(hrows) > max_per_source:
            h_seed = int(
                hashlib.sha256(f"{seed}:{house}".encode("utf-8")).hexdigest()[:8],
                16,
            )
            picked = _stratified_work_spread_sample(hrows, max_per_source, h_seed)
            source_cap_trimmed += len(hrows) - len(picked)
            balanced_rows.extend(picked)
        else:
            balanced_rows.extend(hrows)
    if source_cap_trimmed:
        drop_reasons["source_cap_trimmed"] += source_cap_trimmed

    # 6. Per-composer concentration cap (VARIANCE.md §5.1)
    balanced_rows, composer_cap_trimmed = _enforce_composer_cap(
        balanced_rows,
        max_composer_share=max_composer_share,
        seed=seed,
    )
    if composer_cap_trimmed:
        drop_reasons["composer_cap_trimmed"] += composer_cap_trimmed

    # Deterministic output ordering
    balanced_rows.sort(
        key=lambda r: (
            str(r.get("source") or ""),
            str(r.get("work_id") or ""),
            int(r.get("page_idx") or 0) if str(r.get("page_idx") or "").lstrip("-").isdigit() else 0,
            str(r.get("image") or ""),
        )
    )

    # 7. Post-filter verification assertions (strict 0 eval overlap & 0 unknown licenses)
    post_eval_overlap = 0
    post_vault60_overlap = 0
    post_unknown_lic = 0
    for r in balanced_rows:
        if ahv.check_vault60_blocklist(r, vault_bl=vault60_bl, phash_max_hamming=phash_max_hamming):
            post_vault60_overlap += 1
        if ahv.check_eval_blocklist(r, blocklist_re=eval_bl_re):
            post_eval_overlap += 1
        if _is_missing_token(r.get("license")) or not ahv.ALLOWED_LICENSE_RE.search(str(r.get("license"))):
            post_unknown_lic += 1
    assert post_eval_overlap == 0, f"Post-filter EvalBlocklist overlap detected: {post_eval_overlap}"
    assert post_vault60_overlap == 0, f"Post-filter Vault-60 overlap detected: {post_vault60_overlap}"
    assert post_unknown_lic == 0, f"Post-filter unknown/disallowed license detected: {post_unknown_lic}"

    # 8. Atomic JSONL write
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_out.open("w", encoding="utf-8", newline="\n") as out_f:
        for r in balanced_rows:
            out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_out, output_path)

    # 9. Compute summary metrics
    final_n = len(balanced_rows)
    denom = max(final_n, 1)
    lic_counts = collections.Counter(str(r.get("license")) for r in balanced_rows)
    era_counts = collections.Counter(_normalize_era(r) for r in balanced_rows)
    ori_counts = collections.Counter(_normalize_orientation(r) for r in balanced_rows)
    tier_counts = collections.Counter(_staff_tier(r) for r in balanced_rows)
    work_counts = collections.Counter(str(r.get("work_id") or r.get("image") or "") for r in balanced_rows)
    comp_counts = collections.Counter(_normalize_composer_key(r) for r in balanced_rows)
    known_comp_counts = {c: cnt for c, cnt in comp_counts.items() if c != "unknown"}

    house_after = _house_stats(balanced_rows)
    max_source_share = max((v["share"] for v in house_after.values()), default=0.0)
    max_work_pages = max(work_counts.values(), default=0)
    max_work_share = round(max_work_pages / denom, 6)
    max_known_composer_pages = max(known_comp_counts.values(), default=0)
    max_known_composer_share = round(max_known_composer_pages / denom, 6)

    summary: Dict[str, Any] = {
        "schema_version": "exp-l8-pre-engraved-pool-v1",
        "input_path": str(input_path),
        "output_path": str(output_path),
        "config": {
            "max_per_source": max_per_source,
            "max_per_work": max_per_work,
            "max_composer_share": max_composer_share,
            "phash_max_hamming": phash_max_hamming,
            "seed": seed,
            "require_explicit_license_field": require_explicit_license_field,
        },
        "counts": {
            "raw_total": raw_total,
            "after_hygiene": len(hygiene_rows),
            "final_kept": final_n,
            "dropped_total": raw_total - final_n,
            "unique_houses_final": len(house_after),
            "unique_works_final": len(work_counts),
            "drop_reasons": dict(drop_reasons),
            "drop_samples": dict(drop_samples),
        },
        "license_audit": {
            "raw_missing_license_field": raw_missing_license_field,
            "verified_via_license_spdx": verified_via_license_spdx,
            "final_license_counts": dict(lic_counts),
            "post_filter_unknown_or_disallowed": post_unknown_lic,
        },
        "eval_leakage_audit": {
            "vault60_loaded": bool(vault60_bl.get("loaded")),
            "vault60_dropped": int(drop_reasons.get("vault60_overlap", 0)),
            "eval_blocklist_dropped": int(drop_reasons.get("eval_blocklist_overlap", 0)),
            "post_filter_vault60_overlap": post_vault60_overlap,
            "post_filter_eval_overlap": post_eval_overlap,
        },
        "concentration_audit": {
            "max_source_share": max_source_share,
            "max_work_pages": max_work_pages,
            "max_work_share": max_work_share,
            "max_known_composer_pages": max_known_composer_pages,
            "max_known_composer_share": max_known_composer_share,
            "unknown_era_share": round(era_counts.get("unknown", 0) / denom, 6),
        },
        "house_breakdown_raw": dict(raw_house_counts.most_common()),
        "house_breakdown_after_hygiene": house_breakdown_after_hygiene,
        "house_breakdown_final": house_after,
        "era_breakdown_final": {
            k: {"pages": v, "share": round(v / denom, 6)}
            for k, v in era_counts.most_common()
        },
        "orientation_breakdown_final": {
            k: {"pages": v, "share": round(v / denom, 6)}
            for k, v in ori_counts.most_common()
        },
        "staff_tier_breakdown_final": {
            k: {"pages": v, "share": round(v / denom, 6)}
            for k, v in tier_counts.most_common()
        },
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_sum = summary_path.with_suffix(summary_path.suffix + ".tmp")
    tmp_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_sum, summary_path)

    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build clean, house-balanced pre_engraved unlabeled RLVR pool for EXP-L8."
    )
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    ap.add_argument("--max-per-source", type=int, default=6000)
    ap.add_argument("--max-per-work", type=int, default=0)
    ap.add_argument("--max-composer-share", type=float, default=0.15)
    ap.add_argument("--phash-max-hamming", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--require-explicit-license-field",
        action="store_true",
        help="Reject rows missing row['license'] even when license_spdx is verified commercial-clean.",
    )
    ap.add_argument("--vault60-blocklist", type=Path, default=None)
    ap.add_argument("--suite31-manifest", type=Path, default=None)
    ap.add_argument("--northstar-manifest", type=Path, default=None)
    ap.add_argument("--gate20-manifest", type=Path, default=None)
    args = ap.parse_args(argv)

    summary = build_pre_engraved_l8_pool(
        input_path=args.input,
        output_path=args.output,
        summary_path=args.summary,
        max_per_source=args.max_per_source,
        max_per_work=args.max_per_work,
        max_composer_share=args.max_composer_share,
        phash_max_hamming=args.phash_max_hamming,
        seed=args.seed,
        require_explicit_license_field=args.require_explicit_license_field,
        vault60_blocklist_path=args.vault60_blocklist,
        suite31_manifest=args.suite31_manifest,
        northstar_manifest=args.northstar_manifest,
        gate20_manifest=args.gate20_manifest,
    )

    c = summary["counts"]
    print(
        f"[EXP-L8 pool] raw={c['raw_total']} -> hygiene={c['after_hygiene']} -> "
        f"final={c['final_kept']} ({c['unique_houses_final']} houses, {c['unique_works_final']} works)"
    )
    print(
        f"[EXP-L8 pool] eval_overlap={summary['eval_leakage_audit']['post_filter_eval_overlap']} "
        f"vault60_overlap={summary['eval_leakage_audit']['post_filter_vault60_overlap']} "
        f"unknown_lic={summary['license_audit']['post_filter_unknown_or_disallowed']}"
    )
    print(f"[EXP-L8 pool] wrote {args.output} and {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

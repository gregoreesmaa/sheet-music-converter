#!/usr/bin/env python3
"""Build the iter29 unified full-page training manifest (VARIANCE.md v5 + Round-1/2 forensic fixes).

Key iter29 upgrades over iter28:
  1. 100% certified zero-bug EXP-D25..D30 (a66d471+d49019e, ~32,942p) replacing legacy hw_sim.
  2. Pin & restore clean hwsim_v01019_5k_* rare-tail waves from iter27 (jazz_slash,
     perc_tab_rare, nonlatin, multiling_l3, bach_t4_fb, two_piano_4st, orch_6_8,
     piano_organ_3st) after Cat 1/2/3a/4 poison pruning — protected from rotation.
  3. Scrub `<inst-change>` ONLY on unpitched/percussion staves across printed waves
     (font10x, verovio, lilypond, V4Wave-01, legacy) so max(<inst-change>/perc_page) == 0.
  4. Stamp `"mask_expressive_ce": true` on expressive-stripped NIFC/Polona real_hw_gold
     & pre_engraved rows (prevents domain-conditional HWM wedge/dyn/slur wipeout!).
  5. Include up to ~3% top high-confidence real_hw_pseudo (layer_mask=14 enforced) +
     all verified real_hw_gold waves (NIFC clean, Symbolic W1 clean, Polona RISM, ONB,
     SBB/Wien, Near-GOLD fixed_b).
  6. Enforce pre-training rare-notation manifest gate:
       perc >= 400, nh_slash >= 400, tab_with_fret >= 200, cutaway >= 150,
       max_inst_change_per_perc_page == 0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["TMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TEMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TMPDIR"] = r"D:\tmp\rerender_full\tmp"

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
for _p in (str(SCRIPTS_DIR), str(MVD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import audit_hw_variance as awv  # noqa: E402
import build_iter27_manifest as b27  # noqa: E402
import build_iter28_manifest as b28  # noqa: E402
import train_uni_v2 as tuv  # noqa: E402

DEFAULT_BASE = Path(r"D:\tmp\uni_fullpage_iter27.jsonl")
DEFAULT_OUT = Path(r"D:\tmp\uni_fullpage_iter29.jsonl")
DEFAULT_SCRUB_DIR = Path(r"D:\tmp\iter29_scrubbed_bekerns")

# Protected hwsim_v01019_5k_* rare-tail waves restored from iter27 (post-poison-check)
PINNED_RARE_TAIL_SOURCES = (
    "hwsim_v01019_5k_jazz_slash",
    "hwsim_v01019_5k_i24p1_jazz_slash",
    "hwsim_v01019_5k_i24p1_perc_tab_rare",
    "hwsim_v01019_5k_nonlatin",
    "hwsim_v01019_5k_multiling_l3",
    "hwsim_v01019_5k_bach_t4_fb",
    "hwsim_v01019_5k_i24p1_t4_bach_fb",
    "hwsim_v01019_5k_i24orch_two_piano_4st",
    "hwsim_v01019_5k_i24orch_orch_6_8",
    "hwsim_v01019_5k_i24orch_piano_organ_3st",
)

# (tag, path, forced_domain, forced_layer_mask, is_synth_capped)
DEFAULT_WAVES_ITER29: List[Tuple[str, Path, Optional[str], Optional[int], bool]] = [
    # Verified Real-HW GOLD waves
    ("nifc_all_clean", Path(r"D:\tmp\nifc_all_clean_gold_65_35.jsonl"), "real_hw_gold", None, False),
    ("imslp_sbb_gold1", Path(r"D:\tmp\imslp_sbb_wien_gold1\gold_pages.jsonl"), "real_hw_gold", None, False),
    ("onb_gold1", Path(r"D:\tmp\onb_gold1\onb_wave1_gold.jsonl"), "real_hw_gold", None, False),
    ("symbolic_hw_gold_w1_clean", Path(r"D:\tmp\symbolic_hw_gold\symbolic_gold_w1_clean_65_35.jsonl"), "real_hw_gold", 14, False),
    ("polona_rism_verified", Path(r"D:\tmp\symbolic_hw_gold_polona_snap2220\polona_rism_snapshot_2220_verified_65_35.jsonl"), None, 14, False),
    ("polona_rism_full", Path(r"D:\tmp\symbolic_hw_gold_polona_full\polona_rism_verified_65_35.jsonl"), None, 14, False),
    ("near_gold_fixed_b", Path(r"D:\tmp\near_gold_eyeball_audit\fixed_b\promoted_fixed_b_real_hw_gold.jsonl"), "real_hw_gold", None, False),
    ("ossq_omr_gold", Path(r"D:\tmp\ossq_omr\ossq_gold_65_35.jsonl"), "real_hw_gold", None, False),
    # Engraved & Printed diversity waves
    ("nifc_engraved_w1", Path(r"D:\tmp\nifc_engraved_wave1\nifc_engraved_wave1_65_35.jsonl"), "pre_engraved", None, False),
    ("nifc_engraved_w2", Path(r"D:\tmp\nifc_engraved_wave2\nifc_engraved_wave2_65_35.jsonl"), "pre_engraved", None, False),
    ("mutopia_w1", Path(r"D:\tmp\mutopia_wave1\mutopia_wave1_engraved.jsonl"), "printed", None, False),
    ("verovio_w1", Path(r"D:\tmp\verovio_engraved_wave1\verovio_wave1_65_35.jsonl"), "printed", None, False),
    ("lilypond_pdmx_w1", Path(r"D:\tmp\lilypond_pdmx_wave1\lilypond_pdmx_wave1_65_35.jsonl"), "printed", None, False),
    # High-confidence real_hw_pseudo (capped to <= 3% of total manifest, layer_mask=14 enforced)
    ("wave15b", Path(r"D:\tmp\real-hw-pseudolabels-v4-wave15b\manifest_wave15b_pruned_65_35.jsonl"), "real_hw_pseudo", 14, False),
    # 100% Certified Zero-Bug EXP-D25..D30 (a66d471 + d49019e, ~32,942 pages)
    ("exp_d25", Path(r"D:\tmp\exp_d25_unpacked\manifest_exp_d25_local.jsonl"), "hw_sim", None, True),
    ("exp_d26", Path(r"D:\tmp\exp_d26_unpacked\manifest_exp_d26_local.jsonl"), "hw_sim", None, True),
    ("exp_d27", Path(r"D:\tmp\exp_d27_unpacked\manifest_exp_d27_local.jsonl"), "hw_sim", None, True),
    ("exp_d28", Path(r"D:\tmp\exp_d28_unpacked\manifest_exp_d28_local.jsonl"), "hw_sim", None, True),
    ("exp_d29", Path(r"D:\tmp\exp_d29_unpacked\manifest_exp_d29_local.jsonl"), "hw_sim", None, True),
    ("exp_d30", Path(r"D:\tmp\exp_d30_unpacked\manifest_exp_d30_local.jsonl"), "hw_sim", None, True),
]

_PERC_CLEF_TOKS = ("clef-perc", "clef-P", "clef-p", "clef-p-2", "clef-p-3", "clef-p-1")


def _is_perc_clef_tok(tok: str) -> bool:
    return tok in _PERC_CLEF_TOKS or tok.startswith("clef-p-") or tok.startswith("clef-perc")


def is_pinned_rare_tail_hwsim(row: Dict[str, Any]) -> bool:
    """Return True if row belongs to one of the protected hwsim_v01019_5k_* rare-tail waves."""
    if str(row.get("domain") or "").lower() not in ("hw_sim", "synth_hw"):
        return False
    blob = " ".join(
        str(row.get(k) or "")
        for k in ("source", "_origin_stream", "source_id", "image", "group")
    ).lower().replace("\\", "/")
    return any(tok in blob for tok in PINNED_RARE_TAIL_SOURCES)


def scrub_percussion_inst_change_text(bekern_text: str) -> Tuple[str, int]:
    """Remove `<inst-change>` tokens ONLY on unpitched/percussion staves (preserving pitched staves).

    Returns (new_text, n_removed).
    """
    if "<inst-change>" not in bekern_text:
        return bekern_text, 0
    if not any(pt in bekern_text for pt in _PERC_CLEF_TOKS):
        return bekern_text, 0

    toks = bekern_text.split()
    # Pass 1: identify which staff indices (0-based within a measure) have a percussion clef (`clef-perc` or `clef-P`).
    # Header uses `<staff-def>` per staff (0, 1, ...); measure body uses `<staff>` to advance from staff 0 -> 1 -> ...
    perc_staves: set[int] = set()
    header_staff_idx = -1
    body_staff_idx = 0
    in_header = True
    for t in toks:
        if t == "<part>":
            header_staff_idx = -1
            body_staff_idx = 0
            in_header = True
        elif t == "<staff-def>":
            header_staff_idx += 1
            in_header = True
        elif t.startswith("voice-"):
            in_header = False
        elif t == "<staff>":
            in_header = False
            body_staff_idx += 1
        elif t == "bar" or t.startswith("bar-"):
            body_staff_idx = 0
            in_header = False
        elif _is_perc_clef_tok(t):
            perc_staves.add(max(0, header_staff_idx) if in_header else body_staff_idx)

    if not perc_staves:
        return bekern_text, 0

    # Pass 2: strip `<inst-change>` ONLY when active staff is in perc_staves
    out: List[str] = []
    removed = 0
    cur_staff = 0
    in_hdr = True
    hdr_idx = -1
    for t in toks:
        if t == "<part>":
            cur_staff = 0
            hdr_idx = -1
            in_hdr = True
            out.append(t)
        elif t == "<staff-def>":
            hdr_idx += 1
            in_hdr = True
            out.append(t)
        elif t.startswith("voice-"):
            if in_hdr:
                cur_staff = 0
                in_hdr = False
            out.append(t)
        elif t == "bar" or t.startswith("bar-"):
            cur_staff = 0
            in_hdr = False
            out.append(t)
        elif t == "<staff>":
            cur_staff = (cur_staff + 1) if not in_hdr else 1
            in_hdr = False
            out.append(t)
        elif t == "<inst-change>" and (max(0, hdr_idx) if in_hdr else cur_staff) in perc_staves:
            removed += 1
        else:
            out.append(t)
    if removed == 0:
        return bekern_text, 0
    return " ".join(out) + ("\n" if bekern_text.endswith("\n") else ""), removed


def scrub_percussion_inst_change_files(
    beks: Sequence[str],
    scrub_dir: Path,
) -> Tuple[List[str], int]:
    """Scrub `<inst-change>` on percussion staves into cached files under `scrub_dir`."""
    new_beks: List[str] = []
    total_removed = 0
    for bp in beks:
        p = Path(bp)
        try:
            txt = p.read_text(encoding="utf-8")
        except Exception:
            new_beks.append(bp)
            continue
        cleaned, n_rem = scrub_percussion_inst_change_text(txt)
        if n_rem == 0:
            new_beks.append(bp)
        else:
            total_removed += n_rem
            scrub_dir.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha1(str(p).encode("utf-8")).hexdigest()[:12]
            dst = scrub_dir / f"{p.stem}_{h}.txt"
            if not dst.is_file():
                tmp = dst.with_suffix(".txt.tmp")
                tmp.write_text(cleaned, encoding="utf-8")
                tmp.replace(dst)
            new_beks.append(str(dst))
    return new_beks, total_removed


def should_mask_expressive_ce(row: Dict[str, Any], beks: Sequence[str]) -> bool:
    """Return True for expressive-stripped NIFC/Polona real_hw_gold & pre_engraved rows.

    NIFC `.krn -> music21 -> MusicXML` stripped 100% of wedges/slurs and 99.1% of dynamics
    despite visible expressive markings on the archival scans. Masking CE on wedge/dyn/slur
    prevents domain-conditional HWM expressive wipeout.
    """
    dom = str(row.get("domain") or "").lower()
    if dom not in ("real_hw_gold", "pre_engraved"):
        return False
    blob = " ".join(
        str(row.get(k) or "")
        for k in ("image", "source", "source_id", "generator", "source_archive")
    ).lower().replace("\\", "/")
    if not any(tok in blob for tok in ("nifc", "polona")):
        return False
    # Check if actual bekern files lack both wedges and slurs
    for bp in beks:
        try:
            txt = Path(bp).read_text(encoding="utf-8")
        except Exception:
            continue
        if "wedge-" in txt or "hairpin-" in txt or "slur-" in txt or "slur(" in txt:
            return False
    return True


def compute_rare_notation_gates(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute pre-training rare-notation manifest counts & pass/fail gates."""
    perc_pages = 0
    nh_slash_pages = 0
    tab_with_fret_pages = 0
    cutaway_pages = 0
    max_ic_per_perc_page = 0

    for r in rows:
        if str(r.get("domain") or "").lower() == "neg_control":
            continue
        beks = b27._extract_bekern_list(r)
        has_perc = has_slash = has_tab_fret = has_cutaway = False
        ic_count = 0

        # Check metadata for cutaway preset/flag
        meta_blob = " ".join(
            [
                str(r.get("style") or ""),
                str(r.get("image") or ""),
                str(r.get("source") or ""),
                str(r.get("source_id") or ""),
                json.dumps(r.get("hw_meta") or {}),
            ]
        ).lower().replace("\\", "/")
        if "cutaway" in meta_blob:
            has_cutaway = True

        for bp in beks:
            try:
                txt = Path(bp).read_text(encoding="utf-8")
            except Exception:
                continue
            if "clef-p-" in txt or "clef-perc" in txt or "clef-P" in txt:
                has_perc = True
            if "nh-slash" in txt:
                has_slash = True
            if "fret-" in txt:
                has_tab_fret = True
            if "cutaway" in txt or "hide-empty" in txt:
                has_cutaway = True
            if "<inst-change>" in txt:
                _, n_perc_ic = scrub_percussion_inst_change_text(txt)
                ic_count += n_perc_ic

        if has_perc:
            perc_pages += 1
            if ic_count > max_ic_per_perc_page:
                max_ic_per_perc_page = ic_count
        if has_slash:
            nh_slash_pages += 1
        if has_tab_fret:
            tab_with_fret_pages += 1
        if has_cutaway:
            cutaway_pages += 1

    gates = {
        "perc_ge_400": perc_pages >= 400,
        "nh_slash_ge_400": nh_slash_pages >= 400,
        "tab_with_fret_ge_200": tab_with_fret_pages >= 200,
        "cutaway_ge_150": cutaway_pages >= 150,
        "zero_inst_change_on_perc": max_ic_per_perc_page == 0,
    }
    gates["all_rare_gates_pass"] = all(gates.values())
    return {
        "counts": {
            "perc_pages": perc_pages,
            "nh_slash_pages": nh_slash_pages,
            "tab_with_fret_pages": tab_with_fret_pages,
            "cutaway_pages": cutaway_pages,
            "max_inst_change_per_perc_page": max_ic_per_perc_page,
        },
        "gates": gates,
    }


def build_iter29_manifest(
    *,
    base_manifest: Optional[Path] = DEFAULT_BASE,
    wave_specs: Sequence[Tuple[str, Path, Optional[str], Optional[int], bool]] = DEFAULT_WAVES_ITER29,
    scrub_dir: Path = DEFAULT_SCRUB_DIR,
    include_if_exists: bool = True,
    max_real_hw_pseudo_pct: float = 0.03,
    max_synth_20c_cap_pct: float = 64.5,
    seed: int = 20261208,
    validate_gt: bool = True,
    check_files_exist: bool = True,
    vault60_blocklist_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build VARIANCE.md v5 + Round-1/2 hardened iter29 manifest."""
    vault_bl = (
        awv.load_vault60_blocklist(vault60_blocklist_path)
        if vault60_blocklist_path is not None
        else awv.load_vault60_blocklist()
    )

    seen_images: set[str] = set()
    seen_source_ids: set[str] = set()
    seen_sha256: set[str] = set()
    kept_non_pseudo: List[Dict[str, Any]] = []
    pseudo_pool: List[Dict[str, Any]] = []
    pinned_tail_kept = 0

    stats: Dict[str, Any] = {
        "sources": {},
        "missing_optional_waves": [],
        "dedup_image": 0,
        "dedup_source_id": 0,
        "dedup_sha256": 0,
        "missing_file": 0,
        "quarantine_blocked": 0,
        "hw_sim_bug_b_quarantined": 0,
        "hwsplit_qa_quarantined": 0,
        "legacy_hwsim_poison_pruned": 0,
        "legacy_hwsim_replaced_by_certified": 0,
        "pinned_rare_tail_restored": 0,
        "perc_inst_change_scrubbed_pages": 0,
        "perc_inst_change_scrubbed_tokens": 0,
        "mask_expressive_ce_stamped": 0,
        "license_blocked": 0,
        "eval_blocklist_blocked": 0,
        "vault60_blocked": 0,
        "nh_slash_pitched_blocked": 0,
        "empty_bekern_blocked": 0,
        "real_hw_pseudo_kept": 0,
        "real_hw_pseudo_capped_out": 0,
        "synth_20c_cap_trimmed": 0,
        "gt_validation_dropped": 0,
        "gt_validation_offending": 0,
    }

    def _ingest_wave(
        tag: str,
        raw_rows: List[Dict[str, Any]],
        forced_domain: Optional[str],
        forced_lm: Optional[int],
        *,
        is_base: bool = False,
        drop_unpinned_legacy_hwsim: bool = False,
    ) -> int:
        nonlocal pinned_tail_kept
        added = 0
        for r in raw_rows:
            rec = dict(r)
            if forced_domain is not None:
                rec["domain"] = forced_domain
            dom = str(rec.get("domain") or "unknown")
            if forced_lm is not None:
                rec["layer_mask"] = int(forced_lm)
            if dom == "real_hw_pseudo":
                rec["layer_mask"] = 14  # Standing Layer-3 safety rule
            if not str(rec.get("bekern_version") or "").strip():
                rec["bekern_version"] = "full"
            rec["era"] = b28._norm_era(rec.get("era") or rec.get("era_bucket"))

            # Hard quarantines (Bug B EXP-D17..D24 & HWSplit-QA 0%-PASS pixel-DP)
            if b28._is_hwsim_bug_b_quarantined(rec):
                stats["hw_sim_bug_b_quarantined"] += 1
                continue
            if b28._is_hwsplit_qa_quarantined(rec):
                stats["hwsplit_qa_quarantined"] += 1
                continue

            # On base_iter27: replace ALL unpinned legacy hw_sim with certified EXP-D25..D30,
            # while pinning & restoring rare-tail hwsim_v01019_5k_* waves!
            pinned_tail = False
            if is_base and dom in ("hw_sim", "synth_hw") and not b28._is_certified_post_a66d471_hwsim(rec):
                if is_pinned_rare_tail_hwsim(rec):
                    pinned_tail = True
                elif drop_unpinned_legacy_hwsim:
                    stats["legacy_hwsim_replaced_by_certified"] += 1
                    continue

            img_str = str(rec.get("image") or "").strip()
            if not img_str:
                stats["missing_file"] += 1
                continue
            if not str(rec.get("capture") or "").strip():
                rec["capture"] = "photo" if Path(img_str).name.lower().endswith("_photo.jpg") else "clean"
            img_key = b27._norm_path(img_str)
            if img_key in seen_images:
                stats["dedup_image"] += 1
                continue

            beks = b27._extract_bekern_list(rec)
            src_id = str(rec.get("source_id") or "").strip()
            if not is_base and dom in ("real_hw_gold", "real_hw_pseudo") and src_id and src_id in seen_source_ids:
                stats["dedup_source_id"] += 1
                continue
            sha = str(rec.get("sha256") or "").strip().lower()
            if sha and sha in seen_sha256:
                stats["dedup_sha256"] += 1
                continue
            if dom != "neg_control" and not beks:
                stats["empty_bekern_blocked"] += 1
                continue
            if check_files_exist:
                if not Path(img_str).is_file() or any(not Path(b).is_file() for b in beks):
                    stats["missing_file"] += 1
                    continue

            if b28._has_quarantine_leak(rec) is not None:
                stats["quarantine_blocked"] += 1
                continue
            lic_ok, _ = awv.check_license_compliance(rec)
            if not lic_ok:
                stats["license_blocked"] += 1
                continue
            if b27._check_eval_blocklist(rec) is not None or awv.check_eval_blocklist(rec) is not None:
                stats["eval_blocklist_blocked"] += 1
                continue
            if awv.check_vault60_blocklist(rec, vault_bl) is not None:
                stats["vault60_blocked"] += 1
                continue

            if not is_base and dom != "neg_control" and b27._has_nh_slash_pitched_leak(beks):
                stats["nh_slash_pitched_blocked"] += 1
                continue

            # Legacy pre-a66d471 hw_sim poison pruner (applies to pinned rare-tail rows too; EXP-D25..D30 bypasses)
            if dom in ("hw_sim", "synth_hw") and beks:
                if b28._legacy_hwsim_poison_reason(rec, beks) is not None:
                    stats["legacy_hwsim_poison_pruned"] += 1
                    continue

            # Scrub `<inst-change>` ONLY on unpitched/percussion staves across printed waves
            if dom == "printed" and beks:
                new_beks, n_rem = scrub_percussion_inst_change_files(beks, scrub_dir)
                if n_rem > 0:
                    beks = new_beks
                    rec["bekerns"] = beks
                    rec.pop("bekern_paths", None)
                    rec.pop("bekern_files", None)
                    stats["perc_inst_change_scrubbed_pages"] += 1
                    stats["perc_inst_change_scrubbed_tokens"] += n_rem

            # Stamp mask_expressive_ce=True on expressive-stripped NIFC/Polona real_hw_gold & pre_engraved rows
            if should_mask_expressive_ce(rec, beks):
                rec["mask_expressive_ce"] = True
                stats["mask_expressive_ce_stamped"] += 1

            # Per-row strict bekern-full GT validation on new waves
            if not is_base and validate_gt and dom != "neg_control":
                try:
                    tuv.validate_bekern_full_gt_rows([(img_str, beks, dom)])
                except Exception:
                    stats["gt_validation_dropped"] += 1
                    continue

            seen_images.add(img_key)
            if src_id and dom in ("real_hw_gold", "real_hw_pseudo"):
                seen_source_ids.add(src_id)
            if sha:
                seen_sha256.add(sha)

            if dom == "real_hw_pseudo":
                pseudo_pool.append(rec)
            else:
                kept_non_pseudo.append(rec)
                if pinned_tail:
                    pinned_tail_kept += 1
                    stats["pinned_rare_tail_restored"] += 1
            added += 1

        stats["sources"][tag] = {"raw": len(raw_rows), "added": added}
        return added

    # Check whether certified synth_hw waves exist so we know whether to replace unpinned legacy hw_sim
    synth_waves: List[Tuple[str, Path, Optional[str], Optional[int]]] = []
    non_synth_waves: List[Tuple[str, Path, Optional[str], Optional[int]]] = []
    for tag, path, fdom, flm, is_synth in wave_specs:
        p = Path(path)
        if not p.is_file():
            if include_if_exists:
                stats["missing_optional_waves"].append(f"{tag}:{p}")
                continue
            raise FileNotFoundError(f"Required wave manifest not found: {p}")
        if is_synth:
            synth_waves.append((tag, p, fdom, flm))
        else:
            non_synth_waves.append((tag, p, fdom, flm))

    # 1. Base iter27 manifest (drop unpinned legacy hw_sim when certified EXP-D25+ waves are present)
    if base_manifest is not None:
        if not Path(base_manifest).is_file():
            raise FileNotFoundError(f"Base manifest not found: {base_manifest}")
        base_rows = b27._load_jsonl(Path(base_manifest))
        _ingest_wave(
            "base_iter27",
            base_rows,
            None,
            None,
            is_base=True,
            drop_unpinned_legacy_hwsim=bool(synth_waves),
        )

    # 2. Non-synth waves (real_hw_gold, pre_engraved, printed, real_hw_pseudo)
    for tag, p, fdom, flm in non_synth_waves:
        raw = b27._load_jsonl(p)
        _ingest_wave(tag, raw, fdom, flm, is_base=False)

    # 3. Certified EXP-D25..D30 synth_hw waves (cap 20c_21c <= max_synth_20c_cap_pct)
    if synth_waves:
        rng = random.Random(seed)
        cur_shw_20c = sum(1 for r in kept_non_pseudo if r.get("domain") == "hw_sim" and b28._norm_era(r.get("era")) == "20c_21c")
        cur_shw_non20c = sum(1 for r in kept_non_pseudo if r.get("domain") == "hw_sim" and b28._norm_era(r.get("era")) != "20c_21c")
        for tag, p, fdom, flm in synth_waves:
            raw = b27._load_jsonl(p)
            non20c_raw = [r for r in raw if b28._norm_era(r.get("era") or r.get("era_bucket")) != "20c_21c"]
            c20_raw = [r for r in raw if b28._norm_era(r.get("era") or r.get("era_bucket")) == "20c_21c"]
            total_non20c = cur_shw_non20c + len(non20c_raw)
            cap_frac = max_synth_20c_cap_pct / 100.0
            max_total_20c = int(total_non20c * (cap_frac / max(1e-6, 1.0 - cap_frac)))
            room_20c = max(0, max_total_20c - cur_shw_20c)
            if len(c20_raw) > room_20c:
                rng.shuffle(c20_raw)
                stats["synth_20c_cap_trimmed"] += len(c20_raw) - room_20c
                c20_raw = c20_raw[:room_20c]
            _ingest_wave(tag, non20c_raw + c20_raw, fdom, flm, is_base=False)
            cur_shw_20c = sum(1 for r in kept_non_pseudo if r.get("domain") == "hw_sim" and b28._norm_era(r.get("era")) == "20c_21c")
            cur_shw_non20c = sum(1 for r in kept_non_pseudo if r.get("domain") == "hw_sim" and b28._norm_era(r.get("era")) != "20c_21c")

    # 4. Cap real_hw_pseudo to <= max_real_hw_pseudo_pct of total manifest (prefer highest confidence / 20c_21c)
    kept = list(kept_non_pseudo)
    if pseudo_pool and max_real_hw_pseudo_pct > 0.0:
        max_pseudo = int(len(kept) * (max_real_hw_pseudo_pct / max(1e-6, 1.0 - max_real_hw_pseudo_pct)))
        # Sort by (is_20c_21c, mean_logprob or 0.0) descending so top high-confidence 20c_21c pseudo wins
        pseudo_pool.sort(
            key=lambda r: (
                1 if b28._norm_era(r.get("era")) == "20c_21c" else 0,
                float(r.get("mean_logprob") or r.get("confidence") or 0.0),
            ),
            reverse=True,
        )
        sel_pseudo = pseudo_pool[:max_pseudo]
        # Preserve 100% of real_hw_gold & 100% of 20c_21c real_hw_pseudo; trim excess 19c real_hw_pseudo
        # if needed so raw real_hw_era_gates_pass (20c_21c >= 35.5%) passes strictly!
        gold_rhw = [r for r in kept if r.get("domain") == "real_hw_gold"]
        rhw_20c = sum(1 for r in gold_rhw + sel_pseudo if b28._norm_era(r.get("era")) == "20c_21c")
        tot_rhw = len(gold_rhw) + len(sel_pseudo)
        if tot_rhw > 0 and (rhw_20c / tot_rhw) < 0.355:
            max_tot_rhw = int(rhw_20c / 0.355)
            need_trim = tot_rhw - max_tot_rhw
            p19 = [r for r in sel_pseudo if b28._norm_era(r.get("era")) == "19c"]
            p_other = [r for r in sel_pseudo if b28._norm_era(r.get("era")) != "19c"]
            if need_trim > 0 and p19:
                sel_pseudo = p_other + p19[: max(0, len(p19) - need_trim)]
        stats["real_hw_pseudo_kept"] = len(sel_pseudo)
        stats["real_hw_pseudo_capped_out"] = max(0, len(pseudo_pool) - len(sel_pseudo))
        kept.extend(sel_pseudo)
    else:
        stats["real_hw_pseudo_capped_out"] = len(pseudo_pool)

    # 5. Summary, VARIANCE.md v5 gates & Rare-Notation gates
    v5 = b27._summarize_variance_v5(kept)
    rhw_rows = [r for r in kept if r.get("domain") in ("real_hw_gold", "real_hw_pseudo")]
    rhw_photo_pct = round(
        100.0 * sum(1 for r in rhw_rows if str(r.get("capture", "")).lower() == "photo") / max(1, len(rhw_rows)),
        2,
    )
    shw_rows = [r for r in kept if r.get("domain") == "hw_sim"]
    shw_20c_pct = round(
        100.0 * sum(1 for r in shw_rows if b28._norm_era(r.get("era")) == "20c_21c") / max(1, len(shw_rows)),
        2,
    )
    rare = compute_rare_notation_gates(kept)
    gates = {
        "real_hw_era_gates_pass": bool(v5["real_hw_era_gates_pass"]),
        "real_hw_photo_parity_pass": (len(rhw_rows) == 0) or (55.0 <= rhw_photo_pct <= 68.0),
        "synth_hw_20c_cap_pass": (len(shw_rows) == 0) or (50.0 <= shw_20c_pct <= 65.0),
        "zero_gt_offending": stats["gt_validation_offending"] == 0,
        "rare_notation_gates_pass": rare["gates"]["all_rare_gates_pass"],
    }
    gates["all_gates_pass"] = all(gates.values())

    summary = {
        "stats": stats,
        "variance_v5": v5,
        "real_hw_photo_pct": rhw_photo_pct,
        "synth_hw_20c_21c_pct": shw_20c_pct,
        "rare_notation": rare,
        "gates": gates,
    }
    return kept, summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build VARIANCE.md v5 + Round-1/2 hardened iter29 manifest")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--scrub-dir", type=Path, default=DEFAULT_SCRUB_DIR)
    ap.add_argument("--extra-wave", action="append", default=[], help="Repeatable TAG=PATH extra manifest")
    ap.add_argument("--max-real-hw-pseudo-pct", type=float, default=0.03)
    ap.add_argument("--max-synth-20c-pct", type=float, default=64.5)
    ap.add_argument("--allow-real-hw-era-underflow", action="store_true")
    ap.add_argument(
        "--allow-cutaway-underflow",
        action="store_true",
        help="Allow writing --out if only cutaway_ge_150 is below 150 (all other rare-notation & VARIANCE v5 gates must pass)",
    )
    ap.add_argument("--skip-gt-validate", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args(argv)

    waves = list(DEFAULT_WAVES_ITER29)
    waves.extend(b28.discover_extra_symbolic_gold_waves([w[1] for w in waves]))
    for spec in args.extra_wave:
        if "=" not in spec:
            raise ValueError(f"--extra-wave must be TAG=PATH, got {spec!r}")
        t, p = spec.split("=", 1)
        waves.append((t.strip(), Path(p.strip()), None, None, False))

    rows, summary = build_iter29_manifest(
        base_manifest=args.base,
        wave_specs=waves,
        scrub_dir=args.scrub_dir,
        include_if_exists=True,
        max_real_hw_pseudo_pct=float(args.max_real_hw_pseudo_pct),
        max_synth_20c_cap_pct=float(args.max_synth_20c_pct),
        seed=args.seed,
        validate_gt=not args.skip_gt_validate,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    gates = summary["gates"]
    rg = summary["rare_notation"]["gates"]
    core_rare_pass = (
        rg["perc_ge_400"]
        and rg["nh_slash_ge_400"]
        and rg["tab_with_fret_ge_200"]
        and rg["zero_inst_change_on_perc"]
        and (rg["cutaway_ge_150"] or args.allow_cutaway_underflow)
    )
    core_v5_pass = (
        (gates["real_hw_era_gates_pass"] or args.allow_real_hw_era_underflow)
        and gates["real_hw_photo_parity_pass"]
        and gates["synth_hw_20c_cap_pass"]
        and gates["zero_gt_offending"]
    )
    if not gates["all_gates_pass"]:
        if core_v5_pass and core_rare_pass:
            print("[iter29] NOTE: Proceeding with explicit underflow override; all core VARIANCE v5 & rare-notation gates PASS.", file=sys.stderr)
        else:
            print("[iter29] WARNING: One or more gates failed!", file=sys.stderr)
            return 2

    if not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        tmp.replace(args.out)
        print(f"[iter29] Wrote {len(rows)} rows -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

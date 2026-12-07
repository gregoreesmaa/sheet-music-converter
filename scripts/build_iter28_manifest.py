#!/usr/bin/env python3
"""Build the iter28 unified full-page training manifest (VARIANCE.md v5 compliant).

Merges iter27 base + all verified commercial-clean GOLD, engraved, and synth_hw waves:
  - Base: D:\\tmp\\uni_fullpage_iter27.jsonl
  - Real-HW GOLD: NIFC Wave 1+2 (65/35), NIFC Anon 19c, IMSLP/SBB/BSB GOLD-1, ONB GOLD-1
  - Optional (--include-if-exists): NIFC Wave 3, NIFC Engraved Wave 1 & 2, Mutopia Wave 1,
    EXP-D21, EXP-D22b, Wave 15b (landscape pure-HW, layer_mask=14 enforced)

Enforces:
  1. Strict deduplication by normalized image path & source_id / sha256
  2. Zero EvalBlocklist / suite31_hw / NorthStar v0.3 / Vault-60 leaks
  3. Zero quarantine / commercial-license violations (excl. Gallica/BnF/NC/DCML/openewld/muscima)
  4. Zero pure-pitched nh-slash leaks & zero validate_bekern_full_gt_rows errors
  5. VARIANCE.md v5 era / photo-parity / synth-HW cap audit + optional audit_hw_variance.py gate
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import audit_hw_variance as awv  # noqa: E402
import bekern_full as bf  # noqa: E402
import build_iter27_manifest as b27  # noqa: E402
import train_uni_v2 as tuv  # noqa: E402

DEFAULT_BASE = Path(r"D:\tmp\uni_fullpage_iter27.jsonl")
DEFAULT_OUT = Path(r"D:\tmp\uni_fullpage_iter28.jsonl")
PHOTO_DEGRADE_BIN = (
    REPO_ROOT
    / "data-gen"
    / "photo-degrade"
    / "target"
    / "release"
    / ("photo-degrade.exe" if os.name == "nt" else "photo-degrade")
)

# (tag, default_path, forced_domain, forced_layer_mask, is_synth_capped)
DEFAULT_WAVES: List[Tuple[str, Path, Optional[str], Optional[int], bool]] = [
    # Clean-filtered NIFC full-score GOLD (w1+w2+w3+anon_19c, excl. w4 partbooks, HWSplit-QA-03/04/05 filtered, 65/35 photo-packed)
    ("nifc_all_clean", Path(r"D:\tmp\nifc_all_clean_gold_65_35.jsonl"), "real_hw_gold", None, False),
    ("imslp_sbb_gold1", Path(r"D:\tmp\imslp_sbb_wien_gold1\gold_pages.jsonl"), "real_hw_gold", None, False),
    ("onb_gold1", Path(r"D:\tmp\onb_gold1\onb_wave1_gold.jsonl"), "real_hw_gold", None, False),
    # HWSplit-QA-06/07 filtered GPU Symbolic GOLD W1 (65/35 photo-packed)
    ("symbolic_hw_gold_w1_clean", Path(r"D:\tmp\symbolic_hw_gold\symbolic_gold_w1_clean_65_35.jsonl"), "real_hw_gold", 14, False),
    # Near-GOLD fixed_b ONLY (2/2 = 100% eyeball PASS; fixed_a 0/4 PASS is hard-quarantined!)
    ("near_gold_fixed_b", Path(r"D:\tmp\near_gold_eyeball_audit\fixed_b\promoted_fixed_b_real_hw_gold.jsonl"), "real_hw_gold", None, False),
    ("megacorp_gold_v3", Path(r"D:\tmp\megacorp_gold_v3\manifest.jsonl"), None, None, False),
    ("megacorp_gold_v4", Path(r"D:\tmp\megacorp_gold_v4\manifest.jsonl"), None, None, False),
    ("ossq_omr_gold", Path(r"D:\tmp\ossq_omr\ossq_gold_65_35.jsonl"), "real_hw_gold", None, False),
    ("nifc_engraved_w1", Path(r"D:\tmp\nifc_engraved_wave1\nifc_engraved_wave1_65_35.jsonl"), "pre_engraved", None, False),
    ("nifc_engraved_w2", Path(r"D:\tmp\nifc_engraved_wave2\nifc_engraved_wave2_65_35.jsonl"), "pre_engraved", None, False),
    ("mutopia_w1", Path(r"D:\tmp\mutopia_wave1\mutopia_wave1_engraved.jsonl"), "printed", None, False),
    ("verovio_w1", Path(r"D:\tmp\verovio_engraved_wave1\verovio_wave1_65_35.jsonl"), "printed", None, False),
    ("lilypond_pdmx_w1", Path(r"D:\tmp\lilypond_pdmx_wave1\lilypond_pdmx_wave1_65_35.jsonl"), "printed", None, False),
    ("wave15b", Path(r"D:\tmp\real-hw-pseudolabels-v4-wave15b\manifest_wave15b_pruned_65_35.jsonl"), "real_hw_pseudo", 14, False),
    # EXP-D17..D24 are HARD-QUARANTINED (hw-score-sim Bug B, commit 461f8b55..Round 44: missing dots on non-accidental notes).
    # Only post-Round-45 EXP-D25+ is eligible for iter28 synth_hw rotation.
    ("exp_d25", Path(r"D:\tmp\exp_d25_unpacked\manifest_exp_d25_local.jsonl"), "hw_sim", None, True),
    ("exp_d26", Path(r"D:\tmp\exp_d26_unpacked\manifest_exp_d26_local.jsonl"), "hw_sim", None, True),
]

SYMBOLIC_HW_GOLD_DIR = Path(r"D:\tmp\symbolic_hw_gold")

HWSPLIT_QA_QUARANTINE_TOKENS = (
    "exp_u01_interior_gold_promoted",
    "exp_u01_interior_gold_wave2",
    "gold_dp_bekern_ranked_v1",
    "iter26_ng_hw",
    "rism_gold_modelfree_v2",
    "megacorpus_gold_harvest",
    "nifc_wave4_partbooks",
    "/nifc_wave4/",
    "promoted_fixed_a",
    "/fixed_a/",
)


def _is_hwsplit_qa_quarantined(row: Dict[str, Any]) -> bool:
    """Hard quarantine for 0%-PASS legacy pixel-DP real_hw_gold waves (10-agent HWSplit-QA)."""
    dom = str(row.get("domain") or "").lower()
    if dom != "real_hw_gold":
        return False
    if str(row.get("neargold_merge_source") or "").strip().lower() == "fixed_a":
        return True
    blob = " ".join(
        str(row.get(k) or "")
        for k in ("image", "source", "source_id", "generator", "group", "_origin_stream")
    ).lower().replace("\\", "/")
    return any(tok in blob for tok in HWSPLIT_QA_QUARANTINE_TOKENS)


BUG_B_QUARANTINED_HWSIM_COMMITS = (
    "461f8b5",
    "7f25422",
    "9ccd127",
    "286d532",
    "ee34a46",
    "fbe2926",
    "73e90bb",
)
_BUG_B_EXP_D_RE = re.compile(r"exp[_-]d(1[7-9]|2[0-4])(?:\b|(?=[_a-z]))", re.I)


def _is_hwsim_bug_b_quarantined(row: Dict[str, Any]) -> bool:
    dom = str(row.get("domain") or "").lower()
    if dom not in ("hw_sim", "synth_hw"):
        return False
    blob = " ".join(
        str(row.get(k) or "")
        for k in ("generator", "generator_version", "image", "wave", "source", "source_id")
    ).lower().replace("\\", "/")
    if any(tok in blob for tok in BUG_B_QUARANTINED_HWSIM_COMMITS):
        return True
    return _BUG_B_EXP_D_RE.search(blob) is not None


# Legacy pre-a66d471 hw_sim poison categories (HWSim-Poison-Auditor):
#   Cat 1: clef-G-2-8va (rendered as 8vb pre-dc4dfb3)
#   Cat 2: even staff-line counts / TAB (lines-2/4/6, clef-T-2/4/6)
#   Cat 3a: unrendered/aliased tokens outside text spans (<inst-change>, breve, 64th, 128th, etc.; NOT <part_name>)
#   Cat 4: over-stuffed bars (>1.75x expected beats in a single voice in a bar, per-staff polymetric-aware)
LEGACY_HWSIM_CAT1_TOKENS = frozenset({"clef-G-2-8va"})
LEGACY_HWSIM_CAT2_TOKENS = frozenset({"lines-2", "lines-4", "lines-6", "clef-T-2", "clef-T-4", "clef-T-6"})
LEGACY_HWSIM_CAT3A_TOKENS = frozenset({
    "<inst-change>", "breve", "64th", "128th", "256th", "longa", "maxima",
    "clef-C-5", "clef-F-5", "clef-G-1", "clef-G-2-15ma", "clef-G-2-15mb",
    "clef-F-4-15ma", "clef-F-4-15mb", "bar-dotted", "bar-dashed", "bar-tick",
    "bar-short", "bar-none", "fermata-square", "fermata-angled", "trill-flat",
    "trill-sharp", "trill-natural", "orn-schleifer", "orn-inverted-turn",
    "orn-delayed-turn", "orn-delayed-inverted-turn", "art-spiccato", "art-plop",
    "art-scoop", "art-doit", "art-falloff", "art-caesura", "art-breath-mark",
    "ped-change", "gliss-start", "gliss-stop",
})
_TEXT_SPAN_OPEN_TOKENS = frozenset(bf.TEXT_SPAN_OPEN_TOKENS) | frozenset({
    "<text>", "<rehearsal>", "<tempo_text>", "<footnote>", "<credit>",
})
_DUR_BEATS = {
    "maxima": 32.0, "longa": 16.0, "breve": 8.0, "whole": 4.0, "half": 2.0,
    "quarter": 1.0, "eighth": 0.5, "16th": 0.25, "32nd": 0.125, "64th": 0.0625, "128th": 0.03125,
}
_TIME_SIG_RE = re.compile(r"^time-(\d+)-(\d+)$")
_TUP_OPEN_PARAM_RE = re.compile(r"^tup-open-(\d+)[:\-](\d+)$")


def _is_certified_post_a66d471_hwsim(row: Dict[str, Any]) -> bool:
    """Return True for certified EXP-D25+ / post-a66d471 hw_sim rows (bypass legacy-only poison pruning)."""
    blob = " ".join(
        str(row.get(k) or "")
        for k in ("generator", "generator_version", "image", "source", "source_id", "wave")
    ).lower().replace("\\", "/")
    m = _EXP_D_RE.search(blob)
    if m and int(m.group(1)) >= 25:
        return True
    if "a66d471" in blob or "certified_d25" in blob:
        return True
    return False


def _legacy_hwsim_poison_reason(row: Dict[str, Any], beks: Sequence[str]) -> Optional[str]:
    """Return poison category ('cat1_clef_8va'|'cat2_even_lines_tab'|'cat3a_unrendered_tok'|'cat4_overstuffed_bar')
    if a legacy pre-a66d471 hw_sim row is poisoned, else None. Certified EXP-D25+ rows always return None.
    """
    dom = str(row.get("domain") or "").lower()
    if dom not in ("hw_sim", "synth_hw"):
        return None
    if _is_certified_post_a66d471_hwsim(row):
        return None

    for bp in beks:
        try:
            raw_toks = Path(bp).read_text(encoding="utf-8").split()
        except Exception:
            continue
        # Strip text spans (<part_name>/<dir>/<sys_lyr>/<harm>/... until </text_span>)
        toks: List[str] = []
        in_txt = False
        for t in raw_toks:
            if t in _TEXT_SPAN_OPEN_TOKENS:
                in_txt = True
                continue
            if in_txt:
                if t == "</text_span>":
                    in_txt = False
                continue
            toks.append(t)

        tset = set(toks)
        if tset & LEGACY_HWSIM_CAT1_TOKENS:
            return "cat1_clef_8va"
        if tset & LEGACY_HWSIM_CAT2_TOKENS:
            return "cat2_even_lines_tab"
        if tset & LEGACY_HWSIM_CAT3A_TOKENS:
            return "cat3a_unrendered_tok"

        # Cat 4: per-staff, per-voice beat sum per bar > 1.75x expected beats (polymetric-aware)
        staff_idx = 0
        staff_expected: Dict[int, float] = {}
        cur_expected = 4.0
        cur_voice = "voice-1"
        voice_beats: Dict[str, float] = {}
        in_chord = False
        in_grace = False
        tuplet_stack: List[float] = []
        n = len(toks)
        for i, t in enumerate(toks):
            if t == "<part>":
                if any(vb > 1.75 * cur_expected + 1e-6 for vb in voice_beats.values()):
                    return "cat4_overstuffed_bar"
                voice_beats.clear()
                staff_idx = 0
                cur_expected = staff_expected.get(0, 4.0)
                cur_voice = "voice-1"
                in_chord = False
                in_grace = False
                tuplet_stack.clear()
            elif t == "<staff>" or t == "<staff-def>":
                if any(vb > 1.75 * cur_expected + 1e-6 for vb in voice_beats.values()):
                    return "cat4_overstuffed_bar"
                voice_beats.clear()
                if t == "<staff>":
                    staff_idx += 1
                    cur_expected = staff_expected.get(staff_idx, staff_expected.get(0, 4.0))
                cur_voice = "voice-1"
                in_chord = False
                in_grace = False
                tuplet_stack.clear()
            elif t.startswith("voice-"):
                cur_voice = t
                in_chord = False
                in_grace = False
            elif t in ("time-C", "time-common", "time-C-cut", "time-cut"):
                cur_expected = 4.0
                staff_expected[staff_idx] = 4.0
            elif t.startswith("time-"):
                m = _TIME_SIG_RE.match(t)
                if m:
                    num, den = int(m.group(1)), int(m.group(2))
                    if den > 0:
                        cur_expected = 4.0 * num / den
                        staff_expected[staff_idx] = cur_expected
            elif t == "bar" or t == "barline" or (t.startswith("bar-") and t != "bar-rest"):
                if any(vb > 1.75 * cur_expected + 1e-6 for vb in voice_beats.values()):
                    return "cat4_overstuffed_bar"
                voice_beats.clear()
                staff_idx = 0
                cur_expected = staff_expected.get(0, cur_expected)
                cur_voice = "voice-1"
                in_chord = False
                in_grace = False
                tuplet_stack.clear()
            elif t == "<chord>":
                in_chord = True
            elif t.startswith("grace") or t == "<grace>":
                in_grace = True
            elif t == "tup-close":
                if tuplet_stack:
                    tuplet_stack.pop()
            elif t.startswith("tup-open"):
                m_tup = _TUP_OPEN_PARAM_RE.match(t)
                if m_tup:
                    a_val, n_val = int(m_tup.group(1)), int(m_tup.group(2))
                    tuplet_stack.append((n_val / a_val) if a_val > 0 else (2.0 / 3.0))
                elif t == "tup-open":
                    a_digits: List[str] = []
                    n_digits: List[str] = []
                    k = i + 1
                    while k < n and toks[k].isdigit():
                        a_digits.append(toks[k])
                        k += 1
                    if k < n and toks[k] == ":":
                        k += 1
                        while k < n and toks[k].isdigit():
                            n_digits.append(toks[k])
                            k += 1
                        if a_digits and n_digits:
                            a_val = int("".join(a_digits))
                            n_val = int("".join(n_digits))
                            tuplet_stack.append((n_val / a_val) if a_val > 0 else (2.0 / 3.0))
                        else:
                            tuplet_stack.append(2.0 / 3.0)
                    elif len(a_digits) >= 2:
                        a_val, n_val = int(a_digits[0]), int(a_digits[1])
                        tuplet_stack.append((n_val / a_val) if a_val > 0 else (2.0 / 3.0))
                    else:
                        tuplet_stack.append(2.0 / 3.0)
                else:
                    tuplet_stack.append(2.0 / 3.0)
            elif t.startswith("tuplet-"):
                parts = t.split("-")
                if "stop" in t or "end" in t:
                    if tuplet_stack:
                        tuplet_stack.pop()
                elif len(parts) >= 4 and parts[2].isdigit() and parts[3].isdigit() and int(parts[2]) > 0:
                    tuplet_stack.append(int(parts[3]) / int(parts[2]))
                elif len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit() and int(parts[1]) > 0:
                    tuplet_stack.append(int(parts[2]) / int(parts[1]))
                else:
                    tuplet_stack.append(2.0 / 3.0)
            elif t in _DUR_BEATS:
                if in_grace:
                    in_grace = False
                elif in_chord:
                    in_chord = False
                else:
                    # Whole-measure rest (`rest whole`) occupies at most 1 bar in any meter
                    if t == "whole" and i > 0 and toks[i - 1] == "rest":
                        b = min(4.0, cur_expected)
                    else:
                        b = _DUR_BEATS[t]
                    dots = 0
                    j = i + 1
                    while j < n and j <= i + 5:
                        nt = toks[j]
                        if nt == "dot":
                            dots += 1
                        elif nt == "dot2":
                            dots += 2
                        elif (
                            nt in _DUR_BEATS
                            or nt == "bar"
                            or nt == "barline"
                            or (nt.startswith("bar-") and nt != "bar-rest")
                            or nt.startswith(("voice-", "<"))
                        ):
                            break
                        j += 1
                    if dots == 1:
                        b *= 1.5
                    elif dots == 2:
                        b *= 1.75
                    tuplet_scale = math.prod(tuplet_stack) if tuplet_stack else 1.0
                    voice_beats[cur_voice] = voice_beats.get(cur_voice, 0.0) + b * tuplet_scale
        if any(vb > 1.75 * cur_expected + 1e-6 for vb in voice_beats.values()):
            return "cat4_overstuffed_bar"
    return None


def discover_extra_symbolic_gold_waves(
    existing_paths: Sequence[Path],
    symbolic_dir: Path = SYMBOLIC_HW_GOLD_DIR,
) -> List[Tuple[str, Path, Optional[str], Optional[int], bool]]:
    """Auto-discover any incoming symbolic_gold_w*_65_35.jsonl pools from Agent 2 (skip raw unfiltered w1)."""
    if not symbolic_dir.is_dir():
        return []
    seen = {str(p).lower() for p in existing_paths}
    extra: List[Tuple[str, Path, Optional[str], Optional[int], bool]] = []
    for cand in sorted(symbolic_dir.glob("symbolic_gold_w*_65_35.jsonl")):
        if cand.name.lower() == "symbolic_gold_w1_65_35.jsonl":
            continue  # Superseded by HWSplit-QA-06/07 filtered symbolic_gold_w1_clean_65_35.jsonl
        if str(cand).lower() not in seen:
            extra.append((cand.stem, cand, "real_hw_gold", 14, False))
            seen.add(str(cand).lower())
    return extra

QUARANTINE_SUBSTRINGS = (
    "gallica",
    "bnf.fr",
    "cc-by-nc",
    "by-nc",
    "non-commercial",
    "openewld",
    "cvc-muscima",
    "muscima",
    "dcml_",
    "dcml-",
    "debussy-omr",
    "real-hw-train-debussy",
)


def _has_quarantine_leak(row: Dict[str, Any]) -> Optional[str]:
    blob = " ".join(
        str(row.get(k, "") or "")
        for k in ("image", "source", "source_id", "source_url", "scan_url", "license", "digital_license", "group")
    ).lower()
    xml_ref = row.get("xml_ref")
    if isinstance(xml_ref, dict):
        blob += " " + " ".join(str(v or "") for v in xml_ref.values()).lower()
    for tok in QUARANTINE_SUBSTRINGS:
        if tok in blob:
            return f"quarantine:{tok}"
    return None


_V5_FINE_20C_ERAS = frozenset({"early_20c_1900_1959", "contemporary_1960_2026"})


def _norm_era(val: Any) -> str:
    s = str(val or "").strip().lower()
    if s in _V5_FINE_20C_ERAS or s == "modern_20c_21c":
        return "20c_21c"
    return b27._normalize_era(s)


def _extract_bekerns(row: Dict[str, Any]) -> List[str]:
    """Extract bekern path list across all 4 legacy/canonical keys (plus string values)."""
    for k in ("bekerns", "bekern_canon", "bekern_paths", "bekern_files"):
        v = row.get(k)
        if isinstance(v, list):
            out = [str(x).strip() for x in v if str(x).strip()]
            if out:
                return out
        elif isinstance(v, str) and v.strip():
            return [v.strip()]
    return []


_EXP_D_RE = re.compile(r"exp[_-]d(\d+)", re.I)
_ITER_RE = re.compile(r"iter(\d+)", re.I)


def _hw_sim_wave_age_rank(row: Dict[str, Any]) -> Tuple[int, str]:
    """Return (age_rank, wave_label) for oldest-first hw_sim rotation (lower = older)."""
    blob = " ".join(
        str(row.get(k, "") or "")
        for k in ("image", "source", "source_id", "wave", "generator_version")
    ).lower()
    m_exp = _EXP_D_RE.search(blob)
    if m_exp:
        num = int(m_exp.group(1))
        return (100 + num, f"exp_d{num}")
    if "hwsim_v01019" in blob or "v0.10.19" in blob:
        return (113, "hwsim_v01019")
    m_iter = _ITER_RE.search(blob)
    if m_iter:
        num = int(m_iter.group(1))
        return (num, f"iter{num}")
    if any(tok in blob for tok in ("v0.9", "v0.10.10", "v0.10.18", "hw-sim-train")):
        return (10, "pre_v01019")
    return (999, "unknown_new")


_SYNTH_HW_DOMAINS = ("hw_sim", "synth_hw")


def _rotate_oldest_hw_sim(
    kept: List[Dict[str, Any]],
    *,
    n_replacement_available: int,
    rotate_pct: float,
    replacement_20c_count: int,
    replacement_photo_count: int,
    seed: int,
    max_base_index: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], int, Dict[str, int]]:
    """Evict up to `rotate_pct` of oldest base legacy hw_sim rows (matched to replacement volume)
    while preserving VARIANCE.md v5 synth_hw 20c_21c in [50%, 65%] and ~65/35 photo parity.
    Only considers indices < max_base_index (never evicts --extra-wave or certified post-a66d471 rows).
    """
    if rotate_pct <= 0.0 or n_replacement_available <= 0:
        return kept, 0, {}
    limit = len(kept) if max_base_index is None else min(len(kept), max_base_index)
    base_shw_idxs = [
        i
        for i in range(limit)
        if kept[i].get("domain") in _SYNTH_HW_DOMAINS and not _is_certified_post_a66d471_hwsim(kept[i])
    ]
    if not base_shw_idxs:
        return kept, 0, {}

    max_evict = min(n_replacement_available, int(round(len(base_shw_idxs) * rotate_pct)))
    if max_evict <= 0:
        return kept, 0, {}

    # Deterministically sort base hw_sim indices oldest-first (tie-break by seeded shuffle)
    rng = random.Random(seed + 777)
    tie = {i: rng.random() for i in base_shw_idxs}
    ranked = sorted(base_shw_idxs, key=lambda i: (_hw_sim_wave_age_rank(kept[i])[0], tie[i]))

    # Target eviction across (is_20c, is_photo) buckets to preserve both 20c_21c era balance and photo parity.
    rep_20c_frac = replacement_20c_count / max(1, n_replacement_available)
    rep_photo_frac = replacement_photo_count / max(1, n_replacement_available)
    target_evict_20c = int(round(max_evict * rep_20c_frac))
    target_evict_non20c = max_evict - target_evict_20c

    target_20c_photo = int(round(target_evict_20c * rep_photo_frac))
    target_20c_clean = target_evict_20c - target_20c_photo
    target_non20c_photo = int(round(target_evict_non20c * rep_photo_frac))
    target_non20c_clean = target_evict_non20c - target_non20c_photo

    buckets: Dict[Tuple[bool, bool], List[int]] = {
        (True, True): [],
        (True, False): [],
        (False, True): [],
        (False, False): [],
    }
    for i in ranked:
        is_20c = _norm_era(kept[i].get("era") or kept[i].get("era_bucket")) == "20c_21c"
        is_photo = str(kept[i].get("capture", "")).lower() == "photo"
        buckets[(is_20c, is_photo)].append(i)

    evict_set: set[int] = set()
    evict_set.update(buckets[(True, True)][:target_20c_photo])
    evict_set.update(buckets[(True, False)][:target_20c_clean])
    # Same-era fallback if one capture bucket in 20c_21c was short
    evicted_20c = sum(1 for i in evict_set if _norm_era(kept[i].get("era") or kept[i].get("era_bucket")) == "20c_21c")
    if evicted_20c < target_evict_20c:
        for i in ranked:
            if i not in evict_set and _norm_era(kept[i].get("era") or kept[i].get("era_bucket")) == "20c_21c":
                evict_set.add(i)
                evicted_20c += 1
                if evicted_20c >= target_evict_20c:
                    break

    evict_set.update(buckets[(False, True)][:target_non20c_photo])
    evict_set.update(buckets[(False, False)][:target_non20c_clean])
    # Same-era fallback if one capture bucket in non-20c was short
    evicted_non20c = len(evict_set) - evicted_20c
    if evicted_non20c < target_evict_non20c:
        for i in ranked:
            if i not in evict_set and _norm_era(kept[i].get("era") or kept[i].get("era_bucket")) != "20c_21c":
                evict_set.add(i)
                evicted_non20c += 1
                if evicted_non20c >= target_evict_non20c:
                    break

    # Fill any remainder strictly oldest-first if one era bucket was smaller than target
    if len(evict_set) < max_evict:
        for i in ranked:
            if i not in evict_set:
                evict_set.add(i)
                if len(evict_set) >= max_evict:
                    break

    by_wave: Counter[str] = Counter()
    for i in evict_set:
        by_wave[_hw_sim_wave_age_rank(kept[i])[1]] += 1

    new_kept = [r for i, r in enumerate(kept) if i not in evict_set]
    return new_kept, len(evict_set), dict(by_wave)


def _apply_photo_parity_to_clean_rows(
    rows: List[Dict[str, Any]],
    *,
    out_photo_dir: Path,
    target_photo_frac: float = 0.65,
    seed: int = 2828,
) -> int:
    """Run photo-degrade --cpu --profile-mix variance_v4 --variance-v3 on 65% of clean-only GOLD rows."""
    if not rows or not PHOTO_DEGRADE_BIN.is_file():
        return 0
    clean_idxs = [
        i for i, r in enumerate(rows)
        if (str(r.get("capture") or "").strip().lower() or "clean") == "clean"
    ]
    if len(clean_idxs) != len(rows) or len(clean_idxs) < 3:
        return 0  # Already mixed or too tiny
    rng = random.Random(seed)
    rng.shuffle(clean_idxs)
    n_photo = round(len(clean_idxs) * target_photo_frac)
    photo_set = set(clean_idxs[:n_photo])

    stage_in = out_photo_dir / "_stage_in"
    stage_out = out_photo_dir / "_stage_out"
    shutil.rmtree(stage_in, ignore_errors=True)
    shutil.rmtree(stage_out, ignore_errors=True)
    out_photo_dir.mkdir(parents=True, exist_ok=True)
    stage_in.mkdir(parents=True, exist_ok=True)
    stage_out.mkdir(parents=True, exist_ok=True)

    try:
        for i in sorted(photo_set):
            src = Path(rows[i]["image"])
            if src.is_file():
                shutil.copy2(src, stage_in / f"r{i:06d}_{src.name}")

        proc = subprocess.run(
            [
                str(PHOTO_DEGRADE_BIN),
                "--cpu",
                "--input", str(stage_in),
                "--out-dir", str(stage_out),
                "--format", "jpeg",
                "--profile-mix", "variance_v4",
                "--variance-v3",
                "--suffix", "_photo",
                "--seed", str(seed),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(300, len(photo_set) * 15),
        )
        if proc.returncode != 0:
            raise RuntimeError(f"photo-degrade failed ({proc.returncode}): {proc.stderr[:300]}")

        from PIL import Image
        degraded = 0
        for i in sorted(photo_set):
            orig_img = str(rows[i]["image"])
            stem = f"r{i:06d}_{Path(orig_img).stem}"
            esc_stem = glob.escape(stem)
            cands = list(stage_out.glob(f"{esc_stem}*.jpg")) + list(stage_out.glob(f"{esc_stem}*.jpeg"))
            if not cands:
                continue
            dst = out_photo_dir / f"{stem}_photo.jpg"
            cands[0].replace(dst)
            with Image.open(dst) as im:
                w, h = im.size
            orig_sha = str(
                rows[i].get("source_sha256") or rows[i].get("sha256") or rows[i].get("image_sha256") or ""
            ).strip().lower()
            if not orig_sha and Path(orig_img).is_file():
                orig_sha = hashlib.sha256(Path(orig_img).read_bytes()).hexdigest()
            if orig_sha:
                rows[i]["source_sha256"] = orig_sha
            new_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
            rows[i]["_orig_image"] = orig_img
            rows[i]["image"] = str(dst)
            rows[i]["sha256"] = new_sha
            rows[i]["image_sha256"] = new_sha
            rows[i]["capture"] = "photo"
            rows[i]["capture_mode"] = "photo_variance_v4"
            rows[i]["width"] = w
            rows[i]["height"] = h
            rows[i]["orientation"] = "landscape" if w > h else "portrait"
            degraded += 1
        return degraded
    finally:
        shutil.rmtree(stage_in, ignore_errors=True)
        shutil.rmtree(stage_out, ignore_errors=True)


def build_iter28_manifest(
    *,
    base_manifest: Optional[Path] = DEFAULT_BASE,
    wave_specs: Sequence[Tuple[str, Path, Optional[str], Optional[int], bool]] = DEFAULT_WAVES,
    include_if_exists: bool = True,
    drop_real_hw_pseudo: bool = True,
    rotate_oldest_hw_sim_pct: float = 0.25,
    max_synth_20c_cap_pct: float = 64.5,
    seed: int = 20261207,
    validate_gt: bool = True,
    check_files_exist: bool = True,
    photo_degrade_clean_gold_dir: Optional[Path] = None,
    vault60_blocklist_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Merge iter27 base + all verified commercial-clean waves with strict VARIANCE.md v5 gates."""
    vault_bl = (
        awv.load_vault60_blocklist(vault60_blocklist_path)
        if vault60_blocklist_path is not None
        else awv.load_vault60_blocklist()
    )

    seen_images: set[str] = set()
    seen_source_ids: set[str] = set()
    seen_sha256: set[str] = set()
    base_row_ids: set[int] = set()
    gt_validated_ids: set[int] = set()
    kept: List[Dict[str, Any]] = []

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
        "legacy_hwsim_poison_by_cat": {},
        "license_blocked": 0,
        "eval_blocklist_blocked": 0,
        "vault60_blocked": 0,
        "nh_slash_pitched_blocked": 0,
        "empty_bekern_blocked": 0,
        "real_hw_pseudo_dropped": 0,
        "hw_sim_oldest_rotated_out": 0,
        "hw_sim_rotated_out_by_wave": {},
        "synth_20c_cap_trimmed": 0,
        "real_hw_19c_pseudo_trimmed": 0,
        "gt_validation_dropped": 0,
        "gt_validation_offending": 0,
        "clean_gold_photo_degraded": 0,
    }

    def _ingest_wave(
        tag: str,
        raw_rows: List[Dict[str, Any]],
        forced_domain: Optional[str],
        forced_lm: Optional[int],
        is_base: bool = False,
    ) -> int:
        added = 0
        for r in raw_rows:
            rec = dict(r)
            orig_img_str = str(rec.pop("_orig_image", "") or "").strip()
            if forced_domain is not None:
                rec["domain"] = forced_domain
            if drop_real_hw_pseudo and str(rec.get("domain") or "") == "real_hw_pseudo":
                stats["real_hw_pseudo_dropped"] += 1
                continue
            if forced_lm is not None:
                rec["layer_mask"] = int(forced_lm)

            # Map VARIANCE.md v5 canonical fine eras to coarse "20c_21c" without clobbering to "unknown"
            raw_era = rec.get("era") or rec.get("era_bucket")
            raw_era_s = str(raw_era or "").strip().lower()
            if raw_era_s in _V5_FINE_20C_ERAS:
                rec["era"] = raw_era_s
                rec["era_bucket"] = "20c_21c"
            else:
                rec["era"] = _norm_era(raw_era)

            check_rec = {**rec, "image": orig_img_str} if orig_img_str else None
            if _is_hwsim_bug_b_quarantined(rec) or (check_rec is not None and _is_hwsim_bug_b_quarantined(check_rec)):
                stats["hw_sim_bug_b_quarantined"] += 1
                continue
            if _is_hwsplit_qa_quarantined(rec) or (check_rec is not None and _is_hwsplit_qa_quarantined(check_rec)):
                stats["hwsplit_qa_quarantined"] += 1
                continue

            img_str = str(rec.get("image") or "").strip()
            if not img_str:
                stats["missing_file"] += 1
                continue
            if not str(rec.get("capture") or "").strip():
                rec["capture"] = "photo" if Path(img_str).name.lower().endswith("_photo.jpg") else "clean"
            img_key = b27._norm_path(img_str)
            orig_img_key = b27._norm_path(orig_img_str) if orig_img_str else ""
            if img_key in seen_images or (orig_img_key and orig_img_key in seen_images):
                stats["dedup_image"] += 1
                continue

            beks = _extract_bekerns(rec)
            rec["bekerns"] = beks
            rec.pop("bekern_canon", None)
            rec.pop("bekern_paths", None)
            rec.pop("bekern_files", None)
            dom = str(rec.get("domain") or "unknown")
            src_id = str(rec.get("source_id") or "").strip()
            # Only dedup by source_id on real-HW archival scans (per-page scan IDs).
            # Multi-page hw_sim / printed / pre_engraved waves share work-level source_ids across pages
            # and across printed vs hw_sim renders, so they must dedup by image path & sha256 only!
            if not is_base and dom in ("real_hw_gold", "real_hw_pseudo") and src_id and src_id in seen_source_ids:
                stats["dedup_source_id"] += 1
                continue

            sha = str(rec.get("sha256") or rec.get("image_sha256") or "").strip().lower()
            src_sha = str(rec.get("source_sha256") or "").strip().lower()
            if (sha and sha in seen_sha256) or (src_sha and src_sha in seen_sha256):
                stats["dedup_sha256"] += 1
                continue
            if sha:
                rec["sha256"] = sha
                rec["image_sha256"] = sha
            if src_sha:
                rec["source_sha256"] = src_sha

            if dom != "neg_control" and not beks:
                stats["empty_bekern_blocked"] += 1
                continue

            if check_files_exist:
                if not Path(img_str).is_file() or any(not Path(b).is_file() for b in beks):
                    stats["missing_file"] += 1
                    continue

            # Quarantine & license compliance (inspect both current & pre-degrade paths)
            q_hit = _has_quarantine_leak(rec)
            if q_hit is None and check_rec is not None:
                q_hit = _has_quarantine_leak(check_rec)
            if q_hit is not None:
                stats["quarantine_blocked"] += 1
                continue
            lic_ok, _lic_reason = awv.check_license_compliance(rec)
            if lic_ok and check_rec is not None:
                lic_ok, _lic_reason = awv.check_license_compliance(check_rec)
            if not lic_ok:
                stats["license_blocked"] += 1
                continue

            # EvalBlocklist & Vault-60 (inspect both current & pre-degrade paths)
            if (
                b27._check_eval_blocklist(rec) is not None
                or awv.check_eval_blocklist(rec) is not None
                or (
                    check_rec is not None
                    and (
                        b27._check_eval_blocklist(check_rec) is not None
                        or awv.check_eval_blocklist(check_rec) is not None
                    )
                )
            ):
                stats["eval_blocklist_blocked"] += 1
                continue
            if awv.check_vault60_blocklist(rec, vault_bl) is not None or (
                check_rec is not None and awv.check_vault60_blocklist(check_rec, vault_bl) is not None
            ):
                stats["vault60_blocked"] += 1
                continue

            # Zero pure-pitched nh-slash leaks (skip re-scanning already-verified iter27 base for speed)
            if not is_base and dom != "neg_control" and b27._has_nh_slash_pitched_leak(beks):
                stats["nh_slash_pitched_blocked"] += 1
                continue

            # Surgical legacy pre-a66d471 hw_sim poison pruning (Cat 1/2/3a/4; EXP-D25+ certified bypasses)
            if dom in ("hw_sim", "synth_hw") and beks:
                poison_cat = _legacy_hwsim_poison_reason(rec, beks)
                if poison_cat is not None:
                    stats["legacy_hwsim_poison_pruned"] += 1
                    by_cat = stats["legacy_hwsim_poison_by_cat"]
                    by_cat[poison_cat] = by_cat.get(poison_cat, 0) + 1
                    continue

            # Strict bekern_version & bekern-full GT validation (reject non-full versions, stamp "full" only on verified rows)
            raw_bv = str(rec.get("bekern_version") or "").strip().lower()
            if dom != "neg_control" and raw_bv and raw_bv not in ("full", "bekern-full"):
                stats["gt_validation_dropped"] += 1
                continue
            if not is_base and validate_gt and dom != "neg_control":
                try:
                    tuv.validate_bekern_full_gt_rows([(img_str, beks, dom, raw_bv)])
                except Exception:
                    stats["gt_validation_dropped"] += 1
                    continue
                rec["bekern_version"] = "full"
                gt_validated_ids.add(id(rec))
            elif raw_bv in ("full", "bekern-full") or (is_base and not raw_bv):
                rec["bekern_version"] = "full"

            seen_images.add(img_key)
            if orig_img_key:
                seen_images.add(orig_img_key)
            if src_id and dom in ("real_hw_gold", "real_hw_pseudo"):
                seen_source_ids.add(src_id)
            if sha:
                seen_sha256.add(sha)
            if src_sha:
                seen_sha256.add(src_sha)
            if is_base:
                base_row_ids.add(id(rec))
            kept.append(rec)
            added += 1

        stats["sources"][tag] = {"raw": len(raw_rows), "added": added}
        return added

    # 1. Base iter27 manifest
    if base_manifest is not None:
        if not Path(base_manifest).is_file():
            raise FileNotFoundError(f"Base manifest not found: {base_manifest}")
        base_rows = b27._load_jsonl(Path(base_manifest))
        _ingest_wave("base_iter27", base_rows, None, None, is_base=True)
    n_base_ingested = len(kept)

    # 2. Additional waves (non-synth first, then synth_hw capped to VARIANCE.md <= 64.5% 20c_21c)
    synth_waves: List[Tuple[str, Path, Optional[str], Optional[int]]] = []
    for tag, path, fdom, flm, is_synth in wave_specs:
        p = Path(path)
        if not p.is_file():
            if include_if_exists:
                stats["missing_optional_waves"].append(f"{tag}:{p}")
                continue
            raise FileNotFoundError(f"Required wave manifest not found: {p}")
        if is_synth:
            synth_waves.append((tag, p, fdom, flm))
            continue
        raw = b27._load_jsonl(p)
        if photo_degrade_clean_gold_dir is not None and fdom == "real_hw_gold":
            tag_hash = int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big")
            wave_seed = (seed ^ tag_hash) & 0x7FFFFFFF
            n_deg = _apply_photo_parity_to_clean_rows(
                raw,
                out_photo_dir=photo_degrade_clean_gold_dir / tag,
                seed=wave_seed,
            )
            stats["clean_gold_photo_degraded"] += n_deg
        _ingest_wave(tag, raw, fdom, flm, is_base=False)

    # 3. Optional synth_hw waves (EXP-D21 / D22b / D23 / D24+):
    #    First rotate out up to `rotate_oldest_hw_sim_pct` (default 25%) of oldest base hw_sim rows
    #    matched to new replacement volume, then cap 20c_21c to stay <= max_synth_20c_cap_pct.
    if synth_waves:
        loaded_synth: List[Tuple[str, Optional[str], Optional[int], List[Dict[str, Any]]]] = []
        tot_rep_avail = 0
        tot_rep_20c = 0
        tot_rep_photo = 0
        for tag, p, fdom, flm in synth_waves:
            raw = b27._load_jsonl(p)
            loaded_synth.append((tag, fdom, flm, raw))
            tot_rep_avail += len(raw)
            tot_rep_20c += sum(1 for r in raw if _norm_era(r.get("era") or r.get("era_bucket")) == "20c_21c")
            tot_rep_photo += sum(1 for r in raw if str(r.get("capture", "")).lower() == "photo")

        if rotate_oldest_hw_sim_pct > 0.0 and tot_rep_avail > 0:
            kept, n_rot, by_wave = _rotate_oldest_hw_sim(
                kept,
                n_replacement_available=tot_rep_avail,
                rotate_pct=rotate_oldest_hw_sim_pct,
                replacement_20c_count=tot_rep_20c,
                replacement_photo_count=tot_rep_photo,
                seed=seed,
                max_base_index=n_base_ingested,
            )
            stats["hw_sim_oldest_rotated_out"] = n_rot
            stats["hw_sim_rotated_out_by_wave"] = by_wave

        rng = random.Random(seed)
        cur_shw_20c = sum(1 for r in kept if r.get("domain") in _SYNTH_HW_DOMAINS and _norm_era(r.get("era")) == "20c_21c")
        cur_shw_non20c = sum(1 for r in kept if r.get("domain") in _SYNTH_HW_DOMAINS and _norm_era(r.get("era")) != "20c_21c")
        for tag, fdom, flm, raw in loaded_synth:
            non20c_raw = [r for r in raw if _norm_era(r.get("era") or r.get("era_bucket")) != "20c_21c"]
            c20_raw = [r for r in raw if _norm_era(r.get("era") or r.get("era_bucket")) == "20c_21c"]
            # Always keep all non-20c first, then cap 20c_21c to stay <= max_synth_20c_cap_pct
            total_non20c = cur_shw_non20c + len(non20c_raw)
            cap_frac = max_synth_20c_cap_pct / 100.0
            max_total_20c = int(total_non20c * (cap_frac / max(1e-6, 1.0 - cap_frac)))
            room_20c = max(0, max_total_20c - cur_shw_20c)
            if len(c20_raw) > room_20c:
                rng.shuffle(c20_raw)
                stats["synth_20c_cap_trimmed"] += len(c20_raw) - room_20c
                c20_raw = c20_raw[:room_20c]
            sel = non20c_raw + c20_raw
            _ingest_wave(tag, sel, fdom, flm, is_base=False)
            cur_shw_20c = sum(1 for r in kept if r.get("domain") in _SYNTH_HW_DOMAINS and _norm_era(r.get("era")) == "20c_21c")
            cur_shw_non20c = sum(1 for r in kept if r.get("domain") in _SYNTH_HW_DOMAINS and _norm_era(r.get("era")) != "20c_21c")

    # 3b. Enforce real_hw 20c_21c >= 35.5% floor (keep 100% of real_hw_gold & 100% of 20c_21c;
    #     trim only excess 19c real_hw_pseudo rows if needed so VARIANCE.md v5 real_hw_era_gates_pass=True)
    rhw_all = [r for r in kept if r.get("domain") in ("real_hw_gold", "real_hw_pseudo")]
    rhw_20c = sum(1 for r in rhw_all if _norm_era(r.get("era")) == "20c_21c")
    if rhw_all and (rhw_20c / len(rhw_all)) < 0.355:
        max_tot_rhw = int(rhw_20c / 0.355)
        need_trim = len(rhw_all) - max_tot_rhw
        pseudo_19c_idxs = [
            i for i, r in enumerate(kept)
            if r.get("domain") == "real_hw_pseudo" and _norm_era(r.get("era")) == "19c"
        ]
        if need_trim > 0 and pseudo_19c_idxs:
            rng_bal = random.Random(seed + 99)
            rng_bal.shuffle(pseudo_19c_idxs)
            drop_set = set(pseudo_19c_idxs[:need_trim])
            kept = [r for i, r in enumerate(kept) if i not in drop_set]
            stats["real_hw_19c_pseudo_trimmed"] = len(drop_set)

    # 4. Validate any remaining unvalidated non-base rows (skip rows already validated in _ingest_wave or base_iter27)
    if validate_gt and kept:
        to_check = [r for r in kept if id(r) not in gt_validated_ids and id(r) not in base_row_ids]
        if to_check:
            gt_tuples = [
                (
                    str(r["image"]),
                    _extract_bekerns(r),
                    str(r.get("domain", "unknown")),
                    str(r.get("bekern_version") or "").strip(),
                )
                for r in to_check
            ]
            try:
                tuv.validate_bekern_full_gt_rows(gt_tuples)
            except Exception as e:
                stats["gt_validation_offending"] = 1
                raise RuntimeError(f"validate_bekern_full_gt_rows failed on new iter28 rows: {e}") from e

    # 5. Compute VARIANCE.md v5 summary & gates (map fine v5 eras to coarse 20c_21c for b27 summary)
    v5_rows = [
        {**r, "era": _norm_era(r.get("era") or r.get("era_bucket"))}
        if str(r.get("era") or "").strip().lower() in _V5_FINE_20C_ERAS
        else r
        for r in kept
    ]
    v5 = b27._summarize_variance_v5(v5_rows)
    rhw_rows = [r for r in kept if r.get("domain") in ("real_hw_gold", "real_hw_pseudo")]
    rhw_photo_pct = round(
        100.0 * sum(1 for r in rhw_rows if str(r.get("capture", "")).lower() == "photo") / max(1, len(rhw_rows)),
        2,
    )
    shw_rows = [r for r in kept if r.get("domain") in _SYNTH_HW_DOMAINS]
    shw_20c_pct = round(
        100.0 * sum(1 for r in shw_rows if _norm_era(r.get("era")) == "20c_21c") / max(1, len(shw_rows)),
        2,
    )
    gates = {
        "real_hw_era_gates_pass": bool(v5["real_hw_era_gates_pass"]),
        "real_hw_photo_parity_pass": (len(rhw_rows) == 0) or (55.0 <= rhw_photo_pct <= 68.0),
        "synth_hw_20c_cap_pass": (len(shw_rows) == 0) or (50.0 <= shw_20c_pct <= 65.0),
        "zero_gt_offending": stats["gt_validation_offending"] == 0,
    }
    gates["all_gates_pass"] = all(gates.values())

    summary = {
        "stats": stats,
        "variance_v5": v5,
        "real_hw_photo_pct": rhw_photo_pct,
        "synth_hw_20c_21c_pct": shw_20c_pct,
        "gates": gates,
    }
    return kept, summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build VARIANCE.md v5 compliant iter28 unified manifest")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--extra-wave", action="append", default=[], help="Repeatable TAG=PATH extra manifest")
    ap.add_argument(
        "--drop-real-hw-pseudo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop all real_hw_pseudo rows from SFT (default: True — 100%% exact GT in SFT; unlabeled HW goes to RLVR)",
    )
    ap.add_argument(
        "--rotate-oldest-hw-sim-pct",
        type=float,
        default=0.25,
        help="Standing policy: evict up to this fraction of oldest base hw_sim rows when new VARIANCE v5 synth waves arrive (default: 0.25)",
    )
    ap.add_argument("--max-synth-20c-pct", type=float, default=64.5)
    ap.add_argument("--photo-degrade-clean-gold-dir", type=Path, default=None)
    ap.add_argument("--run-audit-hw-variance", action="store_true", help="Run audit_hw_variance.py on written manifest")
    ap.add_argument("--skip-gt-validate", action="store_true")
    ap.add_argument(
        "--allow-real-hw-era-underflow",
        action="store_true",
        help="Allow writing --out if only real_hw_era_gates_pass is False (never discard spotless 19c GOLD rows; all other gates must pass)",
    )
    ap.add_argument("--dry-run", action="store_true", help="Validate & print summary JSON without writing --out")
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args(argv)

    waves = list(DEFAULT_WAVES)
    waves.extend(discover_extra_symbolic_gold_waves([w[1] for w in waves]))
    for spec in args.extra_wave:
        if "=" not in spec:
            raise ValueError(f"--extra-wave must be TAG=PATH, got {spec!r}")
        t, p = spec.split("=", 1)
        waves.append((t.strip(), Path(p.strip()), None, None, False))

    rows, summary = build_iter28_manifest(
        base_manifest=args.base,
        wave_specs=waves,
        include_if_exists=True,
        drop_real_hw_pseudo=bool(args.drop_real_hw_pseudo),
        rotate_oldest_hw_sim_pct=float(args.rotate_oldest_hw_sim_pct),
        max_synth_20c_cap_pct=args.max_synth_20c_pct,
        seed=args.seed,
        validate_gt=not args.skip_gt_validate,
        photo_degrade_clean_gold_dir=None if args.dry_run else args.photo_degrade_clean_gold_dir,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    gates = summary["gates"]
    non_era_pass = (
        gates["real_hw_photo_parity_pass"]
        and gates["synth_hw_20c_cap_pass"]
        and gates["zero_gt_offending"]
    )
    if not gates["all_gates_pass"]:
        if args.allow_real_hw_era_underflow and non_era_pass:
            print(
                "[iter28] NOTE: Proceeding with --allow-real-hw-era-underflow "
                "(preserving all spotless 19c real_hw_gold rows; all other VARIANCE.md v5 gates PASS).",
                file=sys.stderr,
            )
        else:
            print("[iter28] WARNING: One or more VARIANCE.md v5 gates failed!", file=sys.stderr)
            return 2

    if not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        tmp.replace(args.out)
        print(f"[iter28] Wrote {len(rows)} rows -> {args.out}", flush=True)
        if args.run_audit_hw_variance:
            audit_out = args.out.with_name(args.out.stem + "_audit.json")
            proc = subprocess.run(
                [sys.executable, str(MVD_DIR / "audit_hw_variance.py"), str(args.out), "--out", str(audit_out)],
                check=False,
                timeout=600,
            )
            return int(proc.returncode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

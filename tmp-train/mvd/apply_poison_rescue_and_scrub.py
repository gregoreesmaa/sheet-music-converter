#!/usr/bin/env python3
"""Atomic Master Poison Rescue + Scrub Pipeline for UniOMR full-page manifests.

Reads ``D:\\tmp\\uni_fullpage_v3_140m_v7_iter36_final.jsonl`` and the
``poison_audit_*.json`` audit reports, performs deterministic repair (writing
repaired ``.bekern`` copies under ``D:\\tmp\\repaired_bekern_v8\\`` without ever
mutating raw files), recycles verified staffless covers / blank versos into
``neg_control``, hard-deletes all confirmed poison, optionally appends rescued
Meertens MTC rows, atomically writes ``D:\\tmp\\uni_fullpage_v3_140m_v8_unpoisoned.jsonl``,
and verifies with ``train_uni_v2.load_fullpage_manifest_rows(..., require_bekern_full_gt=True, fail_fast=True)``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_canon as bc  # noqa: E402
import bekern_full as bf  # noqa: E402
import train_grpo_rlvr as tgr  # noqa: E402
import train_uni_v2 as tv2  # noqa: E402

DEFAULT_MANIFEST = Path(r"D:\tmp\uni_fullpage_v3_140m_v7_iter36_final.jsonl")
DEFAULT_AUDIT_DIR = Path(r"C:\Users\grego\.gemini\antigravity-cli\brain\d8495aed-74ab-4ac9-9003-85efce31b0cb\scratch")
DEFAULT_AUDIT_06 = Path(r"C:\Users\grego\.gemini\antigravity-cli\brain\4728edf9-02b8-4c94-9d10-1e569f55e100\scratch\poison_audit_06.json")
DEFAULT_REPAIRED_DIR = Path(r"D:\tmp\repaired_bekern_v8")
DEFAULT_OUT_MANIFEST = Path(r"D:\tmp\uni_fullpage_v3_140m_v8_unpoisoned.jsonl")

_DOT_BEFORE_STEP_RE = re.compile(
    r"\b(unpitched\s+(?:whole|half|quarter|eighth|16th|32nd|64th|128th|256th|breve|longa))\s+"
    r"((?:dot\s+)+)([A-G]\s+-?\d+)\b"
)
_TUP_OPEN_RE = re.compile(r"^tup-open-(\d+):(\d+)$")
_CLOSING_BARLINES = frozenset({"bar", "bar-double", "bar-light-heavy", "bar-repeat-right"})
_NOTE_REST_MARKERS = frozenset({"rest", "whole", "half", "quarter", "eighth", "16th", "32nd", "64th", "128th", "breve", "longa"})
_MAX_MULTIREST_VAL = 94


def _load_json_optional(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None or not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _is_cvc_row(rec: Mapping[str, Any]) -> bool:
    img = str(rec.get("image") or "").lower()
    src = str(rec.get("source") or "").lower()
    sid = str(rec.get("source_id") or "").lower()
    return ("dolores" in img) or ("cvc.dolores" in sid) or ("cvc_dolores" in src)


def _is_meertens_row(rec: Mapping[str, Any]) -> bool:
    img = str(rec.get("image") or "").lower()
    src = str(rec.get("source") or "").lower()
    sid = str(rec.get("source_id") or "").lower()
    return ("meertens-mtc" in img) or ("meertens_mtc" in img) or ("meertens_mtc" in sid) or ("meertens_mtc" in src)


def _is_scorestroke_row(rec: Mapping[str, Any]) -> bool:
    img = str(rec.get("image") or "").lower()
    src = str(rec.get("source") or "").lower()
    sid = str(rec.get("source_id") or "").lower()
    return ("scorestroke" in img) or ("scorestroke" in src) or ("scorestroke" in sid)


def _validate_bekern_systems_fsa(sys_texts: Sequence[str], *, check_rust: bool = False) -> bool:
    """Verify full-page encoding (0 OOVs against FULL_TOKEN_TO_ID) and grammar FSA (+ optional Rust compile)."""
    joined_parts: List[str] = []
    for s_idx, txt in enumerate(sys_texts):
        toks = txt.split()
        if not toks:
            return False
        if s_idx > 0 and toks[0].startswith("<schema:"):
            toks = toks[1:]
        joined_parts.append(" ".join(toks))
    full_str = " <sys> ".join(joined_parts)
    try:
        enc = bf.encode_bekern_full_sequence(full_str, add_bos_eos=False)
    except Exception:
        return False

    fsa = bf.BekernFullGrammarState(strict=False, allow_percussion_tab=True)
    for tid in enc["music_ids"]:
        allow, _ = fsa.allowed()
        if tid not in allow:
            return False
        fsa.step(tid)
    if not fsa.allowed()[1]:
        return False

    if check_rust:
        exe = tgr._find_assembly_serialize_bin()
        if exe is not None and exe.is_file():
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                out_dir = td_p / "out"
                out_dir.mkdir(parents=True, exist_ok=True)
                for s_idx, txt in enumerate(sys_texts):
                    ip = td_p / f"s{s_idx}.bekern"
                    ip.write_text(txt, encoding="utf-8")
                    try:
                        res = subprocess.run(
                            [str(exe), "bekern2musicxml", "--input", str(ip), "--out", str(out_dir)],
                            capture_output=True,
                            text=True,
                            timeout=5.0,
                        )
                    except Exception:
                        return False
                    if res.returncode != 0 or not (out_dir / f"s{s_idx}.musicxml").is_file():
                        return False
    return True


def repair_dot_before_step(sys_texts: Sequence[str]) -> Optional[List[str]]:
    """Move `dot+` after `<Step> <Octave>` on `unpitched <dur> dot+ <Step> <Octave>`."""
    out: List[str] = []
    changed = False
    for txt in sys_texts:
        fixed = _DOT_BEFORE_STEP_RE.sub(r"\1 \3 \2", txt)
        fixed = " ".join(fixed.split())
        if fixed != " ".join(txt.split()):
            changed = True
        out.append(fixed)
    return out if changed else None


def _split_multirest_chunks(total_n: int, max_val: int = _MAX_MULTIREST_VAL) -> List[int]:
    """Split `total_n >= 2` into chunks `c` with `2 <= c <= max_val`."""
    if total_n <= max_val:
        return [total_n]
    chunks: List[int] = []
    rem = total_n
    while rem > max_val:
        take = max_val - 1 if (rem - max_val == 1) else max_val
        chunks.append(take)
        rem -= take
    chunks.append(rem)
    return chunks


def _is_pure_bar_rest_measure(staff_segs: Sequence[Sequence[str]], barline: Optional[str]) -> bool:
    if barline not in _CLOSING_BARLINES or not staff_segs:
        return False
    for seg in staff_segs:
        if list(seg) not in (["bar-rest"], ["voice-1", "bar-rest"]):
            return False
    return True


def _collapse_consecutive_bar_rests_in_system(sys_text: str) -> Tuple[str, bool]:
    """Collapse `N >= 2` consecutive pure `[voice-1] bar-rest` measures into `<multirest> multirest-N bar`."""
    toks = sys_text.split()
    if toks.count("bar-rest") < 2:
        return sys_text, False

    prefix, rest, _ = bc._split_leading_stream_wrappers(toks)
    if not rest:
        return sys_text, False
    hdr_toks, body_toks = bc._split_leading_headers(rest)
    if not body_toks:
        return sys_text, False

    # Extract trailing Layer-3 spans if any so we never break spans containing 'bar'
    music_body, trailing_spans = bc._extract_layer3_spans(body_toks)
    measures: List[Tuple[List[List[str]], Optional[str]]] = []
    cur_staff_segs: List[List[str]] = []
    cur_seg: List[str] = []
    for tok in music_body:
        if tok == "<staff>":
            cur_staff_segs.append(cur_seg)
            cur_seg = []
        elif tok in _CLOSING_BARLINES:
            cur_staff_segs.append(cur_seg)
            measures.append((cur_staff_segs, tok))
            cur_staff_segs = []
            cur_seg = []
        else:
            cur_seg.append(tok)
    if cur_seg or cur_staff_segs:
        cur_staff_segs.append(cur_seg)
        measures.append((cur_staff_segs, None))

    out_measures: List[Tuple[List[List[str]], Optional[str]]] = []
    changed = False
    n_m = len(measures)
    i = 0
    while i < n_m:
        segs, barline = measures[i]
        if not _is_pure_bar_rest_measure(segs, barline):
            out_measures.append((segs, barline))
            i += 1
            continue

        run_end = i + 1
        last_barline = barline
        # Intermediate bars in a run must terminate with standard "bar"; last bar can carry double/final barline.
        if last_barline == "bar":
            while run_end < n_m:
                n_segs, n_bar = measures[run_end]
                if not _is_pure_bar_rest_measure(n_segs, n_bar):
                    break
                last_barline = n_bar
                run_end += 1
                if n_bar != "bar":
                    break

        run_len = run_end - i
        if run_len < 2:
            out_measures.append((segs, barline))
            i += 1
            continue

        changed = True
        chunks = _split_multirest_chunks(run_len, _MAX_MULTIREST_VAL)
        for c_idx, c_val in enumerate(chunks):
            c_bar = last_barline if (c_idx == len(chunks) - 1) else "bar"
            out_measures.append(([["<multirest>", f"multirest-{c_val}"]], c_bar))
        i = run_end

    if not changed:
        return sys_text, False

    rebuilt: List[str] = list(prefix) + list(hdr_toks)
    for segs, barline in out_measures:
        for s_idx, seg in enumerate(segs):
            if s_idx > 0:
                rebuilt.append("<staff>")
            rebuilt.extend(seg)
        if barline is not None:
            rebuilt.append(barline)
    for sp in trailing_spans:
        rebuilt.extend(sp)
    return " ".join(rebuilt), True


def repair_cvc_multirest(sys_texts: Sequence[str]) -> Optional[List[str]]:
    """Collapse consecutive pure `bar-rest` bars in clean CVC.Dolores systems and verify vocab/FSA."""
    repaired: List[str] = []
    any_changed = False
    for txt in sys_texts:
        new_txt, chg = _collapse_consecutive_bar_rests_in_system(txt)
        repaired.append(new_txt)
        if chg:
            any_changed = True
    if not any_changed:
        return None
    if not _validate_bekern_systems_fsa(repaired, check_rust=False):
        return None
    return repaired


def repair_unclosed_dyadic_tuplets(sys_texts: Sequence[str]) -> Optional[List[str]]:
    """Close unclosed exact-dyadic `tup-open-*` before bar/`<staff>`/EOS and verify FSA + Rust compile."""
    repaired: List[str] = []
    any_inserted = False
    for txt in sys_texts:
        toks = txt.split()
        out: List[str] = []
        depth = 0
        for tok in toks:
            m = _TUP_OPEN_RE.match(tok)
            if m is not None:
                a_val, n_val = int(m.group(1)), int(m.group(2))
                # Require valid positive exact-dyadic denominator (power of 2)
                if a_val <= 0 or n_val <= 0 or (n_val & (n_val - 1)) != 0:
                    return None
                depth += 1
                out.append(tok)
            elif tok == "tup-open":
                depth += 1
                out.append(tok)
            elif tok == "tup-close":
                if depth <= 0:
                    return None
                depth -= 1
                out.append(tok)
            elif tok in _CLOSING_BARLINES or tok == "<staff>":
                while depth > 0:
                    out.append("tup-close")
                    depth -= 1
                    any_inserted = True
                out.append(tok)
            else:
                out.append(tok)
        while depth > 0:
            out.append("tup-close")
            depth -= 1
            any_inserted = True
        repaired.append(" ".join(out))

    if not any_inserted:
        return None
    if not _validate_bekern_systems_fsa(repaired, check_rust=True):
        return None
    return repaired


def _row_has_mixed_corrupt_bar_rest(rec: Mapping[str, Any]) -> bool:
    for bp in rec.get("bekerns", []):
        toks = Path(bp).read_text(encoding="utf-8").split()
        if "bar-rest" not in toks:
            continue
        cur: List[str] = []
        for t in toks:
            if t == "<staff>" or t in _CLOSING_BARLINES:
                if "bar-rest" in cur and any(m in cur for m in _NOTE_REST_MARKERS):
                    return True
                if cur.count("bar-rest") > 1:
                    return True
                cur = []
            else:
                cur.append(t)
        if "bar-rest" in cur and (cur.count("bar-rest") > 1 or any(m in cur for m in _NOTE_REST_MARKERS)):
            return True
    return False


def _rank_gold_candidate(idx: int, rec: Mapping[str, Any]) -> Tuple[int, int, int, int, int]:
    beks = rec.get("bekerns", [])
    n_sys = len(beks)
    n_tok = int(rec.get("n_tokens") or 0)
    if n_tok <= 0 and beks:
        n_tok = sum(len(Path(bp).read_text(encoding="utf-8").split()) for bp in beks if Path(bp).is_file())
    bv_full = 1 if str(rec.get("bekern_version") or "").lower() in ("full", "bekern-full") else 0
    src = str(rec.get("source") or "").lower()
    pref_src = 1 if src in ("gold_v4_cat_exact_openscore_sq", "near_gold_fixed_b", "gold_dp_bekern_ranked_v1", "rism_gold_modelfree_v2", "exp_u01_openscore_lieder") or src.startswith("near_gold") else 0
    return (n_sys, n_tok, bv_full, pref_src, -idx)


def _select_diverse_cluster_winners(
    indices: Sequence[int],
    rows: Sequence[Mapping[str, Any]],
    cap: int = 8,
) -> Set[int]:
    """Select up to `cap` maximally diverse surviving rows (1 clean + distinct style/capture pairs)."""
    if len(indices) <= cap:
        return set(indices)

    selected: List[int] = []
    seen_idx: Set[int] = set()

    def _capture_tag(r: Mapping[str, Any]) -> str:
        c = str(r.get("capture") or "").strip().lower()
        if c:
            return c
        return "photo" if (r.get("is_photo") or r.get("photo_degraded") or "_photo" in str(r.get("image") or "").lower()) else "clean"

    # Pass 1: pick at most 1 clean row first
    clean_cands = [i for i in indices if _capture_tag(rows[i]) == "clean"]
    if clean_cands:
        pick = clean_cands[0]
        selected.append(pick)
        seen_idx.add(pick)

    seen_pairs: Set[Tuple[str, str, str]] = {
        (str(rows[i].get("style") or ""), _capture_tag(rows[i]), str(rows[i].get("domain") or ""))
        for i in selected
    }
    seen_styles: Set[str] = {str(rows[i].get("style") or "") for i in selected}

    # Pass 2a: prefer unseen styles first
    for i in indices:
        if len(selected) >= cap:
            break
        if i in seen_idx:
            continue
        r = rows[i]
        st = str(r.get("style") or "")
        cap_t = _capture_tag(r)
        key = (st, cap_t, str(r.get("domain") or ""))
        if st not in seen_styles:
            selected.append(i)
            seen_idx.add(i)
            seen_pairs.add(key)
            seen_styles.add(st)

    # Pass 2b: unseen (style, capture, domain) pairs
    for i in indices:
        if len(selected) >= cap:
            break
        if i in seen_idx:
            continue
        r = rows[i]
        st = str(r.get("style") or "")
        cap_t = _capture_tag(r)
        key = (st, cap_t, str(r.get("domain") or ""))
        if key not in seen_pairs:
            selected.append(i)
            seen_idx.add(i)
            seen_pairs.add(key)

    # Pass 3: fill remaining up to cap deterministically
    for i in indices:
        if len(selected) >= cap:
            break
        if i not in seen_idx:
            selected.append(i)
            seen_idx.add(i)

    return set(selected)


def _write_repaired_bekerns(
    row_idx: int,
    tag: str,
    sys_texts: Sequence[str],
    repaired_dir: Path,
) -> Tuple[List[str], int, str]:
    sub_dir = repaired_dir / tag / f"{row_idx // 1000:03d}"
    new_paths: List[str] = []
    h = hashlib.sha256()
    n_toks = 0
    for s_idx, txt in enumerate(sys_texts):
        out_p = sub_dir / f"r{row_idx:06d}_s{s_idx:02d}.bekern"
        _atomic_write_text(out_p, txt + "\n")
        new_paths.append(str(out_p))
        n_toks += len(txt.split())
        h.update(txt.encode("utf-8"))
        h.update(b"\n")
    return new_paths, n_toks, h.hexdigest()


def run_pipeline(
    *,
    manifest_path: Path,
    audit_dir: Path,
    audit_06_path: Optional[Path],
    repaired_dir: Path,
    out_manifest: Path,
    meertens_rescued_jsonl: Optional[Path] = None,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))

    total_before = len(rows)
    real_hw_gold_before = sum(1 for r in rows if str(r.get("domain") or "").lower() == "real_hw_gold")

    # Load all available poison_audit_*.json reports
    audits: Dict[str, Optional[Dict[str, Any]]] = {}
    for num in ("01", "02", "03", "04", "05", "07", "08", "09", "10", "11", "12", "13", "14", "17", "18", "19", "20"):
        audits[num] = _load_json_optional(audit_dir / f"poison_audit_{num}.json")
    audits["06"] = _load_json_optional(audit_06_path)

    # ------------------------------------------------------------------
    # 1. Identify Recycle-to-Neg-Control rows (takes precedence over delete)
    # ------------------------------------------------------------------
    recycle_nc: Set[int] = {50523, 12262}
    if audits["19"]:
        for r in audits["19"].get("confirmed_poison_rows", []):
            if "staffless_cover_page_mismatch" in r.get("reason_codes", []):
                idx = int(r["row_idx"])
                if idx != 49978:
                    recycle_nc.add(idx)

    # ------------------------------------------------------------------
    # 2. Identify Hard-Delete rows
    # ------------------------------------------------------------------
    hard_delete: Set[int] = set()
    delete_reasons: Dict[int, Set[str]] = defaultdict(set)

    def _mark_del(idx: int, reason: str) -> None:
        if idx in recycle_nc:
            return
        hard_delete.add(idx)
        delete_reasons[idx].add(reason)

    # 2a. All 1,873 Meertens MTC rows
    for idx, r in enumerate(rows):
        if _is_meertens_row(r):
            _mark_del(idx, "meertens_mtc_unaligned")
    if audits["09"]:
        for r in audits["09"].get("poison_rows", []):
            if r.get("subcorpus") == "MTC-FS-INST-2.0":
                _mark_del(int(r["row_idx"]), "meertens_mtc_unaligned")

    # 2b. All 239 ScoreStroke 1-bar strips
    for idx, r in enumerate(rows):
        if _is_scorestroke_row(r):
            _mark_del(idx, "scorestroke_1bar_strip")

    # 2c. All 285 audit_03 CVC.Dolores rows
    cvc_03_indices: Set[int] = set()
    if audits["03"]:
        for r in audits["03"].get("poison_rows", []):
            idx = int(r["row_idx"])
            if _is_cvc_row(rows[idx]):
                cvc_03_indices.add(idx)
                _mark_del(idx, "cvc_dolores_audit03")

    # 2d. Solid-white PNGs
    for idx in (12801, 18068, 21368, 28630):
        _mark_del(idx, "solid_white_png")
    if audits["01"]:
        for r in audits["01"].get("confirmed_poison", []):
            if r.get("category") == "blank_whiteout_solid_white":
                _mark_del(int(r["row_idx"]), "solid_white_png")

    # 2e. Dummy header-only system splits
    if audits["19"]:
        for r in audits["19"].get("confirmed_poison_rows", []):
            rc = r.get("reason_codes", [])
            if "dummy_header_only_system_missing_sys_split" in rc:
                _mark_del(int(r["row_idx"]), "dummy_header_only_split")
            if "unbarred_render_overflow_single_sys" in rc:
                _mark_del(int(r["row_idx"]), "unbarred_render_overflow")
    if audits["03"]:
        for r in audits["03"].get("poison_rows", []):
            if "header_only_empty_system" in r.get("violations", []):
                _mark_del(int(r["row_idx"]), "dummy_header_only_split")

    # 2f. 84 broken TAB/perc
    if audits["18"]:
        for r in audits["18"].get("confirmed_poison_rows", []):
            if any(str(rsn).startswith("broken_clef_") for rsn in r.get("reasons", [])):
                _mark_del(int(r["row_idx"]), "broken_tab_perc")

    # 2g. audit_04 URLs (86), <sym> (6), \ufffd (4)
    if audits["04"]:
        for r in audits["04"].get("confirmed_hard_poison_rows", []):
            idx = int(r["row_index"])
            rsns = r.get("reasons", {})
            if "url_in_text" in rsns:
                _mark_del(idx, "url_in_text")
            if "xml_html_tags_in_text_span" in rsns:
                tags_found = [str(x).lower() for x in rsns["xml_html_tags_in_text_span"]]
                if any("sym" in t for t in tags_found):
                    _mark_del(idx, "sym_tag_in_text")
            if "replacement_or_warning_char" in rsns:
                if "\ufffd" in rsns["replacement_or_warning_char"]:
                    _mark_del(idx, "utf8_replacement_char")
    if audits["20"]:
        for r in audits["20"].get("confirmed_poison_rows", []):
            if "utf8_replacement_char_u_fffd_rows" in r.get("reasons", []) or "utf8_replacement_char" in r.get("reasons", []):
                _mark_del(int(r["row_idx"]), "utf8_replacement_char")

    # 2h. 8 MIDI tempo automation rows (audit_14 tempo >= 10)
    if audits["14"]:
        for r in audits["14"].get("confirmed_poison_rows", []):
            if r.get("category") == "directive_spam_non_harm_gt50":
                rsn_str = str(r.get("reason") or "")
                m_t = re.search(r"tempo=(\d+)", rsn_str)
                if m_t and int(m_t.group(1)) >= 10:
                    _mark_del(int(r["row_index"]), "midi_tempo_automation")

    # 2i. 25 impossible-octave/font-test rows (audit_08)
    if audits["08"]:
        for r in audits["08"].get("poison_rows", []):
            _mark_del(int(r["row_index"]), "audit08_impossible_octave_or_font_test")

    # 2j. audit_05 non-MTC poison (50831 pseudo-loop, 907 unsliced 2-page GT, etc.)
    _mark_del(50831, "pseudo_hallucination_loop")
    _mark_del(907, "unsliced_2page_gt")
    if audits["05"]:
        for r in audits["05"].get("confirmed_poison_rows", []):
            _mark_del(int(r["idx"]), f"audit05_{r.get('poison_type', 'poison')}")

    # 2k. 6 audit_02 empty/misaligned rows
    if audits["02"]:
        for r in audits["02"].get("confirmed_poison", []):
            _mark_del(int(r["row_index"]), "audit02_empty_or_misaligned")

    # 2l. Out-of-range octaves + mixed corrupt bar-rest in audit_03
    if audits["03"]:
        for r in audits["03"].get("poison_rows", []):
            idx = int(r["row_idx"])
            vs = set(r.get("violations", []))
            if "fsa_invalid_octave_or_unhandled_token" in vs and not any("tup" in v for v in vs):
                _mark_del(idx, "audit03_out_of_range_octave")
            if idx not in cvc_03_indices and (
                "fsa_duplicate_bar_rest" in vs
                or ("fsa_bar_duration_overshoot" in vs and _row_has_mixed_corrupt_bar_rest(rows[idx]))
            ):
                _mark_del(idx, "audit03_mixed_corrupt_bar_rest")

    # 2m. audit_10 (187), audit_12 (42), and optional audit_06
    if audits["10"]:
        for r in audits["10"].get("poison_rows", []):
            _mark_del(int(r["row_idx"]), "audit10_hard_poison")
    if audits["12"]:
        for r in audits["12"].get("confirmed_poison_rows", []):
            _mark_del(int(r["row_idx"]), "audit12_hard_poison")
    if audits["06"]:
        for r in audits["06"].get("confirmed_poison_rows", audits["06"].get("poison_rows", [])):
            idx = r.get("row_idx", r.get("row_index"))
            if idx is not None:
                _mark_del(int(idx), "audit06_hard_poison")

    # ------------------------------------------------------------------
    # 3. Safe Deterministic Repairs (dot, CVC multirest, exact-dyadic tuplets)
    # ------------------------------------------------------------------
    repair_stats = {
        "dot_repaired": 0,
        "cvc_multirest_repaired": 0,
        "tuplet_repaired": 0,
        "tuplet_deleted": 0,
        "gold_dup_clusters": 0,
        "gold_dup_losers_dropped": 0,
        "audit13_same_gt_dupes_dropped": 0,
        "pseudo_dup_losers_dropped": 0,
        "runaway_clusters_capped": 0,
        "runaway_rows_dropped": 0,
    }

    # 3a. 82 bad step token "dot" rows
    dot_candidates: Set[int] = set()
    if audits["03"]:
        for r in audits["03"].get("poison_rows", []):
            if "fsa_bad_step_token" in r.get("violations", []):
                dot_candidates.add(int(r["row_idx"]))
    for idx in sorted(dot_candidates):
        if idx in hard_delete or idx in recycle_nc:
            continue
        sys_texts = [Path(bp).read_text(encoding="utf-8").strip() for bp in rows[idx]["bekerns"]]
        fixed = repair_dot_before_step(sys_texts)
        if fixed is not None:
            new_beks, n_tok, bsha = _write_repaired_bekerns(idx, "dot_fix", fixed, repaired_dir)
            rows[idx]["bekerns"] = new_beks
            rows[idx]["n_tokens"] = n_tok
            rows[idx]["bekern_sha256"] = bsha
            repair_stats["dot_repaired"] += 1

    # 3b. Clean CVC.Dolores rows (NOT in audit_03) -> collapse consecutive bar-rest into <multirest>
    for idx, r in enumerate(rows):
        if idx in hard_delete or idx in recycle_nc or idx in cvc_03_indices:
            continue
        if not _is_cvc_row(r) or not r.get("bekerns"):
            continue
        sys_texts = [Path(bp).read_text(encoding="utf-8").strip() for bp in r["bekerns"]]
        fixed = repair_cvc_multirest(sys_texts)
        if fixed is not None:
            new_beks, n_tok, bsha = _write_repaired_bekerns(idx, "cvc_multirest", fixed, repaired_dir)
            rows[idx]["bekerns"] = new_beks
            rows[idx]["n_tokens"] = n_tok
            rows[idx]["bekern_sha256"] = bsha
            repair_stats["cvc_multirest_repaired"] += 1

    # 3c. Tuplet-flagged rows (repair exact-dyadic unclosed tup-open-* or hard-delete unrepairable)
    tup_candidates: Set[int] = set()
    if audits["03"]:
        for r in audits["03"].get("poison_rows", []):
            if any("tup" in v for v in r.get("violations", [])):
                tup_candidates.add(int(r["row_idx"]))
    if audits["07"]:
        for r in audits["07"].get("poison_rows", []):
            if "broken_tuplet_block" in r.get("reasons", []):
                tup_candidates.add(int(r["row_index"]))
    if audits["18"]:
        for r in audits["18"].get("confirmed_poison_rows", []):
            if any("tuplet" in rsn for rsn in r.get("reasons", [])):
                tup_candidates.add(int(r["row_idx"]))

    for idx in sorted(tup_candidates):
        if idx in hard_delete or idx in recycle_nc:
            continue
        sys_texts = [Path(bp).read_text(encoding="utf-8").strip() for bp in rows[idx]["bekerns"]]
        fixed = repair_unclosed_dyadic_tuplets(sys_texts)
        if fixed is not None:
            new_beks, n_tok, bsha = _write_repaired_bekerns(idx, "tup_fix", fixed, repaired_dir)
            rows[idx]["bekerns"] = new_beks
            rows[idx]["n_tokens"] = n_tok
            rows[idx]["bekern_sha256"] = bsha
            repair_stats["tuplet_repaired"] += 1
        else:
            _mark_del(idx, "bad_or_truncated_tuplet")
            repair_stats["tuplet_deleted"] += 1

    # 3d. Deduplicate audit_13 non-MTC real_hw_gold duplicate-scan clusters + exact same-GT dupes
    if audits["13"]:
        adj: Dict[int, Set[int]] = defaultdict(set)
        rhg_nodes: Set[int] = set()
        pseudo_adj: Dict[int, Set[int]] = defaultdict(set)
        pseudo_nodes: Set[int] = set()
        same_gt_dupes: Set[int] = set()

        for r in audits["13"].get("confirmed_poison_rows", []):
            cat = r.get("category")
            if cat == "runaway_memorization_work_id_gt20":
                continue
            idx = int(r["row_idx"])
            dom = str(r.get("domain") or "").lower()
            if cat in ("duplicate_img_sha256_same_gt", "duplicate_dhash64_same_gt"):
                if not _is_meertens_row(rows[idx]):
                    same_gt_dupes.add(idx)
                continue
            if cat in ("conflicting_gt_exact_img_sha256", "conflicting_gt_exact_dhash64", "conflicting_gt_near_dhash64"):
                peers = [int(p) for p in (r.get("peer_row_indices") or [])]
                if dom == "real_hw_gold" and not _is_meertens_row(rows[idx]):
                    rhg_nodes.add(idx)
                    for p in peers:
                        if not _is_meertens_row(rows[p]):
                            rhg_nodes.add(p)
                            adj[idx].add(p)
                            adj[p].add(idx)
                elif dom == "real_hw_pseudo":
                    pseudo_nodes.add(idx)
                    for p in peers:
                        pseudo_nodes.add(p)
                        pseudo_adj[idx].add(p)
                        pseudo_adj[p].add(idx)

        # Connected components over non-MTC real_hw_gold conflicting clusters
        visited: Set[int] = set()
        for start in sorted(rhg_nodes):
            if start in visited:
                continue
            comp: Set[int] = set()
            stack = [start]
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                comp.add(cur)
                stack.extend(adj[cur] - visited)
            surviving = [i for i in comp if i not in hard_delete and i not in recycle_nc]
            if len(surviving) > 1:
                repair_stats["gold_dup_clusters"] += 1
                winner = max(surviving, key=lambda i: _rank_gold_candidate(i, rows[i]))
                for loser in surviving:
                    if loser != winner:
                        _mark_del(loser, "real_hw_gold_dup_scan_loser")
                        repair_stats["gold_dup_losers_dropped"] += 1

        # Exact same-GT dupes (non-MTC)
        for idx in sorted(same_gt_dupes):
            if idx not in hard_delete and idx not in recycle_nc:
                _mark_del(idx, "audit13_same_gt_dup")
                repair_stats["audit13_same_gt_dupes_dropped"] += 1

        # Conflicting real_hw_pseudo clusters: keep 1 winner
        p_visited: Set[int] = set()
        for start in sorted(pseudo_nodes):
            if start in p_visited:
                continue
            comp_p: Set[int] = set()
            stack = [start]
            while stack:
                cur = stack.pop()
                if cur in p_visited:
                    continue
                p_visited.add(cur)
                comp_p.add(cur)
                stack.extend(pseudo_adj[cur] - p_visited)
            surviving = [i for i in comp_p if i not in hard_delete and i not in recycle_nc]
            if len(surviving) > 1:
                winner = max(surviving, key=lambda i: _rank_gold_candidate(i, rows[i]))
                for loser in surviving:
                    if loser != winner:
                        _mark_del(loser, "real_hw_pseudo_dup_scan_loser")
                        repair_stats["pseudo_dup_losers_dropped"] += 1

        # 3e. Cap 224 runaway xml_* memorization clusters at <= 8 maximally diverse rows per work_id
        for cl in audits["13"].get("runaway_work_id_clusters", []):
            c_indices = [int(i) for i in cl.get("row_indices", []) if i not in hard_delete and i not in recycle_nc]
            if len(c_indices) <= 8:
                continue
            keep_set = _select_diverse_cluster_winners(c_indices, rows, cap=8)
            repair_stats["runaway_clusters_capped"] += 1
            for idx in c_indices:
                if idx not in keep_set:
                    _mark_del(idx, "runaway_xml_memorization_cap8")
                    repair_stats["runaway_rows_dropped"] += 1

    # ------------------------------------------------------------------
    # 4. Apply Recycle-to-Neg-Control + Assemble Output Manifest
    # ------------------------------------------------------------------
    recycled_count = 0
    out_rows: List[Dict[str, Any]] = []
    for idx, rec in enumerate(rows):
        if idx in hard_delete:
            continue
        if idx in recycle_nc:
            new_rec = dict(rec)
            new_rec["bekerns"] = []
            new_rec["domain"] = "neg_control"
            new_rec["n_tokens"] = 0
            new_rec["n_systems"] = 0
            if "bucket" in new_rec:
                new_rec["bucket"] = "neg_control"
            new_rec["layer_mask"] = 15
            for stale_k in ("trust_mask", "trusted_measures", "bekern_sha256", "mask_expressive_ce"):
                new_rec.pop(stale_k, None)
            out_rows.append(new_rec)
            recycled_count += 1
        else:
            out_rows.append(rec)

    # ------------------------------------------------------------------
    # 5. Optional: append verified Meertens MTC rescued rows
    # ------------------------------------------------------------------
    meertens_appended = 0
    if meertens_rescued_jsonl is not None and meertens_rescued_jsonl.is_file():
        with meertens_rescued_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                img_p = Path(str(rec.get("image") or ""))
                beks = [Path(str(b)) for b in rec.get("bekerns", [])]
                if img_p.is_file() and beks and all(b.is_file() for b in beks):
                    out_rows.append(rec)
                    meertens_appended += 1

    # ------------------------------------------------------------------
    # 6. Atomic write + strict load/leakage verification
    # ------------------------------------------------------------------
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_manifest.with_name(out_manifest.name + ".tmp")
    with tmp_out.open("w", encoding="utf-8") as fh:
        for rec in out_rows:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp_out, out_manifest)

    loaded_rows = tv2.load_fullpage_manifest_rows(
        out_manifest,
        require_bekern_full_gt=True,
        fail_fast=True,
    )

    real_hw_gold_after = sum(1 for r in out_rows if str(r.get("domain") or "").lower() == "real_hw_gold")
    reason_counts: Dict[str, int] = defaultdict(int)
    for idx in hard_delete:
        for rsn in delete_reasons[idx]:
            reason_counts[rsn] += 1

    summary = {
        "manifest_in": str(manifest_path),
        "manifest_out": str(out_manifest),
        "total_before": total_before,
        "total_after": len(out_rows),
        "loaded_verified_rows": len(loaded_rows),
        "recycled_to_neg_control": recycled_count,
        "deleted_total": len(hard_delete),
        "meertens_rescued_appended": meertens_appended,
        "real_hw_gold_before": real_hw_gold_before,
        "real_hw_gold_after": real_hw_gold_after,
        "repairs": repair_stats,
        "delete_reason_counts_nonexclusive": dict(sorted(reason_counts.items())),
    }
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Apply poison rescue, neg_control recycling, and hard-scrub to full-page manifest.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    parser.add_argument("--audit-06", type=Path, default=DEFAULT_AUDIT_06)
    parser.add_argument("--repaired-dir", type=Path, default=DEFAULT_REPAIRED_DIR)
    parser.add_argument("--out-manifest", type=Path, default=DEFAULT_OUT_MANIFEST)
    parser.add_argument("--meertens-rescued-jsonl", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = run_pipeline(
        manifest_path=args.manifest,
        audit_dir=args.audit_dir,
        audit_06_path=args.audit_06,
        repaired_dir=args.repaired_dir,
        out_manifest=args.out_manifest,
        meertens_rescued_jsonl=args.meertens_rescued_jsonl,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

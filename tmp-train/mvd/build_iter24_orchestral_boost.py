#!/usr/bin/env python3
"""Build `D:\\tmp\\iter24_orchestral_boost\\manifest.jsonl` (~850 verified pages, 0 GPU, 0 bytes on C:):

  - Part A (~600 Printed Orchestral / Conductor / Band pages, 6-24 staves):
      Commercial-clean `.mxl`/`.musicxml` from `MegaCorpus-Digital` (`zenodo_hauptstimme`,
      `pdmx_curated`, `bach_chorales_fb`, `music21_corpus`), prioritizing 8-20 staves,
      transposed wind/brass, `<rehearsal>` marks, tacet rests, and percussion.
      Rendered via MuseScore 4 (`--musescore-dpi 300`, open SIL OFL fonts) +
      `photo-degrade.exe --cpu` (~65% photo), filtered to <= 3,800 tokens/page.
  - Part B (~250 Handwritten Multi-Staff Orchestral 6-8 staves + 2-Piano 4-Staff
      `G2,F4,G2,F4` + 3-Staff Piano `G2,F4,F4` pages):
      Rendered via `hw-score-sim@0.10.19` (`HWSIM_STRICT_OPEN_FONTS=1`) +
      `photo-degrade.exe --cpu` (~65% photo, era-balanced 57% 20c_21c / 25% 19c / 18% <=18c).
  - Dual Strict Verification:
      1. `train_uni_v2.validate_bekern_full_gt_rows` (0 offending rows)
      2. `audit_hw_variance.py --read-image-dims --strict --require-v3-schema --require-bekern-full` (EXIT 0)
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ["HWSIM_STRICT_OPEN_FONTS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import audit_hw_variance as ahv  # type: ignore
import build_hwsim_v01019_5k as b5k  # type: ignore

DEFAULT_DIGITAL_MANIFEST = pathlib.Path(r"D:\tmp\mega_corpus_200gb\digital_sources\manifest.jsonl")
DEFAULT_OUT_DIR = pathlib.Path(r"D:\tmp\iter24_orchestral_boost")
V03_BLOCKLIST = pathlib.Path(r"D:\tmp\northstar-eval-pack-v0.3\v03_eval_blocklist.json")

QUARANTINE_SUBS = (
    "gallica", "bnf.fr", "debussy", "cvc-muscima", "corpus10x-nc",
    "openewld", "doremi", "cc-by-nc", "cc-by-3.0", "mozart-k458",
    "lc6245973", "lc6198815", "lc6990723",
)

LIC_MAP = {
    "cc0-1.0": "CC0-1.0",
    "cc0 1.0": "CC0-1.0",
    "public domain": "PDM-1.0",
    "pdm-1.0": "PDM-1.0",
    "pdm 1.0": "PDM-1.0",
    "cc-by-4.0": "CC-BY-4.0",
    "cc-by 4.0": "CC-BY-4.0",
    "mit": "MIT",
    "apache-2.0": "Apache-2.0",
}


def _read_xml_head(p: pathlib.Path, fmt: str, max_bytes: int = 120_000) -> str:
    try:
        if fmt == "mxl":
            with zipfile.ZipFile(p, "r") as zf:
                xn = [n for n in zf.namelist() if n.endswith((".xml", ".musicxml")) and not n.startswith("META-INF/")]
                if not xn:
                    return ""
                with zf.open(xn[0], "r") as zf_in:
                    return zf_in.read(max_bytes).decode("utf-8", errors="ignore")
        with p.open("rb") as f:
            return f.read(max_bytes).decode("utf-8", errors="ignore")
    except Exception:
        return ""


def _load_v03_blocklist() -> Set[str]:
    out: Set[str] = set()
    if V03_BLOCKLIST.is_file():
        d = json.loads(V03_BLOCKLIST.read_text(encoding="utf-8"))
        for k in ("work_ids", "normalized_titles", "source_sha256s"):
            for x in d.get(k) or []:
                if len(str(x)) >= 6:
                    out.add(str(x).strip().lower())
    return out


def _detect_special_hw_layout(xml_head: str, n_staves: int) -> Optional[str]:
    """Identify 2-piano 4-staff (G2,F4,G2,F4) or 3-staff piano/organ (G2,F4,F4)."""
    if n_staves == 4:
        # 2 parts each with <staves>2</staves>, or 4-staff piano/keyboard with 2 G2 + 2 F4 clefs
        n_st2 = xml_head.count("<staves>2</staves>")
        n_g2 = len(re.findall(r"<sign>G</sign>\s*<line>2</line>", xml_head))
        n_f4 = len(re.findall(r"<sign>F</sign>\s*<line>4</line>", xml_head))
        if n_st2 >= 2 and n_g2 >= 2 and n_f4 >= 2:
            return "two_piano_4st"
    elif n_staves == 3:
        n_g2 = len(re.findall(r"<sign>G</sign>\s*<line>2</line>", xml_head))
        n_f4 = len(re.findall(r"<sign>F</sign>\s*<line>4</line>", xml_head))
        if (n_g2 >= 1 and n_f4 >= 2) or (xml_head.count("<staves>3</staves>") >= 1) or ("organ" in xml_head[:4000].lower() and n_f4 >= 1):
            return "piano_organ_3st"
    return None


def _sample_era_preset(rng: random.Random) -> Tuple[str, Optional[str]]:
    u = rng.random()
    if u < 0.57:
        return "20c_21c", rng.choice(b5k.MODERN_PRESETS)
    if u < 0.82:
        return "19c", None
    return "<=18c", None


_STRUCT_HEADER_STOP_TOKENS = frozenset({
    "<group>", "<part>", "<staff-def>", "<transpose>", "<sys>", "<staff>",
})


def _is_barline_tok(tok: str) -> bool:
    return tok == "=" or tok == "bar" or (tok.startswith("bar-") and tok != "bar-rest")


def count_header_staves(bekern_text: str) -> int:
    """Count declared staves in a ``bekern-full`` (or legacy) system header."""
    toks = bekern_text.split()
    if not toks:
        return 0
    start = 1 if toks[0].startswith("<schema:") else 0
    hdr_staff_defs = 0
    hdr_clefs = 0
    in_text = False
    for t in toks[start:]:
        if in_text:
            if t == "</text_span>":
                in_text = False
            continue
        if t in ("<part_name>", "<tempo>", "<dir>", "<reh>", "<harm>", "<fb>", "<lyric>", "<sys_lyr>"):
            in_text = True
            continue
        if _is_barline_tok(t) or t.startswith("voice-") or t == "<sys>":
            break
        if t == "<staff-def>":
            hdr_staff_defs += 1
        elif t.startswith("clef-"):
            hdr_clefs += 1
    return hdr_staff_defs if hdr_staff_defs > 0 else hdr_clefs


def measure_system_bar_stats(bekerns: List[str]) -> Tuple[int, int, float]:
    """Return ``(n_systems, total_bars, median_bars_per_sys)`` for a page's system beKerns."""
    per_sys_bars: List[int] = []
    for txt in bekerns:
        toks = txt.split()
        if not toks:
            continue
        # Split into sub-systems if <sys> is embedded inside a single string.
        sub_systems: List[List[str]] = [[]]
        for t in toks:
            if t == "<sys>":
                sub_systems.append([])
            else:
                sub_systems[-1].append(t)
        for sub in sub_systems:
            if not sub:
                continue
            n_bars = 0
            in_text = False
            has_body_content = False
            for t in sub:
                if in_text:
                    if t == "</text_span>":
                        in_text = False
                    continue
                if t in ("<part_name>", "<tempo>", "<dir>", "<reh>", "<harm>", "<fb>", "<lyric>", "<sys_lyr>"):
                    in_text = True
                    continue
                if _is_barline_tok(t):
                    n_bars += 1
                elif t.startswith("voice-") or t in ("rest", "bar-rest", "mrest", "<multirest>") or t in ("C", "D", "E", "F", "G", "A", "B"):
                    has_body_content = True
            if n_bars == 0 and has_body_content:
                n_bars = 1
            per_sys_bars.append(n_bars)
    if not per_sys_bars:
        return 0, 0, 0.0
    s_bars = sorted(per_sys_bars)
    mid = len(s_bars) // 2
    median = float(s_bars[mid]) if (len(s_bars) % 2 == 1) else 0.5 * (s_bars[mid - 1] + s_bars[mid])
    return len(per_sys_bars), int(sum(per_sys_bars)), float(median)


def passes_orchestral_page_filters(
    bekerns: List[str],
    *,
    min_staves: int = 8,
    min_bars_per_sys: int = 3,
    min_total_bars: int = 4,
) -> Tuple[bool, str]:
    """Enforce Learn24-03 orchestral page quality gates.

    - ``n_staves >= min_staves`` (default 8; eliminates <8-staff leakage into orchestral_8plus).
    - ``median_bars_per_sys >= min_bars_per_sys`` OR ``total_bars >= min_total_bars``
      (eliminates degenerate 1-bar single-system pages that induce early-EOS on cond-8plus).
    """
    if not bekerns:
        return False, "empty_bekerns"
    n_st = count_header_staves(bekerns[0])
    if n_st < int(min_staves):
        return False, f"staves_lt_{min_staves}"
    _n_sys, total_bars, med_bars = measure_system_bar_stats(bekerns)
    if med_bars < float(min_bars_per_sys) and total_bars < int(min_total_bars):
        return False, f"bars_too_few(med={med_bars:.1f},tot={total_bars})"
    return True, "ok"


def xml_has_visible_part_names(xml_text: str) -> bool:
    """Return True iff MusicXML ``<part-list>`` declares at least one visibly rendered
    ``<part-name>`` or ``<part-abbreviation>`` (non-empty and not ``print-object="no"``).
    """
    if not xml_text:
        return False
    m_pl = re.search(r"<part-list\b[^>]*>(.*?)</part-list>", xml_text, flags=re.DOTALL | re.IGNORECASE)
    region = m_pl.group(1) if m_pl else xml_text[:60_000]
    for m in re.finditer(
        r"<(part-name|part-abbreviation)\b([^>]*)>(.*?)</\1>",
        region,
        flags=re.DOTALL | re.IGNORECASE,
    ):
        attrs = m.group(2) or ""
        body = re.sub(r"<[^>]+>", "", m.group(3) or "").strip()
        if not body:
            continue
        if re.search(r'print-object\s*=\s*["\']no["\']', attrs, flags=re.IGNORECASE):
            continue
        return True
    return False


def _is_int_tok(tok: str) -> bool:
    if not tok:
        return False
    s = tok[1:] if tok[0] in ("+", "-") else tok
    return s.isdigit()


def strip_unrendered_part_metadata(bekern_text: str, *, has_visible_part_names: bool) -> str:
    """Strip ``<part_name> ... </text_span>`` and ``<transpose> dia chr`` tokens when
    instrument labels are NOT visibly rendered on the page (prevents hallucinating
    instrument names / octave transpositions onto unlabeled scores like chorales).
    """
    if has_visible_part_names or not bekern_text:
        return bekern_text
    toks = bekern_text.split()
    out: List[str] = []
    i = 0
    n = len(toks)
    while i < n:
        t = toks[i]
        if t == "<part_name>":
            i += 1
            while i < n:
                pt = toks[i]
                if pt == "</text_span>":
                    i += 1
                    break
                if pt in _STRUCT_HEADER_STOP_TOKENS or pt.startswith("clef-") or _is_barline_tok(pt):
                    break
                i += 1
            continue
        if t == "<transpose>":
            i += 1
            if i + 1 < n and _is_int_tok(toks[i]) and _is_int_tok(toks[i + 1]):
                i += 2
            continue
        out.append(t)
        i += 1
    return " ".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build iter24 orchestral (6-24 st) + 2-piano/3-staff HW boost.")
    ap.add_argument("--digital-manifest", type=pathlib.Path, default=DEFAULT_DIGITAL_MANIFEST)
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--target-printed", type=int, default=600)
    ap.add_argument("--target-hw", type=int, default=250)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    bl = _load_v03_blocklist()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Scan MegaCorpus-Digital for Part A (8-24 staves, strict >=8) & Part B (6-8 st orch + 2-piano 4st + 3-st piano)
    part_a_buckets: Dict[str, List[Dict[str, Any]]] = {"8_12": [], "13_15": [], "16_24": []}
    part_b_buckets: Dict[str, List[Dict[str, Any]]] = {"orch_6_8": [], "two_piano_4st": [], "piano_organ_3st": []}
    part_a_quotas = {"8_12": 220, "13_15": 150, "16_24": 180}
    part_b_quotas = {"orch_6_8": 160, "two_piano_4st": 160, "piano_organ_3st": 160}

    all_rows = [json.loads(l) for l in args.digital_manifest.open(encoding="utf-8") if l.strip()]
    # Prioritize zenodo_hauptstimme (OpenScore Orchestra) first, then shuffled rest
    haupt = [r for r in all_rows if r.get("source") == "zenodo_hauptstimme"]
    rest = [r for r in all_rows if r.get("source") != "zenodo_hauptstimme"]
    rng.shuffle(haupt)
    rng.shuffle(rest)
    ordered = haupt + rest

    seen_wids: Set[str] = set()
    for r in ordered:
        done_a = all(len(part_a_buckets[k]) >= part_a_quotas[k] for k in part_a_quotas)
        done_b = all(len(part_b_buckets[k]) >= part_b_quotas[k] for k in part_b_quotas)
        if done_a and done_b:
            break
        if r.get("commercial_use_allowed") is False:
            continue
        fmt = str(r.get("format") or "").lower()
        if fmt not in ("mxl", "musicxml", "xml"):
            continue
        lic = LIC_MAP.get(str(r.get("license_spdx") or r.get("license") or "").strip().lower())
        if not lic:
            continue
        wid = str(r.get("work_id") or "")
        if not wid or wid in seen_wids:
            continue
        low = f"{wid} {r.get('title','')} {r.get('path','')} {r.get('source','')}".lower()
        if any(q in low for q in QUARANTINE_SUBS) or any(b in low for b in bl):
            continue
        p = pathlib.Path(str(r.get("path") or ""))
        if not p.is_file():
            continue
        ns = int(r.get("n_staves_est") or 0)
        if ns < 3 or ns > 24:
            continue

        r_copy = dict(r)
        r_copy["license"] = lic

        # Part B 6-7 staff HW orchestral (never enters Part A printed orchestral >=8)
        if 6 <= ns <= 7:
            if len(part_b_buckets["orch_6_8"]) < part_b_quotas["orch_6_8"]:
                part_b_buckets["orch_6_8"].append(r_copy)
                seen_wids.add(wid)
            continue
        # Part A buckets (strictly 8-24 staves, incl. 16-24)
        if 8 <= ns <= 12 and len(part_a_buckets["8_12"]) < part_a_quotas["8_12"]:
            part_a_buckets["8_12"].append(r_copy)
            seen_wids.add(wid)
            if ns == 8 and len(part_b_buckets["orch_6_8"]) < part_b_quotas["orch_6_8"]:
                part_b_buckets["orch_6_8"].append(r_copy)
            continue
        if 13 <= ns <= 15 and len(part_a_buckets["13_15"]) < part_a_quotas["13_15"]:
            part_a_buckets["13_15"].append(r_copy)
            seen_wids.add(wid)
            continue
        if 16 <= ns <= 24 and len(part_a_buckets["16_24"]) < part_a_quotas["16_24"]:
            part_a_buckets["16_24"].append(r_copy)
            seen_wids.add(wid)
            continue

        # Part B special HW layouts (2-piano 4-staff & 3-staff piano/organ)
        if ns in (3, 4) and not done_b:
            if (ns == 4 and len(part_b_buckets["two_piano_4st"]) < part_b_quotas["two_piano_4st"]) or (
                ns == 3 and len(part_b_buckets["piano_organ_3st"]) < part_b_quotas["piano_organ_3st"]
            ):
                head = _read_xml_head(p, fmt)
                lay = _detect_special_hw_layout(head, ns)
                if lay and len(part_b_buckets[lay]) < part_b_quotas[lay]:
                    part_b_buckets[lay].append(r_copy)
                    seen_wids.add(wid)

    print(
        "[SCAN] Part A (printed orch): " + str({k: len(v) for k, v in part_a_buckets.items()})
        + " | Part B (HW orch/2p/3st): " + str({k: len(v) for k, v in part_b_buckets.items()}),
        flush=True,
    )

    # Step 2: Run Part B FIRST (fast CPU ProcessPoolExecutor ~4 min for 250 HW pages!)
    part_b_dir = args.out_dir / "part_b_hw"
    part_b_dir.mkdir(parents=True, exist_ok=True)
    part_b_manifest = part_b_dir / "manifest.jsonl"
    b_jobs: List[Dict[str, Any]] = []
    # Mix: 90 orch_6_8 + 80 two_piano_4st + 80 piano_organ_3st (oversampled 1.8x)
    b_mix = (
        [("orch_6_8", x) for x in part_b_buckets["orch_6_8"]]
        + [("two_piano_4st", x) for x in part_b_buckets["two_piano_4st"]]
        + [("piano_organ_3st", x) for x in part_b_buckets["piano_organ_3st"]]
    )
    rng.shuffle(b_mix)
    for j_i, (b_tag, rec) in enumerate(b_mix):
        era, preset = _sample_era_preset(rng)
        b_jobs.append({
            "stem": f"i24o_hw_{j_i:05d}",
            "score_path": str(rec["path"]),
            "pool_tag": f"i24orch_{b_tag}",
            "era": era,
            "preset": preset,
            "out_dir": str(part_b_dir),
            "seed": args.seed + j_i * 7919 + 31,
            "do_photo": rng.random() < 0.65,
            "_lic": rec["license"],
            "_b_tag": b_tag,
        })

    print(f"[PART-B] Generating {args.target_hw} HW pages (orch 6-8st + 2-piano 4st + 3-st piano, queued={len(b_jobs)})...", flush=True)
    part_b_rows: List[Dict[str, Any]] = []
    b_errs: collections.Counter = collections.Counter()
    b_by_tag: collections.Counter = collections.Counter()
    b_tag_caps = {"orch_6_8": 90, "two_piano_4st": 85, "piano_organ_3st": 85}

    ex = ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=b5k._init_worker,
        initargs=(str(b5k.ASER_BIN), str(b5k.PHOTO_BIN), 0.65, 0.38),
    )
    try:
        futs = {ex.submit(b5k._render_one, j): j for j in b_jobs}
        for fut in as_completed(futs):
            j = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                b_errs[f"exc:{type(exc).__name__}"] += 1
                continue
            if not res.get("ok"):
                b_errs[str(res.get("error", "err")).split(":")[0]] += 1
                continue
            row = res["row"]
            bks = row.get("bekerns") or []
            txts = [pathlib.Path(bp).read_text(encoding="utf-8") for bp in bks]
            if not txts or ahv.validate_strict_bekern_full_system(txts[0], txts):
                b_errs["strict_bekern_fail"] += 1
                continue
            if len(" <sys> ".join(txts).split()) > 3800:
                b_errs["tok_gt_3800"] += 1
                continue
            bt = j["_b_tag"]
            if b_by_tag[bt] >= b_tag_caps[bt]:
                continue
            row["license"] = j["_lic"]
            row["source_id"] = f"iter24_orch_hw_{bt}"
            row["orch_bucket"] = bt
            part_b_rows.append(row)
            b_by_tag[bt] += 1
            if len(part_b_rows) % 50 == 0 or len(part_b_rows) >= args.target_hw:
                print(f"  [PART-B] {len(part_b_rows)}/{args.target_hw} | buckets={dict(b_by_tag)} errs={dict(b_errs.most_common(4))}", flush=True)
            if len(part_b_rows) >= args.target_hw:
                break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    part_b_manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in part_b_rows) + "\n", encoding="utf-8")
    print(f"[PART-B-DONE] {len(part_b_rows)} HW rows in {time.time()-t0:.1f}s | {dict(b_by_tag)}", flush=True)

    # Step 3: Stage & Render Part A (~600 Printed Orchestral 6-24 staff pages via MuseScore 4)
    part_a_dir = args.out_dir / "part_a_printed"
    stage_dir = part_a_dir / "_staged_scores"
    stage_dir.mkdir(parents=True, exist_ok=True)
    staged_meta: List[Dict[str, Any]] = []
    idx_a = 0
    for b_name, items in part_a_buckets.items():
        for rec in items:
            src_p = pathlib.Path(rec["path"])
            ext = src_p.suffix.lower() or ".mxl"
            dst_p = stage_dir / f"orch_{b_name}_{idx_a:04d}{ext}"
            if not dst_p.exists():
                try:
                    os.link(src_p, dst_p)
                except OSError:
                    shutil.copy2(src_p, dst_p)
            staged_meta.append({
                "path": str(dst_p).replace("\\", "/"),
                "work_id": rec["work_id"],
                "title": rec.get("title", ""),
                "composer": rec.get("composer", ""),
                "era": rec.get("era", "19c"),
                "license": rec["license"],
                "source": f"i24_orch_{b_name}_{rec.get('source', 'pdmx')}",
                "n_staves_est": rec.get("n_staves_est", 8),
                "has_visible_part_names": xml_has_visible_part_names(
                    _read_xml_head(src_p, str(rec.get("format") or "").lower())
                ),
            })
            idx_a += 1
    (stage_dir / "manifest.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in staged_meta) + "\n", encoding="utf-8"
    )

    print(f"[PART-A] Rendering {args.target_printed} printed orchestral pages ({len(staged_meta)} staged scores, MuseScore 4 + photo-degrade --cpu)...", flush=True)
    subprocess.run(
        [
            sys.executable, "-u", str(MVD_DIR / "build_full_rerender_v1.py"),
            "--input-dir", str(stage_dir),
            "--out-dir", str(part_a_dir),
            "--target-printed", str(args.target_printed),
            "--target-neg-control", "0",
            "--musescore-weight", "1.0",
            "--verovio-weight", "0.0",
            "--osmd-weight", "0.0",
            "--photo-rate", "0.65",
            "--landscape-rate", "0.35",
            "--max-pages-per-score", "2",
            "--seed", str(args.seed + 7),
        ],
        check=False,
    )

    # Step 4: Merge Part A + Part B, enforce <=3,800 tokens/page + train_uni_v2.validate_bekern_full_gt_rows
    import train_uni_v2 as tuv  # type: ignore

    part_a_manifest = part_a_dir / "manifest.jsonl"
    part_a_rows = [json.loads(l) for l in part_a_manifest.open(encoding="utf-8") if l.strip()] if part_a_manifest.is_file() else []
    vis_name_by_wid: Dict[str, bool] = {
        str(m.get("work_id") or ""): bool(m.get("has_visible_part_names", True))
        for m in staged_meta
    }
    merged_raw = part_a_rows + part_b_rows
    kept: List[Dict[str, Any]] = []
    reh_count = 0
    staff_buckets: collections.Counter = collections.Counter()
    filter_drops: collections.Counter = collections.Counter()

    for r in merged_raw:
        bks = r.get("bekerns") or []
        if not bks:
            continue
        try:
            txts = [pathlib.Path(bp).read_text(encoding="utf-8") for bp in bks]
            # Strip <part_name>/<transpose> when instrument labels are not visibly rendered
            wid_r = str(r.get("work_id") or "")
            is_part_a = not bool(r.get("orch_bucket"))
            has_vis_names = vis_name_by_wid.get(wid_r, True) if is_part_a else False
            if not has_vis_names:
                cleaned_txts = [
                    strip_unrendered_part_metadata(t, has_visible_part_names=False) for t in txts
                ]
                if cleaned_txts != txts:
                    for bp, ct in zip(bks, cleaned_txts):
                        pathlib.Path(bp).write_text(ct, encoding="utf-8")
                    txts = cleaned_txts
            if len(" <sys> ".join(txts).split()) > 3800:
                filter_drops["tok_gt_3800"] += 1
                continue
            if is_part_a:
                ok_orch, reason_orch = passes_orchestral_page_filters(
                    txts, min_staves=8, min_bars_per_sys=3, min_total_bars=4
                )
                if not ok_orch:
                    filter_drops[reason_orch] += 1
                    continue
            tuv.validate_bekern_full_gt_rows([(r["image"], bks)])
        except Exception:
            filter_drops["tuv_validate_fail"] += 1
            continue
        n_st = count_header_staves(txts[0])
        if "<reh>" in " ".join(txts):
            reh_count += 1
        if r.get("orch_bucket"):
            staff_buckets[f"hw:{r['orch_bucket']}"] += 1
        else:
            bk_l = "16-24" if n_st >= 16 else ("13-15" if n_st >= 13 else ("8-12" if n_st >= 8 else f"other_{n_st}"))
            staff_buckets[f"printed:{bk_l}"] += 1
        kept.append(r)

    out_manifest = args.out_dir / "manifest.jsonl"
    out_manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")

    # Strict audit_hw_variance.py check
    aproc = subprocess.run(
        [
            sys.executable, str(MVD_DIR / "audit_hw_variance.py"),
            str(out_manifest),
            "--read-image-dims", "--strict", "--require-v3-schema", "--require-bekern-full",
            "--out", str(args.out_dir / "audit_v3.json"),
            "--md-out", str(args.out_dir / "audit_v3.md"),
        ],
        check=False,
    )
    summary = {
        "total_rows": len(kept),
        "part_a_printed_kept": sum(1 for r in kept if r["domain"] == "printed"),
        "part_b_hw_kept": sum(1 for r in kept if r["domain"] == "hw_sim"),
        "by_staff_bucket": dict(sorted(staff_buckets.items())),
        "filter_drops": dict(sorted(filter_drops.items())),
        "by_capture": dict(collections.Counter(r["capture"] for r in kept)),
        "by_license": dict(collections.Counter(r["license"] for r in kept)),
        "reh_pages": reh_count,
        "reh_rate": round(reh_count / max(1, len(kept)), 4),
        "audit_exit_code": aproc.returncode,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[SUMMARY]", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return aproc.returncode


if __name__ == "__main__":
    raise SystemExit(main())

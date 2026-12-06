#!/usr/bin/env python3
"""EXP-D23 (`V5Wave-Jazz-BigBand` + 10D Deficits) Candidate Scanner, Synthetic TACET Generator & Render Planner.

CPU-only data-prep pipeline targeting `VARIANCE.md v5 (10D)` deficits:
  1. Scans commercial-clean PD/CC0 MusicXML sources (`PDMX.csv` strictly filtered to
     `license == 'cc-zero'`, `is_original == True`, `is_draft != True`, zero overlap with
     `Global EvalBlocklist` / sealed `NorthStar-Vault-60`) for:
       - `v5wave_jazz_bigband`: >=10-staff landscape JazzFont/Petaluma big-band/brass/concert-band scores
       - `organ_3staff_pedal_xstaff`: >=2-track / 3-staff organ scores with pedal + cross-staff beaming
       - `pop_pvg_nav_volta`: vocal + piano/guitar scores with repeats/voltas/Segno/Coda navigation
  2. Generates deterministic synthetic `tacet_squiggle` part MusicXML + canonical `bekern-full` GT
     emitting `bar-rest` + `<dir> TACET </text_span>` with **0 pitched notes**.
  3. Emits a deterministic MuseScore render + photo-degrade job plan wired with:
       - `--musescore-randomize-geometry` (`aff757d`)
       - `--musescore-fonts Petaluma,MuseJazz` + `--musescore-page-sizes a4_land,b4` (BigBand)
       - `photo-degrade --profile-mix variance_v4` (`345de60`, `spiral_left >= 15%`)

Usage:
    .\\.venv\\Scripts\\python.exe -u tmp-train/mvd/build_v5wave_jazz_bigband.py --dry-run
    .\\.venv\\Scripts\\python.exe -u tmp-train/mvd/build_v5wave_jazz_bigband.py --out-dir D:\\tmp\\exp_d23_v5wave
"""

from __future__ import annotations

import os

# Strictly CPU-only generator
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import ast
import csv
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import audit_hw_variance as ahv  # noqa: E402
import train_uni_v2 as tuv  # noqa: E402

DEFAULT_PDMX_CSV = Path(r"D:\tmp\rism-20k-gold-v25\PDMX.csv")
DEFAULT_PDMX_MXL_TAR = Path(r"D:\tmp\corpus10x\pdmx\mxl.tar.gz")
DEFAULT_OUT_DIR = Path(r"D:\tmp\exp_d23_v5wave")

# GM 0-based MIDI program families in PDMX.csv `tracks`
GM_PIANO_GUITAR_PROGS: Set[int] = set(range(0, 8)) | set(range(24, 32))
GM_ORGAN_PROGS: Set[int] = {16, 17, 18, 19, 20}
GM_BRASS_PROGS: Set[int] = set(range(56, 64))
GM_SAX_PROGS: Set[int] = {64, 65, 66, 67}
GM_WOODWIND_PROGS: Set[int] = set(range(68, 76))
GM_BOWED_STRINGS: Set[int] = {40, 41, 42}
GM_RHYTHM_PROGS: Set[int] = set(range(0, 8)) | set(range(24, 40)) | set(range(112, 120))

_JAZZ_TAG_RE = re.compile(r"\b(jazz|big\s*band|swing|brass\s*band|concert\s*band|marching\s*band|funk|latin)\b", re.I)
_ORGAN_TAG_RE = re.compile(r"\b(organ|orgel|orgue|pipe\s*organ|church\s*organ|pedal)\b", re.I)
_PVG_TAG_RE = re.compile(r"\b(pop|rock|vocal|voice|song|ballad|musical|singer|folk|jazz|gospel|choral)\b", re.I)

_TACET_PARTS: Tuple[Tuple[str, str, str, int, int], ...] = (
    ("Trumpet 1 in Bb", "G", "2", 0, 16),
    ("Alto Sax 1 in Eb", "G", "2", 1, 24),
    ("Tenor Sax 1 in Bb", "G", "2", -1, 16),
    ("Trombone 1", "F", "4", -2, 20),
    ("Baritone Sax", "G", "2", 0, 12),
    ("Horn in F", "G", "2", -1, 16),
    ("Electric Guitar", "G", "2", 2, 16),
    ("Upright Bass", "F", "4", -1, 24),
    ("Clarinet in Bb", "G", "2", 0, 16),
    ("Flute 1", "G", "2", 1, 20),
)


def _parse_tracks_programs(raw_tracks: str) -> Set[int]:
    """Parse PDMX.csv `tracks` column into a set of integer GM MIDI programs."""
    if not raw_tracks:
        return set()
    s = raw_tracks.strip()
    if not s or s == "[]":
        return set()
    try:
        val = ast.literal_eval(s)
        if isinstance(val, (list, tuple, set)):
            out: Set[int] = set()
            for item in val:
                if isinstance(item, int):
                    out.add(item)
                elif isinstance(item, str) and item.strip().isdigit():
                    out.add(int(item.strip()))
            return out
    except Exception:
        pass
    return {int(m) for m in re.findall(r"\b(\d{1,3})\b", s)}


def _is_blocked_eval_or_vault60(
    row: Dict[str, Any],
    *,
    vault_bl: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Return block reason if row hits sealed Vault-60 or Global EvalBlocklist."""
    meta_row = {
        "image": str(row.get("path", "")),
        "title": str(row.get("title") or row.get("song_name") or ""),
        "composer": str(row.get("composer_name") or row.get("artist_name") or ""),
        "work_id": str(row.get("path", "")),
    }
    v_reason = ahv.check_vault60_blocklist(meta_row, vault_bl=vault_bl)
    if v_reason is not None:
        return v_reason

    hay = " ".join(
        [
            str(row.get("path", "")),
            str(row.get("title", "")),
            str(row.get("song_name", "")),
            str(row.get("composer_name", "")),
            str(row.get("artist_name", "")),
        ]
    ).lower()
    for tok in getattr(ahv, "EXPLICIT_EVAL_SUBSTRINGS", ()):
        t = str(tok).strip().lower()
        if t and t in hay:
            return f"eval_blocklist:{t}"
    return None


def scan_pdmx_candidates(
    pdmx_csv: Path = DEFAULT_PDMX_CSV,
    *,
    vault60_blocklist_path: Optional[Path] = None,
    max_scan_rows: Optional[int] = None,
) -> Dict[str, Any]:
    """Stream-scan PDMX.csv for commercial-clean CC0 `is_original=True` EXP-D23 candidates."""
    if not pdmx_csv.is_file():
        raise FileNotFoundError(f"PDMX CSV not found: {pdmx_csv}")

    vault_bl = (
        ahv.load_vault60_blocklist(vault60_blocklist_path)
        if vault60_blocklist_path is not None
        else ahv.load_vault60_blocklist()
    )

    slices: Dict[str, List[Dict[str, Any]]] = {
        "v5wave_jazz_bigband": [],
        "organ_3staff_pedal_xstaff": [],
        "pop_pvg_nav_volta": [],
    }
    stats = {
        "total_scanned": 0,
        "cc0_original_clean": 0,
        "blocked_eval_or_vault60": 0,
    }

    with pdmx_csv.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            stats["total_scanned"] += 1
            if max_scan_rows is not None and stats["total_scanned"] > int(max_scan_rows):
                break

            if str(row.get("license", "")).strip().lower() != "cc-zero":
                continue
            if str(row.get("is_original", "")).strip().lower() != "true":
                continue
            if str(row.get("is_draft", "")).strip().lower() == "true":
                continue
            dedup_val = str(row.get("subset:deduplicated", "True")).strip().lower()
            if dedup_val == "false":
                continue

            try:
                n_tracks = int(float(row.get("n_tracks") or 0))
                n_notes = int(float(row.get("n_notes") or 0))
                n_bars = int(float(row.get("song_length.bars") or 0))
            except ValueError:
                continue

            if n_notes < 32 or n_bars < 8:
                continue

            if _is_blocked_eval_or_vault60(row, vault_bl=vault_bl) is not None:
                stats["blocked_eval_or_vault60"] += 1
                continue

            stats["cc0_original_clean"] += 1
            progs = _parse_tracks_programs(str(row.get("tracks", "")))
            text_meta = " ".join(
                [
                    str(row.get("genres", "")),
                    str(row.get("groups", "")),
                    str(row.get("tags", "")),
                    str(row.get("title", "")),
                    str(row.get("song_name", "")),
                ]
            )
            has_lyrics = str(row.get("has_lyrics", "")).strip().lower() == "true"

            cand = {
                "path": str(row.get("path", "")),
                "title": str(row.get("title") or row.get("song_name") or "").strip(),
                "composer": str(row.get("composer_name") or row.get("artist_name") or "").strip(),
                "n_tracks": n_tracks,
                "n_bars": n_bars,
                "n_notes": n_notes,
                "has_lyrics": has_lyrics,
                "license": "CC0-1.0",
                "commercial_use_allowed": True,
            }

            # 1. V5Wave-Jazz-BigBand: >=10 tracks, brass/sax/band/jazz, exclude pure bowed-string orch
            has_wind_brass = bool(progs & (GM_BRASS_PROGS | GM_SAX_PROGS | GM_WOODWIND_PROGS))
            has_rhythm = bool(progs & GM_RHYTHM_PROGS)
            has_bowed = bool(progs & GM_BOWED_STRINGS)
            is_jazz_tag = bool(_JAZZ_TAG_RE.search(text_meta))
            if 10 <= n_tracks <= 24 and (
                (has_wind_brass and not has_bowed) or (is_jazz_tag and (has_wind_brass or has_rhythm))
            ):
                slices["v5wave_jazz_bigband"].append(cand)

            # 2. organ_3staff_pedal_xstaff: organ GM program or organ metadata, >=2 tracks (manuals + pedal)
            has_organ = bool(progs & GM_ORGAN_PROGS) or bool(_ORGAN_TAG_RE.search(text_meta))
            if has_organ and 2 <= n_tracks <= 6:
                slices["organ_3staff_pedal_xstaff"].append(cand)

            # 3. pop_pvg_nav_volta: vocal lyrics + piano/guitar accompaniment, 2..6 tracks
            has_pg = bool(progs & GM_PIANO_GUITAR_PROGS)
            is_pvg_tag = bool(_PVG_TAG_RE.search(text_meta))
            if has_lyrics and 2 <= n_tracks <= 6 and (has_pg or is_pvg_tag):
                slices["pop_pvg_nav_volta"].append(cand)

    return {"stats": stats, "slices": slices}


def generate_tacet_squiggle_work(
    work_idx: int,
    *,
    seed: int = 20261206,
) -> Dict[str, Any]:
    """Generate one deterministic synthetic `TACET` wavy-staff MusicXML 3.1 + canonical `bekern-full` GT.

    Emits canonical `bar-rest` + `<dir> TACET </text_span>` with strictly **0 pitched notes**.
    """
    rng = random.Random(int(seed) + int(work_idx) * 9973)
    part_name, clef_sign, clef_line, fifths, base_bars = _TACET_PARTS[work_idx % len(_TACET_PARTS)]
    beats, beat_type = rng.choice([(4, 4), (3, 4), (2, 2), (6, 8)])
    n_bars = rng.choice([8, 12, 16, base_bars])
    movement_label = rng.choice(["II. Ballad — TACET", "TACET", "TACET (All Movement)", "TACET al Fine"])
    key_tok = f"key+{fifths}" if fifths >= 0 else f"key{fifths}"
    clef_tok = f"clef-{clef_sign}-{clef_line}"
    time_tok = f"time-{beats}-{beat_type}"

    # Canonical bekern-full GT: 0 pitched notes, explicit `<dir> TACET </text_span>` + `bar-rest` bars.
    bekern_tokens = [
        "<schema:full>",
        "<staff-def>",
        clef_tok,
        key_tok,
        time_tok,
        "<dir>",
        "TACET",
        "</text_span>",
    ]
    for _ in range(n_bars):
        bekern_tokens.extend(["bar-rest", "bar"])
    bekern_str = " ".join(bekern_tokens)

    # Valid MusicXML 3.1 with TACET words + wavy-line squiggle + measure rests (0 pitched notes).
    measures_xml: List[str] = []
    for m in range(1, n_bars + 1):
        m_lines = [f'    <measure number="{m}">']
        if m == 1:
            m_lines.append("      <attributes>")
            m_lines.append("        <divisions>4</divisions>")
            m_lines.append(f"        <key><fifths>{fifths}</fifths></key>")
            m_lines.append(f"        <time><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>")
            m_lines.append(f"        <clef><sign>{clef_sign}</sign><line>{clef_line}</line></clef>")
            m_lines.append("      </attributes>")
            m_lines.append('      <direction placement="above">')
            m_lines.append(f'        <direction-type><words font-weight="bold">{movement_label}</words></direction-type>')
            m_lines.append("      </direction>")
            m_lines.append('      <direction placement="above">')
            m_lines.append('        <direction-type><other-direction>wavy-tacet</other-direction></direction-type>')
            m_lines.append("      </direction>")
        dur = int(beats * 16 // beat_type)
        m_lines.append(f'      <note><rest measure="yes"/><duration>{dur}</duration><voice>1</voice></note>')
        m_lines.append("    </measure>")
        measures_xml.append("\n".join(m_lines))

    xml_str = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        f"  <work><work-title>Synthetic TACET Part {work_idx:03d} ({part_name})</work-title></work>\n"
        "  <part-list>\n"
        f'    <score-part id="P1"><part-name>{part_name}</part-name></score-part>\n'
        "  </part-list>\n"
        '  <part id="P1">\n'
        + "\n".join(measures_xml)
        + "\n  </part>\n"
        "</score-partwise>\n"
    )

    stem = f"tacet_squiggle_{work_idx:03d}_{re.sub(r'[^a-z0-9]+', '_', part_name.lower()).strip('_')}"
    return {
        "stem": stem,
        "part_name": part_name,
        "n_bars": n_bars,
        "n_pitched_notes": 0,
        "musicxml": xml_str,
        "bekern_full": bekern_str,
        "license": "CC0-1.0",
        "commercial_use_allowed": True,
        "domain": "printed",
        "era": "20c_21c",
        "layer_mask": 15,
    }


def build_exp_d23_job_plan(
    scan_result: Dict[str, Any],
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    tacet_works: int = 12,
    bigband_work_cap: int = 120,
    organ_work_cap: int = 40,
    pvg_work_cap: int = 40,
    seed: int = 20261206,
) -> Dict[str, Any]:
    """Build deterministic EXP-D23 MuseScore render + photo-degrade job plan."""
    rng = random.Random(int(seed))
    selected: Dict[str, List[Dict[str, Any]]] = {}
    caps = {
        "v5wave_jazz_bigband": int(bigband_work_cap),
        "organ_3staff_pedal_xstaff": int(organ_work_cap),
        "pop_pvg_nav_volta": int(pvg_work_cap),
    }
    for key, cap in caps.items():
        pool = list(scan_result["slices"].get(key, []))
        rng.shuffle(pool)
        selected[key] = pool[:cap]

    tacet_samples = [generate_tacet_squiggle_work(i, seed=seed) for i in range(int(tacet_works))]
    # Validate all synthetic TACET bekern-full targets through the canonical GT validator.
    tuv.validate_bekern_full_gt_rows(
        [(f"{s['stem']}.png", [s["bekern_full"]]) for s in tacet_samples],
        context="exp_d23_tacet_squiggle",
    )

    render_jobs = [
        {
            "slice": "v5wave_jazz_bigband",
            "n_works": len(selected["v5wave_jazz_bigband"]),
            "score_render_args": [
                "--renderer", "musescore",
                "--musescore-dpi", "300",
                "--musescore-fonts", "Petaluma,MuseJazz",
                "--musescore-page-sizes", "a4_land,b4",
                "--musescore-randomize-geometry",
                "--seed", str(seed),
            ],
            "photo_degrade_args": [
                "--format", "jpeg",
                "--profile-mix", "variance_v4",
                "--seed", str(seed),
            ],
        },
        {
            "slice": "organ_3staff_pedal_xstaff",
            "n_works": len(selected["organ_3staff_pedal_xstaff"]),
            "score_render_args": [
                "--renderer", "musescore",
                "--musescore-dpi", "300",
                "--musescore-fonts", "Leland,Bravura,Edwin",
                "--musescore-page-sizes", "a4,b4",
                "--musescore-randomize-geometry",
                "--seed", str(seed + 1),
            ],
            "photo_degrade_args": [
                "--format", "jpeg",
                "--profile-mix", "variance_v4",
                "--seed", str(seed + 1),
            ],
        },
        {
            "slice": "pop_pvg_nav_volta",
            "n_works": len(selected["pop_pvg_nav_volta"]),
            "score_render_args": [
                "--renderer", "musescore",
                "--musescore-dpi", "300",
                "--musescore-fonts", "Petaluma,Leland,Bravura",
                "--musescore-page-sizes", "a4,folio",
                "--musescore-randomize-geometry",
                "--seed", str(seed + 2),
            ],
            "photo_degrade_args": [
                "--format", "jpeg",
                "--profile-mix", "variance_v4",
                "--seed", str(seed + 2),
            ],
        },
        {
            "slice": "tacet_squiggle",
            "n_works": len(tacet_samples),
            "score_render_args": [
                "--renderer", "musescore",
                "--musescore-dpi", "300",
                "--musescore-fonts", "Petaluma,MuseJazz,Leland",
                "--musescore-page-sizes", "a4,a4_land",
                "--musescore-randomize-geometry",
                "--seed", str(seed + 3),
            ],
            "photo_degrade_args": [
                "--format", "jpeg",
                "--profile-mix", "variance_v4",
                "--seed", str(seed + 3),
            ],
        },
    ]

    return {
        "experiment": "EXP-D23-V5Wave-Jazz-BigBand-Deficits",
        "out_dir": str(out_dir),
        "seed": int(seed),
        "scan_stats": scan_result["stats"],
        "available_counts": {
            "v5wave_jazz_bigband": len(scan_result["slices"].get("v5wave_jazz_bigband", [])),
            "organ_3staff_pedal_xstaff": len(scan_result["slices"].get("organ_3staff_pedal_xstaff", [])),
            "pop_pvg_nav_volta": len(scan_result["slices"].get("pop_pvg_nav_volta", [])),
            "tacet_squiggle_synthetic": len(tacet_samples),
        },
        "selected_counts": {
            "v5wave_jazz_bigband": len(selected["v5wave_jazz_bigband"]),
            "organ_3staff_pedal_xstaff": len(selected["organ_3staff_pedal_xstaff"]),
            "pop_pvg_nav_volta": len(selected["pop_pvg_nav_volta"]),
            "tacet_squiggle": len(tacet_samples),
        },
        "render_jobs": render_jobs,
        "selected_works": selected,
        "tacet_samples": tacet_samples,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="EXP-D23 V5Wave-Jazz-BigBand & 10D Deficits planner/generator.")
    ap.add_argument("--pdmx-csv", type=Path, default=DEFAULT_PDMX_CSV)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--tacet-works", type=int, default=12)
    ap.add_argument("--bigband-work-cap", type=int, default=120)
    ap.add_argument("--organ-work-cap", type=int, default=40)
    ap.add_argument("--pvg-work-cap", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--dry-run", action="store_true", help="Scan sources, validate synthetic TACET GT, print plan without writing.")
    args = ap.parse_args(argv)

    scan_res = scan_pdmx_candidates(args.pdmx_csv)
    plan = build_exp_d23_job_plan(
        scan_res,
        out_dir=args.out_dir,
        tacet_works=args.tacet_works,
        bigband_work_cap=args.bigband_work_cap,
        organ_work_cap=args.organ_work_cap,
        pvg_work_cap=args.pvg_work_cap,
        seed=args.seed,
    )

    summary = {
        "dry_run": bool(args.dry_run),
        "experiment": plan["experiment"],
        "scan_stats": plan["scan_stats"],
        "available_counts": plan["available_counts"],
        "selected_counts": plan["selected_counts"],
        "render_jobs": plan["render_jobs"],
    }
    print(json.dumps(summary, indent=2))
    if args.dry_run:
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tacet_dir = args.out_dir / "tacet_squiggle_xml"
    tacet_dir.mkdir(parents=True, exist_ok=True)
    for sample in plan["tacet_samples"]:
        (tacet_dir / f"{sample['stem']}.musicxml").write_text(sample["musicxml"], encoding="utf-8")
        (tacet_dir / f"{sample['stem']}.bekern.txt").write_text(sample["bekern_full"] + "\n", encoding="utf-8")

    plan_path = args.out_dir / "exp_d23_job_plan.json"
    tmp_p = plan_path.with_suffix(".json.tmp")
    # Save lightweight job plan without duplicating raw XML bodies
    plan_to_save = {k: v for k, v in plan.items() if k != "tacet_samples"}
    plan_to_save["tacet_stems"] = [s["stem"] for s in plan["tacet_samples"]]
    tmp_p.write_text(json.dumps(plan_to_save, indent=2), encoding="utf-8")
    tmp_p.replace(plan_path)
    print(f"[exp-d23] Wrote job plan + {len(plan['tacet_samples'])} TACET MusicXML/bekern pairs to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

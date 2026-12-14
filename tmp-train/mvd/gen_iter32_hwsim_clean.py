#!/usr/bin/env python3
"""CPU-only generator for 4,000 unique-work `hw-score-sim` (`clean_for_degrade`) ink masters.

Designed for `iter32` to break work-diversity collapse with brand-new unique works
(1 page per unique work), strictly zero overlap with `uni_fullpage_v3_140m_v5.jsonl`
and `northstar-eval-pack-v0.3/manifest.json`, commercial-clean allowlisted licenses only,
`substrate_mode="clean_for_degrade"` (NO offline `photo-degrade`), full `VARIANCE.md v5`
era/style distribution (`55-60%` 20c_21c, `25%` 19c, `15-20%` 18c, `tablet_dark <= 3%`),
and exact canonical `bekern` + `prose_boxes` + `handoff_meta`.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from typing import Any, Dict, List, Optional, Set, Tuple

# Enforce CPU-only before any ML/CV imports
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
HWSIM_ROOT = pathlib.Path(r"C:\Users\grego\projects\hw-score-sim")
for _p in (MVD_DIR, HWSIM_ROOT / "src", HWSIM_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ASER_BIN = (
    REPO_ROOT
    / "converter"
    / "assembly-serialize"
    / "target"
    / "release"
    / "assembly-serialize.exe"
)

V5_MANIFEST = pathlib.Path(r"D:\tmp\uni_fullpage_v3_140m_v5.jsonl")
NORTHSTAR_MANIFEST = pathlib.Path(r"D:\tmp\northstar-eval-pack-v0.3\manifest.json")
MINED_MANIFEST = pathlib.Path(r"D:\tmp\mined_2026_12_14\mined_manifest.jsonl")
MEGACORP_MANIFEST = pathlib.Path(r"D:\tmp\mega_corpus_200gb\digital_sources\manifest.jsonl")
DEFAULT_OUT_DIR = pathlib.Path(r"D:\tmp\iter32_new_hwsim_clean")

ALLOWED_LICENSES: Set[str] = {
    "CC0-1.0",
    "CC0",
    "PDM-1.0",
    "PUBLIC DOMAIN",
    "PD",
    "CC-BY-4.0",
    "CC-BY-3.0",
    "CC-BY",
    "MIT",
    "BSD-3-CLAUSE",
    "BSD-2-CLAUSE",
    "APACHE-2.0",
}

SUPPORTED_EXTS: Set[str] = {".mxl", ".musicxml", ".xml", ".mscx"}

PORTRAIT_SIZES: Tuple[Tuple[int, int], ...] = (
    (1448, 2048),
    (1600, 2260),
    (1360, 1920),
    (1500, 2120),
)
LANDSCAPE_SIZES: Tuple[Tuple[int, int], ...] = (
    (1920, 1360),
    (2048, 1448),
    (1754, 1240),
    (2120, 1500),
)

_WCTX: Dict[str, Any] = {}


def norm_stem(s: str) -> str:
    s = str(s or "").lower().strip()
    s = re.sub(r"\.(musicxml|mxl|xml|mscx|mscz|krn|abc|png|jpg|jpeg|txt|json)$", "", s)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def is_commercial_clean(license_str: str, commercial_flag: Optional[bool] = None) -> bool:
    if commercial_flag is False:
        return False
    lic = str(license_str or "").strip().upper()
    if not lic:
        return False
    if "NC" in lic or "SA" in lic or "ARR" in lic or "ALL RIGHTS" in lic:
        return False
    return lic in ALLOWED_LICENSES


def load_exclusions(
    v5_path: pathlib.Path,
    northstar_path: pathlib.Path,
) -> Tuple[Set[str], Set[str], Set[str]]:
    """Return (v5_ids, v5_shas, northstar_ids) for strict zero-overlap filtering."""
    v5_ids: Set[str] = set()
    v5_shas: Set[str] = set()
    if v5_path.is_file():
        with v5_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                for k in ("work_id", "source_id", "group", "slug", "stem"):
                    v = d.get(k)
                    if v:
                        v5_ids.add(norm_stem(v))
                xr = d.get("xml_ref")
                if isinstance(xr, dict):
                    if xr.get("sha256"):
                        v5_shas.add(str(xr["sha256"]).lower())
                    for k in ("digital_path", "xml_entry"):
                        if xr.get(k):
                            v5_ids.add(norm_stem(pathlib.Path(str(xr[k])).stem))
                elif isinstance(xr, str) and xr:
                    v5_ids.add(norm_stem(pathlib.Path(xr).stem))

    ns_ids: Set[str] = set()
    if northstar_path.is_file():
        ns = json.loads(northstar_path.read_text(encoding="utf-8"))
        pages = ns.get("pages") or ns.get("items") or ns.get("entries") or []
        for it in pages:
            for k in ("page_id", "work_id", "paired_anchor_id"):
                if it.get(k):
                    ns_ids.add(norm_stem(it[k]))
            for k in ("image_path", "gt_musicxml"):
                if it.get(k):
                    ns_ids.add(norm_stem(pathlib.Path(str(it[k])).stem))
    return v5_ids, v5_shas, ns_ids


def build_candidate_pool(
    v5_ids: Set[str],
    v5_shas: Set[str],
    ns_ids: Set[str],
    already_done_works: Set[str],
    seed: int,
    max_candidates: int,
) -> List[Dict[str, Any]]:
    """Gather strictly unique, unused, commercial-clean symbolic works stratified across sources/tiers."""
    rng = random.Random(seed)
    seen_work_norms: Set[str] = set(already_done_works)
    seen_path_norms: Set[str] = set()
    seen_shas: Set[str] = set()

    buckets: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)

    def _try_add(
        bucket_key: str,
        work_id: str,
        score_path: str,
        origin_source: str,
        license_spdx: str,
        tier: str,
        sha256: str = "",
        commercial_flag: Optional[bool] = True,
    ) -> bool:
        if not is_commercial_clean(license_spdx, commercial_flag):
            return False
        p = pathlib.Path(score_path)
        if p.suffix.lower() not in SUPPORTED_EXTS:
            return False
        wid_n = norm_stem(work_id)
        stem_n = norm_stem(p.stem)
        sha_l = str(sha256 or "").lower()
        if not wid_n or not stem_n:
            return False
        if wid_n in ns_ids or stem_n in ns_ids:
            return False
        if wid_n in v5_ids or stem_n in v5_ids:
            return False
        if sha_l and (sha_l in v5_shas or sha_l in seen_shas):
            return False
        if wid_n in seen_work_norms or stem_n in seen_path_norms:
            return False
        if not p.is_file():
            return False
        seen_work_norms.add(wid_n)
        seen_path_norms.add(stem_n)
        if sha_l:
            seen_shas.add(sha_l)
        buckets[bucket_key].append(
            {
                "work_id": work_id,
                "work_norm": wid_n,
                "score_path": str(p),
                "origin_source": origin_source,
                "license": license_spdx,
                "tier": tier or "unknown",
                "sha256": sha_l,
            }
        )
        return True

    # 1) Mined 2026-12-14 pool (openscore_orchestra, mutopia_project, zenodo_hymnody, music21_corpus, zenodo_thesession)
    if MINED_MANIFEST.is_file():
        with MINED_MANIFEST.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                xr = d.get("xml_ref")
                if not xr or not isinstance(xr, str):
                    continue
                src = str(d.get("source") or "mined")
                wid = str(d.get("work_id") or pathlib.Path(xr).stem)
                lic = str(d.get("license_spdx") or d.get("license") or "")
                tier = str(d.get("tier") or "unknown")
                comm = d.get("commercial_use_allowed", True)
                bkey = f"mined:{src}"
                _try_add(bkey, wid, xr, src, lic, tier, "", comm)

    # 2) Mega-corpus digital_sources pool (pdmx_curated + priority classical/chamber/vocal pools)
    if MEGACORP_MANIFEST.is_file():
        with MEGACORP_MANIFEST.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                src = str(d.get("source") or "")
                if src == "zenodo_thesession":
                    # Already have plenty from mined_2026_12_14; skip mega duplicate flood
                    continue
                pth = str(d.get("path") or "")
                if not pth:
                    continue
                wid = str(d.get("work_id") or pathlib.Path(pth).stem)
                lic = str(d.get("license_spdx") or d.get("license") or "")
                tier = str(d.get("tier") or "unknown")
                sha = str(d.get("sha256") or "")
                comm = d.get("commercial_use_allowed", True)
                if src == "pdmx_curated":
                    bkey = f"pdmx:{tier}"
                else:
                    bkey = f"mega:{src}"
                _try_add(bkey, wid, pth, src, lic, tier, sha, comm)

    for k in buckets:
        rng.shuffle(buckets[k])

    # Stratified selection so 4,000 unique works span orchestral, classical, choral, piano, chamber, jazz, and folk
    # Priority quotas (oversubscribed to max_candidates ~ 6,000 for reject buffer):
    scale = max(1.0, float(max_candidates) / 4000.0)
    quotas: List[Tuple[str, int]] = [
        ("mined:openscore_orchestra", int(120 * scale)),
        ("mined:mutopia_project", int(150 * scale)),
        ("mined:zenodo_hymnody", int(400 * scale)),
        ("mined:music21_corpus", int(500 * scale)),
        ("mega:zenodo_hauptstimme", int(180 * scale)),
        ("mega:openscore_sq", int(150 * scale)),
        ("mega:openscore_lieder", int(300 * scale)),
        ("mega:bach_chorales_fb", int(150 * scale)),
        ("mega:dcml_bach_chorales", int(150 * scale)),
        ("mega:ossq_omr", int(150 * scale)),
        ("pdmx:T3_keyboard", int(950 * scale)),
        ("pdmx:T4_quartet_satb", int(750 * scale)),
        ("pdmx:T5_vocal_ensemble", int(750 * scale)),
        ("pdmx:T1_solo", int(650 * scale)),
        ("mined:zenodo_thesession", int(450 * scale)),
    ]

    selected: List[Dict[str, Any]] = []
    used_keys: Set[str] = set()
    for bkey, q in quotas:
        items = buckets.get(bkey, [])
        take = items[:q]
        selected.extend(take)
        buckets[bkey] = items[len(take):]
        used_keys.add(bkey)

    # Top up from remaining pdmx multi-staff & solo pools if needed
    if len(selected) < max_candidates:
        overflow: List[Dict[str, Any]] = []
        for bkey in sorted(buckets.keys()):
            if bkey == "mined:zenodo_thesession":
                continue
            overflow.extend(buckets[bkey])
        rng.shuffle(overflow)
        need = max_candidates - len(selected)
        selected.extend(overflow[:need])

    rng.shuffle(selected)
    return selected[:max_candidates]


def build_style_pools() -> Tuple[Dict[str, List[str]], Tuple[str, ...]]:
    from hw_score_sim import modern_presets, renderer, styles

    era_styles: Dict[str, List[str]] = {"18c": [], "19c": [], "20c_21c": []}
    for name in styles.list_styles():
        st = styles.get_style(name)
        e = renderer._resolve_handoff_era(st, False, False)
        if e in era_styles:
            era_styles[e].append(name)
    return era_styles, tuple(modern_presets.MODERN_PRESET_NAMES)


# Interleaved 40-slot era cycle: 23 x 20c_21c (57.5%), 10 x 19c (25.0%), 7 x 18c (17.5%)
_ERA_CYCLE_40: Tuple[str, ...] = (
    "20c_21c", "19c", "20c_21c", "18c", "20c_21c",
    "19c", "20c_21c", "20c_21c", "18c", "20c_21c",
    "19c", "20c_21c", "20c_21c", "19c", "18c",
    "20c_21c", "20c_21c", "19c", "20c_21c", "20c_21c",
    "18c", "20c_21c", "19c", "20c_21c", "20c_21c",
    "18c", "19c", "20c_21c", "20c_21c", "20c_21c",
    "19c", "18c", "20c_21c", "20c_21c", "19c",
    "20c_21c", "20c_21c", "18c", "19c", "20c_21c",
)


def assign_era_and_style(
    idx: int,
    rng: random.Random,
    era_styles: Dict[str, List[str]],
    modern_preset_names: Tuple[str, ...],
) -> Tuple[str, str, bool]:
    """Return (target_era, style_or_preset_name, is_modern_preset).

    Target distribution: 57.5% 20c_21c, 25.0% 19c, 17.5% 18c.
    """
    target_era = _ERA_CYCLE_40[idx % 40]
    if target_era == "20c_21c":
        # 60% modern presets (with jitter), 40% 20c_21c scribe hands
        if rng.random() < 0.60:
            # Cap modern_tablet_stylus to ~8% of modern presets (~2.8% of total -> tablet_dark ~0.25%)
            non_tablet = [m for m in modern_preset_names if m != "modern_tablet_stylus"]
            if "modern_tablet_stylus" in modern_preset_names and rng.random() < 0.08:
                return target_era, "modern_tablet_stylus", True
            return target_era, rng.choice(non_tablet), True
        return target_era, rng.choice(era_styles["20c_21c"]), False
    elif target_era == "19c":
        return target_era, rng.choice(era_styles["19c"]), False
    else:
        return target_era, rng.choice(era_styles["18c"]), False


def _init_worker(aser_s: str, out_dir_s: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for _p in (MVD_DIR, HWSIM_ROOT / "src", HWSIM_ROOT):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    import bekern_canon as bc  # type: ignore
    import bekern_full as bf  # type: ignore
    from hw_score_sim import renderer as hw_renderer  # type: ignore
    from hw_score_sim.modern_presets import get_modern_preset  # type: ignore
    from hw_score_sim.musescore_compat import parse_score  # type: ignore
    from hw_score_sim.renderer import render_score_handwritten  # type: ignore
    from hw_score_sim.styles import get_style  # type: ignore

    # Prevent duplicate internal assembly-serialize call inside renderer
    hw_renderer._find_assembly_serialize_bin = lambda: None  # type: ignore[assignment]
    _WCTX.update(
        {
            "bc": bc,
            "bf": bf,
            "parse_score": parse_score,
            "render_score_handwritten": render_score_handwritten,
            "get_modern_preset": get_modern_preset,
            "get_style": get_style,
            "aser_bin": pathlib.Path(aser_s),
            "out_dir": pathlib.Path(out_dir_s),
        }
    )


def _render_one(job: Dict[str, Any]) -> Dict[str, Any]:
    from PIL import Image

    stem = job["stem"]
    score_p = pathlib.Path(job["score_path"])
    seed = int(job["seed"])
    style_name = str(job["style_name"])
    is_modern_preset = bool(job["is_modern_preset"])
    target_era = str(job["target_era"])
    rng = random.Random(seed)

    out_dir: pathlib.Path = _WCTX["out_dir"]
    img_dir = out_dir / "images"
    meta_dir = out_dir / "meta"
    bek_dir = out_dir / "bekerns"
    work_dir = out_dir / "_work" / stem

    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        bc = _WCTX["bc"]
        bf = _WCTX["bf"]
        parse_score = _WCTX["parse_score"]
        render_score_handwritten = _WCTX["render_score_handwritten"]
        get_modern_preset = _WCTX["get_modern_preset"]
        get_style = _WCTX["get_style"]
        aser_bin: pathlib.Path = _WCTX["aser_bin"]

        parsed = parse_score(score_p)
        n_parts = len(parsed.parts)
        n_measures = int(parsed.num_measures)
        del parsed
        if n_parts == 0 or n_parts > 8 or n_measures < 2:
            return {"ok": False, "error": f"parts_or_meas:{n_parts}/{n_measures}"}

        is_land = rng.random() < 0.30
        page_w, page_h = rng.choice(LANDSCAPE_SIZES if is_land else PORTRAIT_SIZES)

        if is_modern_preset:
            style_obj = get_modern_preset(style_name, seed=seed, jitter=True)
        else:
            style_obj = get_style(style_name)

        tmp_png = work_dir / f"{stem}.png"
        gt = render_score_handwritten(
            score_path=score_p,
            style_name=style_obj,
            out_png=tmp_png,
            seed=seed,
            page_w=page_w,
            page_h=page_h,
            export_train_dir=work_dir / "strips",
            substrate_mode="clean_for_degrade",
            max_parts=min(6, n_parts),
            omit_continuation_clefs_keys=(rng.random() < 0.25),
            allow_decorative_overlays=False,
        )

        if not tmp_png.is_file() or tmp_png.stat().st_size < 2048:
            return {"ok": False, "error": "empty_png"}

        nonblank = [s for s in gt.get("systems", []) if not s.get("is_blank_prerule")]
        if not nonblank:
            return {"ok": False, "error": "no_nonblank_systems"}

        sp_vals = [
            float(s.get("staff_space_px", 0.0) or 0.0)
            for s in nonblank
            if s.get("staff_space_px")
        ]
        min_sp = min(sp_vals) if sp_vals else 10.0
        if min_sp < 6.5:
            return {"ok": False, "error": f"sp_raw_lt_6.5:{min_sp:.2f}"}

        exports = {int(e["system_index"]): e for e in gt.get("train_exports", [])}
        bek_tmp = work_dir / "bek"
        bek_tmp.mkdir(parents=True, exist_ok=True)
        sys_texts: List[str] = []
        measure_ranges: List[List[int]] = []

        for s_idx, s in enumerate(nonblank):
            k = int(s["system_index"])
            m0, m1 = int(s["measure_start"]), int(s["measure_end"])
            n_meas = max(1, m1 - m0)
            measure_ranges.append([m0 + 1, m1])
            e = exports.get(k)
            if not e or not e.get("musicxml") or not pathlib.Path(e["musicxml"]).is_file():
                return {"ok": False, "error": f"missing_mxml_sys{k}"}
            sys_stem = f"{stem}_s{s_idx:02d}"
            proc = subprocess.run(
                [
                    str(aser_bin),
                    "bekern",
                    "--full",
                    "--input",
                    str(e["musicxml"]),
                    "--measures",
                    f"1..{n_meas}",
                    "--out",
                    str(bek_tmp),
                    "--stem",
                    sys_stem,
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            bp = bek_tmp / f"{sys_stem}-bekern.txt"
            if proc.returncode != 0 or not bp.is_file():
                return {"ok": False, "error": f"bekern_fail_sys{s_idx}"}
            txt = bp.read_text(encoding="utf-8").strip()
            if not txt.startswith("<schema:full>"):
                return {"ok": False, "error": "missing_schema_full"}
            if s_idx > 0:
                txt = txt[len("<schema:full>") :].lstrip()
            txt = unicodedata.normalize("NFC", bc.canonicalize_bekern_text(txt))
            if not txt:
                return {"ok": False, "error": "empty_sys_text"}
            sys_texts.append(txt)

        full_page_text = " <sys> ".join(sys_texts)
        n_tokens = len(full_page_text.split())
        if n_tokens < 20:
            return {"ok": False, "error": f"n_tokens_lt_20:{n_tokens}"}
        if n_tokens > 3900:
            return {"ok": False, "error": f"token_budget_gt_3900:{n_tokens}"}

        enc = bf.encode_bekern_full_sequence(full_page_text, add_bos_eos=True)
        if len(enc["music_ids"]) > 3950 or len(enc.get("text_ids", [])) > 3950:
            return {"ok": False, "error": "dual_head_budget_gt_3950"}

        # Verify PNG readability & dimensions
        with Image.open(tmp_png) as im:
            im.verify()
        with Image.open(tmp_png) as im2:
            w_out, h_out = im2.size
        if w_out < 256 or h_out < 256:
            return {"ok": False, "error": f"tiny_png:{w_out}x{h_out}"}

        # Move PNG atomically to final destination
        dst_png = img_dir / f"{stem}.png"
        shutil.move(str(tmp_png), str(dst_png))

        # Write per-system bekern files
        bek_paths: List[str] = []
        for s_idx, txt in enumerate(sys_texts):
            dst_b = bek_dir / f"{stem}_s{s_idx:02d}.txt"
            dst_b.write_text(txt, encoding="utf-8")
            bek_paths.append(str(dst_b))

        hm = dict(gt.get("handoff_meta") or {})
        resolved_era = str(hm.get("era") or target_era)
        surface_mode = str(hm.get("surface_mode") or "paper")
        suggested_profile = str(hm.get("suggested_profile") or "phone-photo")

        # Write companion JSON with prose_boxes & handoff_meta
        meta_path = meta_dir / f"{stem}.json"
        meta_payload = {
            "work_id": job["work_id"],
            "stem": stem,
            "seed": seed,
            "style": style_name,
            "era": resolved_era,
            "page_w": w_out,
            "page_h": h_out,
            "handoff_meta": hm,
            "prose_boxes": gt.get("prose_boxes") or [],
            "systems": [
                {
                    "system_index": int(s.get("system_index", i)),
                    "measure_start": int(s.get("measure_start", 0)),
                    "measure_end": int(s.get("measure_end", 0)),
                    "staff_space_px": s.get("staff_space_px"),
                    "bar_x_bounds": s.get("bar_x_bounds"),
                }
                for i, s in enumerate(nonblank)
            ],
        }
        meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False), encoding="utf-8")

        n_staves = int(sum(int(s.get("n_staves") or len(s.get("staves") or []) or 1) for s in nonblank[:1]))
        bek_sha = hashlib.sha256(full_page_text.encode("utf-8")).hexdigest()

        row = {
            "image": str(dst_png),
            "bekern": full_page_text,
            "bekerns": bek_paths,
            "bekern_sha256": bek_sha,
            "n_tokens": n_tokens,
            "source": "hw_sim_iter32_clean",
            "origin_source": job["origin_source"],
            "bucket": "hw_sim",
            "domain": "hw_sim",
            "capture": "clean",
            "substrate_mode": "clean_for_degrade",
            "surface_mode": surface_mode,
            "suggested_profile": suggested_profile,
            "jit_eligible": True,
            "is_already_aged": False,
            "work_id": job["work_id"],
            "era": resolved_era,
            "style": style_name,
            "license": job["license"],
            "prose_boxes_json": str(meta_path),
            "bekern_version": "full",
            "bekern_canon": True,
            "layer_mask": 15,
            "width": w_out,
            "height": h_out,
            "orientation": "landscape" if w_out > h_out else "portrait",
            "n_systems": len(nonblank),
            "n_staves": n_staves,
            "n_parts": min(6, n_parts),
            "tier": job["tier"],
            "xml_ref": {
                "digital_path": str(score_p),
                "sha256": job.get("sha256") or "",
                "page": [1, 1],
                "measures": measure_ranges,
            },
            "handoff_meta": hm,
        }
        return {"ok": True, "row": row}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}:{str(exc)[:140]}"}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def verify_manifest(
    manifest_path: pathlib.Path,
    v5_ids: Set[str],
    ns_ids: Set[str],
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))

    missing_images = 0
    missing_meta = 0
    bad_tokens = 0
    eval_leaks = 0
    v5_leaks = 0
    eras: collections.Counter[str] = collections.Counter()
    surfaces: collections.Counter[str] = collections.Counter()
    origins: collections.Counter[str] = collections.Counter()
    unique_works: Set[str] = set()

    for r in rows:
        ip = pathlib.Path(r["image"])
        if not ip.is_file() or ip.stat().st_size < 1024:
            missing_images += 1
        mp = pathlib.Path(r["prose_boxes_json"])
        if not mp.is_file() or mp.stat().st_size < 32:
            missing_meta += 1
        if int(r.get("n_tokens", 0)) < 20:
            bad_tokens += 1
        wid = str(r.get("work_id") or "")
        wn = norm_stem(wid)
        unique_works.add(wid)
        if wn in ns_ids:
            eval_leaks += 1
        if wn in v5_ids:
            v5_leaks += 1
        eras[str(r.get("era") or "unknown")] += 1
        surfaces[str(r.get("surface_mode") or "unknown")] += 1
        origins[str(r.get("origin_source") or "unknown")] += 1

    n = len(rows)
    era_pct = {k: round(100.0 * v / max(1, n), 2) for k, v in eras.items()}
    td_pct = round(100.0 * surfaces.get("tablet_dark", 0) / max(1, n), 2)
    return {
        "total_rows": n,
        "unique_works": len(unique_works),
        "missing_images": missing_images,
        "missing_meta": missing_meta,
        "bad_tokens_lt_20": bad_tokens,
        "eval_leaks": eval_leaks,
        "v5_leaks": v5_leaks,
        "era_counts": dict(eras),
        "era_pct": era_pct,
        "surface_counts": dict(surfaces),
        "tablet_dark_pct": td_pct,
        "origin_counts": dict(origins),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate iter32 clean_for_degrade hw-score-sim masters.")
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--target", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    workers = max(1, min(6, int(args.workers)))
    out_dir: pathlib.Path = args.out_dir
    manifest_path = out_dir / "manifest.jsonl"

    v5_ids, v5_shas, ns_ids = load_exclusions(V5_MANIFEST, NORTHSTAR_MANIFEST)
    print(f"[init] exclusions: v5_ids={len(v5_ids)} v5_shas={len(v5_shas)} ns_ids={len(ns_ids)}", flush=True)

    if args.verify_only:
        rep = verify_manifest(manifest_path, v5_ids, ns_ids)
        print(json.dumps(rep, indent=2), flush=True)
        return 0

    if not ASER_BIN.is_file():
        raise FileNotFoundError(f"Missing assembly-serialize binary: {ASER_BIN}")

    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "meta").mkdir(parents=True, exist_ok=True)
    (out_dir / "bekerns").mkdir(parents=True, exist_ok=True)

    # Support safe resume if manifest already has rows
    existing_works: Set[str] = set()
    existing_count = 0
    tablet_dark_count = 0
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                existing_count += 1
                existing_works.add(norm_stem(d.get("work_id") or ""))
                if d.get("surface_mode") == "tablet_dark":
                    tablet_dark_count += 1
        print(f"[resume] found {existing_count} existing rows in {manifest_path}", flush=True)

    need = max(0, int(args.target) - existing_count)
    if need == 0:
        print("[done] target already reached; running verification...", flush=True)
        rep = verify_manifest(manifest_path, v5_ids, ns_ids)
        print(json.dumps(rep, indent=2), flush=True)
        return 0

    t0 = time.perf_counter()
    era_styles, modern_preset_names = build_style_pools()
    print(
        f"[styles] 18c={len(era_styles['18c'])} 19c={len(era_styles['19c'])} "
        f"20c_21c={len(era_styles['20c_21c'])} modern_presets={len(modern_preset_names)}",
        flush=True,
    )

    cand_budget = max(need + 1500, int(need * 1.5))
    candidates = build_candidate_pool(
        v5_ids=v5_ids,
        v5_shas=v5_shas,
        ns_ids=ns_ids,
        already_done_works=existing_works,
        seed=args.seed,
        max_candidates=cand_budget,
    )
    print(f"[pool] selected {len(candidates)} brand-new zero-overlap candidate works", flush=True)

    rng = random.Random(args.seed + 17)
    jobs: List[Dict[str, Any]] = []
    for i, c in enumerate(candidates):
        target_era, style_name, is_mp = assign_era_and_style(
            i + existing_count, rng, era_styles, modern_preset_names
        )
        stem_hash = hashlib.sha1(f"{c['work_id']}|{c['score_path']}".encode("utf-8")).hexdigest()[:12]
        stem = f"i32hw_{i + existing_count:05d}_{stem_hash}"
        jobs.append(
            {
                "stem": stem,
                "work_id": c["work_id"],
                "score_path": c["score_path"],
                "origin_source": c["origin_source"],
                "license": c["license"],
                "tier": c["tier"],
                "sha256": c["sha256"],
                "seed": (args.seed + (i + existing_count) * 1009) & 0x7FFFFFFF,
                "target_era": target_era,
                "style_name": style_name,
                "is_modern_preset": is_mp,
            }
        )

    ok_count = existing_count
    fail_reasons: collections.Counter[str] = collections.Counter()
    tablet_dark_cap = max(1, int(0.03 * int(args.target)))
    next_idx = 0
    in_flight_limit = workers * 3

    with manifest_path.open("a", encoding="utf-8") as mf:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(str(ASER_BIN), str(out_dir)),
        ) as ex:
            futures = {}
            while next_idx < len(jobs) and len(futures) < in_flight_limit and ok_count < args.target:
                fut = ex.submit(_render_one, jobs[next_idx])
                futures[fut] = jobs[next_idx]
                next_idx += 1

            while futures and ok_count < args.target:
                done_batch = []
                for fut in as_completed(list(futures.keys())):
                    job = futures.pop(fut)
                    done_batch.append((fut, job))
                    break

                for fut, job in done_batch:
                    try:
                        res = fut.result()
                    except Exception as exc:
                        res = {"ok": False, "error": f"worker_exc:{type(exc).__name__}"}

                    if res.get("ok"):
                        row = res["row"]
                        if row.get("surface_mode") == "tablet_dark" and tablet_dark_count >= tablet_dark_cap:
                            # Discard excess tablet_dark cleanly
                            for p_str in [row["image"], row["prose_boxes_json"]] + list(row.get("bekerns", [])):
                                try:
                                    pathlib.Path(p_str).unlink(missing_ok=True)
                                except Exception:
                                    pass
                            fail_reasons["tablet_dark_cap"] += 1
                        else:
                            if row.get("surface_mode") == "tablet_dark":
                                tablet_dark_count += 1
                            mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                            ok_count += 1
                            if ok_count % 50 == 0 or ok_count == args.target:
                                mf.flush()
                                dt = time.perf_counter() - t0
                                rate = (ok_count - existing_count) / max(1e-6, dt)
                                eta = (args.target - ok_count) / max(1e-6, rate)
                                print(
                                    f"[progress] {ok_count}/{args.target} ok | "
                                    f"fail={sum(fail_reasons.values())} | "
                                    f"{rate:.2f} pages/s | elapsed={dt:.1f}s | eta={eta:.0f}s",
                                    flush=True,
                                )
                    else:
                        err = str(res.get("error") or "unknown").split(":")[0]
                        fail_reasons[err] += 1

                    while next_idx < len(jobs) and len(futures) < in_flight_limit and ok_count < args.target:
                        nfut = ex.submit(_render_one, jobs[next_idx])
                        futures[nfut] = jobs[next_idx]
                        next_idx += 1

            # Cancel remaining queued futures once target reached
            for fut in futures:
                fut.cancel()
        mf.flush()

    # Clean up _work scratch dir
    shutil.rmtree(out_dir / "_work", ignore_errors=True)

    elapsed = time.perf_counter() - t0
    rep = verify_manifest(manifest_path, v5_ids, ns_ids)
    rep["elapsed_sec"] = round(elapsed, 2)
    rep["fail_reasons"] = dict(fail_reasons.most_common(15))
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("[summary]", json.dumps(rep, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

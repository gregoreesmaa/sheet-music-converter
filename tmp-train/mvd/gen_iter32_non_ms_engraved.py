#!/usr/bin/env python3
"""CPU-Only Unique-Work Non-MuseScore Engraved Generator for iter32 (Verovio).

Generates brand-new, unique-work clean white-paper PNG masters + canonical
per-system ``bekern-full`` ground truth + VARIANCE.md v5 surgical provenance
JSONL under ``D:\\tmp\\iter32_new_non_ms_engraved\\``.

Design constraints:
  - Strictly CPU-only (``CUDA_VISIBLE_DEVICES=""``) and capped to ``<= 6``
    worker processes so concurrent GPU runs on RTX 4080 SUPER are not starved.
  - Clean white-paper PNG masters ONLY (no offline photo-degrade copies;
    ``iter32`` applies JIT Rust ``photo-degrade`` on every draw).
  - Commercial license allowlist ONLY (PD / CC0 / MIT / BSD / Apache / CC-BY;
    zero CC-BY-NC / ND / GPL / AGPL).
  - Zero overlap with ``D:\\tmp\\uni_fullpage_v3_140m_v5.jsonl``,
    ``D:\\tmp\\mined_2026_12_14\\mined_manifest.jsonl``, and
    ``D:\\tmp\\northstar-eval-pack-v0.3\\manifest.json``.
  - Diverse Verovio SMuFL fonts (Leipzig, Bravura, Petaluma, Gootville, Leland),
    page geometries (A4, Letter, B4, A5/compact, Landscape), margins, staff
    scales, spacing, and all 4 VARIANCE.md v5 DPI buckets.

Usage:
  .\\.venv\\Scripts\\python.exe tmp-train/mvd/gen_iter32_non_ms_engraved.py \\
      --target-pages 2600 --workers 6
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

MVD_DIR = Path(__file__).resolve().parent
REPO_ROOT = MVD_DIR.parent.parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

DEFAULT_OUT_DIR = Path(r"D:\tmp\iter32_new_non_ms_engraved")
DEFAULT_PDMX_ROWS = Path(
    r"D:\tmp\mega_corpus_200gb\digital_sources\pdmx_curated\_pdmx_rows.jsonl"
)
DEFAULT_TRAIN_MANIFEST = Path(r"D:\tmp\uni_fullpage_v3_140m_v5.jsonl")
DEFAULT_MINED_MANIFEST = Path(r"D:\tmp\mined_2026_12_14\mined_manifest.jsonl")
DEFAULT_NORTHSTAR_MANIFEST = Path(r"D:\tmp\northstar-eval-pack-v0.3\manifest.json")
ASSEMBLY_EXE = (
    REPO_ROOT
    / "converter"
    / "assembly-serialize"
    / "target"
    / "release"
    / "assembly-serialize.exe"
)

ALLOWED_LICENSES: Set[str] = {
    "CC0-1.0",
    "CC0 1.0",
    "PDM-1.0",
    "PDM 1.0",
    "Public Domain",
    "PD",
    "CC-BY-4.0",
    "CC-BY 4.0",
    "CC-BY (3.0)",
    "CC-BY (2.5)",
    "CC-BY",
    "BSD-3-Clause",
    "MIT",
    "Apache-2.0",
}

VEROVIO_FONTS: Tuple[str, ...] = (
    "Leipzig",
    "Bravura",
    "Petaluma",
    "Gootville",
    "Leland",
)

# (name, pageWidth, pageHeight, orientation)
PAGE_GEOMETRIES: Tuple[Tuple[str, int, int, str], ...] = (
    ("a4_portrait", 2100, 2970, "portrait"),
    ("letter_portrait", 2159, 2794, "portrait"),
    ("b4_portrait", 2300, 3250, "portrait"),
    ("compact_portrait", 1850, 2600, "portrait"),
    ("a4_portrait_alt", 2100, 2970, "portrait"),
    ("letter_portrait_alt", 2159, 2794, "portrait"),
    ("a4_landscape", 2970, 2100, "landscape"),
)

# Target output pixel widths corresponding to VARIANCE.md v5 4 DPI buckets
DPI_TARGETS: Tuple[Tuple[str, int], ...] = (
    ("dpi_115_145", 1080),
    ("dpi_150_185", 1360),
    ("dpi_190_240", 1720),
    ("dpi_250_300", 2060),
)

ERA_WEIGHTS: Dict[str, float] = {
    "20c_21c": 0.56,
    "19c": 0.28,
    "<=18c": 0.16,
}

TIERS_ORDER: Tuple[str, ...] = (
    "T1_solo",
    "T3_keyboard",
    "T4_quartet_satb",
    "T5_vocal_ensemble",
)


def stable_hash_int(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:12], 16)


def norm_token(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).lower().strip()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def is_commercial_license(lic: str) -> bool:
    s = str(lic or "").strip()
    if not s:
        return False
    low = s.lower()
    if any(bad in low for bad in ("nc", "nd", "gpl", "agpl", "proprietary", "all rights")):
        return False
    return s in ALLOWED_LICENSES


def dpi_bucket_from_width(width_px: int, orientation: str) -> str:
    # For landscape pages, use short edge equivalent to portrait width
    eff_w = int(round(width_px * 0.71)) if orientation == "landscape" else int(width_px)
    if eff_w < 1200:
        return "dpi_115_145"
    if eff_w < 1550:
        return "dpi_150_185"
    if eff_w < 1920:
        return "dpi_190_240"
    return "dpi_250_300"


def load_northstar_exclusions(ns_manifest: Path) -> Set[str]:
    excl: Set[str] = set()
    if not ns_manifest.is_file():
        return excl
    data = json.loads(ns_manifest.read_text(encoding="utf-8"))
    for p in data.get("pages", []):
        for key in ("page_id", "work_id", "paired_anchor_id"):
            v = p.get(key)
            if v:
                nv = norm_token(v)
                if len(nv) >= 4:
                    excl.add(nv)
                # Also strip leading domain/work prefixes like cdr-, work-, anchor-
                stripped = re.sub(r"^(cdr|rwp|als|hwm|work|anchor|nc)[-_]+", "", str(v).lower())
                ns = norm_token(stripped)
                if len(ns) >= 4:
                    excl.add(ns)
        for pkey in ("gt_musicxml", "image_path"):
            v = p.get(pkey)
            if v:
                st = norm_token(Path(str(v)).stem)
                if len(st) >= 4:
                    excl.add(st)
    return excl


def load_existing_used(
    train_manifest: Path,
    mined_manifest: Path,
    existing_out_manifest: Optional[Path] = None,
) -> Tuple[Set[str], Set[str], Set[str]]:
    used_sha: Set[str] = set()
    used_wids: Set[str] = set()
    used_paths: Set[str] = set()

    def _ingest_jsonl(p: Path) -> None:
        if not p.is_file():
            return
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                xr = d.get("xml_ref")
                if isinstance(xr, dict):
                    if xr.get("sha256"):
                        used_sha.add(str(xr["sha256"]).lower())
                    if xr.get("digital_path"):
                        used_paths.add(os.path.normpath(str(xr["digital_path"])).lower())
                elif isinstance(xr, str) and xr:
                    used_paths.add(os.path.normpath(xr).lower())
                if d.get("xml_sha256"):
                    used_sha.add(str(d["xml_sha256"]).lower())
                for k in ("work_id", "group", "source_id"):
                    v = d.get(k)
                    if v:
                        used_wids.add(str(v).lower())

    _ingest_jsonl(train_manifest)
    _ingest_jsonl(mined_manifest)
    if existing_out_manifest is not None:
        _ingest_jsonl(existing_out_manifest)
    return used_sha, used_wids, used_paths


def select_stratified_works(
    pdmx_rows_path: Path,
    used_sha: Set[str],
    used_wids: Set[str],
    used_paths: Set[str],
    ns_exclusions: Set[str],
    *,
    max_candidates: int,
    seed: int = 20261214,
) -> List[Dict[str, Any]]:
    """Select stratified, deduplicated, commercial-clean, zero-leakage works."""
    rng = random.Random(seed)
    # Optional repo ExclusionPolicy (gate20/suite31/NC)
    policy = None
    try:
        import build_unlabeled_10k  # type: ignore

        policy = build_unlabeled_10k.ExclusionPolicy.from_repo()
    except Exception:
        policy = None

    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    seen_sha: Set[str] = set()
    seen_title_comp: Set[Tuple[str, str]] = set()
    skipped = Counter()

    with pdmx_rows_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            lic = str(d.get("license", "")).strip()
            if not is_commercial_license(lic):
                skipped["license"] += 1
                continue
            sha = str(d.get("sha256", "")).lower().strip()
            wid = str(d.get("work_id", "")).strip()
            wid_low = wid.lower()
            src_path = str(d.get("path", "")).strip()
            norm_p = os.path.normpath(src_path).lower()

            if not wid or not src_path:
                skipped["missing_fields"] += 1
                continue
            if sha in used_sha or sha in seen_sha or wid_low in used_wids or norm_p in used_paths:
                skipped["already_used"] += 1
                continue

            # Zero eval leakage check against NorthStar v0.3
            ntitle = norm_token(d.get("title", ""))
            nwid = norm_token(wid)
            if (nwid and nwid in ns_exclusions) or (ntitle and len(ntitle) >= 5 and ntitle in ns_exclusions):
                skipped["northstar_leak"] += 1
                continue
            if policy is not None:
                p_obj = Path(src_path)
                if policy.is_forbidden_nc(p_obj) or policy.is_leaked_eval(p_obj):
                    skipped["repo_policy"] += 1
                    continue

            # Deduplicate identical (composer, title) pairs when title is informative
            ncomp = norm_token(d.get("composer", ""))
            if len(ntitle) >= 5:
                tc_key = (ncomp, ntitle)
                if tc_key in seen_title_comp:
                    skipped["dup_title"] += 1
                    continue
                seen_title_comp.add(tc_key)

            era = str(d.get("era", "20c_21c")).strip()
            if era not in ERA_WEIGHTS:
                era = "20c_21c"
            tier = str(d.get("tier", "T3_keyboard")).strip()
            if tier not in TIERS_ORDER:
                tier = "T3_keyboard"

            seen_sha.add(sha)
            buckets.setdefault((era, tier), []).append(d)

    for k in buckets:
        rng.shuffle(buckets[k])

    # Build a stratified interleaved candidate list matching ERA_WEIGHTS and uniform tiers
    selected: List[Dict[str, Any]] = []
    era_targets = {e: int(round(max_candidates * w)) for e, w in ERA_WEIGHTS.items()}
    era_counts: Counter[str] = Counter()

    # Round-robin across (era, tier) respecting era quotas
    idx_map: Dict[Tuple[str, str], int] = {k: 0 for k in buckets}
    made_progress = True
    while len(selected) < max_candidates and made_progress:
        made_progress = False
        for era in ("20c_21c", "19c", "<=18c"):
            if era_counts[era] >= era_targets[era]:
                continue
            for tier in TIERS_ORDER:
                if len(selected) >= max_candidates or era_counts[era] >= era_targets[era]:
                    break
                key = (era, tier)
                lst = buckets.get(key)
                if not lst:
                    continue
                idx = idx_map[key]
                if idx < len(lst):
                    selected.append(lst[idx])
                    idx_map[key] = idx + 1
                    era_counts[era] += 1
                    made_progress = True

    # Top up if any era ran short
    if len(selected) < max_candidates:
        for key, lst in buckets.items():
            idx = idx_map[key]
            while idx < len(lst) and len(selected) < max_candidates:
                selected.append(lst[idx])
                idx += 1

    print(
        f"[select] selected {len(selected)} unique candidate works "
        f"(skipped: {dict(skipped)}, eras: {dict(era_counts)})",
        flush=True,
    )
    return selected


def extract_mxl_bytes(mxl_path: Path) -> Optional[bytes]:
    try:
        with zipfile.ZipFile(mxl_path, "r") as z:
            names = z.namelist()
            if "META-INF/container.xml" in names:
                try:
                    cr = ET.fromstring(z.read("META-INF/container.xml"))
                    for rf in cr.iter():
                        if rf.tag.endswith("rootfile") and "full-path" in rf.attrib:
                            fp = rf.attrib["full-path"]
                            if fp in names:
                                return z.read(fp)
                except Exception:
                    pass
            xml_names = [
                n
                for n in names
                if (n.endswith(".xml") or n.endswith(".musicxml"))
                and not n.startswith("META-INF")
                and not n.startswith("__MACOSX")
            ]
            if not xml_names:
                return None
            return z.read(xml_names[0])
    except Exception:
        return None


def count_staves_from_xml(xml_bytes: bytes) -> int:
    try:
        r = ET.fromstring(xml_bytes)
        staves = 0
        for part in r.findall(".//part"):
            st = part.find(".//attributes/staves")
            staves += int(st.text) if (st is not None and st.text and st.text.isdigit()) else 1
        return max(staves, 1)
    except Exception:
        return 1


def tier_from_staves(staves: int) -> str:
    if staves >= 8:
        return "T6_large_band_orch"
    if staves >= 5:
        return "T5_vocal_ensemble"
    if staves >= 3:
        return "T4_quartet_satb"
    if staves == 2:
        return "T3_keyboard"
    return "T1_solo"


def parse_svg_system_measure_spans(svg_text: str) -> List[Tuple[int, int]]:
    try:
        root = ET.fromstring(svg_text)
    except Exception:
        return []
    spans: List[Tuple[int, int]] = []
    for g in root.iter():
        if g.attrib.get("class") == "system":
            ms: List[int] = []
            for sub in g.iter():
                if sub.attrib.get("class") == "measure" and "data-n" in sub.attrib:
                    raw_n = sub.attrib["data-n"].strip()
                    m = re.match(r"^(\d+)", raw_n)
                    if m:
                        val = int(m.group(1))
                        if val >= 1:
                            ms.append(val)
            if ms:
                spans.append((min(ms), max(ms)))
    return spans


def parse_svg_size_px(svg_text: str) -> Tuple[int, int]:
    m_w = re.search(r'\bwidth="(\d+(?:\.\d+)?)px"', svg_text[:1000])
    m_h = re.search(r'\bheight="(\d+(?:\.\d+)?)px"', svg_text[:1000])
    if m_w and m_h:
        return max(1, int(round(float(m_w.group(1))))), max(1, int(round(float(m_h.group(1)))))
    return 840, 1188


def render_one_work(task: Dict[str, Any]) -> Dict[str, Any]:
    """CPU worker: render 1 unique work -> 1-2 clean Verovio PNG pages + exact bekern."""
    import resvg_py
    import verovio
    from PIL import Image

    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    work_id = str(task["work_id"])
    src_path = Path(task["path"])
    out_dir = Path(task["out_dir"])
    max_pages = int(task["max_pages"])
    img_dir = out_dir / "images"
    bk_dir = out_dir / "bekerns"

    res: Dict[str, Any] = {"work_id": work_id, "ok": False, "reason": "", "pages": []}
    if not src_path.is_file():
        res["reason"] = "missing_file"
        return res

    ext = src_path.suffix.lower()
    if ext == ".mxl":
        xml_bytes = extract_mxl_bytes(src_path)
    elif ext in (".xml", ".musicxml"):
        try:
            xml_bytes = src_path.read_bytes()
        except OSError:
            xml_bytes = None
    else:
        xml_bytes = None

    if not xml_bytes or len(xml_bytes) < 200 or b"<measure" not in xml_bytes:
        res["reason"] = "invalid_xml"
        return res

    staves = count_staves_from_xml(xml_bytes)
    if staves > 16:
        res["reason"] = "too_many_staves"
        return res
    tier = str(task.get("tier") or tier_from_staves(staves))

    h = stable_hash_int(work_id)
    font = VEROVIO_FONTS[h % len(VEROVIO_FONTS)]
    geom_name, page_w, page_h, orientation = PAGE_GEOMETRIES[(h // 7) % len(PAGE_GEOMETRIES)]
    dpi_label, target_w = DPI_TARGETS[(h // 53) % len(DPI_TARGETS)]
    if orientation == "landscape":
        target_w = int(round(target_w * 1.35))

    if staves >= 8:
        scale = [28, 32][(h // 11) % 2]
    elif staves >= 5:
        scale = [32, 36, 38][(h // 11) % 3]
    else:
        scale = [36, 40, 44, 48][(h // 11) % 4]

    margin_tb = [45, 60, 80, 100][(h // 17) % 4]
    margin_lr = [45, 60, 80, 100][(h // 23) % 4]
    spacing_staff = [8, 10, 12, 14][(h // 29) % 4]
    spacing_system = [6, 8, 10, 12][(h // 31) % 4]
    spacing_linear = [0.22, 0.25, 0.28][(h // 37) % 3]

    tk = verovio.toolkit()
    verovio.enableLog(verovio.LOG_OFF)
    tk.setOptions(
        {
            "pageWidth": page_w,
            "pageHeight": page_h,
            "pageMarginTop": margin_tb,
            "pageMarginBottom": margin_tb,
            "pageMarginLeft": margin_lr,
            "pageMarginRight": margin_lr,
            "scale": scale,
            "font": font,
            "spacingStaff": spacing_staff,
            "spacingSystem": spacing_system,
            "spacingLinear": spacing_linear,
            "adjustPageHeight": False,
            "breaks": "auto",
            "svgAdditionalAttribute": ["measure@n"],
        }
    )

    try:
        loaded = tk.loadData(xml_bytes.decode("utf-8", errors="replace"))
    except Exception as e:
        res["reason"] = f"verovio_exc:{type(e).__name__}"
        return res
    if not loaded:
        res["reason"] = "verovio_load_false"
        return res

    total_pages = int(tk.getPageCount())
    if total_pages <= 0:
        res["reason"] = "verovio_zero_pages"
        return res

    # Select 1..max_pages pages (page 1 + a second interior page if multi-page)
    if total_pages == 1 or max_pages <= 1:
        pages_to_render = [1]
    else:
        p2 = 2 if total_pages <= 3 else (2 + ((h // 41) % min(total_pages - 1, 5)))
        pages_to_render = [1, p2] if max_pages >= 2 else [1]

    safe_wid = re.sub(r"[^A-Za-z0-9_\-]", "_", work_id)[:64]
    verovio_ver = str(tk.getVersion()).split("[")[0]

    # Write temporary MusicXML once per work for assembly-serialize.exe
    tmp_xml_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".musicxml", prefix=f"v32_{safe_wid}_", delete=False
        ) as tf:
            tf.write(xml_bytes)
            tmp_xml_path = Path(tf.name)

        emitted: List[Dict[str, Any]] = []
        for pnum in pages_to_render:
            try:
                svg_text = tk.renderToSVG(pnum)
            except Exception:
                continue
            spans = parse_svg_system_measure_spans(svg_text)
            if not spans or len(spans) > 16:
                continue

            svg_w, _ = parse_svg_size_px(svg_text)
            zoom = max(1.0, min(3.2, float(target_w) / float(max(svg_w, 200))))

            stem = f"v32_{safe_wid}_p{pnum:03d}"
            png_path = img_dir / f"{stem}.png"
            try:
                png_bytes = resvg_py.svg_to_bytes(
                    svg_string=svg_text, background="white", zoom=zoom
                )
                if len(png_bytes) < 5000:
                    continue
                with Image.open(io.BytesIO(png_bytes)) as im:
                    w_px, h_px = im.size
                    if w_px < 400 or h_px < 400:
                        continue
            except Exception:
                continue

            bekern_paths: List[str] = []
            sys_texts: List[str] = []
            total_tokens = 0
            sys_ok = True
            created_bks: List[Path] = []

            for s_idx, (m_start, m_end) in enumerate(spans):
                s_stem = f"{stem}_s{s_idx:02d}"
                cmd = [
                    str(ASSEMBLY_EXE),
                    "bekern",
                    "--full",
                    "--input",
                    str(tmp_xml_path),
                    "--out",
                    str(bk_dir),
                    "--stem",
                    s_stem,
                    "--measures",
                    f"{m_start}..{m_end}",
                ]
                try:
                    cp = subprocess.run(
                        cmd, capture_output=True, text=True, timeout=25
                    )
                except Exception:
                    sys_ok = False
                    break
                out_bk = bk_dir / f"{s_stem}-bekern.txt"
                if cp.returncode != 0 or not out_bk.is_file():
                    sys_ok = False
                    break
                created_bks.append(out_bk)
                txt = unicodedata.normalize(
                    "NFC", out_bk.read_text(encoding="utf-8", errors="replace")
                ).strip()
                if not txt:
                    sys_ok = False
                    break
                if s_idx > 0 and txt.startswith("<schema:full>"):
                    txt = txt[len("<schema:full>") :].lstrip()
                    out_bk.write_text(txt, encoding="utf-8")
                elif s_idx == 0 and not txt.startswith("<schema:full>"):
                    txt = "<schema:full> " + txt
                    out_bk.write_text(txt, encoding="utf-8")
                total_tokens += len(txt.split())
                sys_texts.append(txt)
                bekern_paths.append(str(out_bk).replace("\\", "/"))

            if not sys_ok or not bekern_paths or total_tokens < 20 or total_tokens > 3950:
                for bp in created_bks:
                    try:
                        bp.unlink(missing_ok=True)
                    except OSError:
                        pass
                continue

            # Atomic write PNG only after all bekern systems pass
            tmp_png = png_path.with_suffix(".png.tmp")
            tmp_png.write_bytes(png_bytes)
            os.replace(tmp_png, png_path)

            joined_bekern = "\n<sys>\n".join(sys_texts)
            bekern_sha256 = hashlib.sha256(joined_bekern.encode("utf-8")).hexdigest()
            era = str(task.get("era", "20c_21c"))
            lic = str(task.get("license", "CC0-1.0"))
            actual_dpi = dpi_bucket_from_width(w_px, orientation)

            row = {
                "image": str(png_path).replace("\\", "/"),
                "bekerns": bekern_paths,
                "bekern": joined_bekern,
                "bekern_sha256": bekern_sha256,
                "n_tokens": total_tokens,
                "total_tokens": total_tokens,
                "layer_mask": 15,
                "domain": "printed",
                "bucket": "non_musescore_engraved",
                "source": "verovio_iter32_unique",
                "source_archive": str(task.get("source", "pdmx_curated")),
                "source_id": f"verovio_i32:{work_id}:p{pnum:03d}",
                "group": f"verovio_i32_{safe_wid}",
                "work_id": work_id,
                "title": str(task.get("title", work_id)),
                "composer": str(task.get("composer", "Unknown")),
                "license": lic,
                "license_spdx": lic,
                "commercial_use_allowed": True,
                "engraver": "verovio",
                "generator": f"verovio@{verovio_ver}+resvg_py+{geom_name}+sz{scale}",
                "font": font,
                "music_font": font,
                "capture": "clean",
                "capture_mode": "clean",
                "jit_eligible": True,
                "is_already_aged": False,
                "era": era,
                "era_bucket": era,
                "style": "verovio_engraved",
                "purpose": "concert_score",
                "tier": tier,
                "staff_count": staves,
                "n_systems": len(spans),
                "page_num": pnum,
                "total_score_pages": total_pages,
                "system_measure_spans": spans,
                "orientation": orientation,
                "width": w_px,
                "height": h_px,
                "dpi_bucket": actual_dpi,
                "target_dpi_bucket": dpi_label,
                "xml_ref": {
                    "sha256": str(task.get("sha256", "")),
                    "digital_source": str(task.get("source", "pdmx_curated")),
                    "digital_path": str(src_path),
                    "page": [pnum, total_pages],
                    "measures": [list(s) for s in spans],
                },
                "bekern_version": "full",
                "bekern_canon": True,
            }
            emitted.append(row)

        if emitted:
            res["ok"] = True
            res["pages"] = emitted
        else:
            res["reason"] = "no_valid_pages"
        return res
    finally:
        if tmp_xml_path is not None:
            try:
                tmp_xml_path.unlink(missing_ok=True)
            except OSError:
                pass


def verify_manifest(
    manifest_path: Path,
    ns_exclusions: Set[str],
) -> Dict[str, Any]:
    rows = 0
    unique_works: Set[str] = set()
    fonts: Counter[str] = Counter()
    eras: Counter[str] = Counter()
    tiers: Counter[str] = Counter()
    dpis: Counter[str] = Counter()
    orientations: Counter[str] = Counter()
    licenses: Counter[str] = Counter()
    min_tokens = 10**9
    max_tokens = 0
    bad_png = 0
    bad_bek = 0
    bad_tok = 0
    ns_overlap = 0

    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            rows += 1
            wid = str(d.get("work_id", ""))
            unique_works.add(wid)
            fonts[str(d.get("font", ""))] += 1
            eras[str(d.get("era", ""))] += 1
            tiers[str(d.get("tier", ""))] += 1
            dpis[str(d.get("dpi_bucket", ""))] += 1
            orientations[str(d.get("orientation", ""))] += 1
            licenses[str(d.get("license", ""))] += 1

            ntok = int(d.get("n_tokens", 0))
            min_tokens = min(min_tokens, ntok)
            max_tokens = max(max_tokens, ntok)
            if ntok < 20:
                bad_tok += 1
            img_p = Path(str(d.get("image", "")))
            if not img_p.is_file() or img_p.stat().st_size < 4000:
                bad_png += 1
            bks = d.get("bekerns", [])
            if not bks or not all(Path(b).is_file() for b in bks):
                bad_bek += 1
            nwid = norm_token(wid)
            ntitle = norm_token(d.get("title", ""))
            if (nwid and nwid in ns_exclusions) or (
                ntitle and len(ntitle) >= 5 and ntitle in ns_exclusions
            ):
                ns_overlap += 1

    return {
        "pages": rows,
        "unique_works": len(unique_works),
        "min_tokens": min_tokens if rows else 0,
        "max_tokens": max_tokens,
        "bad_tokens_lt20": bad_tok,
        "bad_png": bad_png,
        "bad_bekerns": bad_bek,
        "northstar_overlap": ns_overlap,
        "fonts": dict(fonts.most_common()),
        "eras": dict(eras.most_common()),
        "tiers": dict(tiers.most_common()),
        "dpi_buckets": dict(dpis.most_common()),
        "orientations": dict(orientations.most_common()),
        "licenses": dict(licenses.most_common()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CPU-only unique-work Verovio clean engraved generator for iter32"
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--pdmx-rows", type=Path, default=DEFAULT_PDMX_ROWS)
    parser.add_argument("--train-manifest", type=Path, default=DEFAULT_TRAIN_MANIFEST)
    parser.add_argument("--mined-manifest", type=Path, default=DEFAULT_MINED_MANIFEST)
    parser.add_argument(
        "--northstar-manifest", type=Path, default=DEFAULT_NORTHSTAR_MANIFEST
    )
    parser.add_argument("--target-pages", type=int, default=2600)
    parser.add_argument("--max-pages-per-work", type=int, default=2)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    workers = max(1, min(6, int(args.workers)))
    if not ASSEMBLY_EXE.is_file():
        print(f"ERROR: missing assembly-serialize binary: {ASSEMBLY_EXE}", file=sys.stderr)
        return 1

    out_dir: Path = args.out_dir
    img_dir = out_dir / "images"
    bk_dir = out_dir / "bekerns"
    img_dir.mkdir(parents=True, exist_ok=True)
    bk_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    if not args.resume and manifest_path.exists():
        manifest_path.unlink()

    t0 = time.time()
    ns_exclusions = load_northstar_exclusions(args.northstar_manifest)
    used_sha, used_wids, used_paths = load_existing_used(
        args.train_manifest,
        args.mined_manifest,
        manifest_path if args.resume else None,
    )
    print(
        f"[init] NorthStar exclusions={len(ns_exclusions)}, "
        f"used_sha={len(used_sha)}, used_wids={len(used_wids)}, workers={workers}",
        flush=True,
    )

    existing_pages = 0
    if args.resume and manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as f:
            existing_pages = sum(1 for l in f if l.strip())
    remaining_pages = max(0, int(args.target_pages) - existing_pages)
    if remaining_pages == 0:
        print(f"[init] target {args.target_pages} already met ({existing_pages} pages).")
        summary = verify_manifest(manifest_path, ns_exclusions)
        print("[verify]", json.dumps(summary, indent=2))
        return 0

    # Over-select candidates (~1.6x) to absorb works that fail Verovio/bekern gates
    max_candidates = max(500, int(remaining_pages * 1.45))
    candidates = select_stratified_works(
        args.pdmx_rows,
        used_sha,
        used_wids,
        used_paths,
        ns_exclusions,
        max_candidates=max_candidates,
        seed=args.seed,
    )

    tasks = []
    for c in candidates:
        t = dict(c)
        t["out_dir"] = str(out_dir)
        t["max_pages"] = int(args.max_pages_per_work)
        tasks.append(t)

    pages_written = existing_pages
    works_ok = 0
    works_fail = 0
    fail_reasons: Counter[str] = Counter()
    next_idx = 0
    in_flight: Dict[concurrent.futures.Future[Dict[str, Any]], int] = {}
    batch_limit = workers * 3

    with (
        manifest_path.open("a", encoding="utf-8") as mf,
        concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex,
    ):
        while pages_written < args.target_pages and (next_idx < len(tasks) or in_flight):
            while (
                next_idx < len(tasks)
                and len(in_flight) < batch_limit
                and pages_written < args.target_pages
            ):
                fut = ex.submit(render_one_work, tasks[next_idx])
                in_flight[fut] = next_idx
                next_idx += 1

            if not in_flight:
                break

            done, _ = concurrent.futures.wait(
                in_flight.keys(),
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for fut in done:
                in_flight.pop(fut, None)
                try:
                    r = fut.result()
                except Exception as e:
                    works_fail += 1
                    fail_reasons[f"exc:{type(e).__name__}"] += 1
                    continue
                if r.get("ok") and r.get("pages"):
                    works_ok += 1
                    for row in r["pages"]:
                        mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                        pages_written += 1
                    mf.flush()
                else:
                    works_fail += 1
                    fail_reasons[str(r.get("reason", "unknown"))] += 1

                total_done = works_ok + works_fail
                if total_done % 100 == 0 or pages_written >= args.target_pages:
                    dt = time.time() - t0
                    rate = (pages_written - existing_pages) / max(dt, 0.1)
                    print(
                        f"[progress] works_ok={works_ok} fail={works_fail} "
                        f"pages={pages_written}/{args.target_pages} "
                        f"({rate:.1f} pages/s, elapsed={dt:.1f}s)",
                        flush=True,
                    )

        # Cancel any queued futures once target reached
        for fut in list(in_flight.keys()):
            fut.cancel()

    elapsed = time.time() - t0
    summary = verify_manifest(manifest_path, ns_exclusions)
    summary["elapsed_sec"] = round(elapsed, 2)
    summary["works_ok"] = works_ok
    summary["works_fail"] = works_fail
    summary["top_fail_reasons"] = fail_reasons.most_common(10)
    summary["manifest_path"] = str(manifest_path)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[done]", json.dumps(summary, indent=2), flush=True)

    if (
        summary["bad_tokens_lt20"] > 0
        or summary["bad_png"] > 0
        or summary["bad_bekerns"] > 0
        or summary["northstar_overlap"] > 0
    ):
        print("ERROR: verification gate failed!", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

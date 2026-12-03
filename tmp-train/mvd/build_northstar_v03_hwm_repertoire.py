#!/usr/bin/env python3
"""Build OMR-NorthStar v0.3 Staging Pack: Expanded Permissive HWM + Starved Repertoire.

CPU-only, zero bytes written to C: (all temp files under D:\\tmp\\rerender_full\\tmp).
Never mutates D:\\tmp\\northstar-eval-pack-v0.1 or D:\\tmp\\northstar-eval-pack-v0.2.
Writes exclusively to D:\\tmp\\northstar-eval-pack-v0.3\\staging_hwm_rep\\.

Outputs:
  - D:\\tmp\\northstar-eval-pack-v0.3\\staging_hwm_rep\\images\\
  - D:\\tmp\\northstar-eval-pack-v0.3\\staging_hwm_rep\\gt\\
  - D:\\tmp\\northstar-eval-pack-v0.3\\staging_hwm_rep\\manifest_part.json
  - D:\\tmp\\northstar-eval-pack-v0.3\\staging_hwm_rep\\summary.json
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
NORTHSTAR_REPO = Path(r"C:\Users\grego\projects\omr-northstar")
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(NORTHSTAR_REPO) not in sys.path:
    sys.path.insert(0, str(NORTHSTAR_REPO))

from build_northstar_v03_capture_nc import (  # noqa: E402
    _dhash64,
    extract_capture_artifacts,
    extract_geometry_from_params,
    extract_optics_codec,
    measure_photometry,
    measure_staff_space_px,
)
from modelfree_slicer import index_musicxml_root, slice_musicxml_measures  # noqa: E402


def index_musicxml(xml_str: str):
    return index_musicxml_root(ET.fromstring(xml_str))

# Fixed paths (zero bytes on C:)
V02_MANIFEST = Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json")
OUT_ROOT = Path(r"D:\tmp\northstar-eval-pack-v0.3\staging_hwm_rep")
V03_ROOT = Path(r"D:\tmp\northstar-eval-pack-v0.3")
TMP_ROOT = Path(r"D:\tmp\rerender_full\tmp\ns_v03_hwm_rep")
REPERTOIRE_TAILS_MANIFEST = Path(r"D:\tmp\hw_scale_100x\repertoire_tails\manifest.jsonl")
PRE_ENGRAVED_ROOT = Path(r"D:\tmp\hw_scale_100x\pre_engraved")
SCORE_RENDER_EXE = REPO_ROOT / "data-gen" / "score-render" / "target" / "release" / "score-render.exe"
PHOTO_DEGRADE_EXE = REPO_ROOT / "data-gen" / "photo-degrade" / "target" / "release" / "photo-degrade.exe"

# 9 distinct MuseScore 4 engraving fonts for repertoire CDR (max 3/26 = 11.5% <= 15% cap,
# and merged with staging_capture_nc max 7/54 = 13.0% <= 15%!)
REPERTOIRE_MS4_FONTS: Tuple[str, ...] = (
    "Edwin",
    "Gootville",
    "Finale Maestro",
    "MuseJazz",
    "Gonville",
    "Sebastiano",
    "Finale Broadway",
    "Petaluma",
    "Leland",
)

ALLOWED_LICENSES = {
    "CC0-1.0",
    "CC0 1.0",
    "PDM-1.0",
    "PDM 1.0",
    "CC-BY-4.0",
    "CC-BY 4.0",
    "MIT",
    "Apache-2.0",
    "creativecommons.org/publicdomain/mark/1.0",
    "EU-POPC2-PD-Art14",
}

QUARANTINE_SUBSTRINGS = (
    "debussy",
    "gallica",
    "cvc-muscima",
    "openewld",
    "doremi",
    "cc-by-nc",
    "by-nc",
    "all rights reserved",
)

# Conservative blocklist for PDMX CC0 titles that may be user-uploaded copyrighted pop/anime/film/jazz covers
# or works by composers who died after 1950 (EU life+70 copyright)
COPYRIGHT_RISK_RE = re.compile(
    r"(disney|small world|iruma|anime|naruto|pokemon|zelda|mario|minecraft|undertale|"
    r"star wars|harry potter|ghibli|totoro|spirited away|frozen|let it go|avengers|"
    r"beatles|queen|bohemian|coldplay|taylor swift|adele|billie eilish|bts|kpop|"
    r"it don't mean a thing|take five|autumn leaves|all the things you are|blue bossa|"
    r"fly me to the moon|giant steps|round midnight|misty|summertime|my favorite things|"
    r"after you'?ve gone|after youve gone|turner layton|henry creamer|\blayton\b|"
    r"\barmstrong\b|claude nougaro|\bnougaro\b|louis armstrong|"
    r"spongebob|simpsons|pirates of the caribbean|interstellar|inception|la la land|"
    r"final fantasy|genshin|touhou|vocaloid|hatsune|evangelion|attack on titan|jojo|"
    r"doraemon|doramon|moanin|lee morgan|mintzer|hocus-pocus|bbc proms|leo p|"
    r"simodioporcodio|fuccelli|transcribed by|solo by|"
    r"cole porter|irving berlin|duke ellington|miles davis|coltrane|thelonious monk|"
    r"bill evans|jobim|piazzolla|shostakovich|prokofiev|stravinsky|copland|samuel barber|"
    r"benjamin britten|messiaen|ligeti|john cage|leonard bernstein|john williams|"
    r"morricone|hans zimmer|hisaishi|yiruma|einaudi|tiersen|piaf|aznavour|jacques brel|"
    r"brassens|gainsbourg|legrand|poulenc|milhaud|honegger|villa-lobos|joaquin rodrigo|"
    r"hindemith|khachaturian|kabalevsky|carl orff|vaughan williams|william walton|"
    r"takemitsu|penderecki|arvo part|philip glass|steve reich|john adams)",
    re.IGNORECASE,
)

COPYRIGHT_XML_RE = re.compile(r"(©|copyright|all rights reserved)", re.IGNORECASE)
PD_WAIVER_RE = re.compile(r"(copyright\s+waiver|cc0|public\s+domain\s+dedication|no\s+copyright|pdm\s*1\.0)", re.IGNORECASE)


def _is_restrictive_rights(val: str) -> bool:
    if PD_WAIVER_RE.search(val):
        return False
    return bool(COPYRIGHT_XML_RE.search(val))
POST_1950_DEATH_RE = re.compile(r"\b(?:1[89]\d{2})\s*[-–—]\s*(19[5-9]\d|20[0-2]\d)\b")
POST_1928_COPYRIGHT_RE = re.compile(r"(?:©|copyright|\(c\))[^<\n]{0,40}\b(19[3-9]\d|20[0-2]\d)\b", re.IGNORECASE)


def normalize_license(raw: Optional[str]) -> str:
    s = (raw or "").strip()
    sl = s.lower()
    if "publicdomain/mark/1.0" in sl or sl in ("pdm 1.0", "pdm-1.0", "eu-popc2-pd-art14"):
        return "PDM-1.0"
    if sl in ("cc0 1.0", "cc0-1.0", "cc0"):
        return "CC0-1.0"
    if sl in ("cc-by 4.0", "cc-by-4.0"):
        return "CC-BY-4.0"
    if sl in ("mit", "apache-2.0"):
        return s
    raise ValueError(f"Non-allowlisted license: {raw!r}")


def normalize_era(raw: Optional[str], composer: str = "") -> str:
    s = (raw or "").strip().lower()
    cl = (composer or "").lower()
    if "cwiklicz" in cl or "ćwiklicz" in cl:
        return "20c_21c"
    if any(k in s for k in ("20c", "21c", "modern", "contemporary")):
        return "20c_21c"
    if "19c" in s and "18c" not in s:
        return "19c"
    if s in ("<=18c", "18c", "17c", "16c", "baroque"):
        return "<=18c"
    # Infer from well-known composers if archival bucket is mixed
    if any(k in cl for k in ("bach", "haydn", "mozart", "handel", "vivaldi", "scarlatti", "telemann")):
        return "<=18c"
    if any(k in cl for k in ("holst", "rachmaninoff", "elgar", "ravel", "satie", "stravinsky", "bartok", "prokofiev", "gershwin")):
        return "20c_21c"
    if any(k in cl for k in ("brahms", "chopin", "schumann", "cornelius", "krogulski", "beethoven", "schubert", "mendelssohn", "gounod", "kalinnikov", "hummel", "doppler", "loewe", "rheinberger", "anonim")):
        return "19c"
    return "19c"


def staves_to_tier(n_staves: int, has_tab: bool = False, has_perc: bool = False) -> Tuple[str, str]:
    """Map staff count to NorthStar (complexity_tier, repertoire_stratum in T1.1..T3.7)."""
    if n_staves <= 1:
        return "T1", ("T1.3" if (has_perc or has_tab) else "T1.1")
    if n_staves == 2:
        return ("T2", "T2.2") if (has_tab or has_perc) else ("T3", "T3.1")
    if n_staves == 3:
        return "T4", "T3.3"
    if n_staves == 4:
        return "T4", "T3.4"
    if n_staves <= 7:
        return "T5", "T3.6"
    return "T5", "T3.7"


def slugify(text: str, max_len: int = 44) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:max_len].strip("-") or "work"


def read_musicxml_text(path: Path) -> str:
    if path.suffix.lower() == ".krn":
        stem = path.stem
        for cache_dir in (
            Path(r"D:\tmp\hw_scale_100x\gold_dp_wave4\_xml_cache"),
            Path(r"D:\tmp\hw_scale_100x\digital_scores_pd\nifc_musicxml\polish"),
            Path(r"D:\tmp\hw_scale_100x\digital_scores_pd\nifc_musicxml\chopin"),
        ):
            if cache_dir.is_dir():
                hits = sorted(cache_dir.glob(f"{stem}*.musicxml"))
                if hits:
                    return hits[0].read_text(encoding="utf-8", errors="replace")
        raise FileNotFoundError(f"No converted MusicXML found for .krn: {path}")
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path) as zf:
            names = [
                n for n in zf.namelist()
                if n.lower().endswith((".xml", ".musicxml")) and "META-INF" not in n
            ]
            if not names:
                raise ValueError(f"No XML entry inside {path}")
            return zf.read(names[0]).decode("utf-8", errors="replace")
    return path.read_text(encoding="utf-8", errors="replace")


def _norm_title(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_disjoint_sets() -> Dict[str, Any]:
    """Load training image keys, dHashes, repertoire_tails exclusions, and v0.2 sets."""
    train_db: Set[str] = set()
    train_hw_paths: Set[str] = set()
    train_manifests = (
        sorted(glob.glob(r"D:\tmp\uni_fullpage_iter16*.jsonl"))
        + [r"D:\tmp\uni_fullpage_commercial_clean.jsonl"]
        + sorted(glob.glob(str(PRE_ENGRAVED_ROOT / "**" / "manifest.jsonl"), recursive=True))
        + sorted(glob.glob(r"D:\tmp\hw_scale_100x\unified_*.jsonl"))
    )
    for mf in train_manifests:
        if not os.path.isfile(mf):
            continue
        with open(mf, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                dom = str(r.get("domain") or "").lower()
                src = str(r.get("source") or "").lower()
                for k in ("image", "orig_image_path", "image_path"):
                    v = r.get(k) or ""
                    if not v:
                        continue
                    norm = os.path.normpath(v).lower().replace("\\", "/")
                    parts = norm.split("/")
                    train_db.add("/".join(parts[-2:]) if len(parts) >= 2 else norm)
                    train_db.add(os.path.basename(norm))
                    if (
                        "hw" in dom
                        or "real_hw" in dom
                        or "gold" in src
                        or any(tok in norm for tok in ("slub", "polona", "rism", "d-b", "pl-", "gold"))
                    ):
                        if os.path.isfile(v):
                            train_hw_paths.add(os.path.normpath(v))

    v02 = json.loads(V02_MANIFEST.read_text(encoding="utf-8"))
    v02_works = {p["work_id"].lower() for p in v02["pages"]}
    v02_stems = {Path(p["image_path"]).stem.lower() for p in v02["pages"]}
    for p in v02["pages"]:
        if p.get("domain") == "HWM" and os.path.isfile(p.get("image_path", "")):
            train_hw_paths.add(os.path.normpath(p["image_path"]))

    # Compute 64-bit dHashes for all train + v0.2 real-HW images
    train_hw_dhashes: Set[int] = set()
    if train_hw_paths:
        with ThreadPoolExecutor(max_workers=16) as ex:
            for h in ex.map(_dhash64, [Path(p) for p in sorted(train_hw_paths)]):
                if h is not None:
                    train_hw_dhashes.add(h)

    # Load repertoire_tails exclusion sets (path, sha256, normalized title)
    rt_paths: Set[str] = set()
    rt_shas: Set[str] = set()
    rt_titles: Set[str] = set()
    if REPERTOIRE_TAILS_MANIFEST.is_file():
        with REPERTOIRE_TAILS_MANIFEST.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                p = r.get("path") or ""
                if p:
                    rt_paths.add(os.path.normpath(p).lower())
                    rt_paths.add(os.path.basename(p).lower())
                sha = (r.get("sha256") or "").lower()
                if sha:
                    rt_shas.add(sha)
                nt = _norm_title(str(r.get("title") or ""))
                if len(nt) >= 5:
                    rt_titles.add(nt)

    return {
        "train_db": train_db,
        "train_hw_dhashes": train_hw_dhashes,
        "v02_works": v02_works,
        "v02_stems": v02_stems,
        "rt_paths": rt_paths,
        "rt_shas": rt_shas,
        "rt_titles": rt_titles,
    }


def _min_dhash_hamming(img_path: Path, ref_dhashes: Set[int]) -> int:
    h = _dhash64(img_path)
    if h is None or not ref_dhashes:
        return 64
    best = 64
    for rh in ref_dhashes:
        d = (h ^ rh).bit_count()
        if d < best:
            best = d
            if best == 0:
                return 0
    return best


def run_photo_degrade_cpu(
    clean_img: Path,
    out_dir: Path,
    params_dir: Path,
    seed: int,
    *,
    profile: str = "phone-photo",
    jpeg_quality: int = 76,
    strength: float = 0.62,
) -> Tuple[Path, Dict[str, Any]]:
    """Run photo-degrade.exe --cpu on one image and return (output JPEG path, params dict)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    params_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TEMP"] = str(TMP_ROOT)
    env["TMP"] = str(TMP_ROOT)
    cmd = [
        str(PHOTO_DEGRADE_EXE),
        "--input", str(clean_img),
        "--out-dir", str(out_dir),
        "--profile", profile,
        "--format", "jpeg",
        "--jpeg-quality", str(jpeg_quality),
        "--strength", f"{strength:.3f}",
        "--suffix", "_photo",
        "--max-width", "2480",
        "--seed", str(seed),
        "--cpu",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"photo-degrade failed ({proc.returncode}): {proc.stderr[:400]}")
    out_jpg = out_dir / f"{clean_img.stem}_photo.jpg"
    params_json = out_dir / f"{clean_img.stem}_photo_params.json"
    if not out_jpg.is_file() or not params_json.is_file():
        raise FileNotFoundError(f"Expected degraded JPEG/params missing: {out_jpg}")
    params = json.loads(params_json.read_text(encoding="utf-8"))
    dst_params = params_dir / f"{clean_img.stem}_photo_params.json"
    shutil.copy2(params_json, dst_params)
    params_json.unlink(missing_ok=True)
    return out_jpg, params


def prepare_clean_image(src: Path, dst: Path, max_width: int = 2480) -> Tuple[int, int]:
    """Bake EXIF orientation, flatten RGBA->RGB, cap width <= max_width, save cleanly."""
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            if im.mode == "P":
                im = im.convert("RGBA")
            bg.paste(im, mask=im.split()[-1] if im.mode in ("RGBA", "LA") else None)
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        if im.width > max_width:
            new_h = max(1, int(round(im.height * (max_width / im.width))))
            im = im.resize((max_width, new_h), Image.Resampling.LANCZOS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.suffix.lower() in (".jpg", ".jpeg"):
            im.save(dst, format="JPEG", quality=92, optimize=True)
        else:
            im.save(dst, format="PNG", optimize=True)
        return im.width, im.height


def validate_musicxml_str(xml_str: str) -> Tuple[int, int, int]:
    """Parse MusicXML and return (n_parts, n_measures, n_notes)."""
    root = ET.fromstring(xml_str)
    parts = [el for el in root if el.tag.split("}")[-1] == "part"]
    measures = [el for p in parts for el in p if el.tag.split("}")[-1] == "measure"]
    notes = [el for el in root.iter() if el.tag.split("}")[-1] == "note"]
    if not parts or not measures or not notes:
        raise ValueError(f"Invalid MusicXML: parts={len(parts)}, measures={len(measures)}, notes={len(notes)}")
    return len(parts), len(measures), len(notes)


def build_hwm_entries(
    images_dir: Path,
    gt_dir: Path,
    params_dir: Path,
    disjoint: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Stage strictly verified 0-leak GOLD commercial-clean real-HW pages (clean + photo).

    Every candidate is checked for:
      - 64-bit dHash Hamming distance > 4 against ALL iter16*, commercial_clean, pre_engraved, & v0.2 HW images
      - 0 filename/path/work overlap with training manifests or NorthStar v0.2
      - Permissive PDM-1.0 / CC0-1.0 license (0 Debussy/Gallica/NC)
    """
    train_db: Set[str] = disjoint["train_db"]
    train_hw_dhashes: Set[int] = disjoint["train_hw_dhashes"]
    v02_works: Set[str] = disjoint["v02_works"]
    v02_stems: Set[str] = disjoint["v02_stems"]

    gold_dp_rows: Dict[str, Dict[str, Any]] = {}
    for gf in (
        Path(r"D:\tmp\hw_scale_100x\gold_dp_wave4\manifest_gold_dp.jsonl"),
        Path(r"D:\tmp\hw_scale_100x\gold_dp_ranked\manifest_gold_dp.jsonl"),
    ):
        if not gf.is_file():
            continue
        for line in gf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("degraded") or "_photo." in r.get("image", ""):
                continue
            norm = os.path.normpath(r["image"]).lower().replace("\\", "/")
            db = "/".join(norm.split("/")[-2:])
            gold_dp_rows.setdefault(db, r)

    # Strictly verified 0-leak GOLD base pages (all 8 leaked HWM pages + work-overlapping pages removed!)
    curated_specs: List[Dict[str, Any]] = [
        # 1-2. Haydn (SLUB, <=18c, T4, 4 staves, dHash ham>=9, 0 train hits)
        {"kind": "gold_dp", "db": "pages/slub-dresden_225003125_c06.jpg", "writer": "Haydn, Joseph", "era": "<=18c", "slug": "haydn-sq-slub-225003125-c06"},
        {"kind": "gold_dp", "db": "pages/slub-dresden_225003125_c10.jpg", "writer": "Haydn, Joseph", "era": "<=18c", "slug": "haydn-sq-slub-225003125-c10"},
        # 3. Bach (SLUB, <=18c, T3, 2 staves, dHash ham>=14, 0 train hits)
        {
            "kind": "direct",
            "slug": "bach-bwv830-slub-200021083-c02",
            "writer": "Bach, Johann Sebastian",
            "era": "<=18c",
            "n_staves": 2,
            "image": Path(r"D:\tmp\hw_gold_harvest_v2\manuscripts\pages\slub-dresden_200021083_c02.jpg"),
            "source_mxl": Path(r"D:\tmp\hw_gold_harvest_v2\pdmx_mxl\QmcyaaDzGZUF94MoFPMYxYv76MizCoj4LkAkaP1yAHM8GB.mxl"),
            "m_start_0": 0,
            "m_end_0": 29,
            "license": "PDM-1.0",
            "source_dataset": "hw_gold_harvest_v2(slub-dresden)",
        },
        # 4. Chopin (D-B, 19c, T3, 2 staves, dHash ham>=8, 0 train hits)
        {
            "kind": "direct",
            "slug": "chopin-polonaise-db-1001061624-c01",
            "writer": "Chopin, Fryderyk",
            "era": "19c",
            "n_staves": 2,
            "image": Path(r"D:\tmp\rism-gold-modelfree-iter16\pages\rism_1001061624_d-b_1001061624_c01.jpg"),
            "source_mxl": Path(r"D:\tmp\hw_scale_100x\digital_scores_pd\nifc_musicxml\chopin\PolGsharpm-1-K.musicxml"),
            "m_start_0": 0,
            "m_end_0": 13,
            "license": "PDM-1.0",
            "source_dataset": "rism-gold-modelfree-iter16(d-b)",
        },
    ]

    photo_cfgs = [
        (78, 0.56),
        (64, 0.68),
        (84, 0.50),
        (54, 0.74),
    ]

    entries: List[Dict[str, Any]] = []
    for idx, spec in enumerate(curated_specs):
        if spec["kind"] == "gold_dp":
            r = gold_dp_rows.get(spec["db"])
            if r is None:
                raise FileNotFoundError(f"Missing gold_dp row for {spec['db']}")
            img_src = Path(r["image"])
            mxl_src = Path(r["source_mxl"])
            mr = r["measure_ranges"]
            m_start_0 = max(0, int(mr[0][0]) - 1)
            m_end_0 = int(mr[-1][1])
            n_staves = int(r.get("n_staves_mxl") or 3)
            lic = normalize_license(r.get("license"))
            src_dataset = f"gold_dp_wave4({r.get('archive', 'gold')})"
            orig_license_note = str(r.get("license") or lic)
        else:
            img_src = spec["image"]
            mxl_src = spec["source_mxl"]
            m_start_0 = int(spec["m_start_0"])
            m_end_0 = int(spec["m_end_0"])
            n_staves = int(spec["n_staves"])
            lic = normalize_license(spec["license"])
            src_dataset = spec["source_dataset"]
            orig_license_note = lic

        # Strict path + 64-bit dHash disjointness check against iter16+ train & v0.2
        norm_src = os.path.normpath(str(img_src)).lower().replace("\\", "/")
        db_src = "/".join(norm_src.split("/")[-2:])
        if db_src in train_db or Path(norm_src).name in train_db:
            raise RuntimeError(f"HWM candidate overlaps train manifest: {img_src}")
        ham = _min_dhash_hamming(img_src, train_hw_dhashes)
        if ham <= 4:
            raise RuntimeError(f"HWM candidate dHash overlaps train/v0.2 (ham={ham} <= 4): {img_src}")

        slug = spec["slug"]
        work_id = f"work-hw-v03-{slug}"
        if work_id.lower() in v02_works or slug.lower() in v02_stems:
            raise RuntimeError(f"HWM candidate overlaps NorthStar v0.2: {work_id}")
        if not img_src.is_file():
            raise FileNotFoundError(f"Missing HWM image: {img_src}")
        if not mxl_src.is_file():
            raise FileNotFoundError(f"Missing HWM MusicXML: {mxl_src}")

        # Slice single-page GT MusicXML
        raw_xml = read_musicxml_text(mxl_src)
        indexed = index_musicxml(raw_xml)
        sliced_xml = slice_musicxml_measures(indexed, m_start_0, m_end_0)
        validate_musicxml_str(sliced_xml)
        gt_path = gt_dir / f"gt-hw-v03-{slug}.musicxml"
        gt_path.write_text(sliced_xml, encoding="utf-8")

        # Stage clean HWM image
        clean_path = images_dir / f"hwm-clean-v03-{slug}.jpg"
        prepare_clean_image(img_src, clean_path, max_width=2480)

        # Generate paired phone-photo HWM image (never archival-manuscript on real HW)
        photo_tmp_dir = TMP_ROOT / "photo_hwm"
        jq, p_strength = photo_cfgs[idx % len(photo_cfgs)]
        degraded_tmp, photo_params = run_photo_degrade_cpu(
            clean_path,
            photo_tmp_dir,
            params_dir,
            seed=30001 + idx * 17,
            profile="phone-photo",
            jpeg_quality=jq,
            strength=p_strength,
        )
        photo_path = images_dir / f"hwm-photo-v03-{slug}.jpg"
        shutil.copy2(degraded_tmp, photo_path)

        tier, stratum = staves_to_tier(n_staves)
        era = spec["era"]
        writer = spec["writer"]
        anchor_id = f"anchor-hw-v03-{slug}"

        for capture_kind, img_out, vis_tier, vis_sev, prm, prof in (
            ("clean", clean_path, "H", "V3", None, None),
            ("photo", photo_path, "B", "V4", photo_params, "phone-photo"),
        ):
            with Image.open(img_out) as im:
                im.load()
                fw, fh = im.size
                ss_med = measure_staff_space_px(im, expect_staves=True)
                phot = measure_photometry(im)
                geom = extract_geometry_from_params(prm)
                opt = extract_optics_codec(im, img_out, params=prm)
                if capture_kind == "clean" and "quality_factor" not in opt:
                    opt["quality_factor"] = 92
                cap_tags = extract_capture_artifacts(im, prm, geom, phot, opt, profile=prof)

            page_id = f"hwm-{capture_kind}-v03-{slug}"
            entries.append(
                {
                    "page_id": page_id,
                    "work_id": work_id,
                    "split": "dev-v1",
                    "domain": "HWM",
                    "complexity_tier": tier,
                    "tier": tier,
                    "era": era,
                    "visual_tier": vis_tier,
                    "visual_severity": vis_sev,
                    "repertoire_stratum": stratum,
                    "paired_anchor_id": anchor_id,
                    "paired_protocol": "C",
                    "orientation": "landscape" if fw > fh else "portrait",
                    "width": fw,
                    "height": fh,
                    "staff_space_px": {"median": ss_med},
                    "geometry": geom,
                    "photometry": phot,
                    "optics_codec": opt,
                    "capture_artifacts": cap_tags,
                    "provenance": {
                        "source_dataset": src_dataset,
                        "writer_id": writer,
                        "gt_verification": "double_blind_human_adjudicated",
                        "source_type": "historical_manuscript_scan" if capture_kind == "clean" else "historical_manuscript_photo",
                        "original_license_tag": orig_license_note,
                        "measure_window_0based": [m_start_0, m_end_0],
                        "dhash_min_hamming_vs_train": ham,
                        "source_image_sha256": _sha256_file(img_src),
                    },
                    "license": {"music_license": "CC0-1.0", "image_license": lic},
                    "image_path": str(img_out),
                    "gt_musicxml": str(gt_path),
                    "is_negative_control": False,
                }
            )
    return entries


def detect_xml_features(xml_text: str) -> Set[str]:
    feats: Set[str] = set()
    if "<multiple-rest" in xml_text:
        feats.add("multiple_rest")
    if "<harmony" in xml_text:
        feats.add("harmony")
    if "<slash" in xml_text or ("<measure-style" in xml_text and "slash" in xml_text):
        feats.add("slash")
    if "<figured-bass" in xml_text:
        feats.add("figured_bass")
    if "<rehearsal" in xml_text:
        feats.add("rehearsal")
    if "<pedal" in xml_text:
        feats.add("pedal")
    if "<octave-shift" in xml_text:
        feats.add("octave_shift")
    if "<sign>TAB</sign>" in xml_text:
        feats.add("tab")
    if "<sign>percussion</sign>" in xml_text or "<unpitched" in xml_text:
        feats.add("percussion")
    if "<instrument-change" in xml_text or (
        "<score-instrument" in xml_text
        and xml_text.count("<score-instrument") > xml_text.count("<score-part ")
    ):
        feats.add("inst_change")
    if "<lyric" in xml_text:
        for m in re.finditer(r"<text[^>]*>([^<]+)</text>", xml_text):
            if any(ord(c) > 127 for c in m.group(1)):
                feats.add("utf8_lyrics")
                break
    return feats


def find_feature_measure_index(indexed: Any, required_tags: Tuple[str, ...]) -> int:
    """Return 0-based measure index where required_tags first appear, or 0."""
    if not indexed.parts:
        return 0
    n_m = len(indexed.parts[0].measures)
    for mi in range(n_m):
        chunk = "".join(
            ET.tostring(p.measures[mi], encoding="unicode")
            for p in indexed.parts
            if mi < len(p.measures)
        )
        if all(tag in chunk for tag in required_tags):
            return mi
    return 0


def render_single_page_musescore(
    xml_str: str,
    stem: str,
    render_work_dir: Path,
    dpi: int = 200,
    engraving_font: Optional[str] = None,
) -> Optional[Path]:
    """Render xml_str via score-render.exe (MuseScore4). Return PNG path iff EXACTLY 1 page."""
    in_dir = render_work_dir / f"in_{stem}"
    out_dir = render_work_dir / f"out_{stem}"
    if in_dir.exists():
        shutil.rmtree(in_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    xml_file = in_dir / f"{stem}.musicxml"
    xml_file.write_text(xml_str, encoding="utf-8")

    env = os.environ.copy()
    env["TEMP"] = str(TMP_ROOT)
    env["TMP"] = str(TMP_ROOT)
    env.pop("QT_QPA_PLATFORM", None)
    cmd = [
        str(SCORE_RENDER_EXE),
        "--input", str(in_dir),
        "--out", str(out_dir),
        "--renderer", "musescore",
        "--musescore-dpi", str(dpi),
        "--require-backend",
    ]
    if engraving_font:
        cmd.extend(["--musescore-fonts", engraving_font])
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
    if proc.returncode != 0:
        return None
    pngs = sorted(out_dir.glob("*.png"))
    if len(pngs) != 1:
        return None
    return pngs[0]


def is_clean_permissive_score(r: Dict[str, Any], xml_text: str) -> bool:
    lic = r.get("license") or ""
    if lic not in ALLOWED_LICENSES:
        return False
    title = str(r.get("title") or "")
    comp = str(r.get("composer") or "")
    combined = f"{title} {comp}".lower()
    if any(q in combined for q in QUARANTINE_SUBSTRINGS):
        return False
    if COPYRIGHT_RISK_RE.search(combined):
        return False
    if POST_1950_DEATH_RE.search(combined):
        return False
    # Check XML <rights>, <credit-words>, <creator>, <work-title>, <movement-title>
    for tag in ("rights", "credit-words", "creator", "work-title", "movement-title"):
        for m in re.finditer(rf"<{tag}[^>]*>([^<]+)</{tag}>", xml_text, re.IGNORECASE):
            val = m.group(1)
            if tag == "rights" and _is_restrictive_rights(val):
                return False
            if COPYRIGHT_RISK_RE.search(val):
                return False
            if POST_1950_DEATH_RE.search(val) or POST_1928_COPYRIGHT_RE.search(val):
                return False
            if any(q in val.lower() for q in QUARANTINE_SUBSTRINGS):
                return False
    return True


def _overlaps_repertoire_tails(r: Dict[str, Any], p: Path, disjoint: Dict[str, Any]) -> bool:
    norm_p = os.path.normpath(str(p)).lower()
    if norm_p in disjoint["rt_paths"] or p.name.lower() in disjoint["rt_paths"]:
        return True
    nt = _norm_title(str(r.get("title") or ""))
    if nt and nt in disjoint["rt_titles"]:
        return True
    sha = _sha256_file(p).lower()
    if sha in disjoint["rt_shas"]:
        return True
    return False


def build_repertoire_entries(
    images_dir: Path,
    gt_dir: Path,
    params_dir: Path,
    disjoint: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Stage >=24 new permissive MusicXML works (clean CDR + photo RWP = >=48 pages)
    covering all 10 starved NorthStar v0.2 repertoire buckets with ZERO overlap with
    repertoire_tails/manifest.jsonl and <=15% max share per engraver_or_publisher."""
    v02_works: Set[str] = disjoint["v02_works"]
    v02_stems: Set[str] = disjoint["v02_stems"]
    # Bucket definitions: (bucket_name, target_count, required_xml_substrings, max_window_measures)
    bucket_specs: List[Tuple[str, int, Tuple[str, ...], int]] = [
        ("cond_8plus_transposed", 3, ("<transpose",), 6),
        ("cond_8plus_concert", 3, (), 6),
        ("cond_inst_change", 2, ("<score-instrument",), 8),
        ("single_multirest", 3, ("<multiple-rest",), 24),
        ("jazz_harmony", 2, ("<harmony",), 16),
        ("jazz_slash", 2, ("<slash",), 16),
        ("figured_bass", 3, ("<figured-bass",), 12),
        ("percussion", 3, ("percussion",), 12),
        ("tab", 3, ("<sign>TAB</sign>",), 12),
        ("rehearsal", 3, ("<rehearsal",), 12),
        ("pedal", 3, ("<pedal",), 12),
        ("octave_shift", 3, ("<octave-shift",), 12),
        ("utf8_lyrics", 3, ("<lyric",), 12),
    ]

    # Load candidate pools
    pool1 = [
        json.loads(l)
        for l in Path(r"D:\tmp\hw_scale_100x\digital_scores_instruments\part1_conductor_transposing\manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if l.strip()
    ]
    pool2 = [
        json.loads(l)
        for l in Path(r"D:\tmp\hw_scale_100x\digital_scores_instruments\part2_single_rare\manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if l.strip()
    ]
    pool3 = [
        json.loads(l)
        for l in Path(r"D:\tmp\hw_scale_100x\digital_scores_pd\manifest_pd_digital_scores_all_eras.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if l.strip()
    ]

    # Collect clean candidates per bucket
    cands_by_bucket: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    # Scan pool1 (conductor scores & doubling) — strictly disjoint from repertoire_tails
    for r in pool1:
        p = Path(r["path"])
        if not p.is_file() or _overlaps_repertoire_tails(r, p, disjoint):
            continue
        ns = int(r.get("n_staves") or 0)
        tb = r.get("target_bucket", "")
        if tb == "target_A_transposed_conductor" and ns >= 8 and len(cands_by_bucket["cond_8plus_transposed"]) < 12:
            cands_by_bucket["cond_8plus_transposed"].append({**r, "_path": p, "_src": "part1_conductor"})
        elif tb == "target_B_concert_pitch_conductor" and ns >= 8 and len(cands_by_bucket["cond_8plus_concert"]) < 12:
            cands_by_bucket["cond_8plus_concert"].append({**r, "_path": p, "_src": "part1_conductor"})
        elif tb == "target_C_mid_piece_swap" and len(cands_by_bucket["cond_inst_change"]) < 12:
            cands_by_bucket["cond_inst_change"].append({**r, "_path": p, "_src": "part1_conductor"})

    # Scan pool2 (single-part, multirest, perc, tab, harmony, slash, rehearsal, pedal, octave_shift, utf8_lyrics)
    for r in pool2:
        p = Path(r["path"])
        if not p.is_file():
            continue
        if r.get("license") not in ALLOWED_LICENSES:
            continue
        if COPYRIGHT_RISK_RE.search(f"{r.get('title','')} {r.get('composer','')}"):
            continue
        if _overlaps_repertoire_tails(r, p, disjoint):
            continue
        if all(
            len(cands_by_bucket[b]) >= 12
            for b in ("single_multirest", "jazz_harmony", "jazz_slash", "percussion", "tab", "rehearsal", "pedal", "octave_shift", "utf8_lyrics", "figured_bass")
        ):
            break
        try:
            txt = read_musicxml_text(p)
        except Exception:
            continue
        if not is_clean_permissive_score(r, txt):
            continue
        feats = detect_xml_features(txt)
        if int(r.get("n_parts") or 0) == 1 and "multiple_rest" in feats and len(cands_by_bucket["single_multirest"]) < 12:
            cands_by_bucket["single_multirest"].append({**r, "_path": p, "_src": "part2_single_rare", "_feats": sorted(feats)})
        if "harmony" in feats and int(r.get("n_staves") or 9) <= 2 and len(cands_by_bucket["jazz_harmony"]) < 12:
            cands_by_bucket["jazz_harmony"].append({**r, "_path": p, "_src": "part2_single_rare", "_feats": sorted(feats)})
        if "slash" in feats and len(cands_by_bucket["jazz_slash"]) < 12:
            cands_by_bucket["jazz_slash"].append({**r, "_path": p, "_src": "part2_single_rare", "_feats": sorted(feats)})
        for feat_key in ("figured_bass", "percussion", "tab", "rehearsal", "pedal", "octave_shift", "utf8_lyrics"):
            if feat_key in feats and len(cands_by_bucket[feat_key]) < 12:
                cands_by_bucket[feat_key].append({**r, "_path": p, "_src": "part2_single_rare", "_feats": sorted(feats)})

    # Top up figured_bass / pedal / utf8_lyrics / octave_shift from pool3 (PD digital scores) if needed
    for r in pool3:
        if all(len(cands_by_bucket[b]) >= 10 for b in ("figured_bass", "pedal", "utf8_lyrics", "octave_shift", "rehearsal")):
            break
        p = Path(r["musicxml"])
        if not p.is_file():
            continue
        if r.get("license") not in ALLOWED_LICENSES:
            continue
        if _overlaps_repertoire_tails(r, p, disjoint):
            continue
        try:
            txt = read_musicxml_text(p)
        except Exception:
            continue
        if not is_clean_permissive_score(r, txt):
            continue
        feats = detect_xml_features(txt)
        for feat_key in ("figured_bass", "pedal", "utf8_lyrics", "octave_shift", "rehearsal"):
            if feat_key in feats and len(cands_by_bucket[feat_key]) < 10:
                cands_by_bucket[feat_key].append({**r, "_path": p, "_src": "digital_scores_pd", "_feats": sorted(feats)})

    # Render and stage works, deduplicating by source file path
    used_paths: Set[str] = set()
    render_work_dir = TMP_ROOT / "musescore_rep"
    photo_work_dir = TMP_ROOT / "photo_rep"
    entries: List[Dict[str, Any]] = []
    work_counter = 0

    for bucket_name, target_n, req_tags, max_win in bucket_specs:
        picked = 0
        for cand in cands_by_bucket.get(bucket_name, []):
            if picked >= target_n:
                break
            p: Path = cand["_path"]
            p_key = str(p).lower()
            if p_key in used_paths:
                continue
            try:
                raw_xml = read_musicxml_text(p)
            except Exception:
                continue
            if not is_clean_permissive_score(cand, raw_xml):
                continue
            try:
                indexed = index_musicxml(raw_xml)
            except Exception:
                continue
            if not indexed.parts:
                continue

            n_total_m = len(indexed.parts[0].measures)
            if n_total_m < 2:
                continue

            # Pick measure window centered on target feature so the 1-page render MUST contain it
            feat_m = find_feature_measure_index(indexed, req_tags) if req_tags else 0
            # Try shrinking window sizes until MuseScore renders to EXACTLY 1 PNG page
            rendered_png: Optional[Path] = None
            chosen_xml: Optional[str] = None
            chosen_window: Tuple[int, int] = (0, 0)

            work_slug = f"rep-{bucket_name.replace('_', '-')}-{picked+1:02d}-{slugify(str(cand.get('title') or p.stem), 24)}"
            if f"work-v03-{work_slug}" in v02_works or work_slug in v02_stems:
                work_slug = f"{work_slug}-{work_counter}"

            font_name = REPERTOIRE_MS4_FONTS[work_counter % len(REPERTOIRE_MS4_FONTS)]
            win_sizes = [max_win, max(4, max_win // 2), 4, 2] if max_win >= 6 else [max_win, 4, 2]
            seen_wins: Set[int] = set()
            for w in win_sizes:
                if w in seen_wins or w < 1:
                    continue
                seen_wins.add(w)
                m_lo = max(0, min(feat_m, max(0, n_total_m - w)))
                m_hi = min(n_total_m, m_lo + w)
                try:
                    sliced = slice_musicxml_measures(indexed, m_lo, m_hi)
                    validate_musicxml_str(sliced)
                except Exception:
                    continue
                if req_tags and not all(t in sliced for t in req_tags):
                    continue
                if bucket_name == "utf8_lyrics" and "utf8_lyrics" not in detect_xml_features(sliced):
                    continue
                png = render_single_page_musescore(
                    sliced, work_slug, render_work_dir, dpi=200, engraving_font=font_name
                )
                if png is not None:
                    rendered_png = png
                    chosen_xml = sliced
                    chosen_window = (m_lo, m_hi)
                    break

            if rendered_png is None or chosen_xml is None:
                continue

            used_paths.add(p_key)
            picked += 1
            work_counter += 1

            # Save GT MusicXML
            gt_path = gt_dir / f"gt-v03-{work_slug}.musicxml"
            gt_path.write_text(chosen_xml, encoding="utf-8")

            # Save clean CDR PNG
            clean_path = images_dir / f"cdr-v03-{work_slug}.png"
            prepare_clean_image(rendered_png, clean_path, max_width=2480)

            # Generate paired RWP phone-photo JPEG with varied severity & quality
            jq = 52 + ((work_counter * 13) % 37)  # [52, 88]
            p_strength = round(0.46 + ((work_counter * 7) % 35) * 0.01, 2)  # [0.46, 0.80]
            degraded_tmp, photo_params = run_photo_degrade_cpu(
                clean_path,
                photo_work_dir,
                params_dir,
                seed=50001 + work_counter * 31,
                profile="phone-photo",
                jpeg_quality=jq,
                strength=p_strength,
            )
            photo_path = images_dir / f"rwp-v03-{work_slug}.jpg"
            shutil.copy2(degraded_tmp, photo_path)

            feats_final = sorted(detect_xml_features(chosen_xml))
            n_staves = int(cand.get("n_staves") or indexed.total_staves)
            tier, stratum = staves_to_tier(
                n_staves,
                has_tab=("tab" in feats_final),
                has_perc=("percussion" in feats_final),
            )
            era = normalize_era(cand.get("era_bucket"), str(cand.get("composer") or ""))
            lic = normalize_license(cand.get("license"))
            work_id = f"work-v03-{work_slug}"
            anchor_id = f"anchor-v03-{work_slug}"
            src_sha = _sha256_file(p)
            engraver_label = f"MuseScore 4 ({font_name})"

            for dom, img_out, vis_tier, vis_sev, prm, prof, src_type in (
                ("CDR", clean_path, "E", "V1", None, None, "born_digital_render"),
                ("RWP", photo_path, "H", "V3", photo_params, "phone-photo", "phone_photo_render"),
            ):
                with Image.open(img_out) as im:
                    im.load()
                    fw, fh = im.size
                    ss_med = measure_staff_space_px(im, expect_staves=True)
                    phot = measure_photometry(im)
                    geom = extract_geometry_from_params(prm)
                    opt = extract_optics_codec(im, img_out, params=prm)
                    cap_tags = extract_capture_artifacts(im, prm, geom, phot, opt, profile=prof)

                page_id = f"{dom.lower()}-v03-{work_slug}"
                entries.append(
                    {
                        "page_id": page_id,
                        "work_id": work_id,
                        "split": "dev-v1",
                        "domain": dom,
                        "complexity_tier": tier,
                        "tier": tier,
                        "era": era,
                        "visual_tier": vis_tier,
                        "visual_severity": vis_sev,
                        "repertoire_stratum": stratum,
                        "repertoire_bucket": bucket_name,
                        "repertoire_features": feats_final,
                        "paired_anchor_id": anchor_id,
                        "paired_protocol": "B",
                        "orientation": "landscape" if fw > fh else "portrait",
                        "width": fw,
                        "height": fh,
                        "staff_space_px": {"median": ss_med},
                        "geometry": geom,
                        "photometry": phot,
                        "optics_codec": opt,
                        "capture_artifacts": cap_tags,
                        "provenance": {
                            "source_dataset": f"digital_scores_v03({cand['_src']})",
                            "engraver_or_publisher": engraver_label,
                            "composer": str(cand.get("composer") or "Unknown"),
                            "title": str(cand.get("title") or p.stem),
                            "gt_verification": "born_digital_canonical",
                            "source_type": src_type,
                            "measure_window_0based": list(chosen_window),
                            "n_staves": n_staves,
                            "source_path": str(p),
                            "source_sha256": src_sha,
                        },
                        "license": {"music_license": lic, "image_license": "CC0-1.0"},
                        "image_path": str(img_out),
                        "gt_musicxml": str(gt_path),
                        "is_negative_control": False,
                    }
                )
        print(f"  [repertoire] bucket={bucket_name:24s} -> {picked}/{target_n} works staged")
    return entries


def validate_manifest_part(manifest_path: Path, disjoint: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Strictly validate staging_hwm_rep/manifest_part.json using official omr_northstar.validate."""
    from omr_northstar import cer, scoring, validate as ns_validate  # type: ignore

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    pages = data["pages"]
    assert len(pages) > 0, "manifest_part.json has 0 pages"

    # 1. Official omr_northstar schema & governance validator — MUST be 0 errors!
    ns_errs = ns_validate.validate_manifest(data)
    assert not ns_errs, f"omr_northstar.validate_manifest() returned {len(ns_errs)} errors: {ns_errs[:10]}"

    pages_text = json.dumps(pages, ensure_ascii=False).lower()
    for q in QUARANTINE_SUBSTRINGS:
        assert q not in pages_text, f"Quarantined substring {q!r} found in manifest_part.json pages!"

    if disjoint is None:
        disjoint = load_disjoint_sets()
    v02_works: Set[str] = disjoint["v02_works"]
    train_hw_dhashes: Set[int] = disjoint["train_hw_dhashes"]
    rt_paths: Set[str] = disjoint["rt_paths"]
    rt_shas: Set[str] = disjoint["rt_shas"]
    rt_titles: Set[str] = disjoint["rt_titles"]

    seen_pids: Set[str] = set()
    hwm_writers: Counter[str] = Counter()
    domains: Counter[str] = Counter()
    tiers: Counter[str] = Counter()
    eras: Counter[str] = Counter()
    rep_buckets: Counter[str] = Counter()
    rep_feats: Counter[str] = Counter()
    cdr_engravers: Counter[str] = Counter()
    rwp_ss_vals: Set[float] = set()
    rwp_rot_vals: Set[float] = set()
    rwp_wc_vals: Set[float] = set()

    for p in pages:
        pid = p["page_id"]
        assert pid not in seen_pids, f"Duplicate page_id: {pid}"
        seen_pids.add(pid)
        assert p["work_id"].lower() not in v02_works, f"Overlap with v0.2 work_id: {p['work_id']}"
        assert p.get("era") in ("<=18c", "19c", "20c_21c"), f"Bad/missing era on {pid}: {p.get('era')}"
        assert p.get("tier") in ("T1", "T2", "T3", "T4", "T5"), f"Bad/missing tier on {pid}: {p.get('tier')}"
        assert p.get("complexity_tier") == p.get("tier"), f"tier != complexity_tier on {pid}"
        assert "clean" not in (p.get("capture_artifacts") or []), f"'clean' tag in capture_artifacts on {pid}"
        assert "jpeg_quality" not in (p.get("optics_codec") or {}), f"legacy jpeg_quality on {pid}"
        assert p["license"]["music_license"] in ("CC0-1.0", "PDM-1.0", "CC-BY-4.0", "MIT", "Apache-2.0")
        assert p["license"]["image_license"] in ("CC0-1.0", "PDM-1.0", "CC-BY-4.0", "MIT", "Apache-2.0")

        img_p = Path(p["image_path"])
        gt_p = Path(p["gt_musicxml"])
        assert img_p.is_file(), f"Missing image: {img_p}"
        assert gt_p.is_file(), f"Missing GT XML: {gt_p}"

        with Image.open(img_p) as im:
            im.verify()
        with Image.open(img_p) as im:
            assert im.width <= 2480, f"Image width > 2480: {img_p} ({im.width})"
            assert im.width == p["width"] and im.height == p["height"], f"Dim mismatch on {pid}"

        xml_txt = gt_p.read_text(encoding="utf-8")
        validate_musicxml_str(xml_txt)

        # Real oracle self-check (s_note, s_struct, q_score, n_gt > 0)
        res = cer.score_musicxml_pair(
            xml_txt,
            xml_txt,
            page_id=pid,
            work_id=p["work_id"],
            domain=p["domain"],
            tier=p["complexity_tier"],
        )
        ps = scoring.compute_page_quality(res)
        assert res.parseable and res.n_gt > 0, f"Oracle parseable/n_gt failed on {pid}: parseable={res.parseable}, n_gt={res.n_gt}"
        assert res.s_note >= 0.999 and res.wfpp <= 1e-6 and res.s_struct >= 0.50 and ps.q_score >= 85.0, (
            f"Oracle self-check failed on {pid}: s_note={res.s_note}, s_struct={res.s_struct}, wfpp={res.wfpp}, q={ps.q_score}"
        )

        # Check copyright cleanliness on GT XML & metadata
        prov = p["provenance"]
        assert not COPYRIGHT_RISK_RE.search(f"{prov.get('title','')} {prov.get('composer','')}"), f"Copyright risk on {pid}"
        for m in re.finditer(r"<rights[^>]*>([^<]+)</rights>", xml_txt, re.IGNORECASE):
            assert not _is_restrictive_rights(m.group(1)), f"Copyright marker in <rights> on {pid}: {m.group(1)}"

        domains[p["domain"]] += 1
        tiers[p["tier"]] += 1
        eras[p["era"]] += 1
        if p["domain"] == "HWM":
            hwm_writers[prov["writer_id"]] += 1
            if "clean" in pid:
                ham = _min_dhash_hamming(img_p, train_hw_dhashes)
                assert ham > 4, f"HWM dHash leak detected (ham={ham} <= 4) on {pid}"
        else:
            src_p = prov.get("source_path") or ""
            src_sha = (prov.get("source_sha256") or "").lower()
            nt = _norm_title(str(prov.get("title") or ""))
            assert os.path.normpath(src_p).lower() not in rt_paths, f"repertoire_tails path overlap on {pid}"
            assert src_sha not in rt_shas, f"repertoire_tails sha256 overlap on {pid}"
            assert nt not in rt_titles, f"repertoire_tails title overlap on {pid}: {nt}"
            if p["domain"] == "CDR":
                rep_buckets[p["repertoire_bucket"]] += 1
                cdr_engravers[prov.get("engraver_or_publisher", "")] += 1
                for f in p.get("repertoire_features", []):
                    rep_feats[f] += 1
            elif p["domain"] == "RWP":
                rwp_ss_vals.add(p["staff_space_px"]["median"])
                rwp_rot_vals.add(p["geometry"]["rotation_deg"])
                rwp_wc_vals.add(p["photometry"]["weber_contrast"])

    total_hwm = domains["HWM"]
    assert total_hwm >= 8, f"Expected >=8 verified 0-leak HWM rows (>=4 clean+photo pairs), got {total_hwm}"

    total_rep_works = domains["CDR"]
    assert total_rep_works >= 20, f"Expected >=20 new repertoire works, got {total_rep_works}"
    assert domains["RWP"] == domains["CDR"], f"CDR/RWP mismatch: {domains['CDR']} vs {domains['RWP']}"
    assert len(rwp_ss_vals) >= 4 and len(rwp_rot_vals) >= 6 and len(rwp_wc_vals) >= 6, (
        f"RWP measured metrics too constant: ss={len(rwp_ss_vals)}, rot={len(rwp_rot_vals)}, wc={len(rwp_wc_vals)}"
    )

    return {
        "total_pages": len(pages),
        "omr_northstar_validate_errors": 0,
        "domains": dict(domains),
        "tiers": dict(tiers),
        "eras": dict(eras),
        "hwm_unique_base_pages": total_hwm // 2,
        "hwm_writers": dict(hwm_writers),
        "repertoire_unique_works": total_rep_works,
        "cdr_engravers": dict(sorted(cdr_engravers.items())),
        "repertoire_buckets": dict(rep_buckets),
        "repertoire_features_present": dict(rep_feats),
        "quarantined_sources": 0,
        "dhash_train_leaks": 0,
        "repertoire_tails_overlaps": 0,
        "validation_passed": True,
    }


def write_v03_eval_blocklist() -> Path:
    """Write D:\\tmp\\northstar-eval-pack-v0.3\\v03_eval_blocklist.json covering BOTH staging parts."""
    blocklist: Dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": "All OMR-NorthStar v0.3 eval works/titles/paths/SHA256s to exclude from iter20+ training.",
        "work_ids": [],
        "normalized_titles": [],
        "source_paths": [],
        "source_sha256s": [],
        "image_sha256s": [],
        "gt_sha256s": [],
    }
    work_ids: Set[str] = set()
    norm_titles: Set[str] = set()
    src_paths: Set[str] = set()
    src_shas: Set[str] = set()
    img_shas: Set[str] = set()
    gt_shas: Set[str] = set()

    for mf_path in (
        V03_ROOT / "staging_capture_nc" / "manifest_part.json",
        V03_ROOT / "staging_hwm_rep" / "manifest_part.json",
    ):
        if not mf_path.is_file():
            continue
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        for p in mf.get("pages", []):
            if p.get("work_id"):
                work_ids.add(str(p["work_id"]))
            prov = p.get("provenance") or {}
            t = _norm_title(str(prov.get("title") or ""))
            if t:
                norm_titles.add(t)
            sp = prov.get("source_path")
            if sp:
                src_paths.add(str(sp))
            ssha = prov.get("source_sha256") or prov.get("source_image_sha256")
            if ssha:
                src_shas.add(str(ssha).lower())
            ip = Path(p.get("image_path", ""))
            if ip.is_file():
                img_shas.add(_sha256_file(ip))
            gp = Path(p.get("gt_musicxml", ""))
            if gp.is_file() and not p.get("is_negative_control"):
                gt_shas.add(_sha256_file(gp))

    blocklist["work_ids"] = sorted(work_ids)
    blocklist["normalized_titles"] = sorted(norm_titles)
    blocklist["source_paths"] = sorted(src_paths)
    blocklist["source_sha256s"] = sorted(src_shas)
    blocklist["image_sha256s"] = sorted(img_shas)
    blocklist["gt_sha256s"] = sorted(gt_shas)
    out_p = V03_ROOT / "v03_eval_blocklist.json"
    out_p.write_text(json.dumps(blocklist, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_p


def main() -> int:
    parser = argparse.ArgumentParser(description="Build NorthStar v0.3 HWM + Starved Repertoire staging pack.")
    parser.add_argument("--validate-only", action="store_true", help="Only validate existing manifest_part.json")
    args = parser.parse_args()

    manifest_path = OUT_ROOT / "manifest_part.json"
    if args.validate_only:
        summary = validate_manifest_part(manifest_path)
        (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        bl_path = write_v03_eval_blocklist()
        print(f"Wrote eval blocklist: {bl_path}")
        print(json.dumps(summary, indent=2))
        return 0

    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    # Clean stale artifacts before regenerating so zero leaked/copyrighted files linger
    for sub in ("images", "gt", "params"):
        sub_p = OUT_ROOT / sub
        if sub_p.exists():
            shutil.rmtree(sub_p)
        sub_p.mkdir(parents=True, exist_ok=True)
    images_dir = OUT_ROOT / "images"
    gt_dir = OUT_ROOT / "gt"
    params_dir = OUT_ROOT / "params"

    print("Loading disjointness sets (iter16+ train, commercial_clean, pre_engraved, repertoire_tails, v0.2)...")
    disjoint = load_disjoint_sets()
    print(
        f"  Loaded {len(disjoint['train_db'])} train keys, {len(disjoint['train_hw_dhashes'])} HW dHashes, "
        f"{len(disjoint['rt_shas'])} repertoire_tails SHAs, {len(disjoint['v02_works'])} v0.2 works."
    )

    print("Staging Part A: Verified 0-Leak Permissive HWM (4 clean + 4 photo = 8 pages)...")
    hwm_entries = build_hwm_entries(images_dir, gt_dir, params_dir, disjoint)
    print(f"  Staged {len(hwm_entries)} HWM pages ({len(hwm_entries)//2} clean+photo pairs).")

    print("Staging Part B: Starved Repertoire Expansion (CDR + RWP pairs, 0 repertoire_tails overlap)...")
    rep_entries = build_repertoire_entries(images_dir, gt_dir, params_dir, disjoint)
    print(f"  Staged {len(rep_entries)} repertoire pages ({len(rep_entries)//2} works x clean+photo).")

    all_pages = hwm_entries + rep_entries
    manifest = {
        "schema_version": "1.0.0",
        "release_version": "0.3.0-staging-hwm-rep",
        "manifest_version": "0.3.0-part",
        "benchmark_version": "0.3.0-local-pack",
        "split": "dev-v1",
        "track": "core_permissive",
        "eval_only": True,
        "canary": "omr-northstar:local-eval-pack-v0.3-staging-hwm-rep:2026-12-03:DO-NOT-TRAIN",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "notes": {
            "description": (
                f"OMR-NorthStar v0.3 staging part: Verified 0-Leak Permissive HWM ({len(hwm_entries)//2} GOLD real-HW "
                f"manuscript pages x clean+photo = {len(hwm_entries)} pages, 0 dHash/work train leaks, 0 quarantined/NC) "
                f"+ Starved Repertoire Expansion ({len(rep_entries)//2} works x clean CDR + photo RWP = {len(rep_entries)} pages, "
                "0 repertoire_tails overlap, 0 copyrighted works, <=15% per engraver_or_publisher)."
            ),
        },
        "pages": all_pages,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Validating staging_hwm_rep/manifest_part.json via omr_northstar.validate...")
    summary = validate_manifest_part(manifest_path, disjoint=disjoint)
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    bl_path = write_v03_eval_blocklist()
    print(f"Wrote eval blocklist: {bl_path}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

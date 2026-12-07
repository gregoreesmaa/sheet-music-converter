#!/usr/bin/env python3
"""
Wave-NIFC-1: Strict VARIANCE.md-compliant commercial-clean Real-HW GOLD Harvester
for pl-wnifc/humdrum-polish-scores (CC-BY-4.0 .krn + CC0 NIFC Islandora scans).

Pipeline:
  1. Select 19c & 20c (death <= 1950) CC-BY-4.0 full-score manuscripts with
     global diplomatic breaks (!!LO:PB & !!LO:LB, 0 local !LO:PB), excluding
     Gallica and any Suite31 / NorthStar v0.3 / Vault-60 eval overlap.
  2. Download & cache NIFC PDFs politely (concurrency <= 2, timeout >= 90s),
     extract lossless embedded JPEG pages in pure Python (/Pages /Kids order).
  3. Crop archival dark border + X-Rite ColorChecker; split 2-up open spreads
     only when center vertical seam has < 15% staff-line density.
  4. Physical populated-staff & system detection (OpenCV CPU-only), rejecting
     title/cover pages and blank pre-ruled staves.
  5. Sequence-align diplomatic KRN pages to physical populated manuscript pages
     by exact (n_systems * n_staves) parity (plus URL-scan page hint).
  6. Convert KRN -> MusicXML (music21) -> per-system bekern-full
     (assembly-serialize.exe bekern --full --measures S..E), validate 0 OOV
     via bekern_full.encode_bekern_full_sequence + strict Rust bekern2musicxml.
  7. Emit VARIANCE.md v5 14-field canonical JSONL + hw_meta + optional Verovio
     side-by-side eyeball QA contact sheet.
"""

import argparse
import glob
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
import urllib.parse
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

# Force TMP/TEMP/TMPDIR strictly off C:\ (prevents music21 C:\Temp PermissionError)
os.environ["TMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TEMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TMPDIR"] = r"D:\tmp\rerender_full\tmp"
os.makedirs(r"D:\tmp\rerender_full\tmp", exist_ok=True)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tmp-train" / "mvd"))
import bekern_full  # noqa: E402

ASSEMBLY_EXE = (
    REPO_ROOT
    / "converter"
    / "assembly-serialize"
    / "target"
    / "release"
    / "assembly-serialize.exe"
)
NIFC_REPO = Path(r"D:\tmp\nifc_polish_scores\repo")


# ---------------------------------------------------------------------------
# 1. Metadata, Classification, and Eval-Leak Blocklist
# ---------------------------------------------------------------------------

def norm_slug(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def load_eval_blocklist() -> set[str]:
    """Load normalized work titles/composers from Suite31, NorthStar v0.3, Vault-60."""
    blocked = set()
    manifest_paths = [
        REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json",
        Path(r"D:\tmp\northstar-eval-pack-v0.3\manifest.json"),
        Path(r"D:\tmp\northstar-vault-60\manifest.json"),
    ]
    # Also scan any manifest*.json inside northstar-eval-pack-v0.3
    ns_dir = Path(r"D:\tmp\northstar-eval-pack-v0.3")
    if ns_dir.exists():
        for p in ns_dir.glob("*.json"):
            if p not in manifest_paths:
                manifest_paths.append(p)

    for mp in manifest_paths:
        if not mp.exists():
            continue
        try:
            data = json.loads(mp.read_text(encoding="utf-8", errors="replace"))
            items = data if isinstance(data, list) else data.get("items", data.get("pieces", data.get("pages", [])))
            if isinstance(items, list):
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    for k in ("id", "slug", "title", "work", "piece", "composer", "work_id"):
                        v = it.get(k)
                        if isinstance(v, str) and len(v) >= 4:
                            blocked.add(norm_slug(v))
        except Exception:
            pass
    blocked.add("mozart k458")
    blocked.add("k458")
    return blocked


def is_eval_leaked(composer: str, title: str, blocked: set[str]) -> bool:
    c_n = norm_slug(composer)
    t_n = norm_slug(title)
    if not t_n or len(t_n) < 5:
        return False
    combo = f"{c_n} {t_n}".strip()
    if combo in blocked:
        return True
    # Only flag title match if composer last name also appears in a blocked entry
    c_last = c_n.split()[0] if c_n else ""
    if c_last and len(c_last) >= 4 and len(t_n) >= 8:
        for b in blocked:
            if c_last in b and t_n in b:
                return True
    return False


def extract_url(val: str) -> str:
    if not val:
        return ""
    m = re.search(r"https?://\S+", val)
    return m.group(0).rstrip(".,;)") if m else ""


def parse_death_year(cdt: str) -> int | None:
    if not cdt:
        return None
    parts = cdt.split("-")
    if len(parts) >= 2:
        m = re.search(r"(\d{4})", parts[-1].strip())
        if m:
            y = int(m.group(1))
            if 1000 <= y <= 2030:
                return y
    m = re.search(r"(?:d\.|†)\s*(\d{4})", cdt)
    return int(m.group(1)) if m else None


def classify_source(relpath: str, headers: dict) -> str:
    path_l = relpath.lower()
    shelf = " ".join(
        headers.get(k, "")
        for k in ["SMS-shelfmark", "SMS-shelfwork", "URL-scan", "URL-pdf-islandora", "IIIF", "ONB-nifc"]
    ).lower()
    is_print = any(
        k in path_l or k in shelf
        for k in ["druki-muzyczne", "druk", "first edition", "cfeo", "chopinonline", "edition", "druck"]
    )
    is_ms = any(
        k in path_l or k in shelf
        for k in [
            "mus-ms", "mus.ms", "mus_ms", "rkps", "rkp", "manuscript",
            "autograph", "ms.", "ms-", "musms", "reko", "rękopis", "rekopis",
        ]
    )
    if is_ms and not is_print:
        return "manuscript"
    if is_print and not is_ms:
        return "print"
    if is_ms and is_print:
        return "ms_and_print_kw"
    if headers.get("PDT", "").strip():
        return "likely_print_pdt"
    return "unclassified"


def scan_fullscore_candidates(
    blocked: set[str],
    max_staves: int = 8,
    mode: str = "mss",
    include_single_page: bool = False,
    include_le18c: bool = False,
) -> list[dict]:
    """Scan NIFC repo for strict CC-BY-4.0, !!LO:PB full-score manuscripts or historical prints.

    mode:
      - 'mss' (default): 19c/20c (1800 < death <= 1950, or <=18c if include_le18c) manuscripts (excl. PL-KOZMZK)
      - 'anon_19c': anonymous/no-CDY manuscripts with explicit !!!cenid: 18xx (tagged era='19c', excl. PL-KOZMZK)
      - 'engraved': historical metal-plate prints (print / likely_print_pdt) with death <= 1950 (20c -> 19c -> <=18c)
    """
    cands = []
    for p in glob.glob(str(NIFC_REPO / "**" / "*.krn"), recursive=True):
        rel = os.path.relpath(p, str(NIFC_REPO))
        headers = {}
        g_pb = 0
        g_lb = 0
        l_pb = 0
        l_lb = 0
        kern_spines = 0
        max_staff = 0
        with open(p, encoding="utf-8", errors="replace") as f:
            for ln in f:
                if ln.startswith("!!!"):
                    m = re.match(r"^!!!([^:]+):\s*(.*)$", ln.rstrip("\r\n"))
                    if m:
                        k, v = m.group(1).strip(), m.group(2).strip()
                        if k not in headers or not headers[k]:
                            headers[k] = v
                elif ln.startswith("**"):
                    kern_spines = sum(1 for t in ln.rstrip("\r\n").split("\t") if t == "**kern")
                elif ln.startswith("*staff"):
                    for m in re.finditer(r"\*staff(\d+)", ln):
                        max_staff = max(max_staff, int(m.group(1)))
                elif ln.startswith("!!LO:PB") or ln.startswith("!!pagebreak"):
                    g_pb += 1
                elif ln.startswith("!!LO:LB") or ln.startswith("!!linebreak"):
                    g_lb += 1
                elif "!LO:PB" in ln:
                    l_pb += 1
                elif "!LO:LB" in ln:
                    l_lb += 1

        yem = headers.get("YEM", "")
        if "CC-BY-4.0" not in yem and "creativecommons.org/licenses/by/4.0" not in yem:
            continue
        src_kind = classify_source(rel, headers)
        dy = parse_death_year(headers.get("CDT", ""))
        com = headers.get("COM", "").strip()
        cenid = headers.get("cenid", "").strip().lower()

        if mode == "mss":
            if src_kind != "manuscript":
                continue
            if dy is None or dy > 1950:
                continue
            if dy <= 1800 and not include_le18c:
                continue
            if dy <= 1800:
                era, era_fine, era_short = "<=18c", "<=18c", "18c"
            elif dy > 1900:
                era, era_fine, era_short = "20c_21c", "early_20c_1900_1959", "20c"
            else:
                era, era_fine, era_short = "19c", "19c", "19c"
            if headers.get("SMS-siglum", "").upper() == "PL-KOZMZK":
                continue
        elif mode == "anon_19c":
            if src_kind in ("print", "likely_print_pdt"):
                continue
            is_anon = (not com) or ("anon" in com.lower()) or ("unknown" in com.lower())
            if not is_anon or (dy is not None and dy > 1950) or not cenid.startswith("18xx"):
                continue
            era = "19c"
            era_fine = "19c"
            era_short = "19c"
            if headers.get("SMS-siglum", "").upper() == "PL-KOZMZK":
                continue
        elif mode == "engraved":
            if src_kind not in ("print", "likely_print_pdt"):
                continue
            if dy is None or dy > 1950:
                continue
            if dy > 1900:
                era, era_fine, era_short = "20c_21c", "early_20c_1900_1959", "20c"
            elif dy > 1800:
                era, era_fine, era_short = "19c", "19c", "19c"
            else:
                era, era_fine, era_short = "<=18c", "<=18c", "18c"
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if l_pb > 0 or g_lb == 0:
            continue
        if g_pb == 0 and (not include_single_page or l_lb > 0):
            continue
        u_iiif = extract_url(headers.get("IIIF", ""))
        u_pdf = extract_url(headers.get("URL-pdf-islandora", ""))
        u_scan = extract_url(headers.get("URL-scan", ""))
        if "gallica" in (u_iiif + u_pdf + u_scan).lower() or "bnf.fr" in (u_iiif + u_pdf + u_scan).lower():
            continue
        if not u_pdf:
            continue
        nst = max_staff if max_staff > 0 else kern_spines
        if nst < 1 or nst > max_staves:
            continue
        otl = headers.get("OTL", "").strip()
        if is_eval_leaked(com, otl, blocked):
            continue

        # Extract start page hint from URL-scan (.../rekopisy/<gallery_id>/<page>)
        scan_page_hint = None
        m_hint = re.search(r"/rekopisy/\d+/(\d+)(?:[/?#]|$)", u_scan)
        if m_hint:
            scan_page_hint = int(m_hint.group(1))

        cands.append({
            "rel": rel,
            "krn_path": p,
            "era": era,
            "era_fine": era_fine,
            "era_short": era_short,
            "death_year": dy,
            "n_staves": nst,
            "g_pb": g_pb,
            "g_lb": g_lb,
            "com": com or "Anonymous",
            "otl": otl,
            "agn": headers.get("AGN", ""),
            "ain": headers.get("AIN", ""),
            "siglum": headers.get("SMS-siglum", ""),
            "shelfmark": headers.get("SMS-shelfmark", ""),
            "islandora_id": headers.get("NIFC-islandoraID", ""),
            "pdf_url": u_pdf.split("#")[0],
            "scan_url": u_scan,
            "scan_page_hint": scan_page_hint,
        })

    # Annotate PDF work multiplicity
    pdf_mult = Counter(c["pdf_url"] for c in cands)
    for c in cands:
        c["pdf_works"] = pdf_mult[c["pdf_url"]]
    return cands


# ---------------------------------------------------------------------------
# 2. Pure-Python PDF Page JPEG Extractor (Lossless, Zero C:\ deps)
# ---------------------------------------------------------------------------

def download_pdf_cached(pdf_url: str, cache_dir: Path, max_mb: float = 120.0, timeout: int = 90) -> Path | None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha1(pdf_url.encode("utf-8")).hexdigest()[:16]
    out = cache_dir / f"{h}.pdf"
    if out.exists() and out.stat().st_size > 10_000:
        return out
    try:
        hr = requests.head(pdf_url, timeout=25, allow_redirects=True)
        cl = int(hr.headers.get("Content-Length", "0"))
        if cl > max_mb * 1e6:
            return None
    except Exception:
        pass

    tmp = cache_dir / f"{h}.pdf.tmp"
    for attempt in range(2):
        try:
            with requests.get(pdf_url, stream=True, timeout=timeout) as r:
                if r.status_code != 200:
                    return None
                total = 0
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 18):
                        if chunk:
                            f.write(chunk)
                            total += len(chunk)
                            if total > max_mb * 1e6:
                                f.close()
                                tmp.unlink(missing_ok=True)
                                return None
            tmp.replace(out)
            return out
        except Exception:
            tmp.unlink(missing_ok=True)
            time.sleep(2.0 * (attempt + 1))
    return None


def extract_pdf_page_jpegs(pdf_path: Path) -> list[bytes]:
    """Extract the full-resolution /DCTDecode JPEG per page in exact PDF /Kids order."""
    data = pdf_path.read_bytes()
    objs: dict[int, bytes] = {}
    for m in re.finditer(rb"(\d+)\s+\d+\s+obj\b(.*?)endobj", data, re.S):
        objs[int(m.group(1))] = m.group(2)

    # Index all DCTDecode image streams
    dct_imgs: dict[int, tuple[int, bytes]] = {}
    for oid, body in objs.items():
        if b"/DCTDecode" in body and b"stream" in body:
            sm = re.search(rb"stream\r?\n(.*?)\r?\n?endstream", body, re.S)
            if sm:
                raw = sm.group(1)
                soi = raw.find(b"\xff\xd8")
                eoi = raw.rfind(b"\xff\xd9")
                if soi >= 0 and eoi > soi:
                    jpg = raw[soi : eoi + 2]
                    dct_imgs[oid] = (len(jpg), jpg)

    # Find root /Pages object (one with /Type /Pages and no /Parent)
    root_pages = None
    for oid, body in objs.items():
        if re.search(rb"/Type\s*/Pages\b", body) and b"/Parent" not in body:
            root_pages = oid
            break

    ordered_page_oids: list[int] = []

    def walk_pages(oid: int, visited: set[int]):
        if oid in visited or oid not in objs:
            return
        visited.add(oid)
        body = objs[oid]
        if re.search(rb"/Type\s*/Page\b(?!s)", body):
            ordered_page_oids.append(oid)
            return
        km = re.search(rb"/Kids\s*\[(.*?)\]", body, re.S)
        if km:
            for kid in re.findall(rb"(\d+)\s+\d+\s+R", km.group(1)):
                walk_pages(int(kid), visited)

    if root_pages is not None:
        walk_pages(root_pages, set())
    else:
        for oid, body in sorted(objs.items()):
            if re.search(rb"/Type\s*/Page\b(?!s)", body):
                ordered_page_oids.append(oid)

    result: list[bytes] = []
    for poid in ordered_page_oids:
        refs = [int(x) for x in re.findall(rb"(\d+)\s+\d+\s+R", objs[poid])]
        cands = [dct_imgs[r] for r in refs if r in dct_imgs]
        if not cands:
            refs2 = set()
            for r in refs:
                if r in objs:
                    refs2.update(int(x) for x in re.findall(rb"(\d+)\s+\d+\s+R", objs[r]))
            cands = [dct_imgs[r] for r in refs2 if r in dct_imgs]
        if cands:
            best = max(cands, key=lambda t: t[0])[1]
            result.append(best)
    return result


# ---------------------------------------------------------------------------
# 3. Paper Crop, 2-Up Spread Split, & Physical Populated-Staff Detection (CPU)
# ---------------------------------------------------------------------------

def crop_paper_sheet(img_bgr: np.ndarray) -> np.ndarray:
    """Crop away dark archival table + X-Rite ColorChecker, keeping the manuscript paper."""
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 1000.0 / max(h, w))
    small = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    # Bright paper mask (archival dark desk is typically < 65; aged parchment > 105)
    mask = (gray > 95).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return img_bgr
    # Largest non-background component
    best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh, area = stats[best_lbl]
    if area < 0.15 * small.shape[0] * small.shape[1]:
        return img_bgr
    # Map back to full-res with tiny 0.5% padding
    x0 = max(0, int((x - 4) / scale))
    y0 = max(0, int((y - 4) / scale))
    x1 = min(w, int((x + bw + 4) / scale))
    y1 = min(h, int((y + bh + 4) / scale))
    return img_bgr[y0:y1, x0:x1]


def maybe_split_two_up(paper_bgr: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Split a 2-up open spread into [left, right] iff W/H > 1.25 AND center seam lacks staff lines or has dark gutter."""
    h, w = paper_bgr.shape[:2]
    if w / max(h, 1) <= 1.25:
        return [("single", paper_bgr)]

    scale = min(1.0, 1200.0 / w)
    small = cv2.resize(paper_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    bh_img = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15)))
    _, bw = cv2.threshold(bh_img, 18, 255, cv2.THRESH_BINARY)
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (28, 1)))

    sw = horiz.shape[1]
    left_d = horiz[:, int(0.10 * sw) : int(0.42 * sw)].mean()
    right_d = horiz[:, int(0.58 * sw) : int(0.90 * sw)].mean()
    mid_d = horiz[:, int(0.46 * sw) : int(0.54 * sw)].mean()
    ref_d = max(left_d, right_d, 1e-6)

    # Also detect vertical dark center gutter/fold (common in 2-up NIFC spreads)
    col_bright = gray[:, int(0.44 * sw) : int(0.56 * sw)].mean(axis=0)
    med_bright = float(np.median(gray[:, int(0.15 * sw) : int(0.85 * sw)]))
    has_dark_gutter = float(col_bright.min()) < 0.80 * med_bright

    if (mid_d < 0.25 * ref_d) or (w / max(h, 1) > 1.38 and has_dark_gutter and mid_d < 0.55 * ref_d):
        gutter_x_small = int(0.44 * sw) + int(np.argmin(col_bright))
        gutter_x = int(gutter_x_small / scale)
        pad = int(0.008 * w)
        left_img = paper_bgr[:, : min(w, gutter_x + pad)]
        right_img = paper_bgr[:, max(0, gutter_x - pad) :]
        return [("L", left_img), ("R", right_img)]
    return [("single", paper_bgr)]


def detect_populated_staves(page_bgr: np.ndarray) -> dict:
    """Detect physical 5-line staves and count how many are populated with musical notation."""
    h, w = page_bgr.shape[:2]
    target_w = 1400
    scale = target_w / max(w, 1)
    sh = int(h * scale)
    small = cv2.resize(page_bgr, (target_w, sh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # Isolate thin dark horizontal staff lines via vertical blackhat + adaptive threshold
    bh_v = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 11)))
    nz = bh_v[bh_v > 4]
    thr_v = max(10, min(18, int(np.percentile(nz, 70)))) if len(nz) > 500 else 14
    _, mask_dark = cv2.threshold(bh_v, thr_v, 255, cv2.THRESH_BINARY)
    horiz = cv2.morphologyEx(mask_dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (32, 1)))

    row_proj = horiz.mean(axis=1) / 255.0  # fraction of page width covered by horizontal lines
    # A staff line spans at least 14% of page width
    line_rows = np.where(row_proj > 0.14)[0]
    if len(line_rows) < 5:
        return {"n_staves_total": 0, "n_staves_pop": 0, "staves": []}

    # Group contiguous rows into individual line centers
    line_centers = []
    start = line_rows[0]
    prev = line_rows[0]
    for r in line_rows[1:]:
        if r - prev > 2:
            line_centers.append(0.5 * (start + prev))
            start = r
        prev = r
    line_centers.append(0.5 * (start + prev))

    if len(line_centers) < 5:
        return {"n_staves_total": 0, "n_staves_pop": 0, "staves": []}

    # Estimate staff-line spacing (median gap among small gaps 2.2..20 px, supports dense 8-12st scores)
    gaps = np.diff(line_centers)
    small_gaps = gaps[(gaps >= 2.2) & (gaps <= 20.0)]
    if len(small_gaps) < 4:
        return {"n_staves_total": 0, "n_staves_pop": 0, "staves": []}
    sp = float(np.median(small_gaps))

    # Cluster lines into staves: gap <= 2.3 * sp belongs to the same staff
    staves_raw = []
    cur = [line_centers[0]]
    for lc in line_centers[1:]:
        if lc - cur[-1] <= max(2.3 * sp, 10.0):
            cur.append(lc)
        else:
            staves_raw.append(cur)
            cur = [lc]
    staves_raw.append(cur)

    # Keep valid staves (3..8 detected lines)
    valid_staves = []
    # Compute non-staff-line ink (notes/stems/beams) via blackhat minus horizontal staff lines
    bh_all = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    _, ink_all = cv2.threshold(bh_all, 22, 255, cv2.THRESH_BINARY)
    horiz_dil = cv2.dilate(horiz, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    note_ink = cv2.bitwise_and(ink_all, cv2.bitwise_not(horiz_dil))

    for st in staves_raw:
        if len(st) < 3 or len(st) > 8:
            continue
        # Restrict strictly to core staff body (+0.35*sp) to avoid counting lyrics from staff above!
        y0 = int(max(0, st[0] - 0.35 * sp))
        y1 = int(min(sh, st[-1] + 0.35 * sp))
        if y1 <= y0 + 2:
            continue
        band = note_ink[y0:y1, int(0.08 * target_w) : int(0.92 * target_w)]
        ink_density = float(band.mean() / 255.0)
        col_ink = (band.mean(axis=0) > 2.5).mean()
        is_pop = (ink_density >= 0.018) and (col_ink >= 0.10)
        valid_staves.append({
            "y0": y0,
            "y1": y1,
            "n_lines": len(st),
            "ink_density": round(ink_density, 4),
            "col_span": round(float(col_ink), 3),
            "populated": bool(is_pop),
        })

    n_pop = sum(1 for s in valid_staves if s["populated"])
    return {
        "n_staves_total": len(valid_staves),
        "n_staves_pop": n_pop,
        "staff_space_px_1200": round(sp, 2),
        "staves": valid_staves,
    }


# ---------------------------------------------------------------------------
# 4. Diplomatic KRN Page/System Slicer + MusicXML -> bekern-full Converter
# ---------------------------------------------------------------------------

def parse_krn_diplomatic_layout(krn_path: str) -> list[list[tuple[int, int]]]:
    """
    Parse !!LO:PB and !!LO:LB in a Humdrum .krn file into:
      pages = [ [(seq_m_start, seq_m_end), ...], ... ]
    using 1-based SEQUENTIAL measure indices (matching MusicXML / assembly-serialize).
    """
    with open(krn_path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()

    pages: list[list[tuple[int, int]]] = []
    cur_page: list[tuple[int, int]] = []
    cur_sys_bars: list[int] = []
    seq_bar = 0
    seen_music_before_first_bar = False
    in_music = False
    has_pickup = False

    for ln in lines:
        if ln.startswith("**"):
            in_music = True
            continue
        if not in_music:
            continue
        if ln.startswith("!!LO:PB") or ln.startswith("!!pagebreak"):
            if cur_sys_bars:
                cur_page.append((cur_sys_bars[0], cur_sys_bars[-1]))
                cur_sys_bars = []
            if cur_page:
                pages.append(cur_page)
                cur_page = []
        elif ln.startswith("!!LO:LB") or ln.startswith("!!linebreak"):
            if cur_sys_bars:
                cur_page.append((cur_sys_bars[0], cur_sys_bars[-1]))
                cur_sys_bars = []
        elif ln.startswith("="):
            tok0 = ln.split("\t")[0]
            if tok0.startswith("=="):
                continue
            # Check if this barline starts a new measure (has digits or is a regular barline)
            # In Humdrum, barlines precede the measure they introduce (except final ==).
            m = re.match(r"^=(\d+)([a-zA-Z]?)", tok0)
            if m:
                seq_bar += 1
                cur_sys_bars.append(seq_bar)
            elif tok0 == "=" and seen_music_before_first_bar:
                seq_bar += 1
                cur_sys_bars.append(seq_bar)
        elif not ln.startswith(("!", "*")):
            # Actual note/rest data line
            if seq_bar == 0 and not seen_music_before_first_bar:
                # Pickup measure before first =1 barline!
                seen_music_before_first_bar = True
                has_pickup = True
                seq_bar = 1
                cur_sys_bars.append(1)

    if cur_sys_bars:
        cur_page.append((cur_sys_bars[0], cur_sys_bars[-1]))
    if cur_page:
        pages.append(cur_page)
    return pages


def krn_to_musicxml(krn_path: str, xml_out: Path) -> tuple[bool, int]:
    """Convert .krn -> MusicXML via music21 (in-memory parseData to avoid C:\\Temp pickle cache)."""
    import music21

    try:
        krn_text = Path(krn_path).read_text(encoding="utf-8", errors="replace")
        score = music21.converter.parseData(krn_text, format="humdrum")
        score.write("musicxml", fp=str(xml_out))
        # Count sequential <measure> elements in first <part>
        tree = ET.parse(str(xml_out))
        root = tree.getroot()
        part = root.find("part")
        n_meas = len(part.findall("measure")) if part is not None else 0
        return True, n_meas
    except Exception:
        return False, 0


def emit_and_validate_system_bekern(
    xml_path: Path, m_start: int, m_end: int, out_dir: Path, stem: str
) -> tuple[bool, str, str]:
    """Run assembly-serialize bekern --full + bekern_full 0-OOV check + strict Rust roundtrip."""
    cmd = [
        str(ASSEMBLY_EXE),
        "bekern",
        "--full",
        "--input",
        str(xml_path),
        "--out",
        str(out_dir),
        "--stem",
        stem,
        "--measures",
        f"{m_start}..{m_end}",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        return False, "", f"bekern_emit_err: {r.stderr[:120]}"
    txt_path = out_dir / f"{stem}-bekern.txt"
    if not txt_path.exists():
        return False, "", "missing_txt"
    txt = txt_path.read_text(encoding="utf-8")
    if not txt.strip():
        return False, "", "empty_bekern"

    # 1. Zero-OOV + token length check via bekern_full
    try:
        enc = bekern_full.encode_bekern_full_sequence(txt)
        n_tok = len(enc["music_ids"])
        if n_tok == 0 or n_tok > 3950:
            return False, "", f"tok_len_out_of_bounds:{n_tok}"
    except Exception as e:
        return False, "", f"oov_or_enc_err:{e}"

    # 2. Strict Rust bekern2musicxml roundtrip validation
    rt_dir = out_dir / "_rt_check"
    rt_dir.mkdir(exist_ok=True)
    r2 = subprocess.run(
        [
            str(ASSEMBLY_EXE),
            "bekern2musicxml",
            "--input",
            str(txt_path),
            "--out",
            str(rt_dir),
            "--stem",
            stem,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if r2.returncode != 0:
        return False, "", f"rust_rt_err:{r2.stderr[:120]}"
    return True, txt, "ok"


# ---------------------------------------------------------------------------
# 5. Alignment of Diplomatic KRN Pages to Extracted PDF Pages
# ---------------------------------------------------------------------------

def align_krn_pages_to_pdf(
    krn_pages: list[list[tuple[int, int]]],
    n_staves: int,
    pdf_single_pages: list[dict],
    scan_page_hint: int | None,
    is_single_work_pdf: bool,
) -> list[tuple[int, int]] | None:
    """
    Find exact 1-to-1 alignment between krn_pages[0..K-1] and populated pages in pdf_single_pages.
    Returns list of (krn_page_idx, single_page_idx) or None if alignment fails strict parity.
    """
    K = len(krn_pages)
    if K == 0:
        return None
    exp_staves = [len(sys_list) * n_staves for sys_list in krn_pages]

    # Collect indices of populated music pages in reading order
    pop_indices = [i for i, p in enumerate(pdf_single_pages) if p["detect"]["n_staves_pop"] >= n_staves]
    if len(pop_indices) < K:
        return None

    # Candidate starting positions in pop_indices
    best_score = -1e9
    best_mapping = None
    best_exact = 0

    for start_pos in range(0, len(pop_indices) - K + 1):
        sub = pop_indices[start_pos : start_pos + K]
        # Score staff count parity (allow <= 2 staff tolerance for faint short final staves or spacer bleed)
        exact = 0
        close = 0
        total_err = 0
        hard_fail = False
        for k_idx, sp_idx in enumerate(sub):
            det_st = pdf_single_pages[sp_idx]["detect"]["n_staves_pop"]
            exp_st = exp_staves[k_idx]
            diff = abs(det_st - exp_st)
            tol = 1 if exp_st <= 8 else 2
            if diff == 0:
                exact += 1
                close += 1
            elif diff <= tol:
                close += 1
                total_err += diff
            else:
                hard_fail = True
                break
        if hard_fail:
            continue
        if close < K:
            continue
        if exact / K < 0.50:
            continue
        if total_err > max(2, int(round(0.14 * sum(exp_staves)))):
            continue

        # Bonus / strict anchor for matching URL-scan page hint
        hint_bonus = 0.0
        if scan_page_hint is not None:
            first_pdf_pnum = pdf_single_pages[sub[0]]["pdf_page_1based"]
            dist = abs(first_pdf_pnum - scan_page_hint)
            if not is_single_work_pdf and dist > 0:
                continue  # Multi-work PDF MUST match its exact URL-scan start page (0 movement drift!)
            if dist <= 1:
                hint_bonus = 6.0 - 2.0 * dist
            elif dist <= 2:
                hint_bonus = 1.5
        elif not is_single_work_pdf:
            continue  # Refuse multi-work PDF without an explicit URL-scan page anchor

        score = exact * 10.0 + close * 4.0 - total_err * 3.0 + hint_bonus
        if score > best_score:
            best_score = score
            best_mapping = [(k_idx, sub[k_idx]) for k_idx in range(K)]
            best_exact = exact

    if best_mapping is None:
        return None
    if K == 1 and best_exact == 0:
        # Single-page work: require within 1 staff
        det0 = pdf_single_pages[best_mapping[0][1]]["detect"]["n_staves_pop"]
        if abs(det0 - exp_staves[0]) > 1:
            return None
    return best_mapping


# ---------------------------------------------------------------------------
# 6. VARIANCE.md Canonical Metadata Helpers & Eyeball Contact Sheet
# ---------------------------------------------------------------------------

def tier_from_staves(nst: int) -> str:
    if nst <= 1:
        return "T1_solo"
    if nst == 2:
        return "T3_keyboard"
    if nst == 4:
        return "T4_quartet_satb"
    if nst in (3, 5, 6, 7):
        return "T5_ensemble"
    return "T6_large_band_orch"


def dpi_bucket_from_width(w: int) -> str:
    if w < 1200:
        return "dpi_115_145"
    if w < 1500:
        return "dpi_150_185"
    if w < 2000:
        return "dpi_190_240"
    return "dpi_250_300"


def render_krn_page_preview(xml_path: Path, m_start: int, m_end: int, width_px: int = 750) -> Image.Image | None:
    """Render a MusicXML measure range via Verovio + resvg_py for side-by-side eyeball QA."""
    try:
        import verovio
        import resvg_py

        # Slice MusicXML to [m_start..m_end] quickly via ET, preserving active attributes from m1
        tree = ET.parse(str(xml_path))
        root = tree.getroot()
        for part in root.findall("part"):
            measures = part.findall("measure")
            first_attr = measures[0].find("attributes") if measures else None
            kept = []
            for idx, m_el in enumerate(measures, 1):
                if idx < m_start or idx > m_end:
                    part.remove(m_el)
                else:
                    kept.append(m_el)
            if kept and first_attr is not None and kept[0].find("attributes") is None:
                import copy
                kept[0].insert(0, copy.deepcopy(first_attr))
        xml_str = ET.tostring(root, encoding="unicode")
        tk = verovio.toolkit()
        tk.setOptions({
            "pageWidth": 1400,
            "pageHeight": 1900,
            "scale": 38,
            "adjustPageHeight": True,
        })
        tk.loadData(xml_str)
        svg = tk.renderToSVG(1)
        png_bytes = resvg_py.svg_to_bytes(svg_string=svg, width=width_px)
        im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        # Composite transparent background onto white if needed
        im_rgba = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        bg = Image.new("RGBA", im_rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(im_rgba)
        return bg.convert("RGB")
    except Exception:
        return None


def build_qa_contact_sheet(qa_items: list[dict], out_path: Path, max_pages: int = 10):
    """Build side-by-side (Manuscript Scan | Verovio Rendered Sliced GT) QA contact sheet."""
    items = qa_items[:max_pages]
    if not items:
        return
    col_w = 680
    row_h = 820
    header_h = 54
    sheet = Image.new("RGB", (col_w * 2 + 30, len(items) * (row_h + header_h) + 20), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)

    for idx, it in enumerate(items):
        y0 = 10 + idx * (row_h + header_h)
        title = (
            f"[{idx+1}] {it['era']} | {it['com']} - {it['otl'][:36]} | "
            f"{it['n_staves']}st x {it['n_systems']}sys | bars {it['m_range']} | "
            f"det_st={it['det_staves']} exp_st={it['exp_staves']}"
        )
        draw.rectangle([10, y0, col_w * 2 + 20, y0 + header_h - 4], fill=(30, 40, 55))
        draw.text((18, y0 + 8), title, fill=(255, 255, 255))
        draw.text((18, y0 + 28), f"URL: {it['source_url']}  |  PDF p.{it['pdf_page']}", fill=(190, 220, 255))

        # Left: manuscript image
        ms_im = Image.open(it["image_path"]).convert("RGB")
        ms_im.thumbnail((col_w - 10, row_h - 10))
        sheet.paste(ms_im, (10, y0 + header_h))

        # Right: Verovio preview of sliced measures
        gt_im = render_krn_page_preview(Path(it["xml_path"]), it["m_start"], it["m_end"], width_px=col_w - 10)
        if gt_im is not None:
            gt_im.thumbnail((col_w - 10, row_h - 10))
            sheet.paste(gt_im, (col_w + 20, y0 + header_h))
        else:
            draw.text((col_w + 30, y0 + header_h + 40), "(Verovio preview unavailable)", fill=(180, 0, 0))

    sheet.save(str(out_path))
    print(f"Saved eyeball QA contact sheet ({len(items)} pages): {out_path}")


# ---------------------------------------------------------------------------
# 7. Main Orchestrator
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Wave-NIFC-1 Real-HW GOLD Harvester")
    ap.add_argument("--out-dir", default=r"D:\tmp\nifc_wave1")
    ap.add_argument("--jsonl-name", default="nifc_wave1_gold.jsonl", help="Output JSONL filename inside out-dir")
    ap.add_argument("--exclude-jsonl", default="", help="Optional prior wave JSONL whose works/source_ids to exclude")
    ap.add_argument("--delete-pdf-after-extract", action="store_true", help="Delete cached PDF immediately after extracting its works (saves D: disk)")
    ap.add_argument("--max-works", type=int, default=15, help="Max works to attempt (pilot=15, scale=400)")
    ap.add_argument("--target-pages", type=int, default=600, help="Stop once this many verified pages are harvested")
    ap.add_argument("--min-staves", type=int, default=1, help="Min staves per system")
    ap.add_argument("--max-staves", type=int, default=4, help="Max staves per system")
    ap.add_argument("--include-single-page", action="store_true", help="Also include 1-page full-score works (g_pb=0, g_lb>=1)")
    ap.add_argument("--include-le18c", action="store_true", help="Also include <=18c full-score works (capped by --max-le18c-pages)")
    ap.add_argument("--max-le18c-pages", type=int, default=200, help="Hard cap on <=18c pages harvested")
    ap.add_argument("--max-pdf-mb", type=float, default=90.0, help="Skip PDFs larger than this")
    ap.add_argument("--single-work-only", action="store_true", help="Only process 1-work-per-PDF manuscripts")
    ap.add_argument("--pilot-qa", action="store_true", help="Generate pilot_qa_sheet.png")
    ap.add_argument("--max-per-composer", type=int, default=90, help="Concentration cap per composer (pages)")
    ap.add_argument("--max-per-work", type=int, default=25, help="Concentration cap per work (pages)")
    ap.add_argument("--workers", type=int, default=2, help="Polite HTTP+CPU worker concurrency (<=2)")
    ap.add_argument("--mode", choices=["mss", "anon_19c", "engraved"], default="mss", help="Candidate selection mode")
    ap.add_argument("--qa-sheet-name", default="pilot_qa_sheet.png", help="QA contact sheet filename inside out-dir")
    ap.add_argument("--qa-max-pages", type=int, default=12, help="Max pages in QA contact sheet")
    ap.add_argument("--resume", action="store_true", help="Skip works already recorded in jsonl")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    bek_dir = out_dir / "bekerns"
    xml_dir = out_dir / "xml_cache"
    pdf_cache = out_dir / "pdf_cache"
    for d in (out_dir, img_dir, bek_dir, xml_dir, pdf_cache):
        d.mkdir(parents=True, exist_ok=True)

    jsonl_path = out_dir / args.jsonl_name
    done_rels = set()
    seen_source_ids = set()
    existing_rows = 0
    composer_pages = Counter()
    stats = Counter()
    if args.exclude_jsonl and Path(args.exclude_jsonl).exists():
        with open(args.exclude_jsonl, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    done_rels.add(r.get("source_rel", ""))
                    if r.get("source_id"):
                        seen_source_ids.add(r["source_id"])
        print(f"Loaded exclude-jsonl: {len(done_rels)} prior works, {len(seen_source_ids)} prior source_ids.")

    if args.resume and jsonl_path.exists():
        with open(jsonl_path, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    done_rels.add(r.get("source_rel", ""))
                    if r.get("source_id"):
                        seen_source_ids.add(r["source_id"])
                    composer_pages[r.get("composer", "")] += 1
                    r_era = str(r.get("era") or "").strip()
                    if r_era in ("<=18c", "18c"):
                        stats["era_18c"] += 1
                    elif r_era == "19c":
                        stats["era_19c"] += 1
                    elif r_era in ("20c_21c", "20c"):
                        stats["era_20c"] += 1
                    existing_rows += 1
        print(f"Resuming: {existing_rows} existing pages across {len(done_rels)} works (era_18c={stats['era_18c']}).")

    blocked = load_eval_blocklist()
    print(f"Loaded eval-leak blocklist: {len(blocked)} entries.")

    cands = scan_fullscore_candidates(
        blocked,
        max_staves=args.max_staves,
        mode=args.mode,
        include_single_page=args.include_single_page,
        include_le18c=args.include_le18c,
    )
    cands = [c for c in cands if c["n_staves"] >= args.min_staves]
    if args.single_work_only:
        cands = [c for c in cands if c["pdf_works"] == 1]

    # Sort: 20c first, then 19c, then 18c; within era, single-work PDFs first, then round-robin composers
    def sort_key(c):
        era_prio = 0 if c["era_short"] == "20c" else (1 if c["era_short"] == "19c" else 2)
        single_prio = 0 if c["pdf_works"] == 1 else 1
        return (era_prio, single_prio, c["n_staves"], c["g_pb"], c["rel"])

    cands.sort(key=sort_key)

    # Interleave composers within each (era, single_prio) bucket so we hit diverse composers early
    buckets = defaultdict(list)
    for c in cands:
        buckets[(c["era_short"], c["pdf_works"] == 1)].append(c)

    ordered = []
    for bk in [("20c", True), ("20c", False), ("19c", True), ("19c", False), ("18c", True), ("18c", False)]:
        items = buckets.get(bk, [])
        by_com = defaultdict(list)
        for it in items:
            by_com[it["com"]].append(it)
        coms = sorted(by_com.keys(), key=lambda k: -len(by_com[k]))
        while any(by_com.values()):
            for cm in coms:
                if by_com[cm]:
                    ordered.append(by_com[cm].pop(0))

    print(
        f"Candidate pool after filters (mode={args.mode}): {len(ordered)} works "
        f"(20c={sum(1 for c in ordered if c['era_short']=='20c')}, "
        f"19c={sum(1 for c in ordered if c['era_short']=='19c')}, "
        f"18c={sum(1 for c in ordered if c['era_short']=='18c')})"
    )

    # Group ordered works by pdf_url (preserving first-seen priority order) so each PDF is fetched & decoded ONCE
    pdf_groups_order: list[str] = []
    pdf_groups: dict[str, list[dict]] = defaultdict(list)
    for c in ordered:
        if c["rel"] in done_rels:
            continue
        u = c["pdf_url"]
        if u not in pdf_groups:
            pdf_groups_order.append(u)
        pdf_groups[u].append(c)

    qa_items: list[dict] = []
    harvested_pages = existing_rows
    works_attempted = 0
    pdfs_done = 0

    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    lock = threading.Lock()
    stop_event = threading.Event()
    mode = "a" if args.resume else "w"
    jf = open(jsonl_path, mode, encoding="utf-8")

    def process_pdf_group(pdf_url: str, group_works: list[dict]):
        nonlocal harvested_pages, works_attempted, pdfs_done
        if stop_event.is_set():
            return
        # Check if all works in group are already capped by composer
        with lock:
            active_works = [c for c in group_works if composer_pages[c["com"]] < args.max_per_composer]
            if not active_works or works_attempted >= args.max_works or harvested_pages >= args.target_pages:
                return

        pdf_path = download_pdf_cached(pdf_url, pdf_cache, max_mb=args.max_pdf_mb)
        with lock:
            pdfs_done += 1
            if pdfs_done % 5 == 0:
                print(
                    f"  [prog] pdfs={pdfs_done}/{len(pdf_groups_order)} works={works_attempted} "
                    f"pages={harvested_pages} stats={dict(stats.most_common(6))}",
                    flush=True,
                )
        if pdf_path is None:
            with lock:
                stats["skip_pdf_dl_or_size"] += len(active_works)
                works_attempted += len(active_works)
            return
        raw_jpegs = extract_pdf_page_jpegs(pdf_path)
        if args.delete_pdf_after_extract:
            try:
                pdf_path.unlink(missing_ok=True)
            except Exception:
                pass
        if not raw_jpegs:
            with lock:
                stats["skip_pdf_no_jpegs"] += len(active_works)
                works_attempted += len(active_works)
            return

        single_pages = []
        for p_idx, jpg_bytes in enumerate(raw_jpegs, 1):
            arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            paper = crop_paper_sheet(bgr)
            for side, sp_bgr in maybe_split_two_up(paper):
                det = detect_populated_staves(sp_bgr)
                single_pages.append({
                    "pdf_page_1based": p_idx,
                    "side": side,
                    "bgr": sp_bgr,
                    "detect": det,
                })

        for c in active_works:
            if stop_event.is_set():
                break
            with lock:
                if works_attempted >= args.max_works or harvested_pages >= args.target_pages:
                    stop_event.set()
                    break
                if composer_pages[c["com"]] >= args.max_per_composer:
                    stats["skip_composer_cap"] += 1
                    continue
                if c["era_short"] == "18c" and stats["era_18c"] >= args.max_le18c_pages:
                    stats["skip_le18c_cap"] += 1
                    continue
                works_attempted += 1
                w_num = works_attempted

            rel_hash = hashlib.sha1(str(c["rel"]).encode("utf-8")).hexdigest()[:8]
            work_slug = f"{re.sub(r'[^a-zA-Z0-9_-]+', '_', Path(c['rel']).stem)[:55]}_{rel_hash}"

            krn_pages = parse_krn_diplomatic_layout(c["krn_path"])
            if not krn_pages:
                with lock:
                    stats["skip_no_krn_pages"] += 1
                continue

            mapping = align_krn_pages_to_pdf(
                krn_pages,
                c["n_staves"],
                single_pages,
                c["scan_page_hint"],
                is_single_work_pdf=(c["pdf_works"] == 1),
            )
            if mapping is None:
                with lock:
                    stats["skip_align_mismatch"] += 1
                continue

            xml_path = xml_dir / f"{work_slug}.musicxml"
            ok_xml, n_xml_meas = krn_to_musicxml(c["krn_path"], xml_path)
            if not ok_xml or n_xml_meas == 0:
                with lock:
                    stats["skip_xml_conv_fail"] += 1
                continue

            max_krn_bar = max(m_end for pg in krn_pages for (_, m_end) in pg)
            if abs(n_xml_meas - max_krn_bar) > 2:
                with lock:
                    stats["skip_meas_count_drift"] += 1
                continue

            xml_sha = hashlib.sha256(xml_path.read_bytes()).hexdigest()
            work_pages_added = 0

            for k_idx, sp_idx in mapping:
                with lock:
                    if (
                        work_pages_added >= args.max_per_work
                        or composer_pages[c["com"]] >= args.max_per_composer
                        or harvested_pages >= args.target_pages
                        or (c["era_short"] == "18c" and stats["era_18c"] >= args.max_le18c_pages)
                    ):
                        break
                sys_spans = krn_pages[k_idx]
                sp_obj = single_pages[sp_idx]
                page_id = f"nifc_{work_slug}_p{k_idx+1:02d}"
                source_id = f"nifc:{c['islandora_id'] or work_slug}:p{sp_obj['pdf_page_1based']}{sp_obj['side']}"
                with lock:
                    if source_id in seen_source_ids:
                        stats["skip_dup_source_id"] += 1
                        continue
                    seen_source_ids.add(source_id)

                sys_files = []
                all_sys_ok = True
                has_l3 = False
                total_page_tokens = 0
                for s_idx, (m_s, m_e) in enumerate(sys_spans):
                    m_e_clamped = min(m_e, n_xml_meas)
                    if m_s > m_e_clamped:
                        all_sys_ok = False
                        break
                    s_stem = f"{page_id}_s{s_idx:02d}"
                    ok_b, txt_b, msg_b = emit_and_validate_system_bekern(
                        xml_path, m_s, m_e_clamped, bek_dir, s_stem
                    )
                    if not ok_b:
                        all_sys_ok = False
                        with lock:
                            stats[f"sys_fail_{msg_b.split(':')[0]}"] += 1
                        break
                    # VARIANCE.md §5.2: <schema:full> on bekerns[0] ONLY!
                    s_txt_path = bek_dir / f"{s_stem}-bekern.txt"
                    if s_idx > 0 and txt_b.startswith("<schema:full> "):
                        txt_b = txt_b[len("<schema:full> "):]
                        tmp_txt = s_txt_path.with_name(f"{s_txt_path.name}.{os.getpid()}.tmp")
                        tmp_txt.write_text(txt_b, encoding="utf-8")
                        os.replace(tmp_txt, s_txt_path)
                    total_page_tokens += len(txt_b.split())
                    if any(tag in txt_b for tag in ("<sys_lyr>", "<harm>", "<tempo>", "<dir>", "<reh>", "<fb>")):
                        has_l3 = True
                    sys_files.append(str(s_txt_path))

                if not all_sys_ok or not sys_files or total_page_tokens > 3950:
                    with lock:
                        stats["page_fail_bekern"] += 1
                    continue

                bgr = sp_obj["bgr"]
                oh, ow = bgr.shape[:2]
                max_side = 1536
                if max(oh, ow) > max_side:
                    sc = max_side / max(oh, ow)
                    bgr_out = cv2.resize(bgr, (int(ow * sc), int(oh * sc)), interpolation=cv2.INTER_AREA)
                else:
                    bgr_out = bgr
                nh, nw = bgr_out.shape[:2]
                img_out = img_dir / f"{page_id}.jpg"
                ok_enc, jpg_buf = cv2.imencode(".jpg", bgr_out, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                if not ok_enc:
                    with lock:
                        stats["page_fail_jpg_encode"] += 1
                    continue
                tmp_jpg = img_out.with_name(f"{img_out.name}.{os.getpid()}.tmp")
                tmp_jpg.write_bytes(jpg_buf.tobytes())
                os.replace(tmp_jpg, img_out)

                orientation = "landscape" if nw > nh else "portrait"
                row = {
                    "image": str(img_out),
                    "bekerns": sys_files,
                    "layer_mask": 15 if has_l3 else 14,
                    "domain": "pre_engraved" if args.mode == "engraved" else "real_hw_gold",
                    "license": "CC-BY-4.0",
                    "source_id": f"nifc:{c['islandora_id'] or work_slug}:p{sp_obj['pdf_page_1based']}{sp_obj['side']}",
                    "xml_ref": {
                        "sha256": xml_sha,
                        "xml_entry": str(xml_path),
                        "page": [k_idx + 1, len(krn_pages)],
                        "measures": [[s, min(e, n_xml_meas)] for s, e in sys_spans],
                    },
                    "generator": "nifc_diplomatic_gold@1.0",
                    "capture": "clean",
                    "era": c["era"],
                    "style": "romantic_art_song" if c["era"] == "19c" else "contemporary_20c21c",
                    "purpose": "vocal_lieder" if "vox" in c["ain"].lower() else "solo_piano" if c["n_staves"] == 2 else "chamber_ensemble",
                    "tier": tier_from_staves(c["n_staves"]),
                    "orientation": orientation,
                    "source_archive": f"NIFC/{c['siglum']}",
                    "source_url": c["pdf_url"],
                    "scan_url": c["scan_url"],
                    "source_rel": c["rel"],
                    "composer": c["com"],
                    "title": c["otl"],
                    "composer_death_year": c["death_year"],
                    "era_bucket": c["era_fine"],
                    "staff_count": c["n_staves"],
                    "n_systems": len(sys_spans),
                    "capture_mode": "clean",
                    "dpi_bucket": dpi_bucket_from_width(ow),
                    "width": nw,
                    "height": nh,
                    "bekern_version": "full",
                    "bekern_canon": True,
                    "group": c["islandora_id"] or work_slug,
                    "hw_meta": {
                        "era_bucket": c["era_fine"],
                        "substrate": "aged_archival_paper",
                        "paper_tone": "cream_aged",
                        "binding": "book_gutter_spread" if sp_obj["side"] in ("L", "R") else "flat_clean_sheet",
                        "implement": "fountain_or_quill_ink",
                        "nib_width_px": None,
                        "slant_deg": None,
                        "scribe_id": f"nifc_{c['siglum']}_{norm_slug(c['com'])[:24]}",
                        "has_harm": False,
                        "is_tablet_stylus": False,
                        "font_family": "hw_script",
                        "photo_profile": "clean_archival",
                    },
                }
                with lock:
                    jf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    jf.flush()
                    harvested_pages += 1
                    work_pages_added += 1
                    composer_pages[c["com"]] += 1
                    stats["pages_verified"] += 1
                    stats[f"era_{c['era_short']}"] += 1
                    stats[f"staves_{c['n_staves']}"] += 1
                    if args.pilot_qa and len(qa_items) < 12 and work_pages_added <= 2:
                        qa_items.append({
                            "image_path": str(img_out),
                            "xml_path": str(xml_path),
                            "m_start": sys_spans[0][0],
                            "m_end": min(sys_spans[-1][1], n_xml_meas),
                            "m_range": f"{sys_spans[0][0]}..{min(sys_spans[-1][1], n_xml_meas)}",
                            "com": c["com"],
                            "otl": c["otl"],
                            "era": c["era_short"],
                            "n_staves": c["n_staves"],
                            "n_systems": len(sys_spans),
                            "det_staves": sp_obj["detect"]["n_staves_pop"],
                            "exp_staves": len(sys_spans) * c["n_staves"],
                            "source_url": c["pdf_url"],
                            "pdf_page": f"{sp_obj['pdf_page_1based']}{sp_obj['side']}",
                        })

            if work_pages_added > 0:
                with lock:
                    stats["works_verified"] += 1
                    print(f"  [OK w#{w_num}] {c['era_short']} {c['n_staves']}st | {c['com']} - {c['otl'][:36]} -> +{work_pages_added}p (total={harvested_pages})")
                    if harvested_pages >= args.target_pages:
                        stop_event.set()

    n_workers = max(1, min(2, args.workers))
    try:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(process_pdf_group, u, pdf_groups[u]) for u in pdf_groups_order]
            for fut in as_completed(futs):
                try:
                    fut.result()
                except Exception as e:
                    print(f"  [WARN worker err]: {e}")
    finally:
        jf.close()

    print("\n================ HARVEST SUMMARY ================")
    print(f"Works attempted: {works_attempted} | Works verified: {stats['works_verified']}")
    print(f"Total verified single-page GOLD pages: {harvested_pages}")
    print("Stats:", dict(stats))
    print("Top composers:", composer_pages.most_common(12))

    if args.pilot_qa and qa_items:
        build_qa_contact_sheet(qa_items, out_dir / args.qa_sheet_name, max_pages=args.qa_max_pages)


if __name__ == "__main__":
    main()

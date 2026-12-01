#!/usr/bin/env python3
"""Multi-Canvas IIIF Expander for Verified RISM PAE GOLD Works (CPU-only).

Fetches canvases c_start .. min(total_canvases, c_start + max_canvases - 1) for all
48 verified RISM PAE GOLD works (D:\\tmp\\hw-align\\rism_pae_100k_gold_matches.jsonl)
using their verified PDM 1.0 / CC0 IIIF manifests, saving sequential _c{idx:02d}.jpg
files compatible with modelfree_slicer.py v2.4's automatic multi-page & double-spread
chaining.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import requests
from PIL import Image

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import harvest_rism_pdm as hrp  # noqa: E402

GOLD_JSONL = Path(r"D:\tmp\hw-align\rism_pae_100k_gold_matches.jsonl")
RISM_MANIFESTS = [
    Path(r"D:\tmp\rism-pdm-hw\manifest.jsonl"),
    Path(r"D:\tmp\rism-pdm-hw-extra\manifest.jsonl"),
    Path(r"D:\tmp\rism-pdm-hw-intl\manifest.jsonl"),
]
DEFAULT_OUT_DIR = Path(r"D:\tmp\rism-gold-multicanvas")


def load_iiif_lookup(manifests: List[Path]) -> Dict[str, Dict[str, Any]]:
    lookup: Dict[str, Dict[str, Any]] = {}
    for mp in manifests:
        if not mp.is_file():
            continue
        for line in mp.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            rid = str(rec.get("rism_id") or "").strip()
            if rid and rec.get("iiif_manifest_url"):
                lookup[rid] = rec
    return lookup


def _save_resized_jpeg(im: Image.Image, dst: Path, max_dim: int = 2048, quality: int = 92) -> None:
    w, h = im.size
    if max(w, h) > max_dim:
        sc = float(max_dim) / float(max(w, h))
        im = im.resize((max(1, int(round(w * sc))), max(1, int(round(h * sc)))), Image.Resampling.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        im.convert("RGB").save(tmp, format="JPEG", quality=quality)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def fetch_work_canvases(
    row: Dict[str, Any],
    iiif_rec: Optional[Dict[str, Any]],
    pages_dir: Path,
    *,
    max_canvases: int = 12,
    max_canvas_index: int = 25,
    max_dim: int = 2048,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    rid = str(row["rism_id"])
    orig_img = Path(str(row.get("image_path", "")))
    c_start = int(row.get("canvas_index") or 1)
    siglum = str((iiif_rec or {}).get("siglum") or orig_img.stem.split("_")[0] or "RISM")
    prefix = f"{siglum}_{rid}"

    # Always copy existing opening canvas first so it's in pages_dir
    start_dst = pages_dir / f"{prefix}_c{c_start:02d}.jpg"
    downloaded = 0
    reused = 0
    if not start_dst.is_file() and orig_img.is_file():
        start_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(orig_img, start_dst)
        reused += 1
    elif start_dst.is_file():
        reused += 1

    new_row = dict(row)
    if start_dst.is_file():
        new_row["image_path"] = str(start_dst)

    manifest_url = str((iiif_rec or {}).get("iiif_manifest_url") or "").strip()
    if not manifest_url or not hrp.is_allowed_url(manifest_url):
        return new_row, {
            "rism_id": rid,
            "status": "no_iiif_url",
            "reused": reused,
            "downloaded": 0,
            "total_on_disk": 1 if start_dst.is_file() else 0,
        }

    session = requests.Session()
    session.headers.update({"User-Agent": hrp.USER_AGENT})
    try:
        r = hrp.http_get(session, manifest_url, timeout=20.0, retries=2)
        if r is None:
            return new_row, {
                "rism_id": rid,
                "status": "manifest_fetch_failed",
                "reused": reused,
                "downloaded": 0,
                "total_on_disk": 1 if start_dst.is_file() else 0,
            }
        try:
            manifest = r.json()
        except Exception:
            return new_row, {
                "rism_id": rid,
                "status": "manifest_bad_json",
                "reused": reused,
                "downloaded": 0,
                "total_on_disk": 1 if start_dst.is_file() else 0,
            }
        finally:
            r.close()

        lic_ok, lic_ev = hrp.verify_iiif_license(manifest, manifest_url)
        if not lic_ok:
            return new_row, {
                "rism_id": rid,
                "status": f"license_rejected:{lic_ev}",
                "reused": reused,
                "downloaded": 0,
                "total_on_disk": 1 if start_dst.is_file() else 0,
            }

        canvases = hrp.extract_canvases(manifest)
        if not canvases:
            return new_row, {
                "rism_id": rid,
                "status": "no_canvases",
                "reused": reused,
                "downloaded": 0,
                "total_on_disk": 1 if start_dst.is_file() else 0,
            }

        # Canvas index in rism-pdm-hw is 0-based or 1-based; align with existing c_start.
        # Fetch [c_start .. min(len(canvases)-1, c_start + max_canvases - 1, max_canvas_index)]
        end_idx = min(len(canvases) - 1, c_start + max_canvases - 1, max_canvas_index)
        consecutive_fails = 0
        for c_idx in range(c_start, end_idx + 1):
            dst = pages_dir / f"{prefix}_c{c_idx:02d}.jpg"
            if dst.is_file() and dst.stat().st_size > 2000:
                if c_idx != c_start:
                    reused += 1
                consecutive_fails = 0
                continue
            canvas = canvases[c_idx]
            urls = hrp._candidate_hires_urls(canvas, max_dim=max_dim)
            im = None
            for u in urls:
                im = hrp._fetch_pil_image(session, u, timeout=25.0)
                if im is not None:
                    break
            if im is not None:
                _save_resized_jpeg(im, dst, max_dim=max_dim, quality=92)
                downloaded += 1
                consecutive_fails = 0
            else:
                consecutive_fails += 1
                if consecutive_fails >= 3:
                    break

        total_on_disk = sum(1 for c_idx in range(c_start, end_idx + 1) if (pages_dir / f"{prefix}_c{c_idx:02d}.jpg").is_file())
        return new_row, {
            "rism_id": rid,
            "status": "ok",
            "reused": reused,
            "downloaded": downloaded,
            "total_on_disk": total_on_disk,
            "manifest_canvases": len(canvases),
        }
    finally:
        session.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch multi-canvas IIIF pages for verified RISM GOLD works.")
    ap.add_argument("--gold-jsonl", type=Path, default=GOLD_JSONL)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--max-canvases", type=int, default=12)
    ap.add_argument("--max-canvas-index", type=int, default=25)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rows = [json.loads(l) for l in args.gold_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    iiif_lookup = load_iiif_lookup(RISM_MANIFESTS)
    pages_dir = args.out_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    out_rows: List[Dict[str, Any]] = []
    stats: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(
                fetch_work_canvases,
                row,
                iiif_lookup.get(str(row["rism_id"])),
                pages_dir,
                max_canvases=args.max_canvases,
                max_canvas_index=args.max_canvas_index,
            )
            for row in rows
        ]
        for fut in as_completed(futs):
            nrow, st = fut.result()
            out_rows.append(nrow)
            stats.append(st)
            print(
                f"  {st['rism_id']:12s} | {st['status']:20s} | dl={st['downloaded']:2d} reuse={st['reused']:2d} on_disk={st['total_on_disk']:2d}",
                flush=True,
            )

    in_jsonl = args.out_dir / "gold_multicanvas_input.jsonl"
    in_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n",
        encoding="utf-8",
    )
    summary = {
        "works": len(rows),
        "total_downloaded": sum(s["downloaded"] for s in stats),
        "total_reused": sum(s["reused"] for s in stats),
        "total_canvases_on_disk": sum(s["total_on_disk"] for s in stats),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "per_work": stats,
    }
    (args.out_dir / "fetch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[DONE] Multi-canvas IIIF fetch: {summary['total_canvases_on_disk']} canvases on disk "
        f"(+{summary['total_downloaded']} downloaded, {summary['total_reused']} reused) in {summary['elapsed_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

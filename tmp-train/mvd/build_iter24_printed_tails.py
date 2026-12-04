#!/usr/bin/env python3
"""Build a ~450-page MuseScore 4 printed `mrep`/`percussion`/`slash` + `T3` notation-tail
boost (`D:\\tmp\\iter24_printed_tails\\`) from `render_balanced_manifest.jsonl`.

100% CPU, `photo-degrade.exe --cpu` ONLY (NEVER GPU!), ZERO writes to C:.
Reuses `build_full_rerender_v1.py` with `--musescore-weight 1.0`, open SIL OFL fonts,
accurate SPDX license propagation, `train_uni_v2.validate_bekern_full_gt_rows` (0 offending),
and `audit_hw_variance.py --strict --require-v3-schema --require-bekern-full`.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import random
import shutil
import subprocess
import sys
import time
import zipfile
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

DEFAULT_SOURCE_MANIFEST = pathlib.Path(r"D:\tmp\mega_corpus_200gb\digital_sources\render_balanced_manifest.jsonl")
DEFAULT_OUT_DIR = pathlib.Path(r"D:\tmp\iter24_printed_tails")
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


def _read_xml_text(p: pathlib.Path, fmt: str) -> str:
    try:
        if fmt == "mxl":
            with zipfile.ZipFile(p, "r") as zf:
                xn = [n for n in zf.namelist() if n.endswith((".xml", ".musicxml")) and not n.startswith("META-INF/")]
                if not xn:
                    return ""
                return zf.read(xn[0]).decode("utf-8", errors="ignore")
        return p.read_text(encoding="utf-8", errors="ignore")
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


def classify_tail_bucket(
    xml_text: str,
    *,
    row: Optional[Dict[str, Any]] = None,
    remaining: Optional[Dict[str, int]] = None,
) -> Optional[str]:
    """Classify a MusicXML score into a notation-tail bucket.

    Explicitly recognizes ``<multiple-rest`` (which encodes to ``<multirest> multirest-N``
    in ``bekern-full``) separately from ``<measure-repeat`` (bar-repeat slashes). If a
    caller provides ``remaining`` without a ``"multirest"`` key, ``<multiple-rest`` falls
    back into ``"mrep"`` so both callers and dedicated multirest quotas emit genuine
    ``<multirest>`` tokens.
    """
    if not xml_text or "<score-partwise" not in xml_text:
        return None
    rem = remaining if remaining is not None else {
        "multirest": 1, "mrep": 1, "slash": 1, "percussion": 1, "T3_keyboard": 1,
    }
    has_multirest = "<multiple-rest" in xml_text
    if has_multirest:
        if rem.get("multirest", 0) > 0:
            return "multirest"
        if "multirest" not in rem and rem.get("mrep", 0) > 0:
            return "mrep"
    if rem.get("mrep", 0) > 0 and ("<measure-repeat" in xml_text or has_multirest):
        return "mrep"
    if rem.get("slash", 0) > 0 and ("<slash" in xml_text or "<beat-repeat" in xml_text):
        return "slash"
    if rem.get("percussion", 0) > 0 and (
        "<unpitched" in xml_text or "<sign>percussion</sign>" in xml_text.lower()
    ):
        return "percussion"
    if rem.get("T3_keyboard", 0) > 0 and (
        (row is not None and row.get("tier") == "T3_keyboard")
        or (xml_text.count("<score-part ") == 1 and "<staves>2</staves>" in xml_text)
    ):
        return "T3_keyboard"
    return None


def stage_tail_scores(
    src_manifest: pathlib.Path,
    stage_dir: pathlib.Path,
    *,
    quota_per_bucket: Dict[str, int],
    seed: int = 20261204,
) -> Tuple[int, Dict[str, int]]:
    rng = random.Random(seed)
    bl = _load_v03_blocklist()
    rows = [json.loads(l) for l in src_manifest.open(encoding="utf-8") if l.strip()]
    rng.shuffle(rows)

    stage_dir.mkdir(parents=True, exist_ok=True)
    buckets: Dict[str, List[Tuple[Dict[str, Any], pathlib.Path]]] = {k: [] for k in quota_per_bucket}
    seen_wids: Set[str] = set()

    for r in rows:
        if all(len(buckets[k]) >= quota_per_bucket[k] for k in quota_per_bucket):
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

        txt = _read_xml_text(p, fmt)
        if not txt or "<score-partwise" not in txt:
            continue

        remaining = {k: max(0, quota_per_bucket[k] - len(buckets[k])) for k in quota_per_bucket}
        chosen_bucket = classify_tail_bucket(txt, row=r, remaining=remaining)

        if chosen_bucket is not None:
            r_copy = dict(r)
            r_copy["license"] = lic
            buckets[chosen_bucket].append((r_copy, p))
            seen_wids.add(wid)

    staged_rows: List[Dict[str, Any]] = []
    idx = 0
    for b_name, items in buckets.items():
        for r, src_p in items:
            ext = src_p.suffix.lower() or ".mxl"
            dst_p = stage_dir / f"tail_{b_name}_{idx:04d}{ext}"
            if not dst_p.exists():
                try:
                    os.link(src_p, dst_p)
                except OSError:
                    shutil.copy2(src_p, dst_p)
            staged_rows.append({
                "path": str(dst_p).replace("\\", "/"),
                "work_id": r["work_id"],
                "title": r.get("title", ""),
                "composer": r.get("composer", ""),
                "era": r.get("era", "20c_21c"),
                "license": r["license"],
                "source": f"i24_tails_{b_name}_{r.get('source', 'pdmx')}",
                "tail_bucket": b_name,
            })
            idx += 1

    (stage_dir / "manifest.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in staged_rows) + "\n",
        encoding="utf-8",
    )
    counts = {k: len(v) for k, v in buckets.items()}
    return len(staged_rows), counts


def main() -> int:
    ap = argparse.ArgumentParser(description="Build ~450-page MuseScore 4 printed mrep/percussion/slash + T3 boost.")
    ap.add_argument("--source-manifest", type=pathlib.Path, default=DEFAULT_SOURCE_MANIFEST)
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--target-pages", type=int, default=450)
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()

    t0 = time.time()
    stage_dir = args.out_dir / "_staged_scores"
    quotas = {"multirest": 80, "mrep": 60, "slash": 100, "percussion": 100, "T3_keyboard": 90}
    print(f"[STAGE] Scanning {args.source_manifest} for quotas={quotas}...", flush=True)
    n_staged, counts = stage_tail_scores(args.source_manifest, stage_dir, quota_per_bucket=quotas, seed=args.seed)
    print(f"[STAGE-DONE] Staged {n_staged} scores ({counts}) in {time.time()-t0:.1f}s", flush=True)

    # Render via battle-tested build_full_rerender_v1.py (MuseScore 4 ONLY, 65% photo --cpu, 45% landscape)
    cmd = [
        sys.executable, "-u", str(MVD_DIR / "build_full_rerender_v1.py"),
        "--input-dir", str(stage_dir),
        "--out-dir", str(args.out_dir),
        "--target-printed", str(args.target_pages),
        "--target-neg-control", "0",
        "--musescore-weight", "1.0",
        "--verovio-weight", "0.0",
        "--osmd-weight", "0.0",
        "--photo-rate", "0.65",
        "--landscape-rate", "0.45",
        "--max-pages-per-score", "2",
        "--seed", str(args.seed),
    ]
    print("[RENDER] Launching build_full_rerender_v1.py (MuseScore 4 + photo-degrade --cpu)...", flush=True)
    proc = subprocess.run(cmd, check=False)
    print(f"[RENDER] exit_code={proc.returncode}", flush=True)

    manifest_p = args.out_dir / "manifest.jsonl"
    if not manifest_p.is_file():
        print("[ERROR] manifest.jsonl not produced!", flush=True)
        return 1

    # Filter any edge row rejected by train_uni_v2.validate_bekern_full_gt_rows
    import train_uni_v2 as tuv  # type: ignore

    rows = [json.loads(l) for l in manifest_p.open(encoding="utf-8") if l.strip()]
    kept = []
    for r in rows:
        try:
            tuv.validate_bekern_full_gt_rows([(r["image"], r.get("bekerns") or [])])
            kept.append(r)
        except Exception:
            pass
    if len(kept) != len(rows):
        print(f"[TUV-FILTER] Filtered {len(rows) - len(kept)} edge rows -> {len(kept)} clean rows", flush=True)
        manifest_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")
    else:
        print(f"[TUV-VERIFY] PASSED 100% ({len(kept)} rows, 0 offending)!", flush=True)

    multirest_tok_count = 0
    for r in kept:
        for bp in r.get("bekerns") or []:
            try:
                multirest_tok_count += pathlib.Path(bp).read_text(encoding="utf-8").split().count("<multirest>")
            except OSError:
                pass
    print(f"[MULTIREST] Emitted {multirest_tok_count} <multirest> tokens across {len(kept)} rows", flush=True)

    # Final strict audit_hw_variance.py check
    aproc = subprocess.run(
        [
            sys.executable, str(MVD_DIR / "audit_hw_variance.py"),
            str(manifest_p),
            "--read-image-dims", "--strict", "--require-v3-schema", "--require-bekern-full",
            "--out", str(args.out_dir / "audit_v3.json"),
            "--md-out", str(args.out_dir / "audit_v3.md"),
        ],
        check=False,
    )
    print(f"[AUDIT] exit_code={aproc.returncode} | elapsed={time.time()-t0:.1f}s", flush=True)
    return aproc.returncode


if __name__ == "__main__":
    raise SystemExit(main())

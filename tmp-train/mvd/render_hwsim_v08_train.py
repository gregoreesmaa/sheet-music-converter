"""CPU-only batch renderer: distinct synthetic-handwriting full pages (hw-score-sim v0.8).

One page per permissively-licensed score, eval-blocklisted (suite31_hw / gate20 / NorthStar slugs),
dense archival layouts (target staff spacing ~7 px at the final image size), per-system bekern labels
(exported by the sim through `assembly-serialize`, validated against the closed bekern vocab).

Each page is rendered in its own worker subprocess; the parent polls total RSS (psutil) and kills the
largest worker when the total exceeds ``--max-rss-gb``; per-page timeout; resumable via ``index.jsonl``.
Outputs are written tmp + rename.

Usage (CPU):
    .\\.venv\\Scripts\\python.exe -u tmp-train\\mvd\\render_hwsim_v08_train.py --out-dir D:\\tmp\\hwsim-v08-train --max-minutes 40
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_THIS = Path(__file__).resolve()
_REPO = _THIS.parent.parent.parent
_MVD = _THIS.parent
_HWE = _REPO / "tmp-train" / "hw-engine"

MAX_XML_BYTES = int(1.5 * 1024 * 1024)

# (name, root, exts) -- permissive corpora already used for training.
POOLS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("openscore_lieder", r"D:\tmp\openscore-lieder", (".mxl", ".mscx")),
    ("openscore_sq", r"D:\tmp\openscore-sq-repo", (".mxl", ".mscx")),
    ("bach_chorales", r"D:\tmp\bach-chorales-fb", (".musicxml", ".mscx")),
    ("nifc_polish", r"D:\tmp\nifc-polish-hw\xml", (".musicxml",)),
    ("pdm_bach_chopin", r"D:\tmp\pdm-bach-chopin-hw\xml", (".musicxml",)),
    ("pdm_openscore", r"D:\tmp\pdm-openscore-hw\xml", (".musicxml",)),
    ("pdm_openscore_sq", r"D:\tmp\pdm-openscore-sq-hw\xml", (".musicxml",)),
    ("big500", str(_REPO / "data-gen" / "score-corpus" / "big500"), (".mscx",)),
    ("mscx5000", str(_REPO / "data-gen" / "score-corpus" / "mscx-5000"), (".mscx",)),
)

# Page sizes (final image size, no resize afterwards). The sim's dense-archival layout sets
# sp ~= page_h / (target_staves * ~7.4), so a SHORT page gives a smaller staff space.
# (w, h) -- chosen so measured sp lands ~6-9 px (see OUTCOME in the commit message / index.jsonl).
PAGE_SIZES: Tuple[Tuple[int, int], ...] = (
    (1536, 704),
    (1536, 640),
    (1536, 608),
    (1440, 672),
    (1536, 672),
)
LAYOUTS: Tuple[str, ...] = (
    "oblong_10", "oblong_12", "portrait_10", "portrait_12", "portrait_14", "fair_copy_8", "rushed_sketch_10",
)
SEPIA: Tuple[str, ...] = ("none", "aged", "faint_thin")


# ---------------------------------------------------------------------------------------------
# Pool discovery
# ---------------------------------------------------------------------------------------------

def xml_size_ok(path: Path, max_bytes: int = MAX_XML_BYTES) -> bool:
    """True when the (uncompressed) score XML is <= max_bytes."""
    try:
        if path.suffix.lower() == ".mxl":
            with zipfile.ZipFile(path) as zf:
                total = sum(i.file_size for i in zf.infolist() if i.filename.lower().endswith((".xml", ".musicxml")))
            return 0 < total <= max_bytes
        sz = path.stat().st_size
        return 1024 <= sz <= max_bytes
    except Exception:
        return False


def _load_blocklist():
    if str(_HWE) not in sys.path:
        sys.path.insert(0, str(_HWE))
    if str(_MVD) not in sys.path:
        sys.path.insert(0, str(_MVD))
    import generate_normal_train_data as g  # type: ignore

    raw, norm, sha = g.load_eval_blocklist()
    return g, raw, norm, sha


def discover_jobs(seed: int, pools: Sequence[Tuple[str, str, Tuple[str, ...]]] = POOLS,
                  limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Eval-blocked, size-filtered, deduplicated, round-robin-interleaved score list (one job per score)."""
    g, raw, norm, sha = _load_blocklist()
    rng = random.Random(seed)
    by_pool: Dict[str, List[Path]] = {}
    seen: set = set()
    for name, root, exts in pools:
        rp = Path(root)
        if not rp.exists():
            continue
        found: List[Path] = []
        for p in sorted(rp.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            if g.is_eval_blocked(p, raw, norm, sha, check_sha=False):
                continue
            key = (name, g._norm_key(p.parent.name + "_" + p.stem))
            if key in seen:
                continue
            seen.add(key)
            found.append(p)
        rng.shuffle(found)
        by_pool[name] = found
    names = sorted(by_pool)
    cur = {n: 0 for n in names}
    out: List[Dict[str, Any]] = []
    while True:
        prog = False
        for n in names:
            while cur[n] < len(by_pool[n]):
                p = by_pool[n][cur[n]]
                cur[n] += 1
                if not xml_size_ok(p):
                    continue
                out.append({"pool": n, "score_path": str(p)})
                prog = True
                break
        if not prog:
            break
        if limit and len(out) >= limit:
            break
    for i, j in enumerate(out):
        j["idx"] = i
        j["stem"] = "hwsimv08t_%06d" % i
        j["slug"] = Path(j["score_path"]).parent.name + "/" + Path(j["score_path"]).stem
        j["seed"] = int(hashlib.sha256(("%d|%s" % (seed, j["score_path"])).encode()).hexdigest()[:8], 16)
    return out


def sample_job_config(seed: int) -> Dict[str, Any]:
    """Deterministic (page size, layout, sepia, era) for a job seed."""
    r = random.Random(seed)
    w, h = PAGE_SIZES[r.randrange(len(PAGE_SIZES))]
    return {
        "page_w": w,
        "page_h": h,
        "archival_layout": LAYOUTS[r.randrange(len(LAYOUTS))],
        "sepia_mode": SEPIA[r.randrange(len(SEPIA))],
        "historical_era": r.random() < 0.7,
        "clean_paper": r.random() < 0.15,
    }


# ---------------------------------------------------------------------------------------------
# Staff spacing measurement (image-based)
# ---------------------------------------------------------------------------------------------

def measure_staff_spacing_px(png: Path, lag_range: Tuple[int, int] = (5, 16)) -> Optional[float]:
    """Estimate the staff-line pitch in px from the autocorrelation of the horizontal ink projection."""
    import numpy as np
    from PIL import Image

    im = Image.open(png).convert("L")
    a = np.asarray(im, dtype=np.float32)
    thr = float(np.percentile(a, 25))
    # darkness relative to local paper level
    dark = np.clip((float(np.median(a)) - a) / max(1.0, float(np.median(a)) - thr + 1e-3), 0.0, 1.5)
    prof = dark.sum(axis=1)
    # high-pass: remove paper/ink-blob trend so only the staff-line periodicity remains
    k = 31
    trend = np.convolve(np.pad(prof, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    prof = prof - trend
    n = len(prof)
    if n < 64 or not np.any(prof):
        return None
    f = np.fft.rfft(prof, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / (ac[0] + 1e-9)
    lo, hi = lag_range
    seg = ac[lo:hi + 1]
    if seg.size == 0:
        return None
    return float(lo + int(np.argmax(seg)))


# ---------------------------------------------------------------------------------------------
# Worker (one page, own subprocess)
# ---------------------------------------------------------------------------------------------

def _patch_sim() -> None:
    from hw_score_sim import renderer as hw_renderer

    for rel in ("release/assembly-serialize.exe", "release/assembly-serialize",
                "debug/assembly-serialize.exe", "debug/assembly-serialize"):
        b = _REPO / "converter" / "assembly-serialize" / "target" / rel
        if b.exists():
            hw_renderer._find_assembly_serialize_bin = lambda _b=b: _b  # type: ignore[assignment]
            return


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_copy(src: Path, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def worker_main(job_file: Path) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    job = json.loads(job_file.read_text(encoding="utf-8"))
    res_path = Path(job["result_path"])
    res: Dict[str, Any] = {"stem": job["stem"], "ok": False}
    try:
        res = _render_one(job)
    except Exception as exc:  # noqa: BLE001
        res = {"stem": job["stem"], "ok": False, "error": "exception: %s" % str(exc)[:300]}
    _atomic_write(res_path, json.dumps(res).encode("utf-8"))
    return 0


def _render_one(job: Dict[str, Any]) -> Dict[str, Any]:
    if str(_MVD) not in sys.path:
        sys.path.insert(0, str(_MVD))
    import data as mvd_data  # type: ignore
    from hw_score_sim import parse_score, render_score_handwritten
    from hw_score_sim.sampler import ScribeSampler

    _patch_sim()
    stem = job["stem"]
    out = Path(job["out_dir"])
    pages, labels, work = out / "pages", out / "labels", out / "work" / stem
    for d in (pages, labels):
        d.mkdir(parents=True, exist_ok=True)
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    cfg = job["cfg"]
    score = Path(job["score_path"])

    parsed = parse_score(score)
    if not parsed.parts or parsed.num_measures < 2:
        return {"stem": stem, "ok": False, "error": "empty_or_too_short"}
    if len(parsed.parts) > job.get("max_parts", 6):
        return {"stem": stem, "ok": False, "error": "too_many_parts:%d" % len(parsed.parts)}

    sampler = ScribeSampler(
        "wild_archive", master_seed=int(job["seed"]),
        historical_era=bool(cfg["historical_era"]),
        archival_layout=cfg["archival_layout"],
        sepia_mode=cfg["sepia_mode"],
    )
    style, rseed = sampler.sample(stem, 0)
    tmp_png = work / "page.png"
    gt = render_score_handwritten(
        score_path=score, style_name=style, out_png=tmp_png, seed=rseed,
        page_w=int(cfg["page_w"]), page_h=int(cfg["page_h"]),
        export_train_dir=work / "strips", clean_paper=bool(cfg["clean_paper"]),
        max_parts=int(job.get("max_parts", 6)),
    )
    nonblank = [s for s in gt.get("systems", []) if not s.get("is_blank_prerule")]
    if not nonblank:
        return {"stem": stem, "ok": False, "error": "zero_systems"}
    exports = {int(e["system_index"]): e for e in gt.get("train_exports", [])}
    bek_out: List[str] = []
    n_tokens = 0
    for s in nonblank:
        k = int(s["system_index"])
        n_meas = int(s["measure_end"]) - int(s["measure_start"])
        e = exports.get(k)
        if not e or not e.get("bekern_ok") or not e.get("bekern") or not Path(e["bekern"]).exists():
            return {"stem": stem, "ok": False, "error": "bekern_missing_sys%d" % k}
        try:
            toks = mvd_data.load_bekern(Path(e["bekern"]))
            mvd_data.encode(toks)
        except Exception as exc:  # noqa: BLE001
            return {"stem": stem, "ok": False, "error": "bekern_oov_sys%d:%s" % (k, str(exc)[:80])}
        if sum(1 for t in toks if t == "bar") != n_meas:
            return {"stem": stem, "ok": False, "error": "barline_mismatch_sys%d" % k}
        n_tokens += len(toks)
        dst = labels / ("%s_s%d-bekern.txt" % (stem, k))
        _atomic_copy(Path(e["bekern"]), dst)
        bek_out.append(str(dst))
    sps = [float(st["sp"]) for s in nonblank for st in s["staves"]]
    final_png = pages / (stem + ".png")
    final_json = pages / (stem + ".json")
    _atomic_copy(tmp_png, final_png)
    _atomic_write(final_json, json.dumps(gt).encode("utf-8"))
    sp_meas = measure_staff_spacing_px(final_png)
    shutil.rmtree(work, ignore_errors=True)
    return {
        "stem": stem, "ok": True,
        "image": str(final_png), "gt_json": str(final_json), "bekerns": bek_out,
        "n_systems": len(nonblank), "n_staves": sum(len(s["staves"]) for s in nonblank),
        "n_tokens": n_tokens,
        "width": int(gt["page_w"]), "height": int(gt["page_h"]),
        "style": gt.get("style"), "archival_layout": gt.get("archival_layout_profile"),
        "sepia_mode": gt.get("sepia_mode"), "clean_paper": bool(cfg["clean_paper"]),
        "sp_gt_mean": round(sum(sps) / len(sps), 3), "sp_measured": sp_meas,
    }


# ---------------------------------------------------------------------------------------------
# Parent: scheduling + RSS watchdog
# ---------------------------------------------------------------------------------------------

def tree_rss(proc: Any) -> int:
    """RSS bytes of a psutil.Process plus all descendants (0 if gone)."""
    import psutil

    try:
        total = proc.memory_info().rss
        for c in proc.children(recursive=True):
            try:
                total += c.memory_info().rss
            except psutil.Error:
                pass
        return total
    except psutil.Error:
        return 0


def kill_tree(proc: Any) -> None:
    import psutil

    try:
        for c in proc.children(recursive=True):
            try:
                c.kill()
            except psutil.Error:
                pass
        proc.kill()
    except psutil.Error:
        pass


class Slot:
    def __init__(self, job: Dict[str, Any], popen: subprocess.Popen, started: float) -> None:
        self.job, self.popen, self.started = job, popen, started


def load_done_stems(index_path: Path) -> set:
    done = set()
    if index_path.exists():
        for line in index_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done.add(json.loads(line)["stem"])
                except Exception:
                    pass
    return done


def run(args: argparse.Namespace) -> int:
    import psutil

    out = Path(args.out_dir)
    if str(out.resolve())[:1].upper() == "C":
        print("refusing to write to C:", file=sys.stderr)
        return 1
    for d in ("pages", "labels", "work", "jobs"):
        (out / d).mkdir(parents=True, exist_ok=True)
    index_path = out / "index.jsonl"
    fail_path = out / "failures.jsonl"
    done = load_done_stems(index_path) | load_done_stems(fail_path)
    jobs = [j for j in discover_jobs(args.seed, limit=args.max_pages * 3 if args.max_pages else None)
            if j["stem"] not in done]
    print("jobs available:", len(jobs), "already done:", len(done), flush=True)

    deadline = time.time() + args.max_minutes * 60.0
    cap = int(args.max_rss_gb * 1024 ** 3)
    me = psutil.Process()
    slots: List[Slot] = []
    n_ok = n_fail = n_killed_rss = 0
    queue = list(jobs)
    last_log = time.time()
    peak = 0

    def finish(slot: Slot, error: Optional[str] = None) -> None:
        nonlocal n_ok, n_fail
        job = slot.job
        rp = Path(job["result_path"])
        res: Dict[str, Any] = {"stem": job["stem"], "ok": False, "error": error or "no_result"}
        if error is None and rp.exists():
            try:
                res = json.loads(rp.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                res = {"stem": job["stem"], "ok": False, "error": "bad_result:%s" % exc}
        rp.unlink(missing_ok=True)
        Path(job["job_file"]).unlink(missing_ok=True)
        shutil.rmtree(out / "work" / job["stem"], ignore_errors=True)
        row = {"stem": job["stem"], "source_pool": job["pool"], "source_slug": job["slug"],
               "source_score": job["score_path"], "seed": job["seed"], "elapsed_s": round(time.time() - slot.started, 1)}
        if res.get("ok"):
            row.update({"page": res["image"], "gt_json": res["gt_json"], "label_paths": res["bekerns"],
                        "style": res.get("style"), "archival_layout": res.get("archival_layout"),
                        "sepia_mode": res.get("sepia_mode"), "n_systems": res["n_systems"],
                        "n_staves": res["n_staves"], "n_tokens": res["n_tokens"],
                        "width": res["width"], "height": res["height"],
                        "sp_gt_mean": res["sp_gt_mean"], "sp_measured": res["sp_measured"],
                        "bekern_version": "v2a", "domain": "synth_hw", "source": "hw_sim_v08_train"})
            with open(index_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            n_ok += 1
        else:
            row["error"] = res.get("error")
            with open(fail_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            n_fail += 1

    while (queue and time.time() < deadline and not (args.max_pages and n_ok >= args.max_pages)) or slots:
        stopping = time.time() >= deadline or bool(args.max_pages and n_ok >= args.max_pages)
        while not stopping and queue and len(slots) < args.workers:
            job = queue.pop(0)
            job["cfg"] = sample_job_config(job["seed"])
            job["out_dir"] = str(out)
            job["max_parts"] = 6
            job["job_file"] = str(out / "jobs" / (job["stem"] + ".job.json"))
            job["result_path"] = str(out / "jobs" / (job["stem"] + ".result.json"))
            Path(job["job_file"]).write_text(json.dumps(job), encoding="utf-8")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            p = subprocess.Popen([sys.executable, "-u", str(_THIS), "--worker", job["job_file"]], env=env,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            slots.append(Slot(job, p, time.time()))
        time.sleep(0.5)
        # RSS watchdog over parent + all workers
        total = tree_rss(me)
        peak = max(peak, total)
        if total > cap and slots:
            victim = max(slots, key=lambda s: tree_rss(psutil.Process(s.popen.pid)) if s.popen.poll() is None else 0)
            kill_tree(psutil.Process(victim.popen.pid))
            victim.popen.wait()
            slots.remove(victim)
            n_killed_rss += 1
            finish(victim, error="rss_killed_total_%.1fGB" % (total / 1024 ** 3))
            continue
        for s in list(slots):
            rc = s.popen.poll()
            if rc is not None:
                slots.remove(s)
                finish(s)
            elif time.time() - s.started > args.page_timeout:
                kill_tree(psutil.Process(s.popen.pid))
                s.popen.wait()
                slots.remove(s)
                finish(s, error="timeout_%ds" % args.page_timeout)
        if time.time() - last_log > 60:
            last_log = time.time()
            print("[%.1f min] ok=%d fail=%d rss_kill=%d running=%d total_rss=%.1fGB peak=%.1fGB" % (
                (time.time() - (deadline - args.max_minutes * 60)) / 60, n_ok, n_fail, n_killed_rss,
                len(slots), total / 1024 ** 3, peak / 1024 ** 3), flush=True)
    print("DONE ok=%d fail=%d rss_kill=%d peak_rss=%.1fGB" % (n_ok, n_fail, n_killed_rss, peak / 1024 ** 3), flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", default=None, help="internal: run one job file")
    ap.add_argument("--out-dir", default=r"D:\tmp\hwsim-v08-train")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-minutes", type=float, default=40.0)
    ap.add_argument("--max-pages", type=int, default=0)
    ap.add_argument("--max-rss-gb", type=float, default=12.0)
    ap.add_argument("--page-timeout", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args(argv)
    if args.worker:
        return worker_main(Path(args.worker))
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())


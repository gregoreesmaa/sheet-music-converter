"""CPU-only batch renderer: distinct synthetic-handwriting full pages (hw-score-sim v0.9).

One page per permissively-licensed score, eval-blocklisted (suite31_hw / gate20 / NorthStar slugs),
v0.9 compact archival-dense layouts (dense_archival=True, archival_diversity=True, scan_ink=True,
uniform staff weights -> target sp@1024 ~7.0 px), per-system bekern labels canonicalized via
`bekern_canon.canonicalize_bekern_text()` and verified 0 OOV against the 265-token legacy vocab.

Uses a pool of persistent CPU worker subprocesses (recycled every `--recycle-after` jobs) with
strict parent-side RSS enforcement (kills any worker > `--max-worker-rss-gb` or largest worker when
total RSS > `--max-rss-gb`), per-page timeout, and atomic tmp+rename writes. Resumable via `index.jsonl`.

Usage (CPU):
    .\\.venv\\Scripts\\python.exe -u tmp-train\\mvd\\render_hwsim_v09_train.py --out-dir D:\\tmp\\hwsim-v09-train --workers 6 --max-pages 2800 --max-minutes 36
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_THIS = Path(__file__).resolve()
_REPO = _THIS.parent.parent.parent
_MVD = _THIS.parent
_HWE = _REPO / "tmp-train" / "hw-engine"
_DEFAULT_VOCAB = _REPO / "web" / "models" / "iter15" / "vocab.json"
_SPECIALS = ("<pad>", "<bos>", "<eos>", "<sys>", "<staff>")

MAX_XML_BYTES = int(1.5 * 1024 * 1024)

# (name, root, exts) -- permissive corpora already used for training (NO CC-BY-NC).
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
    ("pdmx", r"D:\tmp\corpus10x\pdmx", (".musicxml", ".mxl")),
)

# v0.9 bench200_final distribution -> sp@1024 p50 = 7.0 px (p10=6.1, p90=8.5).
PORTRAIT_LAYOUTS: Tuple[str, ...] = ("compact_12", "compact_14", "compact_14", "compact_16")
OBLONG_LAYOUTS: Tuple[str, ...] = ("compact_oblong_12", "compact_12")
# v0.9.1 sub-6px dense + standard archival mix
V091_PORTRAIT_LAYOUTS: Tuple[str, ...] = (
    "dense_archival_16", "dense_archival_18", "dense_archival_16",
    "compact_14", "compact_16", "compact_12", "portrait_14", "portrait_12",
)
V091_OBLONG_LAYOUTS: Tuple[str, ...] = (
    "dense_quartet", "dense_quartet", "dense_quartet",
    "compact_oblong_12", "compact_oblong_12", "oblong_12",
)
SQ_DENSE_LAYOUTS: Tuple[str, ...] = (
    "dense_quartet", "dense_quartet", "dense_quartet", "dense_quartet",
    "compact_oblong_12", "compact_oblong_12", "oblong_12",
)
SEPIA_WEIGHTED: Tuple[str, ...] = (
    "none", "none", "none", "none", "none",
    "aged", "aged", "aged",
    "faint_thin", "faint_thin",
)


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
    import build_iter14_manifest as b14  # type: ignore

    raw, norm, sha = g.load_eval_blocklist()
    suite_slugs = b14.load_suite31_hw_slugs()
    ns_idx = b14.load_northstar_eval_index()
    return g, b14, raw, norm, sha, suite_slugs, ns_idx


def discover_jobs(
    seed: int,
    pools: Sequence[Tuple[str, str, Tuple[str, ...]]] = POOLS,
    limit: Optional[int] = None,
    per_pool_cap: int = 5000,
    preset: str = "v09",
    max_xml_bytes: int = MAX_XML_BYTES,
    variants_per_score: int = 1,
) -> List[Dict[str, Any]]:
    """Eval-blocked, size-filtered, deduplicated, round-robin-interleaved score list."""
    g, b14, raw, norm, sha, suite_slugs, ns_idx = _load_blocklist()
    rng = random.Random(seed)
    by_pool: Dict[str, List[Path]] = {}
    seen: set = set()
    sq_pools = {"openscore_sq", "pdm_openscore_sq"}
    if preset == "archival_sq_dense":
        # Prioritize 4-staff string quartet & chamber/chorale pools
        active_pools = [p for p in pools if p[0] in ("openscore_sq", "pdm_openscore_sq", "bach_chorales", "big500", "mscx5000", "pdmx")]
    else:
        active_pools = list(pools)

    for name, root, exts in active_pools:
        rp = Path(root)
        if not rp.exists():
            continue
        ext_set = {e.lower() for e in exts}
        all_files: List[Path] = []
        for dirpath, _dirnames, filenames in os.walk(rp):
            for fn in filenames:
                if os.path.splitext(fn)[1].lower() in ext_set:
                    all_files.append(Path(dirpath) / fn)
        all_files.sort()
        rng.shuffle(all_files)
        found: List[Path] = []
        for p in all_files:
            if g.is_eval_blocked(p, raw, norm, sha, check_sha=False):
                continue
            slug = p.parent.name + "/" + p.stem
            if b14._match_eval_overlap(str(p), suite_slugs, ns_idx) or b14._match_eval_overlap(slug, suite_slugs, ns_idx):
                continue
            key = (name, g._norm_key(p.parent.name + "_" + p.stem))
            if key in seen:
                continue
            seen.add(key)
            found.append(p)
            if per_pool_cap and len(found) >= per_pool_cap:
                break
        by_pool[name] = found

    def _pool_max_bytes(pool_name: str) -> int:
        if preset in ("v091_archival", "archival_sq_dense") and pool_name in sq_pools:
            return max(max_xml_bytes, int(20.0 * 1024 * 1024))
        return max_xml_bytes

    out: List[Dict[str, Any]] = []
    if preset == "archival_sq_dense":
        # Emit all openscore_sq / pdm_openscore_sq scores first (expanded by variants_per_score),
        # then interleave fallback pools for extra 4-staff variety.
        v_sq = max(1, int(variants_per_score))
        for sq_name in ("openscore_sq", "pdm_openscore_sq"):
            for p in by_pool.get(sq_name, []):
                if not xml_size_ok(p, max_bytes=_pool_max_bytes(sq_name)):
                    continue
                for v_idx in range(v_sq):
                    out.append({"pool": sq_name, "score_path": str(p), "variant_idx": v_idx})
                    if limit and len(out) >= limit:
                        break
                if limit and len(out) >= limit:
                    break
        other_names = sorted(n for n in by_pool if n not in sq_pools)
        cur = {n: 0 for n in other_names}
        while not (limit and len(out) >= limit):
            prog = False
            for n in other_names:
                while cur[n] < len(by_pool[n]):
                    p = by_pool[n][cur[n]]
                    cur[n] += 1
                    if not xml_size_ok(p, max_bytes=_pool_max_bytes(n)):
                        continue
                    out.append({"pool": n, "score_path": str(p), "variant_idx": 0})
                    prog = True
                    break
            if not prog:
                break
    else:
        names = sorted(by_pool)
        cur = {n: 0 for n in names}
        while True:
            prog = False
            for n in names:
                while cur[n] < len(by_pool[n]):
                    p = by_pool[n][cur[n]]
                    cur[n] += 1
                    if not xml_size_ok(p, max_bytes=_pool_max_bytes(n)):
                        continue
                    out.append({"pool": n, "score_path": str(p), "variant_idx": 0})
                    prog = True
                    break
            if not prog:
                break
            if limit and len(out) >= limit:
                break

    stem_prefix = "hwsimv091sq" if preset == "archival_sq_dense" else ("hwsimv091t" if preset == "v091_archival" else "hwsimv09t")
    for i, j in enumerate(out):
        v_idx = int(j.get("variant_idx", 0))
        j["idx"] = i
        j["stem"] = "%s_%06d" % (stem_prefix, i)
        j["slug"] = Path(j["score_path"]).parent.name + "/" + Path(j["score_path"]).stem
        j["seed"] = int(hashlib.sha256(("%s|%d|%s|%d" % (preset, seed, j["score_path"], v_idx)).encode()).hexdigest()[:8], 16)
    return out


def sample_job_config(
    seed: int,
    preset: str = "v09",
    ink_contrast_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministic archival-dense (page size, compact/dense layout, ink/sepia) for a job seed."""
    r = random.Random(seed)
    if preset == "archival_sq_dense":
        # 4-staff landscape string quartet regime: aspect > 1.15 (1.17-1.44), dense sub-6px + compact
        w = 1500
        h = r.randint(1040, 1280)
        layout = SQ_DENSE_LAYOUTS[r.randrange(len(SQ_DENSE_LAYOUTS))]
        return {
            "page_w": w,
            "page_h": h,
            "archival_layout": layout,
            "sepia_mode": "none",
            "historical_era": False,
            "clean_paper": False,
            "preset": preset,
            "ink_contrast_mode": ink_contrast_mode,
        }
    if preset == "v091_archival":
        if r.random() < 0.60:
            w = r.randint(960, 1260)
            h = 1500
            layout = V091_PORTRAIT_LAYOUTS[r.randrange(len(V091_PORTRAIT_LAYOUTS))]
        else:
            w = 1500
            h = r.randint(1040, 1280)
            layout = V091_OBLONG_LAYOUTS[r.randrange(len(V091_OBLONG_LAYOUTS))]
        return {
            "page_w": w,
            "page_h": h,
            "archival_layout": layout,
            "sepia_mode": "none",
            "historical_era": False,
            "clean_paper": False,
            "preset": preset,
            "ink_contrast_mode": ink_contrast_mode,
        }
    if r.random() < 0.68:
        w = r.randint(940, 1290)
        h = 1500
        layout = PORTRAIT_LAYOUTS[r.randrange(len(PORTRAIT_LAYOUTS))]
    else:
        w = 1500
        h = r.randint(1040, 1260)
        layout = OBLONG_LAYOUTS[r.randrange(len(OBLONG_LAYOUTS))]
    return {
        "page_w": w,
        "page_h": h,
        "archival_layout": layout,
        "sepia_mode": SEPIA_WEIGHTED[r.randrange(len(SEPIA_WEIGHTED))],
        "historical_era": False,
        "clean_paper": False,
        "preset": preset,
        "ink_contrast_mode": ink_contrast_mode,
    }


def _patch_sim() -> None:
    from hw_score_sim import renderer as hw_renderer

    for rel in (
        "release/assembly-serialize.exe",
        "release/assembly-serialize",
        "debug/assembly-serialize.exe",
        "debug/assembly-serialize",
    ):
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


def _load_legacy_vocab(vocab_path: Path) -> Set[str]:
    return set(json.loads(vocab_path.read_text(encoding="utf-8"))["vocab"]) | set(_SPECIALS)


def _render_one(job: Dict[str, Any], vocab: Set[str], mods: Dict[str, Any]) -> Dict[str, Any]:
    bekern_canon = mods["bekern_canon"]
    mvd_data = mods["mvd_data"]
    parse_score = mods["parse_score"]
    render_score_handwritten = mods["render_score_handwritten"]
    ScribeSampler = mods["ScribeSampler"]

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
    min_parts = int(job.get("min_parts", 1))
    if len(parsed.parts) < min_parts:
        return {"stem": stem, "ok": False, "error": "too_few_parts:%d" % len(parsed.parts)}
    if len(parsed.parts) > job.get("max_parts", 6):
        return {"stem": stem, "ok": False, "error": "too_many_parts:%d" % len(parsed.parts)}

    preset = str(cfg.get("preset", "v09"))
    ink_mode = cfg.get("ink_contrast_mode")
    if preset in ("v091_archival", "archival_sq_dense"):
        sampler = ScribeSampler(
            "wild_archive",
            master_seed=int(job["seed"]),
            historical_era=bool(cfg["historical_era"]),
            dense_archival=True,
            archival_layout=cfg["archival_layout"],
            archival_diversity=True,
            scan_ink=True,
            ink_contrast_mode=ink_mode if ink_mode is not None else "mixed",
            scanner_border_prob=0.28,
            bottom_blank_staves_prob=0.28,
        )
    else:
        sampler_kwargs: Dict[str, Any] = {
            "master_seed": int(job["seed"]),
            "historical_era": bool(cfg["historical_era"]),
            "dense_archival": True,
            "archival_layout": cfg["archival_layout"],
            "archival_diversity": True,
            "scan_ink": True,
            "sepia_mode": cfg["sepia_mode"],
        }
        if ink_mode is not None:
            sampler_kwargs["ink_contrast_mode"] = ink_mode
        sampler = ScribeSampler("wild_archive", **sampler_kwargs)
    style, rseed = sampler.sample(stem, int(job.get("variant_idx", 0)))
    tmp_png = work / "page.png"
    gt = render_score_handwritten(
        score_path=score,
        style_name=style,
        out_png=tmp_png,
        seed=rseed,
        page_w=int(cfg["page_w"]),
        page_h=int(cfg["page_h"]),
        export_train_dir=work / "strips",
        clean_paper=bool(cfg["clean_paper"]),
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
        raw_text = Path(e["bekern"]).read_text(encoding="utf-8")
        canon = bekern_canon.canonicalize_bekern_text(raw_text)
        if raw_text.endswith("\n") and not canon.endswith("\n"):
            canon += "\n"
        toks = canon.split()
        if not toks:
            return {"stem": stem, "ok": False, "error": "bekern_empty_sys%d" % k}
        oov = set(toks) - vocab
        if oov:
            return {"stem": stem, "ok": False, "error": "bekern_oov_sys%d:%s" % (k, ",".join(sorted(oov))[:80])}
        try:
            mvd_data.encode(toks)
        except Exception as exc:  # noqa: BLE001
            return {"stem": stem, "ok": False, "error": "bekern_encode_sys%d:%s" % (k, str(exc)[:80])}
        if sum(1 for t in toks if t == "bar") != n_meas:
            return {"stem": stem, "ok": False, "error": "barline_mismatch_sys%d" % k}
        n_tokens += len(toks)
        dst = labels / ("%s_s%d-bekern.txt" % (stem, k))
        _atomic_write(dst, canon.encode("utf-8"))
        bek_out.append(str(dst))

    sps = [float(st["sp"]) for s in nonblank for st in s["staves"]]
    sp_mean = sum(sps) / len(sps)
    mx = max(int(gt["page_w"]), int(gt["page_h"]))
    sp_1024 = sp_mean * 1024.0 / float(mx)

    has_clef_c3 = any("clef-C-3" in Path(bp).read_text(encoding="utf-8") for bp in bek_out)
    final_png = pages / (stem + ".png")
    final_json = pages / (stem + ".json")
    _atomic_copy(tmp_png, final_png)
    _atomic_write(final_json, json.dumps(gt).encode("utf-8"))
    shutil.rmtree(work, ignore_errors=True)
    return {
        "stem": stem,
        "ok": True,
        "image": str(final_png),
        "gt_json": str(final_json),
        "bekerns": bek_out,
        "n_systems": len(nonblank),
        "n_staves": sum(len(s["staves"]) for s in nonblank),
        "n_parts": len(parsed.parts),
        "has_clef_c3": bool(has_clef_c3),
        "n_tokens": n_tokens,
        "width": int(gt["page_w"]),
        "height": int(gt["page_h"]),
        "aspect": round(float(gt["page_w"]) / max(1.0, float(gt["page_h"])), 3),
        "style": gt.get("style"),
        "archival_layout": gt.get("archival_layout_profile"),
        "hairline_ink_mode": gt.get("hairline_ink_mode"),
        "scanner_border_mode": gt.get("scanner_border_mode"),
        "n_blank_prerule_staves": int(gt.get("n_blank_prerule_staves", 0)),
        "sepia_mode": gt.get("sepia_mode"),
        "clean_paper": bool(cfg["clean_paper"]),
        "sp_gt_mean": round(sp_mean, 3),
        "sp_1024": round(sp_1024, 3),
    }


def worker_loop(vocab_path: Path) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if str(_MVD) not in sys.path:
        sys.path.insert(0, str(_MVD))
    import bekern_canon  # type: ignore
    import data as mvd_data  # type: ignore
    from hw_score_sim import parse_score, render_score_handwritten
    from hw_score_sim.sampler import ScribeSampler

    _patch_sim()
    vocab = _load_legacy_vocab(vocab_path)
    mods = {
        "bekern_canon": bekern_canon,
        "mvd_data": mvd_data,
        "parse_score": parse_score,
        "render_score_handwritten": render_score_handwritten,
        "ScribeSampler": ScribeSampler,
    }
    sys.stdout.write("READY\n")
    sys.stdout.flush()
    for line in sys.stdin:
        p_str = line.strip()
        if not p_str or p_str == "QUIT":
            break
        job = json.loads(Path(p_str).read_text(encoding="utf-8"))
        res_path = Path(job["result_path"])
        try:
            res = _render_one(job, vocab, mods)
        except Exception as exc:  # noqa: BLE001
            res = {"stem": job["stem"], "ok": False, "error": "exception: %s" % str(exc)[:300]}
        _atomic_write(res_path, json.dumps(res).encode("utf-8"))
        gc.collect()
        sys.stdout.write("DONE %s\n" % job["stem"])
        sys.stdout.flush()
    return 0


def tree_rss(proc: Any) -> int:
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


class WorkerSlot:
    def __init__(self, popen: subprocess.Popen) -> None:
        self.popen = popen
        self.job: Optional[Dict[str, Any]] = None
        self.started: float = 0.0
        self.jobs_done: int = 0
        self.done_event = threading.Event()
        self.ready = False
        self.closed = False
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        assert self.popen.stdout is not None
        for raw in self.popen.stdout:
            line = raw.strip()
            if line == "READY":
                self.ready = True
            elif line.startswith("DONE "):
                self.done_event.set()
        self.closed = True
        self.done_event.set()

    def dispatch(self, job: Dict[str, Any]) -> None:
        self.job = job
        self.started = time.time()
        self.done_event.clear()
        assert self.popen.stdin is not None
        self.popen.stdin.write(job["job_file"] + "\n")
        self.popen.stdin.flush()

    def shutdown(self) -> None:
        import psutil

        try:
            if self.popen.stdin and not self.popen.stdin.closed:
                self.popen.stdin.write("QUIT\n")
                self.popen.stdin.flush()
                self.popen.stdin.close()
        except Exception:
            pass
        try:
            self.popen.wait(timeout=2)
        except Exception:
            try:
                kill_tree(psutil.Process(self.popen.pid))
            except Exception:
                pass
            try:
                self.popen.wait(timeout=2)
            except Exception:
                pass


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
    done_ok = load_done_stems(index_path)
    done_fail = load_done_stems(fail_path)
    done = done_ok | done_fail
    preset = "archival_sq_dense" if args.target_4staff_landscape else args.preset
    eff_min_parts = args.min_parts if args.min_parts is not None else (4 if preset == "archival_sq_dense" else (2 if preset == "v091_archival" else 1))
    eff_max_parts = args.max_parts if args.max_parts is not None else (4 if preset == "archival_sq_dense" else 6)
    eff_variants = args.variants_per_score if args.variants_per_score is not None else (6 if preset == "archival_sq_dense" else 1)
    max_xml_bytes = int(args.max_xml_mb * 1024 * 1024)
    jobs = [
        j
        for j in discover_jobs(
            args.seed,
            limit=None,
            per_pool_cap=5000,
            preset=preset,
            max_xml_bytes=max_xml_bytes,
            variants_per_score=eff_variants,
        )
        if j["stem"] not in done
    ]
    print(
        f"preset={preset} ink_contrast_mode={args.ink_contrast_mode} min_parts={eff_min_parts} "
        f"max_parts={eff_max_parts} variants={eff_variants} "
        f"jobs available: {len(jobs)} already_ok: {len(done_ok)} already_fail: {len(done_fail)}",
        flush=True,
    )

    t0 = time.time()
    deadline = t0 + args.max_minutes * 60.0
    total_cap = int(args.max_rss_gb * 1024 ** 3)
    worker_cap = int(args.max_worker_rss_gb * 1024 ** 3)
    me = psutil.Process()
    n_ok = len(done_ok)
    n_fail = 0
    n_killed_rss = 0
    queue = list(jobs)
    last_log = t0
    peak = 0

    def spawn_worker() -> WorkerSlot:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        p = subprocess.Popen(
            [sys.executable, "-u", str(_THIS), "--worker-loop", str(args.vocab)],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        return WorkerSlot(p)

    def finish_job(job: Dict[str, Any], elapsed_s: float, error: Optional[str] = None) -> None:
        nonlocal n_ok, n_fail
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
        row = {
            "stem": job["stem"],
            "source_pool": job["pool"],
            "source_slug": job["slug"],
            "source_score": job["score_path"],
            "seed": job["seed"],
            "elapsed_s": round(elapsed_s, 1),
        }
        if res.get("ok"):
            src_tag = "hwsim_v091_sq" if preset == "archival_sq_dense" else ("hwsim_v091" if preset == "v091_archival" else "hwsim_v09")
            row.update(
                {
                    "page": res["image"],
                    "gt_json": res["gt_json"],
                    "label_paths": res["bekerns"],
                    "style": res.get("style"),
                    "archival_layout": res.get("archival_layout"),
                    "hairline_ink_mode": res.get("hairline_ink_mode"),
                    "scanner_border_mode": res.get("scanner_border_mode"),
                    "n_blank_prerule_staves": res.get("n_blank_prerule_staves", 0),
                    "sepia_mode": res.get("sepia_mode"),
                    "n_systems": res["n_systems"],
                    "n_staves": res["n_staves"],
                    "n_parts": res.get("n_parts"),
                    "has_clef_c3": res.get("has_clef_c3", False),
                    "n_tokens": res["n_tokens"],
                    "width": res["width"],
                    "height": res["height"],
                    "aspect": res.get("aspect"),
                    "sp_gt_mean": res["sp_gt_mean"],
                    "sp_1024": res["sp_1024"],
                    "bekern_version": "v2a",
                    "bekern_canon": True,
                    "domain": "synth_hw",
                    "source": src_tag,
                }
            )
            with open(index_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            n_ok += 1
        else:
            row["error"] = res.get("error")
            with open(fail_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            n_fail += 1

    workers: List[WorkerSlot] = [spawn_worker() for _ in range(args.workers)]
    try:
        while True:
            stopping = time.time() >= deadline or bool(args.max_pages and n_ok >= args.max_pages) or not queue
            active_jobs = sum(1 for w in workers if w.job is not None)
            if stopping and active_jobs == 0:
                break

            # Dispatch to idle ready workers
            for w in list(workers):
                if stopping or not queue:
                    break
                if w.closed or w.popen.poll() is not None:
                    if w.job is not None:
                        finish_job(w.job, time.time() - w.started, error="worker_crashed")
                        w.job = None
                    w.shutdown()
                    workers.remove(w)
                    workers.append(spawn_worker())
                    continue
                if w.job is None and w.ready:
                    if w.jobs_done >= args.recycle_after:
                        w.shutdown()
                        workers.remove(w)
                        workers.append(spawn_worker())
                        continue
                    job = queue.pop(0)
                    job["cfg"] = sample_job_config(job["seed"], preset=preset, ink_contrast_mode=args.ink_contrast_mode)
                    job["out_dir"] = str(out)
                    job["min_parts"] = eff_min_parts
                    job["max_parts"] = eff_max_parts
                    job["job_file"] = str(out / "jobs" / (job["stem"] + ".job.json"))
                    job["result_path"] = str(out / "jobs" / (job["stem"] + ".result.json"))
                    Path(job["job_file"]).write_text(json.dumps(job), encoding="utf-8")
                    w.dispatch(job)

            time.sleep(0.1)

            # Check completions & timeouts
            for w in list(workers):
                if w.job is None:
                    continue
                if w.done_event.is_set():
                    job = w.job
                    el = time.time() - w.started
                    w.job = None
                    w.jobs_done += 1
                    err = "worker_closed" if (w.closed or w.popen.poll() is not None) else None
                    finish_job(job, el, error=err)
                    if err is not None:
                        w.shutdown()
                        workers.remove(w)
                        if not stopping:
                            workers.append(spawn_worker())
                elif time.time() - w.started > args.page_timeout:
                    job = w.job
                    el = time.time() - w.started
                    w.job = None
                    kill_tree(psutil.Process(w.popen.pid))
                    w.shutdown()
                    workers.remove(w)
                    finish_job(job, el, error="timeout_%ds" % args.page_timeout)
                    if not stopping:
                        workers.append(spawn_worker())

            # Per-worker RSS cap (> 3.0 GB)
            for w in list(workers):
                if w.popen.poll() is None:
                    wrss = tree_rss(psutil.Process(w.popen.pid))
                    if wrss > worker_cap:
                        job = w.job
                        el = (time.time() - w.started) if job else 0.0
                        w.job = None
                        kill_tree(psutil.Process(w.popen.pid))
                        w.shutdown()
                        workers.remove(w)
                        n_killed_rss += 1
                        if job is not None:
                            finish_job(job, el, error="worker_rss_killed_%.1fGB" % (wrss / 1024 ** 3))
                        if not stopping:
                            workers.append(spawn_worker())

            # Total RSS watchdog (< 12.0 GB)
            total = tree_rss(me)
            peak = max(peak, total)
            if total > total_cap and workers:
                victim = max(
                    workers,
                    key=lambda w: tree_rss(psutil.Process(w.popen.pid)) if w.popen.poll() is None else 0,
                )
                job = victim.job
                el = (time.time() - victim.started) if job else 0.0
                victim.job = None
                kill_tree(psutil.Process(victim.popen.pid))
                victim.shutdown()
                workers.remove(victim)
                n_killed_rss += 1
                if job is not None:
                    finish_job(job, el, error="total_rss_killed_%.1fGB" % (total / 1024 ** 3))
                if not stopping:
                    workers.append(spawn_worker())

            if time.time() - last_log > 60:
                last_log = time.time()
                elapsed_m = (time.time() - t0) / 60.0
                rate = (n_ok - len(done_ok)) / max(elapsed_m, 1e-6)
                running = sum(1 for w in workers if w.job is not None)
                print(
                    "[%.1f min] ok=%d fail=%d rss_kill=%d running=%d rate=%.1f/min total_rss=%.1fGB peak=%.1fGB"
                    % (elapsed_m, n_ok, n_fail, n_killed_rss, running, rate, total / 1024 ** 3, peak / 1024 ** 3),
                    flush=True,
                )
    finally:
        for w in workers:
            w.shutdown()

    elapsed_m = (time.time() - t0) / 60.0
    print(
        "DONE elapsed=%.2fmin ok=%d fail=%d rss_kill=%d peak_rss=%.1fGB"
        % (elapsed_m, n_ok, n_fail, n_killed_rss, peak / 1024 ** 3),
        flush=True,
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker-loop", default=None, help="internal: persistent worker loop with vocab path")
    ap.add_argument("--out-dir", default=r"D:\tmp\hwsim-v09-train")
    ap.add_argument("--vocab", default=str(_DEFAULT_VOCAB))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--recycle-after", type=int, default=25)
    ap.add_argument("--max-minutes", type=float, default=36.0)
    ap.add_argument("--max-pages", type=int, default=2800)
    ap.add_argument("--max-rss-gb", type=float, default=12.0)
    ap.add_argument("--max-worker-rss-gb", type=float, default=3.0)
    ap.add_argument("--page-timeout", type=int, default=180)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument(
        "--preset",
        choices=("v09", "v091_archival", "archival_sq_dense"),
        default="v09",
        help="Sampling/layout preset: v09 (legacy), v091_archival (mixed dense+hairline+borders), archival_sq_dense (4-staff landscape quartets)",
    )
    ap.add_argument(
        "--target-4staff-landscape",
        action="store_true",
        help="Alias for --preset archival_sq_dense (prioritizes openscore_sq / 4-staff landscape aspect>1.15 / clef-C-3)",
    )
    ap.add_argument("--min-parts", type=int, default=None, help="Minimum parts per score (default: 4 in archival_sq_dense, 2 in v091_archival, 1 in v09)")
    ap.add_argument("--max-parts", type=int, default=None, help="Maximum parts per score (default: 4 in archival_sq_dense, 6 otherwise)")
    ap.add_argument("--variants-per-score", type=int, default=None, help="Distinct scribe/layout variants per openscore_sq score (default: 6 in archival_sq_dense)")
    ap.add_argument("--max-xml-mb", type=float, default=1.5, help="Max uncompressed XML size in MB (openscore_sq automatically allows up to 20 MB in v091 presets)")
    ap.add_argument(
        "--ink-contrast-mode",
        choices=("mixed", "bold", "faint_sepia", "pencil_hairline", "faint_sepia_bleed"),
        default=None,
        help="Optional override for ScribeSampler ink_contrast_mode (default: None = preset default)",
    )
    args = ap.parse_args(argv)
    if args.worker_loop:
        return worker_loop(Path(args.worker_loop))
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

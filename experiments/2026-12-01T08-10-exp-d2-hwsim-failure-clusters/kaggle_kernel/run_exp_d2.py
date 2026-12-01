#!/usr/bin/env python3
"""EXP-D2 (Kaggle CPU, 0 GPU quota): Generate 4,500 Targeted `hw-score-sim` v0.9.8
Failure-Cluster Pages across the 4 exact `suite31_hw` failure clusters and upload
compact RGB JPEG (Q=88) `.tar` shards + `manifest_exp_d2.jsonl` to HF
`datasets/iter17a/exp_d2_hwsim_v098/`.

4 Failure Clusters (1,125 pages each = 4,500 total):
  1. `faint_sepia_bleed`         : faint iron-gall sepia + verso bleed-through (0.12-0.26)
  2. `dense_archival_8_12st`     : dense 8-12 staff portrait & oblong archival
  3. `sq_4st_landscape`          : 4-staff landscape string-quartet & chamber (bordered)
  4. `high_bleed_sepia_irongall` : high-ink-bleed oxidized sepia / warm iron-gall (0.16-0.28)

Invariants enforced:
  - 0 eval overlap (pre-filtered permissive pool + runtime blocklist check).
  - 0 OOV against `web/models/iter15/vocab.json`, canonicalized via `bekern_canon`.
  - Exact barline-count == measure-count check per system.
  - RGB JPEG Q=88 + per-system `-bekern.txt` labels packed into `.tar` shards <= 1.5 GB.
  - Incremental shard upload to HF + local cleanup so disk stays < 3 GB (20 GB Kaggle limit).
  - Soft time budget (`--max-minutes 660`, 11h) so partial progress is always flushed cleanly.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime, timezone
import gc
import glob
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

EXP_ID = "2026-12-01T08-10-exp-d2-hwsim-failure-clusters"
HF_REPO_ID = "gregoreesmaa/sheet-music-converter-omr"
HF_POOL_TAR = "datasets/iter17a/exp_d2_source_scores_pool.tar.gz"
HF_OUT_PREFIX = "datasets/iter17a/exp_d2_hwsim_v098"
HF_RUN_LEDGER = f"runs/{EXP_ID}.json"

REPO_GIT_URL = "https://github.com/gregoreesmaa/sheet-music-converter.git"
HWSIM_GIT_URL = "https://github.com/gregoreesmaa/hw-score-sim.git"
MSCZ_GIT_URL = "https://github.com/gregoreesmaa/mscz-rs.git"

WORK_ROOT = Path("/tmp/work_exp_d2")
SPECIALS = ("<pad>", "<bos>", "<eos>", "<sys>", "<staff>")

CLUSTERS: Tuple[str, ...] = (
    "faint_sepia_bleed",
    "dense_archival_8_12st",
    "sq_4st_landscape",
    "high_bleed_sepia_irongall",
)

DENSE_PORTRAIT_LAYOUTS: Tuple[str, ...] = (
    "dense_archival_16",
    "dense_archival_18",
    "dense_archival_16",
    "compact_16",
    "compact_18",
    "compact_14",
)
DENSE_OBLONG_LAYOUTS: Tuple[str, ...] = (
    "dense_quartet",
    "compact_oblong_12",
    "compact_oblong_12",
    "oblong_12",
)
FAINT_PORTRAIT_LAYOUTS: Tuple[str, ...] = (
    "compact_12",
    "compact_14",
    "dense_archival_16",
    "portrait_12",
)
FAINT_OBLONG_LAYOUTS: Tuple[str, ...] = (
    "compact_oblong_12",
    "dense_quartet",
    "oblong_12",
)
SQ_LAYOUTS: Tuple[str, ...] = (
    "dense_quartet",
    "dense_quartet",
    "dense_quartet",
    "compact_oblong_12",
    "compact_oblong_12",
    "oblong_12",
)

EVAL_FORBIDDEN_SUBSTRINGS: Tuple[str, ...] = (
    "mozart-k458",
    "k458",
    "suite31",
    "gate20",
    "northstar",
    "beethoven-op135",
    "mozart-k464",
    "mozart-k387",
    "mozart-k421",
    "schubert-d810",
    "vetement-du-blesse",
    "berceuse-heroique",
    "lindaraja",
)

_WORKER_CTX: Dict[str, Any] = {}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    print(f"[{_utc_now()}] [EXP-D2] {msg}", flush=True)


def _sys_health_str(work_root: Path) -> str:
    parts: List[str] = []
    try:
        du = shutil.disk_usage(work_root)
        parts.append(f"disk_free={du.free / (1024**3):.1f}GB")
    except OSError:
        pass
    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    parts.append(f"mem_avail={kb / (1024**2):.1f}GB")
                    break
    except OSError:
        pass
    return " ".join(parts)


def _run_cmd(
    cmd: Any,
    *,
    shell: bool = False,
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
) -> None:
    disp = cmd if isinstance(cmd, str) else " ".join(str(x) for x in cmd)
    _log(f"$ {disp}")
    subprocess.run(cmd, shell=shell, cwd=str(cwd) if cwd else None, env=env, check=True)


def _read_hf_token() -> str:
    """Read HF_TOKEN cleanly from env, private Kaggle dataset, or Kaggle secrets (never print)."""
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    for p in sorted(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)):
        try:
            cand = Path(p).read_text(encoding="utf-8").strip()
            if cand:
                return cand
        except OSError:
            continue
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        cand = (UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
        if cand:
            return cand
    except Exception:
        pass
    raise RuntimeError(
        "HF_TOKEN not found in env, /kaggle/input/**/hf_token.txt, or kaggle_secrets."
    )


def _ensure_python_deps() -> None:
    needed: List[str] = []
    for mod, pkg in [
        ("huggingface_hub", "huggingface_hub"),
        ("PIL", "pillow"),
        ("numpy", "numpy"),
    ]:
        try:
            __import__(mod)
        except ImportError:
            needed.append(pkg)
    if needed:
        _run_cmd([sys.executable, "-m", "pip", "install", "-q", *needed])


def _setup_repos_and_rust(
    work_root: Path,
    local_repo: Optional[Path] = None,
    local_hwsim: Optional[Path] = None,
) -> Tuple[Path, Path, Path]:
    work_root.mkdir(parents=True, exist_ok=True)

    if local_repo is not None:
        repo_root = local_repo.resolve()
    else:
        repo_root = work_root / "sheet-music-converter"
        if not (repo_root / ".git").exists():
            _run_cmd(["git", "clone", "--depth", "1", "--branch", "master", "--single-branch", REPO_GIT_URL, str(repo_root)])
        else:
            _run_cmd(["git", "fetch", "--depth", "1", "origin", "master"], cwd=repo_root)
            _run_cmd(["git", "checkout", "-B", "master", "FETCH_HEAD"], cwd=repo_root)

    if local_hwsim is not None:
        hwsim_root = local_hwsim.resolve()
    else:
        hwsim_root = work_root / "hw-score-sim"
        if not (hwsim_root / ".git").exists():
            _run_cmd(["git", "clone", "--depth", "1", "--branch", "main", "--single-branch", HWSIM_GIT_URL, str(hwsim_root)])
        else:
            _run_cmd(["git", "fetch", "--depth", "1", "origin", "main"], cwd=hwsim_root)
            _run_cmd(["git", "checkout", "-B", "main", "FETCH_HEAD"], cwd=hwsim_root)

    # Locate or build assembly-serialize binary
    aser_bin: Optional[Path] = None
    for rel in (
        "release/assembly-serialize.exe",
        "release/assembly-serialize",
        "debug/assembly-serialize.exe",
        "debug/assembly-serialize",
    ):
        cand = repo_root / "converter" / "assembly-serialize" / "target" / rel
        if cand.exists():
            aser_bin = cand
            break

    if aser_bin is None:
        mscz_root = repo_root.parent / "mscz-rs"
        if not (mscz_root / ".git").exists():
            _run_cmd(["git", "clone", "--depth", "1", MSCZ_GIT_URL, str(mscz_root)])
        cargo_bin_dir = Path.home() / ".cargo" / "bin"
        env = os.environ.copy()
        env["PATH"] = f"{cargo_bin_dir}:{env.get('PATH', '')}"
        if shutil.which("cargo", path=env["PATH"]) is None:
            _log("Installing minimal Rust toolchain via rustup...")
            _run_cmd(
                "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs "
                "| sh -s -- -y --default-toolchain stable --profile minimal",
                shell=True,
                env=env,
            )
        aser_manifest = repo_root / "converter" / "assembly-serialize" / "Cargo.toml"
        _run_cmd(["cargo", "build", "--release", "--manifest-path", str(aser_manifest)], env=env)
        aser_bin = aser_manifest.parent / "target" / "release" / "assembly-serialize"

    assert aser_bin is not None and aser_bin.exists(), f"Missing assembly-serialize binary: {aser_bin}"
    assert (hwsim_root / "src" / "hw_score_sim").exists(), f"Missing hw_score_sim in {hwsim_root}"
    return repo_root, hwsim_root, aser_bin


def _download_and_unpack_pool(work_root: Path, hf_token: str) -> Path:
    from huggingface_hub import hf_hub_download

    pool_dir = work_root / "pool"
    idx_path = pool_dir / "pool_index.jsonl"
    if idx_path.exists():
        _log(f"Reusing existing unpacked pool at {pool_dir}")
        return pool_dir

    pool_dir.mkdir(parents=True, exist_ok=True)
    _log(f"Downloading {HF_POOL_TAR} from HF {HF_REPO_ID}...")
    tar_path = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=HF_POOL_TAR,
            repo_type="dataset",
            token=hf_token,
            local_dir=str(work_root / "hf_dl"),
        )
    )
    _log(f"Unpacking {tar_path} ({tar_path.stat().st_size / (1024*1024):.1f} MB)...")
    with tarfile.open(tar_path, "r:gz") as tf:
        try:
            tf.extractall(pool_dir, filter="data")
        except TypeError:
            tf.extractall(pool_dir)
    # Immediately remove tar to preserve Kaggle 20 GB disk budget
    try:
        tar_path.unlink()
    except OSError:
        pass
    shutil.rmtree(work_root / "hf_dl", ignore_errors=True)
    assert idx_path.exists(), f"pool_index.jsonl missing after unpack in {pool_dir}"
    return pool_dir


def _is_forbidden_eval(slug: str, rel_path: str) -> bool:
    low = (slug + " " + rel_path).lower()
    return any(sub in low for sub in EVAL_FORBIDDEN_SUBSTRINGS)


def _build_cluster_jobs(
    pool_dir: Path,
    target_per_cluster: Dict[str, int],
    seed: int = 20261201,
) -> List[Dict[str, Any]]:
    idx_path = pool_dir / "pool_index.jsonl"
    entries: List[Dict[str, Any]] = []
    with idx_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if _is_forbidden_eval(str(row.get("slug", "")), str(row.get("rel_path", ""))):
                continue
            score_p = pool_dir / row["rel_path"]
            if score_p.exists():
                row["abs_path"] = str(score_p)
                entries.append(row)

    rng = random.Random(seed)
    sq_entries = [e for e in entries if e["pool"] in ("openscore_sq", "pdm_openscore_sq")]
    chorale_entries = [e for e in entries if e["pool"] == "bach_chorales"]
    general_entries = [e for e in entries if e["pool"] not in ("openscore_sq", "pdm_openscore_sq")]

    rng.shuffle(sq_entries)
    rng.shuffle(chorale_entries)
    rng.shuffle(general_entries)

    # Oversample job candidates (~1.45x) per cluster so skips/parse errors still hit exact target
    jobs: List[Dict[str, Any]] = []

    def _make_job(cluster: str, entry: Dict[str, Any], variant_idx: int, serial: int) -> Dict[str, Any]:
        jseed = int(
            hashlib.sha256(f"exp_d2|{seed}|{cluster}|{entry['rel_path']}|{variant_idx}|{serial}".encode()).hexdigest()[:8],
            16,
        )
        return {
            "cluster": cluster,
            "pool": entry["pool"],
            "slug": entry["slug"],
            "score_path": entry["abs_path"],
            "variant_idx": variant_idx,
            "seed": jseed,
            "serial": serial,
        }

    # Build round-robin across clusters so early shards already contain balanced 4-cluster mix!
    per_cluster_queues: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CLUSTERS}

    # Cluster 3 (sq_4st_landscape): prioritize SQ scores (up to 10 variants each) + chorales + general
    c_sq = "sq_4st_landscape"
    need_sq = int(target_per_cluster.get(c_sq, 0) * 3.0) + 64
    serial = 0
    for v_idx in range(10):
        for e in sq_entries:
            if len(per_cluster_queues[c_sq]) >= need_sq:
                break
            per_cluster_queues[c_sq].append(_make_job(c_sq, e, v_idx, serial))
            serial += 1
    for v_idx in range(3):
        for e in chorale_entries + general_entries:
            if len(per_cluster_queues[c_sq]) >= need_sq:
                break
            per_cluster_queues[c_sq].append(_make_job(c_sq, e, v_idx, serial))
            serial += 1

    # Other 3 clusters: partition general_entries cleanly so distinct scores are maximized
    other_clusters = ("faint_sepia_bleed", "dense_archival_8_12st", "high_bleed_sepia_irongall")
    all_gen = list(general_entries) + list(sq_entries)
    for c_idx, cname in enumerate(other_clusters):
        need = int(target_per_cluster.get(cname, 0) * 3.0) + 64
        # Offset into all_gen so each cluster sees different primary scores first
        offset = (c_idx * len(all_gen)) // len(other_clusters)
        rotated = all_gen[offset:] + all_gen[:offset]
        v_idx = 0
        while len(per_cluster_queues[cname]) < need and rotated:
            for e in rotated:
                if len(per_cluster_queues[cname]) >= need:
                    break
                per_cluster_queues[cname].append(_make_job(cname, e, v_idx, serial))
                serial += 1
            v_idx += 1

    # Interleave across the 4 clusters
    max_q = max((len(q) for q in per_cluster_queues.values()), default=0)
    for i in range(max_q):
        for cname in CLUSTERS:
            q = per_cluster_queues[cname]
            if i < len(q):
                jobs.append(q[i])
    return jobs


def _sample_cluster_params(cluster: str, seed: int) -> Dict[str, Any]:
    r = random.Random(seed)
    if cluster == "faint_sepia_bleed":
        if r.random() < 0.65:
            w, h = r.randint(960, 1260), 1500
            layout = FAINT_PORTRAIT_LAYOUTS[r.randrange(len(FAINT_PORTRAIT_LAYOUTS))]
        else:
            w, h = 1500, r.randint(1040, 1280)
            layout = FAINT_OBLONG_LAYOUTS[r.randrange(len(FAINT_OBLONG_LAYOUTS))]
        return {
            "page_w": w,
            "page_h": h,
            "sampler_kwargs": {
                "preset": "wild_archive",
                "master_seed": seed,
                "archival_preset": "faint_sepia_bleed",
                "archival_layout": layout,
                "ink_contrast_mode": "faint_sepia_bleed",
                "verso_bleed": round(r.uniform(0.12, 0.26), 4),
                "scanner_border_prob": 0.30,
                "bottom_blank_staves_prob": 0.30,
            },
            "min_parts": 1,
            "max_parts": 6,
        }

    if cluster == "dense_archival_8_12st":
        if r.random() < 0.62:
            w, h = r.randint(980, 1280), 1500
            layout = DENSE_PORTRAIT_LAYOUTS[r.randrange(len(DENSE_PORTRAIT_LAYOUTS))]
        else:
            w, h = 1500, r.randint(1040, 1280)
            layout = DENSE_OBLONG_LAYOUTS[r.randrange(len(DENSE_OBLONG_LAYOUTS))]
        return {
            "page_w": w,
            "page_h": h,
            "sampler_kwargs": {
                "preset": "wild_archive",
                "master_seed": seed,
                "dense_archival": True,
                "archival_layout": layout,
                "archival_diversity": True,
                "scan_ink": True,
                "ink_contrast_mode": "mixed",
                "scanner_border_prob": 0.30,
                "bottom_blank_staves_prob": 0.30,
            },
            "min_parts": 1,
            "max_parts": 6,
        }

    if cluster == "sq_4st_landscape":
        w, h = 1500, r.randint(1040, 1280)
        layout = SQ_LAYOUTS[r.randrange(len(SQ_LAYOUTS))]
        return {
            "page_w": w,
            "page_h": h,
            "sampler_kwargs": {
                "preset": "wild_archive",
                "master_seed": seed,
                "archival_preset": "dense_quartet",
                "archival_layout": layout,
                "ink_contrast_mode": "mixed",
                "scanner_border_prob": 0.35,
                "bottom_blank_staves_prob": 0.25,
            },
            "min_parts": 2,
            "max_parts": 6,
        }

    # cluster == "high_bleed_sepia_irongall"
    if r.random() < 0.60:
        w, h = r.randint(960, 1260), 1500
        layout = DENSE_PORTRAIT_LAYOUTS[r.randrange(len(DENSE_PORTRAIT_LAYOUTS))]
    else:
        w, h = 1500, r.randint(1040, 1280)
        layout = DENSE_OBLONG_LAYOUTS[r.randrange(len(DENSE_OBLONG_LAYOUTS))]
    sepia_mode = "aged" if r.random() < 0.60 else "faint_thin"
    ink_mode = ("faint_sepia", "faint_sepia_bleed", "mixed")[r.randrange(3)]
    return {
        "page_w": w,
        "page_h": h,
        "sampler_kwargs": {
            "preset": "wild_archive",
            "master_seed": seed,
            "dense_archival": True,
            "archival_layout": layout,
            "archival_diversity": True,
            "scan_ink": True,
            "sepia_mode": sepia_mode,
            "ink_contrast_mode": ink_mode,
            "verso_bleed": round(r.uniform(0.16, 0.28), 4),
            "scanner_border_prob": 0.35,
            "bottom_blank_staves_prob": 0.25,
        },
        "min_parts": 1,
        "max_parts": 6,
    }


def _init_worker(repo_root_s: str, hwsim_root_s: str, aser_bin_s: str, vocab_path_s: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    repo_root = Path(repo_root_s)
    hwsim_src = Path(hwsim_root_s) / "src"
    mvd_dir = repo_root / "tmp-train" / "mvd"
    for p in (str(hwsim_src), str(mvd_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import bekern_canon  # type: ignore
    from hw_score_sim import renderer as hw_renderer  # type: ignore
    from hw_score_sim.musescore_compat import parse_score  # type: ignore
    from hw_score_sim.renderer import render_score_handwritten  # type: ignore
    from hw_score_sim.sampler import ScribeSampler  # type: ignore

    aser_p = Path(aser_bin_s)
    hw_renderer._find_assembly_serialize_bin = lambda _b=aser_p: _b  # type: ignore[assignment]

    vocab = set(json.loads(Path(vocab_path_s).read_text(encoding="utf-8"))["vocab"]) | set(SPECIALS)
    _WORKER_CTX.update({
        "bekern_canon": bekern_canon,
        "parse_score": parse_score,
        "render_score_handwritten": render_score_handwritten,
        "ScribeSampler": ScribeSampler,
        "vocab": vocab,
    })


def _render_job_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    from PIL import Image

    stem = job["stem"]
    cluster = job["cluster"]
    stage_dir = Path(job["stage_dir"])
    pages_dir = stage_dir / "pages"
    labels_dir = stage_dir / "labels"
    work_dir = stage_dir / "tmp" / stem
    pages_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        bekern_canon = _WORKER_CTX["bekern_canon"]
        parse_score = _WORKER_CTX["parse_score"]
        render_score_handwritten = _WORKER_CTX["render_score_handwritten"]
        ScribeSampler = _WORKER_CTX["ScribeSampler"]
        vocab: Set[str] = _WORKER_CTX["vocab"]

        cfg = _sample_cluster_params(cluster, int(job["seed"]))
        score_p = Path(job["score_path"])
        parsed = parse_score(score_p)
        n_parts = len(parsed.parts)
        n_measures = int(parsed.num_measures)
        del parsed
        if n_parts == 0 or n_measures < 2:
            return {"ok": False, "stem": stem, "cluster": cluster, "error": "empty_or_too_short"}
        if n_parts < int(cfg["min_parts"]):
            return {"ok": False, "stem": stem, "cluster": cluster, "error": f"too_few_parts:{n_parts}"}
        if n_parts > int(cfg["max_parts"]):
            return {"ok": False, "stem": stem, "cluster": cluster, "error": f"too_many_parts:{n_parts}"}

        sampler = ScribeSampler(**cfg["sampler_kwargs"])
        style, rseed = sampler.sample(stem, int(job.get("variant_idx", 0)))
        tmp_png = work_dir / "page.png"
        gt = render_score_handwritten(
            score_path=score_p,
            style_name=style,
            out_png=tmp_png,
            seed=rseed,
            page_w=int(cfg["page_w"]),
            page_h=int(cfg["page_h"]),
            export_train_dir=work_dir / "strips",
            clean_paper=False,
            max_parts=int(cfg["max_parts"]),
        )
        nonblank = [s for s in gt.get("systems", []) if not s.get("is_blank_prerule")]
        if not nonblank:
            return {"ok": False, "stem": stem, "cluster": cluster, "error": "zero_systems"}

        exports = {int(e["system_index"]): e for e in gt.get("train_exports", [])}
        bek_rel_paths: List[str] = []
        n_tokens = 0
        for s in nonblank:
            k = int(s["system_index"])
            n_meas = int(s["measure_end"]) - int(s["measure_start"])
            e = exports.get(k)
            if not e or not e.get("bekern_ok") or not e.get("bekern") or not Path(e["bekern"]).exists():
                return {"ok": False, "stem": stem, "cluster": cluster, "error": f"bekern_missing_sys{k}"}
            raw_text = Path(e["bekern"]).read_text(encoding="utf-8")
            canon = bekern_canon.canonicalize_bekern_text(raw_text)
            if raw_text.endswith("\n") and not canon.endswith("\n"):
                canon += "\n"
            toks = canon.split()
            if not toks:
                return {"ok": False, "stem": stem, "cluster": cluster, "error": f"bekern_empty_sys{k}"}
            oov = set(toks) - vocab
            if oov:
                return {"ok": False, "stem": stem, "cluster": cluster, "error": f"oov_sys{k}:{','.join(sorted(oov))[:60]}"}
            if sum(1 for t in toks if t == "bar") != n_meas:
                return {"ok": False, "stem": stem, "cluster": cluster, "error": f"barline_mismatch_sys{k}"}
            n_tokens += len(toks)
            lbl_name = f"{stem}_s{k}-bekern.txt"
            (labels_dir / lbl_name).write_text(canon, encoding="utf-8")
            bek_rel_paths.append(f"labels/{lbl_name}")

        # Encode as RGB JPEG Q=88 (compact, standard UniOMR full-page format)
        jpg_name = f"{stem}.jpg"
        jpg_path = pages_dir / jpg_name
        with Image.open(tmp_png) as im:
            im.convert("RGB").save(jpg_path, format="JPEG", quality=88, subsampling=0)

        sps = [float(st["sp"]) for s in nonblank for st in s["staves"]]
        sp_mean = sum(sps) / max(1, len(sps))
        mx = max(int(gt["page_w"]), int(gt["page_h"]))
        sp_1024 = sp_mean * 1024.0 / float(mx)

        return {
            "ok": True,
            "stem": stem,
            "cluster": cluster,
            "pool": job["pool"],
            "slug": job["slug"],
            "image_rel": f"pages/{jpg_name}",
            "bekerns_rel": bek_rel_paths,
            "n_systems": len(nonblank),
            "n_staves": sum(len(s["staves"]) for s in nonblank),
            "n_parts": n_parts,
            "n_tokens": n_tokens,
            "width": int(gt["page_w"]),
            "height": int(gt["page_h"]),
            "sp_1024": round(sp_1024, 3),
            "archival_layout": gt.get("archival_layout_profile"),
            "hairline_ink_mode": gt.get("hairline_ink_mode"),
            "scanner_border_mode": gt.get("scanner_border_mode"),
            "sepia_mode": gt.get("sepia_mode"),
            "domain": "handwritten",
            "source": f"hwsim_v098_{cluster}",
        }
    except Exception as exc:
        return {"ok": False, "stem": stem, "cluster": cluster, "error": f"exc:{type(exc).__name__}:{str(exc)[:100]}"}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        gc.collect()


def _pack_and_upload_shard(
    shard_idx: int,
    records: List[Dict[str, Any]],
    stage_dir: Path,
    tar_dir: Path,
    hf_api: Any,
    no_upload: bool,
) -> Tuple[str, float]:
    tar_dir.mkdir(parents=True, exist_ok=True)
    shard_name = f"exp_d2_hwsim_v098_shard_{shard_idx:02d}.tar"
    tar_path = tar_dir / shard_name
    with tarfile.open(tar_path, "w") as tf:
        for rec in records:
            img_p = stage_dir / rec["image_rel"]
            tf.add(str(img_p), arcname=rec["image_rel"])
            for brel in rec["bekerns_rel"]:
                bp = stage_dir / brel
                tf.add(str(bp), arcname=brel)
    sz_mb = tar_path.stat().st_size / (1024 * 1024)
    _log(f"Packed {shard_name}: {len(records)} pages, {sz_mb:.1f} MB")

    if not no_upload:
        hf_api.upload_file(
            path_or_fileobj=str(tar_path),
            path_in_repo=f"{HF_OUT_PREFIX}/{shard_name}",
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            commit_message=f"EXP-D2: upload {shard_name} ({len(records)} hw-score-sim v0.9.8 pages)",
        )
        _log(f"Uploaded {HF_OUT_PREFIX}/{shard_name} to HF")
        # Clean up local shard + staged files to keep disk < 3 GB
        try:
            tar_path.unlink()
        except OSError:
            pass
        for rec in records:
            try:
                (stage_dir / rec["image_rel"]).unlink()
            except OSError:
                pass
            for brel in rec["bekerns_rel"]:
                try:
                    (stage_dir / brel).unlink()
                except OSError:
                    pass
    return shard_name, round(sz_mb, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-D2 Kaggle CPU hw-score-sim v0.9.8 generator")
    parser.add_argument("--total-pages", type=int, default=4500)
    parser.add_argument("--shard-size", type=int, default=750)
    parser.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 2)))
    parser.add_argument("--max-minutes", type=float, default=650.0)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--smoke-test", type=int, default=0, help="Run N-page local smoke test")
    parser.add_argument("--local-repo", type=Path, default=None)
    parser.add_argument("--local-hwsim", type=Path, default=None)
    parser.add_argument("--local-pool", type=Path, default=None)
    parser.add_argument("--work-root", type=Path, default=WORK_ROOT)
    parser.add_argument("--no-upload", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    _ensure_python_deps()

    hf_api = None
    hf_token = ""
    if not args.no_upload:
        from huggingface_hub import HfApi

        hf_token = _read_hf_token()
        hf_api = HfApi(token=hf_token)

    repo_root, hwsim_root, aser_bin = _setup_repos_and_rust(
        args.work_root,
        local_repo=args.local_repo,
        local_hwsim=args.local_hwsim,
    )
    vocab_path = repo_root / "web" / "models" / "iter15" / "vocab.json"
    assert vocab_path.exists(), f"Missing vocab.json at {vocab_path}"

    # Verify hw-score-sim commit / version
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(hwsim_root), text=True).strip()
        _log(f"hw-score-sim HEAD: {sha} | assembly-serialize: {aser_bin}")
    except Exception:
        pass

    if args.local_pool is not None:
        pool_dir = args.local_pool.resolve()
    else:
        pool_dir = _download_and_unpack_pool(args.work_root, hf_token)

    total_target = args.smoke_test if args.smoke_test > 0 else args.total_pages
    base_per = total_target // len(CLUSTERS)
    rem = total_target % len(CLUSTERS)
    target_per_cluster = {c: base_per + (1 if i < rem else 0) for i, c in enumerate(CLUSTERS)}
    _log(
        f"Target pages={total_target}, per_cluster={target_per_cluster}, "
        f"workers={args.workers}, {_sys_health_str(args.work_root)}"
    )

    candidate_jobs = _build_cluster_jobs(pool_dir, target_per_cluster, seed=args.seed)
    _log(f"Prepared {len(candidate_jobs)} candidate jobs across {len(CLUSTERS)} clusters")

    stage_dir = args.work_root / "stage"
    tar_dir = args.work_root / "shards"
    stage_dir.mkdir(parents=True, exist_ok=True)

    counts_ok: Dict[str, int] = {c: 0 for c in CLUSTERS}
    error_counts: Dict[str, int] = {}
    all_manifest_rows: List[Dict[str, Any]] = []
    shard_buffer: List[Dict[str, Any]] = []
    shard_infos: List[Dict[str, Any]] = []
    shard_idx = 0
    stem_counter = 0
    last_logged_ok = 0
    pool_restarts = 0
    max_pool_restarts = 25

    deadline = t0 + args.max_minutes * 60.0
    job_iter = iter(candidate_jobs)
    jobs_exhausted = False

    def _next_needed_job() -> Optional[Dict[str, Any]]:
        nonlocal stem_counter, jobs_exhausted
        for j in job_iter:
            c = j["cluster"]
            if counts_ok[c] < target_per_cluster[c]:
                stem_counter += 1
                j_copy = dict(j)
                j_copy["stem"] = f"expd2_{c[:6]}_{stem_counter:06d}"
                j_copy["stage_dir"] = str(stage_dir)
                return j_copy
        jobs_exhausted = True
        return None

    def _all_done() -> bool:
        return all(counts_ok[c] >= target_per_cluster[c] for c in CLUSTERS)

    def _make_pool() -> ProcessPoolExecutor:
        mp_ctx = multiprocessing.get_context("spawn")
        kw: Dict[str, Any] = {
            "max_workers": args.workers,
            "mp_context": mp_ctx,
            "initializer": _init_worker,
            "initargs": (str(repo_root), str(hwsim_root), str(aser_bin), str(vocab_path)),
        }
        if sys.version_info >= (3, 11):
            kw["max_tasks_per_child"] = 25
        return ProcessPoolExecutor(**kw)

    max_inflight = max(2, args.workers * 2)
    try:
        while not _all_done() and not jobs_exhausted and time.time() < deadline:
            pool = _make_pool()
            inflight: Dict[Any, Dict[str, Any]] = {}
            pool_broken = False
            try:
                while len(inflight) < max_inflight:
                    j = _next_needed_job()
                    if j is None:
                        break
                    inflight[pool.submit(_render_job_worker, j)] = j

                while inflight:
                    done_futs = []
                    for fut in as_completed(list(inflight.keys())):
                        done_futs.append(fut)
                        break
                    for fut in done_futs:
                        job_meta = inflight.pop(fut, None)
                        try:
                            res = fut.result(timeout=240)
                        except BrokenProcessPool as exc:
                            if job_meta is not None:
                                inflight[fut] = job_meta
                            raise exc
                        except FuturesTimeoutError:
                            res = {"ok": False, "error": "future_timeout"}
                        except Exception as exc:
                            res = {"ok": False, "error": f"future_exc:{type(exc).__name__}"}

                        if res.get("ok"):
                            c = res["cluster"]
                            if counts_ok[c] < target_per_cluster[c]:
                                counts_ok[c] += 1
                                shard_buffer.append(res)
                                if len(shard_buffer) >= args.shard_size:
                                    sname, sz_mb = _pack_and_upload_shard(
                                        shard_idx, shard_buffer, stage_dir, tar_dir, hf_api, args.no_upload
                                    )
                                    for rec in shard_buffer:
                                        rec["shard"] = sname
                                        all_manifest_rows.append(rec)
                                    shard_infos.append({"shard": sname, "pages": len(shard_buffer), "size_mb": sz_mb})
                                    shard_buffer = []
                                    shard_idx += 1
                            else:
                                # Extra page beyond cluster target; clean up staged files
                                try:
                                    (stage_dir / res["image_rel"]).unlink()
                                except OSError:
                                    pass
                                for brel in res.get("bekerns_rel", []):
                                    try:
                                        (stage_dir / brel).unlink()
                                    except OSError:
                                        pass
                        else:
                            err = str(res.get("error", "unknown")).split(":")[0]
                            error_counts[err] = error_counts.get(err, 0) + 1

                        tot_ok = sum(counts_ok.values())
                        if tot_ok > last_logged_ok and (tot_ok % 100 == 0 or tot_ok <= 5):
                            last_logged_ok = tot_ok
                            elapsed = time.time() - t0
                            rate = tot_ok / max(1.0, elapsed) * 60.0
                            _log(
                                f"Progress: {tot_ok}/{total_target} ({rate:.1f} pages/min) "
                                f"clusters={counts_ok} errs={dict(sorted(error_counts.items())[:5])} "
                                f"{_sys_health_str(args.work_root)}"
                            )

                        if not _all_done() and time.time() < deadline:
                            nxt = _next_needed_job()
                            if nxt is not None:
                                inflight[pool.submit(_render_job_worker, nxt)] = nxt
                        elif _all_done() or time.time() >= deadline:
                            for pending_f in list(inflight.keys()):
                                pending_f.cancel()
                            inflight.clear()
                            break
            except BrokenProcessPool as exc:
                pool_broken = True
                pool_restarts += 1
                error_counts["broken_pool"] = error_counts.get("broken_pool", 0) + 1
                active = [
                    f"{j.get('stem')}:{j.get('pool')}/{j.get('slug')}"
                    for j in list(inflight.values())[:8]
                ]
                _log(
                    f"WARNING: BrokenProcessPool #{pool_restarts}/{max_pool_restarts} ({exc}); "
                    f"skipping {len(inflight)} inflight jobs={active}; {_sys_health_str(args.work_root)}"
                )
                shutil.rmtree(stage_dir / "tmp", ignore_errors=True)
                gc.collect()
                if pool_restarts >= max_pool_restarts:
                    _log("ERROR: Reached max_pool_restarts; flushing partial results.")
                    break
            finally:
                try:
                    pool.shutdown(wait=not pool_broken, cancel_futures=True)
                except Exception:
                    pass
    finally:
        # Flush final partial shard even if interrupted/restarts exhausted
        if shard_buffer:
            sname, sz_mb = _pack_and_upload_shard(
                shard_idx, shard_buffer, stage_dir, tar_dir, hf_api, args.no_upload
            )
            for rec in shard_buffer:
                rec["shard"] = sname
                all_manifest_rows.append(rec)
            shard_infos.append({"shard": sname, "pages": len(shard_buffer), "size_mb": sz_mb})
            shard_buffer = []

    manifest_path = args.work_root / "manifest_exp_d2.jsonl"
    with manifest_path.open("w", encoding="utf-8") as mf:
        for row in all_manifest_rows:
            mf.write(json.dumps(row) + "\n")

    elapsed_sec = round(time.time() - t0, 1)
    summary = {
        "exp_id": EXP_ID,
        "status": "COMPLETED" if _all_done() else "PARTIAL_TIMEOUT",
        "completed_at": _utc_now(),
        "elapsed_sec": elapsed_sec,
        "total_pages": len(all_manifest_rows),
        "target_pages": total_target,
        "counts_by_cluster": counts_ok,
        "shards": shard_infos,
        "error_counts": error_counts,
        "pool_restarts": pool_restarts,
        "hf_prefix": HF_OUT_PREFIX,
    }
    summary_path = args.work_root / "summary_exp_d2.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _log(f"DONE: {json.dumps(summary)}")

    if not args.no_upload and hf_api is not None:
        hf_api.upload_file(
            path_or_fileobj=str(manifest_path),
            path_in_repo=f"{HF_OUT_PREFIX}/manifest_exp_d2.jsonl",
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            commit_message=f"EXP-D2: upload manifest_exp_d2.jsonl ({len(all_manifest_rows)} pages)",
        )
        hf_api.upload_file(
            path_or_fileobj=str(summary_path),
            path_in_repo=f"{HF_OUT_PREFIX}/summary_exp_d2.json",
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            commit_message=f"EXP-D2: upload summary_exp_d2.json ({len(all_manifest_rows)} pages)",
        )
        hf_api.upload_file(
            path_or_fileobj=str(summary_path),
            path_in_repo=HF_RUN_LEDGER,
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            commit_message=f"EXP-D2: update run ledger ({len(all_manifest_rows)} pages)",
        )
        _log("Uploaded manifest, summary, and run ledger to HF.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""EXP-D5 (Kaggle CPU, 0 GPU quota): Generate 4,500 `hw-score-sim` v0.10.10 (`75baf97`)
Expressive + De-Collapsed All-Centuries Full-Page Synthetic Handwritten Scores and
upload compact RGB JPEG (Q=88) `.tar` shards + `manifest_shard_XX.jsonl` +
`manifest_exp_d5.jsonl` + `summary_exp_d5.json` to HF `datasets/iter19/exp_d5_hwsim_v01010/`.

Key Upgrades over EXP-D4:
  - Pinned to `hw-score-sim` `origin/main` `75baf97` (`v0.10.10`): 100% expressive
    MusicXML export (27 expressive tokens), C-1/C-2/F-3 clefs, de-collapsed variance &
    all 3 neuron-tell breakers, and `MAX_POLYLINE_PTS = 8192` OOM guard.
  - Explicit `assembly-serialize bekern --v2` invocation per system with startup
    hard-assert verifying preservation of `dyn-*`, `slur-*`, `stacc`, `hairpin-*`,
    and `<staff>` tokens (0 OOV vs `web/models/iter15/vocab.json`).
  - `max_parts` raised from `6` to `10` in dense choir/orchestral/chamber/modern
    clusters (closing Variance Scout 4's 0% 7+ staff gap).
  - Rebalanced staves/system: 1-staff < 10% (hard cap <= 8%), 2-staff piano >= 20%,
    4-staff SQ/chamber >= 30%, 3-staff <= 25%, plus 7-10 staff choir/orchestral.
  - All-Centuries Mix (35% / 35% / 30% = 4,500 pages, 6 shards x 750 pages):
      * Cluster A (`archival_cont_clef`, 35% = 1,575 pages):
          - `cont_clef_sq`            (900): 4-staff SQ & chamber oblong (`omit_cont=True`)
          - `cont_clef_chamber_vocal` (675): 2-10 staff chamber/vocal/piano (`omit_cont=True`)
      * Cluster B (`modern_presets_20c21c`, 35% = 1,575 pages):
          - 5 x `modern_presets.py` (315 each, de-collapsed 4-mode stationery + archetypes)
      * Cluster C (`archival_dense_polyphony`, 30% = 1,350 pages):
          - `dense_piano_2staff` (750): 18c-19c 2-staff piano/keyboard polyphony
          - `dense_choir_orch`   (600): 18c-19c 4-10 staff choir/chamber/orchestral polyphony

Invariants enforced:
  - Fresh disjoint seed (`202612025`) & hash domain (`exp_d5|...`) from EXP-D2/D3/D4.
  - 0 eval overlap (pre-filtered permissive pool + runtime blocklist check).
  - 0 OOV against `web/models/iter15/vocab.json`, canonicalized via `bekern_canon`.
  - Exact barline-count == measure-count check per system.
  - RGB JPEG Q=88 + per-system `-bekern.txt` labels packed into 750-page `.tar` shards.
  - Incremental shard upload to HF + local cleanup so disk stays < 3 GB (20 GB Kaggle limit).
  - Resilient `spawn` ProcessPoolExecutor (`max_tasks_per_child=15`, `OMP=1`,
    `BrokenProcessPool` auto-restart up to 100x, `finally:` partial-shard flush +
    zero-loss `/kaggle/working/exp_d5_fallback` fallback).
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
import tempfile
import time
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

EXP_ID = "2026-12-02T07-26-exp-d5-v01010-expressive-4500"
HWSIM_PIN_SHA = "75baf97"
HF_REPO_ID = "gregoreesmaa/sheet-music-converter-omr"
HF_POOL_TAR = "datasets/iter17a/exp_d2_source_scores_pool.tar.gz"
HF_OUT_PREFIX = "datasets/iter19/exp_d5_hwsim_v01010"
HF_RUN_LEDGER = f"runs/{EXP_ID}.json"

REPO_GIT_URL = "https://github.com/gregoreesmaa/sheet-music-converter.git"
HWSIM_GIT_URL = "https://github.com/gregoreesmaa/hw-score-sim.git"
MSCZ_GIT_URL = "https://github.com/gregoreesmaa/mscz-rs.git"

WORK_ROOT = Path("/tmp/work_exp_d5")
SPECIALS = ("<pad>", "<bos>", "<eos>", "<sys>", "<staff>")

CONT_CLEF_SUBCLUSTERS: Tuple[str, ...] = (
    "cont_clef_sq",
    "cont_clef_chamber_vocal",
)

MODERN_SUBCLUSTERS: Tuple[str, ...] = (
    "modern_pencil_hb",
    "modern_ballpoint_blue",
    "modern_ballpoint_black",
    "modern_fineliner_jazz",
    "modern_rehearsal_annotated",
)

DENSE_POLY_SUBCLUSTERS: Tuple[str, ...] = (
    "dense_piano_2staff",
    "dense_choir_orch",
)

SUBCLUSTERS: Tuple[str, ...] = (
    CONT_CLEF_SUBCLUSTERS + MODERN_SUBCLUSTERS + DENSE_POLY_SUBCLUSTERS
)

SUBCLUSTER_TO_CLUSTER: Dict[str, str] = {
    "cont_clef_sq": "archival_cont_clef",
    "cont_clef_chamber_vocal": "archival_cont_clef",
    "modern_pencil_hb": "modern_presets_20c21c",
    "modern_ballpoint_blue": "modern_presets_20c21c",
    "modern_ballpoint_black": "modern_presets_20c21c",
    "modern_fineliner_jazz": "modern_presets_20c21c",
    "modern_rehearsal_annotated": "modern_presets_20c21c",
    "dense_piano_2staff": "archival_dense_polyphony",
    "dense_choir_orch": "archival_dense_polyphony",
}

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
    "debussy-l132",
    "debussy-l136",
    "debussy-l140",
)

EXPRESSIVE_PREFIXES: Tuple[str, ...] = (
    "dyn-",
    "slur-",
    "hairpin-",
    "art-",
    "tie-",
    "bar-repeat-",
)
EXPRESSIVE_EXACT: Set[str] = {
    "stacc",
    "accent",
    "tenuto",
    "fermata",
    "grace",
}

_WORKER_CTX: Dict[str, Any] = {}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    print(f"[{_utc_now()}] [EXP-D5] {msg}", flush=True)


def _is_expressive_token(tok: str) -> bool:
    return tok in EXPRESSIVE_EXACT or tok.startswith(EXPRESSIVE_PREFIXES)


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
            _run_cmd(["git", "clone", "--branch", "main", "--single-branch", HWSIM_GIT_URL, str(hwsim_root)])
        else:
            _run_cmd(["git", "fetch", "origin", "main"], cwd=hwsim_root)
        # Pin strictly to v0.10.10 (`75baf97`)
        _run_cmd(["git", "checkout", HWSIM_PIN_SHA], cwd=hwsim_root)

    # Verify pinned hw-score-sim commit
    actual_sha = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=str(hwsim_root), text=True
    ).strip()
    assert actual_sha.startswith(HWSIM_PIN_SHA), (
        f"Expected hw-score-sim pinned to {HWSIM_PIN_SHA}, got {actual_sha}"
    )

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


def _verify_bekern_v2_expressive(repo_root: Path, aser_bin: Path, vocab_path: Path) -> None:
    """Hard-assert that `assembly-serialize bekern --v2` preserves expressive tokens
    (`dyn-*`, `slur-*`, `stacc`, `hairpin-*`, `<staff>`) with 0 OOV against vocab.json."""
    mvd_dir = str(repo_root / "tmp-train" / "mvd")
    if mvd_dir not in sys.path:
        sys.path.insert(0, mvd_dir)
    import bekern_canon  # type: ignore

    vocab = set(json.loads(vocab_path.read_text(encoding="utf-8"))["vocab"]) | set(SPECIALS)
    probe_xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <direction placement="below"><direction-type><dynamics><f/></dynamics></direction-type><staff>1</staff></direction>
      <direction placement="below"><direction-type><wedge type="crescendo"/></direction-type><staff>1</staff></direction>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff>
        <notations><slur type="start" number="1"/><articulations><staccato/></articulations></notations>
      </note>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff>
        <notations><slur type="stop" number="1"/></notations>
      </note>
      <direction placement="below"><direction-type><wedge type="stop"/></direction-type><staff>1</staff></direction>
      <note><rest/><duration>8</duration><voice>1</voice><type>half</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>5</voice><type>whole</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>
"""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        mxml_p = td_p / "probe.musicxml"
        mxml_p.write_text(probe_xml, encoding="utf-8")
        cmd = [
            str(aser_bin),
            "bekern",
            "--v2",
            "--input",
            str(mxml_p),
            "--measures",
            "1..1",
            "--out",
            str(td_p),
            "--stem",
            "probe",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"bekern --v2 probe failed: {proc.stderr}"
        raw = (td_p / "probe-bekern.txt").read_text(encoding="utf-8")
        canon = bekern_canon.canonicalize_bekern_text(raw)
        toks = set(canon.split())
        oov = toks - vocab
        assert not oov, f"bekern --v2 probe produced OOV tokens: {sorted(oov)}"
        required = {"dyn-f", "slur-start", "slur-stop", "stacc", "hairpin-cresc-start", "hairpin-stop", "<staff>"}
        missing = required - toks
        assert not missing, f"bekern --v2 probe missing expressive tokens {sorted(missing)} in: {canon}"
        _log(f"Verified assembly-serialize bekern --v2 expressive pipeline: {sorted(required)} OK (0 OOV)")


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


def _compute_targets(total_target: int) -> Dict[str, int]:
    """Compute exact per-subcluster targets (35% cont-clef archival, 35% modern, 30% dense polyphony)
    rebalanced for >=20% 2-staff piano and >=30% 4-staff SQ/chamber."""
    targets = {sc: 0 for sc in SUBCLUSTERS}
    if total_target <= 0:
        return targets
    if total_target == 3:
        targets["cont_clef_sq"] = 1
        targets["modern_pencil_hb"] = 1
        targets["dense_piano_2staff"] = 1
        return targets
    cluster_a_total = int(round(total_target * 0.35))
    cluster_b_total = int(round(total_target * 0.35))
    cluster_c_total = total_target - cluster_a_total - cluster_b_total

    # Cluster A (35% = 1,575): 900 cont_clef_sq (4-staff) + 675 cont_clef_chamber_vocal (2-10 staff)
    targets["cont_clef_sq"] = int(round(cluster_a_total * (900.0 / 1575.0)))
    targets["cont_clef_chamber_vocal"] = cluster_a_total - targets["cont_clef_sq"]

    # Cluster B (35% = 1,575): 5 modern presets x 315 each
    base_b = cluster_b_total // len(MODERN_SUBCLUSTERS)
    rem_b = cluster_b_total % len(MODERN_SUBCLUSTERS)
    for idx, sc in enumerate(MODERN_SUBCLUSTERS):
        targets[sc] = base_b + (1 if idx < rem_b else 0)

    # Cluster C (30% = 1,350): 750 dense_piano_2staff (2-staff) + 600 dense_choir_orch (4-10 staff)
    targets["dense_piano_2staff"] = int(round(cluster_c_total * (750.0 / 1350.0)))
    targets["dense_choir_orch"] = cluster_c_total - targets["dense_piano_2staff"]
    return targets


def _build_cluster_jobs(
    pool_dir: Path,
    target_per_subcluster: Dict[str, int],
    seed: int = 202612025,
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
    # Pools empirically richest in 2-staff piano scores (`pdmx`, `nifc_polish`, `pdm_bach_chopin`)
    piano_rich_entries = [
        e for e in entries if e["pool"] in ("pdmx", "nifc_polish", "pdm_bach_chopin")
    ]
    lieder_entries = [
        e for e in entries if e["pool"] in ("openscore_lieder", "pdm_openscore")
    ]
    multi_rich_entries = [
        e for e in entries if e["pool"] in ("bach_chorales", "nifc_polish", "pdmx", "mscx5000", "big500")
    ]
    general_entries = [e for e in entries if e["pool"] not in ("openscore_sq", "pdm_openscore_sq")]

    for lst in (
        sq_entries,
        chorale_entries,
        piano_rich_entries,
        lieder_entries,
        multi_rich_entries,
        general_entries,
    ):
        rng.shuffle(lst)

    serial = 0

    def _make_job(subcluster: str, entry: Dict[str, Any], variant_idx: int) -> Dict[str, Any]:
        nonlocal serial
        serial += 1
        jseed = int(
            hashlib.sha256(
                f"exp_d5|{seed}|{subcluster}|{entry['rel_path']}|{variant_idx}|{serial}".encode()
            ).hexdigest()[:8],
            16,
        )
        return {
            "cluster": SUBCLUSTER_TO_CLUSTER[subcluster],
            "subcluster": subcluster,
            "pool": entry["pool"],
            "slug": entry["slug"],
            "score_path": entry["abs_path"],
            "variant_idx": variant_idx,
            "seed": jseed,
            "serial": serial,
        }

    per_q: Dict[str, List[Dict[str, Any]]] = {sc: [] for sc in SUBCLUSTERS}

    # Cluster A1 (cont_clef_sq): 4-staff SQ & chamber oblong (heavy weight on openscore_sq + bach_chorales)
    sc_sq = "cont_clef_sq"
    need_sq = int(target_per_subcluster.get(sc_sq, 0) * 4.5) + (32 if target_per_subcluster.get(sc_sq, 0) > 0 else 0)
    for v_idx in range(16):
        for e in sq_entries:
            if len(per_q[sc_sq]) >= need_sq:
                break
            per_q[sc_sq].append(_make_job(sc_sq, e, v_idx))
    v_idx = 0
    fallback_sq = chorale_entries + multi_rich_entries
    while len(per_q[sc_sq]) < need_sq and fallback_sq:
        for e in fallback_sq:
            if len(per_q[sc_sq]) >= need_sq:
                break
            per_q[sc_sq].append(_make_job(sc_sq, e, v_idx))
        v_idx += 1

    # Cluster A2 (cont_clef_chamber_vocal): prioritize 2-staff piano + 4-10 staff chamber/choir before 3-staff lieder
    sc_cv = "cont_clef_chamber_vocal"
    need_cv = int(target_per_subcluster.get(sc_cv, 0) * 5.0) + (32 if target_per_subcluster.get(sc_cv, 0) > 0 else 0)
    cv_pool = piano_rich_entries + chorale_entries + sq_entries + multi_rich_entries + lieder_entries
    v_idx = 0
    while len(per_q[sc_cv]) < need_cv and cv_pool:
        for e in cv_pool:
            if len(per_q[sc_cv]) >= need_cv:
                break
            per_q[sc_cv].append(_make_job(sc_cv, e, v_idx))
        v_idx += 1

    # Cluster B (5 modern presets): prioritize 2-staff piano + 4-staff SQ + 4-10 staff ensembles
    all_mod = list(piano_rich_entries) + list(sq_entries) + list(chorale_entries) + list(multi_rich_entries) + list(lieder_entries)
    for m_idx, sc_mod in enumerate(MODERN_SUBCLUSTERS):
        t = target_per_subcluster.get(sc_mod, 0)
        need_m = int(t * 5.0) + (32 if t > 0 else 0)
        if need_m <= 0 or not all_mod:
            continue
        offset = (m_idx * len(all_mod)) // len(MODERN_SUBCLUSTERS)
        rotated = all_mod[offset:] + all_mod[:offset]
        v_idx = 0
        while len(per_q[sc_mod]) < need_m:
            for e in rotated:
                if len(per_q[sc_mod]) >= need_m:
                    break
                per_q[sc_mod].append(_make_job(sc_mod, e, v_idx))
            v_idx += 1

    # Cluster C1 (dense_piano_2staff): strict 2-staff piano/keyboard polyphony (prioritize piano-rich pools!)
    sc_pl = "dense_piano_2staff"
    need_pl = int(target_per_subcluster.get(sc_pl, 0) * 14.0) + (48 if target_per_subcluster.get(sc_pl, 0) > 0 else 0)
    pl_pool = list(piano_rich_entries) + list(reversed(lieder_entries)) + list(general_entries)
    v_idx = 0
    while len(per_q[sc_pl]) < need_pl and pl_pool:
        for e in pl_pool:
            if len(per_q[sc_pl]) >= need_pl:
                break
            per_q[sc_pl].append(_make_job(sc_pl, e, v_idx))
        v_idx += 1

    # Cluster C2 (dense_choir_orch): 4-10 staff choir/chamber/orchestral polyphony (`max_parts=10`)
    sc_ch = "dense_choir_orch"
    need_ch = int(target_per_subcluster.get(sc_ch, 0) * 8.0) + (48 if target_per_subcluster.get(sc_ch, 0) > 0 else 0)
    ch_pool = multi_rich_entries + chorale_entries + sq_entries + lieder_entries
    v_idx = 0
    while len(per_q[sc_ch]) < need_ch and ch_pool:
        for e in ch_pool:
            if len(per_q[sc_ch]) >= need_ch:
                break
            per_q[sc_ch].append(_make_job(sc_ch, e, v_idx))
        v_idx += 1

    # Interleave 35/35/30 across every 20-slot cycle (7 cont_clef + 7 modern + 6 dense_poly)
    # so every 750-page shard is balanced across all three clusters!
    schedule_pattern: Tuple[str, ...] = (
        "cont_clef_sq",
        "modern_pencil_hb",
        "dense_piano_2staff",
        "cont_clef_chamber_vocal",
        "modern_ballpoint_blue",
        "dense_choir_orch",
        "cont_clef_sq",
        "modern_ballpoint_black",
        "dense_piano_2staff",
        "cont_clef_chamber_vocal",
        "modern_fineliner_jazz",
        "dense_choir_orch",
        "cont_clef_sq",
        "modern_rehearsal_annotated",
        "dense_piano_2staff",
        "cont_clef_chamber_vocal",
        "modern_pencil_hb",
        "dense_choir_orch",
        "cont_clef_sq",
        "modern_ballpoint_blue",
        # Second 20-slot half
        "cont_clef_sq",
        "modern_ballpoint_black",
        "dense_piano_2staff",
        "cont_clef_chamber_vocal",
        "modern_fineliner_jazz",
        "dense_choir_orch",
        "cont_clef_sq",
        "modern_rehearsal_annotated",
        "dense_piano_2staff",
        "cont_clef_chamber_vocal",
        "modern_pencil_hb",
        "dense_choir_orch",
        "cont_clef_sq",
        "modern_ballpoint_blue",
        "dense_piano_2staff",
        "cont_clef_sq",
        "modern_ballpoint_black",
        "dense_choir_orch",
        "cont_clef_chamber_vocal",
        "modern_fineliner_jazz",
        # Third 20-slot cycle
        "cont_clef_sq",
        "modern_rehearsal_annotated",
        "dense_piano_2staff",
        "cont_clef_chamber_vocal",
        "modern_pencil_hb",
        "dense_choir_orch",
        "cont_clef_sq",
        "modern_ballpoint_blue",
        "dense_piano_2staff",
        "cont_clef_chamber_vocal",
        "modern_ballpoint_black",
        "dense_choir_orch",
        "cont_clef_sq",
        "modern_fineliner_jazz",
        "dense_piano_2staff",
        "cont_clef_chamber_vocal",
        "modern_rehearsal_annotated",
        "dense_choir_orch",
        "cont_clef_sq",
        "modern_rehearsal_annotated",
    )
    cursors = {sc: 0 for sc in SUBCLUSTERS}
    jobs: List[Dict[str, Any]] = []
    while True:
        added_any = False
        for sc in schedule_pattern:
            q = per_q[sc]
            c = cursors[sc]
            if c < len(q):
                jobs.append(q[c])
                cursors[sc] = c + 1
                added_any = True
        if not added_any:
            break
    return jobs


def _sample_subcluster_params(subcluster: str, seed: int) -> Dict[str, Any]:
    r = random.Random(seed)

    if subcluster == "cont_clef_sq":
        w, h = 1500, r.randint(1040, 1280)
        layout = SQ_LAYOUTS[r.randrange(len(SQ_LAYOUTS))]
        ink_mode = ("mixed", "faint_sepia", "faint_sepia_bleed")[r.randrange(3)]
        return {
            "mode": "archival",
            "page_w": w,
            "page_h": h,
            "omit_continuation_clefs_keys": True,
            "min_systems": 2,
            "min_parts": 4,
            "max_parts": 4,
            "sampler_kwargs": {
                "preset": "wild_archive",
                "master_seed": seed,
                "archival_preset": "dense_quartet",
                "archival_layout": layout,
                "archival_diversity": True,
                "scan_ink": True,
                "ink_contrast_mode": ink_mode,
                "scanner_border_prob": 0.35,
                "bottom_blank_staves_prob": 0.25,
            },
        }

    if subcluster == "cont_clef_chamber_vocal":
        if r.random() < 0.65:
            w, h = r.randint(980, 1280), 1500
            layout = DENSE_PORTRAIT_LAYOUTS[r.randrange(len(DENSE_PORTRAIT_LAYOUTS))]
        else:
            w, h = 1500, r.randint(1040, 1280)
            layout = DENSE_OBLONG_LAYOUTS[r.randrange(len(DENSE_OBLONG_LAYOUTS))]
        ink_mode = ("mixed", "faint_sepia", "faint_sepia_bleed")[r.randrange(3)]
        return {
            "mode": "archival",
            "page_w": w,
            "page_h": h,
            "omit_continuation_clefs_keys": True,
            "min_systems": 2,
            "min_parts": 2,
            "max_parts": 10,
            "sampler_kwargs": {
                "preset": "wild_archive",
                "master_seed": seed,
                "dense_archival": True,
                "archival_layout": layout,
                "archival_diversity": True,
                "scan_ink": True,
                "ink_contrast_mode": ink_mode,
                "scanner_border_prob": 0.30,
                "bottom_blank_staves_prob": 0.25,
            },
        }

    if subcluster == "dense_piano_2staff":
        if r.random() < 0.75:
            w, h = r.randint(980, 1280), 1500
            layout = DENSE_PORTRAIT_LAYOUTS[r.randrange(len(DENSE_PORTRAIT_LAYOUTS))]
        else:
            w, h = 1500, r.randint(1040, 1280)
            layout = DENSE_OBLONG_LAYOUTS[r.randrange(len(DENSE_OBLONG_LAYOUTS))]
        ink_mode = ("mixed", "faint_sepia", "faint_sepia_bleed")[r.randrange(3)]
        return {
            "mode": "archival",
            "page_w": w,
            "page_h": h,
            "omit_continuation_clefs_keys": False,
            "min_systems": 1,
            "min_parts": 2,
            "max_parts": 2,
            "sampler_kwargs": {
                "preset": "wild_archive",
                "master_seed": seed,
                "dense_archival": True,
                "archival_layout": layout,
                "archival_diversity": True,
                "scan_ink": True,
                "ink_contrast_mode": ink_mode,
                "scanner_border_prob": 0.30,
                "bottom_blank_staves_prob": 0.25,
            },
        }

    if subcluster == "dense_choir_orch":
        if r.random() < 0.65:
            w, h = r.randint(980, 1280), 1500
            layout = DENSE_PORTRAIT_LAYOUTS[r.randrange(len(DENSE_PORTRAIT_LAYOUTS))]
        else:
            w, h = 1500, r.randint(1040, 1280)
            layout = DENSE_OBLONG_LAYOUTS[r.randrange(len(DENSE_OBLONG_LAYOUTS))]
        ink_mode = ("mixed", "faint_sepia", "faint_sepia_bleed")[r.randrange(3)]
        return {
            "mode": "archival",
            "page_w": w,
            "page_h": h,
            "omit_continuation_clefs_keys": False,
            "min_systems": 1,
            "min_parts": 4,
            "max_parts": 10,
            "sampler_kwargs": {
                "preset": "wild_archive",
                "master_seed": seed,
                "dense_archival": True,
                "archival_layout": layout,
                "archival_diversity": True,
                "scan_ink": True,
                "ink_contrast_mode": ink_mode,
                "scanner_border_prob": 0.30,
                "bottom_blank_staves_prob": 0.25,
            },
        }

    # Cluster B: one of the 5 modern 20c-21c presets (de-collapsed in v0.10.10!)
    if r.random() < 0.80:
        w, h = r.randint(1060, 1300), 1500
    else:
        w, h = 1500, r.randint(1060, 1260)
    return {
        "mode": "modern",
        "modern_preset": subcluster,
        "page_w": w,
        "page_h": h,
        "omit_continuation_clefs_keys": False,
        "min_systems": 1,
        "min_parts": 1,
        "max_parts": 10,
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
    from hw_score_sim.modern_presets import get_modern_preset  # type: ignore
    from hw_score_sim.musescore_compat import parse_score  # type: ignore
    from hw_score_sim.renderer import render_score_handwritten  # type: ignore
    from hw_score_sim.sampler import ScribeSampler  # type: ignore

    # Disable hw-score-sim's internal v1 bekern call; we invoke `assembly-serialize bekern --v2` directly below!
    hw_renderer._find_assembly_serialize_bin = lambda: None  # type: ignore[assignment]

    vocab = set(json.loads(Path(vocab_path_s).read_text(encoding="utf-8"))["vocab"]) | set(SPECIALS)
    _WORKER_CTX.update({
        "bekern_canon": bekern_canon,
        "parse_score": parse_score,
        "render_score_handwritten": render_score_handwritten,
        "ScribeSampler": ScribeSampler,
        "get_modern_preset": get_modern_preset,
        "aser_bin": Path(aser_bin_s),
        "vocab": vocab,
    })


def _render_job_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    from PIL import Image

    stem = job["stem"]
    cluster = job["cluster"]
    subcluster = job["subcluster"]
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
        get_modern_preset = _WORKER_CTX["get_modern_preset"]
        aser_bin: Path = _WORKER_CTX["aser_bin"]
        vocab: Set[str] = _WORKER_CTX["vocab"]

        cfg = _sample_subcluster_params(subcluster, int(job["seed"]))
        score_p = Path(job["score_path"])
        parsed = parse_score(score_p)
        n_parts = len(parsed.parts)
        n_measures = int(parsed.num_measures)
        del parsed
        if n_parts == 0 or n_measures < 2:
            return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": "empty_or_too_short"}
        if n_parts < int(cfg["min_parts"]):
            return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"too_few_parts:{n_parts}"}
        if n_parts > int(cfg["max_parts"]):
            return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"too_many_parts:{n_parts}"}
        # Respect dynamic staves/system caps passed from main scheduler
        skip_parts: Set[int] = set(job.get("skip_n_parts", []))
        if n_parts in skip_parts:
            return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"quota_cap_parts:{n_parts}"}

        omit_cont = bool(cfg["omit_continuation_clefs_keys"])
        if cfg["mode"] == "modern":
            rseed = int(job["seed"])
            style_arg: Any = get_modern_preset(str(cfg["modern_preset"]), seed=rseed, jitter=True)
            modern_preset_name: Optional[str] = str(cfg["modern_preset"])
        else:
            sampler = ScribeSampler(**cfg["sampler_kwargs"])
            style_arg, rseed = sampler.sample(stem, int(job.get("variant_idx", 0)))
            modern_preset_name = None

        tmp_png = work_dir / "page.png"
        gt = render_score_handwritten(
            score_path=score_p,
            style_name=style_arg,
            out_png=tmp_png,
            seed=rseed,
            page_w=int(cfg["page_w"]),
            page_h=int(cfg["page_h"]),
            export_train_dir=work_dir / "strips",
            clean_paper=False,
            max_parts=int(cfg["max_parts"]),
            omit_continuation_clefs_keys=omit_cont,
        )
        nonblank = [s for s in gt.get("systems", []) if not s.get("is_blank_prerule")]
        if len(nonblank) < int(cfg["min_systems"]):
            return {
                "ok": False,
                "stem": stem,
                "cluster": cluster,
                "subcluster": subcluster,
                "error": f"too_few_systems:{len(nonblank)}",
            }
        if omit_cont and not bool(gt.get("omit_continuation_clefs_keys", False)):
            return {
                "ok": False,
                "stem": stem,
                "cluster": cluster,
                "subcluster": subcluster,
                "error": "omit_cont_flag_not_active",
            }

        exports = {int(e["system_index"]): e for e in gt.get("train_exports", [])}
        bek_tmp_dir = work_dir / "bekern_v2"
        bek_tmp_dir.mkdir(parents=True, exist_ok=True)
        bek_rel_paths: List[str] = []
        n_tokens = 0
        n_expr_tokens = 0
        expr_types_found: Set[str] = set()
        for s in nonblank:
            k = int(s["system_index"])
            n_meas = int(s["measure_end"]) - int(s["measure_start"])
            e = exports.get(k)
            if not e or not e.get("musicxml") or not Path(e["musicxml"]).exists():
                return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"musicxml_missing_sys{k}"}

            sys_stem = f"{stem}_s{k}"
            cmd = [
                str(aser_bin),
                "bekern",
                "--v2",
                "--input",
                str(e["musicxml"]),
                "--measures",
                f"1..{max(1, n_meas)}",
                "--out",
                str(bek_tmp_dir),
                "--stem",
                sys_stem,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            bek_p = bek_tmp_dir / f"{sys_stem}-bekern.txt"
            if proc.returncode != 0 or not bek_p.exists():
                return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"bekern_v2_fail_sys{k}"}

            raw_text = bek_p.read_text(encoding="utf-8")
            canon = bekern_canon.canonicalize_bekern_text(raw_text)
            if raw_text.endswith("\n") and not canon.endswith("\n"):
                canon += "\n"
            toks = canon.split()
            if not toks:
                return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"bekern_empty_sys{k}"}
            oov = set(toks) - vocab
            if oov:
                return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"oov_sys{k}:{','.join(sorted(oov))[:60]}"}
            if sum(1 for t in toks if t == "bar") != n_meas:
                return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"barline_mismatch_sys{k}"}

            for t in toks:
                if _is_expressive_token(t):
                    n_expr_tokens += 1
                    expr_types_found.add(t)

            n_tokens += len(toks)
            lbl_name = f"{sys_stem}-bekern.txt"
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
            "subcluster": subcluster,
            "pool": job["pool"],
            "slug": job["slug"],
            "image_rel": f"pages/{jpg_name}",
            "bekerns_rel": bek_rel_paths,
            "n_systems": len(nonblank),
            "n_staves": sum(len(s["staves"]) for s in nonblank),
            "n_parts": n_parts,
            "n_tokens": n_tokens,
            "n_expressive_tokens": n_expr_tokens,
            "expressive_types": sorted(expr_types_found),
            "bekern_schema": "v2",
            "width": int(gt["page_w"]),
            "height": int(gt["page_h"]),
            "sp_1024": round(sp_1024, 3),
            "omit_continuation_clefs_keys": bool(gt.get("omit_continuation_clefs_keys", False)),
            "modern_preset": modern_preset_name,
            "archival_layout": gt.get("archival_layout_profile"),
            "hairline_ink_mode": gt.get("hairline_ink_mode"),
            "scanner_border_mode": gt.get("scanner_border_mode"),
            "sepia_mode": gt.get("sepia_mode"),
            "domain": "handwritten",
            "source": f"hwsim_v01010_{subcluster}",
        }
    except Exception as exc:
        return {
            "ok": False,
            "stem": stem,
            "cluster": cluster,
            "subcluster": subcluster,
            "error": f"exc:{type(exc).__name__}:{str(exc)[:100]}",
        }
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
    fallback_dir: Optional[Path] = None,
) -> Tuple[str, float, bool]:
    tar_dir.mkdir(parents=True, exist_ok=True)
    shard_name = f"exp_d5_hwsim_v01010_shard_{shard_idx:02d}.tar"
    shard_manifest_name = f"manifest_shard_{shard_idx:02d}.jsonl"
    tar_path = tar_dir / shard_name
    shard_manifest_path = tar_dir / shard_manifest_name

    # Embed per-shard manifest inside the tar so every shard is 100% self-describing
    with shard_manifest_path.open("w", encoding="utf-8") as smf:
        for rec in records:
            row = dict(rec)
            row["shard"] = shard_name
            smf.write(json.dumps(row) + "\n")

    with tarfile.open(tar_path, "w") as tf:
        tf.add(str(shard_manifest_path), arcname=shard_manifest_name)
        for rec in records:
            img_p = stage_dir / rec["image_rel"]
            tf.add(str(img_p), arcname=rec["image_rel"])
            for brel in rec["bekerns_rel"]:
                bp = stage_dir / brel
                tf.add(str(bp), arcname=brel)
    sz_mb = tar_path.stat().st_size / (1024 * 1024)
    _log(f"Packed {shard_name}: {len(records)} pages, {sz_mb:.1f} MB (with embedded {shard_manifest_name})")

    uploaded_to_hf = False
    if not no_upload and hf_api is not None:
        try:
            hf_api.upload_file(
                path_or_fileobj=str(tar_path),
                path_in_repo=f"{HF_OUT_PREFIX}/{shard_name}",
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                commit_message=f"EXP-D5: upload {shard_name} ({len(records)} hw-score-sim v0.10.10 expressive pages)",
            )
            uploaded_to_hf = True
            _log(f"Uploaded {HF_OUT_PREFIX}/{shard_name} to HF")
            try:
                hf_api.upload_file(
                    path_or_fileobj=str(shard_manifest_path),
                    path_in_repo=f"{HF_OUT_PREFIX}/{shard_manifest_name}",
                    repo_id=HF_REPO_ID,
                    repo_type="dataset",
                    commit_message=f"EXP-D5: upload {shard_manifest_name} ({len(records)} pages)",
                )
            except Exception as m_exc:
                _log(f"WARNING: Failed to upload {shard_manifest_name} to HF (already inside tar): {m_exc}")
        except Exception as exc:
            _log(
                f"WARNING: HF upload failed for {shard_name} ({type(exc).__name__}: {exc}). "
                f"Preserving shard in Kaggle working fallback dir."
            )
            if fallback_dir is not None:
                fallback_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(tar_path), str(fallback_dir / shard_name))
                shutil.move(str(shard_manifest_path), str(fallback_dir / shard_manifest_name))
                _log(f"Saved fallback shard to {fallback_dir / shard_name}")

        # Clean up local staged files (and tar if uploaded to HF) to keep disk < 3 GB
        if uploaded_to_hf:
            for p in (tar_path, shard_manifest_path):
                try:
                    p.unlink()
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
    return shard_name, round(sz_mb, 2), uploaded_to_hf


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-D5 Kaggle CPU hw-score-sim v0.10.10 Expressive generator")
    parser.add_argument("--total-pages", type=int, default=4500)
    parser.add_argument("--shard-size", type=int, default=750)
    parser.add_argument("--start-shard-idx", type=int, default=0)
    parser.add_argument("--run-tag", type=str, default="")
    parser.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 2)))
    parser.add_argument("--max-minutes", type=float, default=650.0)
    parser.add_argument("--seed", type=int, default=202612025)
    parser.add_argument("--smoke-test", type=int, default=0, help="Run N-page local smoke test")
    parser.add_argument("--local-repo", type=Path, default=None)
    parser.add_argument("--local-hwsim", type=Path, default=None)
    parser.add_argument("--local-pool", type=Path, default=None)
    parser.add_argument("--work-root", type=Path, default=WORK_ROOT)
    parser.add_argument("--fallback-dir", type=Path, default=None)
    parser.add_argument("--no-upload", action="store_true")
    args = parser.parse_args()

    fallback_dir = args.fallback_dir
    if fallback_dir is None:
        if Path("/kaggle/working").exists():
            fallback_dir = Path("/kaggle/working/exp_d5_fallback")
        else:
            fallback_dir = args.work_root / "fallback"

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

    # Verify assembly-serialize bekern --v2 preserves expressive tokens before burning CPU!
    _verify_bekern_v2_expressive(repo_root, aser_bin, vocab_path)

    hwsim_sha = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=str(hwsim_root), text=True
    ).strip()
    _log(f"hw-score-sim HEAD: {hwsim_sha} (pinned {HWSIM_PIN_SHA}) | assembly-serialize: {aser_bin}")

    if args.local_pool is not None:
        pool_dir = args.local_pool.resolve()
    else:
        pool_dir = _download_and_unpack_pool(args.work_root, hf_token)

    total_target = args.smoke_test if args.smoke_test > 0 else args.total_pages
    target_per_subcluster = _compute_targets(total_target)
    enforce_parts_caps = total_target >= 50
    max_1staff = int(total_target * 0.08)   # < 10% hard cap
    max_3staff = int(total_target * 0.25)   # <= 25% cap (down from 54.8% in EXP-D4)
    _log(
        f"Target pages={total_target}, per_subcluster={target_per_subcluster}, "
        f"caps=(1-staff<={max_1staff}, 3-staff<={max_3staff}, enforce={enforce_parts_caps}), "
        f"workers={args.workers}, {_sys_health_str(args.work_root)}"
    )

    candidate_jobs = _build_cluster_jobs(pool_dir, target_per_subcluster, seed=args.seed)
    _log(f"Prepared {len(candidate_jobs)} candidate jobs across {len(SUBCLUSTERS)} subclusters")

    stage_dir = args.work_root / "stage"
    tar_dir = args.work_root / "shards"
    stage_dir.mkdir(parents=True, exist_ok=True)

    counts_sub_ok: Dict[str, int] = {sc: 0 for sc in SUBCLUSTERS}
    counts_cluster_ok: Dict[str, int] = {
        "archival_cont_clef": 0,
        "modern_presets_20c21c": 0,
        "archival_dense_polyphony": 0,
    }
    counts_parts_ok: Dict[int, int] = {}
    pages_with_expressive = 0
    total_expressive_tokens = 0
    error_counts: Dict[str, int] = {}
    all_manifest_rows: List[Dict[str, Any]] = []
    shard_buffer: List[Dict[str, Any]] = []
    shard_infos: List[Dict[str, Any]] = []
    shard_idx = int(args.start_shard_idx)
    stem_counter = 0
    last_logged_ok = 0
    pool_restarts = 0
    max_pool_restarts = 100
    run_tag = args.run_tag.strip()
    tag_prefix = f"expd5_{run_tag}_" if run_tag else "expd5_"

    deadline = t0 + args.max_minutes * 60.0
    job_iter = iter(candidate_jobs)
    jobs_exhausted = False

    def _current_skip_parts() -> List[int]:
        if not enforce_parts_caps:
            return []
        skips: List[int] = []
        if counts_parts_ok.get(1, 0) >= max_1staff:
            skips.append(1)
        if counts_parts_ok.get(3, 0) >= max_3staff:
            skips.append(3)
        return skips

    def _next_needed_job() -> Optional[Dict[str, Any]]:
        nonlocal stem_counter, jobs_exhausted
        skip_p = _current_skip_parts()
        for j in job_iter:
            sc = j["subcluster"]
            if counts_sub_ok[sc] < target_per_subcluster[sc]:
                stem_counter += 1
                j_copy = dict(j)
                j_copy["stem"] = f"{tag_prefix}{sc}_{stem_counter:06d}"
                j_copy["stage_dir"] = str(stage_dir)
                j_copy["skip_n_parts"] = skip_p
                return j_copy
        jobs_exhausted = True
        return None

    def _all_done() -> bool:
        return all(counts_sub_ok[sc] >= target_per_subcluster[sc] for sc in SUBCLUSTERS)

    def _make_pool() -> ProcessPoolExecutor:
        mp_ctx = multiprocessing.get_context("spawn")
        kw: Dict[str, Any] = {
            "max_workers": args.workers,
            "mp_context": mp_ctx,
            "initializer": _init_worker,
            "initargs": (str(repo_root), str(hwsim_root), str(aser_bin), str(vocab_path)),
        }
        if sys.version_info >= (3, 11):
            kw["max_tasks_per_child"] = 15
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
                            sc = res["subcluster"]
                            c = res["cluster"]
                            np_val = int(res.get("n_parts", 0))
                            cap_hit = (
                                enforce_parts_caps
                                and (
                                    (np_val == 1 and counts_parts_ok.get(1, 0) >= max_1staff)
                                    or (np_val == 3 and counts_parts_ok.get(3, 0) >= max_3staff)
                                )
                            )
                            if counts_sub_ok[sc] < target_per_subcluster[sc] and not cap_hit:
                                counts_sub_ok[sc] += 1
                                counts_cluster_ok[c] = counts_cluster_ok.get(c, 0) + 1
                                counts_parts_ok[np_val] = counts_parts_ok.get(np_val, 0) + 1
                                n_ex = int(res.get("n_expressive_tokens", 0))
                                if n_ex > 0:
                                    pages_with_expressive += 1
                                    total_expressive_tokens += n_ex
                                shard_buffer.append(res)
                                if len(shard_buffer) >= args.shard_size:
                                    sname, sz_mb, uploaded_ok = _pack_and_upload_shard(
                                        shard_idx,
                                        shard_buffer,
                                        stage_dir,
                                        tar_dir,
                                        hf_api,
                                        args.no_upload,
                                        fallback_dir=fallback_dir,
                                    )
                                    for rec in shard_buffer:
                                        rec["shard"] = sname
                                        all_manifest_rows.append(rec)
                                    shard_infos.append(
                                        {
                                            "shard": sname,
                                            "pages": len(shard_buffer),
                                            "size_mb": sz_mb,
                                            "uploaded_to_hf": uploaded_ok,
                                        }
                                    )
                                    shard_buffer = []
                                    shard_idx += 1
                            else:
                                # Extra page beyond subcluster/parts target; clean up staged files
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

                        tot_ok = sum(counts_sub_ok.values())
                        if tot_ok > last_logged_ok and (tot_ok % 100 == 0 or tot_ok <= 5):
                            last_logged_ok = tot_ok
                            elapsed = time.time() - t0
                            rate = tot_ok / max(1.0, elapsed) * 60.0
                            _log(
                                f"Progress: {tot_ok}/{total_target} ({rate:.1f} pages/min) "
                                f"clusters={counts_cluster_ok} parts={dict(sorted(counts_parts_ok.items()))} "
                                f"expr_pages={pages_with_expressive}/{tot_ok} "
                                f"errs={dict(sorted(error_counts.items())[:5])} "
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
            sname, sz_mb, uploaded_ok = _pack_and_upload_shard(
                shard_idx,
                shard_buffer,
                stage_dir,
                tar_dir,
                hf_api,
                args.no_upload,
                fallback_dir=fallback_dir,
            )
            for rec in shard_buffer:
                rec["shard"] = sname
                all_manifest_rows.append(rec)
            shard_infos.append(
                {
                    "shard": sname,
                    "pages": len(shard_buffer),
                    "size_mb": sz_mb,
                    "uploaded_to_hf": uploaded_ok,
                }
            )
            shard_buffer = []

    manifest_name = f"manifest_exp_d5_{run_tag}.jsonl" if run_tag else "manifest_exp_d5.jsonl"
    summary_name = f"summary_exp_d5_{run_tag}.json" if run_tag else "summary_exp_d5.json"
    manifest_path = args.work_root / manifest_name
    with manifest_path.open("w", encoding="utf-8") as mf:
        for row in all_manifest_rows:
            mf.write(json.dumps(row) + "\n")

    elapsed_sec = round(time.time() - t0, 1)
    summary = {
        "exp_id": EXP_ID,
        "run_tag": run_tag,
        "start_shard_idx": int(args.start_shard_idx),
        "seed": int(args.seed),
        "hwsim_sha": hwsim_sha,
        "hwsim_pin": HWSIM_PIN_SHA,
        "bekern_schema": "v2",
        "status": "COMPLETED" if _all_done() else "PARTIAL_TIMEOUT",
        "completed_at": _utc_now(),
        "elapsed_sec": elapsed_sec,
        "total_pages": len(all_manifest_rows),
        "target_pages": total_target,
        "counts_by_cluster": counts_cluster_ok,
        "counts_by_subcluster": counts_sub_ok,
        "counts_by_staves_per_system": {str(k): v for k, v in sorted(counts_parts_ok.items())},
        "expressive_stats": {
            "pages_with_expressive": pages_with_expressive,
            "total_expressive_tokens": total_expressive_tokens,
            "pct_pages_with_expressive": round(
                100.0 * pages_with_expressive / max(1, len(all_manifest_rows)), 2
            ),
        },
        "shards": shard_infos,
        "error_counts": error_counts,
        "pool_restarts": pool_restarts,
        "hf_prefix": HF_OUT_PREFIX,
    }
    summary_path = args.work_root / summary_name
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Always mirror manifest + summary into Kaggle working fallback dir for zero-loss recovery
    try:
        fallback_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(manifest_path), str(fallback_dir / manifest_name))
        shutil.copy2(str(summary_path), str(fallback_dir / summary_name))
    except OSError as fb_exc:
        _log(f"WARNING: Could not copy manifest/summary to {fallback_dir}: {fb_exc}")

    _log(f"DONE: {json.dumps(summary)}")

    if not args.no_upload and hf_api is not None:
        for local_p, repo_p, cmsg in (
            (
                manifest_path,
                f"{HF_OUT_PREFIX}/{manifest_name}",
                f"EXP-D5: upload {manifest_name} ({len(all_manifest_rows)} pages)",
            ),
            (
                summary_path,
                f"{HF_OUT_PREFIX}/{summary_name}",
                f"EXP-D5: upload {summary_name} ({len(all_manifest_rows)} pages)",
            ),
            (
                summary_path,
                HF_RUN_LEDGER,
                f"EXP-D5: update run ledger ({len(all_manifest_rows)} pages)",
            ),
        ):
            try:
                hf_api.upload_file(
                    path_or_fileobj=str(local_p),
                    path_in_repo=repo_p,
                    repo_id=HF_REPO_ID,
                    repo_type="dataset",
                    commit_message=cmsg,
                )
            except Exception as u_exc:
                _log(f"WARNING: Failed to upload {repo_p} to HF: {type(u_exc).__name__}: {u_exc}")
        _log("Finished HF manifest/summary/ledger upload phase.")


if __name__ == "__main__":
    main()

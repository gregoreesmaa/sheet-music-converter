#!/usr/bin/env python3
"""EXP-D28e (Kaggle CPU, 0 GPU quota): Generate 4,500 native `bekern --full`
(`747`-vocab, Layer 0+1+2+3) full-page handwritten scores using pinned
`hw-score-sim` (`main` @ `49dd5c0+`, v0.10.17) and `assembly-serialize bekern --full`
(`mscz-rs@c404d1f+`), with 55% modern 20c-21c era, 30% T4 omitted-clef,
15% dense polyphony, handwritten <harm>/<reh>/<fb>, 0.0 decorative overlays,
14-field Canonical Row Schema, and inline 65/35 photo/clean capture parity via `photo-degrade`,
streaming 750-page `.tar` shards to HF `datasets/iter20/exp_d28e_hwsim_v5_cert_full/`.

Key Upgrades over EXP-D5:
  - Latest `hw-score-sim` (`main` @ `08f5148+`): Round 19 v0.10.12 realism (RISM cov=0.855, ALLC rgb=0.830, bin=0.770, bidirectional ductus slant + modern landscape parity) +
    visual-to-MusicXML parity for C-1/C-2/C-4/F-3 clefs, 8va/8vb ottavas,
    6 articulations, multi-<words>, <time symbol>, dynamics, and _STROKE_FONT
    Unicode diacritics.
  - Native `assembly-serialize bekern --full` (`<schema:full>`, `746`-vocab,
    Layer 0+1+2+3) invoked strictly on each page's re-exported per-system
    MusicXML (`<schema:full>` on `s00`, stripped on `s01+`), validated via
    Gate 5.3 (`encode_bekern_full_sequence`, <= 3950 tokens on both heads,
    0 OOV, `BekernFullGrammarState(strict=False)`, UTF-8 round-trip).
  - Hard-pinned suppression of ALL 5 unannotated decorative-text keys:
      * `chord_symbols_prob = 0.0`
      * `annotation_persona = "none"`
      * `overlay_density = 0.0`
      * `caret_callout_prob = 0.0`
      * `margin_annotations_prob = 0.0`
    plus per-page assert that `manuscript_summary["counts_by_layer"]` has 0
    entries for `chord_symbols`, `overlay_persona`, and `caret_callout`.
  - Exact `_STROKE_FONT` (after NFKD base decomposition matching `renderer.py`
    and `.lower()`) & flattened `<metronome>` parity gate: pages with any
    unrendered Layer-3 glyph or flattened metronome get `layer_mask = 14`;
    clean pages get `layer_mask = 15`.
  - Full surgical lineage metadata (`source_score`, `source_sha256`, `page_idx_1based`,
    `measure_ranges`, `hw_sim_commit`, `mscz_rs_commit`, `bekern_version: "full"`,
    `layer_mask`, `layer3_counts`, `domain: "synth_hw"`).
  - Fixes EXP-D5's `dense_piano_2staff` queue exhaustion (120x oversampling).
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
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import unicodedata
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

EXP_ID = "2026-12-07T21-20-exp-d28e-hwsim-v5-cert-full"
HWSIM_MIN_ANCESTOR = "a66d471"
DOC_PHOTO_MIN_ANCESTOR = "d49019e"
MSCZ_MIN_ANCESTOR = "c404d1f"
HF_REPO_ID = "gregoreesmaa/sheet-music-converter-omr"
HF_POOL_TAR = "datasets/iter17a/exp_d2_source_scores_pool.tar.gz"
HF_OUT_PREFIX = "datasets/iter20/exp_d28e_hwsim_v5_cert_full"
HF_RUN_LEDGER = f"runs/{EXP_ID}.json"

REPO_GIT_URL = "https://github.com/gregoreesmaa/sheet-music-converter.git"
HWSIM_GIT_URL = "https://github.com/gregoreesmaa/hw-score-sim.git"
MSCZ_GIT_URL = "https://github.com/gregoreesmaa/mscz-rs.git"
DOC_PHOTO_GIT_URL = "https://github.com/gregoreesmaa/doc-photo-degrade.git"

WORK_ROOT = Path("/tmp/work_exp_d28e")
MAX_DUAL_HEAD_TOKENS = 3950

LAYER3_TAG_TO_COUNT_KEY: Dict[str, str] = {
    "<sys_lyr>": "sys_lyr",
    "<harm>": "harm",
    "<tempo>": "tempo",
    "<dir>": "dir",
    "<reh>": "reh",
    "<fb>": "fb",
    "<part_name>": "part_name",
}

FORBIDDEN_MANUSCRIPT_LAYERS: Tuple[str, ...] = (
    "chord_symbols",
    "overlay_persona",
    "caret_callout",
    "margin_annotations",
)

RIGHT_BARLINE_TOKENS: Set[str] = {
    "bar",
    "bar-double",
    "bar-final",
    "bar-repeat-end",
    "bar-repeat-both",
}

_ANCHOR_TOK_RE = re.compile(r"^(?:v=\d+|@\d+|s=\d+|p=\d+)$")
_FLATTENED_METRONOME_RE = re.compile(
    r"(?i)(?:\b(?:whole|half|quarter|eighth|16th|32nd|64th|[whqes])\.?\s*=\s*\d+|\b(?:mm|m\.m\.)\s*=?\s*\d+)"
)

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
    "modern_tablet_stylus",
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
    "modern_tablet_stylus": "modern_presets_20c21c",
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
    "8va-",
    "8vb-",
    "15ma-",
    "15mb-",
    "pedal-",
    "tremolo-",
    "mordent-",
    "trill-",
    "gliss-",
    "arp-",
)
EXPRESSIVE_EXACT: Set[str] = {
    "stacc",
    "accent",
    "tenuto",
    "marcato",
    "fermata",
    "grace",
    "grace-slash",
    "turn",
    "turn-inv",
    "breath",
    "caesura",
}

_WORKER_CTX: Dict[str, Any] = {}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    print(f"[{_utc_now()}] [EXP-D28e] {msg}", flush=True)


def _is_expressive_token(tok: str) -> bool:
    return tok in EXPRESSIVE_EXACT or tok.startswith(EXPRESSIVE_PREFIXES)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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
    local_mscz: Optional[Path] = None,
    local_doc_photo: Optional[Path] = None,
) -> Tuple[Path, Path, Path, Path, str, str, str]:
    work_root.mkdir(parents=True, exist_ok=True)

    if local_repo is not None:
        repo_root = local_repo.resolve()
    else:
        repo_root = work_root / "sheet-music-converter"
        if not (repo_root / ".git").exists():
            _run_cmd(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "--branch",
                    "master",
                    "--single-branch",
                    REPO_GIT_URL,
                    str(repo_root),
                ]
            )
        else:
            _run_cmd(["git", "fetch", "--depth", "1", "origin", "master"], cwd=repo_root)
            _run_cmd(["git", "checkout", "-B", "master", "FETCH_HEAD"], cwd=repo_root)

    if local_hwsim is not None:
        hwsim_root = local_hwsim.resolve()
    else:
        hwsim_root = work_root / "hw-score-sim"
        if not (hwsim_root / ".git").exists():
            _run_cmd(
                [
                    "git",
                    "clone",
                    "--branch",
                    "main",
                    "--single-branch",
                    HWSIM_GIT_URL,
                    str(hwsim_root),
                ]
            )
        else:
            _run_cmd(["git", "fetch", "origin", "main"], cwd=hwsim_root)
            _run_cmd(["git", "checkout", "-B", "main", "FETCH_HEAD"], cwd=hwsim_root)

    hw_sim_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(hwsim_root), text=True
    ).strip()
    anc_check = subprocess.run(
        ["git", "merge-base", "--is-ancestor", HWSIM_MIN_ANCESTOR, "HEAD"],
        cwd=str(hwsim_root),
        check=False,
    )
    assert anc_check.returncode == 0, (
        f"hw-score-sim HEAD {hw_sim_commit} does not contain required commit {HWSIM_MIN_ANCESTOR}"
    )

    if local_mscz is not None:
        mscz_root = local_mscz.resolve()
    else:
        mscz_root = repo_root.parent / "mscz-rs"
        if not (mscz_root / ".git").exists():
            _run_cmd(["git", "clone", "--branch", "main", "--single-branch", MSCZ_GIT_URL, str(mscz_root)])
        else:
            _run_cmd(["git", "fetch", "origin", "main"], cwd=mscz_root)
            _run_cmd(["git", "checkout", "-B", "main", "FETCH_HEAD"], cwd=mscz_root)

    mscz_rs_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(mscz_root), text=True
    ).strip()
    mscz_anc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", MSCZ_MIN_ANCESTOR, "HEAD"],
        cwd=str(mscz_root),
        check=False,
    )
    assert mscz_anc.returncode == 0, (
        f"mscz-rs HEAD {mscz_rs_commit} does not contain required commit {MSCZ_MIN_ANCESTOR}"
    )

    if local_doc_photo is not None:
        doc_photo_root = local_doc_photo.resolve()
    else:
        doc_photo_root = repo_root.parent / "doc-photo-degrade"
        if not (doc_photo_root / ".git").exists():
            _run_cmd(["git", "clone", "--depth", "25", "--branch", "main", "--single-branch", DOC_PHOTO_GIT_URL, str(doc_photo_root)])
        else:
            _run_cmd(["git", "fetch", "--depth", "1", "origin", "main"], cwd=doc_photo_root)
            _run_cmd(["git", "checkout", "-B", "main", "FETCH_HEAD"], cwd=doc_photo_root)

    photo_degrade_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(doc_photo_root), text=True
    ).strip()
    _chk_dp = subprocess.run(["git", "merge-base", "--is-ancestor", DOC_PHOTO_MIN_ANCESTOR, "HEAD"], cwd=str(doc_photo_root))
    assert _chk_dp.returncode == 0, f"doc-photo-degrade HEAD {photo_degrade_commit} missing {DOC_PHOTO_MIN_ANCESTOR}"

    # Locate or build release assembly-serialize and photo-degrade binaries
    aser_bin: Optional[Path] = None
    photo_bin: Optional[Path] = None
    if local_repo is not None:
        for rel in ("release/assembly-serialize.exe", "release/assembly-serialize"):
            cand = repo_root / "converter" / "assembly-serialize" / "target" / rel
            if cand.exists():
                aser_bin = cand
                break
        for rel in ("release/photo-degrade.exe", "release/photo-degrade"):
            cand = repo_root / "data-gen" / "photo-degrade" / "target" / rel
            if cand.exists():
                photo_bin = cand
                break

    if aser_bin is None or photo_bin is None:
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
        if aser_bin is None:
            aser_manifest = repo_root / "converter" / "assembly-serialize" / "Cargo.toml"
            _run_cmd(["cargo", "build", "--release", "--manifest-path", str(aser_manifest)], env=env)
            aser_bin = aser_manifest.parent / "target" / "release" / "assembly-serialize"
        if photo_bin is None:
            photo_manifest = repo_root / "data-gen" / "photo-degrade" / "Cargo.toml"
            _run_cmd(["cargo", "build", "--release", "--manifest-path", str(photo_manifest)], env=env)
            photo_bin = photo_manifest.parent / "target" / "release" / "photo-degrade"

    assert aser_bin is not None and aser_bin.exists(), f"Missing assembly-serialize binary: {aser_bin}"
    assert photo_bin is not None and photo_bin.exists(), f"Missing photo-degrade binary: {photo_bin}"
    assert (hwsim_root / "src" / "hw_score_sim").exists(), f"Missing hw_score_sim in {hwsim_root}"
    return repo_root, hwsim_root, aser_bin, photo_bin, hw_sim_commit, mscz_rs_commit, photo_degrade_commit


def _verify_bekern_full_pipeline(repo_root: Path, aser_bin: Path) -> None:
    """Hard-assert that `assembly-serialize bekern --full` emits `<schema:full>`,
    expressive tokens, Layer-3 spans, 0 OOV against 746-vocab, and passes FSA."""
    mvd_dir = str(repo_root / "tmp-train" / "mvd")
    if mvd_dir not in sys.path:
        sys.path.insert(0, mvd_dir)
    import bekern_full as bf  # type: ignore

    assert bf.is_bekern_full_vocab_size(bf.FULL_VOCAB_SIZE), (
        f"Unexpected bekern-full vocab size: {bf.FULL_VOCAB_SIZE}"
    )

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
      <direction placement="above"><direction-type><words>Allegro</words></direction-type><staff>1</staff></direction>
      <direction placement="below"><direction-type><dynamics><f/></dynamics></direction-type><staff>1</staff></direction>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff>
        <notations><slur type="start" number="1"/><articulations><staccato/></articulations></notations>
        <lyric number="1"><text>La</text></lyric>
      </note>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>12</duration><voice>1</voice><type>half</type><dot/><staff>1</staff>
        <notations><slur type="stop" number="1"/></notations>
      </note>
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
            "--full",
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
        assert proc.returncode == 0, f"bekern --full probe failed: {proc.stderr}"
        txt = (td_p / "probe-bekern.txt").read_text(encoding="utf-8").strip()
        assert txt.startswith("<schema:full>"), f"Missing <schema:full> prefix: {txt[:80]}"
        enc = bf.encode_bekern_full_sequence(txt, add_bos_eos=True)
        fsa = bf.BekernFullGrammarState(strict=False)
        for tid in enc["music_ids"][1:-1]:
            fsa.step(tid)
        tags_found = {m["tag"] for m in enc["text_span_meta"]}
        assert "<sys_lyr>" in tags_found and ("<tempo>" in tags_found or "<dir>" in tags_found), (
            f"Missing Layer-3 spans in probe: {enc['text_span_meta']}"
        )
        _log(
            f"Verified assembly-serialize bekern --full ({bf.FULL_VOCAB_SIZE}-vocab, 0 OOV, FSA PASS, "
            f"Layer-3 tags={sorted(tags_found)})"
        )


def _extract_rendered_layer3_text(raw_span_text: str) -> str:
    """Strip structural bekern-full anchor tokens (`v=1`, `@0`, `s=1`) from a text span."""
    words = [w for w in raw_span_text.split() if not _ANCHOR_TOK_RE.match(w)]
    return " ".join(words)


def _check_layer3_stroke_font_and_metronome(
    text_span_meta: List[Dict[str, Any]],
    stroke_font_keys: Set[str],
    ligature_map: Dict[str, str],
    xml_has_metronome: bool,
) -> Tuple[int, Optional[str]]:
    """Exact `_STROKE_FONT` (with NFKD base decomposition matching `renderer.py`) &
    flattened `<metronome>` parity gate. Returns `(layer_mask, reason_if_14)`."""
    if xml_has_metronome:
        return 14, "xml_metronome"

    allowed = stroke_font_keys | {" "}
    for meta in text_span_meta:
        rendered_txt = _extract_rendered_layer3_text(str(meta.get("text", "")))
        if not rendered_txt:
            continue
        if _FLATTENED_METRONOME_RE.search(rendered_txt):
            return 14, f"flattened_metronome:{rendered_txt[:40]}"
        for ch in rendered_txt:
            expanded = ligature_map.get(ch, ch)
            for ech in expanded:
                low = ech.lower()
                if low in allowed:
                    continue
                # NFKD base decomposition matching renderer.py `_resolve_stroke_glyph`
                decomp = unicodedata.normalize("NFKD", ech)
                base_chars = [c for c in decomp if unicodedata.category(c) != "Mn"]
                if not base_chars:
                    return 14, f"unrendered_glyph:U+{ord(ech):04X}"
                base_low = base_chars[0].lower()
                if base_low not in allowed:
                    return 14, f"unrendered_glyph:{ech!r}(U+{ord(ech):04X})"
    return 15, None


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
    targets = {sc: 0 for sc in SUBCLUSTERS}
    if total_target <= 0:
        return targets
    if total_target == 3:
        targets["cont_clef_sq"] = 1
        targets["modern_pencil_hb"] = 1
        targets["dense_piano_2staff"] = 1
        return targets
    # EXP-D25 VARIANCE.md v5: 55% modern 20c-21c presets (incl. >=550 tablet_stylus) + 20% T6_orch (5-16st) + 25% archival_cont_clef/dense_piano
    cluster_b_total = int(round(total_target * 0.55))
    orch_total = int(round(total_target * 0.20))
    rem_arch = total_target - cluster_b_total - orch_total
    piano_total = int(round(rem_arch * (80.0 / 300.0)))
    cluster_a_total = rem_arch - piano_total

    targets["cont_clef_sq"] = int(round(cluster_a_total * (750.0 / 1350.0)))
    targets["cont_clef_chamber_vocal"] = cluster_a_total - targets["cont_clef_sq"]

    base_b = cluster_b_total // len(MODERN_SUBCLUSTERS)
    rem_b = cluster_b_total % len(MODERN_SUBCLUSTERS)
    for idx, sc in enumerate(MODERN_SUBCLUSTERS):
        targets[sc] = base_b + (1 if idx < rem_b else 0)

    targets["dense_piano_2staff"] = piano_total
    targets["dense_choir_orch"] = orch_total
    return targets


def _build_cluster_jobs(
    pool_dir: Path,
    target_per_subcluster: Dict[str, int],
    seed: int = 99000,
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
                f"exp_d22|{seed}|{subcluster}|{entry['rel_path']}|{variant_idx}|{serial}".encode()
            ).hexdigest()[:8],
            16,
        )
        return {
            "cluster": SUBCLUSTER_TO_CLUSTER[subcluster],
            "subcluster": subcluster,
            "pool": entry["pool"],
            "slug": entry["slug"],
            "rel_path": entry["rel_path"],
            "score_path": entry["abs_path"],
            "variant_idx": variant_idx,
            "seed": jseed,
            "serial": serial,
        }

    per_q: Dict[str, List[Dict[str, Any]]] = {sc: [] for sc in SUBCLUSTERS}

    sc_sq = "cont_clef_sq"
    need_sq = int(target_per_subcluster.get(sc_sq, 0) * 5.0) + (32 if target_per_subcluster.get(sc_sq, 0) > 0 else 0)
    for v_idx in range(20):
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

    sc_cv = "cont_clef_chamber_vocal"
    need_cv = int(target_per_subcluster.get(sc_cv, 0) * 6.0) + (32 if target_per_subcluster.get(sc_cv, 0) > 0 else 0)
    cv_pool = piano_rich_entries + chorale_entries + sq_entries + multi_rich_entries + lieder_entries
    v_idx = 0
    while len(per_q[sc_cv]) < need_cv and cv_pool:
        for e in cv_pool:
            if len(per_q[sc_cv]) >= need_cv:
                break
            per_q[sc_cv].append(_make_job(sc_cv, e, v_idx))
        v_idx += 1

    all_mod = list(piano_rich_entries) + list(sq_entries) + list(chorale_entries) + list(multi_rich_entries) + list(lieder_entries)
    for m_idx, sc_mod in enumerate(MODERN_SUBCLUSTERS):
        t = target_per_subcluster.get(sc_mod, 0)
        need_m = int(t * 6.0) + (32 if t > 0 else 0)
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

    # Cluster C1 (dense_piano_2staff): 120x oversampling so strict 2-part filter never exhausts queue
    sc_pl = "dense_piano_2staff"
    need_pl = int(target_per_subcluster.get(sc_pl, 0) * 120.0) + (64 if target_per_subcluster.get(sc_pl, 0) > 0 else 0)
    pl_pool = list(piano_rich_entries) + list(reversed(lieder_entries)) + list(general_entries)
    v_idx = 0
    while len(per_q[sc_pl]) < need_pl and pl_pool:
        for e in pl_pool:
            if len(per_q[sc_pl]) >= need_pl:
                break
            per_q[sc_pl].append(_make_job(sc_pl, e, v_idx))
        v_idx += 1

    sc_ch = "dense_choir_orch"
    need_ch = int(target_per_subcluster.get(sc_ch, 0) * 10.0) + (48 if target_per_subcluster.get(sc_ch, 0) > 0 else 0)
    ch_pool = multi_rich_entries + chorale_entries + sq_entries + lieder_entries
    v_idx = 0
    while len(per_q[sc_ch]) < need_ch and ch_pool:
        for e in ch_pool:
            if len(per_q[sc_ch]) >= need_ch:
                break
            per_q[sc_ch].append(_make_job(sc_ch, e, v_idx))
        v_idx += 1

    schedule_pattern: Tuple[str, ...] = (
        "modern_pencil_hb",
        "cont_clef_sq",
        "modern_ballpoint_blue",
        "dense_piano_2staff",
        "modern_ballpoint_black",
        "cont_clef_chamber_vocal",
        "modern_fineliner_jazz",
        "dense_choir_orch",
        "modern_rehearsal_annotated",
        "modern_tablet_stylus",
        "cont_clef_sq",
        "modern_pencil_hb",
        "cont_clef_chamber_vocal",
        "modern_ballpoint_blue",
        "dense_piano_2staff",
        "modern_ballpoint_black",
        "cont_clef_sq",
        "modern_fineliner_jazz",
        "dense_choir_orch",
        "modern_rehearsal_annotated",
        "modern_tablet_stylus",
        "cont_clef_chamber_vocal",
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


def _sample_dpi_dims(r: random.Random, portrait_prob: float) -> Tuple[int, int, bool]:
    """Sample page dimensions across all 4 VARIANCE.md DPI buckets (low/mid_low/mid_high/high)."""
    u = r.random()
    if u < 0.15:
        long_edge = r.randint(960, 1160)
    elif u < 0.45:
        long_edge = r.randint(1240, 1520)
    elif u < 0.80:
        long_edge = r.randint(1560, 1960)
    else:
        long_edge = r.randint(2000, 2480)
    is_portrait = r.random() < portrait_prob
    ratio = r.uniform(0.70, 0.85)
    short_edge = max(720, int(round(long_edge * ratio)))
    return (short_edge, long_edge, True) if is_portrait else (long_edge, short_edge, False)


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
        w, h, _is_p = _sample_dpi_dims(r, 0.65)
        layout = DENSE_PORTRAIT_LAYOUTS[r.randrange(len(DENSE_PORTRAIT_LAYOUTS))] if _is_p else DENSE_OBLONG_LAYOUTS[r.randrange(len(DENSE_OBLONG_LAYOUTS))]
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
        w, h, _is_p = _sample_dpi_dims(r, 0.75)
        layout = DENSE_PORTRAIT_LAYOUTS[r.randrange(len(DENSE_PORTRAIT_LAYOUTS))] if _is_p else DENSE_OBLONG_LAYOUTS[r.randrange(len(DENSE_OBLONG_LAYOUTS))]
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
        w, h, _is_p = _sample_dpi_dims(r, 0.65)
        layout = DENSE_PORTRAIT_LAYOUTS[r.randrange(len(DENSE_PORTRAIT_LAYOUTS))] if _is_p else DENSE_OBLONG_LAYOUTS[r.randrange(len(DENSE_OBLONG_LAYOUTS))]
        ink_mode = ("mixed", "faint_sepia", "faint_sepia_bleed")[r.randrange(3)]
        return {
            "mode": "archival",
            "page_w": w,
            "page_h": h,
            "omit_continuation_clefs_keys": False,
            "min_systems": 1,
            "min_parts": 5,
            "max_parts": 16,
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

    w, h, _ = _sample_dpi_dims(r, 0.80)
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


def _pin_unannotated_text_off(style_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Hard-pin ALL 5 unannotated decorative-text keys off (PLAN.md Hardened v3 §2.3)."""
    out = dict(style_dict)
    out["chord_symbols_prob"] = 0.0
    out["annotation_persona"] = "none"
    out["overlay_density"] = 0.0
    out["caret_callout_prob"] = 0.0
    out["margin_annotations_prob"] = 0.0
    return out


def _init_worker(
    repo_root_s: str,
    hwsim_root_s: str,
    aser_bin_s: str,
    photo_bin_s: str,
    hw_sim_commit: str,
    mscz_rs_commit: str,
    photo_degrade_commit: str,
    photo_prob: float,
) -> None:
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

    import bekern_full  # type: ignore
    from hw_score_sim import renderer as hw_renderer  # type: ignore
    from hw_score_sim.modern_presets import get_modern_preset  # type: ignore
    from hw_score_sim.musescore_compat import parse_score  # type: ignore
    from hw_score_sim.renderer import render_score_handwritten  # type: ignore
    from hw_score_sim.ml_export import build_hw_meta, to_canonical_row  # type: ignore
    from hw_score_sim.sampler import ScribeSampler  # type: ignore

    # Disable hw-score-sim's internal bekern call; we invoke `assembly-serialize bekern --full` directly!
    hw_renderer._find_assembly_serialize_bin = lambda: None  # type: ignore[assignment]

    stroke_font_keys = {k.lower() for k in hw_renderer._STROKE_FONT.keys()}
    ligature_map = dict(getattr(hw_renderer, "_TEXT_CHAR_NORMALIZE", {}))

    _WORKER_CTX.update(
        {
            "bekern_full": bekern_full,
            "parse_score": parse_score,
            "render_score_handwritten": render_score_handwritten,
            "ScribeSampler": ScribeSampler,
            "get_modern_preset": get_modern_preset,
            "to_canonical_row": to_canonical_row,
            "build_hw_meta": build_hw_meta,
            "aser_bin": Path(aser_bin_s),
            "photo_bin": Path(photo_bin_s),
            "stroke_font_keys": stroke_font_keys,
            "ligature_map": ligature_map,
            "hw_sim_commit": hw_sim_commit,
            "mscz_rs_commit": mscz_rs_commit,
            "photo_degrade_commit": photo_degrade_commit,
            "photo_prob": float(photo_prob),
        }
    )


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
        bf = _WORKER_CTX["bekern_full"]
        parse_score = _WORKER_CTX["parse_score"]
        render_score_handwritten = _WORKER_CTX["render_score_handwritten"]
        ScribeSampler = _WORKER_CTX["ScribeSampler"]
        get_modern_preset = _WORKER_CTX["get_modern_preset"]
        to_canonical_row = _WORKER_CTX["to_canonical_row"]
        build_hw_meta = _WORKER_CTX["build_hw_meta"]
        aser_bin: Path = _WORKER_CTX["aser_bin"]
        photo_bin: Path = _WORKER_CTX["photo_bin"]
        stroke_font_keys: Set[str] = _WORKER_CTX["stroke_font_keys"]
        ligature_map: Dict[str, str] = _WORKER_CTX["ligature_map"]
        hw_sim_commit: str = _WORKER_CTX["hw_sim_commit"]
        mscz_rs_commit: str = _WORKER_CTX["mscz_rs_commit"]
        photo_degrade_commit: str = _WORKER_CTX["photo_degrade_commit"]
        photo_prob: float = float(_WORKER_CTX["photo_prob"])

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
        skip_parts: Set[int] = set(job.get("skip_n_parts", []))
        if n_parts in skip_parts:
            return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"quota_cap_parts:{n_parts}"}

        omit_cont = bool(cfg["omit_continuation_clefs_keys"])
        if cfg["mode"] == "modern":
            rseed = int(job["seed"])
            raw_style = get_modern_preset(str(cfg["modern_preset"]), seed=rseed, jitter=True)
            modern_preset_name: Optional[str] = str(cfg["modern_preset"])
        else:
            sampler = ScribeSampler(**cfg["sampler_kwargs"])
            raw_style, rseed = sampler.sample(stem, int(job.get("variant_idx", 0)))
            modern_preset_name = None

        style_arg = _pin_unannotated_text_off(raw_style)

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

        # Hard assert: 0 unannotated decorative layers in manuscript_summary
        ms_summary = gt.get("manuscript_summary") or {}
        counts_by_layer = ms_summary.get("counts_by_layer") or {}
        for bad_layer in FORBIDDEN_MANUSCRIPT_LAYERS:
            cnt = int(counts_by_layer.get(bad_layer, 0) or 0)
            assert cnt == 0, (
                f"Forbidden unannotated layer {bad_layer}={cnt} leaked despite hard-pinning!"
            )

        nonblank = [s for s in gt.get("systems", []) if not s.get("is_blank_prerule")]
        if len(nonblank) < int(cfg["min_systems"]):
            return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"too_few_systems:{len(nonblank)}"}
        if omit_cont and not bool(gt.get("omit_continuation_clefs_keys", False)):
            return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": "omit_cont_flag_not_active"}

        exports = {int(e["system_index"]): e for e in gt.get("train_exports", [])}
        bek_tmp_dir = work_dir / "bekern_full"
        bek_tmp_dir.mkdir(parents=True, exist_ok=True)
        bek_rel_paths: List[str] = []
        sys_texts: List[str] = []
        measure_ranges: List[List[int]] = []
        xml_has_metronome = False
        n_expr_tokens = 0
        expr_types_found: Set[str] = set()

        for s_idx, s in enumerate(nonblank):
            k = int(s["system_index"])
            m_start_0 = int(s["measure_start"])
            m_end_0 = int(s["measure_end"])
            n_meas = m_end_0 - m_start_0
            measure_ranges.append([m_start_0 + 1, m_end_0])
            e = exports.get(k)
            if not e or not e.get("musicxml") or not Path(e["musicxml"]).exists():
                return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"musicxml_missing_sys{k}"}

            mxml_path = Path(e["musicxml"])
            mxml_raw = mxml_path.read_text(encoding="utf-8", errors="ignore")
            if "<metronome" in mxml_raw:
                xml_has_metronome = True

            sys_stem = f"{stem}_s{s_idx:02d}"
            cmd = [
                str(aser_bin),
                "bekern",
                "--full",
                "--input",
                str(mxml_path),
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
                return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"bekern_full_fail_sys{s_idx}"}

            txt = bek_p.read_text(encoding="utf-8").strip()
            if not txt.startswith("<schema:full>"):
                return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"missing_schema_full_sys{s_idx}"}
            if s_idx > 0:
                txt = txt[len("<schema:full>"):].lstrip()
            if not txt:
                return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"bekern_empty_sys{s_idx}"}

            # Per-system barline count parity check (using right barline tokens outside text spans)
            try:
                sys_enc = bf.encode_bekern_full_sequence(txt, add_bos_eos=False)
            except Exception as exc:
                return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"oov_sys{s_idx}:{str(exc)[:60]}"}
            sys_music_toks = [bf.FULL_ID_TO_TOKEN[tid] for tid in sys_enc["music_ids"]]
            n_bars = sum(1 for t in sys_music_toks if t in RIGHT_BARLINE_TOKENS)
            if n_bars != n_meas:
                return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"barline_mismatch_sys{s_idx}"}

            for t in sys_music_toks:
                if _is_expressive_token(t):
                    n_expr_tokens += 1
                    expr_types_found.add(t)

            sys_texts.append(txt)

        # Full-page Gate 5.3 validation: dual-head budget <= 3950, 0 OOV, UTF-8 round-trip, FSA
        full_page_text = " <sys> ".join(sys_texts)
        try:
            enc = bf.encode_bekern_full_sequence(full_page_text, add_bos_eos=True)
        except Exception as exc:
            return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"page_encode_err:{str(exc)[:60]}"}

        music_ids: List[int] = enc["music_ids"]
        text_spans: List[List[int]] = enc["text_spans"]
        text_span_meta: List[Dict[str, Any]] = enc["text_span_meta"]
        n_music = len(music_ids)
        n_text_bytes = sum(max(0, len(sp) - 1) for sp in text_spans)
        if n_music > MAX_DUAL_HEAD_TOKENS:
            return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"overflow_music:{n_music}"}
        if n_text_bytes > MAX_DUAL_HEAD_TOKENS:
            return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"overflow_text:{n_text_bytes}"}

        l3_counts = {k: 0 for k in LAYER3_TAG_TO_COUNT_KEY.values()}
        rendered_tags_set: Set[str] = set()
        for sp_ids, meta in zip(text_spans, text_span_meta):
            decoded = bf.decode_text_span_utf8(sp_ids)
            if decoded != meta["text"]:
                return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": "utf8_roundtrip_mismatch"}
            ck = LAYER3_TAG_TO_COUNT_KEY.get(meta["tag"])
            if ck:
                l3_counts[ck] += 1
                rendered_tags_set.add(meta["tag"])

        fsa = bf.BekernFullGrammarState(strict=False)
        for pos, tid in enumerate(music_ids[1:-1]):
            try:
                fsa.step(tid)
            except Exception as exc:
                return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": f"fsa_err_pos{pos}:{str(exc)[:50]}"}

        # Exact _STROKE_FONT & <metronome> parity gate -> layer_mask 15 vs 14
        layer_mask, mask14_reason = _check_layer3_stroke_font_and_metronome(
            text_span_meta,
            stroke_font_keys,
            ligature_map,
            xml_has_metronome,
        )

        # Write verified per-system bekern-full label files
        for s_idx, txt in enumerate(sys_texts):
            lbl_name = f"{stem}_s{s_idx:02d}.txt"
            (labels_dir / lbl_name).write_text(txt + "\n", encoding="utf-8")
            bek_rel_paths.append(f"labels/{lbl_name}")

        # 65/35 photo/clean capture parity (VARIANCE.md)
        cap_rng = random.Random(int(job["seed"]) ^ 0x50484F54)
        is_photo = cap_rng.random() < photo_prob
        jpg_name = f"{stem}_photo.jpg" if is_photo else f"{stem}.jpg"
        jpg_path = pages_dir / jpg_name
        if is_photo:
            photo_out_dir = work_dir / "photo"
            photo_out_dir.mkdir(parents=True, exist_ok=True)
            p_seed = int(job["seed"]) ^ 0xA5A55A5A
            p_strength = round(cap_rng.uniform(0.25, 0.48), 3)
            p_cmd = [
                str(photo_bin),
                "--input", str(tmp_png),
                "--out-dir", str(photo_out_dir),
                "--seed", str(p_seed),
                "--profile-mix", "variance_v4",
                "--strength", f"{p_strength:.3f}",
                "--scale-min", "0.80",
                "--max-width", "2480",
                "--coarsen-ink",
                "--coarsen-aging",
                "--fast-banks",
                "--cpu",
                "--format", "jpeg",
                "--suffix", "_photo",
            ]
            p_proc = subprocess.run(p_cmd, capture_output=True, text=True, check=False)
            cand_jpg = photo_out_dir / "page_photo.jpg"
            if p_proc.returncode != 0 or not cand_jpg.exists():
                return {"ok": False, "stem": stem, "cluster": cluster, "subcluster": subcluster, "error": "photo_degrade_fail"}
            shutil.move(str(cand_jpg), str(jpg_path))
            with Image.open(jpg_path) as im_p:
                out_w, out_h = im_p.size
        else:
            with Image.open(tmp_png) as im:
                rgb = im.convert("RGB")
                out_w, out_h = rgb.size
                rgb.save(jpg_path, format="JPEG", quality=88, subsampling=0)

        sps = [float(st["sp"]) for s in nonblank for st in s["staves"]]
        sp_mean = sum(sps) / max(1, len(sps))
        mx = max(int(gt["page_w"]), int(gt["page_h"]))
        sp_1024 = sp_mean * 1024.0 / float(mx)

        source_sha256 = _sha256_file(score_p)
        ordered_l3_tags = [t for t in bf.TEXT_SPAN_OPEN_TOKENS if t in rendered_tags_set]

        # 14-field Canonical Row Schema (VARIANCE.md §6.2) via hw-score-sim v0.10.17
        canonical_row = to_canonical_row(
            gt,
            image_path=f"pages/{jpg_name}",
            bekerns=bek_rel_paths,
            layer_mask=layer_mask,
            domain="synth_hw",
            license_id="CC0-1.0",
            capture="photo" if is_photo else "clean",
        )
        canonical_row["source_id"] = str(job["slug"])
        canonical_row["generator"] = f"hw-score-sim@v4+{hw_sim_commit[:8]}"
        canonical_row["hw_meta"] = build_hw_meta(gt, style_dict=style_arg, photo_profile=("variance_v4" if is_photo else None))
        canonical_row["orientation"] = "landscape" if int(out_w) > int(out_h) else "portrait"
        if cluster == "modern_presets_20c21c":
            canonical_row["era"] = "20c_21c"
        elif canonical_row.get("era") in (None, "", "unknown"):
            canonical_row["era"] = "19c" if job["pool"] in ("openscore_lieder", "pdm_openscore", "nifc_polish") else "<=18c"
        canonical_row["xml_ref"] = {
            "sha256": source_sha256,
            "xml_entry": str(job["rel_path"]),
            "page": [1, 1],
            "measures": measure_ranges,
        }

        return {
            **canonical_row,
            "ok": True,
            "stem": stem,
            "cluster": cluster,
            "subcluster": subcluster,
            "pool": job["pool"],
            "slug": job["slug"],
            "image_rel": f"pages/{jpg_name}",
            "bekerns_rel": bek_rel_paths,
            "bekern_version": "full",
            "layer_mask": layer_mask,
            "layer_mask_reason": mask14_reason,
            "layer3_counts": l3_counts,
            "rendered_layer3_tags": ordered_l3_tags,
            "has_layer3_text": any(v > 0 for v in l3_counts.values()),
            "n_systems": len(nonblank),
            "n_staves": sum(len(s["staves"]) for s in nonblank),
            "n_parts": n_parts,
            "n_tokens": n_music,
            "n_text_bytes": n_text_bytes,
            "n_expressive_tokens": n_expr_tokens,
            "expressive_types": sorted(expr_types_found),
            "width": int(out_w),
            "height": int(out_h),
            "is_photo": bool(is_photo),
            "capture_mode": "photo" if is_photo else "clean",
            "sp_1024": round(sp_1024, 3),
            "omit_continuation_clefs_keys": bool(gt.get("omit_continuation_clefs_keys", False)),
            "modern_preset": modern_preset_name,
            "archival_layout": gt.get("archival_layout_profile"),
            "hairline_ink_mode": gt.get("hairline_ink_mode"),
            "scanner_border_mode": gt.get("scanner_border_mode"),
            "sepia_mode": gt.get("sepia_mode"),
            "domain": "synth_hw",
            "source": f"hwsim_v01017_t4_full_{subcluster}",
            "source_score": job["rel_path"],
            "source_sha256": source_sha256,
            "page_idx_1based": 1,
            "measure_ranges": measure_ranges,
            "hw_sim_commit": hw_sim_commit,
            "mscz_rs_commit": mscz_rs_commit,
            "photo_degrade_commit": photo_degrade_commit,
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
    shard_name = f"exp_d28e_hwsim_v5_cert_full_shard_{shard_idx:02d}.tar"
    shard_manifest_name = f"manifest_shard_{shard_idx:02d}.jsonl"
    tar_path = tar_dir / shard_name
    shard_manifest_path = tar_dir / shard_manifest_name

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
                commit_message=f"EXP-D28e: upload {shard_name} ({len(records)} native bekern --full HW pages)",
            )
            uploaded_to_hf = True
            _log(f"Uploaded {HF_OUT_PREFIX}/{shard_name} to HF")
            try:
                hf_api.upload_file(
                    path_or_fileobj=str(shard_manifest_path),
                    path_in_repo=f"{HF_OUT_PREFIX}/{shard_manifest_name}",
                    repo_id=HF_REPO_ID,
                    repo_type="dataset",
                    commit_message=f"EXP-D28e: upload {shard_manifest_name} ({len(records)} pages)",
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
    parser = argparse.ArgumentParser(description="EXP-D28e Kaggle CPU hw-score-sim@49dd5c0+ v0.10.17 T4 native bekern --full generator")
    parser.add_argument("--total-pages", type=int, default=1200)
    parser.add_argument("--shard-size", type=int, default=600)
    parser.add_argument("--start-shard-idx", type=int, default=0)
    parser.add_argument("--run-tag", type=str, default="")
    parser.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 2)))
    parser.add_argument("--max-minutes", type=float, default=650.0)
    parser.add_argument("--seed", type=int, default=484000)
    parser.add_argument("--smoke-test", type=int, default=0, help="Run N-page local smoke test")
    parser.add_argument("--local-repo", type=Path, default=None)
    parser.add_argument("--local-hwsim", type=Path, default=None)
    parser.add_argument("--local-mscz", type=Path, default=None)
    parser.add_argument("--local-doc-photo", type=Path, default=None)
    parser.add_argument("--photo-prob", type=float, default=0.65)
    parser.add_argument("--local-pool", type=Path, default=None)
    parser.add_argument("--work-root", type=Path, default=WORK_ROOT)
    parser.add_argument("--fallback-dir", type=Path, default=None)
    parser.add_argument("--no-upload", action="store_true")
    args = parser.parse_args()

    fallback_dir = args.fallback_dir
    if fallback_dir is None:
        if Path("/kaggle/working").exists():
            fallback_dir = Path("/kaggle/working/exp_d22_fallback")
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

    repo_root, hwsim_root, aser_bin, photo_bin, hw_sim_commit, mscz_rs_commit, photo_degrade_commit = _setup_repos_and_rust(
        args.work_root,
        local_repo=args.local_repo,
        local_hwsim=args.local_hwsim,
        local_mscz=args.local_mscz,
        local_doc_photo=args.local_doc_photo,
    )

    _verify_bekern_full_pipeline(repo_root, aser_bin)
    _log(
        f"hw-score-sim HEAD: {hw_sim_commit[:12]} | mscz-rs HEAD: {mscz_rs_commit[:12]} "
        f"| doc-photo-degrade HEAD: {photo_degrade_commit[:12]} | photo_prob={args.photo_prob:.2f} "
        f"| aser={aser_bin} | photo={photo_bin}"
    )

    if args.local_pool is not None:
        pool_dir = args.local_pool.resolve()
    else:
        pool_dir = _download_and_unpack_pool(args.work_root, hf_token)

    total_target = args.smoke_test if args.smoke_test > 0 else args.total_pages
    target_per_subcluster = _compute_targets(total_target)
    enforce_parts_caps = total_target >= 50
    max_1staff = int(total_target * 0.08)
    max_3staff = int(total_target * 0.25)
    max_bach = int(total_target * 0.145)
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
    counts_capture_mode: Dict[str, int] = {"photo": 0, "clean": 0}
    counts_pool_ok: Dict[str, int] = {}
    counts_layer_mask: Dict[str, int] = {"15": 0, "14": 0}
    tot_layer3_counts: Dict[str, int] = {k: 0 for k in LAYER3_TAG_TO_COUNT_KEY.values()}
    pages_with_layer3 = 0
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
    tag_prefix = f"expd9_{run_tag}_" if run_tag else "expd9_"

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
            if enforce_parts_caps and j.get("pool") == "bach_chorales" and counts_pool_ok.get("bach_chorales", 0) >= max_bach:
                continue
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
            "initargs": (
                str(repo_root),
                str(hwsim_root),
                str(aser_bin),
                str(photo_bin),
                hw_sim_commit,
                mscz_rs_commit,
                photo_degrade_commit,
                float(args.photo_prob),
            ),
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
                            cap_hit = enforce_parts_caps and (
                                (np_val == 1 and counts_parts_ok.get(1, 0) >= max_1staff)
                                or (np_val == 3 and counts_parts_ok.get(3, 0) >= max_3staff)
                            )
                            if counts_sub_ok[sc] < target_per_subcluster[sc] and not cap_hit:
                                counts_sub_ok[sc] += 1
                                counts_cluster_ok[c] = counts_cluster_ok.get(c, 0) + 1
                                counts_parts_ok[np_val] = counts_parts_ok.get(np_val, 0) + 1
                                cm_key = str(res.get("capture_mode", "clean"))
                                counts_capture_mode[cm_key] = counts_capture_mode.get(cm_key, 0) + 1
                                pl_key = str(res.get("pool", ""))
                                counts_pool_ok[pl_key] = counts_pool_ok.get(pl_key, 0) + 1
                                lm_key = str(res.get("layer_mask", 15))
                                counts_layer_mask[lm_key] = counts_layer_mask.get(lm_key, 0) + 1
                                if res.get("has_layer3_text"):
                                    pages_with_layer3 += 1
                                for lk, lv in (res.get("layer3_counts") or {}).items():
                                    tot_layer3_counts[lk] = tot_layer3_counts.get(lk, 0) + int(lv)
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
                                f"clusters={counts_cluster_ok} cap={counts_capture_mode} lm={counts_layer_mask} "
                                f"l3_pages={pages_with_layer3} expr_pages={pages_with_expressive}/{tot_ok} "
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

    manifest_name = f"manifest_exp_d22_{run_tag}.jsonl" if run_tag else "manifest_exp_d28e.jsonl"
    summary_name = f"summary_exp_d22_{run_tag}.json" if run_tag else "summary_exp_d28e.json"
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
        "hw_sim_commit": hw_sim_commit,
        "mscz_rs_commit": mscz_rs_commit,
        "photo_degrade_commit": photo_degrade_commit,
        "photo_prob": float(args.photo_prob),
        "bekern_version": "full",
        "domain": "synth_hw",
        "status": "COMPLETED" if _all_done() else "PARTIAL_TIMEOUT",
        "completed_at": _utc_now(),
        "elapsed_sec": elapsed_sec,
        "total_pages": len(all_manifest_rows),
        "target_pages": total_target,
        "counts_by_cluster": counts_cluster_ok,
        "counts_by_subcluster": counts_sub_ok,
        "counts_by_staves_per_system": {str(k): v for k, v in sorted(counts_parts_ok.items())},
        "counts_by_capture_mode": counts_capture_mode,
        "counts_by_pool": counts_pool_ok,
        "counts_by_layer_mask": counts_layer_mask,
        "layer3_stats": {
            "pages_with_layer3": pages_with_layer3,
            "pct_pages_with_layer3": round(100.0 * pages_with_layer3 / max(1, len(all_manifest_rows)), 2),
            "total_layer3_counts": tot_layer3_counts,
        },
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
                f"EXP-D28e: upload {manifest_name} ({len(all_manifest_rows)} pages)",
            ),
            (
                summary_path,
                f"{HF_OUT_PREFIX}/{summary_name}",
                f"EXP-D28e: upload {summary_name} ({len(all_manifest_rows)} pages)",
            ),
            (
                summary_path,
                HF_RUN_LEDGER,
                f"EXP-D28e: update run ledger ({len(all_manifest_rows)} pages)",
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

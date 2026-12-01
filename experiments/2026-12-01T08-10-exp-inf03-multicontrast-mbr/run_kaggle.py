#!/usr/bin/env python3
"""EXP-INF-03 (Kaggle 2x T4 FP16): Confidence-Gated 5-View Multi-Contrast x Multi-Scale
Structural-MBR Reranking on `iter16b_s2` `step_008000_ema.pt`.

Evaluates all 14 real handwritten pieces in `suite31_hw` (clean + photo = 28 pages)
under 5 views:
  - v0_base_1536           : single-pass 1536px baseline (direct reference)
  - v1_upscale_1792        : 1792px upscaled view
  - v2_autocrop_1536       : archival_autocrop @ 1536px
  - v3_sepia_clahe20_1536  : sepia blue-channel + CLAHE(clip=2.0) @ 1536px
  - v4_autocrop_clahe15    : archival_autocrop + mild LAB CLAHE(clip=1.5) @ 1536px

CRITICAL Kaggle T4 invariants enforced:
  - FP16 autocast ONLY (`torch.float16`) on Turing T4 (`cc < 8.0`) — NEVER `--bf16`.
  - Canonical `eval_uni_suite31.load_uni_checkpoint(...)` with hard-assert `len(missing_keys) == 0`.
  - 2-page fail-fast sanity gate (`dec_ok > 0` and `max_note_f1 >= 0.05`).
  - All work staged under `/tmp/work` and `.tar` deleted after unpack (disk < 5 GB).
  - Uploads JSON report to HF `evals/exp_inf03_mbr_step008000.json` and
    `evals/2026-12-01T08-10-exp-inf03-multicontrast-mbr.json`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import glob
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

EXP_ID = "2026-12-01T08-10-exp-inf03-multicontrast-mbr"
HF_REPO_ID = "gregoreesmaa/sheet-music-converter-omr"
HF_CKPT_PATH = "checkpoints/iter16b_s2/milestones/step_008000_ema.pt"
HF_SUITE31_TAR = "datasets/suite31_hw_eval.tar"
HF_EVAL_PRIMARY = "evals/exp_inf03_mbr_step008000.json"
HF_EVAL_QUEUE = f"evals/{EXP_ID}.json"
HF_RUN_LEDGER = f"runs/{EXP_ID}.json"

REPO_GIT_URL = "https://github.com/gregoreesmaa/sheet-music-converter.git"
MSCZ_GIT_URL = "https://github.com/gregoreesmaa/mscz-rs.git"

WORK_ROOT = Path("/tmp/work")
CACHE_ROOT = WORK_ROOT / "cache"
MAX_LEN = 3584
MAX_MEM_TOKENS = 4608
CONF_GATE_LOGPROB = -0.10

VIEW_NAMES: Tuple[str, ...] = (
    "v0_base_1536",
    "v1_upscale_1792",
    "v2_autocrop_1536",
    "v3_sepia_clahe20_1536",
    "v4_autocrop_clahe15_1536",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    print(f"[{_utc_now()}] [EXP-INF-03] {msg}", flush=True)


def _run_cmd(cmd: Any, *, shell: bool = False, cwd: Optional[Path] = None, env: Optional[Dict[str, str]] = None) -> None:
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
        ("cv2", "opencv-python-headless"),
        ("PIL", "pillow"),
        ("numpy", "numpy"),
        ("scipy", "scipy"),
    ]:
        try:
            __import__(mod)
        except ImportError:
            needed.append(pkg)
    if needed:
        _run_cmd([sys.executable, "-m", "pip", "install", "-q", *needed])


def _setup_repos_and_rust() -> Tuple[Path, Path, Path]:
    """Clone sheet-music-converter + sibling mscz-rs and build assembly-serialize + eval-harness."""
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    repo_root = WORK_ROOT / "sheet-music-converter"
    mscz_root = WORK_ROOT / "mscz-rs"

    if not (repo_root / ".git").exists():
        _run_cmd(["git", "clone", "--depth", "1", "--branch", "master", "--single-branch", REPO_GIT_URL, str(repo_root)])
    else:
        _run_cmd(["git", "fetch", "--depth", "1", "origin", "master"], cwd=repo_root)
        _run_cmd(["git", "checkout", "-B", "master", "FETCH_HEAD"], cwd=repo_root)

    assert (repo_root / "tmp-train" / "mvd" / "decode_flags.py").exists(), (
        f"Expected tmp-train/mvd/decode_flags.py on master in {repo_root}"
    )

    if not (mscz_root / ".git").exists():
        _run_cmd(["git", "clone", "--depth", "1", MSCZ_GIT_URL, str(mscz_root)])
    else:
        _run_cmd(["git", "pull", "--ff-only"], cwd=mscz_root)

    cargo_bin_dir = Path.home() / ".cargo" / "bin"
    env = os.environ.copy()
    env["PATH"] = f"{cargo_bin_dir}:{env.get('PATH', '')}"

    aser_manifest = repo_root / "converter" / "assembly-serialize" / "Cargo.toml"
    eharness_manifest = repo_root / "converter" / "eval-harness" / "Cargo.toml"
    aser_bin = aser_manifest.parent / "target" / "release" / "assembly-serialize"
    eharness_bin = eharness_manifest.parent / "target" / "release" / "eval-harness"

    if not aser_bin.exists() or not eharness_bin.exists():
        if shutil.which("cargo", path=env["PATH"]) is None:
            _log("Installing minimal Rust toolchain via rustup...")
            _run_cmd(
                "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs "
                "| sh -s -- -y --default-toolchain stable --profile minimal",
                shell=True,
                env=env,
            )
        if not aser_bin.exists():
            _run_cmd(["cargo", "build", "--release", "--manifest-path", str(aser_manifest)], env=env)
        if not eharness_bin.exists():
            _run_cmd(["cargo", "build", "--release", "--manifest-path", str(eharness_manifest)], env=env)

    assert aser_bin.exists(), f"Missing binary: {aser_bin}"
    assert eharness_bin.exists(), f"Missing binary: {eharness_bin}"
    return repo_root, aser_bin, eharness_bin


def _apply_sepia_clahe(img_pil: Any, clip_limit: float = 2.0, blend: float = 0.65) -> Any:
    """Forced blue/green-channel + local CLAHE sepia ink enhancement (always applied for contrast diversity)."""
    import cv2
    import numpy as np
    from PIL import Image

    arr = np.asarray(img_pil.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    y0, y1 = int(h * 0.10), max(int(h * 0.90), int(h * 0.10) + 1)
    x0, x1 = int(w * 0.10), max(int(w * 0.90), int(w * 0.10) + 1)

    bg_f32 = np.clip(0.65 * arr[:, :, 2] + 0.35 * arr[:, :, 1], 0.0, 255.0)
    lo, hi = np.percentile(bg_f32[y0:y1, x0:x1], [1.0, 95.0])
    if (hi - lo) > 10.0:
        bg_norm = np.clip((bg_f32 - float(lo)) * (240.0 / float(hi - lo)) + 10.0, 0.0, 255.0)
    else:
        bg_norm = bg_f32
    bg_u8 = np.rint(bg_norm).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(16, 16))
    bg_clahe = clahe.apply(bg_u8).astype(np.float32)
    blended = np.clip((1.0 - blend) * bg_norm + blend * bg_clahe, 0.0, 255.0)
    out_u8 = np.rint(blended).astype(np.uint8)
    return Image.fromarray(np.stack([out_u8, out_u8, out_u8], axis=-1), mode="RGB")


def _apply_mild_lab_clahe(img_pil: Any, clip_limit: float = 1.5, blend: float = 0.55) -> Any:
    """Gentle LAB-luminance CLAHE preserving color cues while boosting faint ink strokes."""
    import cv2
    import numpy as np
    from PIL import Image

    arr = np.asarray(img_pil.convert("RGB"), dtype=np.uint8)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(16, 16))
    l_eq = clahe.apply(l_ch)
    l_blend = np.clip(
        (1.0 - blend) * l_ch.astype(np.float32) + blend * l_eq.astype(np.float32),
        0.0,
        255.0,
    ).astype(np.uint8)
    merged = cv2.merge((l_blend, a_ch, b_ch))
    rgb = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return Image.fromarray(rgb, mode="RGB")


def _build_5_views(raw_rgb: Any, preprocess_archival: Any) -> Dict[str, Tuple[Any, int]]:
    """Construct the 5 multi-contrast x multi-scale views -> {view_name: (pil_img, max_dim)}."""
    cropped_rgb, _ = preprocess_archival.archival_autocrop(raw_rgb)
    sepia20_rgb = _apply_sepia_clahe(raw_rgb, clip_limit=2.0, blend=0.65)
    autocrop_clahe15_rgb = _apply_mild_lab_clahe(cropped_rgb, clip_limit=1.5, blend=0.55)
    return {
        "v0_base_1536": (raw_rgb, 1536),
        "v1_upscale_1792": (raw_rgb, 1792),
        "v2_autocrop_1536": (cropped_rgb, 1536),
        "v3_sepia_clahe20_1536": (sepia20_rgb, 1536),
        "v4_autocrop_clahe15_1536": (autocrop_clahe15_rgb, 1536),
    }


def _compute_rest_bar_frac(hyp_page_toks: Sequence[str], n_bars: int) -> float:
    n_rest_bars = sum(1 for t in hyp_page_toks if t == "bar-rest")
    denom = max(1, int(n_bars), int(n_rest_bars))
    return float(n_rest_bars) / float(denom)


def _rank_candidates(
    candidates: List[Dict[str, Any]],
    ref_sys_pred: Optional[float],
    ev: Any,
) -> Dict[str, Dict[str, Any]]:
    """Compute MBR votes and all reranking selectors on the 5 decoded candidates."""
    mbr_votes = ev.compute_mbr_vote_scores(candidates)
    for i, c in enumerate(candidates):
        c["mbr_vote"] = round(float(mbr_votes[i]), 6)
        sys_p = ref_sys_pred if ref_sys_pred is not None else c.get("sys_count_pred")
        n_sys = float(c["n_sys"])
        rest_frac = float(c["rest_bar_frac"])
        trunc = 1.0 if bool(c["truncated"]) else 0.0
        trunc_or_loop = 1.0 if (bool(c["truncated"]) or bool(c["has_loop"])) else 0.0

        # Base ov-36b fsa_logprob_mbr score
        fsa_lp_mbr = (
            0.5 * float(c["fsa_beat_score"])
            + 1.5 * float(c["mean_logprob"])
            + 1.0 * float(mbr_votes[i])
        )
        # Pure fsa_logprob (without MBR)
        fsa_lp_only = float(c["fsa_beat_score"]) + 2.0 * float(c["mean_logprob"])

        # Prompt structural-honesty penalty:
        #   fsa_logprob - 0.15 * |n_sys - sys_count_pred| - 0.25 * rest_bar_frac - 0.50 * truncated
        sys_abs_err = abs(n_sys - float(sys_p)) if sys_p is not None else 0.0
        struct_mbr_score = (
            fsa_lp_mbr
            - 0.15 * sys_abs_err
            - 0.25 * rest_frac
            - 0.50 * trunc
        )
        struct_fsa_lp_score = (
            fsa_lp_only
            - 0.15 * sys_abs_err
            - 0.25 * rest_frac
            - 0.50 * trunc
        )

        # PLAN.md structural-honesty MBR variant:
        if sys_p is not None:
            sys_round = max(1, int(round(float(sys_p))))
            sys_rel_err = abs(n_sys - float(sys_round)) / float(sys_round)
        else:
            sys_rel_err = 0.0
        plan_struct_mbr_score = (
            fsa_lp_mbr
            - 0.60 * sys_rel_err
            - 0.80 * max(0.0, rest_frac - 0.30)
            - 0.50 * trunc_or_loop
        )

        c["score_fsa_logprob_mbr"] = round(float(fsa_lp_mbr), 6)
        c["score_struct_mbr"] = round(float(struct_mbr_score), 6)
        c["score_struct_fsa_lp"] = round(float(struct_fsa_lp_score), 6)
        c["score_plan_struct_mbr"] = round(float(plan_struct_mbr_score), 6)

    def _pick(score_key: str) -> Dict[str, Any]:
        best_i = max(
            range(len(candidates)),
            key=lambda i: (
                round(float(candidates[i][score_key]), 6),
                1 if bool(candidates[i]["bekern_decode_ok"]) else 0,
                0 if bool(candidates[i]["has_loop"]) else 1,
                float(candidates[i]["mean_logprob"]),
                -i,
            ),
        )
        w = candidates[best_i]
        return {
            "picked_view": w["view"],
            "note_f1": w["note_f1"],
            "note_ser": w["note_ser"],
            "tok_f1": w["tok_f1"],
            "tok_lcs": w["tok_lcs"],
            "decode_ok": w["decode_ok"],
            "n_sys": w["n_sys"],
            "rest_bar_frac": w["rest_bar_frac"],
            "score": w[score_key],
        }

    # Confidence gate check on v0_base_1536
    v0 = candidates[0]
    v0_sys_p = ref_sys_pred if ref_sys_pred is not None else v0.get("sys_count_pred")
    v0_sys_mismatch = (
        abs(int(v0["n_sys"]) - max(1, int(round(float(v0_sys_p))))) >= 1
        if v0_sys_p is not None
        else False
    )
    gate_triggered = bool(
        float(v0["mean_logprob"]) < CONF_GATE_LOGPROB
        or v0_sys_mismatch
        or bool(v0["has_loop"])
        or bool(v0["truncated"])
        or float(v0["rest_bar_frac"]) > 0.25
        or not bool(v0["bekern_decode_ok"])
    )

    selectors: Dict[str, Dict[str, Any]] = {
        "base_1536": {
            "picked_view": v0["view"],
            "note_f1": v0["note_f1"],
            "note_ser": v0["note_ser"],
            "tok_f1": v0["tok_f1"],
            "tok_lcs": v0["tok_lcs"],
            "decode_ok": v0["decode_ok"],
            "n_sys": v0["n_sys"],
            "rest_bar_frac": v0["rest_bar_frac"],
            "score": v0["score_struct_mbr"],
        },
        "struct_mbr": _pick("score_struct_mbr"),
        "plan_struct_mbr": _pick("score_plan_struct_mbr"),
        "struct_fsa_lp": _pick("score_struct_fsa_lp"),
        "fsa_logprob_mbr": _pick("score_fsa_logprob_mbr"),
        "mbr_only": _pick("mbr_vote"),
        "fsa_only": _pick("fsa_beat_score"),
        "oracle_5view": _pick("note_f1"),
    }
    selectors["struct_mbr_gated"] = (
        dict(selectors["struct_mbr"], gate_triggered=True)
        if gate_triggered
        else dict(selectors["base_1536"], gate_triggered=False)
    )
    return selectors


def _summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _mean(xs: Sequence[float]) -> float:
        return round(sum(xs) / max(1, len(xs)), 6) if xs else 0.0

    out: Dict[str, Any] = {"n_pages": len(rows)}
    if not rows:
        return out

    base_nf1s = [float(r["views"]["v0_base_1536"]["note_f1"]) for r in rows]
    base_mean = _mean(base_nf1s)
    out["base_1536_note_f1"] = base_mean

    per_view: Dict[str, Any] = {}
    for vn in VIEW_NAMES:
        vnf1s = [float(r["views"][vn]["note_f1"]) for r in rows]
        vtlcs = [float(r["views"][vn]["tok_lcs"]) for r in rows]
        vok = sum(1 for r in rows if r["views"][vn]["decode_ok"])
        per_view[vn] = {
            "note_f1": _mean(vnf1s),
            "delta_vs_base": round(_mean(vnf1s) - base_mean, 6),
            "tok_lcs": _mean(vtlcs),
            "decode_ok_rate": round(vok / len(rows), 4),
        }
    out["views"] = per_view

    sel_names = list(rows[0]["selectors"].keys())
    per_sel: Dict[str, Any] = {}
    for sn in sel_names:
        snf1s = [float(r["selectors"][sn]["note_f1"]) for r in rows]
        stlcs = [float(r["selectors"][sn]["tok_lcs"]) for r in rows]
        sok = sum(1 for r in rows if r["selectors"][sn]["decode_ok"])
        wins = sum(
            1
            for r in rows
            if float(r["selectors"][sn]["note_f1"]) > float(r["views"]["v0_base_1536"]["note_f1"]) + 1e-6
        )
        losses = sum(
            1
            for r in rows
            if float(r["selectors"][sn]["note_f1"]) < float(r["views"]["v0_base_1536"]["note_f1"]) - 1e-6
        )
        ties = len(rows) - wins - losses
        view_counts: Dict[str, int] = {}
        for r in rows:
            pv = r["selectors"][sn]["picked_view"]
            view_counts[pv] = view_counts.get(pv, 0) + 1
        entry: Dict[str, Any] = {
            "note_f1": _mean(snf1s),
            "delta_vs_base": round(_mean(snf1s) - base_mean, 6),
            "tok_lcs": _mean(stlcs),
            "decode_ok_rate": round(sok / len(rows), 4),
            "wins_vs_base": wins,
            "losses_vs_base": losses,
            "ties_vs_base": ties,
            "picked_view_counts": view_counts,
        }
        if sn == "struct_mbr_gated":
            trig = sum(1 for r in rows if r["selectors"][sn].get("gate_triggered", True))
            entry["gate_trigger_rate"] = round(trig / len(rows), 4)
        per_sel[sn] = entry
    out["selectors"] = per_sel
    return out


def _print_summary_table(summary: Dict[str, Any]) -> None:
    print("\n" + "=" * 96, flush=True)
    print("EXP-INF-03 SUMMARY — iter16b_s2 step_008000_ema.pt (14 HW pieces, clean+photo = 28 pages)", flush=True)
    print("=" * 96, flush=True)
    for split_name in ("hw_clean", "hw_photo", "hw_all28"):
        sp = summary.get(split_name, {})
        if not sp or not sp.get("n_pages"):
            continue
        print(f"\n--- {split_name} (n={sp['n_pages']}, base_1536={sp['base_1536_note_f1']:.4f}) ---", flush=True)
        print(f"  {'Method / View':28s} | {'Note F1':>8s} | {'Delta':>8s} | {'TokLCS':>8s} | {'DecOK':>6s} | W/L/T", flush=True)
        print("  " + "-" * 78, flush=True)
        for vn, vd in sp["views"].items():
            print(
                f"  [view] {vn:21s} | {vd['note_f1']:8.4f} | {vd['delta_vs_base']:+8.4f} | "
                f"{vd['tok_lcs']:8.4f} | {vd['decode_ok_rate']:6.3f} | -",
                flush=True,
            )
        for sn, sd in sp["selectors"].items():
            wlt = f"{sd['wins_vs_base']}/{sd['losses_vs_base']}/{sd['ties_vs_base']}"
            extra = (
                f" (gate={sd['gate_trigger_rate']:.2f})"
                if "gate_trigger_rate" in sd
                else ""
            )
            print(
                f"  [sel]  {sn:21s} | {sd['note_f1']:8.4f} | {sd['delta_vs_base']:+8.4f} | "
                f"{sd['tok_lcs']:8.4f} | {sd['decode_ok_rate']:6.3f} | {wlt}{extra}",
                flush=True,
            )
    print("=" * 96 + "\n", flush=True)


def _upload_json(api: Any, data: Dict[str, Any], path_in_repo: str, local_tmp: Path) -> None:
    local_tmp.parent.mkdir(parents=True, exist_ok=True)
    local_tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(local_tmp),
        path_in_repo=path_in_repo,
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        commit_message=f"EXP-INF-03: upload {path_in_repo}",
    )
    _log(f"Uploaded -> hf://{HF_REPO_ID}/{path_in_repo}")


def main() -> None:
    t_start = time.time()
    started_iso = _utc_now()
    hf_token = _read_hf_token()
    _ensure_python_deps()
    repo_root, aser_bin, eharness_bin = _setup_repos_and_rust()

    mvd_dir = repo_root / "tmp-train" / "mvd"
    if str(mvd_dir) not in sys.path:
        sys.path.insert(0, str(mvd_dir))

    import torch
    from PIL import Image
    from huggingface_hub import HfApi, hf_hub_download

    import decode_flags as _dflags  # type: ignore
    import eval_sys_gate as esg  # type: ignore
    import eval_uni_suite31 as ev  # type: ignore
    import preprocess_archival  # type: ignore
    import uni_omr  # type: ignore

    esg.ASER = aser_bin
    esg.EHARNESS = eharness_bin

    assert torch.cuda.is_available(), "CUDA GPU required on Kaggle!"
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_flash_sdp(True)

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    # CRITICAL Turing T4 rule: NEVER use bfloat16 on cc < 8.0!
    amp_dtype = torch.float16
    if cc[0] >= 8:
        amp_dtype = torch.float16  # Keep explicit FP16 parity as requested
    _log(
        f"Hardware: {gpu_name} (count={torch.cuda.device_count()}, cc={cc[0]}.{cc[1]}), "
        f"torch={torch.__version__}, amp_dtype={amp_dtype}"
    )

    api = HfApi(token=hf_token)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)

    # 1. Download & unpack suite31_hw_eval.tar (and delete tar immediately for disk hygiene)
    suite31_dir = CACHE_ROOT / "suite31_hw_eval"
    manifests = sorted(suite31_dir.rglob("suite31_hw_manifest.json")) if suite31_dir.exists() else []
    if not manifests:
        _log(f"Downloading {HF_SUITE31_TAR} from HF...")
        tar_local = Path(
            hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=HF_SUITE31_TAR,
                repo_type="dataset",
                token=hf_token,
                local_dir=str(CACHE_ROOT),
            )
        )
        suite31_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_local, "r:*") as tf:
            tf.extractall(path=suite31_dir)
        try:
            tar_local.unlink()
        except OSError:
            pass
        manifests = sorted(suite31_dir.rglob("suite31_hw_manifest.json"))
    assert manifests, f"suite31_hw_manifest.json not found under {suite31_dir}"
    manifest_path = manifests[0]
    _log(f"Resolved manifest: {manifest_path}")

    # 2. Download iter16b_s2 step_008000_ema.pt checkpoint
    _log(f"Downloading {HF_CKPT_PATH} from HF...")
    ckpt_path = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=HF_CKPT_PATH,
            repo_type="dataset",
            token=hf_token,
            local_dir=str(CACHE_ROOT),
        )
    )
    _log(f"Checkpoint ready: {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)")

    # 3. Canonical model load with hard-assert missing_keys == 0
    model, cfg, ckpt_meta = ev.load_uni_checkpoint(str(ckpt_path), device=device)
    missing_keys = ckpt_meta.get("missing_keys") or []
    assert len(missing_keys) == 0, f"FATAL: missing_keys={len(missing_keys)} on checkpoint load!"
    _log(
        f"Loaded model: arch={ckpt_meta['arch']} step={ckpt_meta['step']} "
        f"vocab={cfg.vocab_size} missing_keys=0 unexpected={len(ckpt_meta.get('unexpected_keys') or [])}"
    )

    pad_id, _, eos_id, _, _, _ = ev._vocab_spec(int(cfg.vocab_size))
    decode_guard_cfg = _dflags.DecodeGuardConfig(
        all_rest_gate=True,
        max_consec_rest_bars=4,
        max_sys_overrun=1,
        max_staves_per_measure=8,
    )

    _, all_pieces = ev.resolve_manifest_pieces(str(manifest_path))
    hw_pieces = [p for p in all_pieces if p["handwritten"]]
    _log(f"Selected {len(hw_pieces)} HW pieces ({len(hw_pieces) * 2} pages) x {len(VIEW_NAMES)} views = {len(hw_pieces) * 2 * len(VIEW_NAMES)} decodes")
    assert len(hw_pieces) == 14, f"Expected 14 HW pieces, got {len(hw_pieces)}"

    workdir = Path(tempfile.mkdtemp(prefix="exp_inf03_", dir=str(WORK_ROOT)))
    page_rows: List[Dict[str, Any]] = []

    with ev.override_max_mem_tokens(model, MAX_MEM_TOKENS):
        for p_idx, piece in enumerate(hw_pieces, start=1):
            slug = piece["slug"]
            ref_page_toks, page_ref_notes = esg.suite31_page_refs(
                piece["gt"], f"inf03-{slug}", workdir
            )

            for domain in ("clean", "photo"):
                img_path: Path = piece[domain]
                with Image.open(img_path) as raw_im:
                    raw_rgb = raw_im.convert("RGB")
                views_map = _build_5_views(raw_rgb, preprocess_archival)

                view_candidates: List[Dict[str, Any]] = []
                v0_sys_count_pred: Optional[float] = None
                page_t0 = time.perf_counter()

                for vname in VIEW_NAMES:
                    v_pil_src, v_max_dim = views_map[vname]
                    pil_im = uni_omr._resize_fullpage_pil(v_pil_src, v_max_dim)
                    img_t = uni_omr._pil_to_chw_tensor(pil_im).unsqueeze(0).to(device)

                    vt0 = time.perf_counter()
                    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=amp_dtype):
                        seq, router_info = ev.generate_constrained(
                            model,
                            img_t,
                            max_len=MAX_LEN,
                            strict=False,
                            return_info=True,
                            decode_guard_cfg=decode_guard_cfg,
                        )
                        mean_lp = ev.compute_sequence_mean_logprob(
                            model, img_t, seq, pad_id=pad_id
                        )
                    torch.cuda.synchronize()
                    v_elapsed = max(1e-6, time.perf_counter() - vt0)

                    sys_pred: Optional[float] = None
                    if isinstance(router_info, dict) and router_info.get("sys_count_pred") is not None:
                        sys_pred = float(router_info["sys_count_pred"])
                    if vname == "v0_base_1536":
                        v0_sys_count_pred = sys_pred

                    seq_ids = seq[0].detach().cpu().tolist()
                    hit_eos = eos_id in seq_ids[1:]
                    pred_raw = ev.decode_uni_compat(
                        seq_ids, vocab_size=int(cfg.vocab_size), skip_special=True
                    )
                    if not hit_eos:
                        pred_raw = ev.trim_truncated_tokens(pred_raw)
                    pred_raw, _ = _dflags.filter_all_rest_systems(pred_raw)
                    hyp_page_toks, n_sys = ev.stitch_uni_tokens(pred_raw)

                    hyp_txt = workdir / f"{slug}-{domain}-{vname}-hyp.txt"
                    hyp_txt.write_text(" ".join(hyp_page_toks) + "\n", encoding="utf-8")
                    hyp_notes = workdir / f"{slug}-{domain}-{vname}-notes.json"
                    p_dec = esg.run_cli([
                        esg.ASER, "bekern-decode", "--input", str(hyp_txt), "--out", str(hyp_notes),
                    ])
                    bekern_ok = (p_dec.returncode == 0) and hyp_notes.exists()

                    fsa = ev.compute_fsa_beat_metrics(
                        hyp_page_toks, hit_eos=hit_eos, bekern_decode_ok=bekern_ok
                    )
                    flags = _dflags.decode_flags(
                        hit_eos=hit_eos, hyp_toks=hyp_page_toks, ref_toks=ref_page_toks
                    )
                    rest_bar_frac = _compute_rest_bar_frac(hyp_page_toks, int(fsa["n_bars"]))

                    _, _, tok_f1 = uni_omr.compute_token_f1(ref_page_toks, hyp_page_toks)
                    tok_lcs = ev.compute_token_lcs_f1(ref_page_toks, hyp_page_toks)

                    if not bekern_ok:
                        note_f1, note_ser, decode_ok = 0.0, 1.0, False
                    else:
                        sc = esg.score_notes_pair(
                            page_ref_notes,
                            hyp_notes,
                            workdir,
                            f"inf03-{slug}-{domain}-{vname}",
                            esg.EHARNESS,
                            esg.ASER,
                        )
                        note_f1 = float(sc.get("f1", 0.0))
                        note_ser = float(sc.get("ser", 1.0))
                        decode_ok = not bool(sc.get("zeroed"))
                    if flags["truncated"]:
                        decode_ok = False

                    view_candidates.append({
                        "view": vname,
                        "max_dim": v_max_dim,
                        "hyp_page_toks": hyp_page_toks,
                        "n_pred_toks": len(hyp_page_toks),
                        "n_sys": int(n_sys),
                        "sys_count_pred": round(sys_pred, 4) if sys_pred is not None else None,
                        "hit_eos": bool(hit_eos),
                        "truncated": bool(flags["truncated"]),
                        "has_loop": bool(fsa["has_loop"]),
                        "bekern_decode_ok": bool(bekern_ok),
                        "decode_ok": bool(decode_ok),
                        "rest_bar_frac": round(rest_bar_frac, 6),
                        "mean_logprob": round(float(mean_lp), 6),
                        "fsa_beat_score": float(fsa["fsa_beat_score"]),
                        "beat_conservation_rate": float(fsa["beat_conservation_rate"]),
                        "n_bars": int(fsa["n_bars"]),
                        "tok_f1": round(float(tok_f1), 6),
                        "tok_lcs": round(float(tok_lcs), 6),
                        "note_f1": round(float(note_f1), 6),
                        "note_ser": round(float(note_ser), 6),
                        "elapsed_secs": round(v_elapsed, 3),
                    })

                selectors = _rank_candidates(view_candidates, v0_sys_count_pred, ev)
                page_elapsed = round(time.perf_counter() - page_t0, 2)

                # Strip raw token lists before storing in JSON report to keep JSON compact
                views_compact: Dict[str, Any] = {}
                for c in view_candidates:
                    ccopy = {k: v for k, v in c.items() if k != "hyp_page_toks"}
                    views_compact[c["view"]] = ccopy

                row = {
                    "piece": slug,
                    "stratum": piece["stratum"],
                    "domain": domain,
                    "ref_tokens": len(ref_page_toks),
                    "v0_sys_count_pred": round(v0_sys_count_pred, 4) if v0_sys_count_pred is not None else None,
                    "page_elapsed_secs": page_elapsed,
                    "views": views_compact,
                    "selectors": selectors,
                }
                page_rows.append(row)

                b_f1 = selectors["base_1536"]["note_f1"]
                s_f1 = selectors["struct_mbr"]["note_f1"]
                s_v = selectors["struct_mbr"]["picked_view"]
                p_f1 = selectors["plan_struct_mbr"]["note_f1"]
                o_f1 = selectors["oracle_5view"]["note_f1"]
                o_v = selectors["oracle_5view"]["picked_view"]
                _log(
                    f"[{p_idx:02d}/{len(hw_pieces):02d} {domain:5s}] {slug:30s} | "
                    f"base={b_f1:.3f} struct_mbr={s_f1:.3f}({s_v}) plan={p_f1:.3f} "
                    f"oracle={o_f1:.3f}({o_v}) | {page_elapsed:.1f}s"
                )

                # 2-Page Fail-Fast Sanity Gate
                if len(page_rows) == 2:
                    any_dec_ok = any(
                        r["views"][vn]["bekern_decode_ok"]
                        for r in page_rows
                        for vn in VIEW_NAMES
                    )
                    max_nf1 = max(
                        r["views"][vn]["note_f1"]
                        for r in page_rows
                        for vn in VIEW_NAMES
                    )
                    _log(f"2-page sanity gate: any_dec_ok={any_dec_ok}, max_note_f1={max_nf1:.4f}")
                    assert any_dec_ok and max_nf1 >= 0.05, (
                        f"FAIL-FAST SANITY GATE TRIPPED after 2 pages: "
                        f"any_dec_ok={any_dec_ok}, max_note_f1={max_nf1:.4f}"
                    )

                torch.cuda.empty_cache()

            # Mid-run checkpoint upload after piece 7 (14/28 pages)
            if p_idx == 7:
                partial_summary = {
                    "hw_clean": _summarize_rows([r for r in page_rows if r["domain"] == "clean"]),
                    "hw_photo": _summarize_rows([r for r in page_rows if r["domain"] == "photo"]),
                    "hw_all28": _summarize_rows(page_rows),
                }
                partial_report = {
                    "exp_id": EXP_ID,
                    "status": "RUNNING",
                    "completed_pages": len(page_rows),
                    "total_pages": len(hw_pieces) * 2,
                    "ckpt": HF_CKPT_PATH,
                    "summary": partial_summary,
                    "pages": page_rows,
                }
                try:
                    _upload_json(
                        api,
                        partial_report,
                        HF_EVAL_PRIMARY,
                        WORK_ROOT / "partial_eval.json",
                    )
                except Exception as exc:
                    _log(f"WARN: partial upload failed ({exc}), continuing...")

    hw_clean_rows = [r for r in page_rows if r["domain"] == "clean"]
    hw_photo_rows = [r for r in page_rows if r["domain"] == "photo"]
    summary = {
        "hw_clean": _summarize_rows(hw_clean_rows),
        "hw_photo": _summarize_rows(hw_photo_rows),
        "hw_all28": _summarize_rows(page_rows),
    }
    _print_summary_table(summary)

    elapsed_sec = round(time.time() - t_start, 2)
    report = {
        "exp_id": EXP_ID,
        "status": "COMPLETED",
        "started_at": started_iso,
        "completed_at": _utc_now(),
        "elapsed_sec": elapsed_sec,
        "platform": f"kaggle-{gpu_name}",
        "gpu_count": int(torch.cuda.device_count()),
        "cc": f"{cc[0]}.{cc[1]}",
        "amp_dtype": str(amp_dtype),
        "ckpt": HF_CKPT_PATH,
        "ckpt_meta": {
            "arch": ckpt_meta.get("arch"),
            "step": ckpt_meta.get("step"),
            "missing_keys": 0,
        },
        "eval_config": {
            "views": list(VIEW_NAMES),
            "max_len": MAX_LEN,
            "max_mem_tokens": MAX_MEM_TOKENS,
            "use_grammar": True,
            "conf_gate_logprob": CONF_GATE_LOGPROB,
            "decode_guards": {
                "all_rest_gate": True,
                "max_consec_rest_bars": 4,
                "max_sys_overrun": 1,
                "max_staves_per_measure": 8,
            },
        },
        "summary": summary,
        "pages": page_rows,
    }

    out_local = WORK_ROOT / "exp_inf03_mbr_step008000.json"
    _upload_json(api, report, HF_EVAL_PRIMARY, out_local)
    _upload_json(api, report, HF_EVAL_QUEUE, out_local)

    # Also save a copy in /kaggle/working for Kaggle output logs (tiny JSON, < 200 KB)
    kaggle_out = Path("/kaggle/working/exp_inf03_mbr_step008000.json")
    if kaggle_out.parent.exists():
        kaggle_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    run_ledger = {
        "exp_id": EXP_ID,
        "status": "COMPLETED",
        "started_at": started_iso,
        "completed_at": _utc_now(),
        "elapsed_sec": elapsed_sec,
        "platform": f"kaggle-{gpu_name}",
        "ckpt": HF_CKPT_PATH,
        "hf_eval_primary": HF_EVAL_PRIMARY,
        "hf_eval_queue": HF_EVAL_QUEUE,
        "hw_clean_base": summary["hw_clean"]["base_1536_note_f1"],
        "hw_clean_struct_mbr": summary["hw_clean"]["selectors"]["struct_mbr"]["note_f1"],
        "hw_photo_base": summary["hw_photo"]["base_1536_note_f1"],
        "hw_photo_struct_mbr": summary["hw_photo"]["selectors"]["struct_mbr"]["note_f1"],
        "hw_all28_base": summary["hw_all28"]["base_1536_note_f1"],
        "hw_all28_struct_mbr": summary["hw_all28"]["selectors"]["struct_mbr"]["note_f1"],
        "hw_all28_oracle": summary["hw_all28"]["selectors"]["oracle_5view"]["note_f1"],
    }
    _upload_json(api, run_ledger, HF_RUN_LEDGER, WORK_ROOT / "run_ledger.json")
    _log(f"DONE in {elapsed_sec:.1f}s!")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)

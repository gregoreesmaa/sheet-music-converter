"""Gate 0b Frozen Representation Probe Evaluator for EXP-SSL-02 (Phase-0 Kill Gate).

Evaluates a frozen SSL-pretrained encoder on 3 independent diagnostic probes
BEFORE spending any GPU compute on downstream SFT transfer (Gate 0c):

  1. **Layout Geometry Linear Probe**:
     Ridge linear probe (K-fold CV, zero train/val leakage) predicting
     ``system_count`` / ``staff_count`` from frozen mean-pooled page embeddings.
     PASS: ``R² >= 0.75`` OR ``MAE <= 0.8``.
  2. **Content vs Archive-Style Disentanglement**:
     Measures ``cos(same-work, diff-page) - cos(same-archive, diff-work)``.
     Detects whether the encoder learned musical structure vs library parchment shortcuts.
     PASS: ``margin >= +0.15``.
  3. **Photo / Bleed-Through Invariance**:
     Measures ``cos(clean, photo)`` vs off-diagonal ``cos(random)`` on paired
     clean + degraded/bleed-through pages.
     PASS: ``cos(clean, photo) >= 0.85`` AND ``cos(random) <= 0.35``.

CPU-only by default (zero GPU CU cost). Supports both direct ``UniOMRv2Net``
checkpoint extraction and offline ``.npz`` embedding evaluation for fast unit testing.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Thresholds locked by Shift2-Scrutinizer
PROBE1_MIN_R2 = 0.75
PROBE1_MAX_MAE = 0.80
PROBE2_MIN_MARGIN = 0.15
PROBE3_MIN_CLEAN_PHOTO_COS = 0.85
PROBE3_MAX_RANDOM_COS = 0.35


@dataclass
class LayoutProbeResult:
    passed: bool
    r2: float
    mae: float
    best_alpha: float
    n_samples: int
    n_folds: int
    min_r2_threshold: float = PROBE1_MIN_R2
    max_mae_threshold: float = PROBE1_MAX_MAE


@dataclass
class DisentanglementProbeResult:
    passed: bool
    cos_same_work_diff_page: float
    cos_same_archive_diff_work: float
    margin: float
    n_same_work_pairs: int
    n_same_archive_diff_work_pairs: int
    min_margin_threshold: float = PROBE2_MIN_MARGIN


@dataclass
class PhotoInvarianceProbeResult:
    passed: bool
    cos_clean_photo: float
    cos_random: float
    n_pairs: int
    min_clean_photo_threshold: float = PROBE3_MIN_CLEAN_PHOTO_COS
    max_random_threshold: float = PROBE3_MAX_RANDOM_COS


def _l2_normalize_rows(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty array, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, eps)


# ---------------------------------------------------------------------------
# Probe 1: Layout Geometry Linear Probe (K-Fold Ridge Regression)
# ---------------------------------------------------------------------------

def _fit_ridge_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Closed-form Ridge regression with unpenalized intercept via feature centering."""
    x_mean = x_train.mean(axis=0, keepdims=True)
    y_mean = float(y_train.mean())
    xc = x_train - x_mean
    yc = y_train - y_mean
    n, d = xc.shape
    if n >= d:
        # Primal solve: (X^T X + alpha I) w = X^T y
        a = xc.T @ xc + float(alpha) * np.eye(d, dtype=np.float64)
        w = np.linalg.solve(a, xc.T @ yc)
    else:
        # Dual solve (fast when D >> N): w = X^T (X X^T + alpha I)^{-1} y
        k = xc @ xc.T + float(alpha) * np.eye(n, dtype=np.float64)
        dual = np.linalg.solve(k, yc)
        w = xc.T @ dual
    return (x_val - x_mean) @ w + y_mean


def eval_layout_geometry_probe(
    embeddings: np.ndarray,
    targets: np.ndarray,
    n_folds: int = 5,
    alphas: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0),
    seed: int = 42,
    min_r2: float = PROBE1_MIN_R2,
    max_mae: float = PROBE1_MAX_MAE,
) -> LayoutProbeResult:
    """Evaluate frozen linear probe for ``system_count`` / ``staff_count``."""
    x = np.asarray(embeddings, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64).reshape(-1)
    if x.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(f"Shape mismatch: embeddings={x.shape}, targets={y.shape}")
    n = x.shape[0]
    if n < 4:
        raise ValueError(f"Layout probe requires at least 4 samples, got {n}")

    k = max(2, min(int(n_folds), n))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)

    best_alpha = float(alphas[0])
    best_r2 = -float("inf")
    best_mae = float("inf")

    y_var = float(np.sum((y - y.mean()) ** 2))

    for alpha in alphas:
        preds = np.empty(n, dtype=np.float64)
        for fold_idx in range(k):
            val_idx = folds[fold_idx]
            train_idx = np.concatenate([folds[j] for j in range(k) if j != fold_idx])
            preds[val_idx] = _fit_ridge_predict(x[train_idx], y[train_idx], x[val_idx], alpha=float(alpha))
        ss_res = float(np.sum((y - preds) ** 2))
        r2 = 1.0 - (ss_res / y_var) if y_var > 1e-12 else (1.0 if ss_res < 1e-12 else 0.0)
        mae = float(np.mean(np.abs(y - preds)))
        if (r2 > best_r2) or (abs(r2 - best_r2) < 1e-9 and mae < best_mae):
            best_r2 = r2
            best_mae = mae
            best_alpha = float(alpha)

    passed = bool((best_r2 >= float(min_r2)) or (best_mae <= float(max_mae)))
    return LayoutProbeResult(
        passed=passed,
        r2=round(best_r2, 4),
        mae=round(best_mae, 4),
        best_alpha=best_alpha,
        n_samples=n,
        n_folds=k,
        min_r2_threshold=float(min_r2),
        max_mae_threshold=float(max_mae),
    )


# ---------------------------------------------------------------------------
# Probe 2: Content vs Archive-Style Disentanglement
# ---------------------------------------------------------------------------

def eval_disentanglement_probe(
    embeddings: np.ndarray,
    work_ids: Sequence[Any],
    archive_ids: Sequence[Any],
    min_margin: float = PROBE2_MIN_MARGIN,
) -> DisentanglementProbeResult:
    """Evaluate ``cos(same-work, diff-page) - cos(same-archive, diff-work) >= +0.15``."""
    e_norm = _l2_normalize_rows(embeddings)
    n = e_norm.shape[0]
    if len(work_ids) != n or len(archive_ids) != n:
        raise ValueError(
            f"Length mismatch: embeddings={n}, work_ids={len(work_ids)}, archive_ids={len(archive_ids)}"
        )

    sim = e_norm @ e_norm.T  # (N, N)
    w_arr = np.asarray([str(w) for w in work_ids])
    a_arr = np.asarray([str(a) for a in archive_ids])

    iu, ju = np.triu_indices(n, k=1)
    same_work = w_arr[iu] == w_arr[ju]
    same_arch_diff_work = (a_arr[iu] == a_arr[ju]) & (~same_work)

    n_sw = int(np.sum(same_work))
    n_sadw = int(np.sum(same_arch_diff_work))
    if n_sw == 0 or n_sadw == 0:
        raise ValueError(
            f"Disentanglement probe requires >=1 same-work pair and >=1 same-archive-diff-work pair "
            f"(got same_work={n_sw}, same_archive_diff_work={n_sadw})"
        )

    cos_sw = float(np.mean(sim[iu[same_work], ju[same_work]]))
    cos_sadw = float(np.mean(sim[iu[same_arch_diff_work], ju[same_arch_diff_work]]))
    margin = cos_sw - cos_sadw
    passed = bool(margin >= float(min_margin))

    return DisentanglementProbeResult(
        passed=passed,
        cos_same_work_diff_page=round(cos_sw, 4),
        cos_same_archive_diff_work=round(cos_sadw, 4),
        margin=round(margin, 4),
        n_same_work_pairs=n_sw,
        n_same_archive_diff_work_pairs=n_sadw,
        min_margin_threshold=float(min_margin),
    )


# ---------------------------------------------------------------------------
# Probe 3: Photo / Bleed-Through Invariance
# ---------------------------------------------------------------------------

def eval_photo_invariance_probe(
    clean_embeddings: np.ndarray,
    photo_embeddings: np.ndarray,
    min_clean_photo_cos: float = PROBE3_MIN_CLEAN_PHOTO_COS,
    max_random_cos: float = PROBE3_MAX_RANDOM_COS,
) -> PhotoInvarianceProbeResult:
    """Evaluate ``cos(clean, photo) >= 0.85`` while off-diagonal ``cos(random) <= 0.35``."""
    e_c = _l2_normalize_rows(clean_embeddings)
    e_p = _l2_normalize_rows(photo_embeddings)
    if e_c.shape != e_p.shape:
        raise ValueError(f"Shape mismatch: clean={e_c.shape}, photo={e_p.shape}")
    m = e_c.shape[0]
    if m < 2:
        raise ValueError(f"Photo invariance probe requires at least 2 paired pages, got {m}")

    sim = e_c @ e_p.T  # (M, M)
    diag = np.diag(sim)
    cos_clean_photo = float(np.mean(diag))
    off_mask = ~np.eye(m, dtype=bool)
    cos_random = float(np.mean(sim[off_mask]))

    passed = bool(
        (cos_clean_photo >= float(min_clean_photo_cos))
        and (cos_random <= float(max_random_cos))
    )
    return PhotoInvarianceProbeResult(
        passed=passed,
        cos_clean_photo=round(cos_clean_photo, 4),
        cos_random=round(cos_random, 4),
        n_pairs=m,
        min_clean_photo_threshold=float(min_clean_photo_cos),
        max_random_threshold=float(max_random_cos),
    )


# ---------------------------------------------------------------------------
# Gate 0b Aggregator
# ---------------------------------------------------------------------------

def evaluate_gate_0b(
    layout_embeddings: np.ndarray,
    layout_targets: np.ndarray,
    disentangle_embeddings: np.ndarray,
    work_ids: Sequence[Any],
    archive_ids: Sequence[Any],
    clean_embeddings: np.ndarray,
    photo_embeddings: np.ndarray,
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run all 3 Gate 0b probes and return structured pass/fail report."""
    p1 = eval_layout_geometry_probe(layout_embeddings, layout_targets, n_folds=n_folds, seed=seed)
    p2 = eval_disentanglement_probe(disentangle_embeddings, work_ids, archive_ids)
    p3 = eval_photo_invariance_probe(clean_embeddings, photo_embeddings)
    gate_pass = bool(p1.passed and p2.passed and p3.passed)
    return {
        "gate_0b_pass": gate_pass,
        "verdict": "PASS_TO_GATE_0C" if gate_pass else "FAIL_HOLD_OR_KILL",
        "probe1_layout_geometry": asdict(p1),
        "probe2_content_vs_archive_disentanglement": asdict(p2),
        "probe3_photo_bleedthrough_invariance": asdict(p3),
    }


# ---------------------------------------------------------------------------
# Optional UniOMRv2 Frozen Encoder Embedding Extractor (CPU-safe)
# ---------------------------------------------------------------------------

def extract_uniomr_v2_page_embeddings(
    ckpt_path: str | Path,
    image_paths: Sequence[str | Path],
    max_dim: int = 1024,
    device: str = "cpu",
) -> np.ndarray:
    """Extract L2-unnormalized mean-pooled frozen ``mem_final`` embeddings from a UniOMRv2 checkpoint."""
    import torch

    this_dir = Path(__file__).resolve().parent
    if str(this_dir) not in sys.path:
        sys.path.insert(0, str(this_dir))
    import pretrain_ijepa_rism_v2 as _ssl

    dev = torch.device(device)
    model, _cfg, _vocab, _rep = _ssl.load_supervised_warmstart(ckpt_path, grad_checkpoint=False)
    model = model.to(dev).eval()
    teacher = _ssl.EMAEncoderTeacherV2(model).to(dev).eval()

    embs: List[np.ndarray] = []
    with torch.no_grad():
        for p in image_paths:
            t = _ssl.load_image_resized(Path(p), target_dim=int(max_dim)).unsqueeze(0).to(dev)
            levels, _coords, info = teacher.encode(t)
            k_kept = int(info["kept_idx"].shape[1])
            tok = levels[2][0, :k_kept, :].float()  # (k_kept, D)
            embs.append(tok.mean(dim=0).cpu().numpy())
    return np.stack(embs, axis=0)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Gate 0b Frozen Representation Probe Evaluator (Layout, Disentanglement, Photo Invariance)."
    )
    p.add_argument(
        "--embeddings-npz",
        type=str,
        required=True,
        help=(
            "Path to .npz containing arrays: layout_embeddings, layout_targets, "
            "disentangle_embeddings, work_ids, archive_ids, clean_embeddings, photo_embeddings"
        ),
    )
    p.add_argument("--n-folds", type=int, default=5, help="K-fold CV for layout linear probe (default: 5)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=str, default=None, help="Optional output JSON report path")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    data = np.load(args.embeddings_npz, allow_pickle=True)
    report = evaluate_gate_0b(
        layout_embeddings=data["layout_embeddings"],
        layout_targets=data["layout_targets"],
        disentangle_embeddings=data["disentangle_embeddings"],
        work_ids=list(data["work_ids"]),
        archive_ids=list(data["archive_ids"]),
        clean_embeddings=data["clean_embeddings"],
        photo_embeddings=data["photo_embeddings"],
        n_folds=args.n_folds,
        seed=args.seed,
    )
    text = json.dumps(report, indent=2)
    print(text, flush=True)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
    return 0 if report["gate_0b_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

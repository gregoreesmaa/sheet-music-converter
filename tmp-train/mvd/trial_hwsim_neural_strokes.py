r"""CPU Prototype Trial: Lightweight Neural Stroke / Ink-Physics Refiner for hw-score-sim.

Tests whether a compact residual U-Net (~48K params) trained unpaired on 64x64
grayscale-normalized stroke patches (hw-score-sim -> real PDM 1.0 RISM HW) can
close the micro-texture / edge-acutance / binary-morphology realism gap while
strictly preserving notation strokes (noteheads, stems, staff lines).

Strictly CPU-only (sets CUDA_VISIBLE_DEVICES="" and uses torch.device("cpu"))
so it never touches a GPU running flagship training.

Usage:
    .\.venv\Scripts\python.exe -u tmp-train\mvd\trial_hwsim_neural_strokes.py
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# Hard CPU-only guard BEFORE importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Determinism & Configuration
# ---------------------------------------------------------------------------

SEED = 42
PATCH_SIZE = 64
N_TRAIN_PAGES = 48
N_VAL_PAGES = 20
PATCHES_PER_PAGE = 16
TRAIN_STEPS = 220
BATCH_SIZE = 32
LR_G = 1.5e-3
LR_D = 1.5e-3

REAL_MANIFEST = Path(r"D:\tmp\unlabeled-10k-real\rism_hw\manifest.jsonl")
REAL_ROOT = Path(r"D:\tmp\unlabeled-10k-real\rism_hw")
SIM_DIR = Path(r"D:\tmp\exp_d15_unpacked\pages")
OUT_JSON = Path(r"D:\tmp\hwsim_neural_strokes_cpu_trial.json")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Image / Patch Preprocessing (aligned with hw_score_sim.realism_bench)
# ---------------------------------------------------------------------------

def normalize_gray_robust(g: np.ndarray) -> np.ndarray:
    """Per-patch robust percentile normalization (p1 -> 0, p90 -> 1)."""
    p1 = float(np.percentile(g, 1.0))
    p90 = float(np.percentile(g, 90.0))
    denom = max(p90 - p1, 1e-3)
    return np.clip((g - p1) / denom, 0.0, 1.0).astype(np.float32)


def sauvola_binarize(gn: np.ndarray, window: int = 25, k: float = 0.2, r: float = 0.5) -> np.ndarray:
    """Fast pure-NumPy integral-image Sauvola binarization (returns 0=ink, 1=paper)."""
    h, w = gn.shape
    pad = window // 2
    padded = np.pad(gn.astype(np.float64), pad, mode="reflect")
    ii = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    ii2 = np.pad(padded * padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    area = float(window * window)
    s1 = ii[window:, window:] - ii[:-window, window:] - ii[window:, :-window] + ii[:-window, :-window]
    s2 = ii2[window:, window:] - ii2[:-window, window:] - ii2[window:, :-window] + ii2[:-window, :-window]
    mean = s1 / area
    var = np.maximum(s2 / area - mean * mean, 0.0)
    std = np.sqrt(var)
    thresh = mean * (1.0 + k * (std / r - 1.0))
    return (gn >= thresh).astype(np.float32)


def sample_ink_patches_from_page(
    img_path: Path,
    n_patches: int,
    patch_size: int,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """Sample ink-bearing grayscale patches from the interior of a score page."""
    try:
        with Image.open(img_path) as im:
            g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    except Exception:
        return []

    h, w = g.shape
    if h < patch_size * 3 or w < patch_size * 3:
        return []

    # Resize very high-res pages (>2200px wide) to ~1600px wide so staff-space scale is comparable
    if w > 2200:
        scale = 1600.0 / float(w)
        nh, nw = max(patch_size * 3, int(round(h * scale))), 1600
        g = np.asarray(
            Image.fromarray((g * 255.0).astype(np.uint8), mode="L").resize((nw, nh), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        h, w = g.shape

    # Crop away 10% page borders to avoid dark scanner frames / margins
    y_lo, y_hi = int(h * 0.10), int(h * 0.90) - patch_size
    x_lo, x_hi = int(w * 0.10), int(w * 0.90) - patch_size
    if y_hi <= y_lo or x_hi <= x_lo:
        return []

    patches: List[np.ndarray] = []
    attempts = 0
    max_attempts = n_patches * 18
    while len(patches) < n_patches and attempts < max_attempts:
        attempts += 1
        y0 = int(rng.integers(y_lo, y_hi))
        x0 = int(rng.integers(x_lo, x_hi))
        crop = g[y0 : y0 + patch_size, x0 : x0 + patch_size]
        # Reject flat / low-contrast patches
        p5, p95 = float(np.percentile(crop, 5.0)), float(np.percentile(crop, 95.0))
        if (p95 - p5) < 0.16:
            continue
        gn = normalize_gray_robust(crop)
        ink_frac = float((gn < 0.65).mean())
        if 0.06 <= ink_frac <= 0.42:
            patches.append(gn)
    return patches


def load_domain_pages(rng: np.random.Generator) -> Tuple[List[Path], List[Path], List[Path], List[Path]]:
    """Load commercial-clean PDM 1.0 real HW pages and clean hw-score-sim pages with page-level splits."""
    real_paths: List[Path] = []
    with REAL_MANIFEST.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if str(row.get("license", "")).strip() == "PDM 1.0":
                p = REAL_ROOT / row["image_path"]
                if p.exists():
                    real_paths.append(p)

    sim_paths = sorted(
        p for p in SIM_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".png") and "_photo" not in p.stem.lower()
    )

    real_idx = rng.permutation(len(real_paths))
    sim_idx = rng.permutation(len(sim_paths))
    need = N_TRAIN_PAGES + N_VAL_PAGES
    real_sel = [real_paths[i] for i in real_idx[:need]]
    sim_sel = [sim_paths[i] for i in sim_idx[:need]]

    return (
        real_sel[:N_TRAIN_PAGES],
        real_sel[N_TRAIN_PAGES:need],
        sim_sel[:N_TRAIN_PAGES],
        sim_sel[N_TRAIN_PAGES:need],
    )


def build_patch_bank(
    pages: Sequence[Path],
    patches_per_page: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (patches [N, 64, 64], page_ids [N])."""
    all_p: List[np.ndarray] = []
    all_g: List[int] = []
    for pid, p in enumerate(pages):
        ps = sample_ink_patches_from_page(p, patches_per_page, PATCH_SIZE, rng)
        for arr in ps:
            all_p.append(arr)
            all_g.append(pid)
    return np.stack(all_p, axis=0).astype(np.float32), np.asarray(all_g, dtype=np.int64)


# ---------------------------------------------------------------------------
# Neural Stroke Refiner (Compact Residual U-Net, ~48K params) & PatchGAN D
# ---------------------------------------------------------------------------

class ResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.GroupNorm(4, ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.GroupNorm(4, ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class NeuralStrokeRefiner(nn.Module):
    """Lightweight residual U-Net refiner (~48K params) with bounded stroke residual."""

    def __init__(self, base_ch: int = 20, max_delta: float = 0.35) -> None:
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 3
        self.max_delta = float(max_delta)
        self.in_conv = nn.Conv2d(2, c1, 3, padding=1)
        self.enc1 = ResBlock(c1)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.enc2 = ResBlock(c2)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.mid = ResBlock(c3)
        self.up2 = nn.Conv2d(c3 + c2, c2, 3, padding=1)
        self.dec2 = ResBlock(c2)
        self.up1 = nn.Conv2d(c2 + c1, c1, 3, padding=1)
        self.dec1 = ResBlock(c1)
        self.out_conv = nn.Conv2d(c1, 1, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x) * 0.15
        inp = torch.cat([x, noise], dim=1)
        e1 = self.enc1(self.in_conv(inp))
        e2 = self.enc2(self.down1(e1))
        m = self.mid(self.down2(e2))
        d2 = self.dec2(self.up2(torch.cat([F.interpolate(m, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1)))
        d1 = self.dec1(self.up1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1)))
        delta = self.max_delta * torch.tanh(self.out_conv(d1))
        return torch.clamp(x + delta, 0.0, 1.0)


def extract_physics_channels(x: torch.Tensor) -> torch.Tensor:
    """Build 3-ch forensic view [intensity, sobel_grad_mag, laplacian_abs] for D."""
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3) / 4.0
    ky = kx.transpose(-1, -2)
    kl = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    gmag = torch.sqrt(gx * gx + gy * gy + 1e-6)
    lap = torch.abs(F.conv2d(x, kl, padding=1))
    return torch.cat([x * 2.0 - 1.0, gmag * 3.0 - 0.5, lap * 3.0 - 0.5], dim=1)


class PatchDiscriminator(nn.Module):
    """Lightweight spectral-norm PatchGAN discriminator returning logits + intermediate feats."""

    def __init__(self, base_ch: int = 24) -> None:
        super().__init__()
        sn = nn.utils.spectral_norm
        self.b1 = nn.Sequential(sn(nn.Conv2d(3, base_ch, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True))
        self.b2 = nn.Sequential(sn(nn.Conv2d(base_ch, base_ch * 2, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True))
        self.b3 = nn.Sequential(sn(nn.Conv2d(base_ch * 2, base_ch * 4, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True))
        self.head = sn(nn.Conv2d(base_ch * 4, 1, 3, padding=1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        v = extract_physics_channels(x)
        f1 = self.b1(v)
        f2 = self.b2(f1)
        f3 = self.b3(f2)
        logits = self.head(f3)
        return logits, [f1, f2, f3]


def soft_ink_mask(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid((0.72 - x) * 14.0)


def structural_ink_loss(out: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Preserve notation strokes: soft-mask Dice + L1 + coarse low-freq structure."""
    m_out = soft_ink_mask(out)
    m_src = soft_ink_mask(src)
    inter = (m_out * m_src).sum(dim=(1, 2, 3))
    denom = m_out.sum(dim=(1, 2, 3)) + m_src.sum(dim=(1, 2, 3)) + 1e-5
    dice_loss = (1.0 - (2.0 * inter + 1e-5) / denom).mean()
    # Low-frequency 4x4 anchor preserves notehead/stem/staff positions
    lf_loss = F.l1_loss(F.avg_pool2d(out, 4), F.avg_pool2d(src, 4))
    # Mild pixel L1 so background paper doesn't drift wildly
    pix_loss = F.l1_loss(out, src)
    return 1.5 * dice_loss + 1.2 * lf_loss + 0.35 * pix_loss


def edge_moment_loss(fake: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """Match batch-level gradient & laplacian mean/std (targets probe_c top features)."""
    vf = extract_physics_channels(fake)[:, 1:, :, :]
    vr = extract_physics_channels(real)[:, 1:, :, :]
    loss = F.l1_loss(vf.mean(dim=(0, 2, 3)), vr.mean(dim=(0, 2, 3)))
    loss = loss + F.l1_loss(vf.std(dim=(0, 2, 3)), vr.std(dim=(0, 2, 3)))
    # Also match 90th-percentile-like high-moment energy via L2 norm
    loss = loss + F.l1_loss((vf * vf).mean(dim=(0, 2, 3)), (vr * vr).mean(dim=(0, 2, 3)))
    return loss


# ---------------------------------------------------------------------------
# Independent Held-Out Forensic Evaluators & Metrics
# ---------------------------------------------------------------------------

def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via Mann-Whitney U with average-rank ties."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = ys[order]
    i = 0
    n = len(ys)
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(ranks[yt == 1].sum())
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


class EvalForensicCNN(nn.Module):
    """Independent 1-channel forensic classifier (matches PatchForensicCNN spirit)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def to_binary_bank(patches: np.ndarray) -> np.ndarray:
    return np.stack([sauvola_binarize(p, window=25, k=0.2, r=0.5) for p in patches], axis=0).astype(np.float32)


def train_eval_cnn_and_score(
    real_train: np.ndarray,
    sim_train: np.ndarray,
    real_val: np.ndarray,
    sim_val: np.ndarray,
    extra_sim_val: np.ndarray | None = None,
    epochs: int = 10,
    seed: int = 123,
) -> Tuple[float, float | None]:
    """Train a fresh EvalForensicCNN on (real_train vs sim_train), score (real_val vs sim_val) and optional extra_sim_val."""
    torch.manual_seed(seed)
    X_tr = np.concatenate([real_train, sim_train], axis=0)[:, None, :, :] * 2.0 - 1.0
    y_tr = np.concatenate([np.ones(len(real_train)), np.zeros(len(sim_train))]).astype(np.float32)

    model = EvalForensicCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    rng = np.random.default_rng(seed)
    n = len(X_tr)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, 64):
            idx = perm[i : i + 64]
            xb = torch.from_numpy(X_tr[idx])
            yb = torch.from_numpy(y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        def _score_pair(r_v: np.ndarray, s_v: np.ndarray) -> float:
            xv = torch.from_numpy(np.concatenate([r_v, s_v], axis=0)[:, None, :, :] * 2.0 - 1.0)
            yv = np.concatenate([np.ones(len(r_v)), np.zeros(len(s_v))]).astype(np.int64)
            logits = model(xv).numpy()
            return compute_roc_auc(yv, logits)

        auc_base = _score_pair(real_val, sim_val)
        auc_extra = _score_pair(real_val, extra_sim_val) if extra_sim_val is not None else None
    return auc_base, auc_extra


def compute_micro_physics_stats(patches: np.ndarray) -> Dict[str, float]:
    """Compute probe_c-style micro-texture stats: lap_to_grad_95, edge_acutance_95_50, bin_ink_frac."""
    x = torch.from_numpy(patches[:, None, :, :])
    v = extract_physics_channels(x)
    gmag = ((v[:, 1] + 0.5) / 3.0).numpy()
    lap = ((v[:, 2] + 0.5) / 3.0).numpy()

    g50 = np.percentile(gmag, 50.0, axis=(1, 2))
    g95 = np.percentile(gmag, 95.0, axis=(1, 2))
    l95 = np.percentile(lap, 95.0, axis=(1, 2))
    lap_to_grad_95 = float(np.mean(l95 / (g95 + 1e-4)))
    edge_acutance_95_50 = float(np.mean(g95 / (g50 + 1e-4)))
    bin_b = to_binary_bank(patches)
    bin_ink_frac = float(np.mean(1.0 - bin_b))
    return {
        "lap_to_grad_95": round(lap_to_grad_95, 4),
        "edge_acutance_95_50": round(edge_acutance_95_50, 4),
        "bin_ink_frac": round(bin_ink_frac, 4),
    }


def compute_stroke_preservation(src: np.ndarray, ref: np.ndarray) -> Dict[str, float]:
    """Measure binary ink IoU, recall (no erasure), 1px-dilated precision (no hallucination), and PSNR."""
    b_src = 1.0 - to_binary_bank(src)  # 1 = ink
    b_ref = 1.0 - to_binary_bank(ref)  # 1 = ink

    inter = float((b_src * b_ref).sum())
    union = float(((b_src + b_ref) > 0.5).sum()) + 1e-6
    iou = inter / union
    recall = inter / (float(b_src.sum()) + 1e-6)
    precision = inter / (float(b_ref.sum()) + 1e-6)

    # 1px dilated precision/recall (allows sub-pixel ink bleed / nib wobble without hallucination)
    t_src = torch.from_numpy(b_src[:, None, :, :])
    t_ref = torch.from_numpy(b_ref[:, None, :, :])
    dil_src = F.max_pool2d(t_src, kernel_size=3, stride=1, padding=1).squeeze(1).numpy()
    dil_ref = F.max_pool2d(t_ref, kernel_size=3, stride=1, padding=1).squeeze(1).numpy()
    prec_1px = float((b_ref * dil_src).sum()) / (float(b_ref.sum()) + 1e-6)
    rec_1px = float((b_src * dil_ref).sum()) / (float(b_src.sum()) + 1e-6)

    mse = float(np.mean((src - ref) ** 2))
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-8))
    return {
        "binary_ink_iou": round(iou, 4),
        "ink_recall_exact": round(recall, 4),
        "ink_precision_exact": round(precision, 4),
        "ink_recall_1px": round(rec_1px, 4),
        "ink_precision_1px": round(prec_1px, 4),
        "psnr_db": round(psnr, 2),
    }


# ---------------------------------------------------------------------------
# Main Trial Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    set_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("cpu")
    print(f"[trial] Running strictly on {device} (threads={torch.get_num_threads()})")

    # 1. Load pages & sample ink patches
    real_tr_p, real_va_p, sim_tr_p, sim_va_p = load_domain_pages(rng)
    print(f"[data] Pages: real train={len(real_tr_p)} val={len(real_va_p)} | sim train={len(sim_tr_p)} val={len(sim_va_p)}")

    t_load = time.perf_counter()
    real_tr, _ = build_patch_bank(real_tr_p, PATCHES_PER_PAGE, rng)
    real_va, _ = build_patch_bank(real_va_p, PATCHES_PER_PAGE, rng)
    sim_tr, _ = build_patch_bank(sim_tr_p, PATCHES_PER_PAGE, rng)
    sim_va, _ = build_patch_bank(sim_va_p, PATCHES_PER_PAGE, rng)
    print(
        f"[data] Patches ({PATCH_SIZE}x{PATCH_SIZE}): "
        f"real_tr={len(real_tr)}, real_va={len(real_va)}, sim_tr={len(sim_tr)}, sim_va={len(sim_va)} "
        f"({time.perf_counter() - t_load:.1f}s)"
    )

    # 2. Build models
    gen = NeuralStrokeRefiner(base_ch=20, max_delta=0.35).to(device)
    disc = PatchDiscriminator(base_ch=24).to(device)
    n_params_g = sum(p.numel() for p in gen.parameters())
    n_params_d = sum(p.numel() for p in disc.parameters())
    print(f"[model] NeuralStrokeRefiner params={n_params_g:,} | PatchDiscriminator params={n_params_d:,}")

    opt_g = torch.optim.Adam(gen.parameters(), lr=LR_G, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=LR_D, betas=(0.5, 0.999))

    # 3. Train unpaired neural stroke refiner on CPU
    t_train = time.perf_counter()
    for step in range(1, TRAIN_STEPS + 1):
        r_idx = rng.integers(0, len(real_tr), size=BATCH_SIZE)
        s_idx = rng.integers(0, len(sim_tr), size=BATCH_SIZE)
        xr = torch.from_numpy(real_tr[r_idx, None, :, :])
        xs = torch.from_numpy(sim_tr[s_idx, None, :, :])

        # --- Update D (hinge loss) ---
        opt_d.zero_grad(set_to_none=True)
        with torch.no_grad():
            xf_det = gen(xs)
        d_real, _ = disc(xr)
        d_fake, _ = disc(xf_det)
        loss_d = F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()
        loss_d.backward()
        opt_d.step()

        # --- Update G (adversarial + feature matching + edge-moment + structural ink retention) ---
        opt_g.zero_grad(set_to_none=True)
        xf = gen(xs)
        d_fake_g, f_fake = disc(xf)
        with torch.no_grad():
            _, f_real = disc(xr)
        loss_adv = -d_fake_g.mean()
        loss_fm = sum(F.l1_loss(ff.mean(dim=(0, 2, 3)), fr.mean(dim=(0, 2, 3))) for ff, fr in zip(f_fake, f_real))
        loss_struct = structural_ink_loss(xf, xs)
        loss_edge = edge_moment_loss(xf, xr)
        loss_g = 0.25 * loss_adv + 0.60 * loss_fm + 1.80 * loss_struct + 1.20 * loss_edge
        loss_g.backward()
        opt_g.step()

        if step == 1 or step % 55 == 0 or step == TRAIN_STEPS:
            print(
                f"  step {step:3d}/{TRAIN_STEPS} | loss_d={loss_d.item():.3f} "
                f"adv={loss_adv.item():.3f} struct={loss_struct.item():.3f} edge={loss_edge.item():.3f} "
                f"({time.perf_counter() - t_train:.1f}s)"
            )
    train_sec = time.perf_counter() - t_train

    # 4. Apply refiner to train & held-out val sim patches
    gen.eval()
    with torch.no_grad():
        def _refine_bank(arr: np.ndarray) -> np.ndarray:
            outs: List[np.ndarray] = []
            for i in range(0, len(arr), 64):
                xb = torch.from_numpy(arr[i : i + 64, None, :, :])
                outs.append(gen(xb).squeeze(1).numpy())
            return np.concatenate(outs, axis=0)

        sim_tr_ref = _refine_bank(sim_tr)
        sim_va_ref = _refine_bank(sim_va)

    # 5. Independent held-out evaluation:
    #    (a) Frozen forensic CNN trained on real vs BEFORE sim -> tested on BEFORE vs AFTER
    #    (b) Freshly retrained forensic CNN trained on real vs AFTER sim -> tested on AFTER
    print("[eval] Running independent held-out patch_gray & patch_binary classifiers...")
    gray_before_auc, gray_frozen_after_auc = train_eval_cnn_and_score(
        real_tr, sim_tr, real_va, sim_va, extra_sim_val=sim_va_ref, epochs=10, seed=101
    )
    gray_retrained_after_auc, _ = train_eval_cnn_and_score(
        real_tr, sim_tr_ref, real_va, sim_va_ref, extra_sim_val=None, epochs=10, seed=102
    )

    real_tr_bin = to_binary_bank(real_tr)
    real_va_bin = to_binary_bank(real_va)
    sim_tr_bin = to_binary_bank(sim_tr)
    sim_va_bin = to_binary_bank(sim_va)
    sim_tr_ref_bin = to_binary_bank(sim_tr_ref)
    sim_va_ref_bin = to_binary_bank(sim_va_ref)

    bin_before_auc, bin_frozen_after_auc = train_eval_cnn_and_score(
        real_tr_bin, sim_tr_bin, real_va_bin, sim_va_bin, extra_sim_val=sim_va_ref_bin, epochs=10, seed=201
    )
    bin_retrained_after_auc, _ = train_eval_cnn_and_score(
        real_tr_bin, sim_tr_ref_bin, real_va_bin, sim_va_ref_bin, extra_sim_val=None, epochs=10, seed=202
    )

    # 6. Stroke preservation & micro-physics stats
    stroke_pres = compute_stroke_preservation(sim_va, sim_va_ref)
    stats_real = compute_micro_physics_stats(real_va)
    stats_before = compute_micro_physics_stats(sim_va)
    stats_after = compute_micro_physics_stats(sim_va_ref)

    # 7. Full-page inference latency benchmark on CPU (1600x2200 A4 200-DPI grayscale page)
    # Fully convolutional U-Net runs directly on full page (divisible by 4)!
    dummy_page = torch.rand(1, 1, 2200, 1600)
    with torch.no_grad():
        _ = gen(dummy_page[:, :, :256, :256])  # warmup
        t_inf = time.perf_counter()
        _ = gen(dummy_page)
        fullpage_cpu_ms = (time.perf_counter() - t_inf) * 1000.0

    total_sec = time.perf_counter() - t0
    results = {
        "config": {
            "device": "cpu",
            "cpu_threads": torch.get_num_threads(),
            "patch_size": PATCH_SIZE,
            "n_train_pages_per_domain": N_TRAIN_PAGES,
            "n_val_pages_per_domain": N_VAL_PAGES,
            "n_train_patches": {"real": int(len(real_tr)), "sim": int(len(sim_tr))},
            "n_val_patches": {"real": int(len(real_va)), "sim": int(len(sim_va))},
            "train_steps": TRAIN_STEPS,
            "refiner_params": n_params_g,
            "train_wall_sec": round(train_sec, 1),
            "total_wall_sec": round(total_sec, 1),
        },
        "patch_gray_auc": {
            "before": round(gray_before_auc, 4),
            "after_frozen_detector": round(float(gray_frozen_after_auc), 4),
            "after_retrained_detector": round(gray_retrained_after_auc, 4),
        },
        "patch_binary_auc": {
            "before": round(bin_before_auc, 4),
            "after_frozen_detector": round(float(bin_frozen_after_auc), 4),
            "after_retrained_detector": round(bin_retrained_after_auc, 4),
        },
        "stroke_preservation_val": stroke_pres,
        "micro_physics_val": {
            "real": stats_real,
            "sim_before": stats_before,
            "sim_after": stats_after,
        },
        "inference_latency": {
            "page_hw": [2200, 1600],
            "cpu_ms_per_page": round(fullpage_cpu_ms, 1),
        },
    }

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== RESULTS ===")
    print(json.dumps(results, indent=2))
    print(f"[saved] {OUT_JSON}")


if __name__ == "__main__":
    main()

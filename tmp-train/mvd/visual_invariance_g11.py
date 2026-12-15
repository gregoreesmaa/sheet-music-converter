"""GPU Model Visual Invariance Modules (G11).

All modules are strictly training-only and zero-inference-cost (bit-exact no-op
in ``eval()`` mode and during ONNX export):

  1. ``BatchFDA2d``: GPU-native ``torch.fft.rfft2`` staff-notched FDA with
     ``is_neg_control`` zero-bleed protection. (0 params)
  2. ``LocalBandMixStyle``: horizontal band-wise MixStyle (2-6 bands),
     ``B=1`` safe. (0 params)
  3. ``StochasticStyleNormDrop2d``: luminance-preserving channel/InstanceNorm
     drop with post-drop contrast ``>= 12%`` guard. (0 params)
  4. ``OnlinePolarityAug``: polarity inversion with ``p_inv_on <= 0.02``,
     skipping offline-inverted rows (``polarity == -1``), strictly ``0%`` in
     Stage 1 and final ``10%`` cooldown. (0 params)
  5. ``EncPatchDrop``: drops ``5-15%`` of routed encoder tokens before
     ``global_layers`` during training to regularize & reduce VRAM. (0 params)
  6. ``StyleAdversarialHead``: Gradient Reversal Layer (GRL) + lightweight
     2-layer MLP (``< 0.5M`` params) on mean-pooled ``mem_final``; training-only
     and excluded from ONNX export.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 1. BatchFDA2d (GPU torch.fft.rfft2, staff-notched, NC zero-bleed)
# ---------------------------------------------------------------------------

class BatchFDA2d(nn.Module):
    """GPU-native staff-notched Batch Fourier Domain Adaptation (0 params, 0 eval cost)."""

    def __init__(
        self,
        p: float = 0.0,
        beta_range: Tuple[float, float] = (0.01, 0.12),
        kx_notch_frac: float = 0.03,
    ) -> None:
        super().__init__()
        self.p = float(max(0.0, min(1.0, p)))
        self.beta_min = float(max(0.005, min(0.12, beta_range[0])))
        self.beta_max = float(max(self.beta_min, min(0.12, beta_range[1])))
        self.kx_notch_frac = float(max(0.0, min(0.25, kx_notch_frac)))

    def forward(
        self,
        x: torch.Tensor,
        is_neg_control: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (
            (not self.training)
            or self.p <= 0.0
            or x.ndim != 4
            or x.shape[0] <= 1
            or torch.onnx.is_in_onnx_export()
        ):
            return x

        B, C, H, W = x.shape
        device = x.device
        orig_dtype = x.dtype

        if is_neg_control is not None:
            nc_mask = is_neg_control.to(device=device, dtype=torch.bool).view(B)
        else:
            nc_mask = torch.zeros(B, device=device, dtype=torch.bool)

        # Eligible (non-NC) indices: NC rows neither receive nor donate FFT amplitude
        non_nc_idx = torch.nonzero(~nc_mask, as_tuple=False).flatten()
        if non_nc_idx.numel() <= 1:
            return x

        # Per-sample activation gate
        apply_mask = (torch.rand(B, device=device) < self.p) & (~nc_mask)
        if not bool(apply_mask.any().item()):
            return x

        # Build a permutation strictly within non-NC samples
        perm_local = torch.randperm(non_nc_idx.numel(), device=device)
        # Avoid self-swap where possible by cyclic shift when all match
        if non_nc_idx.numel() >= 2 and bool((perm_local == torch.arange(non_nc_idx.numel(), device=device)).all().item()):
            perm_local = torch.roll(perm_local, shifts=1, dims=0)
        donor_idx = torch.arange(B, device=device)
        donor_idx[non_nc_idx] = non_nc_idx[perm_local]

        beta = float(
            self.beta_min
            + (self.beta_max - self.beta_min) * float(torch.rand((), device=device).item())
        )
        bh = max(1, int(round(H * beta * 0.5)))
        bw = max(1, int(round(W * beta * 0.5)))
        w_rfft = (W // 2) + 1
        bw = min(bw, w_rfft - 1)
        kx_notch = max(2, int(round(W * self.kx_notch_frac)))
        kx_notch = min(kx_notch, w_rfft - 1)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            xf = x.to(torch.float32)
            fft_x = torch.fft.rfft2(xf, dim=(-2, -1))
            amp_x = torch.abs(fft_x)
            pha_x = torch.angle(fft_x)
            amp_ref = amp_x[donor_idx]

            # Low-frequency mask in unshifted rfft2 coordinates
            mask = torch.zeros((H, w_rfft), device=device, dtype=torch.float32)
            mask[: min(H, bh + 1), : bw + 1] = 1.0
            if bh > 0 and H - bh > 0:
                mask[max(0, H - bh) :, : bw + 1] = 1.0
            # Staff-harmonic notch along kx ~= 0 for |ky| >= 1; preserve DC at (0, 0)
            mask[:, : kx_notch + 1] = 0.0
            mask[0, 0] = 1.0

            m4 = mask.view(1, 1, H, w_rfft)
            amp_mix = amp_x * (1.0 - m4) + amp_ref * m4
            fft_new = torch.polar(amp_mix, pha_x)
            rec = torch.fft.irfft2(fft_new, s=(H, W), dim=(-2, -1))
            rec = rec.clamp(0.0, 1.0).to(orig_dtype)

        # Strictly preserve non-selected and all NC samples bit-exactly
        return torch.where(apply_mask.view(B, 1, 1, 1), rec, x)


# ---------------------------------------------------------------------------
# 2. LocalBandMixStyle (2-6 horizontal bands, 0 params, 0 eval cost, B=1 safe)
# ---------------------------------------------------------------------------

class LocalBandMixStyle(nn.Module):
    """Horizontal band-wise MixStyle (2-6 bands) for local paper/lighting invariance."""

    def __init__(
        self,
        p: float = 0.0,
        alpha: float = 0.1,
        band_range: Tuple[int, int] = (2, 6),
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.p = float(max(0.0, min(1.0, p)))
        self.alpha = float(max(1e-3, alpha))
        self.min_bands = max(2, int(band_range[0]))
        self.max_bands = max(self.min_bands, int(band_range[1]))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            (not self.training)
            or self.p <= 0.0
            or x.ndim != 4
            or x.shape[0] <= 1
            or x.shape[2] < 2
            or torch.onnx.is_in_onnx_export()
        ):
            return x
        if float(torch.rand((), device=x.device).item()) >= self.p:
            return x

        B, C, H, W = x.shape
        device = x.device
        n_bands = min(H, int(torch.randint(self.min_bands, self.max_bands + 1, (1,), device=device).item()))
        if n_bands < 2:
            return x

        # Compute band boundaries along H
        edges = torch.linspace(0, H, steps=n_bands + 1, device=device).round().to(torch.long).tolist()
        beta_dist = torch.distributions.Beta(
            torch.tensor(self.alpha, device=device, dtype=torch.float32),
            torch.tensor(self.alpha, device=device, dtype=torch.float32),
        )

        out_bands = []
        for i in range(n_bands):
            y0, y1 = int(edges[i]), int(edges[i + 1])
            if y1 <= y0:
                continue
            band = x[:, :, y0:y1, :]
            mu = band.mean(dim=(2, 3), keepdim=True)
            var = band.var(dim=(2, 3), unbiased=False, keepdim=True)
            sig = (var + self.eps).sqrt()
            band_norm = (band - mu) / sig

            perm = torch.randperm(B, device=device)
            lam = beta_dist.sample((B, 1, 1, 1)).to(dtype=band.dtype)
            mu_mix = lam * mu + (1.0 - lam) * mu[perm]
            sig_mix = lam * sig + (1.0 - lam) * sig[perm]
            out_bands.append(band_norm * sig_mix + mu_mix)

        return torch.cat(out_bands, dim=2)


# ---------------------------------------------------------------------------
# 3. StochasticStyleNormDrop2d (luminance-preserving, contrast >= 12% guard)
# ---------------------------------------------------------------------------

class StochasticStyleNormDrop2d(nn.Module):
    """Luminance-preserving channel/InstanceNorm style drop with >= 12% contrast guard."""

    def __init__(
        self,
        p: float = 0.0,
        min_contrast: float = 0.12,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.p = float(max(0.0, min(1.0, p)))
        self.min_contrast = float(max(0.0, min_contrast))
        self.eps = float(eps)

    @staticmethod
    def _spatial_contrast(t: torch.Tensor) -> torch.Tensor:
        """Compute per-sample spatial luminance contrast ``(q98 - q02)`` for ``(B, C, H, W)``."""
        if t.shape[1] == 3:
            luma = 0.299 * t[:, 0] + 0.587 * t[:, 1] + 0.114 * t[:, 2]
        else:
            luma = t.mean(dim=1)
        flat = luma.flatten(1).to(torch.float32)
        if flat.shape[1] >= 16:
            q_hi = torch.quantile(flat, 0.98, dim=1)
            q_lo = torch.quantile(flat, 0.02, dim=1)
            return (q_hi - q_lo).clamp_min(0.0)
        return (flat.max(dim=1).values - flat.min(dim=1).values).clamp_min(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            (not self.training)
            or self.p <= 0.0
            or x.ndim != 4
            or torch.onnx.is_in_onnx_export()
        ):
            return x

        B, C, H, W = x.shape
        device = x.device
        orig_dtype = x.dtype

        apply_mask = torch.rand(B, device=device) < self.p
        if not bool(apply_mask.any().item()):
            return x

        xf = x.to(torch.float32)
        pre_c = self._spatial_contrast(xf)

        # InstanceNorm per-channel: drops channel-specific color/style shift & scale
        mu_c = xf.mean(dim=(2, 3), keepdim=True)
        std_c = (xf.var(dim=(2, 3), unbiased=False, keepdim=True) + self.eps).sqrt()
        x_in = (xf - mu_c) / std_c

        # Re-anchor to channel-shared luminance mean & std (preserves luminance & ink polarity)
        if C == 3:
            luma = 0.299 * xf[:, 0:1] + 0.587 * xf[:, 1:2] + 0.114 * xf[:, 2:3]
        else:
            luma = xf.mean(dim=1, keepdim=True)
        mu_l = luma.mean(dim=(2, 3), keepdim=True)
        std_l = (luma.var(dim=(2, 3), unbiased=False, keepdim=True) + self.eps).sqrt()
        dropped = x_in * std_l + mu_l

        # Contrast >= 12% guard whenever input had contrast >= min_contrast
        post_c = self._spatial_contrast(dropped)
        need_boost = (pre_c >= self.min_contrast) & (post_c < self.min_contrast)
        if bool(need_boost.any().item()):
            scale = ((self.min_contrast * 1.05) / post_c.clamp_min(1e-4)).clamp(1.0, 6.0)
            scale_4d = torch.where(need_boost, scale, torch.ones_like(scale)).view(B, 1, 1, 1)
            dropped = mu_l + (dropped - mu_l) * scale_4d
            # If input is image-like [0, 1], keep in [0, 1] and verify contrast
            if float(xf.min().item()) >= -1e-3 and float(xf.max().item()) <= 1.0 + 1e-3:
                dropped = dropped.clamp(0.0, 1.0)
                post_c2 = self._spatial_contrast(dropped)
                still_low = (pre_c >= self.min_contrast) & (post_c2 < self.min_contrast)
                if bool(still_low.any().item()):
                    dropped = torch.where(still_low.view(B, 1, 1, 1), xf, dropped)
        elif float(xf.min().item()) >= -1e-3 and float(xf.max().item()) <= 1.0 + 1e-3:
            dropped = dropped.clamp(0.0, 1.0)

        out = torch.where(apply_mask.view(B, 1, 1, 1), dropped.to(orig_dtype), x)
        return out


# ---------------------------------------------------------------------------
# 4. OnlinePolarityAug (p <= 0.02, skip offline polarity==-1, 0% Stage 1 & last 10%)
# ---------------------------------------------------------------------------

class OnlinePolarityAug(nn.Module):
    """Online polarity inversion (``1 - x``) with strict schedule & double-inversion guards."""

    MAX_P_INV: float = 0.02

    def __init__(
        self,
        p_inv_on: float = 0.0,
        stage: int = 2,
        train_progress: float = 0.0,
    ) -> None:
        super().__init__()
        self.p_inv_on = float(max(0.0, min(self.MAX_P_INV, p_inv_on)))
        self.stage = int(stage)
        self.train_progress = float(max(0.0, min(1.0, train_progress)))

    def set_schedule_state(self, stage: Optional[int] = None, train_progress: Optional[float] = None) -> None:
        if stage is not None:
            self.stage = int(stage)
        if train_progress is not None:
            self.train_progress = float(max(0.0, min(1.0, train_progress)))

    def forward(
        self,
        x: torch.Tensor,
        offline_polarity: Optional[torch.Tensor] = None,
        *,
        stage: Optional[int] = None,
        train_progress: Optional[float] = None,
    ) -> torch.Tensor:
        if (not self.training) or self.p_inv_on <= 0.0 or torch.onnx.is_in_onnx_export():
            return x
        eff_stage = self.stage if stage is None else int(stage)
        eff_prog = self.train_progress if train_progress is None else float(train_progress)
        # Strictly 0% in Stage 1 and in final 10% cooldown
        if eff_stage <= 1 or eff_prog >= 0.90:
            return x

        B = x.shape[0]
        device = x.device
        inv_mask = torch.rand(B, device=device) < self.p_inv_on
        if offline_polarity is not None:
            off_pol = offline_polarity.to(device=device).view(B)
            # Skip any row already inverted offline (polarity == -1)
            inv_mask = inv_mask & (off_pol != -1)

        if not bool(inv_mask.any().item()):
            return x

        view_shape = (B,) + (1,) * (x.ndim - 1)
        inv_x = (1.0 - x).clamp(0.0, 1.0)
        return torch.where(inv_mask.view(view_shape), inv_x, x)


# ---------------------------------------------------------------------------
# 5. EncPatchDrop (5-15% routed encoder token drop before global_layers)
# ---------------------------------------------------------------------------

class EncPatchDrop(nn.Module):
    """Drop 5-15% of routed foreground encoder tokens before ``global_layers`` during training."""

    def __init__(
        self,
        drop_prob: float = 0.0,
        drop_range: Tuple[float, float] = (0.05, 0.15),
    ) -> None:
        super().__init__()
        self.drop_prob = float(max(0.0, min(0.5, drop_prob)))
        self.min_drop = float(max(0.0, min(0.5, drop_range[0])))
        self.max_drop = float(max(self.min_drop, min(0.5, drop_range[1])))

    def forward(
        self,
        tokens: torch.Tensor,
        n_bg_summary: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return ``(kept_tokens, keep_idx)`` where ``keep_idx`` is ``(B, L_kept)`` or ``None``."""
        if (
            (not self.training)
            or self.drop_prob <= 0.0
            or tokens.ndim != 3
            or torch.onnx.is_in_onnx_export()
        ):
            return tokens, None

        B, L, D = tokens.shape
        n_bg = max(0, min(int(n_bg_summary), L))
        n_fg = L - n_bg
        if n_fg <= 2:
            return tokens, None

        # Sample drop fraction in [min_drop, max_drop] (centered around drop_prob if given)
        lo = min(self.min_drop, self.drop_prob) if self.drop_prob < self.min_drop else self.min_drop
        hi = max(self.max_drop, self.drop_prob) if self.drop_prob > self.max_drop else self.max_drop
        # If user specified drop_prob inside [0.05, 0.15], sample uniformly in [0.05, 0.15]
        if self.min_drop <= self.drop_prob <= self.max_drop:
            r = float(lo + (hi - lo) * float(torch.rand((), device=tokens.device).item()))
        else:
            r = float(self.drop_prob)

        n_keep_fg = max(1, min(n_fg - 1, int(round(n_fg * (1.0 - r)))))
        if n_keep_fg >= n_fg:
            return tokens, None

        device = tokens.device
        # Random top-k per batch element, sorted ascending to preserve spatial ordering
        noise = torch.rand((B, n_fg), device=device)
        keep_fg = torch.topk(noise, k=n_keep_fg, dim=1, largest=False).indices
        keep_fg, _ = torch.sort(keep_fg, dim=1)

        if n_bg > 0:
            bg_idx = torch.arange(n_fg, L, device=device, dtype=torch.long).unsqueeze(0).expand(B, n_bg)
            keep_idx = torch.cat([keep_fg, bg_idx], dim=1)
        else:
            keep_idx = keep_fg

        kept_tokens = tokens.gather(1, keep_idx.unsqueeze(-1).expand(-1, -1, D))
        return kept_tokens, keep_idx

    @staticmethod
    def gather_seq(t: torch.Tensor, keep_idx: torch.Tensor) -> torch.Tensor:
        """Gather along sequence dim=1 for 2D ``(B, L)`` or 3D ``(B, L, C)`` tensors."""
        if t.ndim == 2:
            return t.gather(1, keep_idx)
        if t.ndim == 3:
            return t.gather(1, keep_idx.unsqueeze(-1).expand(-1, -1, t.shape[-1]))
        raise ValueError(f"Unsupported tensor rank for gather_seq: {t.ndim}")


# ---------------------------------------------------------------------------
# 6. StyleAdversarialHead (GRL + lightweight 2-layer MLP < 0.5M params)
# ---------------------------------------------------------------------------

class GradientReversalFn(torch.autograd.Function):
    """Gradient Reversal Layer: identity in forward, ``-lambd * grad`` in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:  # type: ignore[override]
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:  # type: ignore[override]
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return GradientReversalFn.apply(x, float(lambd))  # type: ignore[return-value]


class StyleAdversarialHead(nn.Module):
    """GRL + lightweight 2-layer MLP (< 0.5M params) on mean-pooled ``mem_final``.

    Training-only and strictly excluded from ONNX export.
    """

    def __init__(
        self,
        d_model: int,
        num_styles: int = 16,
        hidden_dim: int = 256,
        lambd: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_styles = max(2, int(num_styles))
        # Cap hidden_dim so total params stay strictly < 0.5M for any realistic d_model
        max_h = max(32, int((480_000 - self.d_model * 2) // max(1, self.d_model + self.num_styles + 1)))
        self.hidden_dim = max(32, min(int(hidden_dim), max_h))
        self.lambd = float(max(0.0, lambd))

        self.norm = nn.LayerNorm(self.d_model)
        self.fc1 = nn.Linear(self.d_model, self.hidden_dim)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Linear(self.hidden_dim, self.num_styles)

    def set_lambda(self, lambd: float) -> None:
        self.lambd = float(max(0.0, lambd))

    def forward(
        self,
        mem_final: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if torch.onnx.is_in_onnx_export():
            return None
        if mem_final.ndim == 3:
            if valid_mask is not None:
                m = valid_mask.to(device=mem_final.device, dtype=mem_final.dtype).unsqueeze(-1)
                denom = m.sum(dim=1).clamp_min(1.0)
                pooled = (mem_final * m).sum(dim=1) / denom
            else:
                pooled = mem_final.mean(dim=1)
        elif mem_final.ndim == 2:
            pooled = mem_final
        else:
            raise ValueError(f"Expected 2D or 3D mem_final, got shape {tuple(mem_final.shape)}")

        rev = grad_reverse(pooled, self.lambd)
        h = self.act(self.fc1(self.norm(rev)))
        return self.fc2(h)

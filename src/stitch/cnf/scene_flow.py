"""STITCH Conditional Normalizing Flow (2D Physical Telescope Scene + Physics Trunk -> 1D NSF).

Generative model for the Gaia-RP-anchored multiplicative calibration residual ``y`` (in percent):

    y = mu_phys(x) + s0 * (T_{c(x)}^{-1}(z) - T_{c(x)}^{-1}(0)),    z ~ Normal(0, 1)

where ``T_{c(x)}`` is a Rational-Quadratic Neural Spline Flow (``zuko.flows.NSF``) conditioned on the
learned 2D telescope-scene and detector-physics representation ``c(x)``. Because subtracting
``b0 = T_{c(x)}^{-1}(0)`` is a context-dependent pure shift (unit Jacobian determinant):

* The conditional log-density is exact:
      log p(y | x) = log p_NSF((y - mu_phys(x)) / s0 + b0 | c(x)) - log(s0)
* The exact 50th percentile (conditional median) is ``mu_phys(x)`` with zero gauge ambiguity.
* Exact non-Gaussian quantiles (2.5%, 16%, 50%, 84%, 97.5%) and posterior samples are obtained
  directly from ``T_{c(x)}^{-1}(z)`` without Gaussian assumptions.
* Target star flux never enters any input channel.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import zuko


def fourier_position_features(
    col: np.ndarray,
    row: np.ndarray,
    ph_x: np.ndarray,
    ph_y: np.ndarray,
    pos_harmonics: Tuple[int, ...] = (1, 2, 4, 8, 16, 32),
    phase_harmonics: Tuple[int, ...] = (1, 2, 4),
) -> np.ndarray:
    """Multi-scale sinusoidal encodings of CCD position and sub-pixel centroid phase."""
    x_norm = (np.asarray(col, dtype=np.float32) - 1068.0) / 1024.0
    y_norm = (np.asarray(row, dtype=np.float32) - 1024.0) / 1024.0
    px = np.asarray(ph_x, dtype=np.float32)
    py = np.asarray(ph_y, dtype=np.float32)
    cols = []
    for k in pos_harmonics:
        w = np.pi * k
        cols.extend([np.sin(w * x_norm), np.cos(w * x_norm), np.sin(w * y_norm), np.cos(w * y_norm)])
    for k in phase_harmonics:
        w = 2.0 * np.pi * k
        cols.extend([np.sin(w * px), np.cos(w * px), np.sin(w * py), np.cos(w * py)])
    return np.column_stack(cols).astype(np.float32)


# Standard Normal z-scores for exact conditional quantiles (2.5%, 16%, 50%, 84%, 97.5%)
QUANTILE_Z = {
    "q025": -1.959963984540054,
    "q16": -0.994457883209753,
    "q50": 0.0,
    "q84": 0.994457883209753,
    "q975": 1.959963984540054,
}


class ResBlock2D(nn.Module):
    """Residual 3x3 convolutional block with GroupNorm and SiLU."""

    def __init__(self, channels: int, groups: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class SceneEncoder2D(nn.Module):
    """Orientation-preserving 2D CNN over 11x11x9 physical telescope scene stamps.

    Input channels (all blind to target flux):
      0-4: aperture mask, background mask, collateral pixels, high-pass flat, CCD strap mask
      5-6: exact sub-pixel 2D target TESS PRF, log1p(50 * 2D Gaia neighbor flux map)
      7-8: sub-pixel CoordConv grids (dx - ph_x / 5, dy - ph_y / 5)
    """

    def __init__(self, out_dim: int = 128, dropout: float = 0.14) -> None:
        super().__init__()
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 11),
            torch.linspace(-1.0, 1.0, 11),
            indexing="ij",
        )
        self.register_buffer("grid_x", xx.unsqueeze(0).unsqueeze(0))
        self.register_buffer("grid_y", yy.unsqueeze(0).unsqueeze(0))

        self.net = nn.Sequential(
            nn.Conv2d(9, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            ResBlock2D(32),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),  # 11x11 -> 6x6
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Dropout2d(0.15),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),  # 6x6 -> 3x3
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Flatten(),  # 64 * 3 * 3 = 576 (orientation-preserving)
            nn.Linear(64 * 3 * 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        stamps_det5: torch.Tensor,
        stamps_scene2: torch.Tensor,
        subpixel_phase: torch.Tensor,
    ) -> torch.Tensor:
        batch = stamps_det5.shape[0]
        dx = self.grid_x.expand(batch, -1, -1, -1) - (subpixel_phase[:, 0].view(batch, 1, 1, 1) / 5.0)
        dy = self.grid_y.expand(batch, -1, -1, -1) - (subpixel_phase[:, 1].view(batch, 1, 1, 1) / 5.0)
        stamps_9 = torch.cat([stamps_det5, stamps_scene2, dx, dy], dim=1)
        return self.net(stamps_9)


class PhysicsDecomposedHead(nn.Module):
    """5-term physical calibration shift (multiplicative + sky + crowding + capture + strap)."""

    def __init__(self, hidden_dim: int, n_terms: int = 5) -> None:
        super().__init__()
        if n_terms not in (3, 5):
            raise ValueError(f"n_terms must be 3 or 5, got {n_terms}")
        self.n_terms = n_terms
        self.h_mult = nn.Linear(hidden_dim, 1)
        self.h_sky = nn.Linear(hidden_dim, 1)
        self.h_crowd = nn.Linear(hidden_dim, 1)
        if n_terms == 5:
            self.h_cap = nn.Linear(hidden_dim, 1)
            self.h_strap = nn.Linear(hidden_dim, 1)

    def forward(self, h: torch.Tensor, phys_scales: torch.Tensor) -> torch.Tensor:
        out = (
            self.h_mult(h).squeeze(-1)
            + 5.0 * torch.tanh(self.h_sky(h).squeeze(-1) / 5.0) * phys_scales[:, 0]
            + 10.0 * torch.tanh(self.h_crowd(h).squeeze(-1) / 10.0) * phys_scales[:, 1]
        )
        if self.n_terms == 5:
            out = (
                out
                + 10.0 * torch.tanh(self.h_cap(h).squeeze(-1) / 10.0) * phys_scales[:, 2]
                + 10.0 * torch.tanh(self.h_strap(h).squeeze(-1) / 10.0) * phys_scales[:, 3]
            )
        return out


class StitchCNF(nn.Module):
    """STITCH Conditional Normalizing Flow with 2D Physical Telescope Scene conditioning."""

    def __init__(
        self,
        n_cont: int,
        width: int = 512,
        blocks: int = 4,
        dropout: float = 0.14,
        flow_context: int = 64,
        transforms: int = 3,
        bins: int = 8,
        residual_scale: float = 1.5,
    ) -> None:
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.scene_cnn = SceneEncoder2D(out_dim=128, dropout=dropout)

        # Categorical detector & sector embeddings
        self.e_cam = nn.Embedding(5, 4)
        self.e_ccd = nn.Embedding(5, 4)
        self.e_det = nn.Embedding(17, 12)
        self.e_sec = nn.Embedding(120, 16)
        self.e_pm = nn.Embedding(5, 4)

        d_in = n_cont + 4 + 4 + 12 + 16 + 4 + 128
        self.inp = nn.Linear(d_in, width)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(width),
                    nn.Linear(width, 2 * width),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(2 * width, width),
                )
                for _ in range(blocks)
            ]
        )
        self.norm = nn.LayerNorm(width)
        self.phys_head = PhysicsDecomposedHead(width, n_terms=5)

        self.flow_proj = nn.Sequential(
            nn.Linear(width + 4, flow_context),
            nn.LayerNorm(flow_context),
            nn.SiLU(),
        )
        self.flow = zuko.flows.NSF(
            features=1,
            context=flow_context,
            transforms=transforms,
            bins=bins,
            hidden_features=(128, 128),
        )

    def encode(
        self,
        x_cont: torch.Tensor,
        cats: torch.Tensor,
        phys_scales: torch.Tensor,
        stamps_det5: torch.Tensor,
        stamps_scene2: torch.Tensor,
        subpixel_phase: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return trunk representation ``h`` and exact conditional median ``mu_phys``."""
        z_img = self.scene_cnn(stamps_det5, stamps_scene2, subpixel_phase)
        emb = torch.cat(
            [
                self.e_cam(cats[:, 0]),
                self.e_ccd(cats[:, 1]),
                self.e_det(cats[:, 2]),
                self.e_sec(cats[:, 3]),
                self.e_pm(cats[:, 4]),
            ],
            dim=1,
        )
        h = self.inp(torch.cat([x_cont, emb, z_img], dim=1))
        for block in self.blocks:
            h = h + block(h)
        h = self.norm(h)
        mu = self.phys_head(h, phys_scales)
        return h, mu

    def flow_log_prob(
        self,
        h: torch.Tensor,
        phys_scales: torch.Tensor,
        mu: torch.Tensor,
        y: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate exact conditional log-density ``log p(y | x)`` and knot offset ``b0``."""
        ctx = self.flow_proj(torch.cat([h, phys_scales], dim=1))
        dist = self.flow(ctx)
        z0 = torch.zeros((h.shape[0], 1), device=h.device, dtype=h.dtype)
        b0 = dist.transform.inv(z0)
        u = ((y - mu) / self.residual_scale).unsqueeze(-1) + b0
        log_p = dist.log_prob(u) - math.log(self.residual_scale)
        return log_p, b0.squeeze(-1)

    @torch.no_grad()
    def predict_quantiles(
        self,
        x_cont: torch.Tensor,
        cats: torch.Tensor,
        phys_scales: torch.Tensor,
        stamps_det5: torch.Tensor,
        stamps_scene2: torch.Tensor,
        subpixel_phase: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute exact non-Gaussian posterior quantiles, 68% half-width, skewness, and tail ratio."""
        h, mu = self.encode(x_cont, cats, phys_scales, stamps_det5, stamps_scene2, subpixel_phase)
        ctx = self.flow_proj(torch.cat([h, phys_scales], dim=1))
        dist = self.flow(ctx)
        batch = h.shape[0]
        b0 = dist.transform.inv(torch.zeros((batch, 1), device=h.device, dtype=h.dtype)).squeeze(-1)

        out: Dict[str, torch.Tensor] = {}
        for name, z_val in QUANTILE_Z.items():
            if z_val == 0.0:
                out[name] = mu
            else:
                zt = torch.full((batch, 1), z_val, device=h.device, dtype=h.dtype)
                out[name] = mu + self.residual_scale * (dist.transform.inv(zt).squeeze(-1) - b0)

        w68 = torch.clamp(out["q84"] - out["q16"], min=1e-6)
        out["sigma_68"] = 0.5 * w68
        out["skewness"] = (out["q84"] + out["q16"] - 2.0 * out["q50"]) / w68
        out["tail_ratio"] = (out["q975"] - out["q025"]) / w68
        return out

    @torch.no_grad()
    def sample(
        self,
        x_cont: torch.Tensor,
        cats: torch.Tensor,
        phys_scales: torch.Tensor,
        stamps_det5: torch.Tensor,
        stamps_scene2: torch.Tensor,
        subpixel_phase: torch.Tensor,
        n_samples: int = 200,
    ) -> torch.Tensor:
        """Draw exact posterior samples of shape ``(n_samples, batch)`` from ``p(y | x)``."""
        h, mu = self.encode(x_cont, cats, phys_scales, stamps_det5, stamps_scene2, subpixel_phase)
        ctx = self.flow_proj(torch.cat([h, phys_scales], dim=1))
        dist = self.flow(ctx)
        batch = h.shape[0]
        b0 = dist.transform.inv(torch.zeros((batch, 1), device=h.device, dtype=h.dtype)).squeeze(-1)
        z = torch.randn((n_samples, batch, 1), device=h.device, dtype=h.dtype)
        # zuko inverse supports leading sample dimensions broadcast against batch context
        raw = dist.transform.inv(z).squeeze(-1)
        return mu.unsqueeze(0) + self.residual_scale * (raw - b0.unsqueeze(0))


def pseudo_huber(residual: torch.Tensor, delta: float = 0.5) -> torch.Tensor:
    return (delta ** 2) * (torch.sqrt(1.0 + (residual / delta) ** 2) - 1.0)


def joint_cnf_loss(
    model: StitchCNF,
    x_cont: torch.Tensor,
    cats: torch.Tensor,
    phys_scales: torch.Tensor,
    stamps_det5: torch.Tensor,
    stamps_scene2: torch.Tensor,
    subpixel_phase: torch.Tensor,
    y_all: torch.Tensor,
    batch_size: int,
    k_partners: int,
    w_nll: float = 0.25,
    w_pair: float = 2.0,
    w_center: float = 0.01,
    delta: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Joint Gaia-anchored CNF NLL + within-star pairwise consistency on exact median y_50."""
    h_all, mu_all = model.encode(x_cont, cats, phys_scales, stamps_det5, stamps_scene2, subpixel_phase)
    hi, pi, mui, yi = h_all[:batch_size], phys_scales[:batch_size], mu_all[:batch_size], y_all[:batch_size]

    log_p, b0 = model.flow_log_prob(hi, pi, mui, yi)
    loss_nll = -log_p.mean()
    loss_cen = b0.pow(2).mean()

    loss_pair = torch.zeros((), device=x_cont.device, dtype=x_cont.dtype)
    for k in range(k_partners):
        mup = mu_all[(k + 1) * batch_size : (k + 2) * batch_size]
        yp = y_all[(k + 1) * batch_size : (k + 2) * batch_size]
        loss_pair = loss_pair + pseudo_huber((mui - mup) - (yi - yp), delta=delta).mean()
    loss_pair = loss_pair / max(k_partners, 1)

    total = w_nll * loss_nll + w_pair * loss_pair + w_center * loss_cen
    return total, loss_nll, loss_pair


class StitchCNFTabular(nn.Module):
    """All-sky STITCH Conditional Normalizing Flow (tabular physics+Fourier encoder -> median-anchored 1D NSF)."""

    def __init__(
        self,
        n_cont: int,
        width: int = 512,
        blocks: int = 4,
        dropout: float = 0.14,
        flow_context: int = 64,
        transforms: int = 3,
        bins: int = 8,
        residual_scale: float = 1.5,
    ) -> None:
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.e_cam = nn.Embedding(5, 4)
        self.e_ccd = nn.Embedding(5, 4)
        self.e_det = nn.Embedding(17, 12)
        self.e_sec = nn.Embedding(120, 16)

        d_in = n_cont + 4 + 4 + 12 + 16
        self.inp = nn.Linear(d_in, width)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(width),
                    nn.Linear(width, 2 * width),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(2 * width, width),
                )
                for _ in range(blocks)
            ]
        )
        self.norm = nn.LayerNorm(width)
        self.phys_head = PhysicsDecomposedHead(width, n_terms=5)
        self.flow_proj = nn.Sequential(
            nn.Linear(width + 4, flow_context),
            nn.LayerNorm(flow_context),
            nn.SiLU(),
        )
        self.flow = zuko.flows.NSF(
            features=1,
            context=flow_context,
            transforms=transforms,
            bins=bins,
            hidden_features=(128, 128),
        )

    def encode(
        self,
        x_cont: torch.Tensor,
        cats: torch.Tensor,
        phys_scales: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = torch.cat(
            [
                self.e_cam(cats[:, 0]),
                self.e_ccd(cats[:, 1]),
                self.e_det(cats[:, 2]),
                self.e_sec(cats[:, 3]),
            ],
            dim=1,
        )
        h = self.inp(torch.cat([x_cont, emb], dim=1))
        for block in self.blocks:
            h = h + block(h)
        h = self.norm(h)
        return h, self.phys_head(h, phys_scales)

    def flow_log_prob(
        self,
        h: torch.Tensor,
        phys_scales: torch.Tensor,
        mu: torch.Tensor,
        y: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ctx = self.flow_proj(torch.cat([h, phys_scales], dim=1))
        dist = self.flow(ctx)
        z0 = torch.zeros((h.shape[0], 1), device=h.device, dtype=h.dtype)
        b0 = dist.transform.inv(z0)
        u = ((y - mu) / self.residual_scale).unsqueeze(-1) + b0
        return dist.log_prob(u) - math.log(self.residual_scale), b0.squeeze(-1)

    @torch.no_grad()
    def predict_quantiles(
        self,
        x_cont: torch.Tensor,
        cats: torch.Tensor,
        phys_scales: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        h, mu = self.encode(x_cont, cats, phys_scales)
        ctx = self.flow_proj(torch.cat([h, phys_scales], dim=1))
        dist = self.flow(ctx)
        batch = h.shape[0]
        b0 = dist.transform.inv(torch.zeros((batch, 1), device=h.device, dtype=h.dtype)).squeeze(-1)
        out: Dict[str, torch.Tensor] = {}
        for name, z_val in QUANTILE_Z.items():
            if z_val == 0.0:
                out[name] = mu
            else:
                zt = torch.full((batch, 1), z_val, device=h.device, dtype=h.dtype)
                out[name] = mu + self.residual_scale * (dist.transform.inv(zt).squeeze(-1) - b0)
        w68 = torch.clamp(out["q84"] - out["q16"], min=1e-6)
        out["sigma_68"] = 0.5 * w68
        out["skewness"] = (out["q84"] + out["q16"] - 2.0 * out["q50"]) / w68
        out["tail_ratio"] = (out["q975"] - out["q025"]) / w68
        return out

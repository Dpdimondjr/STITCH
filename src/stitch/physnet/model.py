"""Physics-structured tabular and 2D-scene calibration models (PhysNet & SceneStampNet).

Used in:
* ``Unified STITCH v4`` (ecliptic-pole benchmark: 0.2773% qualified / 0.2704% all-sector step)
* ``LD-PhysNet v2`` (normal-field ~90% TESS sky: 0.3680% screened / 0.3706% all-visit step)

All models are strictly blind to target-star flux and preserve the Gaia RP flux anchor.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

from ..cnf.scene_flow import PhysicsDecomposedHead, SceneEncoder2D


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


class PhysNet(nn.Module):
    """Tabular physics-structured residual network (3-head or 5-head decomposition)."""

    def __init__(
        self,
        n_cont: int,
        width: int = 512,
        blocks: int = 4,
        dropout: float = 0.14,
        n_phys_heads: int = 5,
    ) -> None:
        super().__init__()
        self.e_cam = nn.Embedding(5, 4)
        self.e_ccd = nn.Embedding(5, 4)
        self.e_det = nn.Embedding(17, 12)
        self.e_sec = nn.Embedding(120, 16)
        self.e_pm = nn.Embedding(5, 4)

        d_in = n_cont + 4 + 4 + 12 + 16 + 4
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
        self.phys_head = PhysicsDecomposedHead(width, n_terms=n_phys_heads)

    def forward(self, x_cont: torch.Tensor, cats: torch.Tensor, phys_scales: torch.Tensor) -> torch.Tensor:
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
        h = self.inp(torch.cat([x_cont, emb], dim=1))
        for block in self.blocks:
            h = h + block(h)
        return self.phys_head(self.norm(h), phys_scales)


class SceneStampNet(nn.Module):
    """9-channel 2D Physical Telescope Scene CNN + 5-head physics network (SCNN3_SCENE)."""

    def __init__(
        self,
        n_cont: int,
        width: int = 512,
        blocks: int = 4,
        dropout: float = 0.14,
    ) -> None:
        super().__init__()
        self.scene_cnn = SceneEncoder2D(out_dim=128, dropout=dropout)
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

    def forward(
        self,
        x_cont: torch.Tensor,
        cats: torch.Tensor,
        phys_scales: torch.Tensor,
        stamps_det5: torch.Tensor,
        stamps_scene2: torch.Tensor,
        subpixel_phase: torch.Tensor,
    ) -> torch.Tensor:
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
        return self.phys_head(self.norm(h), phys_scales)

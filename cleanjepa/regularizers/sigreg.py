"""Sketched Isotropic Gaussian Regularization (SIGReg) from LeJEPA / LeWM.

Projects embeddings onto random unit directions and tests each 1D marginal against N(0, 1)
using the Epps-Pulley characteristic-function statistic.

For patch-token embeddings (B, T, N, D), SIGReg MUST measure spread across images (B),
never pooled across (B * N): pooling across spatial positions lets static background textures
satisfy the Gaussian test while collapsing across images.
"""

from __future__ import annotations

import torch
from torch import nn


class SIGReg(nn.Module):
    """Single-GPU Sketched Isotropic Gaussian Regularizer.

    Args:
        knots: Number of quadrature points on [0, 3] for the Epps-Pulley integral.
        num_proj: Number of random 1D unit projections per forward pass.
        token_mode: How to handle 4D token tensors (B, T, N, D):
            - "framemean": average over N tokens first -> (T, B, D), matching CLS SIGReg strength
              while allowing static background tokens to stay still.
            - "per_position": apply SIGReg independently per spatial position -> (T * N, B, D).
    """

    def __init__(self, knots: int = 17, num_proj: int = 1024, token_mode: str = "framemean"):
        super().__init__()
        if token_mode not in ("framemean", "per_position"):
            raise ValueError(f"Unsupported token_mode={token_mode!r}")
        self.num_proj = num_proj
        self.token_mode = token_mode

        t = torch.linspace(0.0, 3.0, knots, dtype=torch.float32)
        dt = 3.0 / (knots - 1)
        weights = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        phi = torch.exp(-t.square() / 2.0)

        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", weights * phi)

    def _epps_pulley(self, x: torch.Tensor) -> torch.Tensor:
        """x: (G, B, D) where B is the sample (batch) axis."""
        x = x.float()
        proj_dirs = torch.randn(x.size(-1), self.num_proj, device=x.device, dtype=x.dtype)
        proj_dirs = proj_dirs / proj_dirs.norm(p=2, dim=0, keepdim=True).clamp_min(1e-12)

        # (G, B, num_proj, knots)
        x_t = (x @ proj_dirs).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(dim=-3) - self.phi).square() + x_t.sin().mean(dim=-3).square()
        statistic = (err @ self.weights) * x.size(-2)
        return statistic.mean()

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        """Accepts (B, D), (B, T, D), or (B, T, N, D)."""
        if emb.ndim == 2:
            return self._epps_pulley(emb.unsqueeze(0))
        if emb.ndim == 3:
            return self._epps_pulley(emb.transpose(0, 1))
        if emb.ndim == 4:
            B, T, N, D = emb.shape
            if self.token_mode == "framemean":
                return self._epps_pulley(emb.mean(dim=2).transpose(0, 1))
            return self._epps_pulley(emb.permute(1, 2, 0, 3).reshape(T * N, B, D))
        raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(emb.shape)}")

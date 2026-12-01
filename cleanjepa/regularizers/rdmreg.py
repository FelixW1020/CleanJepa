"""Rectified Distribution Matching Regularization (RDMReg) from Rectified LpJEPA / LpWM.

Matches non-negative embeddings to a rectified generalized Gaussian, ReLU(mu + GN_p(0, sigma)), with
the sliced 2-Wasserstein distance: project embeddings and fresh target samples onto the same random
unit directions, sort each along the batch, and average the squared differences.

The defaults follow LpWM: p = 1 and mu = 0 (rectified Laplace), with sigma chosen so that GN_p has
unit variance before rectification (sqrt(1/2) for p = 1).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from cleanjepa.accel import disable_autocast


class RDMReg(nn.Module):
    """Sliced 2-Wasserstein regularizer toward a rectified generalized Gaussian.

    Args:
        p: Shape of GN_p, with density proportional to exp(-|x|^p / (p * sigma^p)). p = 1 is Laplace
            and p = 2 is Gaussian.
        mu: Mean shift before rectification; more negative values give sparser codes.
        sigma: Scale of GN_p. None selects unit variance before rectification.
        num_proj: Number of random unit projections per step. Patch tokens need memory proportional
            to B * T * N * num_proj, so lower it for large token grids.
    """

    def __init__(self, p: float = 1.0, mu: float = 0.0, sigma: float | None = None, num_proj: int = 8192):
        super().__init__()
        if p <= 0 or (sigma is not None and sigma <= 0):
            raise ValueError(f"p and sigma must be positive, got p={p}, sigma={sigma}")
        self.p = p
        self.mu = mu
        self.sigma = sigma if sigma is not None else math.sqrt(math.gamma(1 / p) / math.gamma(3 / p)) / p ** (1 / p)
        self.num_proj = num_proj

    @torch.no_grad()
    def sample_target(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        """Draw FP32 samples of the given shape from ReLU(mu + GN_p(0, sigma))."""
        # If G ~ Gamma(1/p, 1), then sigma * (p * G)^(1/p) with a random sign follows GN_p(0, sigma).
        concentration = torch.full(shape, 1.0 / self.p, device=device)
        gamma = torch.distributions.Gamma(concentration, torch.ones_like(concentration)).sample()
        sign = torch.randint(0, 2, shape, device=device) * 2 - 1
        return torch.relu(self.mu + sign * self.sigma * (self.p * gamma).pow(1.0 / self.p))

    def _match(self, z: torch.Tensor) -> torch.Tensor:
        """z: (G, B, D) -> scalar. Each of the G groups is matched on its own across the batch B."""
        proj = torch.randn(z.size(-1), self.num_proj, device=z.device)
        proj = proj / proj.norm(p=2, dim=0, keepdim=True).clamp_min(1e-12)
        # (G, B, num_proj), sorted along B to pair empirical quantiles.
        z_sorted = (z @ proj).sort(dim=1).values
        target_sorted = (self.sample_target(tuple(z.shape), z.device) @ proj).sort(dim=1).values
        return (z_sorted - target_sorted).square().mean()

    def forward(self, emb: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Accepts non-negative (B, D), (B, T, D), or (B, T, N, D). Computed in FP32, even under AMP."""
        with disable_autocast(emb.device):
            return self._forward_fp32(emb.float())

    def _forward_fp32(self, emb: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """emb: FP32 (B, D), (B, T, D), or (B, T, N, D) -> scalar loss and stats."""
        if not 2 <= emb.ndim <= 4:
            raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(emb.shape)}")
        # Match each frame and patch separately across B. Averaging tokens first would change their
        # distribution, and pooling B * N would let static backgrounds hide collapse across images.
        B, D = emb.size(0), emb.size(-1)
        groups = emb.reshape(B, -1, D).transpose(0, 1)  # (G, B, D), where G = 1, T, or T * N
        return self._match(groups), {"rdm_active_frac": (emb.detach() > 0).float().mean()}

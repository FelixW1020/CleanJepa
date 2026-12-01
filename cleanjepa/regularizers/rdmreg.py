"""Rectified Distribution Matching Regularization (RDMReg) for sparse non-negative JEPAs (LpWM / Rectified LpJEPA).

Matches non-negative embeddings z = ReLU(s) to a Rectified Gaussian target max(0, X + mu)
where X ~ N(0, I_D), using sliced 1D characteristic-function matching (Epps-Pulley) against
Monte-Carlo reference samples from the target distribution.
"""

from __future__ import annotations

import torch
from torch import nn

from cleanjepa.accel import disable_autocast


class RDMReg(nn.Module):
    """Sliced characteristic-function regularizer toward a Rectified Gaussian target.

    Args:
        shift: Mean shift mu before rectification; more negative -> sparser codes.
        knots: Number of quadrature points on [0, 3].
        num_proj: Number of random 1D unit projections per step.
    """

    def __init__(self, shift: float = -0.5, knots: int = 17, num_proj: int = 1024):
        super().__init__()
        self.shift = shift
        self.num_proj = num_proj

        t = torch.linspace(0.0, 3.0, knots, dtype=torch.float32)
        dt = 3.0 / (knots - 1)
        weights = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)

        self.register_buffer("t", t)
        self.register_buffer("weights", weights * window)

    def _match(self, z: torch.Tensor) -> torch.Tensor:
        """z: (G, B, D) non-negative embeddings."""
        z = z.float()
        G, B, D = z.shape
        proj = torch.randn(D, self.num_proj, device=z.device, dtype=z.dtype)
        proj = proj / proj.norm(p=2, dim=0, keepdim=True).clamp_min(1e-12)

        # Target samples from Rectified Gaussian: max(0, N(shift, 1))
        ref = torch.relu(torch.randn(G, B, D, device=z.device, dtype=z.dtype) + self.shift)

        z_t = (z @ proj).unsqueeze(-1) * self.t
        ref_t = (ref @ proj).unsqueeze(-1) * self.t

        cos_err = (z_t.cos().mean(dim=-3) - ref_t.cos().mean(dim=-3)).square()
        sin_err = (z_t.sin().mean(dim=-3) - ref_t.sin().mean(dim=-3)).square()
        return ((cos_err + sin_err) @ self.weights).mean() * B

    def forward(self, emb: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Accepts non-negative (B, D), (B, T, D), or (B, T, N, D). Computed in FP32, even under AMP."""
        with disable_autocast(emb.device):
            return self._forward_fp32(emb.float())

    def _forward_fp32(self, emb: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """emb: FP32 (B, D), (B, T, D), or (B, T, N, D) -> scalar loss and stats."""
        if emb.ndim == 2:
            x = emb.unsqueeze(0)
        elif emb.ndim == 3:
            x = emb.transpose(0, 1)
        elif emb.ndim == 4:
            x = emb.mean(dim=2).transpose(0, 1)
        else:
            raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(emb.shape)}")

        loss = self._match(x)
        active_frac = (emb.detach() > 0).float().mean()
        return loss, {"rdm_active_frac": active_frac}

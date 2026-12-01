"""VICReg variance + covariance anti-collapse regularizer."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa.accel import disable_autocast


class VICReg(nn.Module):
    """Variance-Covariance regularization across the batch dimension.

    Args:
        std_weight: Weight on the per-dimension std hinge loss.
        cov_weight: Weight on the off-diagonal covariance penalty.
        target_std: Target standard deviation per feature dimension.
        eps: Numerical stability constant for sqrt.
    """

    def __init__(
        self,
        std_weight: float = 25.0,
        cov_weight: float = 1.0,
        target_std: float = 1.0,
        eps: float = 1e-4,
    ):
        super().__init__()
        self.std_weight = std_weight
        self.cov_weight = cov_weight
        self.target_std = target_std
        self.eps = eps

    def forward(self, emb: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Accepts (B, D), (B, T, D), or (B, T, N, D). Computes FP32 stats across B, even under AMP."""
        with disable_autocast(emb.device):
            return self._forward_fp32(emb.float())

    def _forward_fp32(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """x: FP32 (B, D), (B, T, D), or (B, T, N, D) -> scalar loss and stats."""
        if x.ndim == 4:
            x = x.mean(dim=2)  # (B, T, D)
        if x.ndim == 2:
            x = x.unsqueeze(1)  # (B, 1, D)

        B, T, D = x.shape
        x = x - x.mean(dim=0, keepdim=True)

        std = torch.sqrt(x.var(dim=0, unbiased=False) + self.eps)  # (T, D)
        std_loss = F.relu(self.target_std - std).mean()

        # Off-diagonal covariance averaged over T
        cov = torch.einsum("btd,bte->tde", x, x) / max(B - 1, 1)
        eye = torch.eye(D, device=x.device, dtype=x.dtype).unsqueeze(0)
        cov_loss = (cov * (1.0 - eye)).pow(2).sum(dim=(-1, -2)).mean() / D

        loss = self.std_weight * std_loss + self.cov_weight * cov_loss
        return loss, {"vicreg_std": std_loss.detach(), "vicreg_cov": cov_loss.detach()}

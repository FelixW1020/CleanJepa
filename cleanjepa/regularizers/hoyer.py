"""Scale-invariant block-sparse temporal change regularizer (Hoyer L1/L2 ratio).

Applied to temporal latent differences delta = s_{t+1} - s_t:
  - Strictly invariant to scaling delta -> a * delta (immune to static collapse).
  - Breaks SIGReg's O(D) rotational symmetry by concentrating temporal changes into fewer blocks
    or fewer spatial tokens.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class HoyerChangeReg(nn.Module):
    """Normalized Hoyer L1/L2 sparsity regularizer on temporal differences.

    For 3D CLS differences (B, T, D), splits D into `num_blocks` blocks of size D // num_blocks.
    For 4D token differences (B, T, N, D), treats each of the N tokens as a block.

    Returns:
        loss: Normalized (ratio - 1) / (sqrt(K) - 1) in [0, 1].
        stats: Dict with `hoyer_eff_blocks` = mean(ratio^2) in [1, K].
    """

    def __init__(self, num_blocks: int = 16, eps: float = 1e-6):
        super().__init__()
        if num_blocks < 2:
            raise ValueError(f"num_blocks must be >= 2, got {num_blocks}")
        self.num_blocks = num_blocks
        self.eps = eps

    def forward(self, delta: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = delta.float()
        if x.ndim == 3:
            B, T, D = x.shape
            if D % self.num_blocks != 0:
                raise ValueError(f"embed_dim {D} is not divisible by num_blocks {self.num_blocks}")
            K = self.num_blocks
            blk_sq = x.reshape(B, T, K, D // K).pow(2).sum(dim=-1) + self.eps
        elif x.ndim == 4:
            K = x.size(2)
            if K < 2:
                raise ValueError(f"Need at least 2 tokens for token Hoyer sparsity, got {K}")
            blk_sq = x.pow(2).sum(dim=-1) + self.eps
        else:
            raise ValueError(f"Expected 3D (B, T, D) or 4D (B, T, N, D), got {tuple(x.shape)}")

        blk_norm = blk_sq.sqrt()
        tot_norm = blk_sq.sum(dim=-1).sqrt()  # Cauchy-Schwarz guarantees ratio in [1, sqrt(K)]
        ratio = blk_norm.sum(dim=-1) / tot_norm
        loss = ((ratio - 1.0) / (math.sqrt(K) - 1.0)).mean()
        return loss, {"hoyer_eff_blocks": ratio.pow(2).mean().detach()}

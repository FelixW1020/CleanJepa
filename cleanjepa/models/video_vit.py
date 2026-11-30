"""Minimal 3D tubelet Vision Transformer encoder for Video-JEPA (V-JEPA)."""

from __future__ import annotations

import torch
from torch import nn

from cleanjepa.models.vit import TransformerBlock


class VideoViTEncoder(nn.Module):
    """Spatiotemporal ViT encoder using 3D tubelet patchification (V-JEPA style).

    Args:
        num_frames: Input video clip length T (must be divisible by tubelet_size).
        img_size: Spatial height/width (square, divisible by patch_size).
        patch_size: Spatial patch size.
        tubelet_size: Temporal patch (tubelet) size.
        in_chans: Input channels (default 3).
        embed_dim: Token embedding dimension.
        depth: Number of Transformer blocks.
        heads: Number of attention heads.
        mlp_ratio: FFN expansion ratio.
        dropout: Attention & MLP dropout.
    """

    def __init__(
        self,
        num_frames: int = 8,
        img_size: int = 56,
        patch_size: int = 7,
        tubelet_size: int = 2,
        in_chans: int = 3,
        embed_dim: int = 192,
        depth: int = 6,
        heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if num_frames % tubelet_size != 0:
            raise ValueError(f"num_frames {num_frames} must be divisible by tubelet_size {tubelet_size}")
        if img_size % patch_size != 0:
            raise ValueError(f"img_size {img_size} must be divisible by patch_size {patch_size}")

        self.t_grid = num_frames // tubelet_size
        self.h_grid = img_size // patch_size
        self.w_grid = img_size // patch_size
        self.num_tokens = self.t_grid * self.h_grid * self.w_grid
        self.embed_dim = embed_dim

        self.tubelet_embed = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, embed_dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, heads, mlp_ratio, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(
        self,
        video: torch.Tensor,
        mask_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode video clips of shape (B, C, T, H, W) -> (B, M, D).

        Args:
            video: (B, C, T, H, W) tensor.
            mask_indices: Optional (B, M) indices of visible 3D tubelet tokens to keep.
        """
        x = self.tubelet_embed(video).flatten(2).transpose(1, 2)  # (B, N, D)
        x = x + self.pos_embed

        if mask_indices is not None:
            idx = mask_indices.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            x = torch.gather(x, dim=1, index=idx)

        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

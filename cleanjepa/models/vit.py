"""Minimal pure-PyTorch Vision Transformer encoder for JEPA models."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def pool_patch_tokens(tokens: torch.Tensor, pool: int) -> torch.Tensor:
    """Average-pool a square grid of patch tokens: (B, N, D) -> (B, N / pool^2, D)."""
    if pool == 1:
        return tokens
    B, N, D = tokens.shape
    g = math.isqrt(N)
    # avg_pool2d would silently drop the rows and columns that do not fit.
    if pool < 1 or g * g != N or g % pool != 0:
        raise ValueError(f"Cannot pool {N} tokens by {pool}: need a full square grid with a side divisible by pool")
    grid = tokens.transpose(1, 2).reshape(B, D, g, g)
    return F.avg_pool2d(grid, kernel_size=pool, stride=pool).flatten(2).transpose(1, 2)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"embed_dim {dim} must be divisible by heads {heads}")
        self.heads = heads
        self.dim_head = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.drop = dropout

        hidden = int(dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.heads, self.dim_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        drop = self.drop if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=drop)
        x = x + self.proj(attn.transpose(1, 2).reshape(B, N, D))
        x = x + self.mlp(self.norm2(x))
        return x


class ViTEncoder(nn.Module):
    """Standard ViT encoder supporting CLS or spatial patch token outputs.

    Args:
        img_size: Input image height/width (square).
        patch_size: Patch size (must divide img_size).
        in_chans: Number of input channels (default 3).
        embed_dim: Token embedding dimension (192 for ViT-Tiny, 384 for ViT-Small).
        depth: Number of Transformer blocks (12 for ViT-Tiny/Small).
        heads: Number of attention heads (3 for ViT-Tiny, 6 for ViT-Small).
        mlp_ratio: FFN expansion ratio.
        dropout: Attention & MLP dropout.
        use_cls_token: Prepend a learned CLS token. I-JEPA's encoder has none, so its recipe sets False;
            then only "patches" and "all" outputs are available.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 14,
        in_chans: int = 3,
        embed_dim: int = 192,
        depth: int = 12,
        heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        use_cls_token: bool = True,
    ):
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size {img_size} must be divisible by patch_size {patch_size}")
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.embed_dim = embed_dim
        self.use_cls_token = use_cls_token
        self.num_prefix = 1 if use_cls_token else 0

        self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if use_cls_token else None
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_prefix + self.num_patches, embed_dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, heads, mlp_ratio, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(
        self,
        pixels: torch.Tensor,
        mask_indices: torch.Tensor | None = None,
        return_tokens: str = "cls",
        pool: int = 1,
    ) -> torch.Tensor:
        """Encode images of shape (B, C, H, W).

        Args:
            pixels: (B, C, H, W) tensor.
            mask_indices: Optional (B, M) indices of patch tokens to keep (for I-JEPA context).
            return_tokens: "cls" -> (B, D), "patches" -> (B, N, D), "all" -> (B, num_prefix + N, D).
            pool: Spatial avg-pooling factor applied to patches when return_tokens == "patches".
        """
        B = pixels.size(0)
        patches = self.patch_embed(pixels).flatten(2).transpose(1, 2)  # (B, N, D)
        patches = patches + self.pos_embed[:, self.num_prefix :]
        if return_tokens == "cls" and not self.use_cls_token:
            raise ValueError('return_tokens="cls" needs use_cls_token=True')

        if mask_indices is not None:
            idx = mask_indices.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            patches = torch.gather(patches, dim=1, index=idx)

        x = patches
        if self.cls_token is not None:
            cls = (self.cls_token + self.pos_embed[:, :1]).expand(B, -1, -1)
            x = torch.cat([cls, patches], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        if return_tokens == "cls":
            return x[:, 0]
        if return_tokens == "all":
            return x
        if return_tokens == "patches":
            return pool_patch_tokens(x[:, self.num_prefix :], pool)
        raise ValueError(f"Unknown return_tokens={return_tokens!r}")

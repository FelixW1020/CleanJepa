"""Masked-token ViT predictor for I-JEPA and V-JEPA.

Papers: "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture"
(I-JEPA, Assran et al., 2023) and "Revisiting Feature Prediction for Learning Visual
Representations from Video" (V-JEPA, Bardes et al., 2024). Both use the same narrow ViT predictor:
the visible context tokens plus one learned mask token per target position go through a
Transformer, and the outputs at the target positions are projected back to the encoder width.
"""

from __future__ import annotations

import torch
from torch import nn

from cleanjepa.models.vit import TransformerBlock


class MaskedPredictor(nn.Module):
    """Predict encoder embeddings at masked token positions from the visible context tokens.

    The token layout is flat (`num_tokens` positions), so the same module serves image patches
    (I-JEPA) and video tubelets (V-JEPA); the masking strategy stays in the recipe.

    Args:
        num_tokens: Number of token positions in the full (unmasked) input, N.
        enc_dim: Encoder embedding width, D.
        pred_dim: Predictor width.
        depth: Number of Transformer blocks.
        heads: Attention heads; must divide `pred_dim`.
    """

    def __init__(self, num_tokens: int, enc_dim: int, pred_dim: int = 192, depth: int = 4, heads: int = 3):
        super().__init__()
        # Parameter names match the recipe classes this replaces, so their checkpoints still load.
        self.in_proj = nn.Linear(enc_dim, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, pred_dim))
        self.blocks = nn.ModuleList([TransformerBlock(pred_dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(pred_dim)
        self.out_proj = nn.Linear(pred_dim, enc_dim)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, ctx_tokens: torch.Tensor, ctx_idx: torch.Tensor, tgt_idx: torch.Tensor) -> torch.Tensor:
        """Predict the target-position embeddings.

        Args:
            ctx_tokens: (B, Mc, D) encoder outputs at the context positions.
            ctx_idx: (B, Mc) int64 token indices in [0, N) of the context tokens.
            tgt_idx: (B, Mt) int64 token indices in [0, N) to predict.

        Returns:
            (B, Mt, D) predicted embeddings, in the order of `tgt_idx`.
        """
        B, M_ctx, _ = ctx_tokens.shape
        D_p = self.pos_embed.size(-1)
        pos = self.pos_embed.expand(B, -1, -1)  # (B, N, D_p)
        ctx_pos = torch.gather(pos, 1, ctx_idx.unsqueeze(-1).expand(-1, -1, D_p))  # (B, Mc, D_p)
        tgt_pos = torch.gather(pos, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, D_p))  # (B, Mt, D_p)
        x = torch.cat([self.in_proj(ctx_tokens) + ctx_pos, self.mask_token + tgt_pos], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.out_proj(self.norm(x[:, M_ctx:]))  # (B, Mt, D)

"""Minimal single-file Image-JEPA (I-JEPA) training recipe with EMA target encoder.

Demonstrates masked latent prediction on patch tokens without pixel reconstruction.
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cleanjepa import EMAEncoder, ViTEncoder
from cleanjepa.models.vit import TransformerBlock


class MaskedPatchPredictor(nn.Module):
    """Lightweight ViT predictor that maps visible context tokens + target positions -> target embeddings."""

    def __init__(self, num_patches: int, enc_dim: int, pred_dim: int = 192, depth: int = 4, heads: int = 3):
        super().__init__()
        self.in_proj = nn.Linear(enc_dim, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, pred_dim))
        self.blocks = nn.ModuleList([TransformerBlock(pred_dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(pred_dim)
        self.out_proj = nn.Linear(pred_dim, enc_dim)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, ctx_tokens: torch.Tensor, ctx_idx: torch.Tensor, tgt_idx: torch.Tensor) -> torch.Tensor:
        B, M_ctx, _ = ctx_tokens.shape
        M_tgt = tgt_idx.size(1)
        D_p = self.pos_embed.size(-1)

        ctx_pos = torch.gather(self.pos_embed.expand(B, -1, -1), 1, ctx_idx.unsqueeze(-1).expand(-1, -1, D_p))
        tgt_pos = torch.gather(self.pos_embed.expand(B, -1, -1), 1, tgt_idx.unsqueeze(-1).expand(-1, -1, D_p))

        ctx = self.in_proj(ctx_tokens) + ctx_pos
        tgt = self.mask_token.expand(B, M_tgt, -1) + tgt_pos
        x = torch.cat([ctx, tgt], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.out_proj(self.norm(x[:, M_ctx:]))


def sample_masks(batch_size: int, num_patches: int, mask_ratio: float, device: torch.device):
    n_tgt = max(1, int(num_patches * mask_ratio))
    n_ctx = num_patches - n_tgt
    perm = torch.argsort(torch.rand(batch_size, num_patches, device=device), dim=1)
    return perm[:, :n_ctx], perm[:, n_ctx:]


def main() -> None:
    p = argparse.ArgumentParser(description="Minimal I-JEPA with EMA target encoder.")
    p.add_argument("--img-size", type=int, default=56)
    p.add_argument("--patch-size", type=int, default=7)
    p.add_argument("--embed-dim", type=int, default=192)
    p.add_argument("--heads", type=int, default=3)
    p.add_argument("--mask-ratio", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Synthetic image batch for zero-download runnable demo
    images = torch.randn(128, 3, args.img_size, args.img_size)
    loader = DataLoader(TensorDataset(images), batch_size=args.batch_size, shuffle=True, drop_last=True)

    encoder = ViTEncoder(img_size=args.img_size, patch_size=args.patch_size, embed_dim=args.embed_dim, depth=6, heads=args.heads).to(device)
    ema = EMAEncoder(encoder).to(device)
    predictor = MaskedPatchPredictor(encoder.num_patches, args.embed_dim, pred_dim=args.embed_dim, heads=args.heads).to(device)

    opt = torch.optim.AdamW(list(encoder.parameters()) + list(predictor.parameters()), lr=args.lr, weight_decay=1e-2)
    total_steps = args.epochs * len(loader)
    step = 0

    for epoch in range(1, args.epochs + 1):
        for (px,) in loader:
            px = px.to(device)
            ctx_idx, tgt_idx = sample_masks(px.size(0), encoder.num_patches, args.mask_ratio, device)

            with torch.no_grad():
                all_tgt = ema(px, return_tokens="patches")
                all_tgt = F.layer_norm(all_tgt, (all_tgt.size(-1),))
                tgt = torch.gather(all_tgt, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, args.embed_dim))

            ctx = encoder(px, mask_indices=ctx_idx, return_tokens="patches")
            pred = predictor(ctx, ctx_idx, tgt_idx)
            loss = F.smooth_l1_loss(pred, tgt)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            m = EMAEncoder.cosine_momentum(step, total_steps)
            ema.update(encoder, momentum=m)
            step += 1

        print(f"epoch {epoch:02d}/{args.epochs} | loss={loss.item():.4f} momentum={m:.5f}")


if __name__ == "__main__":
    main()

"""Minimal single-file Video-JEPA (V-JEPA) training recipe with 3D spatiotemporal block masking.

Uses 3D tubelet patchification (`VideoViTEncoder`), contiguous 3D spatiotemporal block masks
(constant spatial box across temporal tubelets), and a cosine-scheduled EMA target encoder.
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cleanjepa import EMAEncoder, VideoViTEncoder
from cleanjepa.models.vit import TransformerBlock


class VideoMaskedPredictor(nn.Module):
    """Lightweight ViT predictor mapping visible 3D tubelets + target positions -> target latents."""

    def __init__(self, num_tokens: int, enc_dim: int, pred_dim: int = 192, depth: int = 4, heads: int = 3):
        super().__init__()
        self.in_proj = nn.Linear(enc_dim, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, pred_dim))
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


def sample_3d_block_masks(
    batch_size: int,
    t_grid: int,
    h_grid: int,
    w_grid: int,
    block_h: int,
    block_w: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a 3D spatiotemporal tube mask (same spatial box across all temporal tubelets)."""
    ctx_list, tgt_list = [], []
    for _ in range(batch_size):
        top = int(torch.randint(0, max(1, h_grid - block_h + 1), (1,)).item())
        left = int(torch.randint(0, max(1, w_grid - block_w + 1), (1,)).item())
        mask = torch.zeros(t_grid, h_grid, w_grid, dtype=torch.bool, device=device)
        mask[:, top : top + block_h, left : left + block_w] = True
        flat = mask.reshape(-1)
        tgt_list.append(flat.nonzero(as_tuple=False).squeeze(-1))
        ctx_list.append((~flat).nonzero(as_tuple=False).squeeze(-1))
    return torch.stack(ctx_list, dim=0), torch.stack(tgt_list, dim=0)


def main() -> None:
    p = argparse.ArgumentParser(description="Minimal V-JEPA with 3D spatiotemporal block masking.")
    p.add_argument("--num-frames", type=int, default=8)
    p.add_argument("--tubelet-size", type=int, default=2)
    p.add_argument("--img-size", type=int, default=56)
    p.add_argument("--patch-size", type=int, default=7)
    p.add_argument("--embed-dim", type=int, default=192)
    p.add_argument("--heads", type=int, default=3)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Synthetic video clips (N, C, T, H, W) for zero-download smoke runs
    videos = torch.randn(64, 3, args.num_frames, args.img_size, args.img_size)
    loader = DataLoader(TensorDataset(videos), batch_size=args.batch_size, shuffle=True, drop_last=True)

    encoder = VideoViTEncoder(
        num_frames=args.num_frames,
        img_size=args.img_size,
        patch_size=args.patch_size,
        tubelet_size=args.tubelet_size,
        embed_dim=args.embed_dim,
        depth=args.depth,
        heads=args.heads,
    ).to(device)
    ema = EMAEncoder(encoder).to(device)
    predictor = VideoMaskedPredictor(
        encoder.num_tokens, args.embed_dim, pred_dim=args.embed_dim, heads=args.heads
    ).to(device)

    opt = torch.optim.AdamW(list(encoder.parameters()) + list(predictor.parameters()), lr=args.lr, weight_decay=1e-2)
    total_steps = args.epochs * len(loader)
    block_h = max(1, encoder.h_grid // 2)
    block_w = max(1, encoder.w_grid // 2)
    step = 0

    for epoch in range(1, args.epochs + 1):
        for (vid,) in loader:
            vid = vid.to(device)
            ctx_idx, tgt_idx = sample_3d_block_masks(
                vid.size(0), encoder.t_grid, encoder.h_grid, encoder.w_grid, block_h, block_w, device
            )

            with torch.no_grad():
                all_tgt = F.layer_norm(ema(vid), (args.embed_dim,))
                tgt = torch.gather(all_tgt, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, args.embed_dim))

            ctx = encoder(vid, mask_indices=ctx_idx)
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

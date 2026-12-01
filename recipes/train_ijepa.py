"""Minimal single-file Image-JEPA (I-JEPA) training recipe with 2D block masking & EMA target encoder.

Demonstrates masked latent prediction on contiguous 2D spatial target blocks without pixel reconstruction.

This is a teaching demo, not a reproduction: it trains on random noise, so its loss and rank say
nothing about learning images. It also differs from the official ViT-H/14 setup:
  - Masks: one square target (about 25% of patches) and all other patches as context, instead of four
    targets (15-20% each) and a separate 85-100% context block with the targets removed.
  - Encoder: includes a CLS token; the official encoder has none.
  - Optimization: no learning-rate or weight-decay schedule, and no resume.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cleanjepa import (
    EMAEncoder,
    ViTEncoder,
    enable_fast_math,
    latent_diagnostics,
    make_adamw,
    maybe_compile,
)
from cleanjepa.models.vit import TransformerBlock


class MaskedPatchPredictor(nn.Module):
    """Lightweight ViT predictor mapping visible context tokens + target positions -> target embeddings."""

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


def sample_2d_block_masks(
    batch_size: int,
    grid_size: int,
    block_h: int,
    block_w: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a contiguous 2D spatial target block per image (I-JEPA style)."""
    ctx_list, tgt_list = [], []
    for _ in range(batch_size):
        top = int(torch.randint(0, max(1, grid_size - block_h + 1), (1,)).item())
        left = int(torch.randint(0, max(1, grid_size - block_w + 1), (1,)).item())
        mask = torch.zeros(grid_size, grid_size, dtype=torch.bool, device=device)
        mask[top : top + block_h, left : left + block_w] = True
        flat = mask.reshape(-1)
        tgt_list.append(flat.nonzero(as_tuple=False).squeeze(-1))
        ctx_list.append((~flat).nonzero(as_tuple=False).squeeze(-1))
    return torch.stack(ctx_list, dim=0), torch.stack(tgt_list, dim=0)


def main() -> None:
    p = argparse.ArgumentParser(description="Minimal I-JEPA with 2D spatial block masking & EMA target encoder.")
    p.add_argument("--img-size", type=int, default=56)
    p.add_argument("--patch-size", type=int, default=7)
    p.add_argument("--embed-dim", type=int, default=192)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=3)
    p.add_argument("--block-scale", type=float, default=0.5, help="Target block side fraction of patch grid.")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    p.add_argument("--compile", choices=["none", "default", "reduce-overhead"], default="none")
    p.add_argument("--save-dir", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    enable_fast_math()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp != "none"
    amp_dtype = torch.bfloat16 if (args.amp == "bf16" or device.type != "cuda") else torch.float16
    use_scaler = args.amp == "fp16" and device.type == "cuda"

    # Synthetic image batch for zero-download runnable demo
    images = torch.randn(128, 3, args.img_size, args.img_size)
    loader = DataLoader(TensorDataset(images), batch_size=args.batch_size, shuffle=True, drop_last=True)

    if len(loader) == 0:
        raise SystemExit(f"--batch-size {args.batch_size} is larger than the dataset ({len(loader.dataset)} samples).")

    encoder = ViTEncoder(
        img_size=args.img_size,
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        depth=args.depth,
        heads=args.heads,
    ).to(device)
    ema = EMAEncoder(encoder).to(device)
    predictor = MaskedPatchPredictor(
        encoder.num_patches, args.embed_dim, pred_dim=args.embed_dim, heads=args.heads
    ).to(device)

    enc_run = maybe_compile(encoder, mode=args.compile)
    pred_run = maybe_compile(predictor, mode=args.compile)

    opt = make_adamw(list(encoder.parameters()) + list(predictor.parameters()), lr=args.lr, weight_decay=1e-2, device=device)
    scaler = (
        torch.amp.GradScaler("cuda")
        if (use_scaler and hasattr(torch.amp, "GradScaler"))
        else (torch.cuda.amp.GradScaler() if use_scaler else None)
    )
    total_steps = args.epochs * len(loader)
    block_side = max(1, min(encoder.grid_size - 1, int(round(encoder.grid_size * args.block_scale))))
    step = 0

    for epoch in range(1, args.epochs + 1):
        for (px,) in loader:
            px = px.to(device, non_blocking=True)
            ctx_idx, tgt_idx = sample_2d_block_masks(px.size(0), encoder.grid_size, block_side, block_side, device)

            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                all_tgt = ema(px, return_tokens="patches")
                all_tgt = F.layer_norm(all_tgt.float(), (all_tgt.size(-1),))
                tgt = torch.gather(all_tgt, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, args.embed_dim))

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                ctx = enc_run(px, mask_indices=ctx_idx, return_tokens="patches")
                pred = pred_run(ctx, ctx_idx, tgt_idx)
                loss = F.smooth_l1_loss(pred.float(), tgt)

            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

            m = EMAEncoder.linear_momentum(step, total_steps, base=0.996)
            ema.update(encoder, momentum=m)
            step += 1

        diag = latent_diagnostics(all_tgt.mean(dim=1))
        print(
            f"epoch {epoch:02d}/{args.epochs} | loss={loss.item():.4f} momentum={m:.5f} "
            f"emb_std={diag['emb_std'].item():.3f} eff_rank={diag['eff_rank'].item():.2f}"
        )
        if args.save_dir:
            out = Path(args.save_dir)
            out.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"encoder": encoder.state_dict(), "predictor": predictor.state_dict(), "args": vars(args), "epoch": epoch},
                out / f"ijepa_epoch_{epoch:02d}.pt",
            )


if __name__ == "__main__":
    main()

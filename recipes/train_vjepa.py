"""Minimal single-file Video-JEPA (V-JEPA) training recipe with 3D spatiotemporal block masking.

Uses 3D tubelet patchification (`VideoViTEncoder`), contiguous 3D spatiotemporal block masks
(constant spatial box across temporal tubelets), and a linearly scheduled EMA target encoder.
Supports both zero-download synthetic clips and HDF5 trajectory datasets (`--data`).

This is a teaching demo, not a reproduction. Without `--data` it trains on random noise, so its loss
and rank say nothing about learning video. It also differs from the official ViT-L/16 setup:
  - Masks: one box (about 25% of each frame), instead of two mask groups (8 blocks at 15% spatial
    scale and 2 blocks at 70%).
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
    VideoViTEncoder,
    enable_fast_math,
    latent_diagnostics,
    make_adamw,
    maybe_compile,
)
from cleanjepa.data import HDF5TrajectoryDataset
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
    p.add_argument("--data", type=str, default=None, help="Optional HDF5 trajectory file (uses synthetic clips if omitted).")
    p.add_argument("--frameskip", type=int, default=2)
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

    if args.data:
        dataset = HDF5TrajectoryDataset(
            args.data, num_steps=args.num_frames, frameskip=args.frameskip, img_size=args.img_size
        )
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=(device.type == "cuda"))
    else:
        # Synthetic video clips (N, C, T, H, W) for zero-download smoke runs
        videos = torch.randn(64, 3, args.num_frames, args.img_size, args.img_size)
        loader = DataLoader(TensorDataset(videos), batch_size=args.batch_size, shuffle=True, drop_last=True)

    if len(loader) == 0:
        raise SystemExit(f"--batch-size {args.batch_size} is larger than the dataset ({len(loader.dataset)} samples).")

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

    enc_run = maybe_compile(encoder, mode=args.compile)
    pred_run = maybe_compile(predictor, mode=args.compile)

    opt = make_adamw(list(encoder.parameters()) + list(predictor.parameters()), lr=args.lr, weight_decay=1e-2, device=device)
    scaler = (
        torch.amp.GradScaler("cuda")
        if (use_scaler and hasattr(torch.amp, "GradScaler"))
        else (torch.cuda.amp.GradScaler() if use_scaler else None)
    )
    total_steps = args.epochs * len(loader)
    block_h = max(1, encoder.h_grid // 2)
    block_w = max(1, encoder.w_grid // 2)
    step = 0

    for epoch in range(1, args.epochs + 1):
        for batch in loader:
            if isinstance(batch, dict):
                # HDF5TrajectoryDataset yields (B, T, C, H, W) -> transpose to (B, C, T, H, W)
                vid = batch["pixels"].permute(0, 2, 1, 3, 4).to(device, non_blocking=True)
            else:
                vid = batch[0].to(device, non_blocking=True)

            ctx_idx, tgt_idx = sample_3d_block_masks(
                vid.size(0), encoder.t_grid, encoder.h_grid, encoder.w_grid, block_h, block_w, device
            )

            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                all_tgt = F.layer_norm(ema(vid).float(), (args.embed_dim,))
                tgt = torch.gather(all_tgt, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, args.embed_dim))

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                ctx = enc_run(vid, mask_indices=ctx_idx)
                pred = pred_run(ctx, ctx_idx, tgt_idx)
                loss = F.l1_loss(pred.float(), tgt)  # The official config uses loss_exp = 1 (L1).

            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

            m = EMAEncoder.linear_momentum(step, total_steps, base=0.998)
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
                out / f"vjepa_epoch_{epoch:02d}.pt",
            )


if __name__ == "__main__":
    main()

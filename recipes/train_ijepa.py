"""Single-file Image-JEPA (I-JEPA) training recipe with multi-block masking and an EMA target encoder.

Follows the official I-JEPA setup (facebookresearch/ijepa, configs/in1k_vith14_ep300.yaml):
  - Masks: per image, 4 target blocks of 15-20% of the patches (aspect ratio 0.75-1.5) and one
    context block of 85-100% (aspect ratio 1) with every target patch removed. Block sizes are shared
    within a batch, positions are not.
  - Encoder without a CLS token; targets are the EMA encoder's layer-normed patch features.
  - Smooth-L1 loss, EMA momentum linear from 0.996 to 1.0.
  - AdamW with linear LR warmup (from 20% of the peak, over the first 13% of steps, as 40 of 300
    epochs) then cosine decay to ~0, and weight decay cosine-increased from 0.04 to 0.4.

Differences from the official code: smaller default model and image size so the demo runs in
minutes, context blocks are trimmed to a common length by a random subset (official: the first k
indices), and one predictor pass covers all 4 target blocks at once (official: one pass per block).

Data: --data reads frames from an HDF5 `pixels` column (e.g. a world-model dataset); without it the
recipe trains on synthetic moving-square frames, which only demonstrates the training loop.

Example:
  python recipes/train_ijepa.py --epochs 10 --save-dir runs/ijepa
  python recipes/train_ijepa.py --data /path/to/pusht_c1.h5 --img-size 224 --patch-size 14 --save-dir runs/ijepa_pusht
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, RandomSampler

from cleanjepa import (
    EMAEncoder,
    ViTEncoder,
    enable_fast_math,
    gpu_normalize_pixels,
    latent_diagnostics,
    make_adamw,
    maybe_compile,
    run_metadata,
)
from cleanjepa.data import SyntheticTrajectoryDataset
from cleanjepa.models.vit import TransformerBlock

RESUME_FREE_ARGS = {"resume", "save_dir", "compile", "num_workers"}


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
        """ctx_tokens: (B, Mc, D_enc); ctx_idx: (B, Mc); tgt_idx: (B, Mt) -> (B, Mt, D_enc)."""
        B, M_ctx, _ = ctx_tokens.shape
        D_p = self.pos_embed.size(-1)
        pos = self.pos_embed.expand(B, -1, -1)
        ctx_pos = torch.gather(pos, 1, ctx_idx.unsqueeze(-1).expand(-1, -1, D_p))
        tgt_pos = torch.gather(pos, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, D_p))
        x = torch.cat([self.in_proj(ctx_tokens) + ctx_pos, self.mask_token + tgt_pos], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.out_proj(self.norm(x[:, M_ctx:]))


def block_size(grid: int, scale: tuple[float, float], aspect: tuple[float, float], gen: torch.Generator) -> tuple[int, int]:
    """Sample a (height, width) block covering `scale` of a grid x grid patch map."""
    s = scale[0] + (scale[1] - scale[0]) * torch.rand(1, generator=gen).item()
    log_a = math.log(aspect[0]) + (math.log(aspect[1]) - math.log(aspect[0])) * torch.rand(1, generator=gen).item()
    area, ratio = s * grid * grid, math.exp(log_a)
    h = min(grid - 1, max(1, round(math.sqrt(area * ratio))))
    w = min(grid - 1, max(1, round(math.sqrt(area / ratio))))
    return h, w


def sample_masks(
    batch: int, grid: int, gen: torch.Generator, num_targets: int = 4, min_keep: int = 10
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return context indices (B, Mc) and concatenated target-block indices (B, num_targets * h * w)."""
    th, tw = block_size(grid, (0.15, 0.2), (0.75, 1.5), gen)
    ch, cw = block_size(grid, (0.85, 1.0), (1.0, 1.0), gen)

    def place(h: int, w: int) -> torch.Tensor:
        top = torch.randint(0, grid - h + 1, (1,), generator=gen).item()
        left = torch.randint(0, grid - w + 1, (1,), generator=gen).item()
        rows = torch.arange(top, top + h).view(-1, 1)
        cols = torch.arange(left, left + w).view(1, -1)
        return (rows * grid + cols).flatten()

    contexts, targets = [], []
    for _ in range(batch):
        for _attempt in range(20):
            tgt = [place(th, tw) for _ in range(num_targets)]
            covered = torch.zeros(grid * grid, dtype=torch.bool)
            covered[torch.cat(tgt)] = True
            ctx_mask = torch.zeros(grid * grid, dtype=torch.bool)
            ctx_mask[place(ch, cw)] = True
            ctx = (ctx_mask & ~covered).nonzero().squeeze(1)
            if len(ctx) >= min_keep:
                break
        contexts.append(ctx)
        targets.append(torch.cat(tgt))
    # Context sizes differ per image; keep a random subset of the smallest size so they stack.
    keep = min(len(c) for c in contexts)
    contexts = [c[torch.randperm(len(c), generator=gen)[:keep]].sort().values for c in contexts]
    return torch.stack(contexts), torch.stack(targets)


class FrameDataset(Dataset):
    """Single uint8 frames (H, W, 3) from an HDF5 `pixels` column."""

    def __init__(self, path: str):
        import h5py
        import hdf5plugin  # noqa: F401

        self.path, self._file = path, None
        with h5py.File(path, "r") as f:
            self.length = len(f["pixels"])

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int) -> torch.Tensor:
        if self._file is None:
            import h5py
            import hdf5plugin  # noqa: F401

            self._file = h5py.File(self.path, "r")
        return torch.from_numpy(self._file["pixels"][i])


class SquareFrames(Dataset):
    """First frames of the synthetic moving-square trajectories, as uint8 (H, W, 3)."""

    def __init__(self, n: int, img_size: int, seed: int):
        self.data = SyntheticTrajectoryDataset(num_samples=n, num_steps=1, img_size=img_size, seed=seed)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: int) -> torch.Tensor:
        return (self.data[i]["pixels"][0] * 255).byte().permute(1, 2, 0)


def schedules(step: int, total: int, args: argparse.Namespace) -> tuple[float, float, float]:
    """(learning rate, weight decay, EMA momentum) at `step` of `total`."""
    warm = max(1, int(args.warmup_frac * total))
    if step < warm:
        lr = args.lr * (0.2 + 0.8 * step / warm)
    else:
        lr = args.lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    progress = step / max(1, total)
    wd = 0.4 - (0.4 - 0.04) * 0.5 * (1 + math.cos(math.pi * progress))
    return lr, wd, EMAEncoder.linear_momentum(step, total, base=0.996)


def main() -> None:
    p = argparse.ArgumentParser(description="I-JEPA with multi-block masking and an EMA target encoder.")
    p.add_argument("--data", type=str, default=None, help="HDF5 file with a `pixels` column (default: synthetic squares).")
    p.add_argument("--img-size", type=int, default=56)
    p.add_argument("--patch-size", type=int, default=7)
    p.add_argument("--embed-dim", type=int, default=192)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=3)
    p.add_argument("--pred-depth", type=int, default=4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup-frac", type=float, default=40 / 300)
    p.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    p.add_argument("--compile", choices=["none", "default", "reduce-overhead"], default="none")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--save-dir", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    enable_fast_math()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp != "none"
    amp_dtype = torch.bfloat16 if (args.amp == "bf16" or device.type != "cuda") else torch.float16
    use_scaler = args.amp == "fp16" and device.type == "cuda"

    dataset = FrameDataset(args.data) if args.data else SquareFrames(2048, args.img_size, args.seed)
    workers = args.num_workers if args.data else 0
    # Reseeded every epoch (below), so a resumed run sees the same batches as an uninterrupted one.
    shuffle_rng = torch.Generator()
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=RandomSampler(dataset, generator=shuffle_rng),
                        drop_last=True, num_workers=workers, generator=torch.Generator())  # fmt: skip
    if len(loader) == 0:
        raise SystemExit(f"--batch-size {args.batch_size} is larger than the dataset ({len(dataset)} samples).")

    encoder = ViTEncoder(args.img_size, args.patch_size, embed_dim=args.embed_dim, depth=args.depth,
                         heads=args.heads, use_cls_token=False).to(device)  # fmt: skip
    ema = EMAEncoder(encoder).to(device)
    predictor = MaskedPatchPredictor(encoder.num_patches, args.embed_dim, args.embed_dim, args.pred_depth, args.heads).to(device)
    # As in the official code, biases and normalization weights get no weight decay.
    params = [p for m in (encoder, predictor) for p in m.parameters()]
    groups = [
        {"params": [p for p in params if p.ndim > 1], "decay": True},
        {"params": [p for p in params if p.ndim <= 1], "decay": False, "weight_decay": 0.0},
    ]
    opt = make_adamw(groups, lr=args.lr, weight_decay=0.04, device=device)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    total = args.epochs * len(loader)
    mask_gen = torch.Generator().manual_seed(args.seed + 1)

    start_epoch, step = 1, 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        changed = {k for k, v in vars(args).items() if k not in RESUME_FREE_ARGS and ckpt["args"].get(k) != v}
        if changed:
            raise SystemExit(f"--resume mismatch in {sorted(changed)}: start a new run to change these.")
        encoder.load_state_dict(ckpt["encoder"])
        ema.target.load_state_dict(ckpt["target"])
        predictor.load_state_dict(ckpt["predictor"])
        opt.load_state_dict(ckpt["optimizer"])
        if scaler is not None and "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch, step = ckpt["epoch"] + 1, ckpt["step"]
        mask_gen.set_state(ckpt["mask_rng"].cpu())  # map_location may have moved it to the GPU.
    enc_run, pred_run = maybe_compile(encoder, args.compile), maybe_compile(predictor, args.compile)
    provenance = run_metadata()

    for epoch in range(start_epoch, args.epochs + 1):
        torch.manual_seed(args.seed * 100_003 + epoch)
        shuffle_rng.manual_seed(args.seed * 100_003 + epoch)
        for frames in loader:
            px = gpu_normalize_pixels(frames.to(device).permute(0, 3, 1, 2), img_size=args.img_size)
            ctx_idx, tgt_idx = (m.to(device) for m in sample_masks(px.size(0), encoder.grid_size, mask_gen))
            lr, wd, momentum = schedules(step, total, args)
            for group in opt.param_groups:
                group["lr"] = lr
                if group["decay"]:
                    group["weight_decay"] = wd

            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                h = ema(px, return_tokens="patches")
                h = F.layer_norm(h.float(), (h.size(-1),))
                tgt = torch.gather(h, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, h.size(-1)))
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                ctx = enc_run(px, mask_indices=ctx_idx, return_tokens="patches")
                loss = F.smooth_l1_loss(pred_run(ctx, ctx_idx, tgt_idx).float(), tgt)

            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            ema.update(encoder, momentum=momentum)
            step += 1

        diag = latent_diagnostics(h.mean(dim=1))
        print(f"epoch {epoch:02d}/{args.epochs} | loss={loss.item():.4f} lr={lr:.2e} wd={wd:.3f} momentum={momentum:.5f} "
              f"emb_std={diag['emb_std'].item():.3f} eff_rank={diag['eff_rank'].item():.2f}")  # fmt: skip
        if args.save_dir:
            out = Path(args.save_dir)
            out.mkdir(parents=True, exist_ok=True)
            payload = {
                "encoder": encoder.state_dict(), "target": ema.target.state_dict(), "predictor": predictor.state_dict(),
                "optimizer": opt.state_dict(), "args": vars(args), "epoch": epoch, "step": step,
                "mask_rng": mask_gen.get_state(), "provenance": provenance,
            }  # fmt: skip
            if scaler is not None:
                payload["scaler"] = scaler.state_dict()
            torch.save(payload, out / f"ijepa_epoch_{epoch:02d}.pt")


if __name__ == "__main__":
    main()

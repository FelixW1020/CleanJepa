"""CleanRL-style standalone training script for JEPA World Models.

Supports composing any combination of:
  - Representation : cls (LeWM) | patches (Token-JEPA)
  - Prediction head: direct | residual
  - Anti-collapse  : sigreg (LeWM) | rdmreg (LpWM) | vicreg
  - Temporal reg   : optional scale-invariant Hoyer block-sparse change regularizer (--hoyer-weight > 0)

Examples:
  # Instant synthetic smoke test on CPU/GPU
  python recipes/train_wm.py --synthetic --epochs 2

  # Original LeWM (CLS + direct + SIGReg)
  python recipes/train_wm.py --data /path/to/pusht_c1.h5 --rep cls --head direct --reg sigreg

  # CLS + Hoyer scale-invariant block-sparse change regularization
  python recipes/train_wm.py --data /path/to/pusht_c1.h5 --rep cls --head direct --reg sigreg --hoyer-weight 0.15

  # LpWM-style non-negative sparse world model (RDMReg)
  python recipes/train_wm.py --data /path/to/pusht_c1.h5 --rep cls --reg rdmreg

  # Patch-token residual world model with frame-mean SIGReg
  python recipes/train_wm.py --data /path/to/tworoom_c1.h5 --rep patches --head residual --reg sigreg --sigreg-token-mode framemean
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cleanjepa import (
    FrozenDINOv2Encoder,
    HoyerChangeReg,
    JEPAWorldModel,
    RDMReg,
    SIGReg,
    VICReg,
    ViTEncoder,
)
from cleanjepa.data import HDF5TrajectoryDataset, SyntheticTrajectoryDataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a composable JEPA World Model.")
    # Data
    p.add_argument("--data", type=str, default=None, help="Path to HDF5 trajectory file (e.g. pusht_c1.h5).")
    p.add_argument("--synthetic", action="store_true", help="Use fast synthetic moving-square dataset.")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--patch-size", type=int, default=14)
    p.add_argument("--history-size", type=int, default=3)
    p.add_argument("--frameskip", type=int, default=5)
    # Architecture / composition
    p.add_argument("--encoder", choices=["vit", "dinov2"], default="vit", help="Trainable ViT or frozen DINOv2 (DINO-WM).")
    p.add_argument("--dinov2-model", type=str, default="dinov2_vits14")
    p.add_argument("--rep", choices=["cls", "patches"], default="cls")
    p.add_argument("--pool", type=int, default=2, help="Spatial avg-pool factor when --rep patches.")
    p.add_argument("--head", choices=["direct", "residual"], default="direct")
    p.add_argument("--embed-dim", type=int, default=192)
    p.add_argument("--enc-depth", type=int, default=12)
    p.add_argument("--enc-heads", type=int, default=3)
    p.add_argument("--pred-depth", type=int, default=6)
    p.add_argument("--pred-heads", type=int, default=16)
    # Regularizers
    p.add_argument("--reg", choices=["sigreg", "rdmreg", "vicreg"], default="sigreg")
    p.add_argument("--reg-weight", type=float, default=0.09)
    p.add_argument("--sigreg-token-mode", choices=["framemean", "per_position"], default="framemean")
    p.add_argument("--rdm-shift", type=float, default=-0.5)
    p.add_argument("--hoyer-weight", type=float, default=0.0)
    p.add_argument("--hoyer-blocks", type=int, default=16)
    # Optimization
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=3072)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--save-dir", type=str, default=None)
    p.add_argument("--log-every", type=int, default=50)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.synthetic:
        img_size = 56 if args.img_size == 224 else args.img_size
        patch_size = 7 if args.patch_size == 14 else args.patch_size
        dataset = SyntheticTrajectoryDataset(
            num_samples=256, num_steps=args.history_size + 1, img_size=img_size, action_dim=2, seed=args.seed
        )
        action_dim = dataset.action_dim
    else:
        if not args.data:
            raise SystemExit("Pass --data /path/to/dataset.h5 or --synthetic.")
        img_size = args.img_size
        patch_size = args.patch_size
        dataset = HDF5TrajectoryDataset(
            args.data, num_steps=args.history_size + 1, frameskip=args.frameskip, img_size=img_size
        )
        action_dim = dataset.action_dim

    loader = DataLoader(
        dataset,
        batch_size=min(args.batch_size, len(dataset)),
        shuffle=True,
        drop_last=True,
        num_workers=0 if args.synthetic else args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    if args.encoder == "dinov2":
        encoder = FrozenDINOv2Encoder(model_name=args.dinov2_model, img_size=img_size)
    else:
        encoder = ViTEncoder(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=args.embed_dim,
            depth=args.enc_depth,
            heads=args.enc_heads,
        )
    model = JEPAWorldModel(
        encoder=encoder,
        action_dim=action_dim,
        embed_dim=args.embed_dim,
        history_size=args.history_size,
        representation=args.rep,
        pool=args.pool,
        head_mode=args.head,
        relu_out=(args.reg == "rdmreg"),
        predictor_depth=args.pred_depth,
        predictor_heads=args.pred_heads,
    ).to(device)

    if args.reg == "sigreg":
        reg_fn = SIGReg(token_mode=args.sigreg_token_mode).to(device)
    elif args.reg == "rdmreg":
        reg_fn = RDMReg(shift=args.rdm_shift).to(device)
    else:
        reg_fn = VICReg().to(device)

    hoyer_fn = HoyerChangeReg(num_blocks=args.hoyer_blocks).to(device) if args.hoyer_weight > 0 else None

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(loader)
    warmup_steps = max(1, total_steps // 20)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[CleanJepa] device={device} params={n_params:.2f}M rep={args.rep} head={args.head} reg={args.reg} hoyer={args.hoyer_weight}")

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        for step, batch in enumerate(loader, start=1):
            pixels = batch["pixels"].to(device, non_blocking=True)
            actions = batch["action"].to(device, non_blocking=True)

            emb = model.encode_pixels(pixels)
            act_emb = model.encode_actions(actions)

            ctx_emb, tgt_emb = emb[:, : args.history_size], emb[:, 1:]
            ctx_act = act_emb[:, : args.history_size]
            pred_emb = model.predict(ctx_emb, ctx_act)

            pred_loss = (pred_emb - tgt_emb).pow(2).mean()
            if args.reg == "sigreg":
                reg_loss = reg_fn(emb)
                reg_stats: dict[str, torch.Tensor] = {}
            else:
                reg_loss, reg_stats = reg_fn(emb)

            loss = pred_loss + args.reg_weight * reg_loss

            hoyer_stats: dict[str, torch.Tensor] = {}
            if hoyer_fn is not None:
                hoyer_loss, hoyer_stats = hoyer_fn(tgt_emb - ctx_emb)
                loss = loss + args.hoyer_weight * hoyer_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            global_step += 1

            if step % args.log_every == 0 or step == len(loader):
                extra = " ".join(f"{k}={v.item():.3f}" for k, v in {**reg_stats, **hoyer_stats}.items())
                print(
                    f"epoch {epoch:02d}/{args.epochs} step {step:04d}/{len(loader)} | "
                    f"loss={loss.item():.4f} pred={pred_loss.item():.4f} {args.reg}={reg_loss.item():.4f} {extra}"
                )

        dt = time.time() - t0
        print(f"epoch {epoch:02d} done in {dt:.1f}s")
        if args.save_dir:
            out = Path(args.save_dir)
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch}, out / f"epoch_{epoch:02d}.pt")


if __name__ == "__main__":
    main()

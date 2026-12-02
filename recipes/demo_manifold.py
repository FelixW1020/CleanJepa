"""One-command visual JEPA demo ("Shakespeare for JEPA").

Trains a small LeWM (SIGReg) world model vs. an unregularized JEPA baseline on the
zero-download 2D moving-agent dataset, projects a 20x20 spatial state grid into 2D
latent space via PCA, and renders a 3-panel figure showing:
  (a) Emergent 2D latent manifold learned by LeWM (no position labels),
  (b) The same projection without anti-collapse regularization. Each panel is scaled separately, so
      compare the std in the titles: shape and effective rank alone do not reveal collapse,
  (c) 5-step open-loop latent rollouts vs. ground-truth encoded trajectories.

Requires optional `[viz]` extras (`matplotlib`, `numpy`).

Examples:
  # Full visual demo (use a GPU; this is slow on CPU)
  python recipes/demo_manifold.py --epochs 40 --out manifold_demo.png

  # Quick smoke check
  python recipes/demo_manifold.py --epochs 2 --num-samples 128 --grid 8 --out /tmp/demo.png
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cleanjepa import (
    JEPAWorldModel,
    SIGReg,
    ViTEncoder,
    enable_fast_math,
    latent_diagnostics,
    make_adamw,
)
from cleanjepa.data import SyntheticTrajectoryDataset


def render_agent_frame(x: float, y: float, img_size: int = 56) -> torch.Tensor:
    """Render a single (3, H, W) frame of the 2D moving-agent environment at (x, y) in [0, 1]^2."""
    radius = max(2, img_size // 10)
    img = torch.zeros(3, img_size, img_size, dtype=torch.float32)
    cx = int(x * (img_size - 2 * radius)) + radius
    cy = int(y * (img_size - 2 * radius)) + radius
    img[0, cy - radius : cy + radius, cx - radius : cx + radius] = 1.0
    return img


def train_model(
    use_sigreg: bool,
    num_samples: int,
    epochs: int,
    batch_size: int,
    img_size: int,
    embed_dim: int,
    seed: int,
    device: torch.device,
) -> JEPAWorldModel:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    ds = SyntheticTrajectoryDataset(
        num_samples=num_samples, num_steps=4, img_size=img_size, action_dim=2, seed=seed
    )
    loader = DataLoader(
        ds,
        batch_size=min(batch_size, len(ds)),
        shuffle=True,
        drop_last=True,
        pin_memory=(device.type == "cuda"),
    )

    enc = ViTEncoder(img_size=img_size, patch_size=7, embed_dim=embed_dim, depth=4, heads=4)
    wm = JEPAWorldModel(
        encoder=enc,
        action_dim=2,
        embed_dim=embed_dim,
        history_size=3,
        representation="cls",
        head_mode="direct",
        predictor_depth=3,
        predictor_heads=4,
        predictor_dim_head=16,
        predictor_mlp_dim=256,
        projector_hidden_dim=256,
    ).to(device)
    sigreg = SIGReg().to(device)
    opt = make_adamw(wm.parameters(), lr=4e-4, weight_decay=1e-3, device=device)
    total_steps = epochs * len(loader)
    warmup = max(1, total_steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup
        if s < warmup
        else 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
    )

    use_amp = device.type == "cuda"
    scaler = (
        torch.amp.GradScaler("cuda")
        if (use_amp and hasattr(torch.amp, "GradScaler"))
        else (torch.cuda.amp.GradScaler() if use_amp else None)
    )

    for _ in range(epochs):
        wm.train()
        for batch in loader:
            px = batch["pixels"].to(device, non_blocking=True)
            act = batch["action"].to(device, non_blocking=True)
            # fp16 autocast only runs on CUDA; PyTorch 2.1 rejects a CPU dtype other than bfloat16 even when disabled.
            amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                emb = wm.encode_pixels(px)
                act_emb = wm.encode_actions(act)
                pred = wm.predict(emb[:, :3], act_emb[:, :3])
                loss = (pred.float() - emb[:, 1:].float()).pow(2).mean()
                if use_sigreg:
                    loss = loss + 0.09 * sigreg(emb)
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
                opt.step()
            sched.step()

    wm.eval()
    return wm


@torch.no_grad()
def pca_2d(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project (M, D) embeddings onto top-2 principal components in pure PyTorch."""
    zf = z.float()
    mean = zf.mean(dim=0, keepdim=True)
    zc = zf - mean
    _, _, vh = torch.linalg.svd(zc, full_matrices=False)
    basis = vh[:2].T  # (D, 2)
    return zc @ basis, mean, basis


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="One-command JEPA latent manifold & rollout visual demo.")
    p.add_argument("--num-samples", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--img-size", type=int, default=56)
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--grid", type=int, default=20, help="Spatial state grid resolution GxG.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="manifold_demo.png")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        raise SystemExit("Install optional viz extras (`pip install -e '.[viz]'`) to run demo_manifold.py.") from exc

    enable_fast_math()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[CleanJepa Demo] device={device} samples={args.num_samples} epochs={args.epochs}")

    wm_lewm = train_model(True, args.num_samples, args.epochs, args.batch_size, args.img_size, args.embed_dim, args.seed, device)
    wm_noreg = train_model(False, args.num_samples, args.epochs, args.batch_size, args.img_size, args.embed_dim, args.seed, device)

    G = args.grid
    coords = np.linspace(0.12, 0.88, G)
    grid_frames = [render_agent_frame(float(gx), float(gy), args.img_size) for gy in coords for gx in coords]
    grid_xy = np.array([(gx, gy) for gy in coords for gx in coords])
    grid_px = torch.stack(grid_frames, dim=0).unsqueeze(1).to(device)  # (G*G, 1, 3, H, W)

    with torch.no_grad():
        z_lewm = wm_lewm.encode_pixels(grid_px).squeeze(1)
        z_noreg = wm_noreg.encode_pixels(grid_px).squeeze(1)
        diag_l = latent_diagnostics(z_lewm)
        diag_n = latent_diagnostics(z_noreg)
        print(
            f"[CleanJepa Demo] LeWM std={diag_l['emb_std'].item():.3f} eff_rank={diag_l['eff_rank'].item():.2f} | "
            f"No-Reg std={diag_n['emb_std'].item():.3f} eff_rank={diag_n['eff_rank'].item():.2f}"
        )
        p_lewm_t, mean_l, basis_l = pca_2d(z_lewm)
        p_noreg_t, _, _ = pca_2d(z_noreg)
        p_lewm = p_lewm_t.cpu().numpy()
        p_noreg = p_noreg_t.cpu().numpy()

    # 6 held-out 5-step open-loop rollout trajectories
    starts = [(0.20, 0.22), (0.78, 0.22), (0.22, 0.78), (0.76, 0.76), (0.50, 0.20), (0.22, 0.50)]
    vels = [(0.11, 0.08), (-0.10, 0.09), (0.10, -0.09), (-0.11, -0.08), (0.04, 0.12), (0.12, -0.03)]
    rollout_paths = []
    with torch.no_grad():
        for s_xy, v_xy in zip(starts, vels, strict=True):
            pos = torch.tensor(s_xy, dtype=torch.float32)
            frames = [render_agent_frame(pos[0].item(), pos[1].item(), args.img_size)]
            acts = []
            for _ in range(5):
                a = torch.tensor(v_xy, dtype=torch.float32)
                acts.append(a)
                pos = (pos + a).clamp(0.08, 0.92)
                frames.append(render_agent_frame(pos[0].item(), pos[1].item(), args.img_size))
            px_seq = torch.stack(frames, dim=0).unsqueeze(0).to(device)
            act_seq = torch.stack(acts, dim=0).unsqueeze(0).to(device)
            gt_z = wm_lewm.encode_pixels(px_seq).squeeze(0)
            pred_z = wm_lewm.rollout(gt_z[:1].unsqueeze(0), act_seq).squeeze(0)
            gt_2d = ((gt_z.float() - mean_l) @ basis_l).cpu().numpy()
            pred_2d = ((pred_z.float() - mean_l) @ basis_l).cpu().numpy()
            rollout_paths.append((gt_2d, pred_2d))

    # Plot 3-panel publication-grade figure
    cx_norm = (grid_xy[:, 0] - 0.12) / 0.76
    cy_norm = (grid_xy[:, 1] - 0.12) / 0.76
    rgb = np.stack(
        [
            0.12 + 0.80 * cx_norm,
            0.20 + 0.58 * cy_norm * (1.0 - 0.30 * cx_norm),
            0.76 - 0.58 * cx_norm + 0.18 * cy_norm,
        ],
        axis=1,
    ).clip(0.0, 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.65), dpi=300, facecolor="#FFFFFF")
    fig.subplots_adjust(left=0.025, right=0.985, top=0.88, bottom=0.06, wspace=0.12)

    def draw_mesh(ax, pts: np.ndarray, alpha_mesh: float = 0.28, s_dot: float = 16.0, alpha_dot: float = 0.92):
        grid_pts = pts.reshape(G, G, 2)
        for i in range(G):
            ax.plot(grid_pts[i, :, 0], grid_pts[i, :, 1], color="#334155", linewidth=0.55, alpha=alpha_mesh, zorder=1)
            ax.plot(grid_pts[:, i, 0], grid_pts[:, i, 1], color="#334155", linewidth=0.55, alpha=alpha_mesh, zorder=1)
        ax.scatter(pts[:, 0], pts[:, 1], c=rgb, s=s_dot, edgecolors="none", alpha=alpha_dot, zorder=2)

    titles = [
        f"(a) LeWM latents (std={diag_l['emb_std'].item():.3f})",
        f"(b) No-Reg latents (std={diag_n['emb_std'].item():.3f})",
        "(c) 5-step open-loop rollout",
    ]
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#E5E7EB")
            sp.set_linewidth(0.8)

    draw_mesh(axes[0], p_lewm)
    draw_mesh(axes[1], p_noreg, alpha_mesh=0.22, s_dot=16.0, alpha_dot=0.85)
    draw_mesh(axes[2], p_lewm, alpha_mesh=0.10, s_dot=10.0, alpha_dot=0.20)
    for idx_p, (gt_2d, pred_2d) in enumerate(rollout_paths):
        axes[2].plot(gt_2d[:, 0], gt_2d[:, 1], color="#111827", linewidth=1.6, alpha=0.90, label="Ground truth" if idx_p == 0 else None, zorder=4)
        axes[2].plot(pred_2d[:, 0], pred_2d[:, 1], color="#D55E00", linestyle="--", linewidth=1.6, alpha=0.95, label="Open-loop rollout" if idx_p == 0 else None, zorder=5)
        axes[2].scatter(gt_2d[0, 0], gt_2d[0, 1], color="#111827", s=24, zorder=6)
        axes[2].scatter(pred_2d[-1, 0], pred_2d[-1, 1], color="#D55E00", marker=">", s=28, zorder=6)
    axes[2].legend(frameon=False, fontsize=7.8, loc="lower right", handlelength=1.8)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"[CleanJepa Demo] saved figure to {out_path}")


if __name__ == "__main__":
    main()

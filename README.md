# CleanJepa

Clean, minimal, composable PyTorch implementations of **Joint-Embedding Predictive Architectures (JEPA)** and **latent world models** — inspired by [CleanRL](https://github.com/vwxyzjn/cleanrl) and [nanoGPT](https://github.com/karpathy/nanoGPT).

- **Thin, zero-magic building blocks** (`cleanjepa/`): pure PyTorch encoders, predictors, anti-collapse regularizers, and latent-space planners — no Hydra/Lightning boilerplate.
- **Readable single-file recipes** (`recipes/`): explicit PyTorch training loops you can read top-to-bottom in 10 minutes and hack directly for research.
- **Composable JEPA axes**: mix and match representation granularity (`cls` vs `patches`), prediction head (`direct` vs `residual`), anti-collapse regularizer (`SIGReg`, `RDMReg`, `VICReg`, `EMA`), and temporal change regularizers (`HoyerChangeReg`).

## Installation

```bash
pip install -e .

# Optional extras for HDF5 world-model datasets (LeWM / stable-worldmodel format)
pip install -e ".[wm]"

# Development & testing
pip install -e ".[dev]"
```

## Quickstart

Run an instant zero-download smoke test on synthetic trajectories:

```bash
python recipes/train_wm.py --synthetic --epochs 2
```

Train standard world-model variants on LeWM-compatible HDF5 datasets (`*_c1.h5`):

```bash
# 1. LeWM (CLS + direct prediction + SIGReg)
python recipes/train_wm.py --data /path/to/pusht_c1.h5 --rep cls --head direct --reg sigreg

# 2. LeWM + Scale-Invariant Block-Sparse Change Regularization (Hoyer L1/L2)
python recipes/train_wm.py --data /path/to/pusht_c1.h5 --rep cls --head direct --reg sigreg --hoyer-weight 0.15

# 3. LpWM-style non-negative sparse world model (RDMReg)
python recipes/train_wm.py --data /path/to/pusht_c1.h5 --rep cls --reg rdmreg

# 4. Patch-Token Residual World Model with frame-mean SIGReg
python recipes/train_wm.py --data /path/to/tworoom_c1.h5 --rep patches --head residual --reg sigreg --sigreg-token-mode framemean

# 5. DINO-WM mode (frozen DINOv2 encoder + patch-token predictor)
python recipes/train_wm.py --data /path/to/pusht_c1.h5 --encoder dinov2 --rep patches --head direct --reg sigreg

# 6. Minimal Image-JEPA (I-JEPA) & Video-JEPA (V-JEPA, 3D spatiotemporal masking)
python recipes/train_ijepa.py
python recipes/train_vjepa.py

# 7. Zero-shot planning evaluation (CEM / MPPI / Gradient planner)
python recipes/eval_wm.py --ckpt runs/pusht_lewm/epoch_10.pt --env pusht --dataset pusht_c1 --planner cem
```

## Composable Python API

```python
import torch
from cleanjepa import ViTEncoder, JEPAWorldModel, SIGReg, HoyerChangeReg, CEMSolver

encoder = ViTEncoder(img_size=224, patch_size=14, embed_dim=192, depth=12, heads=3)
wm = JEPAWorldModel(encoder, action_dim=10, embed_dim=192, representation="cls", head_mode="direct")

sigreg = SIGReg()
hoyer = HoyerChangeReg(num_blocks=16)

# Forward pass: pixels (B, T, C, H, W), actions (B, T, A)
emb = wm.encode_pixels(pixels)
act_emb = wm.encode_actions(actions)
pred = wm.predict(emb[:, :3], act_emb[:, :3])

loss_pred = (pred - emb[:, 1:]).pow(2).mean()
loss_sig = sigreg(emb)
loss_hoyer, stats = hoyer(emb[:, 1:] - emb[:, :3])
loss = loss_pred + 0.09 * loss_sig + 0.15 * loss_hoyer
```

## Repository Structure

```text
cleanjepa/
├── models/
│   ├── vit.py           # Pure-PyTorch ViT encoder (CLS & spatial patch tokens + masking)
│   ├── video_vit.py     # 3D tubelet VideoViTEncoder for V-JEPA
│   ├── dinov2.py        # Frozen DINOv2 encoder wrapper for DINO-WM
│   ├── predictor.py     # AdaLN-zero ARPredictor (CLS) & block-causal TokenPredictor (patches)
│   └── jepa.py          # Composable JEPAWorldModel (encode / predict / rollout / goal_cost)
├── regularizers/
│   ├── sigreg.py        # SIGReg (LeJEPA / LeWM) with framemean & per_position token modes
│   ├── rdmreg.py        # RDMReg (Rectified LpJEPA / LpWM non-negative sparse matching)
│   ├── vicreg.py        # VICReg (variance + covariance)
│   ├── hoyer.py         # Scale-invariant Hoyer (L1/L2) block-sparse temporal change reg
│   └── ema.py           # Cosine-scheduled EMA target encoder (I-JEPA / V-JEPA)
├── planners/
│   ├── cem.py           # Batched Cross-Entropy Method (CEM) latent MPC planner
│   ├── mppi.py          # Batched Model Predictive Path Integral (MPPI) planner
│   └── grad.py          # Differentiable gradient-based latent planner
└── data/
    └── trajectory.py    # LeWM-compatible HDF5 trajectory dataset + synthetic smoke dataset

recipes/
├── train_wm.py          # Composable JEPA World Model training script (LeWM / LpWM / DINO-WM / Token-WM)
├── eval_wm.py           # Unified zero-shot planning eval (CEM / MPPI / Grad) + Markdown/JSON benchmark row
├── train_ijepa.py       # Minimal I-JEPA training script
└── train_vjepa.py       # Minimal V-JEPA training script (3D spatiotemporal block masking)
```

## License

MIT

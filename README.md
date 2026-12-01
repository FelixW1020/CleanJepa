<p align="center">
  <img src="assets/logo.svg" width="108" height="108" alt="CleanJepa Logo" />
</p>

<h1 align="center">CleanJepa</h1>

<p align="center">
  <strong>Clean, minimal, composable PyTorch implementations of JEPA &amp; latent world models.</strong>
</p>

<p align="center">
  <a href="https://github.com/HappyFox001/CleanJepa/actions/workflows/ci.yml">
    <img src="https://github.com/HappyFox001/CleanJepa/actions/workflows/ci.yml/badge.svg" alt="CI" />
  </a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/pytorch-2.1%2B-ee4c2c" alt="PyTorch 2.1+" />
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT" />
  </a>
</p>

---

**CleanJepa** brings the design philosophy of [CleanRL](https://github.com/vwxyzjn/cleanrl) and [nanoGPT](https://github.com/karpathy/nanoGPT) to **Joint-Embedding Predictive Architectures (JEPA)** and **latent world models**:

- **Zero framework bloat**: Core `cleanjepa/` depends **only on `torch`** — no Hydra, no PyTorch Lightning, no hidden callback stacks.
- **Composable building blocks**: Mix and match encoders (`ViT`, `VideoViT`, frozen `DINOv2`), representations (`cls` vs `patches`), predictors (`direct` vs `residual`), anti-collapse regularizers (`SIGReg`, `RDMReg`, `VICReg`, `EMA`), and planners (`CEM`, `MPPI`, `GradientPlanner`).
- **Readable single-file recipes**: Every training script in `recipes/` exposes an explicit PyTorch loop (`loss.backward()`, `optimizer.step()`) that you can read top-to-bottom in 10 minutes and hack directly for research.

---

## Supported JEPA Matrix

| Family / Variant | Representation | Predictor | Anti-Collapse / Change Reg | Recipe |
|---|---|---|---|---|
| **LeWM** *(LeWorldModel)* | CLS (`1` vector/frame) | Causal AdaLN (`direct`) | `SIGReg` | `recipes/train_wm.py --rep cls --reg sigreg` |
| **LpWM** *(Sparse WM)* | CLS (non-negative ReLU) | Causal AdaLN (`direct`) | `RDMReg` | `recipes/train_wm.py --rep cls --reg rdmreg` |
| **Token-JEPA** | Patch tokens (`N` tokens/frame) | Block-Causal (`residual` / `direct`) | `SIGReg (framemean / per_position)` | `recipes/train_wm.py --rep patches --head residual --reg sigreg` |
| **DINO-WM** | Frozen DINOv2 patches | Block-Causal (`direct`) | Raw frozen features as targets (no regularizer needed) | `recipes/train_wm.py --encoder dinov2 --rep patches --no-projector --embed-dim 384 --reg none` |
| **I-JEPA** | Masked 2D patches | Masked ViT predictor | Cosine `EMAEncoder` | `recipes/train_ijepa.py` |
| **V-JEPA** | 3D spatiotemporal tubelets | 3D block-masked predictor | Cosine `EMAEncoder` | `recipes/train_vjepa.py` |

---

## Installation

```bash
git clone https://github.com/HappyFox001/CleanJepa.git
cd CleanJepa

# Core package (PyTorch only)
pip install -e .

# Optional: HDF5 world-model datasets (LeWM / stable-worldmodel *_c1.h5 format)
pip install -e ".[wm]"

# Optional: dev tools (pytest, ruff)
pip install -e ".[dev]"
```

---

## Quickstart

### 1. Instant smoke test & 1-command visual demo (no dataset download required)

```bash
python recipes/train_wm.py --synthetic --epochs 2

# "Shakespeare for JEPA": trains LeWM vs No-Reg and renders the latent manifold + 5-step rollout figure
pip install -e ".[viz]"
python recipes/demo_manifold.py --epochs 40 --out manifold_demo.png
```

### 2. Train world models on LeWM-compatible HDF5 datasets

```bash
# Original LeWM (CLS + SIGReg, with AMP + torch.compile)
python recipes/train_wm.py --data /path/to/pusht_c1.h5 --rep cls --head direct --reg sigreg --amp bf16 --compile default

# LpWM-style non-negative sparse world model (RDMReg)
python recipes/train_wm.py --data /path/to/pusht_c1.h5 --rep cls --reg rdmreg

# Patch-token residual world model with frame-mean SIGReg
python recipes/train_wm.py --data /path/to/tworoom_c1.h5 --rep patches --head residual --reg sigreg --sigreg-token-mode framemean

# DINO-WM (predicts raw frozen DINOv2 patch features; 384 = ViT-S/14 feature size)
python recipes/train_wm.py --data /path/to/pusht_c1.h5 --encoder dinov2 --rep patches --head direct --no-projector --embed-dim 384 --reg none
```

### 3. Train I-JEPA & V-JEPA

```bash
python recipes/train_ijepa.py
python recipes/train_vjepa.py
```

### 4. Planning evaluation preflight (CEM / MPPI / Gradient Planner)

`eval_wm.py` checks that a checkpoint, planner, and dataset load correctly. Environment rollouts are **not implemented yet**, so it does not report a success rate.

```bash
python recipes/eval_wm.py --ckpt runs/pusht_lewm/epoch_10.pt --env pusht --dataset pusht_c1 --planner cem
```

---

## Composable Python API

```python
import torch
from cleanjepa import ViTEncoder, JEPAWorldModel, SIGReg, CEMSolver

encoder = ViTEncoder(img_size=224, patch_size=14, embed_dim=192, depth=12, heads=3)
wm = JEPAWorldModel(encoder, action_dim=10, embed_dim=192, representation="cls", head_mode="direct")

sigreg = SIGReg()

# pixels: (B, T, C, H, W), actions: (B, T, A)
emb = wm.encode_pixels(pixels)
act_emb = wm.encode_actions(actions)
pred = wm.predict(emb[:, :3], act_emb[:, :3])

loss = (pred - emb[:, 1:]).pow(2).mean() + 0.09 * sigreg(emb)

# Zero-shot latent planning (also available: MPPISolver, GradientPlanner)
planner = CEMSolver(wm, horizon=5, num_samples=300, topk=30, n_steps=30)
```

---

## Key Implementation Details

A few subtle details that make or break JEPA world models (baked directly into `cleanjepa/`):

1. **Never pool `(B * N)` in token-level `SIGReg`**: When using spatial patch tokens `(B, T, N, D)`, pooling batch and spatial positions together allows the encoder to satisfy the Gaussian test using static background textures across positions while collapsing across images. `SIGReg` enforces spread strictly across the batch axis `B` (`token_mode="framemean"` or `"per_position"`).
2. **Projector BatchNorm before `SIGReg`**: A ViT's final `LayerNorm` constrains token norms and interferes with isotropic Gaussian matching; `MLPProjector` uses `BatchNorm1d` in the hidden layer with an unconstrained linear output.
3. **Exact `H - 1` past-action alignment in rollout & planning**: Given `H` observed history frames `[s_0, ..., s_{H-1}]`, there are `H - 1` past transitions; action index `H - 1` is the first planned action `s_{H-1} -> s_H`. All planners (`CEMSolver`, `MPPISolver`, `GradientPlanner`) align `past_actions` strictly to `H - 1`.

---

## Showcases

### 1. Emergent Latent Geometry & Open-Loop Rollout

2D PCA projection of a 20×20 spatial grid of world states encoded by **LeWM (`SIGReg`)** vs. unregularized JEPA (`SyntheticTrajectoryDataset`, `N=4096`, `45 epochs`, `Tesla T4`):

<p align="center">
  <img src="assets/showcase_latent_geometry.png" width="100%" alt="Emergent Latent Manifold and Open-Loop Rollout" />
</p>

> *(a) `LeWM` unfolds the 2D physical world into a smooth, topologically coherent latent manifold with no position labels; (b) without anti-collapse regularization, the manifold tears and collapses into tangled clusters; (c) 5-step open-loop latent rollouts (dashed) track ground-truth encoded trajectories (solid) without observing intermediate frames.*

### 2. Speed-of-Light (SOL) Acceleration (Tesla T4)

LeWM ViT-Tiny (`224×224`, `patch=14`, `D=192`, `enc=12L`, `pred=6L`, `B=32`, `T=4`, `1.34 TFLOPs/step` fwd+bwd; measured T4 FP16 GEMM peak `21.9 TFLOPS`, FP16 SOL ceiling `61.4 ms/step`):

<p align="center">
  <img src="assets/exp_sol_waterfall.png" width="96%" alt="Tesla T4 Latency Waterfall and Hardware Roofline" />
</p>

| Configuration | Step Latency | Throughput | Achieved TFLOPS | % of FP16 Peak | Speedup |
|---|---:|---:|---:|---:|---:|
| Baseline (`FP32` eager) | `616.2 ms` | `51.9 traj/s` | `2.18` | `10.0%` | `1.00×` |
| + `AMP FP16` + Fused AdamW | `230.8 ms` | `138.6 traj/s` | `5.82` | `26.6%` | `2.67×` |
| + `torch.compile` (`--compile default`) | **`186.2 ms`** | **`171.8 traj/s`** | **`7.21`** | **`33.0%`** | **`3.31×`** |

---

## Repository Structure

```text
CleanJepa/
├── assets/
│   └── logo.svg             # Minimalist geometric logo
├── cleanjepa/
│   ├── models/
│   │   ├── vit.py           # Pure-PyTorch ViT encoder (CLS / patches + masking)
│   │   ├── video_vit.py     # 3D tubelet VideoViTEncoder for V-JEPA
│   │   ├── dinov2.py        # Frozen DINOv2 encoder wrapper for DINO-WM
│   │   ├── predictor.py     # AdaLN-zero ARPredictor (CLS) & TokenPredictor (patches)
│   │   └── jepa.py          # Composable JEPAWorldModel
│   ├── regularizers/
│   │   ├── sigreg.py        # SIGReg (LeJEPA / LeWM)
│   │   ├── rdmreg.py        # RDMReg (Rectified LpJEPA / LpWM)
│   │   ├── vicreg.py        # VICReg (variance + covariance)
│   │   └── ema.py           # Cosine-scheduled EMA target encoder
│   ├── planners/
│   │   ├── cem.py           # Batched Cross-Entropy Method (CEM) planner
│   │   ├── mppi.py          # Batched MPPI planner
│   │   └── grad.py          # Differentiable gradient-based latent planner
│   ├── accel.py             # Pure-PyTorch acceleration primitives (TF32, fused AdamW, compile)
│   ├── metrics.py           # Latent collapse diagnostics (effective rank, std, rollout MSE)
│   └── data/
│       └── trajectory.py    # HDF5 trajectory dataset + synthetic smoke dataset
├── recipes/
│   ├── train_wm.py          # Composable JEPA World Model training script
│   ├── eval_wm.py           # Planning evaluation preflight (no env rollouts yet)
│   ├── demo_manifold.py     # One-command latent manifold & rollout visual demo
│   ├── train_ijepa.py       # Minimal I-JEPA training script (2D block masking)
│   └── train_vjepa.py       # Minimal V-JEPA training script
└── tests/
    └── test_cleanjepa.py    # Fast CPU unit tests for all modules
```

---

## Development & Contributing

```bash
ruff check .
pytest -v
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines. Contributions adding clean reference recipes, regularizers, planners, or reproducible benchmark numbers are welcome!

## License

[MIT](LICENSE)

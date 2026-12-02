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

## Goals

CleanJepa aims to be a nanoGPT for JEPAs: lightweight, made of reusable building blocks, fast through readable PyTorch-native optimizations, and able to run a published benchmark end to end. The first reference check is LeWM on PushT (one training epoch, then closed-loop evaluation), which **has not been run yet**. It validates the pipeline and does not reproduce the paper's numbers. See [ROADMAP.md](ROADMAP.md) for the milestones and their order.

---

## Supported JEPA Matrix

| Family / Variant | Representation | Predictor | Anti-Collapse / Change Reg | Recipe |
|---|---|---|---|---|
| **LeWM** *(LeWorldModel)* | CLS (`1` vector/frame) | Causal AdaLN (`direct`) | `SIGReg` | `recipes/train_wm.py --rep cls --reg sigreg` |
| **LpWM** *(Sparse WM)* | CLS (non-negative RepReLU) | Causal AdaLN (`direct`) | `RDMReg` | `recipes/train_wm.py --rep cls --reg rdmreg` |
| **Token-JEPA** | Patch tokens (`N` tokens/frame) | Block-Causal (`residual` / `direct`) | `SIGReg (framemean / per_position)` | `recipes/train_wm.py --rep patches --head residual --reg sigreg` |
| **DINO-WM-style** | Frozen DINOv2 patches | Block-Causal (`direct`) | Raw frozen features as targets (no regularizer needed) | `recipes/train_wm.py --encoder dinov2 --rep patches --pool 1 --no-projector --embed-dim 384 --reg none` |
| **I-JEPA** | Multi-block masked 2D patches (no CLS) | Masked ViT predictor | Linear `EMAEncoder` | `recipes/train_ijepa.py` |
| **V-JEPA** | 3D tubelets, two multi-block mask groups | Masked ViT predictor | Linear `EMAEncoder` | `recipes/train_vjepa.py` |

These are implementations, not benchmark reproductions: no task success rates have been published yet. Known differences from the papers and official code:

- **LeWM**: training defaults to 10 epochs with a per-step LR schedule (official: 100 epochs, scheduler interval set to `epoch`); pass `--epochs 100` for the official length. Checkpoints saved before the GELU projector default load with their original SiLU.
- **LpWM**: uses the published sliced 2-Wasserstein loss, rectified Laplace target, and RepReLU. The projectors have two linear layers (paper: three-layer projectors). The default weight of 0.5 comes from the official README command.
- **DINO-WM-style**: predicts raw, unpooled DINOv2 patches, but conditions on actions through AdaLN, has no proprioception, and uses a BatchNorm MLP prediction head.
- **I-JEPA / V-JEPA**: masks, losses, EMA, and LR/weight-decay schedules follow the official configs, but the default models and images are far smaller, masks of different sizes are trimmed by a random subset (official: the first indices), and I-JEPA predicts its four target blocks in one pass. Without `--data` both train on synthetic moving squares, which only demonstrates the loop.
- **MPPI**: the information-theoretic control term is optional (`control_cost`, default 0).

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
python recipes/train_wm.py --data /path/to/pusht_c1.h5 --rep cls --head direct --reg sigreg --amp bf16 --compile default --save-dir runs/pusht_lewm

# LpWM-style non-negative sparse world model (RDMReg)
python recipes/train_wm.py --data /path/to/pusht_c1.h5 --rep cls --reg rdmreg

# Patch-token residual world model with frame-mean SIGReg
python recipes/train_wm.py --data /path/to/tworoom_c1.h5 --rep patches --head residual --reg sigreg --sigreg-token-mode framemean

# DINO-WM (predicts raw frozen DINOv2 patch features; 384 = ViT-S/14 feature size)
python recipes/train_wm.py --data /path/to/pusht_c1.h5 --encoder dinov2 --rep patches --pool 1 --head direct --no-projector --embed-dim 384 --reg none
```

### 3. Train I-JEPA & V-JEPA

Without `--data` both train on synthetic moving squares, which only shows the training loop. Pass an HDF5 file with a `pixels` column to train on real frames or clips.

```bash
python recipes/train_ijepa.py
python recipes/train_vjepa.py
```

### 4. Planning evaluation preflight (CEM / MPPI / Gradient Planner)

`eval_wm.py` loads a checkpoint, builds a planner, samples start states, and checks that the action dimensions and frameskip match the dataset and environment preset. It reads the HDF5 file directly and requires `pip install -e ".[wm]"`. It does not run the planner. Environment rollouts are **not implemented yet**, so it does not report a success rate.

```bash
python recipes/eval_wm.py --ckpt runs/pusht_lewm/epoch_10.pt --env pusht --data /path/to/pusht_c1.h5 --planner cem
```

---

## Evaluating a Model

- **Held-out episodes**: `train_wm.py` holds out `--val-fraction` (default 10%) of the episodes, chosen by `--val-split-seed` and independent of `--seed`, and logs `val_pred_loss` and `val_rollout_mse_*` after every epoch. Splitting by episode keeps overlapping windows of one trajectory out of both sides.
- **State probe and surprise test**: `recipes/probe_wm.py` fits a ridge probe from latents to ground-truth state columns on training episodes and reports R^2 on held-out episodes, next to the same probe on an untrained model of identical architecture. It also reports the ROC AUC for telling real next frames from frames swapped in from another trajectory.
- **Results**: probe and benchmark results use one JSON format (`cleanjepa.result/v1`) with config, dataset fingerprint, and provenance. `recipes/summarize_results.py` groups result files and, when you ran several seeds, reports their mean ± 95% confidence interval.

```bash
python recipes/probe_wm.py --ckpt runs/pusht_lewm/epoch_10.pt --data /path/to/pusht_c1.h5 --targets proprio --out results/probe_s0.json
python recipes/summarize_results.py "results/probe_*.json" --group config.model.reg --metrics probe_r2_mean,surprise_auc
```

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

## Reproducibility

- **Provenance**: every checkpoint stores `provenance` (commit, whether the tree had uncommitted changes, Python/PyTorch/CUDA versions, GPU, command line) and a `data_fingerprint` of the dataset file. Each launch also appends a line to `<save-dir>/runs.jsonl`. Resuming refuses a changed dataset file.
- **Determinism**: `--deterministic` disables TF32 and the cuDNN autotuner and requests deterministic kernels. It is slower, and kernels without a deterministic version only warn.
- **DINOv2**: the hub code is pinned to a fixed `facebookresearch/dinov2` commit (`DINOV2_REVISION`). The weights come from the URLs that code names.
- **Multi-GPU**: `torchrun --nproc_per_node N recipes/train_wm.py ... --batch-size <global>` splits the global batch across ranks. Regularizers see the gathered global batch, and projector BatchNorm statistics are synchronized on GPUs (CPU runs keep per-rank statistics). Training ends with a check that all ranks hold identical parameters.
- **Speed**: `recipes/bench_speed.py` times training steps with a fixed protocol (warmup, CUDA synchronization, median and percentiles) and records the environment.

## Key Implementation Details

A few subtle details that make or break JEPA world models (baked directly into `cleanjepa/`):

1. **Never pool `(B * N)` in token-level `SIGReg`**: When using spatial patch tokens `(B, T, N, D)`, pooling batch and spatial positions together allows the encoder to satisfy the Gaussian test using static background textures across positions while collapsing across images. `SIGReg` enforces spread strictly across the batch axis `B` (`token_mode="framemean"` or `"per_position"`).
2. **Projector BatchNorm before `SIGReg`**: A ViT's final `LayerNorm` constrains token norms and interferes with isotropic Gaussian matching; `MLPProjector` uses `BatchNorm1d` in the hidden layer with an unconstrained linear output.
3. **Exact `H - 1` past-action alignment in rollout & planning**: Given `H` observed history frames `[s_0, ..., s_{H-1}]`, there are `H - 1` past transitions; action index `H - 1` is the first planned action `s_{H-1} -> s_H`. All planners (`CEMSolver`, `MPPISolver`, `GradientPlanner`) align `past_actions` strictly to `H - 1`.

---

## Showcases

### 1. Emergent Latent Geometry & Open-Loop Rollout

2D PCA projection of a 20×20 spatial grid of world states encoded by **LeWM (`SIGReg`)** vs. unregularized JEPA (`SyntheticTrajectoryDataset`, `N=4096`, `45 epochs`, `Tesla T4`). This figure predates the current default SIGReg quadrature, and its seed and commit were not recorded:

<p align="center">
  <img src="assets/showcase_latent_geometry.png" width="100%" alt="Emergent Latent Manifold and Open-Loop Rollout" />
</p>

> *A qualitative illustration, not a benchmark. Panels (a) and (b) are scaled separately, so the figure hides how much the unregularized embeddings shrink. A 2D PCA projection also cannot show the full latent topology. In (c), 5-step open-loop rollouts (dashed) are compared with encoded trajectories (solid); some visibly miss their endpoints.*

### 2. Speed-of-Light (SOL) Acceleration (Tesla T4)

> **Historical result, not currently reproducible.** Re-measure with `recipes/bench_speed.py` before comparing. The original benchmark script, raw logs, commit, seed, and software versions were not recorded. It also predates the FP32 regularizer fix and the current SIGReg quadrature. Do not compare it with current code.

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
│   │   └── ema.py           # EMA target encoder (linear momentum schedule)
│   ├── planners/
│   │   ├── cem.py           # Batched Cross-Entropy Method (CEM) planner
│   │   ├── mppi.py          # Batched MPPI planner
│   │   └── grad.py          # Differentiable gradient-based latent planner
│   ├── _utils.py            # Internal helper (temporary eval mode)
│   ├── provenance.py        # Run metadata and dataset fingerprints
│   ├── accel.py             # Pure-PyTorch acceleration primitives (TF32, fused AdamW, compile)
│   ├── evaluation.py        # State probes, surprise scores, ROC AUC
│   ├── results.py           # Result file format and seed aggregation
│   ├── metrics.py           # Latent collapse diagnostics (effective rank, std, rollout MSE)
│   └── data/
│       └── trajectory.py    # HDF5 trajectory dataset + synthetic smoke dataset
├── recipes/
│   ├── train_wm.py          # Composable JEPA World Model training script
│   ├── bench_speed.py       # Training-step speed benchmark with a fixed protocol
│   ├── probe_wm.py          # State probe and surprise evaluation of a checkpoint
│   ├── summarize_results.py # Tables of result files (mean ± 95% CI over the seeds you ran)
│   ├── eval_wm.py           # Planning evaluation preflight (no env rollouts yet)
│   ├── demo_manifold.py     # One-command latent manifold & rollout visual demo
│   ├── train_ijepa.py       # I-JEPA with official multi-block masking and schedules
│   └── train_vjepa.py       # V-JEPA with official mask groups, L1 loss, and schedules
└── tests/
    ├── helpers.py           # Shared test fixtures
    └── test_*.py            # Fast CPU tests, one file per area
```

---

## Development & Contributing

```bash
ruff check .
pytest -v
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines, how to add a method, and how to report results. Contributions adding clean reference recipes, regularizers, planners, or reproducible benchmark numbers are welcome!

## License

[MIT](LICENSE)

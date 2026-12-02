"""Shared fixtures and helpers for the CleanJepa tests."""

import importlib.util
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset

from cleanjepa import CEMSolver, GradientPlanner, MPPISolver, ViTEncoder
from cleanjepa.data import ToyTrajectoryDataset


def _tiny_encoder():
    return ViTEncoder(img_size=28, patch_size=7, embed_dim=32, depth=2, heads=4)


def _load_recipe(name):
    path = Path(__file__).resolve().parents[1] / "recipes" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"recipe_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TINY_TRAIN_ARGS = [
    "--img-size", "28", "--patch-size", "7", "--embed-dim", "32", "--enc-depth", "1", "--enc-heads", "4",
    "--pred-depth", "2", "--pred-heads", "2", "--batch-size", "8", "--num-workers", "0",
]  # fmt: skip


class _NormalizedDataset(Dataset):
    """Stands in for HDF5TrajectoryDataset (including its action stats) without h5py."""

    act_mean = torch.tensor([1.0, 2.0])
    act_std = torch.tensor([3.0, 4.0])

    all_episodes = list(range(16))

    def __init__(self, path, num_steps, frameskip, img_size, return_uint8, episodes=None):
        # One toy episode per episode id; each step repeats its 2-D action frameskip times, like
        # the (T, frameskip * A) action blocks of the HDF5 dataset.
        n = 16 if episodes is None else len(episodes)
        self.toy = ToyTrajectoryDataset(num_episodes=n, episode_len=num_steps, size=img_size)
        self.frameskip = frameskip
        self.action_dim = 2 * frameskip

    def __len__(self):
        return len(self.toy)

    def __getitem__(self, i):
        item = self.toy[i]
        return {"pixels": item["pixels"], "action": item["action"].repeat(1, self.frameskip)}


class _FakeCompiled(torch.nn.Module):
    """Mimics torch.compile's `_orig_mod.` state_dict prefix on any Python/PyTorch version."""

    def __init__(self, module):
        super().__init__()
        self._orig_mod = module

    def forward(self, *args, **kwargs):
        return self._orig_mod(*args, **kwargs)


def _placeholder_data(tmp_path):
    """A real file for --data when the dataset class itself is replaced (the run fingerprints the file)."""
    path = tmp_path / "placeholder.h5"
    path.write_bytes(b"placeholder")
    return str(path)


def _train(monkeypatch, train_wm, *extra):
    monkeypatch.setattr(sys, "argv", ["train_wm.py", *TINY_TRAIN_ARGS, *extra])
    train_wm.main()


TINY_MODEL = {
    "predictor_depth": 1, "predictor_heads": 4, "predictor_dim_head": 8,
    "predictor_mlp_dim": 64, "projector_hidden_dim": 64,
}  # fmt: skip


def _planners(model):
    return [
        CEMSolver(model, horizon=2, num_samples=8, topk=1, n_steps=2),
        MPPISolver(model, horizon=2, num_samples=8, n_steps=2),
        GradientPlanner(model, horizon=2, n_steps=2, num_restarts=2),
    ]


class _AdditiveModel(torch.nn.Module):
    """Exact dynamics s' = s + a, so the best one-step action is goal - start."""

    history_size = 1

    def encode_pixels(self, pixels):
        return pixels.flatten(2)

    def encode_actions(self, actions):
        return actions

    def predict(self, emb, act_emb):
        return emb + act_emb

    def goal_cost(self, pred_emb, goal_emb):
        return (pred_emb[:, :, -1] - goal_emb).square().sum(dim=-1)


def _write_square_h5(path, episodes=12, steps=30, size=28, seed=0):
    """Trajectories of a bright square with recorded positions; actions move it directly."""
    import h5py
    import numpy as np

    rng = np.random.default_rng(seed)
    pixels, pos_col, actions, ep_col, step_col = [], [], [], [], []
    for e in range(episodes):
        pos = rng.uniform(0.2, 0.8, 2)
        for t in range(steps):
            img = np.zeros((size, size, 3), np.uint8)
            x, y = (pos * (size - 6)).astype(int)
            img[y : y + 6, x : x + 6] = 255
            action = rng.uniform(-0.03, 0.03, 2)
            for column, value in ((pixels, img), (pos_col, pos.copy()), (actions, action), (ep_col, e), (step_col, t)):
                column.append(value)
            pos = np.clip(pos + action, 0.05, 0.95)
    with h5py.File(path, "w") as f:
        f["pixels"] = np.stack(pixels)
        f["pos"] = np.array(pos_col, np.float32)
        f["action"] = np.array(actions, np.float32)
        f["episode_idx"] = np.array(ep_col)
        f["step_idx"] = np.array(step_col)


def _exact_epps_pulley(x):
    """Closed form of n * integral |phi_hat(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt for 1D samples (n,)."""
    x = x.double()
    pairwise = (-(x[:, None] - x[None]).square() / 2).exp().mean()
    cross = (-x.square() / 4).exp().mean() / math.sqrt(2)
    return (len(x) * math.sqrt(2 * math.pi) * (pairwise - 2 * cross + 1 / math.sqrt(3))).item()


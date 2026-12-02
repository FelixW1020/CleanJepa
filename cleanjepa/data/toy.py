"""Toy square world: the smallest world model task, for checking train -> probe -> plan in minutes.

The world is a 16x16 RGB image with a black background and one white 4x4 square. Its whole state
is the square's position `pos = (x, y)` in [0, 1]^2, and one frame shows the whole state (no
velocity, obstacles, or distractors). An action `a` in [-1, 1]^2 moves the square directly:

    pos_{t+1} = clamp(pos_t + step_size * clamp(a, -1, 1), 0, 1)

Position convention: `x` is the column (left to right) and `y` the row (top to bottom). The square's
top-left pixel is `round((size - square) * pos)`, so `pos = (0, 0)` puts the square in the top-left
corner, `pos = (1, 1)` in the bottom-right corner, and every position keeps the whole square inside
the image. In pixel units the square's centre is `square / 2 + (size - square) * pos`, before the
rounding to whole pixels. Rounding means a frame pins `pos` down to within half a pixel cell,
`0.5 / (size - square)` per axis (1/24 at the defaults).

This is a sanity-check world for the LeWM-style pipeline (`recipes/toy_data.py`,
`recipes/train_wm.py`, `recipes/probe_wm.py`, `recipes/eval_toy.py`), not a benchmark. It is also
the synthetic data of `train_wm.py --synthetic`, `demo_manifold.py`, and the I-JEPA and V-JEPA
recipes without `--data`.
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

STEP_SIZE = 0.15
IMG_SIZE = 16
SQUARE = 4


def step(pos: torch.Tensor, action: torch.Tensor, step_size: float = STEP_SIZE) -> torch.Tensor:
    """Advance the world by one action.

    Args:
        pos: (..., 2) positions (x, y) in [0, 1].
        action: (..., 2) actions; values outside [-1, 1] are clipped, as an environment would.
        step_size: Distance moved per axis by a full action.

    Returns:
        (..., 2) next positions, clamped to [0, 1].
    """
    return (pos + step_size * action.clamp(-1.0, 1.0)).clamp(0.0, 1.0)


def square_corner(pos: torch.Tensor, size: int = IMG_SIZE, square: int = SQUARE) -> torch.Tensor:
    """Top-left pixel (column, row) of the square: (..., 2) positions -> (..., 2) int64."""
    # floor(v + 0.5) rounds halves up; torch.round rounds them to even, which is less predictable.
    return torch.floor(pos.clamp(0.0, 1.0) * (size - square) + 0.5).long()


def render(
    pos: torch.Tensor, size: int = IMG_SIZE, square: int = SQUARE, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Draw the square at each position.

    Args:
        pos: (..., 2) positions (x, y) in [0, 1].
        size: Image height and width H = W.
        square: Side of the white square in pixels.
        dtype: `torch.uint8` gives values {0, 255}; a float dtype gives {0.0, 1.0}.

    Returns:
        (..., 3, H, W) images, channels first, with all three channels equal.
    """
    corner = square_corner(pos, size, square)  # (..., 2)
    grid = torch.arange(size, device=pos.device)  # (H,)
    x0, y0 = corner[..., 0:1], corner[..., 1:2]  # (..., 1) each
    cols = (grid >= x0) & (grid < x0 + square)  # (..., W)
    rows = (grid >= y0) & (grid < y0 + square)  # (..., H)
    mask = rows.unsqueeze(-1) & cols.unsqueeze(-2)  # (..., H, W)
    mask = mask.unsqueeze(-3).expand(*mask.shape[:-2], 3, size, size)  # (..., 3, H, W)
    white = 255 if dtype == torch.uint8 else 1.0
    return mask.to(dtype) * white


def oracle_action(pos: torch.Tensor, goal: torch.Tensor, step_size: float = STEP_SIZE) -> torch.Tensor:
    """Exact one-step move towards the goal, clipped to the action bounds.

    The move reaches `goal` in one step when every axis is within `step_size`, and otherwise in
    `ceil(max_axis |goal - pos| / step_size)` steps, the fewest possible.

    Args:
        pos: (..., 2) current positions.
        goal: (..., 2) goal positions in [0, 1].
        step_size: Distance moved per axis by a full action.

    Returns:
        (..., 2) actions in [-1, 1].
    """
    return ((goal - pos) / step_size).clamp(-1.0, 1.0)


def generate_episodes(
    num_episodes: int, episode_len: int = 16, step_size: float = STEP_SIZE, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random-action episodes, deterministic given the seed.

    Starts are uniform in [0, 1]^2 and actions i.i.d. uniform in [-1, 1]^2. Row t holds the position
    of frame t and the action from frame t to frame t + 1, so `pos[:, t + 1] = step(pos[:, t],
    action[:, t])`. The last action of each episode is drawn like the others; its result is simply
    not recorded.

    Returns:
        pos (E, T, 2) and action (E, T, 2) float32, with E = num_episodes and T = episode_len.
    """
    g = torch.Generator().manual_seed(seed)
    start = torch.rand(num_episodes, 2, generator=g)
    action = torch.rand(num_episodes, episode_len, 2, generator=g) * 2.0 - 1.0
    pos = [start]
    for t in range(episode_len - 1):
        pos.append(step(pos[-1], action[:, t], step_size))
    return torch.stack(pos, dim=1), action


class ToyTrajectoryDataset(Dataset):
    """Random-action episodes of the toy square world, one episode per item.

    Each item is a dict with `pixels` (T, 3, H, W) float in [0, 1] (not ImageNet-normalized),
    `action` (T, 2) raw actions in [-1, 1], and `pos` (T, 2). `train_wm.py --synthetic` trains on
    it with ImageNet-normalized pixels (as for the HDF5 export) and raw actions; for normalized
    actions and planning (`eval_toy.py`), export the episodes to HDF5 with `recipes/toy_data.py`.

    Args:
        num_episodes: Number of episodes E.
        episode_len: Frames per episode T.
        size: Image height and width.
        step_size: Distance moved per axis by a full action.
        seed: Seed for starts and actions.
    """

    def __init__(
        self,
        num_episodes: int = 1000,
        episode_len: int = 16,
        size: int = IMG_SIZE,
        step_size: float = STEP_SIZE,
        seed: int = 0,
    ):
        super().__init__()
        self.size = size
        self.pos, self.action = generate_episodes(num_episodes, episode_len, step_size, seed)

    def __len__(self) -> int:
        return self.pos.size(0)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        pos = self.pos[idx]
        return {"pixels": render(pos, self.size), "action": self.action[idx], "pos": pos}

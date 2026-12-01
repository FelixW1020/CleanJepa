"""Helpers shared by the CEM, MPPI, and gradient planners."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn

from cleanjepa.models.jepa import JEPAWorldModel


@contextmanager
def eval_mode(model: nn.Module) -> Iterator[None]:
    """Run `model` in eval mode, then restore every submodule's previous mode.

    In train mode, dropout makes planning costs noisy and each forward pass would update the
    BatchNorm running statistics, so planning would silently change the model.
    """
    previous = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, training in previous:
            module.training = training


@torch.no_grad()
def prepare_context(
    model: JEPAWorldModel,
    init_pixels: torch.Tensor,
    goal_pixels: torch.Tensor,
    action_dim: int,
    past_actions: torch.Tensor | None,
    num_candidates: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode the history and goal, and repeat the history for S candidate plans.

    Args:
        model: World model in eval mode.
        init_pixels: (B, H, C, H_img, W_img) history frames.
        goal_pixels: (B, 1, C, H_img, W_img) goal frame.
        action_dim: Action dimension A.
        past_actions: Optional (B, H - 1, A) actions between history frames (zeros if omitted).
        num_candidates: Number of candidate plans S per batch item.

    Returns:
        Initial latents (B * S, H, ...), past actions (B * S, H - 1, A), and goal latents (B, 1, ...).
    """
    B, H = init_pixels.shape[:2]
    S = num_candidates
    # H history frames have H - 1 transitions between them; action[H - 1] is the first planned action.
    # Any other length would silently shift every planned action in time.
    expected = (B, H - 1, action_dim)
    if past_actions is None:
        past_actions = torch.zeros(expected, device=init_pixels.device)
    elif tuple(past_actions.shape) != expected:
        raise ValueError(f"past_actions must have shape (B, H - 1, A) = {expected}, got {tuple(past_actions.shape)}")

    init_emb = model.encode_pixels(init_pixels)  # (B, H, ...)
    goal_emb = model.encode_pixels(goal_pixels)[:, -1:]  # (B, 1, ...)
    return init_emb.repeat_interleave(S, dim=0), past_actions.repeat_interleave(S, dim=0), goal_emb

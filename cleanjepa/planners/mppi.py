"""Batched Model Predictive Path Integral (MPPI) planner for latent JEPA world models."""

from __future__ import annotations

import torch

from cleanjepa.models.jepa import JEPAWorldModel


class MPPISolver:
    """Zero-shot latent-space MPC planner using MPPI (importance-weighted softmax over costs).

    Args:
        model: Trained JEPAWorldModel.
        horizon: Number of future action steps to optimize.
        num_samples: Candidate trajectories sampled per iteration.
        n_steps: Number of MPPI refinement iterations.
        temperature: Softmax inverse temperature lambda (smaller -> greedier toward lowest cost).
        noise_std: Sampling standard deviation for action perturbations.
        action_clip: Optional symmetric bound [-action_clip, action_clip] on sampled actions.
    """

    def __init__(
        self,
        model: JEPAWorldModel,
        horizon: int = 5,
        num_samples: int = 300,
        n_steps: int = 20,
        temperature: float = 0.5,
        noise_std: float = 1.0,
        action_clip: float | None = None,
    ):
        self.model = model
        self.horizon = horizon
        self.num_samples = num_samples
        self.n_steps = n_steps
        self.temperature = temperature
        self.noise_std = noise_std
        self.action_clip = action_clip

    @torch.no_grad()
    def plan(
        self,
        init_pixels: torch.Tensor,
        goal_pixels: torch.Tensor,
        action_dim: int,
        past_actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Optimize an action sequence of shape (B, horizon, action_dim) to reach goal_pixels."""
        B, H = init_pixels.shape[:2]
        S = self.num_samples
        device = init_pixels.device

        init_emb = self.model.encode_pixels(init_pixels)
        goal_emb = self.model.encode_pixels(goal_pixels)[:, -1]
        init_flat = init_emb.unsqueeze(1).expand(B, S, *init_emb.shape[1:]).reshape(B * S, *init_emb.shape[1:])

        # H history frames have H - 1 transitions between them; action[H - 1] is the first planned action.
        n_past = max(0, H - 1)
        if past_actions is None:
            past_actions = torch.zeros(B, n_past, action_dim, device=device, dtype=init_pixels.dtype)
        else:
            past_actions = past_actions[:, :n_past]
        past_flat = past_actions.unsqueeze(1).expand(B, S, n_past, action_dim).reshape(B * S, n_past, action_dim)

        mean = torch.zeros(B, self.horizon, action_dim, device=device)

        for _ in range(self.n_steps):
            noise = torch.randn(B, S, self.horizon, action_dim, device=device) * self.noise_std
            candidates = mean.unsqueeze(1) + noise
            if self.action_clip is not None:
                candidates = candidates.clamp(-self.action_clip, self.action_clip)

            act_seq = torch.cat([past_flat, candidates.reshape(B * S, self.horizon, action_dim)], dim=1)
            rollout_emb = self.model.rollout(init_flat, act_seq)
            rollout_emb = rollout_emb.reshape(B, S, *rollout_emb.shape[1:])
            costs = self.model.goal_cost(rollout_emb, goal_emb.unsqueeze(1))  # (B, S)

            # Shift costs by min for numerical stability
            shifted = costs - costs.min(dim=1, keepdim=True).values
            weights = torch.softmax(-shifted / max(self.temperature, 1e-6), dim=1)  # (B, S)
            mean = torch.einsum("bs,bsha->bha", weights, candidates)

        return mean

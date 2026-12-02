"""Batched Model Predictive Path Integral (MPPI) planner for latent JEPA world models."""

from __future__ import annotations

import torch

from cleanjepa._utils import eval_mode
from cleanjepa.models.jepa import JEPAWorldModel
from cleanjepa.planners._common import prepare_context


class MPPISolver:
    """Zero-shot latent-space MPC planner using MPPI (importance-weighted softmax over costs).

    Args:
        model: Trained JEPAWorldModel.
        horizon: Number of future action steps to optimize.
        num_samples: Candidate trajectories sampled per iteration.
        n_steps: Number of MPPI refinement iterations.
        temperature: Softmax temperature lambda (smaller -> greedier toward lowest cost).
        noise_std: Sampling standard deviation for action perturbations.
        action_clip: Optional symmetric bound [-action_clip, action_clip] on sampled actions.
        control_cost: Weight gamma of the information-theoretic MPPI control term
            gamma * sum_t mean_t . noise_t / noise_std^2 (Williams et al., 2017). 0 disables it.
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
        control_cost: float = 0.0,
    ):
        self.model = model
        self.horizon = horizon
        self.num_samples = num_samples
        self.n_steps = n_steps
        self.temperature = temperature
        self.noise_std = noise_std
        self.action_clip = action_clip
        self.control_cost = control_cost

    @torch.no_grad()
    def plan(
        self,
        init_pixels: torch.Tensor,
        goal_pixels: torch.Tensor,
        action_dim: int,
        past_actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Optimize an action sequence of shape (B, horizon, action_dim) to reach goal_pixels."""
        with eval_mode(self.model):
            B = init_pixels.size(0)
            S = self.num_samples
            device = init_pixels.device

            init_flat, past_flat, goal_emb = prepare_context(
                self.model, init_pixels, goal_pixels, action_dim, past_actions, S
            )

            mean = torch.zeros(B, self.horizon, action_dim, device=device)

            for _ in range(self.n_steps):
                noise = torch.randn(B, S, self.horizon, action_dim, device=device) * self.noise_std
                candidates = mean.unsqueeze(1) + noise
                if self.action_clip is not None:
                    candidates = candidates.clamp(-self.action_clip, self.action_clip)

                act_seq = torch.cat([past_flat, candidates.reshape(B * S, self.horizon, action_dim)], dim=1)
                rollout_emb = self.model.rollout(init_flat, act_seq)
                rollout_emb = rollout_emb.reshape(B, S, *rollout_emb.shape[1:])
                costs = self.model.goal_cost(rollout_emb, goal_emb)  # (B, S)
                if self.control_cost:
                    # Penalizes samples whose noise pushes along the current mean, as in IT-MPPI.
                    control = (mean.unsqueeze(1) * noise).sum(dim=(2, 3)) / self.noise_std**2
                    costs = costs + self.control_cost * control

                # Shift costs by min for numerical stability
                shifted = costs - costs.min(dim=1, keepdim=True).values
                weights = torch.softmax(-shifted / max(self.temperature, 1e-6), dim=1)  # (B, S)
                mean = torch.einsum("bs,bsha->bha", weights, candidates)

            return mean

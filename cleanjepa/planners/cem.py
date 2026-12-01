"""Batched Cross-Entropy Method (CEM) planner for latent JEPA world models."""

from __future__ import annotations

import torch

from cleanjepa.models.jepa import JEPAWorldModel


class CEMSolver:
    """Zero-shot latent-space MPC planner using Cross-Entropy Method.

    Args:
        model: Trained JEPAWorldModel.
        horizon: Number of future action steps to optimize.
        num_samples: Candidate trajectories sampled per iteration.
        topk: Number of elite trajectories used to refit mean/std.
        n_steps: Number of CEM refinement iterations.
        var_scale: Initial sampling standard deviation.
        min_std: Lower bound on sampling std to avoid premature collapse.
        action_clip: Optional symmetric bound [-action_clip, action_clip] on sampled actions.
    """

    def __init__(
        self,
        model: JEPAWorldModel,
        horizon: int = 5,
        num_samples: int = 300,
        topk: int = 30,
        n_steps: int = 30,
        var_scale: float = 1.0,
        min_std: float = 1e-3,
        action_clip: float | None = None,
    ):
        self.model = model
        self.horizon = horizon
        self.num_samples = num_samples
        self.topk = topk
        self.n_steps = n_steps
        self.var_scale = var_scale
        self.min_std = min_std
        self.action_clip = action_clip

    @torch.no_grad()
    def plan(
        self,
        init_pixels: torch.Tensor,
        goal_pixels: torch.Tensor,
        action_dim: int,
        past_actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Optimize an action sequence of shape (B, horizon, action_dim) to reach goal_pixels.

        Args:
            init_pixels: (B, H, C, H_img, W_img) history frames.
            goal_pixels: (B, 1, C, H_img, W_img) target goal frame.
            action_dim: Dimensionality of each action step.
            past_actions: Optional (B, H - 1, action_dim) past transitions between history frames.
        """
        B, H = init_pixels.shape[:2]
        S = self.num_samples
        device = init_pixels.device

        init_emb = self.model.encode_pixels(init_pixels)  # (B, H, ...)
        goal_emb = self.model.encode_pixels(goal_pixels)[:, -1]  # (B, ...)
        init_flat = init_emb.unsqueeze(1).expand(B, S, *init_emb.shape[1:]).reshape(B * S, *init_emb.shape[1:])

        # H history frames have H - 1 transitions between them; action[H - 1] is the first planned action.
        n_past = max(0, H - 1)
        if past_actions is None:
            past_actions = torch.zeros(B, n_past, action_dim, device=device, dtype=init_pixels.dtype)
        else:
            past_actions = past_actions[:, :n_past]
        past_flat = past_actions.unsqueeze(1).expand(B, S, n_past, action_dim).reshape(B * S, n_past, action_dim)

        mean = torch.zeros(B, self.horizon, action_dim, device=device)
        std = torch.full((B, self.horizon, action_dim), self.var_scale, device=device)

        for _ in range(self.n_steps):
            noise = torch.randn(B, S, self.horizon, action_dim, device=device)
            candidates = mean.unsqueeze(1) + std.unsqueeze(1) * noise  # (B, S, horizon, A)
            if self.action_clip is not None:
                candidates = candidates.clamp(-self.action_clip, self.action_clip)
            act_seq = torch.cat([past_flat, candidates.reshape(B * S, self.horizon, action_dim)], dim=1)

            rollout_emb = self.model.rollout(init_flat, act_seq)
            rollout_emb = rollout_emb.reshape(B, S, *rollout_emb.shape[1:])
            costs = self.model.goal_cost(rollout_emb, goal_emb.unsqueeze(1))  # (B, S)

            elite_idx = costs.topk(self.topk, dim=1, largest=False).indices  # (B, topk)
            gather_idx = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, self.horizon, action_dim)
            elites = torch.gather(candidates, dim=1, index=gather_idx)

            mean = elites.mean(dim=1)
            std = elites.std(dim=1).clamp_min(self.min_std)

        return mean

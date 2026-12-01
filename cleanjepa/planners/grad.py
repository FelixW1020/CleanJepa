"""Differentiable gradient-based latent planner (backprop through world-model rollout)."""

from __future__ import annotations

import torch

from cleanjepa.models.jepa import JEPAWorldModel


class GradientPlanner:
    """Optimizes continuous action sequences directly via gradient descent through latent rollout.

    Args:
        model: Trained JEPAWorldModel.
        horizon: Number of future action steps to optimize.
        n_steps: Number of Adam optimization steps.
        lr: Learning rate for action optimization.
        num_restarts: Number of parallel random initializations per batch item (best is returned).
        action_clip: Optional symmetric bound [-action_clip, action_clip].
    """

    def __init__(
        self,
        model: JEPAWorldModel,
        horizon: int = 5,
        n_steps: int = 40,
        lr: float = 0.1,
        num_restarts: int = 8,
        action_clip: float | None = None,
    ):
        self.model = model
        self.horizon = horizon
        self.n_steps = n_steps
        self.lr = lr
        self.num_restarts = num_restarts
        self.action_clip = action_clip

    def _diff_rollout(self, init_emb: torch.Tensor, action_seq: torch.Tensor) -> torch.Tensor:
        """Differentiable autoregressive rollout (keeps gradients w.r.t. action_seq)."""
        H = init_emb.size(1)
        total_steps = action_seq.size(1)
        emb = init_emb
        act_emb = self.model.encode_actions(action_seq)

        for step in range(H, total_steps + 1):
            ctx_emb = emb[:, -self.model.history_size :]
            ctx_act = act_emb[:, max(0, step - self.model.history_size) : step]
            next_emb = self.model.predict(ctx_emb, ctx_act)[:, -1:]
            emb = torch.cat([emb, next_emb], dim=1)
        return emb

    def plan(
        self,
        init_pixels: torch.Tensor,
        goal_pixels: torch.Tensor,
        action_dim: int,
        past_actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Optimize an action sequence of shape (B, horizon, action_dim) to reach goal_pixels."""
        B, H = init_pixels.shape[:2]
        S = self.num_restarts
        device = init_pixels.device

        # Freeze model params during action optimization
        prev_flags = [p.requires_grad for p in self.model.parameters()]
        for p in self.model.parameters():
            p.requires_grad_(False)

        try:
            with torch.no_grad():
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

            actions = torch.randn(B, S, self.horizon, action_dim, device=device) * 0.1
            actions.requires_grad_(True)
            opt = torch.optim.Adam([actions], lr=self.lr)

            for _ in range(self.n_steps):
                opt.zero_grad(set_to_none=True)
                cand = actions.clamp(-self.action_clip, self.action_clip) if self.action_clip is not None else actions
                act_seq = torch.cat([past_flat, cand.reshape(B * S, self.horizon, action_dim)], dim=1)
                rollout_emb = self._diff_rollout(init_flat, act_seq)
                rollout_emb = rollout_emb.reshape(B, S, *rollout_emb.shape[1:])
                costs = self.model.goal_cost(rollout_emb, goal_emb.unsqueeze(1))  # (B, S)
                costs.sum().backward()
                opt.step()

            with torch.no_grad():
                cand = actions.clamp(-self.action_clip, self.action_clip) if self.action_clip is not None else actions
                act_seq = torch.cat([past_flat, cand.reshape(B * S, self.horizon, action_dim)], dim=1)
                rollout_emb = self._diff_rollout(init_flat, act_seq)
                rollout_emb = rollout_emb.reshape(B, S, *rollout_emb.shape[1:])
                costs = self.model.goal_cost(rollout_emb, goal_emb.unsqueeze(1))
        finally:
            for p, flag in zip(self.model.parameters(), prev_flags, strict=True):
                p.requires_grad_(flag)

        best_idx = costs.argmin(dim=1)
        return cand[torch.arange(B, device=device), best_idx].detach()

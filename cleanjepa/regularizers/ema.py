"""Exponential Moving Average (EMA) target encoder for I-JEPA / V-JEPA."""

from __future__ import annotations

import copy
import math

import torch
from torch import nn


class EMAEncoder(nn.Module):
    """Frozen momentum copy of an online encoder, updated via cosine-scheduled EMA."""

    def __init__(self, online_encoder: nn.Module):
        super().__init__()
        self.target = copy.deepcopy(online_encoder)
        for p in self.target.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, online_encoder: nn.Module, momentum: float) -> None:
        for p_t, p_o in zip(self.target.parameters(), online_encoder.parameters(), strict=True):
            p_t.data.mul_(momentum).add_(p_o.data, alpha=1.0 - momentum)

    @staticmethod
    def cosine_momentum(step: int, total_steps: int, base: float = 0.996, final: float = 1.0) -> float:
        progress = min(max(step / max(total_steps, 1), 0.0), 1.0)
        return final - (final - base) * 0.5 * (1.0 + math.cos(math.pi * progress))

    @torch.no_grad()
    def forward(self, *args, **kwargs):
        return self.target(*args, **kwargs)

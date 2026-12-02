"""Small helpers shared by the library and the recipes."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from torch import nn


@contextmanager
def eval_mode(model: nn.Module) -> Iterator[None]:
    """Run `model` in eval mode, then restore every submodule's previous mode.

    In train mode, dropout makes results noisy and each forward pass would update the
    BatchNorm running statistics, so planning or evaluation would silently change the model.
    """
    previous = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, training in previous:
            module.training = training

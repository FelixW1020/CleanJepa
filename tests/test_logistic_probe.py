"""Tests for the `logistic_probe` classification linear probe in `cleanjepa.evaluation`.

Kept in its own module so the existing `tests/test_evaluation.py` suite is left untouched.
"""

from __future__ import annotations

import torch

from cleanjepa import logistic_probe


def _class_blobs(samples_per_class: int, dim: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Linearly separable Gaussian blobs: three classes with distinct means on separate axes."""
    g = torch.Generator().manual_seed(seed)
    centers = torch.zeros(3, dim)
    centers[0, 0] = 3.0
    centers[1, 1] = 3.0
    centers[2, 2] = 3.0
    y = torch.arange(3).repeat_interleave(samples_per_class)
    z = centers[y] + 0.5 * torch.randn(y.numel(), dim, generator=g)
    return z, y


def test_logistic_probe_separable_classes() -> None:
    train_z, train_y = _class_blobs(60, 8, seed=0)
    test_z, test_y = _class_blobs(40, 8, seed=1)
    out = logistic_probe(train_z, train_y, test_z, test_y)
    assert set(out) == {"acc", "train_acc"}
    acc, train_acc = out["acc"], out["train_acc"]
    assert acc.ndim == 0 and train_acc.ndim == 0
    assert torch.isfinite(acc) and torch.isfinite(train_acc)
    assert not acc.requires_grad and not train_acc.requires_grad
    assert acc.item() > 0.9
    assert train_acc.item() > 0.9


def test_logistic_probe_is_deterministic() -> None:
    train_z, train_y = _class_blobs(30, 8, seed=0)
    test_z, test_y = _class_blobs(20, 8, seed=1)
    first = logistic_probe(train_z, train_y, test_z, test_y)
    second = logistic_probe(train_z, train_y, test_z, test_y)
    assert torch.equal(first["acc"], second["acc"])
    assert torch.equal(first["train_acc"], second["train_acc"])


def test_logistic_probe_accepts_column_labels() -> None:
    train_z, train_y = _class_blobs(30, 8, seed=0)
    test_z, test_y = _class_blobs(20, 8, seed=1)
    flat = logistic_probe(train_z, train_y, test_z, test_y)
    column = logistic_probe(train_z, train_y.unsqueeze(1), test_z, test_y.unsqueeze(1))
    assert torch.equal(flat["acc"], column["acc"])
    assert torch.equal(flat["train_acc"], column["train_acc"])

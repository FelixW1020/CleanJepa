"""Thin, zero-dependency PyTorch acceleration primitives for CleanJepa.

Provides decoupled, opt-in building blocks (TF32/cuDNN fast math, fused AdamW,
selective torch.compile, and GPU batch pixel preprocessing) without hiding the
explicit PyTorch training loop.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from contextlib import AbstractContextManager, nullcontext

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def enable_fast_math() -> None:
    """Enable TF32 matmul/cuDNN and cuDNN autotuner on CUDA (no-op on CPU)."""
    if not torch.cuda.is_available():
        return
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def enable_determinism() -> None:
    """Make repeated runs bit-identical where PyTorch can, at some speed cost.

    Disables TF32 and the cuDNN autotuner, and asks PyTorch for deterministic kernels. Kernels that
    have no deterministic version warn instead of failing. Call this before any CUDA work: cuBLAS
    reads CUBLAS_WORKSPACE_CONFIG when it is first used.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def disable_autocast(device: torch.device) -> AbstractContextManager:
    """Return a context that disables autocast on `device`.

    Casting inputs with `.float()` alone is not enough for FP32 statistics: autocast casts
    matmul/einsum operands back to half precision.
    """
    try:
        return torch.autocast(device_type=device.type, enabled=False)
    except RuntimeError:
        # Older PyTorch rejects backends without autocast (e.g. MPS), so there is nothing to disable.
        return nullcontext()


def make_adamw(
    params: Iterable[torch.nn.Parameter],
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> torch.optim.AdamW:
    """Create AdamW with fused CUDA kernels when supported (eliminates per-tensor launch overhead)."""
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def maybe_compile(module: nn.Module, mode: str = "none") -> nn.Module:
    """Optionally wrap a module with `torch.compile` when mode != 'none'.

    Args:
        module: PyTorch module to compile.
        mode: "none" (no-op), "default", or "reduce-overhead".
    """
    if mode == "none" or not hasattr(torch, "compile"):
        return module
    return torch.compile(module, mode=mode)


def gpu_normalize_pixels(
    pixels: torch.Tensor,
    img_size: int | None = None,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Vectorized GPU preprocessing for image/video batches.

    Converts uint8 [0, 255] (or float [0, 1]) tensors of shape (B, ..., C, H, W)
    to ImageNet-normalized float32, optionally resizing (H, W) -> (img_size, img_size).
    """
    x = pixels.float()
    if pixels.dtype == torch.uint8:
        x = x.mul_(1.0 / 255.0)

    lead = x.shape[:-3]
    C, H, W = x.shape[-3:]
    if img_size is not None and (H != img_size or W != img_size):
        x = F.interpolate(
            x.reshape(-1, C, H, W),
            size=(img_size, img_size),
            mode="bilinear",
            align_corners=False,
        ).reshape(*lead, C, img_size, img_size)

    m = torch.tensor(mean, device=x.device, dtype=x.dtype).view(*([1] * len(lead)), 3, 1, 1)
    s = torch.tensor(std, device=x.device, dtype=x.dtype).view(*([1] * len(lead)), 3, 1, 1)
    return (x - m) / s


def init_distributed() -> tuple[int, int, torch.device]:
    """Initialize DDP when launched via `torchrun`, or return single-process defaults.

    Returns:
        (rank, world_size, device). Zero overhead when WORLD_SIZE == 1.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 1, device

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    return rank, world_size, device


def cleanup_distributed() -> None:
    """Destroy the default distributed process group if initialized."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


class _AllGather(torch.autograd.Function):
    """All-gather along dim 0 whose backward sums the gradients from every rank."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        gathered = [torch.empty_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, x.contiguous())
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        # Every rank's loss depends on this rank's samples. Keeping only the local gradient would,
        # once DDP averages over ranks, shrink the regularizer gradient by 1 / world_size.
        grad = grad.contiguous().clone()
        dist.all_reduce(grad)
        return grad.chunk(dist.get_world_size(), dim=0)[dist.get_rank()]


def all_gather_with_grad(x: torch.Tensor) -> torch.Tensor:
    """Differentiably gather (B, ...) tensors from all DDP ranks into (B * world_size, ...).

    When each rank computes a loss on the gathered batch and DDP averages parameter gradients, the
    result is the full-batch gradient of the loss averaged over ranks. Ranks may therefore draw
    different random SIGReg projections. Every rank must pass the same shape (use `drop_last=True`)
    and run the matching backward pass.
    """
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return x
    return _AllGather.apply(x)

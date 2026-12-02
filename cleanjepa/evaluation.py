"""Evaluation tools for JEPA world models: collapse diagnostics, rollout error, probes, surprise.

- `latent_diagnostics` / `effective_rank`: representation health during training. Low std or low
  effective rank signals collapse; a vanishing temporal delta signals slow-feature collapse.
- `rollout_mse`: open-loop autoregressive latent rollout error per step.
- `ridge_probe`: how linearly decodable ground-truth state (position, velocity, ...) is from latents.
  This is the standard representation test: collapse and missing information both show as low R^2.
- `logistic_probe`: held-out classification accuracy of an L2-regularized logistic-regression head
  fit on latents, for discrete integer class labels.
- `surprise_scores`: one-step latent prediction error per frame. A model that has learned the
  dynamics should be more surprised by physically impossible transitions (violation of expectation).
- `roc_auc`: how well a score separates normal from anomalous samples (0.5 = chance, 1 = perfect).

Always fit probes on training episodes and report them on held-out episodes.
"""

from __future__ import annotations

import torch

from cleanjepa.models.jepa import JEPAWorldModel
from cleanjepa.utils import eval_mode


def _r2(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Per-column coefficient of determination for (M, K) tensors; 1 is perfect, 0 is the mean."""
    residual = (target - pred).square().sum(dim=0)
    total = (target - target.mean(dim=0)).square().sum(dim=0).clamp_min(eps)
    return 1 - residual / total


@torch.no_grad()
def ridge_probe(
    train_z: torch.Tensor,
    train_y: torch.Tensor,
    test_z: torch.Tensor,
    test_y: torch.Tensor,
    l2: float = 1e-3,
) -> dict[str, torch.Tensor]:
    """Fit a ridge-regression probe from latents to targets and score it on held-out samples.

    Solved in closed form in float64 after standardizing latents with training statistics, so the
    result does not depend on optimizer settings.

    Args:
        train_z, test_z: (M, D) latents.
        train_y, test_y: (M, K) targets.
        l2: Ridge penalty, relative to the number of training samples.

    Returns:
        `r2` (K,) per-target test R^2, `r2_mean`, and `train_r2_mean` (a large gap means overfitting).
    """
    z_mean, z_std = train_z.double().mean(0), train_z.double().std(0).clamp_min(1e-8)
    y_mean = train_y.double().mean(0)

    def features(z: torch.Tensor) -> torch.Tensor:
        return (z.double() - z_mean) / z_std

    X, Y = features(train_z), train_y.double() - y_mean
    gram = X.T @ X + l2 * X.size(0) * torch.eye(X.size(1), dtype=X.dtype, device=X.device)
    weight = torch.linalg.solve(gram, X.T @ Y)  # (D, K)
    r2 = _r2(features(test_z) @ weight + y_mean, test_y.double())
    train_r2 = _r2(X @ weight + y_mean, train_y.double())
    return {"r2": r2.float(), "r2_mean": r2.mean().float(), "train_r2_mean": train_r2.mean().float()}


@torch.no_grad()
def logistic_probe(
    train_z: torch.Tensor,
    train_y: torch.Tensor,
    test_z: torch.Tensor,
    test_y: torch.Tensor,
    l2: float = 1e-3,
    steps: int = 200,
    lr: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Fit an L2-regularized multinomial logistic-regression probe on latents and score accuracy.

    Trained with a deterministic full-batch gradient loop (zero-initialized weights, fixed step
    count, no sampling) after standardizing latents with training statistics, so repeated calls on
    identical inputs are bit-identical. The probe runs on precomputed latents, so the encoder that
    produced them is frozen by construction.

    Args:
        train_z, test_z: (M, D) latents.
        train_y, test_y: (M,) or (M, 1) integer class labels in [0, C).
        l2: Weight-decay penalty added to the mean cross-entropy loss (the bias is not penalized).
        steps: Number of full-batch gradient-descent steps.
        lr: Gradient-descent step size.

    Returns:
        `acc` (held-out classification accuracy) and `train_acc` (fit-split accuracy) as scalar
        FP32 tensors; a large gap means overfitting.
    """
    y_train = train_y.long().view(-1)
    y_test = test_y.long().view(-1)
    # Size the head for every label that appears, so a held-out class cannot index out of bounds.
    num_classes = int(torch.maximum(y_train.max(), y_test.max()).item()) + 1

    z_mean, z_std = train_z.double().mean(0), train_z.double().std(0).clamp_min(1e-8)

    def features(z: torch.Tensor) -> torch.Tensor:
        x = (z.double() - z_mean) / z_std
        # Appended constant column gives the probe a bias term.
        ones = torch.ones(x.size(0), 1, dtype=x.dtype, device=x.device)
        return torch.cat([x, ones], dim=1)

    X = features(train_z)
    onehot = torch.zeros(X.size(0), num_classes, dtype=X.dtype, device=X.device)
    onehot.scatter_(1, y_train.unsqueeze(1), 1.0)
    weight = torch.zeros(X.size(1), num_classes, dtype=X.dtype, device=X.device)
    for _ in range(steps):
        prob = torch.softmax(X @ weight, dim=1)
        grad = X.T @ (prob - onehot) / X.size(0)
        grad[:-1] += l2 * weight[:-1]  # the bias row is not penalized
        weight -= lr * grad

    def accuracy(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pred = (features(z) @ weight).argmax(dim=1)
        return (pred == y).float().mean()

    return {"acc": accuracy(test_z, y_test).float(), "train_acc": accuracy(train_z, y_train).float()}


@torch.no_grad()
def surprise_scores(model: JEPAWorldModel, pixels: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """One-step latent prediction error for every frame that has a full history.

    Args:
        pixels: (B, T, C, H, W) frames with T > model.history_size.
        actions: (B, T, A) actions, where actions[:, t] moves frame t to frame t + 1.

    Returns:
        (B, T - history_size) mean squared error between the predicted and the encoded frame,
        for frames history_size .. T - 1, in FP32.
    """
    H, T = model.history_size, pixels.size(1)
    if T <= H:
        raise ValueError(f"Need more than history_size={H} frames, got T={T}")
    with eval_mode(model):
        emb = model.encode_pixels(pixels).float()  # (B, T, D) or (B, T, N, D)
        act = model.encode_actions(actions)
        scores = []
        for t in range(H, T):
            pred = model.predict(emb[:, t - H : t], act[:, t - H : t])[:, -1].float()
            err = (pred - emb[:, t]).square()
            scores.append(err.flatten(1).mean(dim=1))
    return torch.stack(scores, dim=1)


def roc_auc(normal: torch.Tensor, anomalous: torch.Tensor) -> float:
    """Probability that a random anomalous score exceeds a random normal one (ties count half).

    This is the area under the ROC curve, computed exactly with the Mann-Whitney U statistic.
    """
    normal, anomalous = normal.flatten().double(), anomalous.flatten().double()
    if normal.numel() == 0 or anomalous.numel() == 0:
        raise ValueError("Both score sets must be non-empty")
    scores = torch.cat([normal, anomalous])
    # 1-based ranks, averaged over ties: equal scores occupy ranks start..end and share their mean.
    _, inverse, counts = scores.unique(return_inverse=True, return_counts=True)
    ends = counts.cumsum(0).double()
    ranks = ((ends - counts + 1 + ends) / 2)[inverse]
    n_a = anomalous.numel()
    u = ranks[len(normal) :].sum() - n_a * (n_a + 1) / 2
    return (u / (len(normal) * n_a)).item()


def _flatten_samples(emb: torch.Tensor) -> torch.Tensor:
    """Convert (B, D), (B, T, D), or (B, T, N, D) -> (M, D) in FP32 without pooling spatial N."""
    x = emb.detach().float()
    if x.ndim == 4:
        # Pool spatial tokens per frame first so static spatial textures cannot inflate rank/std.
        x = x.mean(dim=2)
    if x.ndim == 3:
        x = x.reshape(-1, x.size(-1))
    elif x.ndim != 2:
        raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(emb.shape)}")
    return x


@torch.no_grad()
def effective_rank(emb: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute Roy & Vetterli spectral effective rank of centered embeddings in [1, min(M, D)].

    This is scale-invariant, so it cannot detect collapse on its own: embeddings that have shrunk
    to near-zero noise can still score high. Always check it together with `emb_std`.

    Args:
        emb: Latent embeddings of shape (B, D), (B, T, D), or (B, T, N, D).
        eps: Numerical floor for eigenvalues and logarithm.

    Returns:
        Scalar FP32 tensor representing effective dimensionality (1.0 = complete rank collapse).
    """
    x = _flatten_samples(emb)
    x = x - x.mean(dim=0, keepdim=True)
    # Eigenvalues of sample covariance are proportional to squared singular values.
    svals = torch.linalg.svdvals(x)
    eigs = svals.square()
    total = eigs.sum()
    if total <= eps:
        return torch.tensor(1.0, device=x.device, dtype=torch.float32)
    p = (eigs / total).clamp_min(eps)
    entropy = -(p * p.log()).sum()
    return entropy.exp()


@torch.no_grad()
def latent_diagnostics(emb: torch.Tensor, eps: float = 1e-6) -> dict[str, torch.Tensor]:
    """Compute representation collapse and temporal dynamics diagnostics in FP32.

    Args:
        emb: Latent embeddings of shape (B, D), (B, T, D), or (B, T, N, D).
        eps: Numerical floor for variance square root.

    Returns:
        Dictionary of detached scalar tensors:
            - `emb_std`: Mean per-dimension standard deviation across samples.
            - `emb_min_std`: Minimum per-dimension std (catches dead dimensions).
            - `eff_rank`: Spectral effective rank in [1, min(M, D)].
            - `delta_norm`: Mean L2 norm of single-step temporal changes (only when T >= 2).
    """
    flat = _flatten_samples(emb)
    std = (flat.var(dim=0, unbiased=False) + eps).sqrt()
    stats: dict[str, torch.Tensor] = {
        "emb_std": std.mean(),
        "emb_min_std": std.min(),
        "eff_rank": effective_rank(emb),
    }

    if emb.ndim >= 3 and emb.size(1) >= 2:
        x = emb.detach().float()
        delta = x[:, 1:] - x[:, :-1]
        stats["delta_norm"] = delta.norm(p=2, dim=-1).mean()

    return stats


@torch.no_grad()
def rollout_mse(
    model: JEPAWorldModel,
    pixels: torch.Tensor,
    actions: torch.Tensor,
    init_steps: int = 1,
) -> dict[str, torch.Tensor]:
    """Measure open-loop autoregressive latent rollout MSE over a trajectory batch.

    Args:
        model: JEPAWorldModel instance.
        pixels: (B, T, C, H, W) trajectory frames with T > init_steps.
        actions: (B, T, A) aligned action sequence.
        init_steps: Number of initial ground-truth frames provided as context (default 1).

    Returns:
        Dictionary with `rollout_mse_1` .. `rollout_mse_{T-init_steps}` and `rollout_mse_mean`.
    """
    T = pixels.size(1)
    if init_steps < 1 or init_steps >= T:
        raise ValueError(f"init_steps={init_steps} must be in [1, T - 1] for T={T}")

    with eval_mode(model):
        gt_emb = model.encode_pixels(pixels)
        pred_emb = model.rollout(gt_emb[:, :init_steps], actions[:, : T - 1])

    err = (pred_emb[:, init_steps:].float() - gt_emb[:, init_steps:].float()).square()
    reduce_dims = (0,) + tuple(range(2, err.ndim))
    per_step = err.mean(dim=reduce_dims)  # (T - init_steps,)

    out: dict[str, torch.Tensor] = {
        f"rollout_mse_{k + 1}": per_step[k] for k in range(per_step.size(0))
    }
    out["rollout_mse_mean"] = per_step.mean()
    return out

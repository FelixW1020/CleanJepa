"""Rebuild JEPA world models (LeWM, DINO-WM, LpWM, token world models) from training checkpoints.

A `recipes/train_wm.py` checkpoint is a dict saved with `torch.save`:

    {"format": "cleanjepa.wm/v1", "model": state_dict, "args": {flag: value},
     "action_stats": {"mean": (A_raw,), "std": (A_raw,)} or None, "data_fingerprint": ...,
     "provenance": ..., "args_resolved": True, "pixel_norm": "imagenet", "epoch": ...,
     "global_step": ..., optimizer state}

Checkpoints written before the format version existed have no "format" key and load as v1. A
checkpoint from a newer, unknown format is refused instead of being misread.

Settings that change computation without changing parameter shapes cannot be recovered from the
weights, so a missing setting falls back to the behavior of the code that wrote the checkpoint:
SiLU projector activation, joint (not factorized) predictor attention, and a projector. Synthetic
runs saved before `args_resolved` existed stored the unresolved image-size defaults (224, 14) but
trained at (56, 7).
"""

from __future__ import annotations

from pathlib import Path

import torch

from cleanjepa.models import FrozenDINOv2Encoder, JEPAWorldModel, ViTEncoder

CHECKPOINT_FORMAT = "cleanjepa.wm/v1"
_KNOWN_FORMATS = {CHECKPOINT_FORMAT}


def check_format(payload: dict) -> None:
    """Raise ValueError if `payload` declares a checkpoint format this version cannot read.

    A payload without a "format" key predates versioning and is read as `cleanjepa.wm/v1`.
    """
    fmt = payload.get("format", CHECKPOINT_FORMAT)
    if fmt not in _KNOWN_FORMATS:
        raise ValueError(
            f"Unsupported checkpoint format {fmt!r}; this version of CleanJepa reads {sorted(_KNOWN_FORMATS)}. "
            "Upgrade CleanJepa to load it."
        )


def build_world_model(cfg: dict, action_dim: int, device: torch.device | str = "cpu") -> JEPAWorldModel:
    """Build an untrained world model with the architecture that a train_wm.py config describes.

    Args:
        cfg: Training arguments (`payload["args"]`), with resolved `img_size` and `patch_size`.
        action_dim: Model action dimension A (raw action dim times frameskip).
        device: Device for the parameters.

    Returns:
        JEPAWorldModel in train mode.
    """
    img_size, patch_size = cfg.get("img_size", 224), cfg.get("patch_size", 14)
    if cfg.get("encoder", "vit") == "dinov2":
        encoder = FrozenDINOv2Encoder(model_name=cfg.get("dinov2_model", "dinov2_vits14"), img_size=img_size)
    else:
        encoder = ViTEncoder(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=cfg["embed_dim"],
            depth=cfg["enc_depth"],
            heads=cfg["enc_heads"],
        )
    return JEPAWorldModel(
        encoder=encoder,
        action_dim=action_dim,
        embed_dim=cfg["embed_dim"],
        history_size=cfg["history_size"],
        representation=cfg["rep"],
        pool=cfg.get("pool", 2),
        head_mode=cfg["head"],
        relu_out=(cfg.get("reg") == "rdmreg"),
        predictor_depth=cfg["pred_depth"],
        predictor_heads=cfg["pred_heads"],
        # Joint and factorized predictors share identical state_dict keys and shapes, so a mismatch
        # here would load without error but run the wrong attention topology.
        factorized_predictor=cfg.get("factorized", False),
        use_projector=not cfg.get("no_projector", False),
        # Checkpoints from before this flag used SiLU; activations have no parameters to detect it.
        projector_act=cfg.get("projector_act", "silu"),
    ).to(device)


def resolve_config(payload: dict) -> dict:
    """Training arguments of a checkpoint, with the image sizes the run actually used."""
    cfg = dict(payload["args"])
    img_size, patch_size = cfg.get("img_size", 224), cfg.get("patch_size", 14)
    if cfg.get("synthetic") and not payload.get("args_resolved", False):
        # Older synthetic runs replaced these two default values without recording it.
        img_size = 56 if img_size == 224 else img_size
        patch_size = 7 if patch_size == 14 else patch_size
    cfg["img_size"], cfg["patch_size"] = img_size, patch_size
    return cfg


def load_world_model(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[JEPAWorldModel, dict, dict[str, torch.Tensor] | None]:
    """Rebuild a trained model from a `recipes/train_wm.py` checkpoint.

    Args:
        path: Checkpoint file.
        device: Device for the model and the loaded tensors.

    Returns:
        (model in eval mode, training args with resolved image sizes, action_stats). `action_stats`
        holds the `mean` and `std` (A_raw,) used to normalize training actions, or None for synthetic
        runs and older checkpoints.
    """
    payload = torch.load(path, map_location=device)
    check_format(payload)
    cfg = resolve_config(payload)
    # The action encoder's first layer maps (A,) actions, so its input width is the action dim.
    action_dim = int(payload["model"]["action_encoder.net.0.weight"].shape[1])
    model = build_world_model(cfg, action_dim, device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, cfg, payload.get("action_stats")

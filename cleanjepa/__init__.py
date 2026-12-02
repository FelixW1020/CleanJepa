"""CleanJepa: minimal, composable PyTorch implementations of JEPA and latent world models."""

from __future__ import annotations

from cleanjepa.accel import (
    all_gather_with_grad,
    cleanup_distributed,
    enable_determinism,
    enable_fast_math,
    gpu_normalize_pixels,
    init_distributed,
    make_adamw,
    maybe_compile,
)
from cleanjepa.metrics import effective_rank, latent_diagnostics, rollout_mse
from cleanjepa.models import (
    ActionEmbedder,
    ARPredictor,
    FrozenDINOv2Encoder,
    JEPAWorldModel,
    MLPProjector,
    TokenPredictor,
    VideoViTEncoder,
    ViTEncoder,
)
from cleanjepa.planners import CEMSolver, GradientPlanner, MPPISolver
from cleanjepa.provenance import file_fingerprint, run_metadata
from cleanjepa.regularizers import (
    EMAEncoder,
    RDMReg,
    SIGReg,
    VICReg,
)

__version__ = "0.1.0"

__all__ = [
    "ActionEmbedder",
    "ARPredictor",
    "CEMSolver",
    "EMAEncoder",
    "FrozenDINOv2Encoder",
    "GradientPlanner",
    "JEPAWorldModel",
    "MLPProjector",
    "MPPISolver",
    "RDMReg",
    "SIGReg",
    "TokenPredictor",
    "VICReg",
    "VideoViTEncoder",
    "ViTEncoder",
    "all_gather_with_grad",
    "cleanup_distributed",
    "effective_rank",
    "enable_determinism",
    "enable_fast_math",
    "file_fingerprint",
    "gpu_normalize_pixels",
    "init_distributed",
    "latent_diagnostics",
    "make_adamw",
    "maybe_compile",
    "rollout_mse",
    "run_metadata",
]

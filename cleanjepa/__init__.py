"""CleanJepa: minimal, composable PyTorch implementations of JEPA and latent world models."""

from cleanjepa.accel import enable_fast_math, gpu_normalize_pixels, make_adamw, maybe_compile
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
from cleanjepa.regularizers import (
    EMAEncoder,
    HoyerChangeReg,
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
    "HoyerChangeReg",
    "JEPAWorldModel",
    "MLPProjector",
    "MPPISolver",
    "RDMReg",
    "SIGReg",
    "TokenPredictor",
    "VICReg",
    "VideoViTEncoder",
    "ViTEncoder",
    "effective_rank",
    "enable_fast_math",
    "gpu_normalize_pixels",
    "latent_diagnostics",
    "make_adamw",
    "maybe_compile",
    "rollout_mse",
]

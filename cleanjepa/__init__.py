"""CleanJepa: minimal, composable PyTorch implementations of JEPA and latent world models."""

from cleanjepa.models import (
    ActionEmbedder,
    ARPredictor,
    JEPAWorldModel,
    MLPProjector,
    TokenPredictor,
    ViTEncoder,
)
from cleanjepa.planners import CEMSolver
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
    "HoyerChangeReg",
    "JEPAWorldModel",
    "MLPProjector",
    "RDMReg",
    "SIGReg",
    "TokenPredictor",
    "VICReg",
    "ViTEncoder",
]

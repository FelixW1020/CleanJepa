"""Frozen-representation evaluation: feature extraction, kNN, linear, attentive, and dense probes."""

from __future__ import annotations

from cleanjepa.probes.checkpoints import (
    SyntheticClusterDataset,
    SyntheticDenseDataset,
    SyntheticVideoClusterDataset,
    infer_encoder_spatial_and_temporal,
    is_video_encoder,
    load_encoder_checkpoint,
    make_random_baseline_encoder,
)
from cleanjepa.probes.classification import (
    AttentiveProbe,
    attentive_probe_evaluate,
    knn_evaluate,
    linear_probe_evaluate,
)
from cleanjepa.probes.dense import (
    DenseLinearProbe,
    eval_dense_probe,
    train_dense_probe,
)
from cleanjepa.probes.extract import (
    extract_features,
    extract_patch_grids,
    extract_token_features,
)

__all__ = [
    "AttentiveProbe",
    "DenseLinearProbe",
    "SyntheticClusterDataset",
    "SyntheticDenseDataset",
    "SyntheticVideoClusterDataset",
    "attentive_probe_evaluate",
    "eval_dense_probe",
    "extract_features",
    "extract_patch_grids",
    "extract_token_features",
    "infer_encoder_spatial_and_temporal",
    "is_video_encoder",
    "knn_evaluate",
    "linear_probe_evaluate",
    "load_encoder_checkpoint",
    "make_random_baseline_encoder",
    "train_dense_probe",
]

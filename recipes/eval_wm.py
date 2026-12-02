"""Preflight check for zero-shot planning evaluation of CleanJepa world models.

Loads a checkpoint, builds the selected planner (`cem` | `mppi` | `grad`), checks that the
checkpoint's actions match the dataset and environment preset, and samples valid start states.

Environment rollouts are NOT implemented yet: this script never runs the planner or an
environment, and reports no success rate.

Requires `pip install -e '.[wm]'`. The HDF5 file is read directly, as in training, because
`stable-worldmodel` 0.1.1 can no longer open HDF5 datasets. Future environment rollouts will need
`stable-worldmodel[env]`. It installs on Python 3.12, but on 3.13 its `labmaze` dependency has to be
built from source with Bazel.

Example:
  python recipes/eval_wm.py --ckpt runs/pusht_lewm/epoch_10.pt --env pusht --data /path/to/pusht_c1.h5 --planner cem
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cleanjepa import (
    CEMSolver,
    FrozenDINOv2Encoder,
    GradientPlanner,
    JEPAWorldModel,
    MPPISolver,
    ViTEncoder,
    file_fingerprint,
    run_metadata,
)

ENV_PRESETS: dict[str, dict] = {
    "tworoom": {"env_name": "swm/TwoRoom-v1", "horizon": 5, "action_block": 5, "eval_budget": 50, "goal_offset": 25},
    "reacher": {"env_name": "swm/ReacherDMControl-v0", "horizon": 5, "action_block": 5, "eval_budget": 50, "goal_offset": 25},
    "pusht": {"env_name": "swm/PushT-v1", "horizon": 5, "action_block": 5, "eval_budget": 50, "goal_offset": 25},
    "cube": {"env_name": "swm/OGBCube-v0", "horizon": 5, "action_block": 5, "eval_budget": 50, "goal_offset": 25},
}


def build_model(cfg: dict, action_dim: int, device: torch.device) -> JEPAWorldModel:
    """Build an untrained model with the architecture that a train_wm.py config describes."""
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


def load_model_from_ckpt(
    ckpt_path: str, device: torch.device
) -> tuple[JEPAWorldModel, dict, dict[str, torch.Tensor] | None]:
    """Rebuild a trained model from a `recipes/train_wm.py` checkpoint.

    Returns:
        (model in eval mode, training args with resolved image sizes, action_stats). `action_stats`
        holds the `mean` and `std` (A_raw,) used to normalize training actions, or None for synthetic
        runs and older checkpoints.
    """
    payload = torch.load(ckpt_path, map_location=device)
    cfg = dict(payload["args"])
    img_size, patch_size = cfg.get("img_size", 224), cfg.get("patch_size", 14)
    if cfg.get("synthetic") and not payload.get("args_resolved", False):
        # Older synthetic runs replaced these two default values without recording it.
        img_size = 56 if img_size == 224 else img_size
        patch_size = 7 if patch_size == 14 else patch_size
    cfg["img_size"], cfg["patch_size"] = img_size, patch_size

    # Infer action_dim directly from saved action_encoder weights
    action_dim = int(payload["model"]["action_encoder.net.0.weight"].shape[1])
    model = build_model(cfg, action_dim, device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, cfg, payload.get("action_stats")


def build_planner(name: str, model: JEPAWorldModel, horizon: int, num_samples: int, n_steps: int):
    if name == "cem":
        return CEMSolver(model, horizon=horizon, num_samples=num_samples, topk=max(1, num_samples // 10), n_steps=n_steps)
    if name == "mppi":
        return MPPISolver(model, horizon=horizon, num_samples=num_samples, n_steps=n_steps)
    if name == "grad":
        return GradientPlanner(model, horizon=horizon, n_steps=n_steps)
    raise ValueError(f"Unknown planner={name!r}")


def check_compatible(cfg: dict, action_dim: int, raw_action_dim: int, action_block: int) -> None:
    """Reject checkpoints whose actions cannot drive the chosen environment."""
    if cfg.get("synthetic"):
        raise SystemExit("This checkpoint was trained on synthetic data, so it cannot be evaluated in an environment.")
    if cfg["frameskip"] != action_block:
        raise SystemExit(f"Checkpoint frameskip={cfg['frameskip']} does not match the environment's action_block={action_block}.")
    if action_dim != raw_action_dim * action_block:
        raise SystemExit(
            f"Checkpoint action_dim={action_dim} does not match the dataset: {raw_action_dim} x {action_block}."
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Preflight-check a checkpoint for planning evaluation (runs no rollouts).")
    p.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint saved by recipes/train_wm.py.")
    p.add_argument("--env", choices=list(ENV_PRESETS), required=True)
    p.add_argument("--data", type=str, required=True, help="Path to HDF5 trajectory file (e.g. pusht_c1.h5).")
    p.add_argument("--planner", choices=["cem", "mppi", "grad"], default="cem")
    p.add_argument("--num-eval", type=int, default=50)
    p.add_argument("--num-samples", type=int, default=300)
    p.add_argument("--n-steps", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default=None, help="Optional JSON output path.")
    args = p.parse_args()

    try:
        import h5py
        import hdf5plugin  # noqa: F401
        import numpy as np
    except ImportError as exc:
        raise SystemExit(f"Install the HDF5 extras (`pip install -e '.[wm]'`) to run eval_wm.py ({exc}).") from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, action_stats = load_model_from_ckpt(args.ckpt, device)
    preset = ENV_PRESETS[args.env]
    planner = build_planner(args.planner, model, preset["horizon"], args.num_samples, args.n_steps)

    with h5py.File(args.data, "r") as f:
        ep_ids = f["episode_idx" if "episode_idx" in f else "ep_idx"][:]
        steps = f["step_idx"][:]
        raw_action_dim = int(f["action"].shape[-1])
    check_compatible(cfg, model.action_encoder.net[0].in_features, raw_action_dim, preset["action_block"])

    # A start is valid if its goal frame, goal_offset steps later, is still in the episode (as in LeWM).
    _, ep_index = np.unique(ep_ids, return_inverse=True)
    max_step = np.zeros(ep_index.max() + 1, dtype=steps.dtype)
    np.maximum.at(max_step, ep_index, steps)
    valid = np.nonzero(steps <= max_step[ep_index] - preset["goal_offset"])[0]
    if len(valid) < args.num_eval:
        raise SystemExit(f"Only {len(valid)} valid start states, but --num-eval is {args.num_eval}.")
    rng = np.random.default_rng(args.seed)
    chosen = np.sort(rng.choice(valid, size=args.num_eval, replace=False))

    print(f"[CleanJepa Preflight] env={args.env} ({preset['env_name']}) tasks={len(chosen)} planner={args.planner} seed={args.seed}")
    print(f"[CleanJepa Preflight] loaded model rep={cfg['rep']} head={cfg['head']} reg={cfg['reg']} on {device}")
    print(f"[CleanJepa Preflight] planner ready: {type(planner).__name__} (horizon={preset['horizon']})")

    has_action_stats = action_stats is not None
    if not has_action_stats:
        print(
            "[CleanJepa Preflight] WARNING: checkpoint has no action_stats, so planned actions cannot be "
            "mapped back to environment units (older checkpoint)."
        )
    result = {
        "ckpt": args.ckpt,
        "env": args.env,
        "rep": cfg["rep"],
        "head": cfg["head"],
        "reg": cfg["reg"],
        "planner": args.planner,
        "seed": args.seed,
        "num_eval": args.num_eval,
        "has_action_stats": has_action_stats,
        "status": "preflight_only",
        "data_fingerprint": file_fingerprint(args.data),
        "provenance": run_metadata(),
    }
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print("[CleanJepa Preflight] done. No environment rollouts were run; this is not a benchmark result.")


if __name__ == "__main__":
    main()

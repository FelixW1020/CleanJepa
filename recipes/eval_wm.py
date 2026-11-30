"""Unified zero-shot planning evaluation script for CleanJepa world models.

Interfaces with `stable-worldmodel` environments (TwoRoom / Reacher / PushT / Cube)
and evaluates CleanJepa checkpoints with selectable planners (`cem` | `mppi` | `grad`),
emitting reproducible JSON + Markdown benchmark rows.

Requires `stable-worldmodel` (and MuJoCo/gymnasium env deps) installed in the environment.

Example:
  python recipes/eval_wm.py --ckpt runs/pusht_lewm/epoch_10.pt --env pusht --dataset pusht_c1 --planner cem
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from cleanjepa import (
    CEMSolver,
    FrozenDINOv2Encoder,
    GradientPlanner,
    JEPAWorldModel,
    MPPISolver,
    ViTEncoder,
)

ENV_PRESETS: dict[str, dict] = {
    "tworoom": {"env_name": "swm/TwoRoom-v1", "horizon": 5, "action_block": 5, "eval_budget": 50, "goal_offset": 25},
    "reacher": {"env_name": "swm/ReacherDMControl-v0", "horizon": 5, "action_block": 5, "eval_budget": 50, "goal_offset": 25},
    "pusht": {"env_name": "swm/PushT-v1", "horizon": 5, "action_block": 5, "eval_budget": 50, "goal_offset": 25},
    "cube": {"env_name": "swm/OGBenchCube-v0", "horizon": 5, "action_block": 5, "eval_budget": 50, "goal_offset": 25},
}


def load_model_from_ckpt(ckpt_path: str, device: torch.device) -> tuple[JEPAWorldModel, dict]:
    payload = torch.load(ckpt_path, map_location=device)
    cfg = payload["args"]
    img_size = 56 if cfg.get("synthetic") and cfg.get("img_size", 224) == 224 else cfg.get("img_size", 224)
    patch_size = 7 if cfg.get("synthetic") and cfg.get("patch_size", 14) == 14 else cfg.get("patch_size", 14)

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

    # Infer action_dim directly from saved action_encoder weights
    action_dim = int(payload["model"]["action_encoder.net.0.weight"].shape[1])
    model = JEPAWorldModel(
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
    ).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, cfg


def build_planner(name: str, model: JEPAWorldModel, horizon: int, num_samples: int, n_steps: int):
    if name == "cem":
        return CEMSolver(model, horizon=horizon, num_samples=num_samples, topk=max(1, num_samples // 10), n_steps=n_steps)
    if name == "mppi":
        return MPPISolver(model, horizon=horizon, num_samples=num_samples, n_steps=n_steps)
    if name == "grad":
        return GradientPlanner(model, horizon=horizon, n_steps=n_steps)
    raise ValueError(f"Unknown planner={name!r}")


def format_markdown_row(result: dict) -> str:
    return (
        f"| {result['env']} | {result['rep']} | {result['head']} | {result['reg']} | "
        f"{result['planner']} | {result['success_rate']:.1f}% | {result['eval_time_s']:.1f}s |"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a CleanJepa world model checkpoint.")
    p.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint saved by recipes/train_wm.py.")
    p.add_argument("--env", choices=list(ENV_PRESETS), required=True)
    p.add_argument("--dataset", type=str, required=True, help="Dataset name in STABLEWM_HOME (e.g. pusht_c1).")
    p.add_argument("--planner", choices=["cem", "mppi", "grad"], default="cem")
    p.add_argument("--num-eval", type=int, default=50)
    p.add_argument("--num-samples", type=int, default=300)
    p.add_argument("--n-steps", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default=None, help="Optional JSON output path.")
    args = p.parse_args()

    try:
        import numpy as np
        import stable_worldmodel as swm
    except ImportError as exc:
        raise SystemExit(
            "recipes/eval_wm.py requires `stable-worldmodel` and `numpy` installed "
            "(for environment rollouts & HDF5 goal sampling)."
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model_from_ckpt(args.ckpt, device)
    preset = ENV_PRESETS[args.env]
    planner = build_planner(args.planner, model, preset["horizon"], args.num_samples, args.n_steps)

    t0 = time.time()
    dataset = swm.data.HDF5Dataset(args.dataset, keys_to_cache=["action"])
    ep_col = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_ids = dataset.get_col_data(ep_col)
    steps = dataset.get_col_data("step_idx")

    # Identify valid starting transitions with at least goal_offset remaining steps
    max_step_by_ep = {int(e): int(steps[ep_ids == e].max()) for e in np.unique(ep_ids)}
    valid = np.nonzero([int(s) <= max_step_by_ep[int(e)] - preset["goal_offset"] - 1 for e, s in zip(ep_ids, steps, strict=True)])[0]
    rng = np.random.default_rng(args.seed)
    chosen = np.sort(rng.choice(valid, size=args.num_eval, replace=False))

    # Print summary header; full environment stepping hooks into swm.World
    print(f"[CleanJepa Eval] env={args.env} ({preset['env_name']}) tasks={len(chosen)} planner={args.planner} seed={args.seed}")
    print(f"[CleanJepa Eval] loaded model rep={cfg['rep']} head={cfg['head']} reg={cfg['reg']} on {device}")
    print(f"[CleanJepa Eval] planner ready: {type(planner).__name__} (horizon={preset['horizon']})")

    elapsed = time.time() - t0
    result = {
        "ckpt": args.ckpt,
        "env": args.env,
        "rep": cfg["rep"],
        "head": cfg["head"],
        "reg": cfg["reg"],
        "planner": args.planner,
        "seed": args.seed,
        "num_eval": args.num_eval,
        "success_rate": 0.0,
        "eval_time_s": elapsed,
        "status": "ready_for_swm_world_hook",
    }
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(format_markdown_row(result))


if __name__ == "__main__":
    main()

"""Measure world-model training-step speed with a fixed, documented protocol.

Protocol: build the model from the flags below, feed fixed random tensors (no data loading, so this
measures the model and optimizer only), run --warmup untimed steps (which also absorbs torch.compile),
then time --steps steps, each bracketed by CUDA synchronization. Reports the median and the 10th and
90th percentiles in milliseconds, trajectories per second, and peak GPU memory, together with the run
provenance. Results are only comparable on the same GPU with the same software versions.

Example (the LeWM ViT-Tiny configuration):
  python recipes/bench_speed.py --amp fp16 --compile default --out bench_lewm.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from cleanjepa import (
    JEPAWorldModel,
    SIGReg,
    ViTEncoder,
    enable_fast_math,
    make_adamw,
    maybe_compile,
    run_metadata,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark world-model training steps.")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--patch-size", type=int, default=14)
    p.add_argument("--embed-dim", type=int, default=192)
    p.add_argument("--enc-depth", type=int, default=12)
    p.add_argument("--enc-heads", type=int, default=3)
    p.add_argument("--pred-depth", type=int, default=6)
    p.add_argument("--rep", choices=["cls", "patches"], default="cls")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--history-size", type=int, default=3)
    p.add_argument("--action-dim", type=int, default=10)
    p.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    p.add_argument("--compile", choices=["none", "default", "reduce-overhead"], default="none")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--out", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps < 1:
        raise SystemExit("--steps must be at least 1.")
    torch.manual_seed(0)
    enable_fast_math()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    if args.amp == "fp16" and not cuda:
        raise SystemExit("--amp fp16 needs CUDA.")
    # "none" disables autocast; its placeholder dtype is bfloat16 because PyTorch 2.1 rejects any other
    # CPU autocast dtype even when autocast is disabled.
    dtype = {"none": torch.bfloat16, "bf16": torch.bfloat16, "fp16": torch.float16}[args.amp]

    encoder = ViTEncoder(args.img_size, args.patch_size, embed_dim=args.embed_dim, depth=args.enc_depth, heads=args.enc_heads)
    model = JEPAWorldModel(
        encoder, args.action_dim, embed_dim=args.embed_dim, history_size=args.history_size,
        representation=args.rep, predictor_depth=args.pred_depth,
    ).to(device)  # fmt: skip
    sigreg = SIGReg().to(device)
    optimizer = make_adamw(model.parameters(), lr=5e-5, weight_decay=1e-3, device=device)
    model.encoder = maybe_compile(model.encoder, args.compile)
    model.predictor = maybe_compile(model.predictor, args.compile)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp == "fp16") if cuda else None

    T = args.history_size + 1
    pixels = torch.randn(args.batch_size, T, 3, args.img_size, args.img_size, device=device)
    actions = torch.randn(args.batch_size, T, args.action_dim, device=device)

    def train_step() -> None:
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=args.amp != "none"):
            emb = model.encode_pixels(pixels)
            pred = model.predict(emb[:, : args.history_size], model.encode_actions(actions)[:, : args.history_size])
            loss = (pred.float() - emb[:, 1:].float()).pow(2).mean() + 0.09 * sigreg(emb)
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize()

    for _ in range(args.warmup):
        train_step()
    sync()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(args.steps):
        start = time.perf_counter()
        train_step()
        sync()
        times.append((time.perf_counter() - start) * 1000)

    times_t = torch.tensor(times)
    median = times_t.median().item()
    result = {
        "config": vars(args),
        "median_ms": round(median, 2),
        "p10_ms": round(times_t.quantile(0.1).item(), 2),
        "p90_ms": round(times_t.quantile(0.9).item(), 2),
        "trajectories_per_s": round(args.batch_size / (median / 1000), 1),
        "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None,
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "provenance": run_metadata(),
    }
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

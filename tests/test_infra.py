"""Acceleration helpers, provenance, determinism, and the speed benchmark."""

import json
import os
import sys

import torch
from helpers import _load_recipe, _tiny_encoder

from cleanjepa import (
    CEMSolver,
    JEPAWorldModel,
    all_gather_with_grad,
    cleanup_distributed,
    enable_fast_math,
    gpu_normalize_pixels,
    init_distributed,
    make_adamw,
    maybe_compile,
)


def test_accel_primitives_and_cem_clip():
    enable_fast_math()
    mod = torch.nn.Linear(8, 8)
    assert maybe_compile(mod, mode="none") is mod
    opt = make_adamw(mod.parameters(), lr=1e-3, weight_decay=1e-2, device=torch.device("cpu"))
    assert isinstance(opt, torch.optim.AdamW)

    raw_u8 = torch.randint(0, 256, (2, 4, 3, 32, 32), dtype=torch.uint8)
    normed = gpu_normalize_pixels(raw_u8, img_size=28)
    assert normed.shape == (2, 4, 3, 28, 28)
    assert normed.dtype == torch.float32
    assert torch.isfinite(normed).all()

    rank, world_size, dev = init_distributed()
    assert rank == 0 and world_size == 1 and isinstance(dev, torch.device)
    x_dist = torch.randn(4, 8, requires_grad=True)
    assert all_gather_with_grad(x_dist) is x_dist
    cleanup_distributed()

    enc = _tiny_encoder()
    model = JEPAWorldModel(
        enc, action_dim=2, embed_dim=32, history_size=2,
        predictor_depth=1, predictor_heads=4, predictor_dim_head=8, predictor_mlp_dim=64, projector_hidden_dim=64,
    ).eval()
    cem = CEMSolver(model, horizon=3, num_samples=16, topk=4, n_steps=2, action_clip=0.5)
    plan = cem.plan(torch.randn(2, 1, 3, 28, 28), torch.randn(2, 1, 3, 28, 28), action_dim=2)
    assert plan.abs().max() <= 0.5 + 1e-5


def test_provenance_and_dataset_fingerprint(tmp_path):
    from cleanjepa import file_fingerprint, run_metadata

    meta = run_metadata()
    for key in ("git_commit", "git_dirty", "python", "torch", "device", "argv", "deterministic", "time_utc"):
        assert key in meta
    json.dumps(meta)  # Must be storable in JSON results.
    data = tmp_path / "data.bin"
    data.write_bytes(bytes(range(256)) * 50_000)
    first = file_fingerprint(data, chunk=1024)
    assert first == file_fingerprint(data, chunk=1024)
    with data.open("r+b") as f:  # One changed byte in the middle is detected.
        f.seek(len(bytes(range(256)) * 25_000))
        f.write(b"\xff")
    assert file_fingerprint(data, chunk=1024) != first


def test_enable_determinism_sets_and_restores_flags():
    from cleanjepa import enable_determinism

    saved = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    try:
        enable_determinism()
        assert torch.are_deterministic_algorithms_enabled() and not torch.backends.cudnn.benchmark
        assert torch.backends.cudnn.deterministic and os.environ["CUBLAS_WORKSPACE_CONFIG"]
    finally:
        torch.use_deterministic_algorithms(saved[0])
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = saved[1], saved[2]


def test_bench_speed_reports_protocol(monkeypatch, tmp_path):
    out = tmp_path / "bench.json"
    argv = ["bench_speed.py", "--img-size", "28", "--patch-size", "7", "--embed-dim", "32", "--enc-depth", "1"]
    argv += ["--enc-heads", "4", "--pred-depth", "1", "--batch-size", "2", "--warmup", "1", "--steps", "3", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    _load_recipe("bench_speed").main()
    result = json.loads(out.read_text())
    assert result["p10_ms"] <= result["median_ms"] <= result["p90_ms"]
    assert result["config"]["steps"] == 3 and "provenance" in result


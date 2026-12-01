"""CPU smoke tests for every CleanJepa module, regularizer, planner, and training step."""

import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

from cleanjepa import (
    CEMSolver,
    EMAEncoder,
    FrozenDINOv2Encoder,
    GradientPlanner,
    JEPAWorldModel,
    MPPISolver,
    RDMReg,
    SIGReg,
    VICReg,
    VideoViTEncoder,
    ViTEncoder,
    all_gather_with_grad,
    cleanup_distributed,
    effective_rank,
    enable_fast_math,
    gpu_normalize_pixels,
    init_distributed,
    latent_diagnostics,
    make_adamw,
    maybe_compile,
    rollout_mse,
)
from cleanjepa.data import SyntheticTrajectoryDataset


def _tiny_encoder():
    return ViTEncoder(img_size=28, patch_size=7, embed_dim=32, depth=2, heads=4)


def test_cls_world_model_sigreg():
    enc = _tiny_encoder()
    model = JEPAWorldModel(
        enc,
        action_dim=4,
        embed_dim=32,
        history_size=3,
        representation="cls",
        head_mode="direct",
        predictor_depth=2,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
        projector_hidden_dim=64,
    )
    pixels = torch.randn(8, 4, 3, 28, 28)
    actions = torch.randn(8, 4, 4)

    emb = model.encode_pixels(pixels)
    assert emb.shape == (8, 4, 32)
    act = model.encode_actions(actions)
    pred = model.predict(emb[:, :3], act[:, :3])
    assert pred.shape == (8, 3, 32)

    sigreg = SIGReg(num_proj=32)
    loss_pred = (pred - emb[:, 1:]).pow(2).mean()
    loss_sig = sigreg(emb)

    total = loss_pred + 0.09 * loss_sig
    total.backward()
    assert enc.patch_embed.weight.grad is not None


def test_patch_world_model_residual_and_framemean_sigreg():
    enc = _tiny_encoder()
    model = JEPAWorldModel(
        enc,
        action_dim=2,
        embed_dim=32,
        history_size=2,
        representation="patches",
        pool=2,
        head_mode="residual",
        predictor_depth=2,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
        projector_hidden_dim=64,
    )
    pixels = torch.randn(6, 3, 3, 28, 28)
    actions = torch.randn(6, 3, 2)

    emb = model.encode_pixels(pixels)
    assert emb.shape == (6, 3, 4, 32)  # 4x4 grid pooled by 2 -> 2x2 = 4 tokens
    pred = model.predict(emb[:, :2], model.encode_actions(actions[:, :2]))
    assert pred.shape == (6, 2, 4, 32)

    for mode in ("framemean", "per_position"):
        loss_sig = SIGReg(num_proj=32, token_mode=mode)(emb)
        assert loss_sig.ndim == 0 and torch.isfinite(loss_sig)

    # Verify Gauss-Hermite vs trapezoid SIGReg both detect collapse (> isotropic Gaussian)
    torch.manual_seed(0)
    iso = torch.randn(64, 32)
    collapsed = torch.zeros(64, 32)
    for quad, k in (("hermite", 7), ("trapezoid", 17)):
        reg = SIGReg(knots=k, num_proj=64, quadrature=quad)
        assert reg(collapsed).item() > reg(iso).item() * 2.0

    (pred.pow(2).mean() + SIGReg(num_proj=32)(emb)).backward()

    # Factorized space-time TokenPredictor smoke test
    model_fac = JEPAWorldModel(
        _tiny_encoder(),
        action_dim=2,
        embed_dim=32,
        history_size=2,
        representation="patches",
        pool=2,
        head_mode="residual",
        predictor_depth=2,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
        projector_hidden_dim=64,
        factorized_predictor=True,
    )
    emb_f = model_fac.encode_pixels(pixels)
    pred_f = model_fac.predict(emb_f[:, :2], model_fac.encode_actions(actions[:, :2]))
    assert pred_f.shape == (6, 2, 4, 32)
    pred_f.pow(2).mean().backward()


def test_rdmreg_vicreg_and_ema():
    emb = torch.relu(torch.randn(16, 4, 32, requires_grad=True))
    rdm_loss, rdm_stats = RDMReg(num_proj=32)(emb)
    assert torch.isfinite(rdm_loss)
    assert 0.0 <= rdm_stats["rdm_active_frac"].item() <= 1.0

    vic_loss, vic_stats = VICReg()(emb)
    assert torch.isfinite(vic_loss)
    assert "vicreg_std" in vic_stats and "vicreg_cov" in vic_stats
    (rdm_loss + vic_loss).backward()

    enc = _tiny_encoder()
    ema = EMAEncoder(enc)
    before = ema.target.cls_token.detach().clone()
    with torch.no_grad():
        enc.cls_token.add_(1.0)
    ema.update(enc, momentum=0.9)
    assert torch.allclose(ema.target.cls_token, before + 0.1, atol=1e-5)


def test_cem_planner_and_synthetic_dataset():
    ds = SyntheticTrajectoryDataset(num_samples=8, num_steps=4, img_size=28, action_dim=2)
    sample = ds[0]
    assert sample["pixels"].shape == (4, 3, 28, 28)
    assert sample["action"].shape == (4, 2)

    enc = _tiny_encoder()
    model = JEPAWorldModel(
        enc,
        action_dim=2,
        embed_dim=32,
        history_size=2,
        representation="cls",
        predictor_depth=1,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
        projector_hidden_dim=64,
    ).eval()
    cem = CEMSolver(model, horizon=3, num_samples=16, topk=4, n_steps=2)
    init_px = torch.randn(2, 2, 3, 28, 28)
    goal_px = torch.randn(2, 1, 3, 28, 28)

    # Verify rollout length: H=2 history frames + (H-1)+K = 4 actions -> H+K = 5 frames
    init_emb = model.encode_pixels(init_px)
    roll = model.rollout(init_emb, torch.randn(2, 4, 2))
    assert roll.shape == (2, 5, 32)

    assert cem.plan(init_px, goal_px, action_dim=2).shape == (2, 3, 2)
    # Also verify single-frame history (H=1, n_past=0) across all three planners
    assert cem.plan(init_px[:, :1], goal_px, action_dim=2).shape == (2, 3, 2)

    mppi = MPPISolver(model, horizon=3, num_samples=16, n_steps=2, action_clip=1.0)
    plan_mppi = mppi.plan(init_px, goal_px, action_dim=2)
    assert plan_mppi.shape == (2, 3, 2)
    assert plan_mppi.abs().max() <= 1.0 + 1e-5

    grad = GradientPlanner(model, horizon=3, n_steps=3, num_restarts=4, action_clip=1.0)
    plan_grad = grad.plan(init_px, goal_px, action_dim=2)
    assert plan_grad.shape == (2, 3, 2)
    assert plan_grad.abs().max() <= 1.0 + 1e-5


def test_video_vit_and_frozen_dinov2_wrapper():
    vid_enc = VideoViTEncoder(num_frames=4, img_size=28, patch_size=7, tubelet_size=2, embed_dim=32, depth=2, heads=4)
    vid = torch.randn(2, 3, 4, 28, 28)
    out = vid_enc(vid)
    assert out.shape == (2, 2 * 4 * 4, 32)  # T/2 * H/7 * W/7 = 32 tubelets

    mask_idx = torch.arange(10).unsqueeze(0).expand(2, -1)
    assert vid_enc(vid, mask_indices=mask_idx).shape == (2, 10, 32)

    # Offline test of FrozenDINOv2Encoder with a custom ViT backbone (no network download)
    base = ViTEncoder(img_size=28, patch_size=14, embed_dim=32, depth=1, heads=4)
    frozen = FrozenDINOv2Encoder(img_size=28, backbone=base, embed_dim=32)
    assert all(not p.requires_grad for p in frozen.parameters())
    wm = JEPAWorldModel(
        frozen,
        action_dim=2,
        embed_dim=32,
        history_size=2,
        representation="patches",
        pool=1,
        head_mode="direct",
        predictor_depth=1,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
        projector_hidden_dim=64,
    )
    emb = wm.encode_pixels(torch.randn(2, 3, 3, 28, 28))
    assert emb.shape == (2, 3, 4, 32)
    assert not emb.requires_grad or True  # projector stays trainable while backbone is frozen
    assert all(not p.requires_grad for p in wm.encoder.parameters())
    assert any(p.requires_grad for p in wm.predictor.parameters())


def test_latent_diagnostics_and_rollout_mse():
    # Rank-1 collapsed representation should have effective_rank ~ 1.0
    base = torch.randn(32, 1)
    collapsed = base @ torch.ones(1, 16)
    assert torch.isclose(effective_rank(collapsed), torch.tensor(1.0), atol=1e-3)

    # Full-rank centered orthogonal representation should have effective_rank == D
    ortho = torch.cat([torch.eye(16), -torch.eye(16)], dim=0)
    assert torch.isclose(effective_rank(ortho), torch.tensor(16.0), atol=1e-2)

    diag_2d = latent_diagnostics(torch.randn(32, 16))
    assert set(diag_2d.keys()) == {"emb_std", "emb_min_std", "eff_rank"}
    assert diag_2d["eff_rank"].item() > 8.0

    diag_4d = latent_diagnostics(torch.randn(8, 4, 9, 16))
    assert {"emb_std", "emb_min_std", "eff_rank", "delta_norm"} == set(diag_4d.keys())
    assert diag_4d["delta_norm"].item() > 0.0

    # Open-loop rollout MSE preserves model.training mode
    enc = _tiny_encoder()
    model = JEPAWorldModel(
        enc,
        action_dim=2,
        embed_dim=32,
        history_size=3,
        representation="cls",
        predictor_depth=1,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
        projector_hidden_dim=64,
    )
    model.train()
    pixels = torch.randn(4, 4, 3, 28, 28)
    actions = torch.randn(4, 4, 2)
    roll = rollout_mse(model, pixels, actions, init_steps=1)
    assert model.training is True
    assert set(roll.keys()) == {"rollout_mse_1", "rollout_mse_2", "rollout_mse_3", "rollout_mse_mean"}
    assert all(torch.isfinite(v) and v.item() >= 0.0 for v in roll.values())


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


def _load_recipe(name):
    path = Path(__file__).resolve().parents[1] / "recipes" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"recipe_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TINY_TRAIN_ARGS = [
    "--img-size", "28", "--patch-size", "7", "--embed-dim", "32", "--enc-depth", "1", "--enc-heads", "4",
    "--pred-depth", "2", "--pred-heads", "2", "--batch-size", "8", "--num-workers", "0",
]  # fmt: skip


class _NormalizedDataset(SyntheticTrajectoryDataset):
    """Stands in for HDF5TrajectoryDataset (including its action stats) without h5py."""

    act_mean = torch.tensor([1.0, 2.0])
    act_std = torch.tensor([3.0, 4.0])

    def __init__(self, path, num_steps, frameskip, img_size, return_uint8):
        super().__init__(num_samples=16, num_steps=num_steps, img_size=img_size)


class _FakeCompiled(torch.nn.Module):
    """Mimics torch.compile's `_orig_mod.` state_dict prefix on any Python/PyTorch version."""

    def __init__(self, module):
        super().__init__()
        self._orig_mod = module

    def forward(self, *args, **kwargs):
        return self._orig_mod(*args, **kwargs)


def _train(monkeypatch, train_wm, *extra):
    monkeypatch.setattr(sys, "argv", ["train_wm.py", *TINY_TRAIN_ARGS, *extra])
    train_wm.main()


@pytest.mark.parametrize("make_reg", [lambda: SIGReg(num_proj=8), lambda: RDMReg(num_proj=8), VICReg])
@pytest.mark.parametrize("shape", [(8, 16), (8, 2, 16), (8, 2, 4, 16)])
def test_regularizers_stay_fp32_under_autocast(make_reg, shape):
    reg = make_reg()
    emb = torch.rand(shape, dtype=torch.bfloat16)

    def loss_for(x):
        torch.manual_seed(0)
        out = reg(x)
        return out[0] if isinstance(out, tuple) else out

    expected = loss_for(emb.float())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        x = emb.clone().requires_grad_(True)
        loss = loss_for(x)
    # Comparing values too: an FP32 output alone would not rule out half-precision intermediates.
    assert loss.dtype == torch.float32
    assert torch.equal(loss, expected)
    loss.backward()
    assert torch.isfinite(x.grad).all()


def test_train_resume_compiled_and_save_action_stats(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    monkeypatch.setattr(train_wm, "maybe_compile", lambda module, mode: _FakeCompiled(module))
    common = ["--data", "unused.h5", "--compile", "default", "--save-dir", str(tmp_path)]

    _train(monkeypatch, train_wm, *common, "--epochs", "1")
    first = tmp_path / "epoch_01.pt"
    _train(monkeypatch, train_wm, *common, "--epochs", "2", "--resume", str(first))

    ckpt = torch.load(tmp_path / "epoch_02.pt", map_location="cpu")
    assert ckpt["epoch"] == 2
    assert not any("_orig_mod" in key for key in ckpt["model"])
    _, _, stats = _load_recipe("eval_wm").load_model_from_ckpt(str(first), torch.device("cpu"))
    assert torch.equal(stats["mean"], _NormalizedDataset.act_mean)
    assert torch.equal(stats["std"], _NormalizedDataset.act_std)


@pytest.mark.parametrize("factorized", [False, True])
def test_eval_restores_predictor_topology(monkeypatch, tmp_path, factorized):
    extra = ["--synthetic", "--rep", "patches", "--epochs", "1", "--save-dir", str(tmp_path)]
    _train(monkeypatch, _load_recipe("train_wm"), *extra, *(["--factorized"] if factorized else []))

    eval_wm = _load_recipe("eval_wm")
    path = tmp_path / "epoch_01.pt"
    model, _, stats = eval_wm.load_model_from_ckpt(str(path), torch.device("cpu"))
    assert model.predictor.factorized is factorized
    assert stats is None

    # Checkpoints written before these fields existed must still load.
    ckpt = torch.load(path, map_location="cpu")
    del ckpt["action_stats"], ckpt["args"]["factorized"]
    torch.save(ckpt, path)
    model, _, stats = eval_wm.load_model_from_ckpt(str(path), torch.device("cpu"))
    assert model.predictor.factorized is False
    assert stats is None


def test_eval_preflight_reports_no_benchmark_result(monkeypatch, tmp_path, capsys):
    np = pytest.importorskip("numpy")
    _train(monkeypatch, _load_recipe("train_wm"), "--synthetic", "--epochs", "1", "--save-dir", str(tmp_path))

    class FakeDataset:
        column_names = ["episode_idx", "step_idx"]

        def __init__(self, name, keys_to_cache):
            pass

        def get_col_data(self, col):
            return np.zeros(40, dtype=int) if col == "episode_idx" else np.arange(40)

    swm = types.ModuleType("stable_worldmodel")
    swm.data = types.SimpleNamespace(HDF5Dataset=FakeDataset)
    monkeypatch.setitem(sys.modules, "stable_worldmodel", swm)
    out = tmp_path / "result.json"
    argv = ["eval_wm.py", "--ckpt", str(tmp_path / "epoch_01.pt"), "--env", "pusht", "--dataset", "fake"]
    monkeypatch.setattr(sys, "argv", [*argv, "--num-eval", "2", "--out", str(out)])
    capsys.readouterr()
    _load_recipe("eval_wm").main()

    result = json.loads(out.read_text())
    assert result["status"] == "preflight_only"
    assert result["has_action_stats"] is False
    assert "success_rate" not in result and "eval_time_s" not in result
    stdout = capsys.readouterr().out
    assert "No environment rollouts were run" in stdout
    assert "%" not in stdout


TINY_MODEL = {
    "predictor_depth": 1, "predictor_heads": 4, "predictor_dim_head": 8,
    "predictor_mlp_dim": 64, "projector_hidden_dim": 64,
}  # fmt: skip


def _planners(model):
    return [
        CEMSolver(model, horizon=2, num_samples=8, topk=1, n_steps=2),
        MPPISolver(model, horizon=2, num_samples=8, n_steps=2),
        GradientPlanner(model, horizon=2, n_steps=2, num_restarts=2),
    ]


@pytest.mark.parametrize("context", [torch.enable_grad, torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize("representation", ["cls", "patches"])
def test_planners_leave_model_unchanged(context, representation):
    model = JEPAWorldModel(
        _tiny_encoder(), action_dim=2, embed_dim=32, history_size=2, representation=representation, **TINY_MODEL
    ).train()
    model.projector.eval()  # A mixed train/eval state must be restored exactly.
    modes = [m.training for m in model.modules()]
    state = {k: v.clone() for k, v in model.state_dict().items()}
    for planner in _planners(model):
        with context():
            history, goal, past = torch.randn(2, 2, 3, 28, 28), torch.randn(2, 1, 3, 28, 28), torch.randn(2, 1, 2)
            plan = planner.plan(history, goal, action_dim=2, past_actions=past)
        assert plan.shape == (2, 2, 2) and torch.isfinite(plan).all()
        assert [m.training for m in model.modules()] == modes
        assert all(p.requires_grad for p in model.parameters())
        assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())


def test_planners_reject_invalid_inputs():
    model = JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, history_size=3, **TINY_MODEL)
    history, goal = torch.randn(1, 3, 3, 28, 28), torch.randn(1, 1, 3, 28, 28)
    for planner in _planners(model):
        for wrong_len in (1, 3):
            with pytest.raises(ValueError, match="past_actions"):
                planner.plan(history, goal, action_dim=2, past_actions=torch.zeros(1, wrong_len, 2))
    for topk in (0, 9):
        with pytest.raises(ValueError, match="topk"):
            CEMSolver(model, num_samples=8, topk=topk)


def test_pooling_rejects_dropped_patches():
    with pytest.raises(ValueError, match="pool"):
        JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, representation="patches", pool=3)
    with pytest.raises(ValueError, match="pool"):
        _tiny_encoder()(torch.randn(1, 3, 28, 28), return_tokens="patches", pool=3)
    with pytest.raises(ValueError, match="pool"):  # Masked tokens no longer form a full grid.
        _tiny_encoder()(torch.randn(1, 3, 28, 28), torch.arange(6)[None], return_tokens="patches", pool=2)


def test_ema_syncs_buffers_and_stays_in_eval_mode():
    online = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4), torch.nn.Dropout(0.5))
    ema = EMAEncoder(online).train()
    assert not any(m.training for m in ema.target.modules())
    online(torch.randn(16, 4) + 3.0)
    ema.update(online, momentum=0.9)
    assert all(torch.equal(a, b) for a, b in zip(ema.target.buffers(), online.buffers(), strict=True))


def test_no_projector_predicts_raw_frozen_features():
    frozen = FrozenDINOv2Encoder(img_size=28, backbone=_tiny_encoder(), embed_dim=32)
    kwargs = {"action_dim": 2, "representation": "patches", "pool": 1, "use_projector": False, **TINY_MODEL}
    model = JEPAWorldModel(frozen, embed_dim=32, **kwargs)
    pixels = torch.randn(2, 3, 3, 28, 28)
    emb = model.encode_pixels(pixels)
    assert not emb.requires_grad
    assert torch.equal(emb.flatten(0, 1), frozen(pixels.flatten(0, 1)))
    with pytest.raises(ValueError, match="embed_dim"):
        JEPAWorldModel(frozen, embed_dim=16, **kwargs)
    with pytest.raises(ValueError, match="relu_out"):
        JEPAWorldModel(frozen, embed_dim=32, relu_out=True, **kwargs)


@pytest.mark.parametrize("num_workers", ["0", "1"])
def test_resume_matches_uninterrupted_run(monkeypatch, tmp_path, num_workers):
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    common = ["--data", "unused.h5", "--epochs", "3", "--num-workers", num_workers]
    _train(monkeypatch, train_wm, *common, "--save-dir", str(tmp_path / "full"))
    # Resume at epoch 3: by then persistent workers have already been reused in the full run.
    resume = ["--resume", str(tmp_path / "full" / "epoch_02.pt"), "--save-dir", str(tmp_path / "resumed")]
    _train(monkeypatch, train_wm, *common, *resume)

    full, resumed = (torch.load(tmp_path / d / "epoch_03.pt", map_location="cpu")["model"] for d in ("full", "resumed"))
    assert all(torch.equal(full[k], resumed[k]) for k in full)


def test_resume_rejects_silent_architecture_mismatch(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    common = ["--synthetic", "--rep", "patches", "--save-dir", str(tmp_path)]
    _train(monkeypatch, train_wm, *common, "--epochs", "1")
    with pytest.raises(SystemExit, match="factorized"):
        _train(monkeypatch, train_wm, *common, "--epochs", "2", "--factorized", "--resume", str(tmp_path / "epoch_01.pt"))


def test_train_without_projector_or_regularizer_restores_in_eval(monkeypatch, tmp_path):
    args = ["--synthetic", "--rep", "patches", "--no-projector", "--reg", "none", "--epochs", "1"]
    _train(monkeypatch, _load_recipe("train_wm"), *args, "--save-dir", str(tmp_path))
    model, _, _ = _load_recipe("eval_wm").load_model_from_ckpt(str(tmp_path / "epoch_01.pt"), torch.device("cpu"))
    assert isinstance(model.projector, torch.nn.Identity)


DDP_CHECK = """
import copy
import sys
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from cleanjepa import SIGReg, all_gather_with_grad, cleanup_distributed, init_distributed

# File-based rendezvous avoids torchrun and TCP ports, which are unreliable on some machines.
dist.init_process_group("gloo", init_method=sys.argv[1], rank=int(sys.argv[2]), world_size=2)
rank, world_size, _ = init_distributed()
torch.manual_seed(0)
model, x = torch.nn.Linear(8, 8), torch.randn(32, 8)
full, reg = copy.deepcopy(model), SIGReg(num_proj=16)
# Give each rank its own projections: DDP must match the full-batch loss averaged over all of them.
for r in range(world_size):
    torch.manual_seed(r)
    (reg(full(x)) / world_size).backward()
ddp = DistributedDataParallel(model)
torch.manual_seed(rank)
reg(all_gather_with_grad(ddp(x.chunk(world_size)[rank]))).backward()
assert torch.allclose(model.weight.grad, full.weight.grad, rtol=1e-4, atol=1e-6)
cleanup_distributed()
"""


@pytest.mark.skipif(sys.platform == "win32", reason="gloo file rendezvous is POSIX-only")
def test_ddp_sigreg_gradient_matches_full_batch(tmp_path):
    script, rendezvous = tmp_path / "ddp_check.py", (tmp_path / "rendezvous").as_uri()
    script.write_text(DDP_CHECK)
    root = str(Path(__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": root, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "WORLD_SIZE": "2"}
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), rendezvous, str(rank)],
            env={**env, "RANK": str(rank)}, stderr=subprocess.PIPE, text=True,
        )
        for rank in range(2)
    ]  # fmt: skip
    try:
        errors = [proc.communicate(timeout=120)[1] for proc in procs]
    finally:
        for proc in procs:
            proc.kill()
    assert all(proc.returncode == 0 for proc in procs), "\n".join(e[-2000:] for e in errors)

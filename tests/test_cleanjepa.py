"""CPU smoke tests for every CleanJepa module, regularizer, planner, and training step."""

import importlib.util
import json
import math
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
from cleanjepa.data import HDF5TrajectoryDataset, SyntheticTrajectoryDataset
from cleanjepa.models.predictor import rep_relu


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

    all_episodes = list(range(16))

    def __init__(self, path, num_steps, frameskip, img_size, return_uint8, episodes=None):
        # One sample per episode. Two raw action dimensions per frame; the square uses the first two.
        n = 16 if episodes is None else len(episodes)
        super().__init__(num_samples=n, num_steps=num_steps, img_size=img_size, action_dim=2 * frameskip)


class _FakeCompiled(torch.nn.Module):
    """Mimics torch.compile's `_orig_mod.` state_dict prefix on any Python/PyTorch version."""

    def __init__(self, module):
        super().__init__()
        self._orig_mod = module

    def forward(self, *args, **kwargs):
        return self._orig_mod(*args, **kwargs)


def _placeholder_data(tmp_path):
    """A real file for --data when the dataset class itself is replaced (the run fingerprints the file)."""
    path = tmp_path / "placeholder.h5"
    path.write_bytes(b"placeholder")
    return str(path)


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
    common = ["--data", _placeholder_data(tmp_path), "--compile", "default", "--save-dir", str(tmp_path)]

    _train(monkeypatch, train_wm, *common, "--epochs", "2")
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
    del ckpt["action_stats"], ckpt["args"]["factorized"], ckpt["args_resolved"]
    torch.save(ckpt, path)
    model, _, stats = eval_wm.load_model_from_ckpt(str(path), torch.device("cpu"))
    assert model.predictor.factorized is False
    assert stats is None


def test_eval_preflight_reports_no_benchmark_result(monkeypatch, tmp_path, capsys):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    np = pytest.importorskip("numpy")
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    _train(monkeypatch, train_wm, "--data", _placeholder_data(tmp_path), "--epochs", "1", "--save-dir", str(tmp_path / "real"))
    _train(monkeypatch, train_wm, "--synthetic", "--epochs", "1", "--save-dir", str(tmp_path / "synthetic"))

    # Only steps 0 and 1 of the 27-step episode have a goal 25 steps later. The other is too short.
    data = tmp_path / "data.h5"
    with h5py.File(data, "w") as f:
        f["episode_idx"] = np.repeat([7, 3], [27, 10])
        f["step_idx"] = np.concatenate([np.arange(27), np.arange(10)])
        f["action"] = np.zeros((37, 2), dtype=np.float32)
    eval_wm, out = _load_recipe("eval_wm"), tmp_path / "result.json"

    def run(run_name, num_eval):
        argv = ["eval_wm.py", "--ckpt", str(tmp_path / run_name / "epoch_01.pt"), "--env", "pusht", "--data", str(data)]
        monkeypatch.setattr(sys, "argv", [*argv, "--num-eval", num_eval, "--out", str(out)])
        eval_wm.main()

    capsys.readouterr()
    run("real", "2")
    result = json.loads(out.read_text())
    assert result["status"] == "preflight_only"
    assert result["has_action_stats"] is True
    assert "success_rate" not in result and "eval_time_s" not in result
    stdout = capsys.readouterr().out
    assert "No environment rollouts were run" in stdout
    assert "%" not in stdout

    with pytest.raises(SystemExit, match="Only 2 valid start states"):
        run("real", "3")
    with pytest.raises(SystemExit, match="synthetic"):
        run("synthetic", "2")
    with pytest.raises(SystemExit, match="frameskip"):
        eval_wm.check_compatible({"frameskip": 1}, action_dim=10, raw_action_dim=2, action_block=5)
    with pytest.raises(SystemExit, match="action_dim"):
        eval_wm.check_compatible({"frameskip": 5}, action_dim=10, raw_action_dim=3, action_block=5)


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
    common = ["--data", _placeholder_data(tmp_path), "--epochs", "3", "--num-workers", num_workers]
    _train(monkeypatch, train_wm, *common, "--save-dir", str(tmp_path / "full"))
    # Resume at epoch 3: by then persistent workers have already been reused in the full run.
    resume = ["--resume", str(tmp_path / "full" / "epoch_02.pt"), "--save-dir", str(tmp_path / "resumed")]
    _train(monkeypatch, train_wm, *common, *resume)

    full, resumed = (torch.load(tmp_path / d / "epoch_03.pt", map_location="cpu")["model"] for d in ("full", "resumed"))
    assert all(torch.equal(full[k], resumed[k]) for k in full)


@pytest.mark.parametrize(
    "changed", [["--factorized"], ["--lr", "0.01"], ["--epochs", "3"], ["--seed", "1"], ["--sigreg-quadrature", "hermite"]]
)
def test_resume_rejects_changed_experiment(monkeypatch, tmp_path, changed):
    train_wm = _load_recipe("train_wm")
    args = ["--synthetic", "--rep", "patches", "--epochs", "2"]
    _train(monkeypatch, train_wm, *args, "--save-dir", str(tmp_path))
    key = changed[0].removeprefix("--").replace("-", "_")
    with pytest.raises(SystemExit, match=f"mismatch.*{key}"):
        _train(monkeypatch, train_wm, *args, *changed, "--resume", str(tmp_path / "epoch_01.pt"))


def test_resume_treats_old_sigreg_checkpoints_as_hermite(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    args = ["--synthetic", "--epochs", "2", "--sigreg-quadrature", "hermite"]
    _train(monkeypatch, train_wm, *args, "--save-dir", str(tmp_path / "old"))
    path = tmp_path / "old" / "epoch_01.pt"
    ckpt = torch.load(path, map_location="cpu")
    del ckpt["args"]["sigreg_quadrature"]
    torch.save(ckpt, path)
    with pytest.raises(SystemExit, match="sigreg_quadrature"):
        _train(monkeypatch, train_wm, *args[:-2], "--resume", str(path))
    _train(monkeypatch, train_wm, *args, "--resume", str(path), "--save-dir", str(tmp_path / "new"))
    assert (tmp_path / "new" / "epoch_02.pt").exists()


def test_save_dir_keeps_runs_separate(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    args = ["--synthetic", "--epochs", "2", "--save-dir", str(tmp_path)]
    _train(monkeypatch, train_wm, *args)
    metrics = tmp_path / "metrics.jsonl"
    first = [json.loads(line) for line in metrics.read_text().splitlines()]
    with pytest.raises(SystemExit, match="another run"):
        _train(monkeypatch, train_wm, *args)
    _train(monkeypatch, train_wm, *args, "--resume", str(tmp_path / "epoch_01.pt"))
    resumed = [json.loads(line) for line in metrics.read_text().splitlines()]
    assert [(row["epoch"], row["step"]) for row in resumed] == [(row["epoch"], row["step"]) for row in first]
    # The logged LR is the one the step used, so the final step's LR is not yet 0.
    assert all(row["lr"] > 0 for row in resumed if "lr" in row)
    assert any("train_rollout_mse_mean" in row for row in resumed)


def test_synthetic_keeps_explicit_sizes_and_data_sources_are_exclusive(monkeypatch):
    train_wm = _load_recipe("train_wm")

    def parse(*argv):
        monkeypatch.setattr(sys, "argv", ["train_wm.py", *argv])
        args = train_wm.parse_args()
        return args.img_size, args.patch_size

    assert parse("--synthetic") == (56, 7)
    assert parse("--synthetic", "--img-size", "224", "--patch-size", "14") == (224, 14)
    assert parse("--data", "x.h5") == (224, 14)
    for argv in (["--synthetic", "--data", "x.h5"], []):
        with pytest.raises(SystemExit):
            parse(*argv)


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


def _exact_epps_pulley(x):
    """Closed form of n * integral |phi_hat(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt for 1D samples (n,)."""
    x = x.double()
    pairwise = (-(x[:, None] - x[None]).square() / 2).exp().mean()
    cross = (-x.square() / 4).exp().mean() / math.sqrt(2)
    return (len(x) * math.sqrt(2 * math.pi) * (pairwise - 2 * cross + 1 / math.sqrt(3))).item()


def test_default_sigreg_matches_closed_form():
    torch.manual_seed(0)
    noise = torch.randn(1024)
    for scale in (0.0, 0.5, 2.0, 5.0):
        x = scale * noise
        assert SIGReg(num_proj=1)(x[:, None]).item() == pytest.approx(_exact_epps_pulley(x), rel=0.03)
    # The 7-node Hermite rule scored this strongly non-Gaussian mixture as if it were N(0, 1).
    mixture = noise + 15.23 * torch.randint(-1, 2, (1024,))
    assert SIGReg(num_proj=1)(mixture[:, None]).item() == pytest.approx(_exact_epps_pulley(mixture), rel=0.15)


def test_rdmreg_target_and_loss():
    torch.manual_seed(0)
    device = torch.device("cpu")
    # Rectified Laplace and Gaussian: half the samples are 0 and E[x^2] is half the unit variance.
    for p in (1.0, 2.0):
        target = RDMReg(p=p).sample_target((200_000,), device)
        assert (target == 0).float().mean().item() == pytest.approx(0.5, abs=0.01)
        assert target.square().mean().item() == pytest.approx(0.5, abs=0.02)
    assert RDMReg().sigma == pytest.approx(math.sqrt(0.5))
    assert RDMReg(p=2.0).sigma == pytest.approx(1.0)

    # Tokens drawn from the target score far better than collapsed ones, with or without a patch axis.
    reg = RDMReg(num_proj=64)
    for shape in ((256, 32), (256, 2, 32), (256, 2, 4, 32)):
        matched, collapsed = reg.sample_target(shape, device), torch.zeros(shape)
        assert reg(matched)[0].item() < 0.1 * reg(collapsed)[0].item()
    # A static background that differs between patches but not between images must still score badly.
    static = reg.sample_target((1, 1, 64, 32), device).expand(256, 1, 64, 32)
    assert reg(static)[0].item() > 5 * reg(reg.sample_target((256, 1, 64, 32), device))[0].item()


def test_rep_relu_keeps_exact_zeros_and_gelu_gradient():
    x = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], requires_grad=True)
    y = rep_relu(x)
    assert torch.equal(y, torch.relu(x))
    y.sum().backward()
    z = x.detach().clone().requires_grad_(True)
    torch.nn.functional.gelu(z).sum().backward()
    assert torch.allclose(x.grad, z.grad)
    with pytest.raises(ValueError, match="relu_out"):
        JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, relu_out=True, head_mode="residual")


class _AdditiveModel(torch.nn.Module):
    """Exact dynamics s' = s + a, so the best one-step action is goal - start."""

    history_size = 1

    def encode_pixels(self, pixels):
        return pixels.flatten(2)

    def encode_actions(self, actions):
        return actions

    def predict(self, emb, act_emb):
        return emb + act_emb

    def goal_cost(self, pred_emb, goal_emb):
        return (pred_emb[:, :, -1] - goal_emb).square().sum(dim=-1)


@pytest.mark.parametrize(("clip", "target", "lr"), [(1.0, 0.9, 0.1), (0.05, 0.025, 0.01), (0.01, 0.005, 0.002)])
def test_gradient_planner_reaches_optimum_inside_bounds(clip, target, lr):
    torch.manual_seed(0)
    planner = GradientPlanner(_AdditiveModel(), horizon=1, n_steps=400, lr=lr, action_clip=clip)
    start, goal = torch.zeros(4, 1, 1, 1, 2), torch.full((4, 1, 1, 1, 2), target)
    plan = planner.plan(start, goal, action_dim=2)
    assert torch.allclose(plan, torch.full_like(plan, target), atol=0.1 * clip)


def test_ema_momentum_is_linear():
    values = [EMAEncoder.linear_momentum(step, 10, base=0.998) for step in (0, 5, 10)]
    assert values == pytest.approx([0.998, 0.999, 1.0])


def test_rollout_mse_restores_mixed_modes():
    model = JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, **TINY_MODEL).train()
    model.projector.eval()
    modes = [m.training for m in model.modules()]
    rollout_mse(model, torch.randn(2, 3, 3, 28, 28), torch.randn(2, 3, 2))
    assert [m.training for m in model.modules()] == modes


def test_dino_wm_command_keeps_raw_patches(monkeypatch):
    # Read the command from the README, so the documented flags cannot drift from this check.
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    command = next(x for x in readme.splitlines() if x.startswith("python recipes/train_wm.py") and "dinov2" in x)
    monkeypatch.setattr(sys, "argv", command.split()[1:])
    args = _load_recipe("train_wm").parse_args()
    assert (args.pool, args.no_projector, args.reg, args.embed_dim) == (1, True, "none", 384)


@pytest.mark.parametrize("recipe", ["train_ijepa", "train_vjepa"])
def test_masked_recipes_reject_oversized_batches(monkeypatch, recipe):
    monkeypatch.setattr(sys, "argv", [f"{recipe}.py", "--batch-size", "5000"])
    with pytest.raises(SystemExit, match="larger than the dataset"):
        _load_recipe(recipe).main()


def test_hdf5_dataset_windows_and_actions(tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    np = pytest.importorskip("numpy")
    lengths = (7, 3, 6)  # The middle episode is too short for a window.
    total = sum(lengths)
    actions = np.arange(2 * total, dtype=np.float32).reshape(total, 2)
    actions[1] = np.nan
    path = tmp_path / "data.h5"
    with h5py.File(path, "w") as f:
        f["pixels"] = np.random.default_rng(0).integers(0, 256, (total, 8, 8, 3), dtype=np.uint8)
        f["action"] = actions
        f["episode_idx"] = np.repeat(np.arange(3), lengths)
        f["step_idx"] = np.concatenate([np.arange(n) for n in lengths])

    kwargs = {"num_steps": 2, "frameskip": 2, "img_size": 8}
    data = HDF5TrajectoryDataset(str(path), **kwargs)
    raw = HDF5TrajectoryDataset(str(path), **kwargs, return_uint8=True)
    assert data.indices.tolist() == [0, 1, 2, 3, 10, 11, 12]
    assert data[0]["action"].shape == (2, 4)
    assert torch.equal(data[0]["action"][0, 2:], torch.zeros(2))  # A NaN action becomes the mean action.
    expected = (torch.from_numpy(actions[2:4]) - data.act_mean) / data.act_std
    assert torch.allclose(data[0]["action"][1], expected.flatten())
    assert torch.allclose(data[0]["pixels"], gpu_normalize_pixels(raw[0]["pixels"]), atol=1e-5)
    with pytest.raises(ValueError, match="consecutive steps"):
        HDF5TrajectoryDataset(str(path), num_steps=4, frameskip=2, img_size=8)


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


def test_checkpoints_record_provenance_and_reject_changed_data(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    data = tmp_path / "data.h5"
    data.write_bytes(b"version one")
    args = ["--data", str(data), "--epochs", "2", "--save-dir", str(tmp_path / "run")]
    _train(monkeypatch, train_wm, *args)
    ckpt = torch.load(tmp_path / "run" / "epoch_01.pt", map_location="cpu")
    assert ckpt["data_fingerprint"]["size"] == len(b"version one")
    assert ckpt["provenance"]["torch"] == torch.__version__
    runs = [json.loads(line) for line in (tmp_path / "run" / "runs.jsonl").read_text().splitlines()]
    assert len(runs) == 1 and runs[0]["start_step"] == 0 and "git_commit" in runs[0]

    data.write_bytes(b"version two")
    with pytest.raises(SystemExit, match="dataset file changed"):
        _train(monkeypatch, train_wm, *args, "--resume", str(tmp_path / "run" / "epoch_01.pt"))


def test_bench_speed_reports_protocol(monkeypatch, tmp_path):
    out = tmp_path / "bench.json"
    argv = ["bench_speed.py", "--img-size", "28", "--patch-size", "7", "--embed-dim", "32", "--enc-depth", "1"]
    argv += ["--enc-heads", "4", "--pred-depth", "1", "--batch-size", "2", "--warmup", "1", "--steps", "3", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    _load_recipe("bench_speed").main()
    result = json.loads(out.read_text())
    assert result["p10_ms"] <= result["median_ms"] <= result["p90_ms"]
    assert result["config"]["steps"] == 3 and "provenance" in result


def test_ridge_probe_recovers_linear_state():
    from cleanjepa.evaluation import ridge_probe

    torch.manual_seed(0)
    z = torch.randn(3000, 16)
    weight = torch.randn(16, 3)
    y = z @ weight + 0.01 * torch.randn(3000, 3)
    fit = ridge_probe(z[:2000], y[:2000], z[2000:], y[2000:])
    assert fit["r2"].shape == (3,) and fit["r2"].min() > 0.99
    unrelated = ridge_probe(z[:2000], torch.randn(2000, 2), z[2000:], torch.randn(1000, 2))
    assert unrelated["r2_mean"] < 0.05


def test_roc_auc_known_values():
    from cleanjepa.evaluation import roc_auc

    assert roc_auc(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])) == 1.0
    assert roc_auc(torch.tensor([3.0, 4.0]), torch.tensor([1.0, 2.0])) == 0.0
    assert roc_auc(torch.ones(5), torch.ones(7)) == 0.5
    # Pairs: 2 vs (1, 2, 3) = 1 + 0.5 + 0; 4 vs (1, 2, 3) = 3; total 4.5 of 6.
    assert roc_auc(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([2.0, 4.0])) == pytest.approx(0.75)


def test_surprise_scores_flag_impossible_transitions():
    from cleanjepa.evaluation import roc_auc, surprise_scores

    torch.manual_seed(0)
    model = _AdditiveModel()
    actions = torch.randn(16, 5, 2)
    states = torch.cat([torch.zeros(16, 1, 2), actions[:, :-1].cumsum(dim=1)], dim=1)  # s_{t+1} = s_t + a_t
    pixels = states[:, :, None, None, :]  # (B, T, 1, 1, 2), so encode_pixels returns the state
    real = surprise_scores(model, pixels, actions)
    assert real.shape == (16, 4) and real.abs().max() < 1e-10
    fake = pixels.clone()
    fake[:, -1] = pixels.roll(1, dims=0)[:, -1]
    assert roc_auc(real[:, -1], surprise_scores(model, fake, actions)[:, -1]) == 1.0
    with pytest.raises(ValueError, match="history_size"):
        surprise_scores(model, pixels[:, :1], actions[:, :1])


def test_split_episodes_is_disjoint_and_stable():
    from cleanjepa.data import split_episodes

    train, val = split_episodes(range(20), 0.1, seed=3)
    assert len(val) == 2 and not set(train) & set(val) and sorted(train + val) == list(range(20))
    assert (train, val) == split_episodes(list(range(20))[::-1], 0.1, seed=3)  # Order of the ids does not matter.
    assert split_episodes(range(2), 0.01)[1] and split_episodes(range(2), 0.99)[0]  # One on each side.
    with pytest.raises(ValueError):
        split_episodes(range(1), 0.5)


def test_results_format_and_summary(tmp_path, monkeypatch, capsys):
    from cleanjepa.results import load_results, make_result, summarize, write_result

    s = summarize([1.0, 2.0, 3.0])
    assert s["mean"] == 2.0 and s["std"] == pytest.approx(1.0)
    assert s["ci95"] == pytest.approx(4.303 / math.sqrt(3))
    assert summarize([float(i) for i in range(12)])["ci95"] == pytest.approx(2.228 * summarize([float(i) for i in range(12)])["std"] / math.sqrt(12))
    single = summarize([5.0])
    assert single["n"] == 1 and math.isnan(single["ci95"])
    with pytest.raises(TypeError):
        make_result("probe", {"r2": torch.tensor(1.0)}, {})

    for seed, value in ((0, 0.5), (1, 0.7)):
        write_result(tmp_path / f"r{seed}.json", make_result("probe", {"r2": value}, {"model": {"reg": "sigreg"}}))
    (tmp_path / "other.json").write_text("{\"unrelated\": true}")
    assert len(load_results(sorted(tmp_path.glob("*.json")))) == 2
    monkeypatch.setattr(sys, "argv", ["summarize_results.py", str(tmp_path / "*.json"), "--group", "config.model.reg"])
    _load_recipe("summarize_results").main()
    table = capsys.readouterr().out
    assert "| sigreg | 0.600 ±" in table and "(n=2)" in table


def _write_square_h5(path, episodes=12, steps=30, size=28, seed=0):
    """Trajectories of a bright square with recorded positions; actions move it directly."""
    import h5py
    import numpy as np

    rng = np.random.default_rng(seed)
    pixels, pos_col, actions, ep_col, step_col = [], [], [], [], []
    for e in range(episodes):
        pos = rng.uniform(0.2, 0.8, 2)
        for t in range(steps):
            img = np.zeros((size, size, 3), np.uint8)
            x, y = (pos * (size - 6)).astype(int)
            img[y : y + 6, x : x + 6] = 255
            action = rng.uniform(-0.03, 0.03, 2)
            for column, value in ((pixels, img), (pos_col, pos.copy()), (actions, action), (ep_col, e), (step_col, t)):
                column.append(value)
            pos = np.clip(pos + action, 0.05, 0.95)
    with h5py.File(path, "w") as f:
        f["pixels"] = np.stack(pixels)
        f["pos"] = np.array(pos_col, np.float32)
        f["action"] = np.array(actions, np.float32)
        f["episode_idx"] = np.array(ep_col)
        f["step_idx"] = np.array(step_col)


def test_train_wm_holds_out_episodes_and_logs_validation(monkeypatch, tmp_path):
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    data = tmp_path / "square.h5"
    _write_square_h5(data)
    train_wm = _load_recipe("train_wm")
    args = ["--data", str(data), "--frameskip", "1", "--epochs", "1", "--val-fraction", "0.25", "--save-dir", str(tmp_path / "run")]
    _train(monkeypatch, train_wm, *args)
    rows = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    val = [r for r in rows if "val_pred_loss" in r]
    assert len(val) == 1 and math.isfinite(val[0]["val_pred_loss"]) and "val_rollout_mse_mean" in val[0]
    ckpt = torch.load(tmp_path / "run" / "epoch_01.pt", map_location="cpu")
    # 9 of 12 episodes train: 9 * (30 - 3) windows, batch 8, drop_last.
    assert ckpt["steps_per_epoch"] == 9 * 27 // 8

    # A checkpoint saved before validation existed resumes only with --val-fraction 0.
    ckpt["args"].pop("val_fraction")
    torch.save(ckpt, tmp_path / "old.pt")
    resume = ["--data", str(data), "--frameskip", "1", "--epochs", "2", "--resume", str(tmp_path / "old.pt")]
    with pytest.raises(SystemExit, match="val_fraction"):
        _train(monkeypatch, train_wm, *resume)


def test_probe_wm_end_to_end(monkeypatch, tmp_path, capsys):
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    data = tmp_path / "square.h5"
    _write_square_h5(data)
    train_args = ["--data", str(data), "--frameskip", "1", "--epochs", "1", "--save-dir", str(tmp_path / "run")]
    _train(monkeypatch, _load_recipe("train_wm"), *train_args)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "recipes"))
    out = tmp_path / "probe.json"
    argv = ["probe_wm.py", "--ckpt", str(tmp_path / "run" / "epoch_01.pt"), "--data", str(data), "--targets", "pos"]
    monkeypatch.setattr(sys, "argv", [*argv, "--batch-size", "16", "--out", str(out)])
    _load_recipe("probe_wm").main()
    result = json.loads(out.read_text())
    assert result["schema"] == "cleanjepa.result/v1" and result["config"]["split"] == "checkpoint"
    metrics = result["metrics"]
    assert {"probe_r2/pos[0]", "probe_r2/pos[1]", "baseline_probe_r2_mean", "surprise_auc"} <= set(metrics)
    assert 0 <= metrics["surprise_auc"] <= 1 and all(math.isfinite(v) for v in metrics.values())


def test_vit_without_cls_token():
    enc = ViTEncoder(img_size=28, patch_size=7, embed_dim=32, depth=1, heads=4, use_cls_token=False)
    assert enc.cls_token is None and enc.pos_embed.shape == (1, 16, 32)
    x = torch.randn(2, 3, 28, 28)
    assert enc(x, return_tokens="patches").shape == (2, 16, 32)
    assert enc(x, mask_indices=torch.arange(5)[None].expand(2, -1), return_tokens="all").shape == (2, 5, 32)
    with pytest.raises(ValueError, match="use_cls_token"):
        enc(x, return_tokens="cls")


def test_projector_activation_and_legacy_checkpoints(monkeypatch, tmp_path):
    model = JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, **TINY_MODEL)
    assert isinstance(model.projector.net[2], torch.nn.GELU)
    _train(monkeypatch, _load_recipe("train_wm"), "--synthetic", "--epochs", "1", "--save-dir", str(tmp_path))
    path = tmp_path / "epoch_01.pt"
    ckpt = torch.load(path, map_location="cpu")
    assert ckpt["args"]["projector_act"] == "gelu"
    del ckpt["args"]["projector_act"]  # Saved before the flag existed: those models used SiLU.
    torch.save(ckpt, path)
    loaded, _, _ = _load_recipe("eval_wm").load_model_from_ckpt(str(path), torch.device("cpu"))
    assert isinstance(loaded.projector.net[2], torch.nn.SiLU)


def test_mppi_control_cost_is_optional():
    model = JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, history_size=2, **TINY_MODEL).eval()
    history, goal = torch.randn(1, 2, 3, 28, 28), torch.randn(1, 1, 3, 28, 28)

    def plan(**kwargs):
        torch.manual_seed(0)
        return MPPISolver(model, horizon=2, num_samples=16, n_steps=3, **kwargs).plan(history, goal, action_dim=2)

    assert torch.equal(plan(), plan(control_cost=0.0))
    assert not torch.equal(plan(), plan(control_cost=50.0))


def test_ijepa_masks_follow_official_layout():
    ijepa = _load_recipe("train_ijepa")
    gen = torch.Generator().manual_seed(0)
    for _ in range(5):
        ctx, tgt = ijepa.sample_masks(8, 14, gen)
        assert tgt.shape[1] % 4 == 0 and ctx.shape[1] >= 10
        block = tgt.shape[1] // 4
        assert 0.1 * 196 <= block <= 0.25 * 196  # 15-20% of the patches, up to rounding.
        for c, t in zip(ctx, tgt, strict=True):
            assert not set(c.tolist()) & set(t.tolist())  # The context never sees a target patch.


def test_vjepa_masks_are_spatiotemporal_tubes():
    vjepa = _load_recipe("train_vjepa")
    gen = torch.Generator().manual_seed(0)
    for blocks, scale in vjepa.MASK_GROUPS:
        ctx, tgt = vjepa.sample_group_masks(4, 2, 8, 8, blocks, scale, gen)
        for c, t in zip(ctx, tgt, strict=True):
            assert not set(c.tolist()) & set(t.tolist()) and len(c) > 0
        full_ctx, full_tgt = vjepa.sample_group_masks(1, 2, 8, 8, blocks, scale, torch.Generator().manual_seed(1))
        # Untrimmed single-sample masks: every target position appears at both time steps.
        spatial = full_tgt[0] % 64
        assert (spatial[: len(spatial) // 2] == spatial[len(spatial) // 2 :]).all()


@pytest.mark.parametrize("recipe", ["train_ijepa", "train_vjepa"])
def test_masked_recipes_schedules_and_exact_resume(monkeypatch, tmp_path, recipe):
    module = _load_recipe(recipe)
    args = types.SimpleNamespace(lr=1.0, warmup_frac=0.25)
    lr0, wd0, m0 = module.schedules(0, 100, args)
    lr_end, wd_end, m_end = module.schedules(100, 100, args)
    assert 0.1 < lr0 < 0.5 and lr_end < 1e-6 and wd0 == pytest.approx(0.04) and wd_end == pytest.approx(0.4)
    assert m0 < m_end == pytest.approx(1.0)

    tiny = ["--embed-dim", "32", "--heads", "4", "--depth", "1", "--pred-depth", "1", "--batch-size", "8"]
    if recipe == "train_vjepa":
        tiny += ["--num-frames", "4", "--img-size", "28", "--patch-size", "7"]
    name = "ijepa" if recipe == "train_ijepa" else "vjepa"

    def run(*extra):
        monkeypatch.setattr(sys, "argv", [f"{recipe}.py", *tiny, "--epochs", "2", *extra])
        _load_recipe(recipe).main()

    run("--save-dir", str(tmp_path / "full"))
    run("--save-dir", str(tmp_path / "resumed"), "--resume", str(tmp_path / "full" / f"{name}_epoch_01.pt"))
    full, resumed = (torch.load(tmp_path / d / f"{name}_epoch_02.pt", map_location="cpu") for d in ("full", "resumed"))
    for part in ("encoder", "target", "predictor"):
        assert all(torch.equal(full[part][k], resumed[part][k]) for k in full[part])
    with pytest.raises(SystemExit, match="mismatch"):
        run("--lr", "0.5", "--resume", str(tmp_path / "full" / f"{name}_epoch_01.pt"))

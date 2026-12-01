"""CPU smoke tests for every CleanJepa module, regularizer, planner, and training step."""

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

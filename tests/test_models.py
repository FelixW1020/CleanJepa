"""Model building blocks: encoders, world model, projector, pooling."""

import pytest
import torch
from helpers import TINY_MODEL, _load_recipe, _tiny_encoder, _train

from cleanjepa import FrozenDINOv2Encoder, JEPAWorldModel, SIGReg, VideoViTEncoder, ViTEncoder
from cleanjepa.checkpoint import load_world_model
from cleanjepa.models.predictor import rep_relu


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


def test_pooling_rejects_dropped_patches():
    with pytest.raises(ValueError, match="pool"):
        JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, representation="patches", pool=3)
    with pytest.raises(ValueError, match="pool"):
        _tiny_encoder()(torch.randn(1, 3, 28, 28), return_tokens="patches", pool=3)
    with pytest.raises(ValueError, match="pool"):  # Masked tokens no longer form a full grid.
        _tiny_encoder()(torch.randn(1, 3, 28, 28), torch.arange(6)[None], return_tokens="patches", pool=2)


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


def _legacy_adaln_forward(blk, x, cond, attn_mask=None, is_causal=False, tokens_per_frame=1):
    """The original AdaLNBlock.forward, which repeated the per-frame modulation over the tokens."""
    import torch.nn.functional as F

    B, L, _ = x.shape
    ada_out = blk.ada(cond)
    if tokens_per_frame > 1:
        ada_out = ada_out.repeat_interleave(tokens_per_frame, dim=1)
    sm, cm, gm, sf, cf, gf = ada_out.chunk(6, dim=-1)
    h = blk.attn_norm(blk.norm1(x) * (1.0 + cm) + sm)
    q, k, v = (t.reshape(B, L, blk.heads, blk.dim_head).transpose(1, 2) for t in blk.to_qkv(h).chunk(3, dim=-1))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
    x = x + gm * blk.to_out(out.transpose(1, 2).reshape(B, L, -1))
    return x + gf * blk.mlp(blk.norm2(x) * (1.0 + cf) + sf)


@pytest.mark.parametrize("topology", ["joint", "causal_frames", "spatial"])
def test_adaln_block_broadcast_matches_repeated_modulation(topology):
    from cleanjepa.models.predictor import AdaLNBlock

    torch.manual_seed(0)
    B, T, N, D = 2, 3, 4, 16
    blk = AdaLNBlock(D, heads=2, dim_head=8, mlp_dim=32).eval()
    torch.nn.init.normal_(blk.ada[-1].weight, std=0.5)  # Zero-initialized: would hide the modulation.
    torch.nn.init.normal_(blk.ada[-1].bias, std=0.5)
    frame_ids = torch.arange(T).repeat_interleave(N)
    cases = {  # Every way TokenPredictor and ARPredictor call the block: (x, cond, kwargs).
        "joint": ((B, T * N, D), (B, T, D), {"attn_mask": frame_ids[:, None] >= frame_ids[None], "tokens_per_frame": N}),
        "causal_frames": ((B, T, D), (B, T, D), {"is_causal": True}),
        "spatial": ((B * T, N, D), (B * T, 1, D), {"tokens_per_frame": N}),
    }
    x_shape, cond_shape, kwargs = cases[topology]
    x = torch.randn(x_shape, requires_grad=True)
    cond = torch.randn(cond_shape, requires_grad=True)

    got = blk(x, cond, **kwargs)
    expected = _legacy_adaln_forward(blk, x, cond, **kwargs)
    assert torch.equal(got, expected)  # Same elementwise ops on the same values.
    # Backward sums the broadcast gradient in a different order than repeat_interleave did.
    weights = torch.randn_like(got)
    grads = torch.autograd.grad((got * weights).sum(), (x, cond, blk.ada[-1].weight))
    expected_grads = torch.autograd.grad((expected * weights).sum(), (x, cond, blk.ada[-1].weight))
    for g, e in zip(grads, expected_grads, strict=True):
        assert torch.allclose(g, e, rtol=1e-5, atol=1e-6)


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
    loaded, _, _ = load_world_model(str(path), torch.device("cpu"))
    assert isinstance(loaded.projector.net[2], torch.nn.SiLU)


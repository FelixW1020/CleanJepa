"""Anti-collapse regularizers, EMA, and the DDP gather gradient."""

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from helpers import _exact_epps_pulley, _tiny_encoder

from cleanjepa import EMAEncoder, RDMReg, SIGReg, VICReg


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


@pytest.mark.parametrize("correction", [1, 0])
def test_vicreg_matches_hand_computation(correction):
    # Columns [0, 0, 2, 2] and [-3, -1, 1, 3]: centered sums of squares 4 and 20, cross product 8.
    x = torch.tensor([[0.0, -3.0], [0.0, -1.0], [2.0, 1.0], [2.0, 3.0]])
    var = [4 / (4 - correction), 20 / (4 - correction)]  # Official code: unbiased, divide by B - 1 = 3.
    std_loss = sum(3.0 - math.sqrt(v + 1e-4) for v in var) / 2
    cov_loss = 2 * (8 / 3) ** 2 / 2  # Both off-diagonal entries 8 / (B - 1), squared, summed, / D.
    reg = VICReg(std_weight=2.0, cov_weight=0.5, target_std=3.0, std_correction=correction)
    loss, stats = reg(x)
    assert stats["vicreg_std"].item() == pytest.approx(std_loss, rel=1e-5)
    assert stats["vicreg_cov"].item() == pytest.approx(cov_loss, rel=1e-5)
    assert loss.item() == pytest.approx(2.0 * std_loss + 0.5 * cov_loss, rel=1e-5)
    # A single sample has no unbiased variance: it falls back to dividing by B, like the covariance.
    assert torch.isfinite(reg(x[:1])[0])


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


def test_ema_syncs_buffers_and_stays_in_eval_mode():
    online = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4), torch.nn.Dropout(0.5))
    ema = EMAEncoder(online).train()
    assert not any(m.training for m in ema.target.modules())
    online(torch.randn(16, 4) + 3.0)
    ema.update(online, momentum=0.9)
    assert all(torch.equal(a, b) for a, b in zip(ema.target.buffers(), online.buffers(), strict=True))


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


def test_ema_momentum_is_linear():
    values = [EMAEncoder.linear_momentum(step, 10, base=0.998) for step in (0, 5, 10)]
    assert values == pytest.approx([0.998, 0.999, 1.0])


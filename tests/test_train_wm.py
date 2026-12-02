"""recipes/train_wm.py: resume, protocol checks, validation, provenance."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from helpers import (
    TINY_TRAIN_ARGS,
    _FakeCompiled,
    _load_recipe,
    _NormalizedDataset,
    _placeholder_data,
    _train,
    _write_square_h5,
)

from cleanjepa import VICReg, gpu_normalize_pixels
from cleanjepa.checkpoint import CHECKPOINT_FORMAT, load_world_model
from cleanjepa.data import ToyTrajectoryDataset, render


def test_train_resume_compiled_and_save_action_stats(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    monkeypatch.setattr(train_wm, "maybe_compile", lambda module, mode: _FakeCompiled(module))
    common = ["--data", _placeholder_data(tmp_path), "--compile", "default", "--save-dir", str(tmp_path)]

    _train(monkeypatch, train_wm, *common, "--epochs", "2")
    first = tmp_path / "epoch_01.pt"
    _train(monkeypatch, train_wm, *common, "--epochs", "2", "--resume", str(first))

    ckpt = torch.load(tmp_path / "epoch_02.pt", map_location="cpu")
    assert ckpt["epoch"] == 2 and ckpt["format"] == CHECKPOINT_FORMAT
    assert not any("_orig_mod" in key for key in ckpt["model"])
    _, _, stats = load_world_model(str(first), torch.device("cpu"))
    assert torch.equal(stats["mean"], _NormalizedDataset.act_mean)
    assert torch.equal(stats["std"], _NormalizedDataset.act_std)

    # A checkpoint from a newer, unknown format is refused rather than misread.
    ckpt["format"] = "cleanjepa.wm/v999"
    torch.save(ckpt, tmp_path / "future.pt")
    with pytest.raises(SystemExit, match="Unsupported checkpoint format 'cleanjepa.wm/v999'"):
        _train(monkeypatch, train_wm, *common, "--epochs", "3", "--resume", str(tmp_path / "future.pt"))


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

    # Synthetic checkpoints without a format version trained on the older moving-square dataset.
    del ckpt["format"]
    torch.save(ckpt, path)
    with pytest.raises(SystemExit, match="predates the toy world"):
        _train(monkeypatch, train_wm, *args, "--resume", str(path), "--save-dir", str(tmp_path / "newer"))
    # Synthetic checkpoints without pixel_norm trained on unnormalized pixels.
    ckpt["format"] = CHECKPOINT_FORMAT
    del ckpt["pixel_norm"]
    torch.save(ckpt, path)
    with pytest.raises(SystemExit, match="unnormalized pixels"):
        _train(monkeypatch, train_wm, *args, "--resume", str(path), "--save-dir", str(tmp_path / "newest"))


def test_resume_treats_old_vicreg_checkpoints_as_biased(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    made = []
    monkeypatch.setattr(train_wm, "VICReg", lambda **kw: made.append(kw) or VICReg(**kw))
    args = ["--synthetic", "--epochs", "2", "--reg", "vicreg"]
    _train(monkeypatch, train_wm, *args, "--save-dir", str(tmp_path / "old"))
    assert made == [{"std_correction": 1}]  # The official unbiased variance by default.
    path = tmp_path / "old" / "epoch_01.pt"
    ckpt = torch.load(path, map_location="cpu")
    assert ckpt["args"]["vicreg_std_correction"] == 1
    del ckpt["args"]["vicreg_std_correction"]  # Saved before the flag existed: biased variance.
    torch.save(ckpt, path)
    with pytest.raises(SystemExit, match="vicreg_std_correction=0"):
        _train(monkeypatch, train_wm, *args, "--resume", str(path))
    _train(monkeypatch, train_wm, *args, "--vicreg-std-correction", "0", "--resume", str(path), "--save-dir", str(tmp_path / "new"))
    assert made[-1] == {"std_correction": 0} and (tmp_path / "new" / "epoch_02.pt").exists()


def test_synthetic_trains_on_the_toy_world(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    made = []

    class Recorded(ToyTrajectoryDataset):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            made.append((kwargs, self))

    normalized = []

    def recorded_normalize(pixels, img_size=None):
        normalized.append((pixels.clone(), img_size))
        return gpu_normalize_pixels(pixels, img_size=img_size)

    monkeypatch.setattr(train_wm, "ToyTrajectoryDataset", Recorded)
    monkeypatch.setattr(train_wm, "gpu_normalize_pixels", recorded_normalize)
    _train(monkeypatch, train_wm, "--synthetic", "--epochs", "1", "--seed", "5", "--save-dir", str(tmp_path))
    # history_size 3 -> 4-frame episodes at the TINY_TRAIN_ARGS image size; validation is seeded apart.
    assert [kwargs for kwargs, _ in made] == [
        {"num_episodes": 256, "seed": 5, "episode_len": 4, "size": 28},
        {"num_episodes": 64, "seed": 1_000_003, "episode_len": 4, "size": 28},
    ]
    train = made[0][1]
    assert torch.equal(train[7]["pixels"], render(train.pos[7], 28))  # Float frames in [0, 1].
    # The model sees them ImageNet-normalized, like the toy world exported to HDF5: every training
    # batch (256 / 8) and every validation batch (64 / 8) goes through gpu_normalize_pixels.
    assert len(normalized) == 256 // 8 + 64 // 8
    assert all(px.dtype == torch.float32 and px.min() >= 0 and px.max() <= 1 and size == 28 for px, size in normalized)
    ckpt = torch.load(tmp_path / "epoch_01.pt", map_location="cpu")
    assert ckpt["args"]["synthetic"] and ckpt["action_stats"] is None
    assert ckpt["model"]["action_encoder.net.0.weight"].shape[1] == 2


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

    assert parse("--synthetic") == (16, 4)  # The toy world: 16 px frames, a 4 px square.
    assert parse("--synthetic", "--img-size", "224", "--patch-size", "14") == (224, 14)
    assert parse("--data", "x.h5") == (224, 14)
    for argv in (["--synthetic", "--data", "x.h5"], []):
        with pytest.raises(SystemExit):
            parse(*argv)


def test_train_without_projector_or_regularizer_restores_in_eval(monkeypatch, tmp_path):
    args = ["--synthetic", "--rep", "patches", "--no-projector", "--reg", "none", "--epochs", "1"]
    _train(monkeypatch, _load_recipe("train_wm"), *args, "--save-dir", str(tmp_path))
    model, _, _ = load_world_model(str(tmp_path / "epoch_01.pt"), torch.device("cpu"))
    assert isinstance(model.projector, torch.nn.Identity)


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


def test_dino_wm_commands_keep_raw_patches(monkeypatch):
    # Read the documented commands, so the flags in the docs cannot drift from this check: the
    # full command in the train_wm.py docstring and the one in the README's methods table.
    root = Path(__file__).resolve().parents[1]
    docstring = (root / "recipes" / "train_wm.py").read_text(encoding="utf-8")
    full = next(x.strip() for x in docstring.splitlines() if x.strip().startswith("python recipes/train_wm.py") and "dinov2" in x)
    readme = (root / "README.md").read_text(encoding="utf-8")
    row = next(x for x in readme.splitlines() if x.startswith("| DINO-WM"))
    table = next(cell.strip().strip("`") for cell in row.split("|") if cell.strip().startswith("`train_wm.py"))
    for command in (full.split()[1:], ["train_wm.py", *table.split()[1:], "--synthetic"]):
        monkeypatch.setattr(sys, "argv", command)
        args = _load_recipe("train_wm").parse_args()
        assert (args.encoder, args.pool, args.no_projector, args.reg, args.embed_dim) == ("dinov2", 1, True, "none", 384)



@pytest.mark.skipif(sys.platform == "win32", reason="uses torchrun with the gloo backend")
def test_train_wm_ddp_two_cpu_ranks(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(root), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
           str(root / "recipes" / "train_wm.py"), "--synthetic", *TINY_TRAIN_ARGS, "--batch-size", "16",
           "--epochs", "2", "--save-dir", str(tmp_path)]  # fmt: skip
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "parameters identical on all 2 ranks" in result.stdout
    ckpt = torch.load(tmp_path / "epoch_02.pt", map_location="cpu")
    assert ckpt["provenance"]["world_size"] == 2
    assert ckpt["steps_per_epoch"] == 256 // 16  # Each rank takes 8 samples per step from its half.
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert len({(r["epoch"], r["step"], tuple(sorted(r))) for r in rows}) == len(rows)  # Only rank 0 logs.

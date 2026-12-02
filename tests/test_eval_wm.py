"""recipes/eval_wm.py: checkpoint loading and the evaluation preflight."""

import json
import sys

import pytest
import torch
from helpers import _load_recipe, _NormalizedDataset, _placeholder_data, _train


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


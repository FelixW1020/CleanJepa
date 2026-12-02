"""HDF5 trajectory data and episode splits."""

import pytest
import torch

from cleanjepa import gpu_normalize_pixels
from cleanjepa.data import HDF5TrajectoryDataset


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


def test_split_episodes_is_disjoint_and_stable():
    from cleanjepa.data import split_episodes

    train, val = split_episodes(range(20), 0.1, seed=3)
    assert len(val) == 2 and not set(train) & set(val) and sorted(train + val) == list(range(20))
    assert (train, val) == split_episodes(list(range(20))[::-1], 0.1, seed=3)  # Order of the ids does not matter.
    assert split_episodes(range(2), 0.01)[1] and split_episodes(range(2), 0.99)[0]  # One on each side.
    with pytest.raises(ValueError):
        split_episodes(range(1), 0.5)


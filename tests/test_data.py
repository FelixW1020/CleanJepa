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


def _per_frame_window(data, i):
    """The original __getitem__: one HDF5 read per frame and one per action block."""
    f = data._open()
    start = int(data.indices[i])
    frame_ids = [start + t * data.frameskip for t in range(data.num_steps)]
    px = torch.stack([torch.from_numpy(f["pixels"][k]) for k in frame_ids], dim=0).permute(0, 3, 1, 2)
    if not data.return_uint8:
        px = px.float() / 255.0
        if px.shape[-1] != data.img_size or px.shape[-2] != data.img_size:
            px = torch.nn.functional.interpolate(
                px, size=(data.img_size, data.img_size), mode="bilinear", align_corners=False
            )
        px = (px - data.mean) / data.std
    blocks = []
    for t in range(data.num_steps):
        a = torch.from_numpy(f["action"][start + t * data.frameskip : start + (t + 1) * data.frameskip]).float()
        blocks.append(torch.nan_to_num((a - data.act_mean) / data.act_std, nan=0.0).reshape(-1))
    return {"pixels": px, "action": torch.stack(blocks, dim=0)}


@pytest.mark.parametrize("return_uint8", [True, False])
@pytest.mark.parametrize(("num_steps", "frameskip", "img_size"), [(4, 5, 8), (3, 2, 6), (1, 3, 8), (2, 1, 8)])
def test_hdf5_window_reads_match_per_frame_reads(tmp_path, num_steps, frameskip, img_size, return_uint8):
    """The strided two-read __getitem__ returns exactly what the per-frame reads returned."""
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    lengths = (23, 4, 31)
    total = sum(lengths)
    actions = rng.normal(size=(total, 3)).astype(np.float32)
    actions[[0, 7, 30]] = np.nan
    path = tmp_path / "chunked.h5"
    with h5py.File(path, "w") as f:
        # Compressed chunks of 10 frames, like the real datasets (100 frames per chunk), so that
        # windows cross chunk boundaries.
        pixels = rng.integers(0, 256, (total, 8, 8, 3), dtype=np.uint8)
        f.create_dataset("pixels", data=pixels, chunks=(10, 8, 8, 3), compression="gzip")
        f.create_dataset("action", data=actions, chunks=(10, 3), compression="gzip")
        f["episode_idx"] = np.repeat(np.arange(3), lengths)
        f["step_idx"] = np.concatenate([np.arange(n) for n in lengths])

    data = HDF5TrajectoryDataset(
        str(path), num_steps=num_steps, frameskip=frameskip, img_size=img_size, return_uint8=return_uint8
    )
    side = 8 if return_uint8 else img_size  # uint8 frames are resized later, on the GPU.
    assert len(data) > 0
    for i in range(len(data)):
        got, expected = data[i], _per_frame_window(data, i)
        assert got["pixels"].shape == expected["pixels"].shape == (num_steps, 3, side, side)
        assert got["pixels"].dtype == expected["pixels"].dtype
        assert torch.equal(got["pixels"], expected["pixels"])
        assert torch.equal(got["action"], expected["action"])


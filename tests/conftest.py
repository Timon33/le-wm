import tempfile
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.utils import LazyMergeHDF5Dataset


def _create_h5_file(
    path: Path,
    num_episodes: int = 3,
    ep_length: int = 20,
    img_h: int = 32,
    img_w: int = 32,
    action_dim: int = 4,
    obs_dim: int = 6,
    multiview: bool = False,
    num_views: int = 2,
    frameskip: int = 1,
) -> dict:
    """Create a minimal HDF5 dataset file for testing.

    Returns a dict of ground-truth arrays for verification.
    """
    rng = np.random.default_rng(42)
    all_pixels = []
    all_actions = []
    all_observations = []
    all_episode_idx = []
    all_step_idx = []
    ep_lengths = []
    ep_offsets = [0]

    for ep_id in range(num_episodes):
        length = ep_length
        ep_lengths.append(length)

        if multiview:
            for v in range(num_views):
                all_pixels.append(
                    rng.integers(0, 256, (length, img_h, img_w, 3), dtype=np.uint8)
                )
        else:
            all_pixels.append(
                rng.integers(0, 256, (length, img_h, img_w, 3), dtype=np.uint8)
            )

        all_actions.append(rng.standard_normal((length, action_dim)).astype(np.float32))
        all_observations.append(
            rng.standard_normal((length, obs_dim)).astype(np.float32)
        )
        all_episode_idx.append(np.full(length, ep_id, dtype=np.int64))
        all_step_idx.append(np.arange(length, dtype=np.int64))

        ep_offsets.append(ep_offsets[-1] + length)

    ep_offsets = ep_offsets[:-1]
    ep_len_arr = np.array(ep_lengths, dtype=np.int64)
    ep_off_arr = np.array(ep_offsets, dtype=np.int64)

    pixels_arr = np.concatenate(all_pixels, axis=0)
    action_arr = np.concatenate(all_actions, axis=0)
    obs_arr = np.concatenate(all_observations, axis=0)
    ep_idx_arr = np.concatenate(all_episode_idx, axis=0)
    step_idx_arr = np.concatenate(all_step_idx, axis=0)

    with h5py.File(path, "w") as f:
        f.create_dataset("ep_len", data=ep_len_arr)
        f.create_dataset("ep_offset", data=ep_off_arr)
        if multiview:
            for v in range(num_views):
                view_data = np.concatenate(all_pixels[v::num_views], axis=0)
                f.create_dataset(f"pixels.v{v}", data=view_data)
        else:
            f.create_dataset("pixels", data=pixels_arr)
        f.create_dataset("action", data=action_arr)
        f.create_dataset("observation", data=obs_arr)
        f.create_dataset("ep_idx", data=ep_idx_arr.astype(np.int32))
        f.create_dataset("episode_idx", data=ep_idx_arr)
        f.create_dataset("step_idx", data=step_idx_arr)

    return {
        "pixels": pixels_arr,
        "action": action_arr,
        "observation": obs_arr,
        "episode_idx": ep_idx_arr,
        "step_idx": step_idx_arr,
        "ep_len": ep_len_arr,
        "ep_offset": ep_off_arr,
    }


@pytest.fixture
def tmp_h5_single(tmp_path):
    """Create a single-view temp HDF5 file and return (path, ground_truth)."""
    h5_path = tmp_path / "test_single.h5"
    gt = _create_h5_file(h5_path, num_episodes=3, ep_length=20, multiview=False)
    return h5_path, gt


@pytest.fixture
def tmp_h5_multi(tmp_path):
    """Create a multi-view temp HDF5 file and return (path, ground_truth)."""
    h5_path = tmp_path / "test_multi.h5"
    gt = _create_h5_file(
        h5_path, num_episodes=3, ep_length=20, multiview=True, num_views=2
    )
    return h5_path, gt


@pytest.fixture
def single_view_dataset(tmp_h5_single):
    """LazyMergeHDF5Dataset from the single-view temp file."""
    h5_path, _ = tmp_h5_single
    return LazyMergeHDF5Dataset(
        name="test_single",
        frameskip=1,
        num_steps=5,
        keys_to_load=["pixels", "action", "observation"],
        keys_to_cache=["action", "observation"],
        cache_dir=h5_path.parent,
    )


@pytest.fixture
def multi_view_dataset(tmp_h5_multi):
    """LazyMergeHDF5Dataset from the multi-view temp file, with lazy merge."""
    h5_path, _ = tmp_h5_multi
    return LazyMergeHDF5Dataset(
        name="test_multi",
        frameskip=1,
        num_steps=5,
        keys_to_load=["action", "observation"],
        keys_to_cache=["action", "observation"],
        keys_to_merge={"pixels": "pixels"},
        cache_dir=h5_path.parent,
    )


@pytest.fixture
def mock_cfg():
    cfg_dict = {
        "img_size": 224,
        "patch_size": 16,
        "encoder_scale": "tiny",
        "wm": {
            "history_size": 3,
            "num_preds": 1,
            "embed_dim": 192,
            "action_dim": 4,
            "num_views": 1,
            "encoder": {"hidden_projector_dim": 256},
        },
        "predictor": {
            "depth": 2,
            "heads": 4,
            "mlp_dim": 512,
            "dim_head": 32,
            "dropout": 0.0,
            "emb_dropout": 0.0,
        },
        "data": {"dataset": {"frameskip": 1}},
        "loss": {"sigreg": {"kwargs": {"knots": 17, "num_proj": 128}}},
    }
    return OmegaConf.create(cfg_dict)


@pytest.fixture
def mock_cfg_multi_view():
    cfg_dict = {
        "img_size": 224,
        "patch_size": 16,
        "encoder_scale": "tiny",
        "wm": {
            "history_size": 3,
            "num_preds": 1,
            "embed_dim": 192,
            "action_dim": 4,
            "num_views": 4,
            "encoder": {"hidden_projector_dim": 256},
        },
        "predictor": {
            "depth": 2,
            "heads": 4,
            "mlp_dim": 512,
            "dim_head": 32,
            "dropout": 0.0,
            "emb_dropout": 0.0,
        },
        "data": {"dataset": {"frameskip": 1}},
        "loss": {"sigreg": {"kwargs": {"knots": 17, "num_proj": 128}}},
    }
    return OmegaConf.create(cfg_dict)


@pytest.fixture
def dummy_batch(mock_cfg):
    B, T = 2, 5
    return {
        "pixels": torch.randn(B, T, 1, 3, mock_cfg.img_size, mock_cfg.img_size),
        "action": torch.randn(B, T, mock_cfg.wm.action_dim),
        "goal": torch.randn(B, 1, 3, mock_cfg.img_size, mock_cfg.img_size),
    }

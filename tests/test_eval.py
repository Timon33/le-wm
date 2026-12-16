import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.eval import _get_valid_episode_ids, setup_dataset_and_stats
from src.env_utils import stack_multiview_pixels
from src.utils import (
    LazyMergeHDF5Dataset,
    _setup_dataset_and_splits,
    load_eval_frame,
)
from tests.test_data import _make_full_cfg


# ---------------------------------------------------------------------------
# _get_valid_episode_ids
# ---------------------------------------------------------------------------
class TestGetValidEpisodeIds:
    def test_all_long_enough(self, single_view_dataset):
        ds = single_view_dataset
        ep_idx_data = np.array(ds.get_col_data("ep_idx"))
        ep_indices = np.unique(ep_idx_data)

        valid, _ = _get_valid_episode_ids(
            ds, ep_indices, "ep_idx", history_size=3, frameskip=1, goal_offset=5
        )
        assert len(valid) == len(ep_indices)

    def test_some_too_short(self, single_view_dataset):
        ds = single_view_dataset
        ep_idx_data = np.array(ds.get_col_data("ep_idx"))
        ep_indices = np.unique(ep_idx_data)

        valid, _ = _get_valid_episode_ids(
            ds, ep_indices, "ep_idx", history_size=10, frameskip=2, goal_offset=5
        )
        assert len(valid) == 0

    def test_mixed_lengths(self, tmp_path):
        rng = np.random.default_rng(42)
        h5_path = tmp_path / "mixed.h5"
        lengths = [10, 30, 50]

        all_pixels, all_ep, all_act, all_step = [], [], [], []
        offsets = [0]
        for ep_id, length in enumerate(lengths):
            all_pixels.append(rng.integers(0, 256, (length, 32, 32, 3), dtype=np.uint8))
            all_act.append(rng.standard_normal((length, 4)).astype(np.float32))
            all_ep.append(np.full(length, ep_id, dtype=np.int32))
            all_step.append(np.arange(length, dtype=np.int64))
            offsets.append(offsets[-1] + length)

        with h5py.File(h5_path, "w") as f:
            f.create_dataset("pixels", data=np.concatenate(all_pixels))
            f.create_dataset("action", data=np.concatenate(all_act))
            f.create_dataset("ep_idx", data=np.concatenate(all_ep))
            f.create_dataset("episode_idx", data=np.concatenate(all_ep))
            f.create_dataset("step_idx", data=np.concatenate(all_step))
            f.create_dataset("ep_len", data=np.array(lengths, dtype=np.int64))
            f.create_dataset("ep_offset", data=np.array(offsets[:-1], dtype=np.int64))

        ds = LazyMergeHDF5Dataset(
            name="mixed",
            frameskip=1,
            num_steps=5,
            keys_to_load=["pixels", "action"],
            keys_to_cache=["action"],
            cache_dir=h5_path.parent,
        )
        ep_indices = np.unique(np.array(ds.get_col_data("episode_idx")))

        valid, _ = _get_valid_episode_ids(
            ds,
            ep_indices,
            "episode_idx",
            history_size=10,
            frameskip=1,
            goal_offset=5,
        )
        assert sorted(valid) == [1, 2]

    def test_empty_ep_indices(self, single_view_dataset):
        ds = single_view_dataset
        valid, ep_idx_data = _get_valid_episode_ids(
            ds,
            np.array([], dtype=np.int64),
            "ep_idx",
            history_size=3,
            frameskip=1,
            goal_offset=5,
        )
        assert len(valid) == 0
        assert len(ep_idx_data) > 0

    def test_exact_minimum_length(self, tmp_path):
        rng = np.random.default_rng(0)
        ep_len = 12
        h5_path = tmp_path / "exact.h5"

        with h5py.File(h5_path, "w") as f:
            f.create_dataset(
                "pixels",
                data=rng.integers(0, 256, (ep_len, 32, 32, 3), dtype=np.uint8),
            )
            f.create_dataset(
                "action", data=rng.standard_normal((ep_len, 4)).astype(np.float32)
            )
            f.create_dataset("ep_idx", data=np.zeros(ep_len, dtype=np.int32))
            f.create_dataset("episode_idx", data=np.zeros(ep_len, dtype=np.int32))
            f.create_dataset("step_idx", data=np.arange(ep_len, dtype=np.int64))
            f.create_dataset("ep_len", data=np.array([ep_len], dtype=np.int64))
            f.create_dataset("ep_offset", data=np.array([0], dtype=np.int64))

        ds = LazyMergeHDF5Dataset(
            name="exact",
            frameskip=1,
            num_steps=5,
            keys_to_load=["pixels", "action"],
            keys_to_cache=["action"],
            cache_dir=h5_path.parent,
        )

        # (3-1)*2 = 4.  Need: 4 < ep_len - 5 - 1 = 12-6 = 6  → ✓
        valid, _ = _get_valid_episode_ids(
            ds, np.array([0]), "episode_idx", history_size=3, frameskip=2, goal_offset=5
        )
        assert len(valid) == 1

        # (4-1)*2 = 6.  Need: 6 < 12 - 5 - 1 = 6  → ✗
        valid, _ = _get_valid_episode_ids(
            ds, np.array([0]), "episode_idx", history_size=4, frameskip=2, goal_offset=5
        )
        assert len(valid) == 0


# ---------------------------------------------------------------------------
# stack_multiview_pixels
# ---------------------------------------------------------------------------
class TestStackMultiviewPixels:
    B, H, W = 4, 64, 64

    def _make_info(self, num_views, hist=1):
        rng = np.random.default_rng(0)
        info: dict = {}
        for v in range(num_views):
            info[f"pixels.view_{v}"] = rng.integers(
                0, 256, (self.B, hist, self.H, self.W, 3), dtype=np.uint8
            )
        return info

    def test_single_view_shape(self):
        info = self._make_info(1)
        result = stack_multiview_pixels(info, ["view_0"], normalize=True)
        assert result.shape == (self.B, 1, 1, 3, self.H, self.W)

    def test_multi_view_shape(self):
        info = self._make_info(4)
        cameras = ["view_0", "view_1", "view_2", "view_3"]
        result = stack_multiview_pixels(info, cameras, normalize=True)
        assert result.shape == (self.B, 1, 4, 3, self.H, self.W)

    def test_normalize_values(self):
        info = self._make_info(1)
        result = stack_multiview_pixels(info, ["view_0"], normalize=True)
        assert result.dtype == torch.float32
        assert result.min() > -5.0
        assert result.max() < 5.0

    def test_no_normalize(self):
        info = self._make_info(1)
        result = stack_multiview_pixels(info, ["view_0"], normalize=False)
        assert result.dtype == torch.uint8
        assert result.min() >= 0
        assert result.max() <= 255

    def test_torch_tensor_input(self):
        rng = np.random.default_rng(1)
        info: dict = {}
        for v in range(2):
            arr = rng.integers(0, 256, (self.B, 1, self.H, self.W, 3), dtype=np.uint8)
            info[f"pixels.view_{v}"] = torch.from_numpy(arr.copy())
        result = stack_multiview_pixels(info, ["view_0", "view_1"], normalize=True)
        assert result.shape == (self.B, 1, 2, 3, self.H, self.W)
        assert result.dtype == torch.float32

    def test_view_ordering_preserved(self):
        info: dict = {}
        for v in range(3):
            info[f"pixels.view_{v}"] = np.full(
                (self.B, 1, self.H, self.W, 3), v + 10, dtype=np.uint8
            )
        result = stack_multiview_pixels(
            info, ["view_0", "view_1", "view_2"], normalize=False
        )
        for v in range(3):
            assert (result[:, 0, v, 0, 0, 0] == (v + 10)).all()

    def test_multi_frame_history(self):
        info: dict = {
            "pixels.view_0": np.random.randint(
                0, 256, (self.B, 3, self.H, self.W, 3), dtype=np.uint8
            )
        }
        result = stack_multiview_pixels(info, ["view_0"], normalize=True)
        assert result.shape == (self.B, 3, 1, 3, self.H, self.W)


# ---------------------------------------------------------------------------
# setup_dataset_and_stats
# ---------------------------------------------------------------------------
class TestSetupDatasetAndStats:
    @staticmethod
    def _make_cfg(h5_path):
        return OmegaConf.create(
            {
                "img_size": 32,
                "seed": 42,
                "cache_dir": str(h5_path.parent),
                "data": {
                    "dataset": {
                        "name": h5_path.stem,
                        "frameskip": 1,
                        "num_steps": 5,
                        "keys_to_load": ["pixels", "action", "observation"],
                        "keys_to_cache": ["action", "observation"],
                    }
                },
                "loader": {
                    "train_split": 0.8,
                    "val_split": 0.2,
                    "batch_size": 2,
                    "num_workers": 0,
                    "persistent_workers": False,
                    "prefetch_factor": None,
                    "pin_memory": False,
                    "overfit": False,
                    "single_sample": False,
                    "overfit_rep": 10,
                },
            }
        )

    def test_returns_expected_types(self, tmp_h5_single):
        h5_path, _ = tmp_h5_single
        cfg = self._make_cfg(h5_path)
        dataset, ep_indices, normalizer, col_name, id_to_rank = setup_dataset_and_stats(
            cfg
        )

        assert isinstance(dataset, LazyMergeHDF5Dataset)
        assert isinstance(ep_indices, np.ndarray)
        assert isinstance(normalizer.mean, torch.Tensor)
        assert col_name in ("ep_idx", "episode_idx")
        assert isinstance(id_to_rank, dict)

    def test_ep_indices_count(self, tmp_h5_single):
        h5_path, _ = tmp_h5_single
        cfg = self._make_cfg(h5_path)
        _, ep_indices, _, _, _ = setup_dataset_and_stats(cfg)
        assert len(ep_indices) >= 1
        assert len(ep_indices) <= 3

    def test_id_to_rank_mapping(self, tmp_h5_single):
        h5_path, _ = tmp_h5_single
        cfg = self._make_cfg(h5_path)
        _, _, _, _, id_to_rank = setup_dataset_and_stats(cfg)
        assert len(id_to_rank) == 3
        ranks = set(id_to_rank.values())
        assert ranks == {0, 1, 2}

    def test_action_normalizer_has_finite_stats(self, tmp_h5_single):
        h5_path, _ = tmp_h5_single
        cfg = self._make_cfg(h5_path)
        _, _, normalizer, _, _ = setup_dataset_and_stats(cfg)
        assert not torch.isnan(normalizer.mean).any()
        assert not torch.isnan(normalizer.std).any()
        assert (normalizer.std > 1e-8).all()


# ---------------------------------------------------------------------------
# load_eval_frame
# ---------------------------------------------------------------------------
class TestLoadEvalFrame:
    def test_multiview_not_crashing(self, tmp_h5_multi):
        h5_path, _ = tmp_h5_multi

        ds = LazyMergeHDF5Dataset(
            name=h5_path.stem,
            frameskip=1,
            num_steps=5,
            keys_to_load=["action", "observation"],
            keys_to_cache=["action", "observation"],
            keys_to_merge={"pixels": "pixels"},
            cache_dir=h5_path.parent,
        )

        cfg = _make_full_cfg(
            h5_path, dataset_overrides={"keys_to_load": ["action", "observation"]}
        )
        ds, _, _ = _setup_dataset_and_splits(cfg, ds, verbose=False)
        assert ds.transform is not None

        result = load_eval_frame(ds, ep_rank=0, local_idx=0, frameskip=2, ep_len=20)

        assert result["pixels"].ndim == 4
        assert result["action"].ndim == 1
        assert torch.isfinite(result["pixels"]).all()
        assert torch.isfinite(result["action"]).all()

    def test_single_view_shapes(self, single_view_dataset, tmp_h5_single):
        h5_path, _ = tmp_h5_single
        ds = single_view_dataset

        cfg = _make_full_cfg(h5_path)
        ds, _, _ = _setup_dataset_and_splits(cfg, ds, verbose=False)
        assert ds.transform is not None

        result = load_eval_frame(ds, ep_rank=0, local_idx=0, frameskip=2, ep_len=20)

        assert result["pixels"].ndim == 4
        assert result["action"].ndim == 1
        assert torch.isfinite(result["pixels"]).all()
        assert torch.isfinite(result["action"]).all()

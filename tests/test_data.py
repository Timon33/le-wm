from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.utils import (
    LazyMergeHDF5Dataset,
    StandardScaler,
    _setup_dataset_and_splits,
    get_column_normalizer,
    get_data_loaders,
    get_img_preprocessor,
    get_probe_val_loader,
)

_KEYS_TO_LOAD = ["pixels", "action", "observation"]
_KEYS_TO_CACHE = ["action", "observation"]


def _make_data_cfg(h5_path, **overrides):
    defaults = {
        "name": h5_path.stem,
        "frameskip": 1,
        "num_steps": 5,
        "keys_to_load": list(_KEYS_TO_LOAD),
        "keys_to_cache": list(_KEYS_TO_CACHE),
    }
    defaults.update(overrides)
    return defaults


def _make_loader_cfg(**overrides):
    defaults = {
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
    }
    defaults.update(overrides)
    return defaults


def _make_full_cfg(h5_path, loader_overrides=None, dataset_overrides=None):
    return OmegaConf.create(
        {
            "img_size": 32,
            "seed": 0,
            "cache_dir": str(h5_path.parent),
            "data": {"dataset": _make_data_cfg(h5_path, **(dataset_overrides or {}))},
            "loader": _make_loader_cfg(**(loader_overrides or {})),
        }
    )


class TestStandardScaler:
    def test_basic(self):
        mean = torch.tensor([1.0, 2.0])
        std = torch.tensor([0.5, 3.0])
        scaler = StandardScaler(mean=mean, std=std)
        x = torch.tensor([3.0, 8.0])
        out = scaler(x)
        expected = (x - mean) / std
        assert torch.allclose(out, expected)

    def test_inverse(self):
        mean = torch.tensor([1.0, 2.0])
        std = torch.tensor([0.5, 3.0])
        scaler = StandardScaler(mean=mean, std=std)
        x = torch.tensor([3.0, 8.0])
        normalized = scaler(x)
        recovered = scaler.inverse(normalized)
        assert torch.allclose(recovered, x, atol=1e-5)

    def test_to_device(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        mean = torch.tensor([1.0])
        std = torch.tensor([1.0])
        scaler = StandardScaler(mean=mean, std=std)
        scaler = scaler.to("cuda")
        assert scaler.mean.device.type == "cuda"
        assert scaler.std.device.type == "cuda"

    def test_batch_dim(self):
        mean = torch.tensor([[1.0, 2.0]])
        std = torch.tensor([[0.5, 3.0]])
        scaler = StandardScaler(mean=mean, std=std)
        x = torch.tensor([[3.0, 8.0], [5.0, 14.0]])
        out = scaler(x)
        expected = (x - mean) / std
        assert torch.allclose(out, expected)


class TestGetImgPreprocessor:
    def test_single_view(self):
        preprocessor = get_img_preprocessor(
            source="pixels", target="pixels", img_size=64, num_channels=3
        )
        x = {"pixels": torch.rand(5, 3, 64, 64)}
        out = preprocessor(x)
        assert out["pixels"].shape == (5, 1, 3, 64, 64)

    def test_multi_view(self):
        num_views = 4
        num_channels = num_views * 3
        preprocessor = get_img_preprocessor(
            source="pixels", target="pixels", img_size=64, num_channels=num_channels
        )
        x = {"pixels": torch.rand(5, 64, 64, num_channels)}
        out = preprocessor(x)
        assert out["pixels"].shape == (5, num_views, 3, 64, 64)

    def test_output_values_normalized(self):
        preprocessor = get_img_preprocessor(
            source="pixels", target="pixels", img_size=64, num_channels=3
        )
        x = {"pixels": torch.rand(5, 3, 64, 64)}
        out = preprocessor(x)
        assert out["pixels"].mean().abs() < 2.0


class TestLazyMergeHDF5Dataset:
    def test_construction_and_length(self, single_view_dataset):
        ds = single_view_dataset
        assert len(ds) > 0
        assert ds.frameskip == 1
        assert ds.num_steps == 5

    def test_clip_indices_within_episodes(self, single_view_dataset):
        ds = single_view_dataset
        for ep_idx, start in ds.clip_indices:
            assert start + ds.span <= ds.lengths[ep_idx]

    def test_getitem_shapes_single_view(self, single_view_dataset):
        ds = single_view_dataset
        sample = ds[0]
        assert "pixels" in sample
        assert "action" in sample
        assert "observation" in sample
        assert sample["pixels"].shape[0] == ds.num_steps
        assert sample["pixels"].ndim == 4
        assert sample["pixels"].shape[1] == 3
        assert sample["action"].shape == (ds.num_steps, 4)
        assert sample["observation"].shape[0] == ds.num_steps

    def test_pixel_permute_hwc_to_chw(self, single_view_dataset):
        ds = single_view_dataset
        sample = ds[0]
        pixels = sample["pixels"]
        assert pixels.ndim == 4
        assert pixels.shape[1] == 3
        assert pixels.shape[2] == 32
        assert pixels.shape[3] == 32

    def test_action_not_frameskipped(self, tmp_path):
        h5_path = tmp_path / "test_frameskip.h5"
        rng = np.random.default_rng(0)
        ep_length = 20
        with h5py.File(h5_path, "w") as f:
            f.create_dataset("ep_len", data=np.array([ep_length]))
            f.create_dataset("ep_offset", data=np.array([0]))
            f.create_dataset(
                "pixels",
                data=rng.integers(0, 256, (ep_length, 8, 8, 3), dtype=np.uint8),
            )
            f.create_dataset(
                "action", data=rng.standard_normal((ep_length, 2)).astype(np.float32)
            )
            f.create_dataset("ep_idx", data=np.zeros(ep_length, dtype=np.int32))
            f.create_dataset("step_idx", data=np.arange(ep_length, dtype=np.int64))

        frameskip = 3
        num_steps = 4
        ds = LazyMergeHDF5Dataset(
            name="test_frameskip",
            frameskip=frameskip,
            num_steps=num_steps,
            keys_to_load=["pixels", "action"],
            keys_to_cache=["action"],
            cache_dir=h5_path.parent,
        )
        sample = ds[0]
        assert sample["pixels"].shape[0] == num_steps
        assert sample["action"].shape[0] == num_steps

    def test_column_cache_populated(self, single_view_dataset):
        ds = single_view_dataset
        assert "action" in ds._cache
        assert "observation" in ds._cache
        cached_action = ds._cache["action"]
        assert isinstance(cached_action, np.ndarray)
        assert cached_action.ndim == 2

    def test_get_col_data(self, single_view_dataset, tmp_h5_single):
        ds = single_view_dataset
        _, gt = tmp_h5_single
        col_data = ds.get_col_data("action")
        assert isinstance(col_data, np.ndarray)
        assert col_data.shape == gt["action"].shape
        np.testing.assert_array_almost_equal(col_data, gt["action"])

    def test_get_num_channels(self, single_view_dataset):
        ds = single_view_dataset
        assert ds.get_num_channels("pixels") == 3

    def test_get_dim(self, single_view_dataset):
        ds = single_view_dataset
        assert ds.get_dim("action") == 4
        assert ds.get_dim("observation") == 6

    def test_load_episode(self, single_view_dataset):
        ds = single_view_dataset
        ep = ds.load_episode(0)
        assert "pixels" in ep
        assert ep["pixels"].shape[0] == ds.lengths[0]

    def test_merge_col_lazy(self, multi_view_dataset):
        ds = multi_view_dataset
        assert "pixels" in ds._merge_map
        assert "pixels.v0" in ds._merge_map["pixels"]
        assert "pixels.v1" in ds._merge_map["pixels"]

    def test_multiview_getitem(self, multi_view_dataset):
        ds = multi_view_dataset
        sample = ds[0]
        pixels = sample["pixels"]
        assert pixels.ndim == 4
        assert pixels.shape[0] == ds.num_steps
        assert pixels.shape[-1] == 6

    def test_load_chunk(self, single_view_dataset):
        ds = single_view_dataset
        ep_indices = np.array([0, 0])
        starts = np.array([0, 1])
        ends = np.array([5, 6])
        chunks = ds.load_chunk(ep_indices, starts, ends)
        assert len(chunks) == 2
        assert "pixels" in chunks[0]
        assert "action" in chunks[0]

    def test_get_col_shape(self, single_view_dataset):
        ds = single_view_dataset
        shape = ds.get_col_shape("pixels")
        assert shape[-1] == 3
        shape = ds.get_col_shape("action")
        assert shape[-1] == 4


class TestGetColumnNormalizer:
    def test_basic(self, single_view_dataset):
        ds = single_view_dataset
        scaler = get_column_normalizer(ds, "action")
        assert isinstance(scaler, StandardScaler)
        col_data = torch.from_numpy(ds.get_col_data("action"))
        normalized = scaler(col_data)
        assert normalized.mean().abs() < 0.1
        assert (normalized.std() - 1.0).abs() < 0.1

    def test_nan_filtering(self, tmp_path):
        h5_path = tmp_path / "test_nan.h5"
        rng = np.random.default_rng(0)
        ep_length = 20
        data = rng.standard_normal((ep_length, 2)).astype(np.float32)
        data[3, 0] = float("nan")
        data[7, 1] = float("nan")
        with h5py.File(h5_path, "w") as f:
            f.create_dataset("ep_len", data=np.array([ep_length]))
            f.create_dataset("ep_offset", data=np.array([0]))
            f.create_dataset("action", data=data)
            f.create_dataset("ep_idx", data=np.zeros(ep_length, dtype=np.int32))
            f.create_dataset("step_idx", data=np.arange(ep_length, dtype=np.int64))

        ds = LazyMergeHDF5Dataset(
            name="test_nan",
            frameskip=1,
            num_steps=5,
            keys_to_load=["action"],
            keys_to_cache=["action"],
            cache_dir=h5_path.parent,
        )
        scaler = get_column_normalizer(ds, "action")
        assert not torch.isnan(scaler.mean).any()
        assert not torch.isnan(scaler.std).any()


class TestSetupDatasetAndSplits:
    def test_split_ratio(self, single_view_dataset, tmp_h5_single):
        h5_path, _ = tmp_h5_single
        cfg = _make_full_cfg(
            h5_path, loader_overrides={"train_split": 0.8, "val_split": 0.2}
        )
        ds = single_view_dataset
        ds, train_idx, val_idx = _setup_dataset_and_splits(cfg, ds, verbose=False)
        total = len(train_idx) + len(val_idx)
        assert total > 0
        assert len(train_idx) > 0
        assert len(val_idx) > 0

    def test_no_overlap_between_splits(self, single_view_dataset, tmp_h5_single):
        h5_path, _ = tmp_h5_single
        cfg = _make_full_cfg(
            h5_path, loader_overrides={"train_split": 0.5, "val_split": 0.5}
        )
        ds = single_view_dataset
        ds, train_idx, val_idx = _setup_dataset_and_splits(cfg, ds, verbose=False)
        train_set = set(train_idx)
        val_set = set(val_idx)
        assert train_set.isdisjoint(val_set)

    def test_overfit_mode(self, tmp_path):
        from tests.conftest import _create_h5_file

        h5_path = tmp_path / "test_overfit.h5"
        _create_h5_file(h5_path, num_episodes=3, ep_length=20)
        cfg = _make_full_cfg(h5_path, loader_overrides={"overfit": True})
        ds = LazyMergeHDF5Dataset(
            name="test_overfit",
            frameskip=1,
            num_steps=5,
            keys_to_load=list(_KEYS_TO_LOAD),
            keys_to_cache=list(_KEYS_TO_CACHE),
            cache_dir=h5_path.parent,
        )
        ds, train_idx, val_idx = _setup_dataset_and_splits(cfg, ds, verbose=False)
        assert len(train_idx) == 10 * len(val_idx)

    def test_transform_attached(self, single_view_dataset, tmp_h5_single):
        h5_path, _ = tmp_h5_single
        cfg = _make_full_cfg(h5_path)
        ds = single_view_dataset
        assert ds.transform is None
        ds, _, _ = _setup_dataset_and_splits(cfg, ds, verbose=False)
        assert ds.transform is not None

    def test_wm_dims_set(self, single_view_dataset, tmp_h5_single):
        h5_path, _ = tmp_h5_single
        cfg = _make_full_cfg(h5_path)
        ds = single_view_dataset
        ds, _, _ = _setup_dataset_and_splits(cfg, ds, verbose=False)
        assert cfg.wm.action_dim == 4
        assert cfg.wm.observation_dim == 6
        assert cfg.wm.num_channels == 3
        assert cfg.wm.num_views == 1


class TestGetDataLoaders:
    def test_dataloader_yields_correct_keys(self, tmp_path):
        from tests.conftest import _create_h5_file

        h5_path = tmp_path / "test_dl.h5"
        _create_h5_file(h5_path, num_episodes=3, ep_length=20)
        cfg = _make_full_cfg(h5_path, loader_overrides={"batch_size": 2})
        train_dl, val_dl = get_data_loaders(cfg)
        batch = next(iter(train_dl))
        assert "pixels" in batch
        assert "action" in batch
        assert "observation" in batch

    def test_dataloader_batch_shapes(self, tmp_path):
        from tests.conftest import _create_h5_file

        h5_path = tmp_path / "test_dl2.h5"
        _create_h5_file(h5_path, num_episodes=3, ep_length=20)
        cfg = _make_full_cfg(h5_path, loader_overrides={"batch_size": 2})
        train_dl, val_dl = get_data_loaders(cfg)
        batch = next(iter(train_dl))
        B = batch["action"].shape[0]
        T = 5
        assert batch["action"].shape == (B, T, 4)
        assert batch["pixels"].ndim == 6
        assert batch["pixels"].shape[0] == B
        assert batch["pixels"].shape[1] == T
        assert batch["pixels"].shape[2] == 1
        assert batch["pixels"].shape[3] == 3

    def test_train_and_val_both_produce_batches(self, tmp_path):
        from tests.conftest import _create_h5_file

        h5_path = tmp_path / "test_dl3.h5"
        _create_h5_file(h5_path, num_episodes=3, ep_length=20)
        cfg = _make_full_cfg(h5_path, loader_overrides={"batch_size": 2})
        train_dl, val_dl = get_data_loaders(cfg)
        train_batch = next(iter(train_dl))
        val_batch = next(iter(val_dl))
        assert train_batch["action"].shape[0] > 0
        assert val_batch["action"].shape[0] > 0


class TestGetProbeValLoader:
    def test_probe_val_loader_custom_num_steps(self, tmp_path):
        from tests.conftest import _create_h5_file

        h5_path = tmp_path / "test_probe.h5"
        _create_h5_file(h5_path, num_episodes=3, ep_length=20)
        cfg = _make_full_cfg(
            h5_path,
            loader_overrides={"batch_size": 2},
            dataset_overrides={"num_steps": 5},
        )
        probe_loader = get_probe_val_loader(cfg, num_steps=10)
        batch = next(iter(probe_loader))
        assert batch["action"].shape[1] == 10
        assert batch["pixels"].shape[1] == 10

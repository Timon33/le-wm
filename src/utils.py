import re
from typing import Any

import numpy as np
import torch
from pathlib import Path

import torchvision.transforms.v2
from omegaconf import open_dict, DictConfig, OmegaConf
from stable_pretraining import data as dt
import stable_worldmodel as swm
import stable_pretraining as spt
from stable_worldmodel.data import HDF5Dataset

_IMAGENET_MEAN = torch.tensor(dt.dataset_stats.ImageNet["mean"]).view(3, 1, 1)
_IMAGENET_STD = torch.tensor(dt.dataset_stats.ImageNet["std"]).view(3, 1, 1)


class LazyMergeHDF5Dataset(HDF5Dataset):
    """HDF5Dataset that defers column merging until slice-load time.

    The parent HDF5Dataset eagerly full-loads and concatenates source columns
    at construction time via merge_col(), which OOMs for large pixel columns.
    This subclass records merge metadata and performs the concatenation
    lazily per-clip in _load_slice(), keeping per-clip memory negligible.
    """

    def __init__(self, *args: Any, **kwargs: Any):
        keys_to_merge = kwargs.pop("keys_to_merge", None)
        super().__init__(*args, **kwargs, keys_to_merge=None)
        self._merge_map: dict[str, list[str]] = {}
        self._merge_map_dim: dict[str, int] = {}
        if keys_to_merge:
            for target, source in keys_to_merge.items():
                self.merge_col(source, target)

    def merge_col(
        self,
        source: list[str] | str,
        target: str,
        dim: int = -1,
    ) -> None:
        if isinstance(source, str):
            self._open()
            assert self.h5_file is not None
            source = [k for k in self.h5_file.keys() if re.match(source, k)]
        self._merge_map[target] = list(source)
        self._merge_map_dim[target] = dim
        if target not in self._keys:
            self._keys.append(target)

    def get_col_shape(self, col: str) -> tuple[int, ...]:
        if col in self._merge_map:
            self._open()
            assert self.h5_file is not None
            dim = self._merge_map_dim[col]
            shapes = [self.h5_file[s].shape for s in self._merge_map[col]]  # type: ignore  # h5py: Dataset | Group | Datatype union
            merged = list(shapes[0])
            merged[dim] = sum(s[dim] for s in shapes)
            return tuple(merged)
        if col in self._cache:
            return tuple(self._cache[col].shape)
        self._open()
        assert self.h5_file is not None
        return tuple(self.h5_file[col].shape)  # type: ignore[union-attr]  # h5py stubs

    def get_num_channels(self, col: str) -> int:
        return self.get_col_shape(col)[-1]

    def get_dim(self, col: str) -> int:
        shape = self.get_col_shape(col)
        return int(np.prod(shape[1:])) if len(shape) > 1 else 1

    def _load_slice(
        self, ep_idx: int, start: int, end: int, skip_transform: bool = False
    ) -> dict:
        self._open()
        assert self.h5_file is not None
        g_start = self.offsets[ep_idx] + start
        g_end = self.offsets[ep_idx] + end
        steps: dict[str, Any] = {}

        for col in self._keys:
            if col in self._merge_map:
                parts = []
                for s in self._merge_map[col]:
                    # Read strided directly so h5py only pulls the frames we keep
                    # (frameskip=5 -> 5x less pixel IO than reading the full span
                    # and subsampling in memory). Actions keep every step.
                    if col != "action":
                        s_data = self.h5_file[s][g_start:g_end : self.frameskip]  # type: ignore  # h5py slicing
                    else:
                        s_data = self.h5_file[s][g_start:g_end]  # type: ignore  # h5py slicing
                    parts.append(s_data)
                data: np.ndarray = np.concatenate(parts, axis=self._merge_map_dim[col])
                steps[col] = torch.from_numpy(data)
                if data.ndim == 4 and data.shape[-1] in (1, 3):
                    steps[col] = steps[col].permute(0, 3, 1, 2)
            else:
                src = self._cache if col in self._cache else self.h5_file
                # Strided read: pull only the kept frames from disk (see merge
                # branch above). Actions keep every step.
                if col != "action":
                    raw = src[col][g_start:g_end : self.frameskip]  # type: ignore  # h5py slicing
                else:
                    raw = src[col][g_start:g_end]  # type: ignore  # h5py slicing

                if isinstance(raw, np.ndarray):
                    steps[col] = torch.from_numpy(raw)
                    if raw.ndim == 4 and raw.shape[-1] in (1, 3):
                        steps[col] = steps[col].permute(0, 3, 1, 2)
                else:
                    val = raw[0] if len(raw) > 0 else b""  # type: ignore  # bytes/string access
                    steps[col] = val.decode() if isinstance(val, bytes) else val

        return (
            self.transform(steps) if (self.transform and not skip_transform) else steps
        )

    def clone_for_num_steps(self, num_steps: int) -> "LazyMergeHDF5Dataset":
        """Return a lightweight clone sharing this dataset's cached columns,
        merge map, keys, file path, episode metadata, frameskip, and transform,
        but with `span` and `clip_indices` recomputed for a different `num_steps`.

        Used by the latent probe to build a long-horizon loader without
        re-reading or re-caching the full dataset from disk.
        """
        clone = LazyMergeHDF5Dataset.__new__(LazyMergeHDF5Dataset)
        clone.h5_path = self.h5_path
        clone.h5_file = None
        clone._cache = self._cache
        clone._merge_map = self._merge_map
        clone._merge_map_dim = self._merge_map_dim
        clone._keys = list(self._keys)
        clone.lengths = self.lengths
        clone.offsets = self.offsets
        clone.frameskip = self.frameskip
        clone.num_steps = num_steps
        clone.span = num_steps * self.frameskip
        clone.transform = self.transform
        clone.clip_indices = [
            (ep, start)
            for ep, length in enumerate(clone.lengths)
            if length >= clone.span
            for start in range(length - clone.span + 1)
        ]
        return clone


def denormalize_imagenet(tensor: torch.Tensor) -> torch.Tensor:
    c = tensor.shape[-3]
    mean = _IMAGENET_MEAN.to(tensor).repeat(c // 3, 1, 1)
    std = _IMAGENET_STD.to(tensor).repeat(c // 3, 1, 1)
    return (tensor * std + mean).clamp(0, 1)


def get_img_preprocessor(
    source: str, target: str, img_size: int = 224, num_channels: int = 3
):
    imagenet_stats = dt.dataset_stats.ImageNet.copy()
    imagenet_stats["mean"] = imagenet_stats["mean"] * (num_channels // 3)
    imagenet_stats["std"] = imagenet_stats["std"] * (num_channels // 3)

    transforms = []
    if num_channels > 3:
        # HDF5Dataset only permutes if channels are 1 or 3.
        # For merged views (e.g. 12 channels), we must permute (T, H, W, C) -> (T, C, H, W) manually.
        permute = dt.transforms.WrapTorchTransform(
            lambda x: x.permute(0, 3, 1, 2), source=source, target=target
        )
        transforms.append(permute)

    to_image = dt.transforms.ToImage(**imagenet_stats, source=source, target=target)
    resize = dt.transforms.Resize(img_size, source=source, target=target)
    transforms.extend([to_image, resize])

    num_views = num_channels // 3
    reshape = dt.transforms.WrapTorchTransform(
        lambda x: x.reshape(x.shape[0], num_views, 3, *x.shape[2:]),
        source=source,
        target=target,
    )
    transforms.append(reshape)

    return dt.transforms.Compose(*transforms)


class StandardScaler:
    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        self.mean = mean
        self.std = std

    def to(self, device):
        self.mean = self.mean.to(device)
        self.std = self.std.to(device)
        return self

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / self.std).float()

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.std + self.mean).float()


def get_column_normalizer(dataset, col: str):
    """Get normalizer for a specific column in the dataset."""
    col_data = dataset.get_col_data(col)
    data = torch.from_numpy(np.array(col_data))
    data = data[~torch.isnan(data).any(dim=1)]

    mean = data.mean(0, keepdim=True).clone()
    std = data.std(0, keepdim=True).clone()
    print(
        f"DEBUG Normalizer ({col}): mean_avg={mean.mean():.4f}, std_avg={std.mean():.4f}"
    )
    if (std < 1e-4).any():
        print(
            f"WARNING: Low variance in {col} at indices {torch.where(std < 1e-4)[1].tolist()}"
        )

    scaler = StandardScaler(mean=mean, std=std)

    return scaler


def get_dataset(cfg) -> HDF5Dataset:
    dataset_path = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
    return LazyMergeHDF5Dataset(
        **cfg.data.dataset, transform=None, cache_dir=dataset_path
    )


def _setup_dataset_and_splits(cfg, dataset, verbose=True):
    # Detect number of channels from dataset
    pixel_col = "pixels"
    num_channels = dataset.get_num_channels(pixel_col)
    num_views = num_channels // 3

    transforms: list[torchvision.transforms.v2.Transform] = [
        get_img_preprocessor(
            source="pixels",
            target="pixels",
            img_size=cfg.img_size,
            num_channels=num_channels,
        )
    ]

    with open_dict(cfg):
        if not hasattr(cfg, "wm") or cfg.wm is None:
            cfg.wm = OmegaConf.create({})
        cfg.wm.num_channels = num_channels
        cfg.wm.num_views = num_views
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue

            normalizer = dt.transforms.WrapTorchTransform(
                get_column_normalizer(dataset, col), source=col, target=col
            )
            transforms.append(normalizer)

            if hasattr(cfg, "wm"):
                setattr(cfg.wm, f"{col}_dim", dataset.get_dim(col))

    transform = spt.data.transforms.Compose(*transforms)
    dataset.transform = transform

    train_indices, val_indices = _compute_train_val_indices(
        dataset, cfg, verbose=verbose
    )
    return dataset, train_indices, val_indices


def _compute_train_val_indices(
    dataset, cfg, verbose: bool = True
) -> tuple[list[int], list[int]]:
    """Partition `dataset.clip_indices` into train/val index lists using a
    seed-deterministic episode-id split. Reused by both the main dataset setup
    and the long-horizon probe loader (which only needs the split, not the
    transforms/normalizers).
    """
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    # Map each episode index to its episode ID
    ep_offsets = dataset.offsets
    all_ep_idx_data = np.array(dataset.get_col_data(col_name))
    episode_id_map = all_ep_idx_data[ep_offsets]

    unique_ep_ids = np.unique(episode_id_map)

    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(unique_ep_ids)

    if cfg.loader.get("overfit", False):
        unique_ep_ids = unique_ep_ids[:1]
        train_ep_ids = set(unique_ep_ids)
        val_ep_ids = set(unique_ep_ids)
        if verbose:
            print(f"[Overfit] Using single episode ID: {unique_ep_ids[0]}")
    else:
        if cfg.loader.train_split + cfg.loader.val_split > 1:
            cfg.loader.val_split = 1 - cfg.loader.train_split
            print("train_split + val_split should be less than or equal to 1")
            print(f"new val_split is {cfg.loader.val_split}")

        n_train_ep = int(len(unique_ep_ids) * cfg.loader.train_split)
        n_val_ep = int(round(len(unique_ep_ids) * cfg.loader.val_split))
        train_ep_ids = set(unique_ep_ids[:n_train_ep])
        val_ep_ids = set(unique_ep_ids[n_train_ep : n_train_ep + n_val_ep])

    # Partition clip indices by episode ID
    train_indices = []
    val_indices = []
    for i, (ep_rank, _) in enumerate(dataset.clip_indices):
        ep_id = episode_id_map[ep_rank]
        if ep_id in train_ep_ids:
            train_indices.append(i)
        if ep_id in val_ep_ids:
            val_indices.append(i)

    if cfg.loader.get("overfit", False):
        train_indices = train_indices * cfg.loader.overfit_rep

    if cfg.loader.get("single_sample", False):
        train_indices = (
            train_indices[:1] * cfg.loader.batch_size * cfg.loader.overfit_rep
        )
        val_indices = val_indices[:1] * cfg.loader.batch_size
        if verbose:
            print(f"[Single Sample] Using only 1 sample for train and val")

    if verbose:
        print(f"[Dataset] Total unique episodes: {len(unique_ep_ids)}")
        print(f"[Dataset] Training episodes: {len(train_ep_ids)}")
        print(f"[Dataset] Validation episodes: {len(val_ep_ids)}")
        print(f"[Dataset] Training samples: {len(train_indices)}")
        print(f"[Dataset] Validation samples: {len(val_indices)}")

    return train_indices, val_indices


def get_data_loaders(cfg):
    # Workers ship batches to the main process via shared memory. Containers
    # (e.g. Docker) default to a tiny 64MB /dev/shm, which overflows with many
    # workers + large pixel batches ("No space left on device (28)"). The
    # file_system strategy routes IPC through container disk instead, so high
    # num_workers is safe. Must be set before any worker is spawned.
    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
    except RuntimeError:
        pass

    dataset = get_dataset(cfg)
    dataset, train_indices, val_indices = _setup_dataset_and_splits(cfg, dataset)

    train_set = torch.utils.data.Subset(dataset, train_indices)  # type: ignore
    val_set = torch.utils.data.Subset(dataset, val_indices)  # type: ignore

    rnd_gen = torch.Generator().manual_seed(cfg.seed)

    train = torch.utils.data.DataLoader(
        train_set,
        batch_size=cfg.loader.batch_size,
        num_workers=cfg.loader.num_workers,
        persistent_workers=cfg.loader.persistent_workers,
        prefetch_factor=cfg.loader.prefetch_factor,
        pin_memory=cfg.loader.pin_memory,
        shuffle=True,
        drop_last=True,
        generator=rnd_gen,
    )
    # Val uses far fewer workers: it runs infrequently but its persistent
    # workers stay alive alongside train's, and each worker holds ~300MB pixel
    # batches in shared memory. With train at 48 workers, matching val at 48
    # doubles the IPC buffer and OOMs the (RAM-backed) shm. A small pool keeps
    # validation cheap without starving it.
    val_num_workers = cfg.loader.get("val_num_workers", min(8, cfg.loader.num_workers))
    val = torch.utils.data.DataLoader(
        val_set,
        batch_size=cfg.loader.batch_size,
        num_workers=val_num_workers,
        persistent_workers=cfg.loader.persistent_workers and val_num_workers > 0,
        prefetch_factor=cfg.loader.prefetch_factor if val_num_workers > 0 else None,
        pin_memory=cfg.loader.pin_memory,
        shuffle=True,
        drop_last=True,
        generator=rnd_gen,
    )

    return train, val


def get_val_dataset(cfg, num_steps: int | None = None):
    """Build the transformed dataset and validation clip indices.

    Reused by both the latent probe (which passes a longer ``num_steps``) and
    the eval pipeline. When ``num_steps`` is provided a deep copy of ``cfg`` is
    made so the caller's config is left untouched; otherwise ``cfg`` is used
    directly and ``_setup_dataset_and_splits`` may populate ``cfg.wm`` with
    channel/view/dim metadata as a side effect.
    """
    if num_steps is not None:
        cfg = OmegaConf.create(OmegaConf.to_yaml(cfg))
        with open_dict(cfg):
            cfg.data.dataset.num_steps = num_steps

    dataset = get_dataset(cfg)
    dataset, _, val_indices = _setup_dataset_and_splits(cfg, dataset, verbose=False)
    return dataset, val_indices


def get_probe_val_loader(cfg, num_steps: int, base_dataset=None):
    if base_dataset is not None:
        dataset = base_dataset.clone_for_num_steps(num_steps)
        _, val_indices = _compute_train_val_indices(dataset, cfg, verbose=False)
    else:
        dataset, val_indices = get_val_dataset(cfg, num_steps)

    val_set = torch.utils.data.Subset(dataset, val_indices)  # type: ignore
    val_loader = torch.utils.data.DataLoader(
        val_set,
        batch_size=cfg.loader.batch_size,
        num_workers=0,
        pin_memory=cfg.loader.pin_memory,
        shuffle=False,
        drop_last=False,
    )

    return val_loader


def load_eval_frame(
    dataset, ep_rank: int, local_idx: int, frameskip: int, ep_len: int | None = None
) -> dict[str, Any]:
    """Load a single eval frame from a dataset episode and apply transforms.

    Loads a slice of ``frameskip`` timesteps via ``_load_slice`` (skipping the
    built-in transform), pads actions to a full block so short slices at
    episode boundaries stay aligned with training-time action blocks, then
    runs the dataset's transform pipeline **once** to reshape multiview pixels
    to ``(V, 3, H, W)`` and normalize actions. The frameskip block is finally
    collapsed: pixels -> first frame, action -> flattened ``(A * frameskip,)``.
    """
    end_idx = local_idx + frameskip
    if ep_len is not None:
        end_idx = min(end_idx, ep_len)

    raw = dataset._load_slice(ep_rank, local_idx, end_idx, skip_transform=True)

    if isinstance(raw.get("action"), torch.Tensor):
        act = raw["action"]
        if act.shape[0] < frameskip:
            pad = frameskip - act.shape[0]
            act = torch.cat(
                [
                    act,
                    torch.zeros(
                        pad, *act.shape[1:], dtype=act.dtype, device=act.device
                    ),
                ],
                dim=0,
            )
            raw["action"] = act

    data = dataset.transform(raw) if dataset.transform is not None else raw

    out: dict[str, Any] = {}
    for k, v in data.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1:
            out[k] = v.flatten(0, 1) if k == "action" else v.select(0, 0)
        else:
            out[k] = v
    return out


def get_episodes_length(dataset, episodes):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"

    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data("step_idx")
    lengths = []
    for ep_id in episodes:
        lengths.append(np.max(step_idx[episode_idx == ep_id]) + 1)
    return np.array(lengths)


def get_checkpoint_dir(cfg: DictConfig):
    ckpt_path = Path(swm.data.utils.get_cache_dir(), "checkpoints", f"{cfg.run_name}")
    if cfg.resume:
        pass

    return ckpt_path


def get_checkpoint_path(cfg):
    return Path(get_checkpoint_dir(cfg), "lewm_weights.ckpt")

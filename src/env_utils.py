import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
import stable_worldmodel as swm

from src.multiview_env import register_multiview_env


def load_camera_config(cfg: DictConfig) -> tuple[str, dict]:
    cameras = cfg.data.cameras if hasattr(cfg, "data") else None

    if cameras is None:
        raise ValueError(
            "No 'cameras' key found in config. Expected cfg.data.cameras or cfg.cameras."
        )

    camera_config = OmegaConf.to_container(cameras, resolve=True)
    env_id = "swm/DynamicMultiviewCube-v0"
    register_multiview_env(env_id, camera_config)
    return env_id, camera_config


def make_multiview_world(
    cfg: DictConfig, num_envs: Optional[int] = None
) -> tuple[swm.World, dict]:
    env_id, camera_config = load_camera_config(cfg)
    cfg.data.world.env_name = env_id

    if num_envs is not None:
        cfg.data.world.num_envs = num_envs

    world = swm.World(
        image_shape=(cfg.eval.img_size, cfg.eval.img_size),
        **cfg.data.world,
    )
    return world, camera_config


_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])


def stack_multiview_pixels(
    infos: dict, camera_names: list[str], normalize: bool = True
) -> torch.Tensor:
    views: list[torch.Tensor] = []
    nc = None
    for cam_name in camera_names:
        key = f"pixels.{cam_name}"
        pixels = infos[key]

        if isinstance(pixels, np.ndarray):
            pixels = torch.from_numpy(pixels.copy())

        lead_shape = pixels.shape[:-3]
        pixels = pixels.reshape(-1, *pixels.shape[-3:])
        nc = nc or len(lead_shape)
        pixels = pixels.permute(0, 3, 1, 2)

        if normalize:
            pixels = pixels.float() / 255.0
            mean = _IMAGENET_MEAN.view(1, 3, 1, 1).to(pixels.device)
            std = _IMAGENET_STD.view(1, 3, 1, 1).to(pixels.device)
            pixels = (pixels - mean) / std

        pixels = pixels.reshape(*lead_shape, 3, *pixels.shape[-2:])
        views.append(pixels)

    return torch.stack(views, dim=nc)

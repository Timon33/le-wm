"""Train a pixel decoder on top of a frozen JEPA encoder.

Used as a probe of what the latent actually carries: the encoder is loaded from
a pretrained checkpoint and frozen, and only a decoder is fit on top of its
embeddings. Setting `decoder.target_view` to a camera that is *not* in
`decoder.encoder_views` turns this into novel-view synthesis — the decoder can
only produce that view if the 192-d latent encodes scene geometry rather than
per-view appearance.
"""

from functools import partial
from pathlib import Path

import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
import wandb
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict
from torchvision import utils as vutils

from src.eval import load_jepa_model
from src.module import LeWMDecoder, SIGReg
from src.train import ModelSaveCheckpointCallBack
from src.utils import denormalize_imagenet, get_data_loaders


def _split_views(pixels: torch.Tensor, encoder_views: list[int], target_view: int):
    """Split a merged multiview pixel tensor into encoder input and target.

    pixels: (B, T, V, C, H, W)
    returns: (B, T, len(encoder_views), C, H, W) and (B, T, C, H, W)
    """
    return pixels[:, :, encoder_views], pixels[:, :, target_view]


def decoder_forward(self, batch, stage, cfg):
    """Encode the known views with the frozen encoder, decode the target view."""

    encoder_views = list(cfg.decoder.encoder_views)
    target_view = int(cfg.decoder.target_view)

    pixels = batch["pixels"]
    B, T = pixels.shape[:2]
    img_shape = pixels.shape[-3:]

    enc_pixels, target_pixels = _split_views(pixels, encoder_views, target_view)

    # Lightning flips the whole module to train() at every epoch, which would
    # re-enable ViT dropout and make the "frozen" latents stochastic. Grads are
    # already off (load_jepa_model calls requires_grad_(False)); this keeps the
    # forward deterministic too.
    self.model.encoder.eval()

    with torch.no_grad():
        # Only pixels: the action branch of encode() is unused here and its
        # embedding would be discarded anyway.
        emb = self.model.encode({"pixels": enc_pixels})["emb"]  # (B, T, D)

    recon_pixels = self.model.decoder(emb.reshape(B * T, emb.shape[-1]))
    target_pixels = target_pixels.reshape(B * T, *img_shape).float()

    loss = F.mse_loss(recon_pixels, target_pixels)

    output_dict = {"loss": loss, "decoder_loss": loss.detach()}

    with torch.no_grad():
        # PSNR in [0, 1] pixel space, so the number is comparable to the
        # image-reconstruction literature rather than to ImageNet-normalized MSE.
        pixel_mse = (
            (denormalize_imagenet(recon_pixels) - denormalize_imagenet(target_pixels))
            .pow(2)
            .mean()
        )
        output_dict["psnr"] = 10.0 * torch.log10(1.0 / pixel_mse.clamp_min(1e-10))

    self.log_dict(
        {
            f"{stage}/{k}": v
            for k, v in output_dict.items()
            if "loss" in k or k == "psnr"
        },
        on_step=True,
        sync_dist=True,
    )
    return output_dict


def run(cfg):
    # Populates cfg.wm.num_views / action_dim / observation_dim from the dataset.
    train_loader, val_loader = get_data_loaders(cfg)

    if not cfg.get("pretrained_run_name"):
        raise ValueError(
            "Please specify +pretrained_run_name=<run_name> for decoder training"
        )

    encoder_views = list(cfg.decoder.encoder_views)
    target_view = int(cfg.decoder.target_view)
    total_views = int(cfg.wm.num_views)

    bad = [v for v in [*encoder_views, target_view] if not 0 <= v < total_views]
    if bad:
        raise ValueError(
            f"View indices {bad} are out of range for a dataset with "
            f"{total_views} views ({cfg.data.dataset.name}). Check "
            f"decoder.encoder_views / decoder.target_view."
        )

    held_out = target_view not in encoder_views
    print(
        f"Decoder target view: {target_view} "
        f"({'held out — novel-view synthesis' if held_out else 'seen by the encoder'}); "
        f"encoder views: {encoder_views} of {total_views}"
    )

    original_run_name = cfg.run_name

    # Spoof run_name to load the correct checkpoint. The dataset may carry more
    # cameras than the checkpoint was trained on, so the encoder has to be
    # rebuilt at its original view count — its per-view embeddings and the
    # projector input dim both scale with num_views, and load_state_dict is
    # strict.
    with open_dict(cfg):
        cfg.run_name = cfg.pretrained_run_name
        cfg.wm.num_views = len(encoder_views)

    print(f"Loading pretrained JEPA from run: {cfg.pretrained_run_name}")
    world_model = load_jepa_model(cfg)

    with open_dict(cfg):
        cfg.run_name = original_run_name

    hidden_dim = world_model.encoder.vit.config.hidden_size
    embed_dim = cfg.wm.get("embed_dim", hidden_dim)

    print(f"Initializing decoder with embed_dim={embed_dim}, hidden_dim={hidden_dim}")
    decoder = LeWMDecoder(
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        img_size=cfg.img_size,
        patch_size=cfg.patch_size,
        num_layers=cfg.decoder.num_layers,
        num_heads=cfg.decoder.num_heads,
    )

    world_model.decoder = decoder
    world_model.to(cfg.device)

    # Only optimize the decoder
    optimizers = {
        "decoder_opt": {
            "modules": "model.decoder",
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        },
    }

    data_module = spt.data.DataModule(train=train_loader, val=val_loader)

    # SIGReg is unused here (no encoder gradients) but spt.Module expects it.
    spt_module = spt.Module(
        model=world_model,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(decoder_forward, cfg=cfg),
        optim=optimizers,
        config=cfg,
    )

    run_dir = Path(swm.data.utils.get_cache_dir(), "checkpoints", f"{cfg.run_name}")

    logger = None
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        OmegaConf.save(cfg, f)

    model_save_callback = ModelSaveCheckpointCallBack(
        dirpath=run_dir,
        filename="lewm_decoder",
        epoch_interval=1,
    )

    callbacks: list[Callback] = [model_save_callback]  # type: ignore

    if cfg.wandb.enabled:
        callbacks.append(
            ReconstructionVisualizationCallback(
                encoder_views=encoder_views,
                target_view=target_view,
                num_samples=4,
            )  # type: ignore
        )

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=callbacks,
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    manager = spt.Manager(
        trainer=trainer,
        module=spt_module,
        data=data_module,
        ckpt_path=run_dir / "lewm_decoder_weights.ckpt",
    )

    manager()
    return


class ReconstructionVisualizationCallback(Callback):
    """Log a [encoder view | ground truth | reconstruction] grid each epoch."""

    def __init__(self, encoder_views: list[int], target_view: int, num_samples: int = 4):
        super().__init__()
        self.encoder_views = encoder_views
        self.target_view = target_view
        self.num_samples = num_samples
        self.fixed_batch = None

    def on_fit_start(self, trainer, pl_module):
        val_loader = trainer.datamodule.val_dataloader()
        batch = next(iter(val_loader))
        self.fixed_batch = {"pixels": batch["pixels"][: self.num_samples].clone()}

    def on_train_epoch_end(self, trainer, pl_module):
        if (
            self.fixed_batch is None
            or pl_module.model.decoder is None
            or not isinstance(trainer.logger, WandbLogger)
        ):
            return

        device = pl_module.device
        pl_module.eval()

        with torch.no_grad():
            pixels = self.fixed_batch["pixels"].to(device)
            enc_pixels, target_pixels = _split_views(
                pixels, self.encoder_views, self.target_view
            )

            emb = pl_module.model.encode({"pixels": enc_pixels})["emb"]

            # First frame of each clip only.
            recon_pixels = pl_module.model.decoder(emb[:, 0, :])

            # A reference encoder view, so the grid shows what the model was
            # actually given alongside what it had to imagine.
            ref_view = denormalize_imagenet(enc_pixels[:, 0, 0])
            gt_view = denormalize_imagenet(target_pixels[:, 0])
            recon_view = denormalize_imagenet(recon_pixels)

            comparison = torch.stack([ref_view, gt_view, recon_view], dim=1).view(
                -1, *gt_view.shape[1:]
            )

            grid = vutils.make_grid(
                comparison, nrow=3, normalize=True, value_range=(0, 1)
            )

            trainer.logger.experiment.log(
                {
                    "reconstructions": wandb.Image(
                        grid,
                        caption=(
                            f"Epoch {trainer.current_epoch} "
                            f"(encoder view {self.encoder_views[0]} | "
                            f"GT view {self.target_view} | recon view {self.target_view})"
                        ),
                    )
                }
            )

        pl_module.train()

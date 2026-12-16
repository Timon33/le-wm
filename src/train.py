from functools import partial
from pathlib import Path

import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import Callback
from omegaconf import OmegaConf

from jepa import JEPA
from module import ARPredictor, Embedder, MLP, LeWMDecoder, Encoder

from src.module import SIGReg
from src.utils import get_data_loaders
from src.latent_probe import LatentProbeCallback


# Optional hook invoked after each checkpoint save, e.g. to sync checkpoints to
# external storage. ``None`` by default, where the callback is a no-op beyond the
# normal disk write.
checkpoint_commit_hook = None


class ModelSaveCheckpointCallBack(Callback):
    """Callback to pickle model object after each epoch."""

    def __init__(
        self, dirpath, filename="model_object", epoch_interval: int = 1, commit_fn=None
    ):
        super().__init__()
        self.dirpath = Path(dirpath)
        self.filename = filename
        self.epoch_interval = epoch_interval
        self.commit_fn = commit_fn

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)

        output_path = (
            self.dirpath
            / f"{self.filename}_epoch_{trainer.current_epoch + 1}_object.ckpt"
        )

        if trainer.is_global_zero:
            if (trainer.current_epoch + 1) % self.epoch_interval == 0:
                self._dump_model(pl_module.model, output_path)

            # save final epoch
            if (trainer.current_epoch + 1) == trainer.max_epochs:
                self._dump_model(pl_module.model, output_path)

            # Persist external checkpoint storage (if a hook is set) so a
            # preempted/resumed run sees this epoch's checkpoints.
            if self.commit_fn is not None:
                try:
                    self.commit_fn()
                except Exception as e:
                    print(f"Error committing checkpoint storage: {e}")

    def _dump_model(self, model, path):
        try:
            torch.save(model, path)
        except Exception as e:
            print(f"Error saving model object: {e}")


def lejepa_forward(self, batch, stage, cfg):
    """encode observations, predict next states, compute losses."""

    ctx_len = cfg.wm.history_size
    n_preds = cfg.wm.num_preds
    lambd = cfg.loss.sigreg.weight

    # Replace NaN values with 0 (occurs at sequence boundaries)
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    output = self.model.encode(batch)

    emb = output["emb"]  # (B, T, D)
    act_emb = output["act_emb"]

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, :ctx_len]

    tgt_emb = emb[:, n_preds:]  # label
    pred_emb = self.model.predict(ctx_emb, ctx_act)  # pred

    # LeWM loss
    output["pred_loss"] = (pred_emb - tgt_emb).pow(2).mean()
    sigreg_loss, sigreg_stats = self.sigreg(emb.transpose(0, 1), return_stats=True)
    output["sigreg_loss"] = sigreg_loss
    output["loss"] = output["pred_loss"] + lambd * output["sigreg_loss"]

    # ===== Per-step training dynamics metrics =====
    metrics: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        emb_flat = emb.reshape(-1, emb.size(-1))  # (B*T, D)

        # --- Group 1: Latent collapse detection ---
        latent_norms = emb.norm(dim=-1)  # (B, T)
        latent_per_dim_std = emb_flat.std(dim=0)  # (D,)
        metrics[f"{stage}_latent_collapse/latent_norm_mean"] = latent_norms.mean()
        metrics[f"{stage}_latent_collapse/latent_norm_std"] = latent_norms.std()
        metrics[f"{stage}_latent_collapse/latent_std_mean"] = latent_per_dim_std.mean()
        metrics[f"{stage}_latent_collapse/latent_std_min"] = latent_per_dim_std.min()

        pred_flat = pred_emb.reshape(-1, pred_emb.size(-1))
        tgt_flat = tgt_emb.reshape(-1, tgt_emb.size(-1))
        metrics[f"{stage}_latent_collapse/pred_tgt_cosine"] = F.cosine_similarity(
            pred_flat, tgt_flat, dim=-1
        ).mean()

        # --- Group 2: Predictor conditioning health ---
        metrics[f"{stage}_conditioning/act_emb_norm"] = act_emb.norm(dim=-1).mean()

        # AdaLN gate/scale norms (re-compute modulation outside compiled graph)
        transformer = self.model.predictor.transformer
        c_proj = (
            transformer.cond_proj(ctx_act)
            if not isinstance(transformer.cond_proj, torch.nn.Identity)
            else ctx_act
        )
        gate_abs: list[torch.Tensor] = []
        scale_abs: list[torch.Tensor] = []
        for block in transformer.layers:
            if hasattr(block, "adaLN_modulation"):
                mod = block.adaLN_modulation(c_proj)
                _, scale_msa, gate_msa, _, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)
                gate_abs.extend([gate_msa.abs().mean(), gate_mlp.abs().mean()])
                scale_abs.extend([scale_msa.abs().mean(), scale_mlp.abs().mean()])
        if gate_abs:
            metrics[f"{stage}_conditioning/adaln_gate_norm"] = torch.stack(gate_abs).mean()
            metrics[f"{stage}_conditioning/adaln_scale_norm"] = torch.stack(scale_abs).mean()

        # Action sensitivity: prediction change when actions are shuffled
        B = ctx_act.size(0)
        if B > 1:
            perm = torch.randperm(B, device=ctx_act.device)
            shuffled_pred = self.model.predict(ctx_emb, ctx_act[perm])
            metrics[f"{stage}_conditioning/action_sensitivity"] = (
                (pred_emb.detach() - shuffled_pred).pow(2).mean()
            )

        # --- Group 3: SIGReg diagnostics ---
        metrics[f"{stage}_sigreg_diagnostic/sigreg_cf_error_max"] = sigreg_stats["cf_error_max"]
        metrics[f"{stage}_sigreg_diagnostic/sigreg_cf_error_mean"] = sigreg_stats["cf_error_mean"]
        metrics[f"{stage}_sigreg_diagnostic/sigreg_sin_error"] = sigreg_stats["sin_error"]
        metrics[f"{stage}_sigreg_diagnostic/loss_ratio_pred_sigreg"] = output["pred_loss"].detach() / (
            output["sigreg_loss"].detach() + 1e-8
        )

    self.log_dict(
        {k: v.detach() if torch.is_tensor(v) else v for k, v in metrics.items()},
        on_step=True,
        sync_dist=True,
    )

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    return output


def initialize_world_model(cfg):

    # encoder = spt.backbone.utils.vit_hf(
    #     cfg.encoder_scale,
    #     patch_size=cfg.patch_size,
    #     image_size=cfg.img_size,
    #     pretrained=False,
    #     use_mask_token=False,
    # )

    encoder = Encoder(cfg)

    hidden_dim = encoder.vit.config.hidden_size
    embed_dim = cfg.wm.get("embed_dim", hidden_dim)
    effective_act_dim = cfg.data.dataset.frameskip * cfg.wm.action_dim

    predictor = ARPredictor(
        num_frames=cfg.wm.history_size,
        input_dim=embed_dim,
        hidden_dim=hidden_dim,
        output_dim=hidden_dim,
        **cfg.predictor,
    )

    action_encoder = Embedder(input_dim=effective_act_dim, emb_dim=embed_dim)

    predictor_proj = MLP(
        input_dim=hidden_dim,
        output_dim=embed_dim,
        hidden_dim=2048,
        norm_fn=torch.nn.LayerNorm,
    )

    world_model = JEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        pred_proj=predictor_proj,
    )

    return world_model


def run(cfg):

    train, val = get_data_loaders(cfg)
    world_model = initialize_world_model(cfg)
    world_model = torch.compile(world_model)

    optimizers = {
        "model_opt": {
            "modules": "model",
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = spt.Module(
        model=world_model,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(lejepa_forward, cfg=cfg),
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
        filename="lewm",
        epoch_interval=1,
        commit_fn=checkpoint_commit_hook,
    )

    callbacks: list[Callback] = [model_save_callback]  # type: ignore
    if cfg.eval.get("probe"):
        run_probe_callback = LatentProbeCallback(cfg)
        callbacks.append(run_probe_callback)  # type: ignore

    run_eval_callback = None

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=callbacks,
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        ckpt_path=run_dir / "lewm_weights.ckpt",
    )

    manager()
    return

import io
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import wandb
from lightning import Callback
from PIL import Image
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

OBS_SLICES = {
    "proprio/joint_pos": [0, 6],
    "proprio/joint_vel": [6, 12],
    "proprio/effector_pos": [12, 15],
    "proprio/effector_yaw_cos": [15, 16],
    "proprio/effector_yaw_sin": [16, 17],
    "proprio/effector_yaw": [15, 17],
    "proprio/gripper_opening": [17, 18],
    "proprio/gripper_contact": [18, 19],
    "proprio/gripper": [17, 19],
    "privileged/block_0_pos": [19, 22],
    "privileged/block_0_quat": [22, 26],
    "privileged/block_0_yaw_cos": [26, 27],
    "privileged/block_0_yaw_sin": [27, 28],
    "privileged/block_0_yaw": [26, 28],
}


class LinearProbe:
    """Closed-form linear probe wrapping a fitted sklearn LinearRegression.

    Stores the fitted estimator and exposes a ``predict`` method that accepts
    a torch tensor (on any device) and returns predictions on the same device.
    """

    def __init__(self, model: LinearRegression):
        self.model = model

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        device, dtype = x.device, x.dtype
        preds = self.model.predict(x.detach().cpu().numpy().astype(np.float64))
        return torch.from_numpy(preds).to(device=device, dtype=dtype)


def _compute_metrics(preds: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    """Compute MSE, R^2 (uniform-average over outputs), and per-dimension
    Pearson correlation averaged across output dimensions.

    preds, targets: (N, D) float64 arrays.
    """
    preds = np.asarray(preds, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if preds.shape != targets.shape:
        raise ValueError(f"preds shape {preds.shape} != targets shape {targets.shape}")

    mse = float(np.mean((preds - targets) ** 2))
    # r2_score handles multioutput; uniform_average matches per-dim-then-average
    r2 = float(r2_score(targets, preds, multioutput="uniform_average"))

    # Per-dimension Pearson correlation, averaged. Constant columns -> 0.
    if preds.ndim == 1:
        preds = preds.reshape(-1, 1)
        targets = targets.reshape(-1, 1)
    num_dims = preds.shape[1]
    corrs: list[float] = []
    for j in range(num_dims):
        p_j = preds[:, j]
        t_j = targets[:, j]
        p_std = p_j.std()
        t_std = t_j.std()
        if p_std < 1e-12 or t_std < 1e-12:
            corrs.append(0.0)
            continue
        c = np.corrcoef(p_j, t_j)[0, 1]
        corrs.append(0.0 if not np.isfinite(c) else float(c))
    pearson = float(np.mean(corrs)) if corrs else 0.0

    return {"mse": mse, "r2": r2, "pearson": pearson}


class LatentProbeCallback(Callback):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.probe_cfg = cfg.eval.probe
        self._dataset_cache = None
        self._probe_val_loader = None

        # Historical trackers for plotting
        self._target_mses_history: dict[str, list[list[float]]] = {}
        self._relative_mses_history: list[list[float]] = []
        self._epochs_history: list[int] = []

    def _collect_data(
        self, pl_module, dataloader, max_samples
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        device = pl_module.device
        world_model = pl_module.model
        world_model.eval()

        latents = []
        targets = []
        actions = []

        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= max_samples // self.cfg.loader.batch_size:
                    break

                batch = {
                    k: v.to(device) if torch.is_tensor(v) else v
                    for k, v in batch.items()
                }
                if "action" in batch:
                    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

                output = world_model.encode(batch)

                latents.append(output["emb"].cpu())
                targets.append(batch[self.probe_cfg.target_key].cpu())
                actions.append(batch["action"].cpu())

        if len(latents) == 0:
            world_model.train()
            print(
                "[LatentProbe] Dataloader yielded 0 batches; skipping probe "
                "collection for this loader."
            )
            return None, None, None

        latents = torch.cat(latents, dim=0).to(device)
        targets = torch.cat(targets, dim=0).to(device)
        actions = torch.cat(actions, dim=0).to(device)

        world_model.train()
        return latents, targets, actions

    def _fit_probe(
        self, latents: torch.Tensor, targets: torch.Tensor
    ) -> tuple[LinearProbe, dict[str, float]]:
        """Fit a closed-form OLS linear probe and return train metrics."""
        X = latents.detach().cpu().numpy().astype(np.float64)
        y = targets.detach().cpu().numpy().astype(np.float64)

        model = LinearRegression()
        model.fit(X, y)

        preds = model.predict(X)
        metrics = _compute_metrics(preds, y)
        return LinearProbe(model), metrics

    def on_train_epoch_end(self, trainer, pl_module):
        from src.utils import get_probe_val_loader

        # 1. Collect Training Data
        train_loader = trainer.datamodule.train_dataloader()  # type: ignore
        train_latents, train_full_targets, _ = self._collect_data(
            pl_module, train_loader, self.probe_cfg.get("max_train_samples")
        )

        # 2. Collect Validation Data (for standard probe evaluation)
        val_loader = trainer.datamodule.val_dataloader()  # type: ignore
        val_latents, val_full_targets, _ = self._collect_data(
            pl_module, val_loader, self.probe_cfg.get("max_val_samples")
        )

        # Skip the probe entirely if train or val data is empty (e.g. tiny splits)
        if train_latents is None or val_latents is None:
            print(
                "[LatentProbe] Skipping probe this epoch: train or val dataloader "
                "yielded 0 batches."
            )
            return
        assert train_full_targets is not None and val_full_targets is not None

        # 3. Collect Long-Horizon Data (for imagination probe evaluation)
        if self._probe_val_loader is None:
            frameskip = self.cfg.data.dataset.frameskip
            num_steps = (
                self.cfg.wm.history_size + self.cfg.eval.goal_offset_steps // frameskip
            )
            print(
                f"[LatentProbe] Creating long-horizon val loader (num_steps={num_steps})"
            )
            train_ds = trainer.datamodule.train.dataset  # type: ignore
            base_dataset = getattr(train_ds, "dataset", train_ds)
            self._probe_val_loader = get_probe_val_loader(
                self.cfg, num_steps, base_dataset=base_dataset
            )

        (
            val_latents_long,
            val_full_targets_long,
            val_actions_long,
        ) = self._collect_data(
            pl_module,
            self._probe_val_loader,
            self.probe_cfg.get("max_val_batches", 10) * self.cfg.loader.batch_size,
        )

        trained_probes: dict[str, LinearProbe] = {}

        for target_name, target_key in self.probe_cfg.targets.items():
            if target_key not in OBS_SLICES:
                raise ValueError(
                    f"Unknown target key '{target_key}' for probe '{target_name}'. "
                    f"Available keys: {list(OBS_SLICES.keys())}"
                )

            start_idx, end_idx = OBS_SLICES[target_key]

            # Fit on training split
            targets_train = train_full_targets.reshape(-1, train_full_targets.size(-1))[
                :, start_idx:end_idx
            ]
            latents_train_flat = train_latents.reshape(-1, train_latents.size(-1))
            probe, train_metrics = self._fit_probe(latents_train_flat, targets_train)
            trained_probes[target_name] = probe

            for metric_name, metric_val in train_metrics.items():
                pl_module.log(
                    f"probe_train/{target_name}_{metric_name}",
                    metric_val,
                    on_epoch=True,
                    sync_dist=True,
                )

            # Evaluate on validation split
            with torch.no_grad():
                targets_val_flat = val_full_targets.reshape(
                    -1, val_full_targets.size(-1)
                )[:, start_idx:end_idx]
                val_latents_flat = val_latents.reshape(-1, val_latents.size(-1))
                pred_val_flat = probe.predict(val_latents_flat)
                val_metrics = _compute_metrics(
                    pred_val_flat.cpu().numpy(), targets_val_flat.cpu().numpy()
                )

            for metric_name, metric_val in val_metrics.items():
                pl_module.log(
                    f"probe_val/{target_name}_{metric_name}",
                    metric_val,
                    on_epoch=True,
                    sync_dist=True,
                )

            print(
                f"Epoch {trainer.current_epoch + 1}: Latent Probe {target_name} | "
                f"Train MSE={train_metrics['mse']:.6f} R2={train_metrics['r2']:.4f} "
                f"r={train_metrics['pearson']:.4f} | "
                f"Val MSE={val_metrics['mse']:.6f} R2={val_metrics['r2']:.4f} "
                f"r={val_metrics['pearson']:.4f}"
            )

        if (
            val_latents_long is not None
            and val_full_targets_long is not None
            and val_actions_long is not None
        ):
            self._evaluate_imagination(
                trainer,
                trained_probes,
                val_latents_long,
                val_full_targets_long,
                val_actions_long,
                pl_module,
            )
        else:
            print(
                "[LatentProbe] Skipping imagination rollout: long-horizon val "
                "loader yielded 0 batches."
            )

    def _evaluate_imagination(
        self,
        trainer,
        trained_probes: dict[str, LinearProbe],
        val_latents: torch.Tensor,
        val_full_targets: torch.Tensor,
        val_actions: torch.Tensor,
        pl_module,
    ):
        cfg = self.cfg
        history_size = cfg.wm.history_size
        frameskip = cfg.data.dataset.frameskip
        horizon = cfg.eval.goal_offset_steps // frameskip
        device = pl_module.device
        world_model = pl_module.model

        world_model.eval()
        with torch.no_grad():
            predicted_latents = val_latents[:, history_size - 1 : history_size]
            emb = val_latents[:, :history_size]
            act = val_actions[:, :history_size]

            for t in range(horizon):
                act_emb = world_model.action_encoder(act)
                emb_trunc = emb[:, -history_size:]
                act_trunc = act_emb[:, -history_size:]

                pred_emb = world_model.predict(emb_trunc, act_trunc)[:, -1:]

                emb = torch.cat([emb, pred_emb], dim=1)
                predicted_latents = torch.cat([predicted_latents, pred_emb], dim=1)

                if history_size + t < val_actions.size(1):
                    next_act = val_actions[:, history_size + t : history_size + t + 1]
                else:
                    next_act = torch.zeros_like(act[:, -1:])
                act = torch.cat([act, next_act], dim=1)

            # Evaluate probes
            wandb_logger = pl_module.logger.experiment
            relative_mses: list[float] = []
            target_mses_dict: dict[str, list[float]] = {
                name: [] for name in trained_probes
            }

            eval_horizon = min(horizon + 1, val_full_targets.size(1) - history_size + 1)

            for t in range(eval_horizon):
                latents_t = predicted_latents[:, t]
                true_latents_t = val_latents[:, history_size - 1 + t]
                rel_latent_loss_t = F.mse_loss(latents_t, true_latents_t).item()
                relative_mses.append(rel_latent_loss_t)

                pl_module.log(
                    f"latent_rollout/relative_latent_mse_step_{t}",
                    rel_latent_loss_t,
                    sync_dist=True,
                )

                for target_name, probe in trained_probes.items():
                    target_key = self.probe_cfg.targets[target_name]
                    start_idx, end_idx = OBS_SLICES[target_key]

                    target_t = val_full_targets[
                        :, history_size - 1 + t, start_idx:end_idx
                    ]
                    pred_t = probe.predict(latents_t)

                    loss_t = F.mse_loss(pred_t, target_t).item()
                    target_mses_dict[target_name].append(loss_t)

                    pl_module.log(
                        f"probe_rollout/{target_name}_mse_step_{t}",
                        loss_t,
                        sync_dist=True,
                    )

                    # Pearson r is scale-free, so it stays comparable across
                    # variants (and across targets) where MSE does not.
                    rollout_metrics = _compute_metrics(
                        pred_t.cpu().numpy(), target_t.cpu().numpy()
                    )
                    pl_module.log(
                        f"probe_rollout/{target_name}_pearson_step_{t}",
                        rollout_metrics["pearson"],
                        sync_dist=True,
                    )

            # Log curves to WandB as Matplotlib Images
            if hasattr(wandb_logger, "log"):
                self._epochs_history.append(trainer.current_epoch + 1)
                self._relative_mses_history.append(relative_mses)
                for target_name, mses in target_mses_dict.items():
                    if target_name not in self._target_mses_history:
                        self._target_mses_history[target_name] = []
                    self._target_mses_history[target_name].append(mses)

                num_curves = len(self._relative_mses_history)
                cmap = plt.get_cmap("viridis")
                colors = cmap(np.linspace(0.2, 1, num_curves))

                def log_plot_image(ys_history, title, metric_key):
                    plt.style.use("seaborn-v0_8-whitegrid")
                    fig, ax = plt.subplots(figsize=(8, 6), facecolor="white")
                    for i, ys in enumerate(ys_history):
                        ep = self._epochs_history[i]
                        label = f"Epoch {ep}" if i in [0, num_curves - 1] else None
                        ax.plot(ys, color=colors[i], label=label, linewidth=2)

                    ax.set_title(title, fontsize=14, pad=15)
                    ax.set_xlabel("Rollout Step", fontsize=12)
                    ax.set_ylabel("MSE", fontsize=12)
                    if num_curves > 1:
                        ax.legend(frameon=True, facecolor="white")

                    buf = io.BytesIO()
                    fig.savefig(
                        buf, format="png", bbox_inches="tight", facecolor="white"
                    )
                    buf.seek(0)
                    img = Image.open(buf)
                    wandb_logger.log({metric_key: wandb.Image(img)})
                    plt.close(fig)

                log_plot_image(
                    self._relative_mses_history,
                    "Relative Latent Rollout Error",
                    "latent_rollout_plot/relative_latent_mse_plot",
                )

                for target_name, history_ys in self._target_mses_history.items():
                    log_plot_image(
                        history_ys,
                        f"{target_name} Rollout Error",
                        f"probe_rollout_plot/{target_name}_plot",
                    )

        world_model.train()

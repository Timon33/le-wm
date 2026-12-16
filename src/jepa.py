"""JEPA Implementation"""

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


def detach_clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v


class JEPA(nn.Module):
    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        projector=None,
        pred_proj=None,
        decoder=None,
    ):
        super().__init__()

        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector or nn.Identity() # Unused
        self.pred_proj = pred_proj or nn.Identity()
        self.decoder = decoder

    def encode(self, info):
        """Encode observations and actions into embeddings.
        info: dict with pixels and action keys
        """

        pixels = info["pixels"].float()
        shape = pixels.shape
        pixels = pixels.view(-1, *shape[-4:])  # flatten for encoding (..., V, C, H, W)

        emb = self.encoder(pixels, interpolate_pos_encoding=True)
        info["emb"] = emb.view(*shape[:-4], -1) # (..., emb_dim)

        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])

        return info

    def predict(self, emb, act_emb):
        """Predict next state embedding
        emb: (B, T, D)
        act_emb: (B, T, A_emb)
        """
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))
        preds = rearrange(preds, "(b t) d -> b t d", b=emb.size(0))
        return preds

    ####################
    ## Inference only ##
    ####################

    def rollout(self, info, action_sequence, history_size: int = 3):
        """Rollout the model given an initial info dict and action sequence.
        pixels: (B, S, T, V, C, H, W)
        action_sequence: (B, S, T, action_dim)
         - S is the number of action plan samples
         - T is the time horizon
        """

        assert "pixels" in info, "pixels not in info_dict"
        H = info["pixels"].size(2)
        B, S, T = action_sequence.shape[:3]
        act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        info["action"] = act_0
        n_steps = T - H

        # copy and encode initial info dict
        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init = self.encode(_init)
        emb = info["emb"] = _init["emb"].unsqueeze(1).expand(B, S, -1, -1)
        _init = {k: detach_clone(v) for k, v in _init.items()}

        # flatten batch and sample dimensions for rollout
        emb = rearrange(emb, "b s ... -> (b s) ...").clone()
        # print(f"DEBUG rollout start emb mean: {emb.mean().item():.4f}")
        act = rearrange(act_0, "b s ... -> (b s) ...")
        act_future = rearrange(act_future, "b s ... -> (b s) ...")

        # rollout predictor autoregressively for n_steps
        HS = history_size
        for t in range(n_steps):
            act_emb = self.action_encoder(act)
            emb_trunc = emb[:, -HS:]  # (BS, HS, D)
            act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
            pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
            emb = torch.cat([emb, pred_emb], dim=1)  # (BS, T+1, D)

            next_act = act_future[:, t : t + 1, :]  # (BS, 1, action_dim)
            act = torch.cat([act, next_act], dim=1)  # (BS, T+1, action_dim)

        # predict the last state
        act_emb = self.action_encoder(act)  # (BS, T, A_emb)
        emb_trunc = emb[:, -HS:]  # (BS, HS, D)
        act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
        pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
        emb = torch.cat([emb, pred_emb], dim=1)

        # print(f"DEBUG rollout end emb mean: {emb.mean().item():.4f}")

        # unflatten batch and sample dimensions
        pred_rollout = rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)
        info["predicted_emb"] = pred_rollout

        return info

    def criterion(self, info_dict: dict):
        """Compute the cost between predicted embeddings and goal embeddings."""
        pred_emb = info_dict["predicted_emb"]  # (B, S, T-1, dim)
        goal_emb = info_dict["goal_emb"]  # (B, S, T, dim)

        goal_emb = goal_emb[..., -1:, :].expand_as(pred_emb)

        # return last-step cost per action candidate
        cost = F.mse_loss(
            pred_emb[..., -1:, :],
            goal_emb[..., -1:, :].detach(),
            reduction="none",
        ).sum(dim=tuple(range(2, pred_emb.ndim)))  # (B, S)

        return cost

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        """Compute the cost of action candidates given an info dict with goal and initial state.
        info_dict:
            pixels: (B, S, T_h, V, C, H, W)
            action: (B, S, T_h, A)
            goal:   (B, S, 1,   V, C, H, W)
        action_candidates: (B, S, T_p, A)
        """

        assert "goal" in info_dict, "goal not in info_dict"
        device = next(self.parameters()).device

        B, S, Tp, A = action_candidates.shape

        # 1. Prepare goal embedding
        goal_pixels = info_dict["goal"].to(device)

        goal_info = self.encode({"pixels": goal_pixels})
        info_dict["goal_emb"] = goal_info["emb"]

        # Move inputs to device and expand
        pixels = info_dict["pixels"].to(device)
        history_action = info_dict["action"].to(device)

        # 3. Prepend history actions to candidates
        # Rollout expects (B, S, Th + Tp, A)
        full_actions = torch.cat([history_action, action_candidates.to(device)], dim=2)

        # 4. Prepare rollout info
        goal_emb = info_dict["goal_emb"]

        rollout_info = {
            "pixels": pixels,
            "goal_emb": goal_emb,
        }

        # 5. Rollout and compute cost
        rollout_info = self.rollout(rollout_info, full_actions)
        cost = self.criterion(rollout_info)

        return cost

    @torch.inference_mode()
    def get_predicted_latents(self, info_dict: dict, actions: torch.Tensor):
        """Compute predicted latents for a single best action plan.

        Args:
            info_dict: Same format as get_cost():
                pixels: (B, T_h, V, C, H, W)
                action: (B, T_h, A)
                goal: (B, 1, C, H, W)
            actions: (B, T_p, A) — best action plan (no sample dimension).

        Returns:
            predicted_latents: (B, T_p, D) — future-only latent predictions.
        """
        assert "goal" in info_dict, "goal not in info_dict"
        device = next(self.parameters()).device

        B = actions.shape[0]
        T_h = info_dict["pixels"].shape[1]

        goal_pixels = info_dict["goal"].to(device)

        goal_info = self.encode({"pixels": goal_pixels})
        info_dict["goal_emb"] = goal_info["emb"]

        pixels = info_dict["pixels"].to(device)
        history_action = info_dict["action"].to(device)

        full_actions = torch.cat([history_action, actions.to(device)], dim=1)
        full_actions = full_actions.unsqueeze(1)

        pixels = pixels.unsqueeze(1)

        goal_emb = info_dict["goal_emb"]
        if goal_emb.ndim == 3:
            goal_emb = goal_emb.unsqueeze(1)

        rollout_info = {
            "pixels": pixels,
            "goal_emb": goal_emb,
        }

        rollout_info = self.rollout(rollout_info, full_actions)

        pred_emb = rollout_info["predicted_emb"][:, 0, T_h:, :]
        return pred_emb

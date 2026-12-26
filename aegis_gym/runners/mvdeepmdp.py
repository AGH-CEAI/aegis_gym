"""Multimodal Variational DeepMDP (Bartyzel, RA-L 2024) on the frozen-encoder feature maps, for the RL actor.

``FusionReadoutModel``: every feature-map group (one per camera) is a modality (its learned readout, then a dense
layer), the 1D groups (e.g. the TCP pose) one more; the modalities are fused by ``enc_mem_dec``'s
``MultimodalFusion`` (``concat``, ``poe`` or ``gpoe``) and the rsl_rl MLP acts on the fused latent (the joint mean).
It also holds the latent world model (``enc_mem_dec``'s ``MultimodalDynamics``: per expert and for the joint latent a
Gaussian transition and a reward decoder).

``WorldModelPPO``: PPO plus, after each PPO update, ``num_updates`` steps of the world model's loss
``kl_weight * J_DYN + reward_weight * J_REW (+ expert_kl_weight * KL(experts || N(0, I)))`` on consecutive steps of the
rollout (an own Adam over the readouts, encoders, fusion and dynamics). With ``detach_policy`` in the actor the PPO
loss does not reach the encoders: they are trained by the world model only (the paper's stopped policy gradient).
Deviation from the paper: on-policy PPO instead of SAC (the Reacher experiments are PPO; the algorithm is a separate
factor).
"""

from typing import Any

import torch as th
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from tensordict import TensorDict
from torch import nn

from aegis_gym.runners.readout_model import _build_readouts

PROPRIO = "proprio"


class _ImageModality(nn.Module):
    """A camera's feature map -> its readout -> a dense layer (LayerNorm, SiLU) of ``output_dim`` features."""

    def __init__(self, readout: nn.Module, readout_dim: int, output_dim: int):
        super().__init__()
        self.output_dim = output_dim
        self.readout = readout
        self.head = nn.Sequential(
            nn.Linear(readout_dim, output_dim), nn.LayerNorm(output_dim), nn.SiLU()
        )

    def forward(self, fmap: th.Tensor) -> th.Tensor:
        return self.head(self.readout(fmap.float()))


class FusionReadoutModel(MLPModel):
    """The actor of ``WorldModelPPO``. ``fusion_cfg``: ``fusion`` ("concat" | "poe" | "gpoe"), ``latent_dim``,
    ``feature_dim`` (per modality), ``state_hidden_dims`` (the 1D groups' encoder), ``gate_hidden_dim``,
    ``detach_policy`` (the MLP gets the fused latent detached). ``world_model_cfg``: ``hidden_dims``, ``kl_balance``,
    ``free_nats`` of ``MultimodalDynamics``; None: no world model (e.g. the fusion-only ablation)."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        readout_cfg: dict,
        fusion_cfg: dict | None = None,
        world_model_cfg: dict | None = None,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
    ) -> None:
        from enc_mem_dec.multimodal import (
            MultimodalDynamics,
            MultimodalFusion,
            StateModalityEncoder,
        )

        cfg = {
            "fusion": "gpoe",
            "latent_dim": 128,
            "feature_dim": 128,
            "state_hidden_dims": [256, 256],
            "gate_hidden_dim": 256,
            "detach_policy": False,
            **(fusion_cfg or {}),
        }
        self._image_groups, readouts, _ = _build_readouts(
            obs, obs_groups, obs_set, readout_cfg
        )
        groups_1d = [g for g in obs_groups[obs_set] if obs[g].ndim != 4]
        num_modalities = len(self._image_groups) + int(bool(groups_1d))
        fused_dim = (
            cfg["feature_dim"] * num_modalities
            if cfg["fusion"] == "concat"
            else cfg["latent_dim"]
        )
        object.__setattr__(self, "_fused_dim", fused_dim)
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims,
            activation,
            obs_normalization,
            distribution_cfg,
        )
        self.detach_policy = bool(cfg["detach_policy"])
        encoders: dict[str, nn.Module] = {}
        for g in self._image_groups:
            with th.no_grad():
                readout_dim = readouts[g](th.zeros(1, *obs[g].shape[1:])).shape[-1]
            encoders[g] = _ImageModality(readouts[g], readout_dim, cfg["feature_dim"])
        if self.obs_dim:
            encoders[PROPRIO] = StateModalityEncoder(
                self.obs_dim,
                output_dim=cfg["feature_dim"],
                hidden_dims=cfg["state_hidden_dims"],
            )
        self.fusion = MultimodalFusion(
            encoders,
            fusion=cfg["fusion"],
            latent_dim=cfg["latent_dim"],
            gate_hidden_dim=cfg["gate_hidden_dim"],
            sample=False,
        )
        assert self.fusion.output_dim == fused_dim
        self.dynamics = None
        if world_model_cfg is not None:
            if cfg["fusion"] == "concat":
                raise ValueError("The world model needs the poe or gpoe experts")
            wm = {
                "hidden_dims": [512, 512],
                "kl_balance": 0.8,
                "free_nats": 1.0,
                **world_model_cfg,
            }
            self.dynamics = MultimodalDynamics(
                list(encoders),
                cfg["latent_dim"],
                output_dim,
                hidden_dims=wm["hidden_dims"],
                kl_balance=wm["kl_balance"],
                free_nats=wm["free_nats"],
            )

    def _get_obs_dim(
        self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str
    ) -> tuple[list[str], int]:
        groups_1d = [g for g in obs_groups[obs_set] if obs[g].ndim != 4]
        return super()._get_obs_dim(obs, {obs_set: groups_1d}, obs_set)

    def _get_latent_dim(self) -> int:
        return self._fused_dim

    def fuse(self, obs: TensorDict) -> Any:
        """The ``enc_mem_dec`` ``FusionOutput`` of the observation (``obs`` of any batch shape ``(B,)``)."""
        inputs = {g: obs[g] for g in self._image_groups}
        if self.obs_dim:
            inputs[PROPRIO] = MLPModel.get_latent(self, obs)
        return self.fusion(inputs)

    def get_latent(
        self, obs: TensorDict, masks: th.Tensor | None = None, hidden_state=None
    ) -> th.Tensor:
        latent = self.fuse(obs).latent
        return latent.detach() if self.detach_policy else latent

    def update_normalization(self, obs: TensorDict) -> None:
        super().update_normalization(obs)
        for g in self._image_groups:
            readout = self.fusion.encoders.encoders[g].readout
            if hasattr(readout, "update_normalization"):
                with th.no_grad():
                    readout.update_normalization(obs[g].float())

    def world_model_parameters(self) -> list[nn.Parameter]:
        """The readouts, modality encoders, fusion and dynamics (not the action MLP)."""
        params = list(self.fusion.parameters())
        if self.dynamics is not None:
            params += list(self.dynamics.parameters())
        return params

    def world_model_losses(
        self,
        obs: TensorDict,
        next_obs: TensorDict,
        actions: th.Tensor,
        rewards: th.Tensor,
        valid: th.Tensor,
    ) -> dict[str, th.Tensor]:
        """J_DYN and J_REW on transitions ``(B,)`` (``valid``: not across an episode end), plus the experts' KL to
        N(0, I) at t."""
        now = self.fuse(obs)
        nxt = self.fuse(next_obs)
        losses = self.dynamics.losses(
            now.experts.sample(),
            now.joint.sample(),
            nxt.experts,
            nxt.joint,
            actions,
            rewards,
            valid=valid,
        )
        losses["expert_kl"] = now.expert_kl()
        if now.log_weights is not None:
            for i, name in enumerate(self.fusion.encoders.names):
                losses[f"weight_{name}"] = (
                    now.log_weights[..., i, :].exp().mean().detach()
                )
        return losses

    def as_jit(self) -> nn.Module:
        raise NotImplementedError("Export of FusionReadoutModel is not implemented")

    def as_onnx(self, verbose: bool) -> nn.Module:
        raise NotImplementedError("Export of FusionReadoutModel is not implemented")


class WorldModelPPO(PPO):
    """PPO with the MVDeepMDP world model of a ``FusionReadoutModel`` actor, trained after each PPO update by its own
    Adam. ``world_model``: ``kl_weight`` (beta of J_DYN), ``reward_weight`` (of J_REW), ``expert_kl_weight``,
    ``learning_rate``, ``num_updates`` (steps per PPO update), ``envs_per_batch`` (each step: all consecutive pairs of
    this many random envs' rollouts), ``max_grad_norm``. The rewards are the environment's (before the PPO's time-out
    bootstrap)."""

    def __init__(self, *args, world_model: dict | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.wm_cfg = {
            "kl_weight": 1.0,
            "reward_weight": 1.0,
            "expert_kl_weight": 0.0,
            "learning_rate": 3e-4,
            "num_updates": 8,
            "envs_per_batch": 32,
            "max_grad_norm": 1.0,
            **(world_model or {}),
        }
        actor = self._raw_actor
        if not isinstance(actor, FusionReadoutModel) or actor.dynamics is None:
            raise ValueError(
                "WorldModelPPO needs a FusionReadoutModel actor with world_model_cfg"
            )
        self.wm_optimizer = th.optim.Adam(
            actor.world_model_parameters(), lr=self.wm_cfg["learning_rate"]
        )
        steps, envs = self.storage.rewards.shape[:2]
        self.wm_rewards = th.zeros(steps, envs, device=self.device)

    def process_env_step(
        self,
        obs: TensorDict,
        rewards: th.Tensor,
        dones: th.Tensor,
        extras: dict[str, th.Tensor],
    ) -> None:
        self.wm_rewards[self.storage.step].copy_(rewards.view(-1))
        super().process_env_step(obs, rewards, dones, extras)

    def update(self) -> dict[str, float]:
        loss_dict = super().update()
        actor = self._raw_actor
        st = self.storage
        envs = self.wm_rewards.shape[1]
        sums: dict[str, float] = {}
        for _ in range(self.wm_cfg["num_updates"]):
            idx = th.randperm(envs, device=self.device)[: self.wm_cfg["envs_per_batch"]]
            obs = st.observations[:-1, idx].flatten(0, 1)
            next_obs = st.observations[1:, idx].flatten(0, 1)
            actions = st.actions[:-1, idx].flatten(0, 1)
            rewards = self.wm_rewards[:-1, idx].flatten(0, 1)
            valid = ~st.dones[:-1, idx].flatten(0, 1).squeeze(-1).bool()
            losses = actor.world_model_losses(obs, next_obs, actions, rewards, valid)
            loss = (
                self.wm_cfg["kl_weight"] * losses["dynamics_kl"]
                + self.wm_cfg["reward_weight"] * losses["reward_nll"]
                + self.wm_cfg["expert_kl_weight"] * losses["expert_kl"]
            )
            self.wm_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                actor.world_model_parameters(), self.wm_cfg["max_grad_norm"]
            )
            self.wm_optimizer.step()
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach())
        # the PPO optimizer also holds these parameters: drop the world model's gradients before its next step
        self.wm_optimizer.zero_grad(set_to_none=True)
        for k, v in sums.items():
            loss_dict[f"wm_{k}"] = v / self.wm_cfg["num_updates"]
        return loss_dict

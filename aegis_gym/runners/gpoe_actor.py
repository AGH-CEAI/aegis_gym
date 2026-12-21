from dataclasses import dataclass, field
from typing import Any

import torch as th
from rsl_rl.models import MLPModel
from rsl_rl.modules import HiddenState
from tensordict import TensorDict
from torch import nn

GPOE_ACTOR_CLASS = "aegis_gym.runners.gpoe_actor:GPoEMLPModel"


@dataclass(slots=True)
class GPoEActorCfg:
    """
    The privileged observation split into experts: `experts` maps a name to the `[start, end)` slice
    of the actor's (concatenated) observation. Each slice is encoded (`expert_hidden_dims`, then
    `feature_dim` features) into a diagonal Gaussian of `latent_dim`; the experts (and the N(0, I)
    prior with `prior_expert`) are fused by `fusion` ("gpoe" or "poe", the `enc_mem_dec` fusion of
    the BC students). The action head acts on the mean of the joint.
    """

    experts: dict[str, list[int]]
    latent_dim: int = 32
    feature_dim: int = 64
    expert_hidden_dims: list[int] = field(default_factory=lambda: [64])
    fusion: str = "gpoe"
    prior_expert: bool = True
    gate_hidden_dim: int = 64


def build_state_fusion(cfg: GPoEActorCfg, obs_dim: int) -> nn.Module:
    """The `enc_mem_dec` `MultimodalFusion` of the observation slices of `cfg` (deterministic latent)."""
    try:
        from enc_mem_dec.multimodal import MultimodalFusion, StateModalityEncoder
    except ImportError as e:
        raise ImportError(
            "The gPoE actor needs the enc_mem_dec package with `multimodal` "
            "(the worker image geonosis:5000/aegis_gym_emd)"
        ) from e
    if cfg.fusion not in ("gpoe", "poe"):
        raise ValueError(
            f"gPoE actor fusion must be 'gpoe' or 'poe', got {cfg.fusion!r}"
        )
    if not cfg.experts:
        raise ValueError("The gPoE actor needs at least one expert slice")
    encoders = {}
    for name, (start, end) in cfg.experts.items():
        if not 0 <= start < end <= obs_dim:
            raise ValueError(
                f"Expert {name!r} slice [{start}, {end}) is outside the actor observation "
                f"of {obs_dim} dims"
            )
        encoders[name] = StateModalityEncoder(
            end - start, output_dim=cfg.feature_dim, hidden_dims=cfg.expert_hidden_dims
        )
    return MultimodalFusion(
        encoders,
        fusion=cfg.fusion,
        latent_dim=cfg.latent_dim,
        prior_expert=cfg.prior_expert,
        gate_hidden_dim=cfg.gate_hidden_dim,
        sample=False,
    )


class GPoEMLPModel(MLPModel):
    """
    The rsl_rl actor with a (g)PoE latent bottleneck: observation slices -> experts -> joint
    Gaussian z -> the MLP action head on its mean. `latent_distribution()` gives the joint
    (mean, log variance), the target a BC student's own fusion can be distilled to.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        gpoe: dict | None = None,
    ) -> None:
        if not gpoe:
            raise ValueError(f"{type(self).__name__} needs the `gpoe` config")
        gpoe_cfg = GPoEActorCfg(**gpoe)
        # read by `_get_latent_dim()` during `MLPModel.__init__()`, before the submodules exist
        object.__setattr__(self, "gpoe_cfg", gpoe_cfg)
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            obs_normalization=obs_normalization,
            distribution_cfg=distribution_cfg,
        )
        self.fusion = build_state_fusion(gpoe_cfg, self.obs_dim)
        self.last_fusion: Any = None

    def _get_latent_dim(self) -> int:
        return self.gpoe_cfg.latent_dim

    def _expert_inputs(self, flat_obs: th.Tensor) -> dict[str, th.Tensor]:
        return {
            name: flat_obs[..., start:end]
            for name, (start, end) in self.gpoe_cfg.experts.items()
        }

    def fuse(self, obs: TensorDict) -> Any:
        """The fusion output (`enc_mem_dec` `FusionOutput`) of the normalized observation."""
        flat_obs = super().get_latent(obs)
        out = self.fusion(self._expert_inputs(flat_obs))
        self.last_fusion = out
        return out

    def get_latent(
        self,
        obs: TensorDict,
        masks: th.Tensor | None = None,
        hidden_state: HiddenState = None,
    ) -> th.Tensor:
        return self.fuse(obs).latent

    def latent_distribution(self, obs: TensorDict) -> tuple[th.Tensor, th.Tensor]:
        """The joint (mean, log variance) `[batch, latent_dim]` of the observation."""
        joint = self.fuse(obs).joint
        return joint.mean, joint.log_var

    def action_from_latent(self, latent: th.Tensor) -> th.Tensor:
        """The deterministic action of the head on a latent (e.g. a student's)."""
        out = self.mlp(latent)
        if self.distribution is not None:
            return self.distribution.deterministic_output(out)
        return out

    def as_jit(self) -> nn.Module:
        raise NotImplementedError("The gPoE actor has no TorchScript export yet")

    def as_onnx(self, verbose: bool) -> nn.Module:
        raise NotImplementedError("The gPoE actor has no ONNX export yet")

"""A learned readout over a feature-map observation group, then the rsl_rl MLP.

Ported from the VFFE experiments (``vffe.models.ReadoutModel``) so that the real-robot validation uses the same
architecture as the paper: a frozen encoder produces the feature map ``z_t`` (camera side), a learned readout (e.g.
``enc_mem_dec.readouts:AttentionPool``) pools it on the agent side, and the MLP acts on the pooled vector concatenated
with the 1D observation groups.
"""

import torch as th
from rsl_rl.models import MLPModel
from rsl_rl.utils import resolve_callable
from tensordict import TensorDict
from torch import nn


class ReadoutModel(MLPModel):
    """The feature-map group (``image_group``, ``(B, D, h, w)``) goes through the readout built from ``readout_cfg``
    (``class_name`` and keyword arguments; the readout also gets ``channels`` and ``grid_hw``). The other groups are
    concatenated (and normalized, if enabled) as in ``MLPModel``.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        readout_cfg: dict,
        image_group: str = "z",
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
    ) -> None:
        if image_group not in obs_groups[obs_set]:
            raise ValueError(
                f"'{image_group}' is not in the observation set '{obs_set}': {obs_groups[obs_set]}"
            )
        fmap_shape = obs[image_group].shape[1:]
        if len(fmap_shape) != 3:
            raise ValueError(
                f"'{image_group}' must be a feature map (B, D, h, w), got {tuple(obs[image_group].shape)}"
            )
        cfg = dict(readout_cfg)
        readout = resolve_callable(cfg.pop("class_name"))(
            channels=fmap_shape[0], grid_hw=tuple(fmap_shape[1:]), **cfg
        )
        with th.no_grad():
            self._readout_dim = readout(th.zeros(1, *fmap_shape)).shape[-1]
        self._image_group = image_group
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
        self.readout = readout

    def _get_obs_dim(
        self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str
    ) -> tuple[list[str], int]:
        groups_1d = [g for g in obs_groups[obs_set] if g != self._image_group]
        return super()._get_obs_dim(obs, {obs_set: groups_1d}, obs_set)

    def _get_latent_dim(self) -> int:
        return self._readout_dim + self.obs_dim

    def get_latent(
        self, obs: TensorDict, masks: th.Tensor | None = None, hidden_state=None
    ) -> th.Tensor:
        features = [self.readout(obs[self._image_group])]
        if self.obs_dim:
            features.append(super().get_latent(obs, masks, hidden_state))
        return th.cat(features, dim=-1)

    def as_jit(self) -> nn.Module:
        raise NotImplementedError("Export of ReadoutModel is not implemented")

    def as_onnx(self, verbose: bool) -> nn.Module:
        raise NotImplementedError("Export of ReadoutModel is not implemented")

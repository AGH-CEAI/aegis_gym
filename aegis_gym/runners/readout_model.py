"""Learned readouts over feature-map observation groups (one per camera), then the rsl_rl MLP.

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
    """Every feature-map group (``(B, D, h, w)``, e.g. one per camera) goes through its own readout built from
    ``readout_cfg`` (``class_name`` and keyword arguments; the readout also gets ``channels`` and ``grid_hw``). The
    readouts are concatenated in the order of ``obs_groups`` with the other (1D) groups, which are concatenated (and
    normalized, if enabled) as in ``MLPModel``. Maps may be stored in FP16 (the camera's precision): they are cast to
    FP32 before the readout.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        readout_cfg: dict,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
    ) -> None:
        self._image_groups = [g for g in obs_groups[obs_set] if obs[g].ndim == 4]
        if not self._image_groups:
            raise ValueError(
                f"no feature-map group (B, D, h, w) in the observation set '{obs_set}': {obs_groups[obs_set]}"
            )
        readouts = {}
        for group in self._image_groups:
            cfg = dict(readout_cfg)
            fmap_shape = obs[group].shape[1:]
            readouts[group] = resolve_callable(cfg.pop("class_name"))(
                channels=fmap_shape[0], grid_hw=tuple(fmap_shape[1:]), **cfg
            )
        with th.no_grad():
            self._readout_dim = sum(
                readouts[g](th.zeros(1, *obs[g].shape[1:])).shape[-1]
                for g in self._image_groups
            )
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
        self.readouts = nn.ModuleDict(readouts)

    def _get_obs_dim(
        self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str
    ) -> tuple[list[str], int]:
        groups_1d = [g for g in obs_groups[obs_set] if obs[g].ndim != 4]
        return super()._get_obs_dim(obs, {obs_set: groups_1d}, obs_set)

    def _get_latent_dim(self) -> int:
        return self._readout_dim + self.obs_dim

    def get_latent(
        self, obs: TensorDict, masks: th.Tensor | None = None, hidden_state=None
    ) -> th.Tensor:
        features = [self.readouts[g](obs[g].float()) for g in self._image_groups]
        if self.obs_dim:
            features.append(super().get_latent(obs, masks, hidden_state))
        return th.cat(features, dim=-1)

    def as_jit(self) -> nn.Module:
        raise NotImplementedError("Export of ReadoutModel is not implemented")

    def as_onnx(self, verbose: bool) -> nn.Module:
        raise NotImplementedError("Export of ReadoutModel is not implemented")

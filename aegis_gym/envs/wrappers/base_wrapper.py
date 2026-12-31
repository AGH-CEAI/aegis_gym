from collections.abc import Collection, Sequence
from typing import Any

import torch as th
from tensordict import TensorDict

from aegis_gym.config.types import CamerasSetup

from ..base_env import BaseEnv, Modality, ResetReturn, StepReturn


def innermost_env(env: BaseEnv) -> BaseEnv:
    """The env under all the wrappers (`unwrapped` removes a single one)."""
    while isinstance(env, BaseEnvWrapper):
        env = env.unwrapped
    return env


class BaseEnvWrapper(BaseEnv):
    """
    An abstract class to implement environment wrappers
    """

    def __init__(self, env: BaseEnv):
        self._env = env

    def __getattr__(self, name: str) -> Any:
        if name == "_env":
            raise AttributeError(name)
        return getattr(self._env, name)

    @property
    def unwrapped(self) -> "BaseEnv":
        return self._env

    def get_policy_dt(self) -> float:
        return self._env.get_policy_dt()

    def get_cfg_as_dict(self) -> dict:
        return self._env.get_cfg_as_dict()

    def get_default_env_specific_dict(self) -> dict:  # type: ignore[override]
        return self._env.get_default_env_specific_dict()

    def get_cameras_setup(self) -> CamerasSetup:
        return self._env.get_cameras_setup()

    def get_modality_observation(self, modality: Modality) -> th.Tensor:
        return self._env.get_modality_observation(modality)

    def get_modality_observations(
        self, modalities: Collection[Modality] | None = None
    ) -> TensorDict:
        return self._env.get_modality_observations(modalities=modalities)

    @property
    def available_state_obs(self) -> frozenset[str]:
        return self._env.available_state_obs

    def get_state_obs(self, names: Sequence[str]) -> th.Tensor:
        return self._env.get_state_obs(names)

    @property
    def supports_seeded_reset(self) -> bool:
        return self._env.supports_seeded_reset

    def apply_domain_randomization(self, envs_idx: th.Tensor) -> None:
        self._env.apply_domain_randomization(envs_idx)

    def get_observations(self) -> TensorDict:
        return self._env.get_observations()

    def _build_agent_observations(self, obs: TensorDict) -> th.Tensor:
        return self._env._build_agent_observations(obs)

    def _format_rslrl_observations(self, agent_obs: th.Tensor) -> TensorDict:
        # delegate: environments may add observation groups (e.g. a privileged "critic" group)
        return self._env._format_rslrl_observations(agent_obs)

    def reset(self) -> ResetReturn:
        return self._env.reset()

    def _reset(self) -> ResetReturn:
        return self._env._reset()

    def step(self, actions: th.Tensor) -> StepReturn:
        return self._env.step(actions)

    def _step(self, actions: th.Tensor) -> StepReturn:
        return self._env._step(actions)

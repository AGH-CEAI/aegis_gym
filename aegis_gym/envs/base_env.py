from abc import abstractmethod
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager
from typing import NamedTuple

import torch as th
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from aegis_gym.config.types import (
    CameraName,
    CamerasSetup,
    DomainRandomizationCfg,
    EnvCfg,
    ExpConfig,
    Modality,
)

from .scene.base_scene import BaseScene


class ResetReturn(NamedTuple):
    """This return tuple is compatible with the rsl_rl's `OnPolicyRunner`"""

    observations: TensorDict
    extras: dict


class StepReturn(NamedTuple):
    """This return tuple is compatible with the rsl_rl's `OnPolicyRunner`"""

    observations: TensorDict
    rewards: th.Tensor
    dones: th.Tensor
    extras: dict


class BaseEnv(VecEnv):
    """
    Base class for implementing an environment compatible with rsl_rl's VecEnv.
    See https://github.com/leggedrobotics/rsl_rl/blob/main/rsl_rl/env/vec_env.py
    You need to define the `DEFAULT_MODALITIES`, `DEFAULT_EPISODE_LENGTH_S` and `_observation_fns` manually.
    """

    DEFAULT_MODALITIES: frozenset[Modality]
    DEFAULT_EPISODE_LENGTH_S: float
    PREVIEW_CAMERA_POSE: tuple[
        tuple[float, float, float], tuple[float, float, float]
    ] = (
        (0.95, 0.0, 1.25),
        (0.47, 0.0, 0.0),
    )
    _observation_fns: dict[Modality, Callable[[], th.Tensor]]

    def __init__(self, scene: BaseScene, cfg: ExpConfig):
        super().__init__()
        self._scene: BaseScene = scene
        self._cfg_env: EnvCfg = cfg.env_cfg
        self._cfg_dr: DomainRandomizationCfg = cfg.dr_cfg
        self.num_envs = cfg.env_cfg.num_envs
        self.device = cfg.get_device()
        self._obs_cache: TensorDict = TensorDict({}, batch_size=[self.num_envs])
        self._nominal_domain = False
        self._state_obs_fns = self._build_state_obs_fns()

    def __del__(self):
        if self._scene:
            self._scene.shutdown()

    def _obs_cache_get(self, modalities: frozenset[Modality]) -> TensorDict:
        return self._obs_cache.select(*(m.value for m in modalities))

    def _obs_cache_set(self, modality: Modality, value: th.Tensor) -> None:
        self._obs_cache.set(modality.value, value)

    def _obs_cache_keys(self) -> frozenset[Modality]:
        return frozenset(Modality(k) for k in self._obs_cache.keys())  # noqa: SIM118

    def _obs_cache_clear(self) -> None:
        self._obs_cache = TensorDict({}, batch_size=[self.num_envs])

    @property
    def unwrapped(self) -> "BaseEnv":
        """Get the underlying environment."""
        return self

    @property
    def step_dt(self) -> float:
        """Required by rsl_rl logger."""
        return self.get_policy_dt()

    @property
    def cfg(self) -> dict:
        """Required by rsl_rl logger."""
        return self.get_cfg_as_dict()

    @property
    def available_modalities(self) -> frozenset[Modality]:
        """Returns set of available observation modalities"""
        return frozenset(self._observation_fns)

    def get_policy_dt(self) -> float:
        """Returns the time period for policy inference."""
        if self._scene is None:
            raise RuntimeError("Missing scene definition to call get_policy_dt().")
        return self._scene.get_policy_dt()

    def get_cfg_as_dict(self) -> dict:
        """Return the environment config as dict."""
        return self._cfg_env.as_dict()

    @classmethod
    @abstractmethod
    def get_default_env_specific_dict(cls) -> dict:
        """
        Default `env_specific_dict` values of the environment. The entries are
        supposed to be overridden by `env_cfg.env_specific_dict` in `_extract_config()`.
        """
        ...

    def get_num_envs(self) -> int:
        """Return the number of parallel environments."""
        return self.num_envs

    def get_cameras_setup(self) -> CamerasSetup:
        """The environment cameras setup"""
        return self._cfg_env.cameras_setup

    def get_modality_observation(self, modality: Modality) -> th.Tensor:
        """
        Returns a selected observation `modality` at the current state.
        """
        if modality not in self.available_modalities:
            raise ValueError(f"Unsupported modality: {modality}")
        if modality not in self._obs_cache:
            self._obs_cache_set(modality, self._observation_fns[modality]())
        return self._obs_cache_get(frozenset({modality}))[modality]

    def get_modality_observations(
        self, modalities: Collection[Modality] | None = None
    ) -> TensorDict:
        """
        Returns observations at the current state. Not implicitly compatible with rsl_rl.
        Different `modalities` can be obtained in the result `TensorDict`.
        """
        modalities = self._resolve_modalities(modalities)
        for m in modalities - self._obs_cache_keys():
            self._obs_cache_set(m, self._observation_fns[m]())
        return self._obs_cache_get(modalities)

    def _build_state_obs_fns(self) -> dict[str, Callable[[], th.Tensor]]:
        """
        The named non-image state terms of `get_state_obs()`, e.g. the BC student's inputs.
        Environments extend them with their task-specific terms.
        """
        return {
            "tcp_pose": lambda: self.get_modality_observation(Modality.TCP_POSE),
            # privileged in sim (the true object state): a sanity check, not deployable
            "teacher_obs": lambda: self.get_observations()["policy"],
        }

    @property
    def available_state_obs(self) -> frozenset[str]:
        """Names of the state terms `get_state_obs()` provides."""
        return frozenset(self._state_obs_fns)

    def get_state_obs(self, names: Sequence[str]) -> th.Tensor:
        """[num_envs, D] the `names` state terms concatenated, D = 0 for no names."""
        unknown = set(names) - self.available_state_obs
        if unknown:
            raise ValueError(
                f"Unknown state_obs {sorted(unknown)} of `{type(self).__name__}`; "
                f"use {sorted(self.available_state_obs)}"
            )
        terms = [self._state_obs_fns[n]().float() for n in names]
        if not terms:
            return th.zeros(self.num_envs, 0, device=self.device)
        return th.cat(terms, dim=-1)

    def _resolve_modalities(
        self, modalities: Collection[Modality] | None
    ) -> frozenset[Modality]:
        if modalities is None:
            return self.DEFAULT_MODALITIES
        modalities = frozenset(modalities)
        unknown = modalities - self.available_modalities
        if unknown:
            raise ValueError(f"Unsupported modalities: {unknown}")
        return modalities

    def get_observations(self) -> TensorDict:
        """
        Adapter: produces (policy_obs, extras) in the shape rsl_rl's `OnPolicyRunner` expects.

        Returns observations at the current state. Derived from rsl_rl's `VecEnv`.
        """

        obs = self.get_modality_observations()
        agent_obs = self._build_agent_observations(obs)
        return self._format_rslrl_observations(agent_obs)

    def _format_rslrl_observations(self, agent_obs: th.Tensor) -> TensorDict:
        """
        Formats the `th.Tensor` observation into rsl_rl's TensorDict format.
        """
        return TensorDict(
            {"policy": agent_obs}, batch_size=self.num_envs, device=self.device
        )

    @abstractmethod
    def _build_agent_observations(self, obs: TensorDict) -> th.Tensor:
        """
        Maps default modalities from `get_modality_observations()` into an agent observation.
        The result `TensorDict` must match the observation groups from the rsl_rl's configuration file.
        """
        ...

    def reset(self) -> ResetReturn:
        """Resets the environment. Derived from VecEnv. Needs the `_reset()` implementation."""
        self._obs_cache_clear()
        self._scene.invalidate_images()
        return self._reset()

    @abstractmethod
    def _reset(self) -> ResetReturn:
        """Resets the environment."""
        ...

    def reset_seeded(self, envs_idx: th.Tensor, seeds: Sequence[int]) -> TensorDict:
        """
        Resets the `envs_idx` environments into the reproducible initial states defined by `seeds`
        (one per environment, without the domain randomization). Returns the observations.
        Needs the `_reset_idx_seeded()` implementation.
        """
        if len(envs_idx) != len(seeds):
            raise ValueError(f"Got {len(seeds)} seeds for {len(envs_idx)} envs.")
        self._obs_cache_clear()
        self._reset_idx_seeded(envs_idx=envs_idx, seeds=seeds)
        self._scene.invalidate_images()
        return self.get_observations()

    @property
    def supports_seeded_reset(self) -> bool:
        """Whether the env implements `reset_seeded()`."""
        return type(self)._reset_idx_seeded is not BaseEnv._reset_idx_seeded

    def _reset_idx_seeded(self, envs_idx: th.Tensor, seeds: Sequence[int]) -> None:
        raise NotImplementedError(
            f"The `{type(self).__name__}` environment doesn't support the seeded reset."
        )

    @contextmanager
    def nominal_domain(self) -> Iterator[None]:
        """
        Within the context the domain randomization is suspended and the scene runs with its
        nominal (calibrated) parameters, e.g. for reproducible evaluation episodes. The domain
        randomization applies to all the envs at once, so even an unrelated env reset would
        change the dynamics of the others.
        """
        self._nominal_domain = True
        self._scene.set_nominal_domain()
        try:
            yield
        finally:
            self._nominal_domain = False

    def _is_domain_randomized(self) -> bool:
        """Whether the resets should apply the domain randomization."""
        return self._cfg_dr.enabled and not self._nominal_domain

    def is_domain_randomization_enabled(self) -> bool:
        """Whether the domain randomization is configured (`dr.enabled`)."""
        return self._cfg_dr.enabled

    def apply_domain_randomization(self, envs_idx: th.Tensor) -> None:
        """Draws all the scene's domain randomizations for the `envs_idx` now."""
        for rand_type in self._scene.get_available_randomizations():
            self._scene.randomize_domain(rand_type=rand_type, env_idx=envs_idx)

    def get_camera_view(
        self, camera: CameraName
    ) -> tuple[th.Tensor, float, tuple[int, int]]:
        """The sim camera's pose, fov and resolution (`GenesisScene.get_camera_view()`)."""
        get_view = getattr(self._scene, "get_camera_view", None)
        if get_view is None:
            raise NotImplementedError("The camera view needs the simulated scene.")
        return get_view(camera)

    def get_robot_link_positions(self, links: Sequence[str]) -> th.Tensor:
        """[N, L, 3] the world positions of the robot's `links` (the sim only)."""
        get_link = getattr(self.manipulator, "get_robot_link", None)
        if get_link is None:
            raise NotImplementedError("The robot links need the simulated manipulator.")
        return th.stack([get_link(name).get_pos() for name in links], dim=1)

    def is_preview_available(self) -> bool:
        """Whether the policy preview can be rendered (`render_preview()`)."""
        return self._scene.is_preview_available()

    def has_camera_observations(self) -> bool:
        """Whether the visual observations (cameras) are available."""
        return self._scene.has_observation_cameras()

    def render_preview(self) -> th.Tensor:
        """Returns [num_preview_envs, H, W, 3] uint8 RGB images of the first environments."""
        return self._scene.render_preview()

    def step(self, actions: th.Tensor) -> StepReturn:
        """Perform a step in environment. Derived from VecEnv. Needs the `_step()` implementation."""
        self._obs_cache_clear()
        # The episode metrics are of the resets of this step only. The rsl_rl logger takes them on
        # every step they are in the extras, so the ones of an earlier reset would be counted again.
        self.extras.pop("episode", None)
        return self._step(actions=actions)

    @abstractmethod
    def _step(self, actions: th.Tensor) -> StepReturn:
        """Perform a step in environment. Derived from VecEnv."""
        ...

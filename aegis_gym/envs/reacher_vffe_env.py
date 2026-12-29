"""Reacher from the cameras through a frozen visual encoder (VFFE sim-to-real validation).

The actor sees the TCP pose and ``z_t = readout(encoder(o_t))`` of every camera in ``cameras`` (default: the scene
camera and both tool cameras, as in ``ReacherEnv``; the tool cameras still see the box when the TCP is above it); the
target pose comes from the images only. The critic keeps the privileged state of ``ReacherEnv`` (asymmetric actor-critic; the critic is not
needed on the real robot). The same camera model runs in simulation and on the real station (``aegis_ros`` streams
the RGB frame through the gRPC bridge), so the policy is deployed unchanged. The encoder is frozen and runs under
``inference_mode``; ``env_specific_dict["camera_encoder"]`` configures it:

* ``cameras``: subset of ``scene``, ``front`` (needs ``env.front_camera``), ``tool_left``, ``tool_right``. One encoder (frozen, shared) for all of them.
* ``backbone``: torchvision ResNet name (``resnet18``) truncated after ``last_layer`` (``layer2``), ImageNet weights.
* ``readout``: ``spatial_softmax`` (keypoints, ``2C``), ``mean_pool`` (``C``), ``flatten`` (whole map as a vector),
  or ``attention_pool``: the camera side sends the feature map ``(C, h, w)`` as the observation group ``z_<camera>``
  (FP16 with ``precision: fp16``, as the camera sends it) and the actor pools every map with its own learned
  attention pool (``aegis_gym.runners.readout_model:ReadoutModel``, preset
  ``reacher_vffe_attn``). The attention pool is learned with the policy, so it runs on the agent side, not on the
  camera; in the VFFE experiments it kept the zero-shot robustness that spatial softmax lost.
* ``pca_stats`` / ``pca_dim``: optional fixed channel projection ``C -> d`` before the readout (the camera-side
  compression of the VFFE paper, a 1x1 convolution that also compiles into the OAK-D blob).
* ``precision``: ``fp16`` as on the OAK-D NPU (RVC2), or ``fp32``.
* ``delay_steps``: camera latency ``[min, max]`` in control steps (``CameraDelay``): every env draws its delay at each
  reset and the actor gets the camera features of that many steps ago, while the TCP pose and the critic's state stay
  current, as on the robot. ``[0, 3]`` randomizes the latency in training (the OAK-D delivers its features ~105 ms =
  2.6 steps late), ``[k, k]`` evaluates a trained policy at a fixed delay; ``[0, 0]`` (default) and the real robot:
  off. ``eval.py`` takes the training's value with its env config: override it with
  ``--env-dict '{"camera_encoder": {"delay_steps": [0, 0]}}'``.
"""

import math
from collections.abc import Iterator
from contextlib import contextmanager

import torch as th
from tensordict import TensorDict

from aegis_gym.config.types import Control, ExpConfig, Modality
from aegis_gym.envs.objects import BaseBox, ObjectProperties, ObjectType
from aegis_gym.envs.utils.image_aug import PerCameraImageAugmenter

from .base_env import StepReturn
from .camera_delay import CameraDelay
from .reacher_env import ReacherEnv
from .registry import register_env
from .scene import BaseScene

CAMERA_MODALITIES = {
    "scene": Modality.CAMERA_SCENE_RGB,
    "front": Modality.CAMERA_FRONT_RGB,
    "tool_left": Modality.CAMERA_TOOL_LEFT_RGB,
    "tool_right": Modality.CAMERA_TOOL_RIGHT_RGB,
}

DEFAULT_CAMERA_ENCODER = {
    "cameras": ["scene", "tool_left", "tool_right"],
    "backbone": "resnet18",
    "weights": "IMAGENET1K_V1",
    "last_layer": "layer2",
    "native_hw": [224, 224],
    "readout": "spatial_softmax",
    "pca_stats": None,
    "pca_dim": None,
    "precision": "fp16",
    "canonicalize_tcp_quat": True,
    "scene_distractors": False,
    # also emit the un-augmented feature maps as groups ``zc_<camera>`` (for the consistency loss, see
    # ``clean_consistency_pairs``); the policy still acts on the augmented ``z_<camera>``
    "clean_maps": False,
    # camera latency in control steps [min, max]: every env draws its delay at each reset and the policy gets the
    # camera features of that many steps ago (see ``CameraDelay``); [0, 3] randomizes it in training, [k, k] is a fixed
    # delay (the latency test of a trained policy). Off on the real robot, whose cameras are late by themselves.
    "delay_steps": [0, 0],
}


def clean_consistency_pairs(env, obs=None, actions=None):
    """rsl_rl ``symmetry_cfg.data_augmentation_func`` for an image-augmentation consistency loss (as DrAC, Raileanu
    et al. 2021): with ``use_mirror_loss`` the actor's action means on the augmented maps ``z_<camera>`` (the second
    slice) are pulled towards its detached means on the clean maps ``zc_<camera>`` (the first slice). Needs
    ``camera_encoder.clean_maps``; keep ``use_data_augmentation`` off."""
    obs_out = None
    if obs is not None:
        clean = obs.clone()
        for key in list(obs.keys()):
            if key.startswith("zc_"):
                clean["z_" + key[3:]] = obs[key]
        obs_out = th.cat([clean, obs], dim=0)
    actions_out = None if actions is None else th.cat([actions, actions], dim=0)
    return obs_out, actions_out


_DISTRACTOR_SPECS: tuple[
    tuple[tuple[float, float, float], tuple[float, float, float], float], ...
] = (
    ((0.21, 0.29, 0.0012), (0.96, 0.96, 0.95), 0.00),  # White A4 paper sheet
    ((0.24, 0.18, 0.0016), (0.16, 0.17, 0.19), 0.00),  # Dark ESD/rubber mat
    ((0.32, 0.04, 0.025), (0.62, 0.65, 0.68), 0.18),  # 80/20 aluminum profile bar
    ((0.20, 0.022, 0.015), (0.07, 0.07, 0.08), 0.13),  # Matte black cable/adapter bar
    ((0.045, 0.055, 0.035), (0.20, 0.52, 0.78), 0.085),  # UR-blue block
    ((0.04, 0.04, 0.03), (0.88, 0.75, 0.12), 0.085),  # Yellow sensor block
    ((0.05, 0.035, 0.025), (0.18, 0.62, 0.28), 0.085),  # Green PCB box
    ((0.035, 0.06, 0.03), (0.66, 0.42, 0.18), 0.085),  # Warm wood/amber block
)


def canonicalize_tcp_pose_quat(tcp_pose: th.Tensor) -> th.Tensor:
    """Maps antipodal quaternions ``q`` and ``-q`` to Genesis's downward hemisphere (``qx <= 0``)."""
    pos, quat = tcp_pose[:, :3], tcp_pose[:, 3:]
    sign = th.where(
        quat[:, 1:2].abs() >= 1e-3,
        th.where(quat[:, 1:2] > 0, -1.0, 1.0),
        th.where(quat[:, 0:1] < 0, -1.0, 1.0),
    )
    return th.cat([pos, quat * sign], dim=-1)


class ChannelProjection(th.nn.Module):
    """Fixed ``C -> d`` channel PCA as a 1x1 convolution (mean folded into the bias); ``stats`` from VFFE
    ``scripts/fit_feature_stats.py`` (keys ``pca_mean`` (C,), ``pca_components`` (C, C), rows sorted by variance)."""

    def __init__(self, stats_path: str, dim: int):
        super().__init__()
        data = th.load(stats_path, map_location="cpu", weights_only=True)
        weight = data["pca_components"][:dim].clone()
        self.register_buffer("weight", weight[:, :, None, None])
        self.register_buffer("bias", -(weight @ data["pca_mean"]))

    def forward(self, f: th.Tensor) -> th.Tensor:
        return th.nn.functional.conv2d(f.float(), self.weight, self.bias)


def build_camera_delay(
    cfg: dict, num_envs: int, device: th.device | str, is_real_robot: bool = False
) -> CameraDelay | None:
    """The camera latency of ``camera_encoder.delay_steps``, or ``None``: no delay configured, or the real robot."""
    min_steps, max_steps = (int(d) for d in cfg.get("delay_steps") or (0, 0))
    if is_real_robot or (min_steps, max_steps) == (0, 0):
        return None
    return CameraDelay(num_envs, min_steps, max_steps, device)


def build_camera_model(cfg: dict) -> th.nn.Module:
    """Frozen encoder -> [channel projection] -> readout, in eval mode (the camera side of the VFFE pipeline)."""
    from enc_mem_dec.frozen import TorchvisionResNet
    from enc_mem_dec.readouts import MeanPool, SpatialSoftmax

    cfg = {**DEFAULT_CAMERA_ENCODER, **(cfg or {})}
    encoder = TorchvisionResNet(
        name=cfg["backbone"],
        weights=cfg["weights"],
        last_layer=cfg["last_layer"],
        native_hw=tuple(cfg["native_hw"]),
        precision=cfg["precision"],
    )
    readouts = {
        "spatial_softmax": SpatialSoftmax,
        "mean_pool": MeanPool,
        "flatten": lambda: th.nn.Flatten(1),
        "attention_pool": None,  # learned on the agent side: the camera model ends at the feature map
    }
    if cfg["readout"] not in readouts:
        raise ValueError(
            f"unknown readout '{cfg['readout']}', expected one of {sorted(readouts)}"
        )
    layers = [encoder]
    if cfg["pca_stats"]:
        layers.append(ChannelProjection(cfg["pca_stats"], int(cfg["pca_dim"])))
    if readouts[cfg["readout"]] is not None:
        layers.append(readouts[cfg["readout"]]())
    return th.nn.Sequential(*layers).eval()


@register_env("reacher_vffe")
class ReacherVffeEnv(ReacherEnv):
    DEFAULT_MODALITIES = frozenset(
        {Modality.TCP_POSE, Modality.OBJECT_POSE}
        | {CAMERA_MODALITIES[c] for c in DEFAULT_CAMERA_ENCODER["cameras"]}
    )

    _map_dtype = (
        th.float32
    )  # dtype of the feature maps in the observations (and the rollout storage)
    _canonicalize_tcp_quat: bool = False
    _clean_maps: bool = False
    _image_augmenter: PerCameraImageAugmenter | None = None
    _enable_scene_distractors: bool = False
    _camera_delay: CameraDelay | None = None

    def __init__(self, scene: BaseScene, cfg: ExpConfig):
        cfg_encoder = {
            **DEFAULT_CAMERA_ENCODER,
            **(cfg.env_cfg.env_specific_dict.get("camera_encoder") or {}),
        }
        self._set_cameras(cfg_encoder["cameras"])
        if "front" in self._cameras and cfg.env_cfg.front_camera is None:
            raise ValueError("the `front` camera needs `env.front_camera`")
        self._canonicalize_tcp_quat = bool(
            cfg_encoder.get("canonicalize_tcp_quat", True)
        )
        self._clean_maps = bool(cfg_encoder.get("clean_maps", False))
        is_real_robot = cfg.args is not None and cfg.args.control_type == Control.ROS
        self._enable_scene_distractors = (
            bool(cfg_encoder.get("scene_distractors", False)) and not is_real_robot
        )
        self._distractors: list[tuple[BaseBox, tuple[float, float, float], float]] = []
        # the camera computes in FP16 and sends FP16 maps: storing them in FP16 is exact and halves the rollout memory
        if cfg_encoder["precision"] == "fp16":
            self._map_dtype = th.float16
        self._camera_model = build_camera_model(cfg_encoder).to(cfg.get_device())
        self._camera_delay = build_camera_delay(
            cfg_encoder,
            num_envs=cfg.env_cfg.num_envs,
            device=cfg.get_device(),
            is_real_robot=is_real_robot,
        )
        if cfg.dr_cfg.enabled and cfg.dr_cfg.image_aug.enabled and not is_real_robot:
            width, height = cfg.env_cfg.image_resolution
            self._image_augmenter = PerCameraImageAugmenter(
                cameras=self._cameras,
                num_envs=cfg.env_cfg.num_envs,
                image_hw=(height, width),
                cfg=cfg.dr_cfg.image_aug,
                device=cfg.get_device(),
            )
        super().__init__(scene=scene, cfg=cfg)

    def _setup_scene(self, cfg: ExpConfig) -> None:
        super()._setup_scene(cfg=cfg)
        if not self._enable_scene_distractors:
            return
        for i, (dims, color, clearance) in enumerate(_DISTRACTOR_SPECS):
            prop = ObjectProperties(
                dims=dims,
                pose=(-1.5, 0.2 * i, -1.0, 1.0, 0.0, 0.0, 0.0),
                collision=False,
                fixed=False,
                color=color,
            )
            box: BaseBox = self._scene.add_entity(
                entity=ObjectType.BOX, properties=prop
            )
            self._distractors.append((box, dims, clearance))

    def _hide_distractors(self, envs_idx: th.Tensor | None = None) -> None:
        if not self._distractors:
            return
        idx = (
            th.arange(self.num_envs, device=self.device)
            if envs_idx is None
            else envs_idx
        )
        m = len(idx)
        if m == 0:
            return
        for i, (box, _dims, _clearance) in enumerate(self._distractors):
            hidden = th.tensor(
                [-1.5, 0.2 * i, -1.0, 1.0, 0.0, 0.0, 0.0], device=self.device
            ).expand(m, 7)
            box.set_pose(pose=hidden.clone(), envs_idx=idx)

    def _randomize_distractors(self, envs_idx: th.Tensor) -> None:
        if not self._distractors or len(envs_idx) == 0:
            return
        m = len(envs_idx)
        table_top_z = self.table_size[2] - self.workbench_size[2]
        goal_xy = self.goal_pose[envs_idx, :2]
        for i, (box, dims, clearance) in enumerate(self._distractors):
            prob = 0.65 if clearance == 0.0 else 0.55
            active = th.rand(m, device=self.device) < prob
            xy = th.stack(
                [
                    0.20 + 0.50 * th.rand(m, device=self.device),
                    -0.34 + 0.68 * th.rand(m, device=self.device),
                ],
                dim=-1,
            )
            if clearance > 0.0:
                delta = xy - goal_xy
                dist = th.linalg.vector_norm(delta, dim=-1, keepdim=True)
                unit = th.where(
                    dist > 1e-4,
                    delta / dist.clamp(min=1e-4),
                    th.tensor([[1.0, 0.0]], device=self.device),
                )
                pushed = goal_xy + unit * (
                    clearance + 0.03 * th.rand((m, 1), device=self.device)
                )
                xy = th.where(dist < clearance, pushed, xy)
            z = th.full((m, 1), table_top_z + 0.5 * dims[2], device=self.device)
            yaw = (th.rand(m, device=self.device) * 2.0 - 1.0) * math.pi
            quat = th.stack(
                [
                    th.cos(0.5 * yaw),
                    th.zeros_like(yaw),
                    th.zeros_like(yaw),
                    th.sin(0.5 * yaw),
                ],
                dim=-1,
            )
            on_pose = th.cat([xy, z, quat], dim=-1)
            off_pose = th.tensor(
                [-1.5, 0.2 * i, -1.0, 1.0, 0.0, 0.0, 0.0], device=self.device
            ).expand(m, 7)
            pose = th.where(active.unsqueeze(-1), on_pose, off_pose)
            box.set_pose(pose=pose, envs_idx=envs_idx)

    def step(self, actions: th.Tensor) -> StepReturn:
        if self._camera_delay is not None:
            self._camera_delay.advance()
        return super().step(actions)

    def reset_idx(self, envs_idx: th.Tensor, obj_pose: th.Tensor | None = None) -> None:
        super().reset_idx(envs_idx=envs_idx, obj_pose=obj_pose)
        if self._camera_delay is not None:
            self._camera_delay.reset(envs_idx)
        if obj_pose is None:
            if self._is_domain_randomized():
                if self._image_augmenter is not None:
                    self._image_augmenter.resample(envs_idx)
                self._randomize_distractors(envs_idx)
            else:
                if self._image_augmenter is not None:
                    self._image_augmenter.clear(envs_idx)
                self._hide_distractors(envs_idx)

    @contextmanager
    def nominal_domain(self) -> Iterator[None]:
        if self._image_augmenter is not None:
            self._image_augmenter.clear_all()
        self._hide_distractors()
        with super().nominal_domain():
            yield

    def apply_domain_randomization(self, envs_idx: th.Tensor) -> None:
        super().apply_domain_randomization(envs_idx)
        if self._image_augmenter is not None:
            self._image_augmenter.resample(envs_idx)
        self._randomize_distractors(envs_idx)

    def _set_cameras(self, cameras: list[str]) -> None:
        unknown = set(cameras) - set(CAMERA_MODALITIES)
        if not cameras or unknown:
            raise ValueError(
                f"cameras must be a non-empty subset of {sorted(CAMERA_MODALITIES)}, got {cameras}"
            )
        self._cameras = list(cameras)
        # only the configured cameras are rendered
        self.DEFAULT_MODALITIES = frozenset(
            {Modality.TCP_POSE, Modality.OBJECT_POSE}
            | {CAMERA_MODALITIES[c] for c in self._cameras}
        )

    @classmethod
    def get_default_env_specific_dict(cls) -> dict:
        return {
            **super().get_default_env_specific_dict(),
            "camera_encoder": dict(DEFAULT_CAMERA_ENCODER),
        }

    @th.inference_mode()
    def encode(self, rgb: th.Tensor) -> th.Tensor:
        """``z_t`` of float RGB ``(N, 3, H, W)`` in ``[0, 1]`` (the format of ``get_camera_image``): a vector
        ``(N, d)`` (FP32), or the feature map ``(N, C, h, w)`` in the camera's precision with ``attention_pool``."""
        frames = (rgb.clamp(0.0, 1.0) * 255.0).round().to(th.uint8)
        z = self._camera_model(frames)
        return z.to(self._map_dtype) if z.ndim == 4 else z.float().flatten(1)

    def _build_agent_observations(self, obs: TensorDict) -> th.Tensor:
        critic_obs = super()._build_agent_observations(
            obs
        )  # privileged state; also sets extras["critic"]
        self.extras["observations"]["critic"] = critic_obs
        # one encoder pass over all cameras; clone() leaves inference mode for the policy update
        frames = th.cat([obs[CAMERA_MODALITIES[c]] for c in self._cameras])
        clean_frames = frames
        if self._image_augmenter is not None and self._image_augmenter.is_active:
            frames = self._image_augmenter(frames)
        z = self.encode(frames).clone()
        if self._camera_delay is not None:
            z = self._camera_delay.apply(z, key="z")
        zs = z.chunk(len(self._cameras))
        if self._clean_maps:
            if frames is not clean_frames:
                zc = self.encode(clean_frames).clone()
                if self._camera_delay is not None:
                    zc = self._camera_delay.apply(zc, key="zc")
                zcs = zc.chunk(len(self._cameras))
            else:
                zcs = zs
            for camera, zc in zip(self._cameras, zcs, strict=True):
                self.extras["observations"][f"zc_{camera}"] = zc
        tcp_pose = (
            canonicalize_tcp_pose_quat(obs[Modality.TCP_POSE])
            if self._canonicalize_tcp_quat
            else obs[Modality.TCP_POSE]
        )
        # attention_pool: every feature map is its own group z_<camera>, the actor pools them
        if zs[0].ndim == 4:
            for camera, z in zip(self._cameras, zs, strict=True):
                self.extras["observations"][f"z_{camera}"] = z
            return tcp_pose
        return th.cat([tcp_pose, *zs], dim=-1)

    def _format_rslrl_observations(self, agent_obs: th.Tensor) -> TensorDict:
        """rsl_rl groups: ``policy`` (TCP pose + z_t of the cameras) and ``critic`` (privileged state); use
        ``obs_groups: {actor: [policy], critic: [critic]}``. With the ``attention_pool`` readout ``policy`` is the TCP
        pose and every feature map is a group ``z_<camera>``:
        ``obs_groups: {actor: [policy, z_scene, z_tool_left, z_tool_right], critic: [critic]}``."""
        groups = {"policy": agent_obs, "critic": self.extras["observations"]["critic"]}
        for camera in self._cameras:
            for prefix in ("z_", "zc_"):
                if f"{prefix}{camera}" in self.extras["observations"]:
                    groups[f"{prefix}{camera}"] = self.extras["observations"][
                        f"{prefix}{camera}"
                    ]
        return TensorDict(groups, batch_size=self.num_envs, device=self.device)

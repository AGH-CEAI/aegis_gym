import math
from collections.abc import Sequence

import torch as th
from tensordict import TensorDict

from aegis_gym.aux.geom import (
    quat_to_rotvec_error,
    transform_by_quat,
    transform_quat_by_quat,
)
from aegis_gym.config.types import CameraName, ExpConfig
from aegis_gym.envs.base_env import BaseEnv, Modality, ResetReturn, StepReturn
from aegis_gym.envs.manipulator import BaseManipulator
from aegis_gym.envs.objects import BaseBox, ObjectProperties, ObjectType
from aegis_gym.envs.peg_in_hole.utils import rand_uniform

from .registry import register_env
from .scene import BaseScene


@register_env("reacher")
class ReacherEnv(BaseEnv):
    DEFAULT_MODALITIES = frozenset({Modality.TCP_POSE, Modality.OBJECT_POSE})
    DEFAULT_EPISODE_LENGTH_S = 5.0
    _TCP_TARGET_OFFSET = (0.0, 0.0, -0.08)

    def __init__(self, scene: BaseScene, cfg: ExpConfig):
        super().__init__(scene=scene, cfg=cfg)
        self._extract_config()
        self._observation_fns = {
            Modality.TCP_POSE: self._observe_tcp_pose,
            Modality.OBJECT_POSE: self._observe_object_pose,
            Modality.CAMERA_SCENE_RGB: self._observe_camera_scene,
            Modality.CAMERA_TOOL_LEFT_RGB: self._observe_camera_tool_left,
            Modality.CAMERA_TOOL_RIGHT_RGB: self._observe_camera_tool_right,
        }
        if cfg.env_cfg.front_camera is not None:
            self._observation_fns[Modality.CAMERA_FRONT_RGB] = (
                self._observe_camera_front
            )

        self._setup_scene(cfg=cfg)
        self._scene.build()
        self.manipulator: BaseManipulator = self._scene.get_manipulator()

        self._init_reward_functions()
        self._init_buffers()
        self.reset()

    def _observe_tcp_pose(self) -> th.Tensor:
        return self.manipulator.get_tcp_pose()

    def _observe_object_pose(self) -> th.Tensor:
        return self.object.get_pose()

    def _observe_camera_scene(self) -> th.Tensor:
        return self.manipulator.get_camera_image(camera=CameraName.CAMERA_SCENE)

    def _observe_camera_front(self) -> th.Tensor:
        return self.manipulator.get_camera_image(camera=CameraName.CAMERA_FRONT)

    def _observe_camera_tool_left(self) -> th.Tensor:
        return self.manipulator.get_camera_image(camera=CameraName.CAMERA_TOOL_LEFT)

    def _observe_camera_tool_right(self) -> th.Tensor:
        return self.manipulator.get_camera_image(camera=CameraName.CAMERA_TOOL_RIGHT)

    def _extract_config(self) -> None:
        # TODO(issue##117) redesign the whole camera preview system
        self.show_cameras_gui = self._cfg_env.visualize_camera
        self.show_cell = self._cfg_env.visualize_cell

        self.num_obs = self._cfg_env.num_obs
        self.num_privileged_obs = None
        self.num_actions = self._cfg_env.num_actions
        self.image_width = self._cfg_env.image_resolution[0]
        self.image_height = self._cfg_env.image_resolution[1]
        self.rgb_image_shape = (3, self.image_height, self.image_width)
        self.cameras_setup = self._cfg_env.cameras_setup
        self.table_size = self._cfg_env.table_size
        self.workbench_size = self._cfg_env.workbench_size

        self.ctrl_dt = self._cfg_env.ctrl_dt
        self.policy_dt = self._cfg_env.policy_dt
        self.sim_substeps = math.ceil(self._cfg_env.policy_dt / self._cfg_env.ctrl_dt)
        self.max_episode_length = math.ceil(
            self._cfg_env.episode_length_s / self.policy_dt
        )

        self.max_linear_speed = self._cfg_env.action_max_linear_speed
        self.max_angular_speed = self._cfg_env.action_max_angular_speed

        env_dict = self._cfg_env.env_specific_dict

        self.reward_scales = env_dict["reward_scales"]

        self.box_size = env_dict["box_size_default"]
        self.box_size_symmetrical = env_dict["box_size_symmetrical"]
        self.box_collision = env_dict["box_collision"]
        self.box_fixed = env_dict["box_fixed"]
        self.spawnbox_xlength = env_dict["box_spawnbox_xlength"]
        self.spawnbox_ylength = env_dict["box_spawnbox_ylength"]
        self.spawnbox_xoffset = env_dict["box_spawnbox_xoffset"]
        self.spawnbox_yoffset = env_dict["box_spawnbox_yoffset"]
        self.success_pos_thresh = env_dict["success_pos_thresh"]
        self.success_rot_thresh = math.radians(env_dict["success_rot_thresh_deg"])

    @classmethod
    def get_default_env_specific_dict(cls) -> dict:
        return {
            "reward_scales": {
                "keypoints": 1.0,
            },
            "box_size_default": [0.03, 0.08, 0.06],
            "box_size_symmetrical": [0.0283, 0.0283, 0.1005],
            "box_collision": False,
            "box_fixed": True,
            "box_spawnbox_xlength": 0.22,
            "box_spawnbox_ylength": 0.4,
            "box_spawnbox_xoffset": 0.36,
            "box_spawnbox_yoffset": -0.2,
            "success_pos_thresh": 0.01,
            "success_rot_thresh_deg": 5.0,
        }

    def _setup_scene(self, cfg: ExpConfig) -> None:
        self._scene.add_manipulator(cfg=cfg.robot_cfg)
        p = ObjectProperties(
            dims=tuple(self.box_size),
            pose=(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
            collision=True,
            fixed=False,
            color=(0.8, 0.0, 0.0),
        )
        self.object: BaseBox = self._scene.add_entity(
            entity=ObjectType.BOX, properties=p
        )
        self._scene.add_preview_camera(*self.PREVIEW_CAMERA_POSE)

    def _init_reward_functions(self) -> None:
        # TODO(issue#141) simplify creation of the rewards_functions registry
        self.reward_functions, self.episode_sums = {}, {}
        # Scaled copy, the config dict isn't modified: under the ClearML agent it's read-only and
        # silently ignores the writes (`ProxyDictPreWrite`), which would leave the scales unscaled.
        dt = self.ctrl_dt * self.sim_substeps
        self.reward_scales = {
            name: scale * dt for name, scale in self.reward_scales.items()
        }
        for name in self.reward_scales:
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = th.zeros(
                (self.num_envs,), device=self.device, dtype=th.float32
            )

        self.keypoints_offset = self._get_keypoint_offsets(
            batch_size=self.num_envs, unit_length=0.5
        )

    def _get_keypoint_offsets(
        self, batch_size: int, unit_length: float = 0.5
    ) -> th.Tensor:
        """
        Get uniformly-spaced keypoints along a line of unit length, centered at body center.
        """
        keypoint_offsets = (
            th.tensor(
                [
                    [0, 0, 0],  # origin
                    [-1.0, 0, 0],  # x-negative
                    [1.0, 0, 0],  # x-positive
                    [0, -1.0, 0],  # y-negative
                    [0, 1.0, 0],  # y-positive
                    [0, 0, -1.0],  # z-negative
                    [0, 0, 1.0],  # z-positive
                ],
                device=self.device,
                dtype=th.float32,
            )
            * unit_length
        )
        return keypoint_offsets.unsqueeze(0).repeat(batch_size, 1, 1)

    def _init_buffers(self) -> None:
        self.episode_length_buf = th.zeros(
            (self.num_envs,), device=self.device, dtype=th.float32
        )
        self.reset_buf = th.zeros(self.num_envs, dtype=th.bool, device=self.device)
        self.goal_pose = th.zeros(self.num_envs, 7, device=self.device)
        self.tcp_pos_err = th.zeros(self.num_envs, device=self.device)
        self.tcp_rot_err = th.zeros_like(self.tcp_pos_err)
        self.success_buf = th.zeros(self.num_envs, dtype=th.bool, device=self.device)
        self.extras = {}
        self.extras["observations"] = {}

    def _reset(self) -> ResetReturn:
        self.reset_buf[:] = True
        self.reset_idx(th.arange(self.num_envs, device=self.device))
        self._scene.update_state()
        return ResetReturn(self.get_observations(), self.extras)

    def get_seeded_object_pose(self, seeds: Sequence[int]) -> th.Tensor:
        """[len(seeds), 7] object poses of `reset_seeded()`."""
        return self._get_random_object_pose(num_reset=len(seeds), seeds=seeds)

    def _reset_idx_seeded(self, envs_idx: th.Tensor, seeds: Sequence[int]) -> None:
        obj_pose = self.get_seeded_object_pose(seeds)
        self.reset_idx(envs_idx=envs_idx, obj_pose=obj_pose)
        self._scene.update_state()

    def reset_idx(self, envs_idx: th.Tensor, obj_pose: th.Tensor | None = None) -> None:
        """Resets the `envs_idx`, with a random object pose unless given (then without the DR)."""
        if len(envs_idx) == 0:
            return
        self.episode_length_buf[envs_idx] = 0

        self.manipulator.ctrl_gripper_open(envs_idx)
        self.manipulator.ctrl_go_to_home(envs_idx)

        randomize_domain = self._is_domain_randomized() and obj_pose is None
        if obj_pose is None:
            obj_pose = self._get_random_object_pose(num_reset=len(envs_idx))
        self.object.set_pose(pose=obj_pose, envs_idx=envs_idx)
        self.goal_pose[envs_idx] = obj_pose

        # fill extras
        # the episodes end on the time out only, so the success is of their last step
        self.extras["episode"] = {
            "success_rate": self.success_buf[envs_idx].float().mean().item(),
            "final_tcp_dist_cm": 100 * self.tcp_pos_err[envs_idx].mean().item(),
            "final_rot_err_deg": math.degrees(self.tcp_rot_err[envs_idx].mean().item()),
        }
        self.success_buf[envs_idx] = False
        for key in self.episode_sums:
            self.extras["episode"]["rew_" + key] = (
                th.mean(self.episode_sums[key][envs_idx]).item()
                / self._cfg_env.episode_length_s
            )
            self.episode_sums[key][envs_idx] = 0.0

        if not randomize_domain:
            return
        for rt in self._scene.get_available_randomizations():
            self._scene.randomize_domain(rand_type=rt, env_idx=envs_idx)

    def _get_random_object_pose(
        self, num_reset: int, seeds: Sequence[int] | None = None
    ) -> th.Tensor:
        """Random pose for `num_reset` envs, reproducible on any device if `seeds` are given."""
        # The draws columns (x, y, yaw) define the seeded initial states (`reset_seeded()`):
        # reordering them changes the policy preview scenes (see `test/rand_test.py`).
        u = rand_uniform(num=num_reset, num_draws=3, device=self.device, seeds=seeds)
        random_x = u[:, 0] * self.spawnbox_xlength + self.spawnbox_xoffset
        random_y = u[:, 1] * self.spawnbox_ylength + self.spawnbox_yoffset
        random_z = th.ones(num_reset, device=self.device) * (
            self.table_size[2] - self.workbench_size[2] + self.box_size[2] / 2
        )
        random_pos = th.stack([random_x, random_y, random_z], dim=-1)

        # downward facing quaternion to align with the hand
        q_downward = th.tensor([0.0, 1.0, 0.0, 0.0], device=self.device).repeat(
            num_reset, 1
        )
        # randomly yaw the object
        random_yaw = (u[:, 2] * 2 * math.pi - math.pi) * 0.25
        q_yaw = th.stack(
            [
                th.cos(random_yaw / 2),
                th.zeros(num_reset, device=self.device),
                th.zeros(num_reset, device=self.device),
                th.sin(random_yaw / 2),
            ],
            dim=-1,
        )
        goal_yaw = transform_quat_by_quat(q_yaw, q_downward)

        goal_pose = th.cat([random_pos, goal_yaw], dim=-1)
        return goal_pose

    def _step(self, actions: th.Tensor) -> StepReturn:
        self.episode_length_buf += 1

        actions = th.clamp(actions, min=-1.0, max=1.0)

        self._scene.pre_step()
        self.manipulator.ctrl_apply_vel_action(actions, open_gripper=True)
        self._scene.step()

        self.tcp_pos_err, self.tcp_rot_err = self._tcp_to_target_errors()
        self.success_buf = (self.tcp_pos_err < self.success_pos_thresh) & (
            self.tcp_rot_err < self.success_rot_thresh
        )
        self.extras["success"] = self.success_buf.clone()

        # compute reward based on task, before the reset replaces the terminal state
        reward = th.zeros(self.num_envs, device=self.device, dtype=th.float32)
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            reward += rew
            self.episode_sums[name] += rew

        # check env termination (Sets the self.reset_buf)
        env_reset_idx = self._is_episode_complete()
        if len(env_reset_idx) > 0:
            self.reset_idx(env_reset_idx)
            self._obs_cache_clear()

        obs = self.get_observations()
        dones = self.reset_buf
        return StepReturn(obs, reward, dones, self.extras)

    def _is_episode_complete(self) -> th.Tensor:
        time_out_buf = self.episode_length_buf > self.max_episode_length

        # check if the end-effector is in the valid position
        self.reset_buf = time_out_buf

        # fill time out buffer for reward/value bootstrapping
        time_out_idx = (time_out_buf).nonzero(as_tuple=False).reshape((-1,))
        self.extras["time_outs"] = th.zeros_like(
            self.reset_buf, device=self.device, dtype=th.float32
        )
        self.extras["time_outs"][time_out_idx] = 1.0
        return self.reset_buf.nonzero(as_tuple=True)[0]

    def _build_agent_observations(self, obs: TensorDict) -> th.Tensor:
        tcp_pose = obs[Modality.TCP_POSE]
        tcp_pos, tcp_quat = tcp_pose[:, :3], tcp_pose[:, 3:]
        obj_pose = obs[Modality.OBJECT_POSE]
        obj_pos, obj_quat = obj_pose[:, :3], obj_pose[:, 3:]

        obs_components = [
            tcp_pos - obj_pos,  # 3D position difference
            tcp_quat,  # current orientation (w, x, y, z)
            obj_pos,  # goal position
            obj_quat,  # goal orientation (w, x, y, z)
        ]
        obs_tensor = th.cat(obs_components, dim=-1)
        self.extras["observations"]["critic"] = obs_tensor
        return obs_tensor

    def _reward_keypoints(self) -> th.Tensor:
        tcp_pose = self.manipulator.get_tcp_pose()
        tcp_pos, tcp_quat = tcp_pose[:, :3], tcp_pose[:, 3:]
        keypoints_offset = self.keypoints_offset
        object_offset = th.tensor(
            self._TCP_TARGET_OFFSET, device=self.device, dtype=th.float32
        ).repeat(self.num_envs, 1)

        finger_pos_keypoints = self._to_world_frame(
            tcp_pos + object_offset,
            tcp_quat,
            keypoints_offset,
        )

        obj_pose = self.object.get_pose()
        obj_pos, obj_quat = obj_pose[:, :3], obj_pose[:, 3:]
        object_pos_keypoints = self._to_world_frame(obj_pos, obj_quat, keypoints_offset)
        dist = th.norm(finger_pos_keypoints - object_pos_keypoints, p=2, dim=-1).sum(-1)
        return th.exp(-dist)

    def _tcp_to_target_errors(self) -> tuple[th.Tensor, th.Tensor]:
        """[N] position [m] and rotation angle [rad] errors of the TCP w.r.t. the target pose."""
        tcp_pose = self.manipulator.get_tcp_pose()
        obj_pose = self.object.get_pose()
        offset = th.tensor(self._TCP_TARGET_OFFSET, device=self.device)
        pos_err = th.linalg.vector_norm(
            tcp_pose[:, :3] + offset - obj_pose[:, :3], dim=-1
        )
        rot_err = th.linalg.vector_norm(
            quat_to_rotvec_error(obj_pose[:, 3:], tcp_pose[:, 3:]), dim=-1
        )
        return pos_err, rot_err

    def _to_world_frame(
        self,
        position: th.Tensor,  # [N, 3]
        quaternion: th.Tensor,  # [N, 4]
        keypoints_offset: th.Tensor,  # [N, 7, 3]
    ) -> th.Tensor:
        # TODO(issue#140) check this genesis implementation

        # N, K, _ = keypoints_offset.shape
        #
        # v_flat = keypoints_offset.reshape(N * K, 3)
        # quat_flat = quaternion[:, None].expand(N, K, 4).reshape(N * K, 4)
        # rotated = transform_by_quat(v_flat, quat_flat)
        # rotated = rotated.reshape(N, K, 3)
        # world = position[:, None, :] + rotated
        # return world
        world = th.zeros_like(keypoints_offset)
        for k in range(keypoints_offset.shape[1]):
            world[:, k] = position + transform_by_quat(
                keypoints_offset[:, k], quaternion
            )
        return world

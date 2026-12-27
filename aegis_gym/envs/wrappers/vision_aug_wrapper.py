from collections.abc import Collection

import torch as th
import torch.nn.functional as F
from tensordict import TensorDict

from aegis_gym.config.types import (
    IMAGE_MODALITIES,
    CameraName,
    EnvCfg,
    ImageAugCfg,
    Modality,
)

from ..base_env import BaseEnv, ResetReturn, StepReturn
from ..utils.push_t_visibility import project_points
from .base_wrapper import BaseEnvWrapper

# `camera_dropout.fill` that draws one of these per drop
MIXED_DROPOUT_FILLS = {
    "mixed": ("black", "color", "noise"),
    "mixed_freeze": ("black", "color", "noise", "freeze"),
}
# `camera_dropout.fill` "exposure": the image times a gain, strongly under- or overexposed, +- a tint per channel
EXPOSURE_UNDER = (0.05, 0.3)
EXPOSURE_OVER = (3.0, 8.0)
EXPOSURE_TINT = 0.4
# straight pieces of the energy chain's curve in the image
ENERGY_CHAIN_PIECES = 14


def _uniform(
    low_high: list[float], shape: tuple[int, ...], device: th.device
) -> th.Tensor:
    low, high = low_high
    return low + (high - low) * th.rand(shape, device=device)


def _distance_to_segments(
    a: th.Tensor, b: th.Tensor, height: int, width: int
) -> th.Tensor:
    """[N, K, H, W] the pixels' distances to the segments between `a` and `b` [N, K, 2] (column, row)."""
    cols, rows = th.meshgrid(
        th.arange(width, device=a.device),
        th.arange(height, device=a.device),
        indexing="xy",
    )
    grid = th.stack([cols, rows], dim=-1).float()  # [H, W, 2]
    ab = (b - a)[:, :, None, None]
    ap = grid - a[:, :, None, None]
    t = ((ap * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-6)).clamp(0.0, 1.0)
    return (ap - t.unsqueeze(-1) * ab).norm(dim=-1)


class VisionAugEnvWrapper(BaseEnvWrapper):
    """
    The wrapper to augment visual observations from the environment.
    """

    def __init__(self, env: BaseEnv, cfg_image_aug: ImageAugCfg, cfg_env: EnvCfg):
        super().__init__(env=env)
        self._cfg = cfg_image_aug
        self.image_resolution = cfg_env.image_resolution
        self.device = env.device
        self._aug_profile: dict[str, th.Tensor] = self._init_aug_profile()
        self._episode_steps = th.zeros(self.num_envs, dtype=th.long, device=self.device)
        self._last_frames: dict[
            int, th.Tensor
        ] = {}  # per camera, for the `freeze` dropout
        self._last_frames_valid: dict[int, th.Tensor] = {}

    def get_observations(self) -> TensorDict:
        obs = self.get_modality_observations()
        agent_obs = self._build_agent_observations(obs)
        return self._format_rslrl_observations(agent_obs)

    def get_modality_observations(
        self, modalities: Collection[Modality] | None = None
    ) -> TensorDict:
        obs = self._env.get_modality_observations(modalities)
        # Warning: env wrappers doesn't use cache - every call to the _augument() probably will result in different results.
        return self._augment(obs)

    def _augment(self, obs: TensorDict) -> TensorDict:
        image_keys = [m for m in obs.keys() if Modality(m) in IMAGE_MODALITIES]  # noqa: SIM118
        if not image_keys:
            return obs

        for key in image_keys:
            camera = IMAGE_MODALITIES.index(Modality(key))
            obs[key] = self._apply_image_augmentation(obs[key], camera)
        return obs

    def reset(self) -> ResetReturn:
        res = self._env.reset()
        # TODO(issue#121) Previously it was called in the reset_idx()
        self.resample_augmentation()
        return res

    def resample_augmentation(self) -> None:
        """Draws new per episode augmentation profiles of all the envs."""
        self._resample_aug_profile(th.arange(self.num_envs, device=self.device))

    def apply_domain_randomization(self, envs_idx: th.Tensor) -> None:
        """The scene's randomizations, then new augmentation profiles of the `envs_idx`."""
        self._env.apply_domain_randomization(envs_idx)
        self._resample_aug_profile(envs_idx)

    def step(self, actions: th.Tensor) -> StepReturn:
        res = self._env.step(actions)
        # the env resets its ended episodes itself (its own `apply_domain_randomization()`, not this one)
        self._episode_steps += 1
        ended = res[2].bool().nonzero().flatten()
        if len(ended):
            self._resample_aug_profile(ended)
        if self._aug_profile and self._cfg.cutout.resample == "step":
            self._aug_profile |= self._sample_cutouts(self.num_envs)
        return res

    def _init_aug_profile(self) -> dict[str, th.Tensor]:
        if not self._cfg.enabled or not self._cfg.per_episode_aug:
            return {}
        N = self.num_envs
        return {
            "brightness_jitter": th.zeros(N, device=self.device),
            "contrast_jitter": th.zeros(N, device=self.device),
            "gaussian_noise_std": th.zeros(N, device=self.device),
            "gamma_range": th.zeros(N, device=self.device),
            "blur_active": th.zeros(N, dtype=th.bool, device=self.device),
            "channel_jitter": th.zeros(N, 3, device=self.device),
            **self._sample_cutouts(N),
            **self._sample_camera_dropout(N),
            **self._sample_arm_distractors(N),
            **self._sample_energy_chain(N),
            **self._sample_glare(N),
            **self._sample_target_occlusion(N),
        }

    def _resample_aug_profile(self, envs_idx: th.Tensor) -> None:
        if not self._aug_profile:
            return
        n = len(envs_idx)
        dev = self.device

        def sample_signed(max_val: float) -> th.Tensor:
            active = (th.rand(n, device=dev) < 0.5).float()
            return active * (th.rand(n, device=dev) * 2.0 - 1.0) * max_val

        def sample_positive(max_val: float) -> th.Tensor:
            active = (th.rand(n, device=dev) < 0.5).float()
            return active * (th.rand(n, device=dev) * max_val)

        self._aug_profile["brightness_jitter"][envs_idx] = sample_signed(
            self._cfg.brightness_jitter
        )
        self._aug_profile["contrast_jitter"][envs_idx] = sample_signed(
            self._cfg.contrast_jitter
        )
        self._aug_profile["gaussian_noise_std"][envs_idx] = sample_positive(
            self._cfg.gaussian_noise_std
        )
        self._aug_profile["gamma_range"][envs_idx] = sample_signed(
            self._cfg.gamma_range
        )
        self._aug_profile["blur_active"][envs_idx] = (
            th.rand(n, device=dev) < self._cfg.blur_prob
        )

        ch = self._cfg.channel_jitter
        active = (th.rand(n, device=dev) < 0.5).float().unsqueeze(1)
        self._aug_profile["channel_jitter"][envs_idx] = (
            active * (th.rand(n, 3, device=dev) * 2.0 - 1.0) * ch
        )

        drawn = (
            self._sample_cutouts(n)
            | self._sample_camera_dropout(n)
            | self._sample_arm_distractors(n)
            | self._sample_energy_chain(n)
            | self._sample_glare(n)
            | self._sample_target_occlusion(n)
        )
        for key, value in drawn.items():
            self._aug_profile[key][envs_idx] = value
        self._episode_steps[envs_idx] = 0
        for valid in self._last_frames_valid.values():
            valid[envs_idx] = False

    def _sample_cutouts(self, n: int) -> dict[str, th.Tensor]:
        """
        The cut-out boxes of `n` envs: [n, P, K] (P cameras with `per_camera`, else 1; K = `count`)
        activity, corners and sizes [px], [n, P, K, 3] fill colours.
        """
        cfg = self._cfg.cutout
        dev = self.device
        W, H = self.image_resolution
        shape = (n, len(IMAGE_MODALITIES) if cfg.per_camera else 1, cfg.count)
        num_boxes = th.randint(1, cfg.count + 1, shape[:2] + (1,), device=dev)
        active = (th.rand(shape[:2] + (1,), device=dev) < cfg.prob) & (
            th.arange(cfg.count, device=dev) < num_boxes
        )
        hs = th.randint(cfg.min_size, cfg.max_size + 1, shape, device=dev).clamp(max=H)
        ws = th.randint(cfg.min_size, cfg.max_size + 1, shape, device=dev).clamp(max=W)
        return {
            "cutout_active": active,
            "cutout_h": hs,
            "cutout_w": ws,
            "cutout_y": (th.rand(shape, device=dev) * (H - hs + 1)).long(),
            "cutout_x": (th.rand(shape, device=dev) * (W - ws + 1)).long(),
            "cutout_color": th.rand(shape + (3,), device=dev),
        }

    def _sample_camera_dropout(self, n: int) -> dict[str, th.Tensor]:
        """The camera drops of `n` envs: [n, P] (P cameras) activity, start and length [steps], [n, P, 3] fill colours."""
        cfg = self._cfg.camera_dropout
        dev = self.device
        shape = (n, len(IMAGE_MODALITIES))
        may_drop = th.tensor(
            [not cfg.cameras or m.value in cfg.cameras for m in IMAGE_MODALITIES],
            device=dev,
        )
        profile = {
            "dropout_active": (th.rand(shape, device=dev) < cfg.prob) & may_drop,
            "dropout_start": th.randint(
                cfg.min_start_steps,
                max(cfg.min_start_steps, cfg.max_start_steps) + 1,
                shape,
                device=dev,
            ),
            "dropout_steps": th.randint(
                cfg.min_steps, cfg.max_steps + 1, shape, device=dev
            ),
            "dropout_color": th.rand(shape + (3,), device=dev),
        }
        if cfg.fill in MIXED_DROPOUT_FILLS:
            profile["dropout_kind"] = th.randint(
                len(MIXED_DROPOUT_FILLS[cfg.fill]), shape, device=dev
            )
        elif cfg.fill == "exposure":
            under = EXPOSURE_UNDER[0] + th.rand(shape, device=dev) * (
                EXPOSURE_UNDER[1] - EXPOSURE_UNDER[0]
            )
            over = EXPOSURE_OVER[0] + th.rand(shape, device=dev) * (
                EXPOSURE_OVER[1] - EXPOSURE_OVER[0]
            )
            gain = th.where(th.rand(shape, device=dev) < 0.5, under, over)
            tint = 1.0 + EXPOSURE_TINT * (2.0 * profile["dropout_color"] - 1.0)
            profile["dropout_gain"] = gain[..., None] * tint
        return profile

    def _sample_target_occlusion(self, n: int) -> dict[str, th.Tensor]:
        """The goal boxes of `n` envs: [n] activity, side [px], start and length [steps]; [n, 2] offset [px], [n, 3] colour."""
        cfg = self._cfg.target_occlusion
        dev = self.device
        return {
            "target_active": th.rand(n, device=dev) < cfg.prob,
            "target_size": th.randint(cfg.size[0], cfg.size[1] + 1, (n,), device=dev),
            "target_offset": th.randint(
                -cfg.offset, cfg.offset + 1, (n, 2), device=dev
            ),
            "target_start": th.randint(0, cfg.max_start_steps + 1, (n,), device=dev),
            "target_steps": th.randint(
                cfg.min_steps, cfg.max_steps + 1, (n,), device=dev
            ),
            "target_color": th.rand(n, 3, device=dev),
        }

    def _apply_target_occlusion(self, im: th.Tensor, camera: int) -> th.Tensor:
        cfg = self._cfg.target_occlusion
        prof = self._aug_profile
        name = IMAGE_MODALITIES[camera].value
        goal = getattr(self._env, "goal_pose", None)
        if name not in cfg.cameras or goal is None or not prof["target_active"].any():
            return im
        t = self._episode_steps
        start, steps = prof["target_start"], prof["target_steps"]
        on = prof["target_active"] & (t >= start) & ((steps <= 0) | (t < start + steps))
        if not on.any():
            return im
        _N, C, H, W = im.shape
        transform, fov, (width, height) = self._env.get_camera_view(CameraName(name))
        pixels, in_front = project_points(
            transform, goal[:, None, :3], fov, width, height
        )
        scale = th.tensor([W / width, H / height], device=im.device)
        centre = pixels[:, 0] * scale + prof["target_offset"]  # [N, 2] (column, row)
        half = prof["target_size"].float() / 2
        cols = th.arange(W, device=im.device).view(1, 1, W)
        rows = th.arange(H, device=im.device).view(1, H, 1)
        in_box = (
            ((cols - centre[:, 0, None, None]).abs() <= half[:, None, None])
            & ((rows - centre[:, 1, None, None]).abs() <= half[:, None, None])
            & (on & in_front[:, 0])[:, None, None]
        ).unsqueeze(1)  # [N, 1, H, W]
        if cfg.fill == "black":
            replacement = th.zeros_like(im)
        elif cfg.fill == "color":
            replacement = prof["target_color"][:, :C, None, None].expand_as(im)
        elif cfg.fill == "noise":
            replacement = th.rand_like(im)
        else:
            raise ValueError(
                f"Unknown target occlusion fill '{cfg.fill}', available: black, color, noise"
            )
        return th.where(in_box, replacement, im)

    def _sample_arm_distractors(self, n: int) -> dict[str, th.Tensor]:
        """[n, K] activity, anchor link, width [px], grey level; [n, K, 3] anchor offset and segment [m]."""
        cfg = self._cfg.arm_distractors
        dev = self.device
        shape = (n, cfg.count)

        def uniform(low_high: list[float], size: tuple) -> th.Tensor:
            low, high = low_high
            return low + (high - low) * th.rand(size, device=dev)

        num = th.randint(1, cfg.count + 1, (n, 1), device=dev)
        direction = th.randn(shape + (3,), device=dev)
        # sagging sideways rather than straight down (a vertical segment is a dot in the top-down scene camera)
        direction[..., 2] = -0.5 * direction[..., 2].abs()
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return {
            "distr_active": (th.rand((n, 1), device=dev) < cfg.prob)
            & (th.arange(cfg.count, device=dev) < num),
            "distr_link": th.randint(len(cfg.links), shape, device=dev),
            "distr_offset": uniform([-cfg.offset, cfg.offset], shape + (3,)),
            "distr_segment": direction * uniform(cfg.length, shape).unsqueeze(-1),
            "distr_width": th.randint(
                cfg.width[0], cfg.width[1] + 1, shape, device=dev
            ),
            "distr_value": uniform(cfg.value, shape),
        }

    def _apply_arm_distractors(self, im: th.Tensor, camera: int) -> th.Tensor:
        cfg = self._cfg.arm_distractors
        prof = self._aug_profile
        name = IMAGE_MODALITIES[camera].value
        if name not in cfg.cameras or not prof["distr_active"].any():
            return im
        _N, _C, H, W = im.shape
        links = self._env.get_robot_link_positions(cfg.links)  # [N, L, 3]
        index = prof["distr_link"].unsqueeze(-1).expand(-1, -1, 3)
        start = th.gather(links, 1, index) + prof["distr_offset"]
        end = start + prof["distr_segment"]
        transform, fov, (width, height) = self._env.get_camera_view(CameraName(name))
        K = start.shape[1]
        pixels, in_front = project_points(
            transform, th.cat([start, end], dim=1), fov, width, height
        )
        scale = th.tensor([W / width, H / height], device=im.device)
        a, b = (pixels * scale).split(K, dim=1)  # [N, K, 2] (column, row) in this image
        visible = prof["distr_active"] & in_front[:, :K] & in_front[:, K:]
        distance = _distance_to_segments(a, b, H, W)
        on = (distance <= prof["distr_width"][:, :, None, None] / 2) & visible[
            :, :, None, None
        ]
        for k in range(K):  # later ones on top
            im = th.where(
                on[:, k : k + 1], prof["distr_value"][:, k, None, None, None], im
            )
        return im

    def _sample_energy_chain(self, n: int) -> dict[str, th.Tensor]:
        """[n] activity, links, width [px], grey level, swing; [n, 2, 3] end offsets, bulges and swing directions [m]."""
        cfg = self._cfg.energy_chain
        dev = self.device
        if cfg.prob <= 0.0:
            return {}
        # sideways in the top-down scene camera: the bulges and the swing are mostly horizontal
        flat = th.tensor([1.0, 1.0, 0.3], device=dev)
        bulge = F.normalize(th.randn(n, 1, 3, device=dev) * flat, dim=-1)
        # both control points to the same side, the curve is a loop and not a wave
        bulge = bulge + 0.4 * th.randn(n, 2, 3, device=dev) * flat
        swing = F.normalize(th.randn(n, 1, 3, device=dev) * flat, dim=-1)
        return {
            "chain_active": th.rand(n, device=dev) < cfg.prob,
            "chain_start": th.randint(len(cfg.start_links), (n,), device=dev),
            "chain_end": th.randint(len(cfg.end_links), (n,), device=dev),
            "chain_offset": (2 * th.rand(n, 2, 3, device=dev) - 1) * cfg.offset,
            "chain_bulge": bulge * _uniform(cfg.bulge, (n, 1, 1), dev),
            "chain_swing": swing * cfg.swing * th.rand(n, 1, 1, device=dev),
            "chain_frequency": 2 * th.pi / _uniform(cfg.swing_period_steps, (n,), dev),
            "chain_phase": 2 * th.pi * th.rand(n, device=dev),
            "chain_width": th.randint(cfg.width[0], cfg.width[1] + 1, (n,), device=dev),
            "chain_value": _uniform(cfg.value, (n,), dev),
        }

    def _apply_energy_chain(self, im: th.Tensor, camera: int) -> th.Tensor:
        cfg = self._cfg.energy_chain
        prof = self._aug_profile
        name = IMAGE_MODALITIES[camera].value
        if name not in cfg.cameras or not prof["chain_active"].any():
            return im
        N, _C, H, W = im.shape
        links = self._env.get_robot_link_positions([*cfg.start_links, *cfg.end_links])
        envs = th.arange(N, device=im.device)
        ends = th.stack(
            [
                links[envs, prof["chain_start"]],
                links[envs, len(cfg.start_links) + prof["chain_end"]],
            ],
            dim=1,
        )
        ends = ends + prof["chain_offset"]  # [N, 2, 3]
        angle = prof["chain_frequency"] * self._episode_steps + prof["chain_phase"]
        thirds = th.lerp(
            ends[:, :1],
            ends[:, 1:],
            th.tensor([1 / 3, 2 / 3], device=im.device)[:, None],
        )
        # a cubic Bezier curve bulges by 3 / 4 of its control points' displacement
        sideways = (
            prof["chain_bulge"] + th.sin(angle)[:, None, None] * prof["chain_swing"]
        )
        controls = thirds + 4 / 3 * sideways
        t = th.linspace(0, 1, ENERGY_CHAIN_PIECES + 1, device=im.device)[None, :, None]
        points = (
            (1 - t) ** 3 * ends[:, :1]
            + 3 * (1 - t) ** 2 * t * controls[:, :1]
            + 3 * (1 - t) * t**2 * controls[:, 1:]
            + t**3 * ends[:, 1:]
        )
        transform, fov, (width, height) = self._env.get_camera_view(CameraName(name))
        pixels, in_front = project_points(transform, points, fov, width, height)
        pixels = pixels * th.tensor([W / width, H / height], device=im.device)
        distance = _distance_to_segments(pixels[:, :-1], pixels[:, 1:], H, W)
        distance = distance.masked_fill(
            ~(in_front[:, :-1] & in_front[:, 1:])[:, :, None, None], th.inf
        ).amin(dim=1)
        on = (distance <= prof["chain_width"][:, None, None] / 2) & prof[
            "chain_active"
        ][:, None, None]
        return th.where(on.unsqueeze(1), prof["chain_value"][:, None, None, None], im)

    def _sample_glare(self, n: int) -> dict[str, th.Tensor]:
        """[n, P, H, W] the light added to each camera's image (P cameras), zeros where there is none."""
        cfg = self._cfg.glare
        dev = self.device
        W, H = self.image_resolution
        cameras = len(IMAGE_MODALITIES)
        if cfg.prob <= 0.0:
            return {}
        rows = th.arange(H, device=dev) / H
        cols = th.arange(W, device=dev) / W
        light = th.zeros(n, cameras, H, W, device=dev)
        # the streaks: a gain per row, fading sideways from a random column
        rows_gain = th.rand(n, cameras, H, 1, device=dev)
        centre = _uniform([-0.2, 1.2], (n, cameras, 1, 1), dev)
        spread = _uniform([0.15, 0.8], (n, cameras, 1, 1), dev)
        fade = th.exp(-(((cols - centre) / spread) ** 2) / 2)
        active = th.rand(n, cameras, 1, 1, device=dev) < cfg.prob
        background = (rows < cfg.background_share).view(1, 1, H, 1)
        # the grooves: about a row per period, as dark over the whole width
        groove = th.rand(n, cameras, 1, 1, device=dev) < cfg.prob
        period = _uniform(cfg.groove_period, (n, cameras, 1, 1), dev)
        row = th.arange(H, device=dev).view(1, 1, H, 1)
        phase = (row / period + th.rand(n, cameras, 1, 1, device=dev)) % 1.0
        depth = (1.0 - (phase - 0.5).abs() * period).clamp(0.0, 1.0)
        light -= (groove * background * depth) * _uniform(
            cfg.grooves, (n, cameras, 1, 1), dev
        )
        light += (active * background * rows_gain * fade) * _uniform(
            cfg.streaks, (n, cameras, 1, 1), dev
        )
        # the patches: elongated Gaussians in random directions
        active = th.rand(n, cameras, 1, 1, device=dev) < cfg.prob
        number = th.randint(1, cfg.patches + 1, (n, cameras, 1, 1), device=dev)
        for k in range(cfg.patches):
            shape = (n, cameras, 1, 1)
            x = cols.view(1, 1, 1, W) - th.rand(shape, device=dev)
            y = rows.view(1, 1, H, 1) - th.rand(shape, device=dev)
            turn = th.pi * th.rand(shape, device=dev)
            along = x * turn.cos() + y * turn.sin()
            across = y * turn.cos() - x * turn.sin()
            size = _uniform(cfg.patch_size, shape, dev)
            thin = _uniform([0.3, 1.0], shape, dev)
            blob = th.exp(-((along / size) ** 2 + (across / (size * thin)) ** 2) / 2)
            light += (active & (k < number)) * blob * _uniform(cfg.patch, shape, dev)
        return {"glare": light}

    def _apply_glare(self, im: th.Tensor, camera: int) -> th.Tensor:
        if IMAGE_MODALITIES[camera].value not in self._cfg.glare.cameras:
            return im
        return (im + self._aug_profile["glare"][:, camera : camera + 1]).clamp(0.0, 1.0)

    def _apply_camera_dropout(self, im: th.Tensor, camera: int) -> th.Tensor:
        prof = self._aug_profile
        start, steps = (
            prof["dropout_start"][:, camera],
            prof["dropout_steps"][:, camera],
        )
        t = self._episode_steps
        dropped = (
            prof["dropout_active"][:, camera]
            & (t >= start)
            & ((steps <= 0) | (t < start + steps))
        )
        fill = self._cfg.camera_dropout.fill
        kinds = MIXED_DROPOUT_FILLS.get(fill, (fill,))
        # the last images are tracked on every step, also while nothing is dropped
        frozen = self._frozen_images(im, camera, dropped) if "freeze" in kinds else None
        if not dropped.any():
            return im
        if len(kinds) == 1:
            replacement = (
                frozen
                if fill == "freeze"
                else self._dropout_replacement(im, camera, fill)
            )
        else:
            kind = prof["dropout_kind"][:, camera].view(-1, 1, 1, 1)
            replacement = th.zeros_like(im)
            for i, name in enumerate(kinds):
                shown = (
                    frozen
                    if name == "freeze"
                    else self._dropout_replacement(im, camera, name)
                )
                replacement = th.where(kind == i, shown, replacement)
        return th.where(dropped.view(-1, 1, 1, 1), replacement, im)

    def _frozen_images(
        self, im: th.Tensor, camera: int, dropped: th.Tensor
    ) -> th.Tensor:
        """The last images of `camera` before the current drop, black for the envs dropped since their first step."""
        last = self._last_frames.get(camera)
        valid = self._last_frames_valid.get(camera)
        if last is None or last.shape != im.shape:
            last = self._last_frames[camera] = im.clone()
            valid = self._last_frames_valid[camera] = th.zeros(
                im.shape[0], dtype=th.bool, device=im.device
            )
        last.copy_(th.where((dropped & valid).view(-1, 1, 1, 1), last, im))
        valid.logical_or_(~dropped)
        return th.where(valid.view(-1, 1, 1, 1), last, th.zeros_like(im))

    def _dropout_replacement(self, im: th.Tensor, camera: int, fill: str) -> th.Tensor:
        """The images shown instead of `im` while `camera` is dropped."""
        prof = self._aug_profile
        channels = im.shape[1]
        if fill == "black":
            return th.zeros_like(im)
        if fill == "color":
            return prof["dropout_color"][:, camera, :channels, None, None].expand_as(im)
        if fill == "noise":
            return th.rand_like(im)
        if fill == "exposure":
            gain = prof["dropout_gain"][:, camera, :channels, None, None]
            return (im * gain).clamp(0.0, 1.0)
        raise ValueError(
            f"Unknown camera dropout fill '{fill}', available: black, color, noise, exposure, mixed, mixed_freeze, freeze"
        )

    def _apply_image_augmentation(self, im: th.Tensor, camera: int = 0) -> th.Tensor:
        aug = self._cfg
        if not aug.enabled:
            return im

        N, C, _H, _W = im.shape
        device = self.device
        prof = self._aug_profile

        def sample_signed(key: str, shape: tuple) -> th.Tensor:
            """Signed delta: fixed per episode when `per_episode_aug`, else per frame."""
            if prof:
                return prof[key].view(shape)
            return (th.rand(shape, device=device) * 2.0 - 1.0) * getattr(aug, key)

        def sample_positive(key: str, shape: tuple) -> th.Tensor:
            """Non-negative magnitude: fixed per episode when `per_episode_aug`, else per frame."""
            if prof:
                return prof[key].view(shape)
            return th.rand(shape, device=device) * getattr(aug, key)

        # -- Uneven light, before the camera's photometric changes --
        if prof and aug.glare.prob > 0.0:
            im = self._apply_glare(im, camera)

        # -- Brightness --
        b_delta = sample_signed("brightness_jitter", (N, 1, 1, 1))
        if b_delta.abs().any():
            im = im * (1.0 + b_delta)

        # -- Per-channel jitter --
        ch_delta = sample_signed("channel_jitter", (N, C, 1, 1))
        if ch_delta.abs().any():
            im = im * (1.0 + ch_delta)

        # -- Contrast --
        c_delta = sample_signed("contrast_jitter", (N, 1, 1, 1))
        if c_delta.abs().any():
            mean = im.mean(dim=(1, 2, 3), keepdim=True)
            im = (im - mean) * (1.0 + c_delta) + mean

        # -- Gaussian noise (magnitude fixed per episode, pixel noise drawn per frame) --
        noise_std = sample_positive("gaussian_noise_std", (N, 1, 1, 1))
        if noise_std.any():
            im = im + th.randn_like(im) * noise_std

        # -- Gamma --
        g_delta = sample_signed("gamma_range", (N, 1, 1, 1))
        if g_delta.abs().any():
            im = im.clamp(1e-6, 1.0).pow(1.0 + g_delta)

        # -- Gaussian blur (per-env) --
        blur_active = (
            prof["blur_active"] if prof else th.rand(N, device=device) < aug.blur_prob
        )
        if blur_active.any():
            blurred = self._apply_gaussian_blur(
                im, kernel_size=aug.blur_kernel_size, sigma=aug.blur_sigma
            )
            im = th.where(blur_active.view(N, 1, 1, 1), blurred, im)

        # -- Cutout --
        if prof and aug.energy_chain.prob > 0.0:
            im = self._apply_energy_chain(im, camera)

        if prof and aug.arm_distractors.prob > 0.0:
            im = self._apply_arm_distractors(im, camera)

        if aug.cutout.prob > 0.0:
            im = self._apply_cutout(im, camera)

        if prof and aug.target_occlusion.prob > 0.0:
            im = self._apply_target_occlusion(im, camera)

        if prof and aug.camera_dropout.prob > 0.0:
            im = self._apply_camera_dropout(im, camera)

        return im.clamp(0.0, 1.0)

    def _apply_gaussian_blur(
        self,
        im: th.Tensor,
        kernel_size: int,
        sigma: float,
    ) -> th.Tensor:
        x = (
            th.arange(kernel_size, dtype=th.float32, device=self.device)
            - kernel_size // 2
        )
        k1d = th.exp(-(x**2) / (2.0 * sigma**2))
        k1d = k1d / k1d.sum()
        k2d = k1d.unsqueeze(0) * k1d.unsqueeze(1)
        C = im.shape[1]
        kernel = k2d.unsqueeze(0).unsqueeze(0).expand(C, 1, kernel_size, kernel_size)
        pad = kernel_size // 2
        return F.conv2d(im, kernel, padding=pad, groups=C)

    def _apply_cutout(self, im: th.Tensor, camera: int) -> th.Tensor:
        N, C, H, W = im.shape
        boxes = self._aug_profile if self._aug_profile else self._sample_cutouts(N)
        p = camera if self._cfg.cutout.per_camera else 0
        active = boxes["cutout_active"][:, p]  # [N, K]
        if not active.any():
            return im
        ys, xs = boxes["cutout_y"][:, p], boxes["cutout_x"][:, p]
        hs, ws = boxes["cutout_h"][:, p], boxes["cutout_w"][:, p]
        rows = th.arange(H, device=im.device).view(1, 1, H, 1)
        cols = th.arange(W, device=im.device).view(1, 1, 1, W)
        in_box = (
            (rows >= ys[..., None, None])
            & (rows < (ys + hs)[..., None, None])
            & (cols >= xs[..., None, None])
            & (cols < (xs + ws)[..., None, None])
            & active[..., None, None]
        )  # [N, K, H, W]
        fill = self._cfg.cutout.fill
        if fill == "black":
            return im * ~in_box.any(dim=1, keepdim=True)
        if fill == "noise":
            return th.where(in_box.any(dim=1, keepdim=True), th.rand_like(im), im)
        if fill == "color":
            colors = boxes["cutout_color"][:, p]  # [N, K, 3]
            for k in range(in_box.shape[1]):  # later boxes on top
                im = th.where(in_box[:, k : k + 1], colors[:, k, :C, None, None], im)
            return im
        raise ValueError(
            f"Unknown cut-out fill '{fill}', available: black, color, noise"
        )

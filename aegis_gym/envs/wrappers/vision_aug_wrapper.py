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
        ended = res.dones.bool().nonzero().flatten()
        if len(ended):
            self._resample_aug_profile(ended)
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
            "cutout_active": th.zeros(N, dtype=th.bool, device=self.device),
            "cutout_y": th.zeros(N, dtype=th.long, device=self.device),
            "cutout_x": th.zeros(N, dtype=th.long, device=self.device),
            "cutout_h": th.zeros(N, dtype=th.long, device=self.device),
            "cutout_w": th.zeros(N, dtype=th.long, device=self.device),
            **self._sample_energy_chain(N),
            **self._sample_glare(N),
        }

    def _resample_aug_profile(self, envs_idx: th.Tensor) -> None:
        if not self._aug_profile:
            return
        n = len(envs_idx)
        dev = self.device

        def sample(max_val: float) -> th.Tensor:
            active = th.rand(n, device=dev) < 0.5
            return active.float() * (th.rand(n, device=dev) * max_val)

        self._aug_profile["brightness_jitter"][envs_idx] = sample(
            self._cfg.brightness_jitter
        )
        self._aug_profile["contrast_jitter"][envs_idx] = sample(
            self._cfg.contrast_jitter
        )
        self._aug_profile["gaussian_noise_std"][envs_idx] = sample(
            self._cfg.gaussian_noise_std
        )
        self._aug_profile["gamma_range"][envs_idx] = sample(self._cfg.gamma_range)
        self._aug_profile["blur_active"][envs_idx] = (
            th.rand(n, device=dev) < self._cfg.blur_prob
        )

        ch = self._cfg.channel_jitter
        active = (th.rand(n, device=dev) < 0.5).float().unsqueeze(1)
        self._aug_profile["channel_jitter"][envs_idx] = (
            active * (th.rand(n, 3, device=dev) * 2.0 - 1.0) * ch
        )

        cutout_cfg = self._cfg.cutout
        prob = cutout_cfg.prob
        min_sz = cutout_cfg.min_size
        max_sz = cutout_cfg.max_size
        H, W = self.image_resolution

        active = th.rand(n, device=dev) < prob
        self._aug_profile["cutout_active"][envs_idx] = active

        hs = th.randint(min_sz, max_sz + 1, (n,), device=dev)
        ws = th.randint(min_sz, max_sz + 1, (n,), device=dev)
        ys = (th.rand(n, device=dev) * (H - hs).clamp(min=1)).long()
        xs = (th.rand(n, device=dev) * (W - ws).clamp(min=1)).long()

        self._aug_profile["cutout_h"][envs_idx] = hs
        self._aug_profile["cutout_w"][envs_idx] = ws
        self._aug_profile["cutout_y"][envs_idx] = ys
        self._aug_profile["cutout_x"][envs_idx] = xs

        drawn = self._sample_energy_chain(n) | self._sample_glare(n)
        for key, value in drawn.items():
            self._aug_profile[key][envs_idx] = value
        self._episode_steps[envs_idx] = 0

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

    def _apply_image_augmentation(self, im: th.Tensor, camera: int) -> th.Tensor:
        aug = self._cfg
        if not aug.enabled:
            return im

        N, C, _H, _W = im.shape
        device = self.device
        prof = self._aug_profile

        def sample_magnitude(key: str, shape: tuple) -> th.Tensor:
            """Magnitude in [0, max_val]; sign is re-sampled each frame for variety."""
            mag = (
                prof[key].view(shape)
                if prof
                else th.rand(shape, device=device) * getattr(aug, key)
            )
            return mag * (th.rand(shape, device=device) * 2.0 - 1.0)

        def sample_signed(key: str, shape: tuple) -> th.Tensor:
            """Already a signed delta in the profile (channel_jitter)."""
            if prof:
                return prof[key].view(shape)
            return (th.rand(shape, device=device) * 2.0 - 1.0) * getattr(aug, key)

        # -- Uneven light, before the camera's photometric changes --
        if prof and aug.glare.prob > 0.0:
            im = self._apply_glare(im, camera)

        # -- Brightness --
        b_delta = sample_magnitude("brightness_jitter", (N, 1, 1, 1))
        if b_delta.abs().any():
            im = im * (1.0 + b_delta)

        # -- Per-channel jitter (signed delta, no re-sampling) --
        ch_delta = sample_signed("channel_jitter", (N, C, 1, 1))
        if ch_delta.abs().any():
            im = im * (1.0 + ch_delta)

        # -- Contrast --
        c_delta = sample_magnitude("contrast_jitter", (N, 1, 1, 1))
        if c_delta.abs().any():
            mean = im.mean(dim=(1, 2, 3), keepdim=True)
            im = (im - mean) * (1.0 + c_delta) + mean

        # -- Gaussian noise (magnitude only, always additive) --
        noise_std = sample_magnitude("gaussian_noise_std", (N, 1, 1, 1)).abs()
        if noise_std.any():
            im = im + th.randn_like(im) * noise_std

        # -- Gamma --
        g_delta = sample_magnitude("gamma_range", (N, 1, 1, 1))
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

        # -- Energy chain --
        if prof and aug.energy_chain.prob > 0.0:
            im = self._apply_energy_chain(im, camera)

        # -- Cutout --
        if aug.cutout.prob > 0.0 or (prof and prof["cutout_active"].any()):
            im = self._apply_cutout(im)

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

    def _apply_cutout(self, im: th.Tensor) -> th.Tensor:
        N, _C, H, W = im.shape
        device = im.device
        prof = self._aug_profile

        # --- Resolve box coordinates (profile replay or fresh sample) ---
        if prof and "cutout_active" in prof:
            # Replay per-episode profile (already on correct device)
            active = prof["cutout_active"]  # (N,) bool
            hs = prof["cutout_h"]  # (N,) long
            ws = prof["cutout_w"]  # (N,) long
            ys = prof["cutout_y"]  # (N,) long
            xs = prof["cutout_x"]  # (N,) long
        else:
            if not prof:
                return im  # DR disabled / no per-episode aug
            cutout_cfg = self._cfg.cutout
            active = th.rand(N, device=device) < cutout_cfg.prob
            hs = th.randint(
                cutout_cfg.min_size, cutout_cfg.max_size + 1, (N,), device=device
            )
            ws = th.randint(
                cutout_cfg.min_size, cutout_cfg.max_size + 1, (N,), device=device
            )
            ys = (th.rand(N, device=device) * (H - hs).clamp(min=1)).long()
            xs = (th.rand(N, device=device) * (W - ws).clamp(min=1)).long()

        if not active.any():
            return im

        # --- Build vectorized binary mask: 0 = zeroed region ---
        row_idx = th.arange(H, device=device).view(1, H, 1)  # (1, H, 1)
        col_idx = th.arange(W, device=device).view(1, 1, W)  # (1, 1, W)

        in_box = (
            (row_idx >= ys.view(N, 1, 1))
            & (row_idx < (ys + hs).view(N, 1, 1))
            & (col_idx >= xs.view(N, 1, 1))
            & (col_idx < (xs + ws).view(N, 1, 1))
        )  # (N, H, W)

        mask = ~(in_box & active.view(N, 1, 1))  # (N, H, W)
        return im * mask.unsqueeze(1)  # broadcast over C

from collections.abc import Sequence

import torch as th
import torch.nn.functional as F

from aegis_gym.config.types import ImageAugCfg


class PerCameraImageAugmenter:
    """Vectorized per-camera, per-episode image augmentation for RL visual environments."""

    def __init__(
        self,
        cameras: Sequence[str],
        num_envs: int,
        image_hw: tuple[int, int],
        cfg: ImageAugCfg,
        device: th.device | str,
    ):
        self.cameras = tuple(cameras)
        self.num_cams = len(self.cameras)
        self.num_envs = num_envs
        self.image_hw = (int(image_hw[0]), int(image_hw[1]))
        self.cfg = cfg
        self.device = th.device(device)
        self._is_tool = th.tensor(
            [c.startswith("tool") for c in self.cameras],
            dtype=th.bool,
            device=self.device,
        )
        self._is_scene = th.tensor(
            [c == "scene" for c in self.cameras],
            dtype=th.bool,
            device=self.device,
        )
        self._active = th.zeros(num_envs, dtype=th.bool, device=self.device)
        self._init_buffers()

    def _init_buffers(self) -> None:
        c, n = self.num_cams, self.num_envs
        dev = self.device
        k_boxes = max(1, int(self.cfg.cutout_count))
        self._brightness = th.zeros((c, n), device=dev)
        self._contrast = th.zeros((c, n), device=dev)
        self._gamma = th.zeros((c, n), device=dev)
        self._noise_std = th.zeros((c, n), device=dev)
        self._channel = th.zeros((c, n, 3), device=dev)
        self._blur_active = th.zeros((c, n), dtype=th.bool, device=dev)
        self._blur_sigma = th.zeros((c, n), device=dev)
        self._downscale_active = th.zeros((c, n), dtype=th.bool, device=dev)
        self._border_active = th.zeros((c, n), dtype=th.bool, device=dev)
        self._border_tblr = th.zeros((c, n, 4), dtype=th.long, device=dev)
        self._cutout_active = th.zeros((c, n, k_boxes), dtype=th.bool, device=dev)
        self._cutout_yxhw = th.zeros((c, n, k_boxes, 4), dtype=th.long, device=dev)
        self._cutout_color = th.zeros((c, n, k_boxes, 3), device=dev)

    @property
    def is_active(self) -> bool:
        return bool(self.cfg.enabled and self._active.any())

    def clear_all(self) -> None:
        self._active.zero_()

    def clear(self, envs_idx: th.Tensor) -> None:
        if len(envs_idx) > 0:
            self._active[envs_idx] = False

    def resample(self, envs_idx: th.Tensor) -> None:
        if not self.cfg.enabled or len(envs_idx) == 0:
            return
        self._active[envs_idx] = True
        if not self.cfg.per_episode_aug:
            return

        c, m = self.num_cams, len(envs_idx)
        dev = self.device
        cfg = self.cfg

        def signed_gated(max_val: float, prob: float = 0.75) -> th.Tensor:
            if max_val <= 0.0:
                return th.zeros((c, m), device=dev)
            gate = (th.rand((c, m), device=dev) < prob).float()
            return gate * (th.rand((c, m), device=dev) * 2.0 - 1.0) * max_val

        self._brightness[:, envs_idx] = signed_gated(cfg.brightness_jitter)
        self._contrast[:, envs_idx] = signed_gated(cfg.contrast_jitter)
        self._gamma[:, envs_idx] = signed_gated(cfg.gamma_range)
        if cfg.gaussian_noise_std > 0.0:
            gate = (th.rand((c, m), device=dev) < 0.75).float()
            self._noise_std[:, envs_idx] = (
                gate * th.rand((c, m), device=dev) * cfg.gaussian_noise_std
            )
        else:
            self._noise_std[:, envs_idx] = 0.0

        if cfg.channel_jitter > 0.0:
            gate = (th.rand((c, m, 1), device=dev) < 0.85).float()
            self._channel[:, envs_idx] = (
                gate * (th.rand((c, m, 3), device=dev) * 2.0 - 1.0) * cfg.channel_jitter
            )
        else:
            self._channel[:, envs_idx] = 0.0

        for i in range(c):
            is_tool = bool(self._is_tool[i])
            b_prob = (
                cfg.tool_blur_prob
                if (is_tool and cfg.tool_blur_prob is not None)
                else cfg.blur_prob
            )
            s_max = (
                cfg.tool_blur_sigma
                if (is_tool and cfg.tool_blur_sigma is not None)
                else cfg.blur_sigma
            )
            s_min = (
                cfg.tool_blur_sigma_min
                if (is_tool and cfg.tool_blur_sigma_min is not None)
                else cfg.blur_sigma_min
            )
            self._blur_active[i, envs_idx] = th.rand(m, device=dev) < b_prob
            if s_min > 0.0 and s_max > s_min:
                self._blur_sigma[i, envs_idx] = s_min + th.rand(m, device=dev) * (
                    s_max - s_min
                )
            else:
                self._blur_sigma[i, envs_idx] = s_max

        if cfg.downscale_prob > 0.0:
            self._downscale_active[:, envs_idx] = (
                th.rand((c, m), device=dev) < cfg.downscale_prob
            )
        else:
            self._downscale_active[:, envs_idx] = False

        h, w = self.image_hw
        if cfg.border_cutout_prob > 0.0 and cfg.border_max_px > 0:
            max_b = min(int(cfg.border_max_px), min(h, w) // 4)
            b_act = th.rand((c, m), device=dev) < cfg.border_cutout_prob
            b_act = b_act & self._is_scene.view(c, 1)
            self._border_active[:, envs_idx] = b_act
            top = th.randint(0, max(1, 2 * max_b + 1), (c, m), device=dev)
            rest = th.randint(0, max(1, max_b + 1), (c, m, 3), device=dev)
            self._border_tblr[:, envs_idx] = th.cat([top.unsqueeze(-1), rest], dim=-1)
        else:
            self._border_active[:, envs_idx] = False

        k_boxes = self._cutout_active.shape[2]
        min_sz = max(1, min(cfg.cutout.min_size, min(h, w)))
        max_sz = max(min_sz, min(cfg.cutout.max_size, min(h, w)))
        self._cutout_active[:, envs_idx] = (
            th.rand((c, m, k_boxes), device=dev) < cfg.cutout.prob
        )
        hs = th.randint(min_sz, max_sz + 1, (c, m, k_boxes), device=dev)
        ws = th.randint(min_sz, max_sz + 1, (c, m, k_boxes), device=dev)
        ys = (th.rand((c, m, k_boxes), device=dev) * (h - hs).clamp(min=1)).long()
        xs = (th.rand((c, m, k_boxes), device=dev) * (w - ws).clamp(min=1)).long()
        self._cutout_yxhw[:, envs_idx] = th.stack([ys, xs, hs, ws], dim=-1)
        if cfg.cutout_random_color:
            self._cutout_color[:, envs_idx] = th.rand((c, m, k_boxes, 3), device=dev)
        else:
            self._cutout_color[:, envs_idx] = 0.0

    def __call__(self, frames: th.Tensor) -> th.Tensor:
        """Augments stacked camera frames ``(num_cams * num_envs, 3, H, W)`` in ``[0, 1]``."""
        if not self.cfg.enabled or not self._active.any():
            return frames
        if not self.cfg.per_episode_aug:
            self.resample(self._active.nonzero(as_tuple=True)[0])

        c, n = self.num_cams, self.num_envs
        _, _, h, w = frames.shape
        act = self._active.view(1, n).expand(c, n)
        im = frames.clone().view(c, n, 3, h, w)

        ch = th.where(act.unsqueeze(-1), self._channel, 0.0).view(c, n, 3, 1, 1)
        if ch.abs().any():
            im = im * (1.0 + ch)

        br = th.where(act, self._brightness, 0.0).view(c, n, 1, 1, 1)
        if br.abs().any():
            im = im * (1.0 + br)

        ct = th.where(act, self._contrast, 0.0).view(c, n, 1, 1, 1)
        if ct.abs().any():
            mean = im.mean(dim=(2, 3, 4), keepdim=True)
            im = (im - mean) * (1.0 + ct) + mean

        gm = th.where(act, self._gamma, 0.0).view(c, n, 1, 1, 1)
        if gm.abs().any():
            im = im.clamp(1e-5, 1.0).pow(1.0 + gm)

        im_flat = im.view(c * n, 3, h, w)
        act_flat = act.reshape(c * n)

        blur_mask = self._blur_active.reshape(c * n) & act_flat
        if blur_mask.any() and self.cfg.blur_kernel_size >= 3:
            idx = blur_mask.nonzero(as_tuple=True)[0]
            sigmas = self._blur_sigma.reshape(c * n)[idx].clamp(min=0.15)
            im_flat[idx] = _separable_gaussian_blur(
                im_flat[idx], kernel_size=self.cfg.blur_kernel_size, sigmas=sigmas
            )

        ds_mask = self._downscale_active.reshape(c * n) & act_flat
        if ds_mask.any() and 4 <= self.cfg.downscale_size < min(h, w):
            idx = ds_mask.nonzero(as_tuple=True)[0]
            low = F.interpolate(
                im_flat[idx],
                size=(self.cfg.downscale_size, self.cfg.downscale_size),
                mode="bilinear",
                align_corners=False,
            )
            im_flat[idx] = F.interpolate(
                low, size=(h, w), mode="bilinear", align_corners=False
            )

        ns = th.where(act, self._noise_std, 0.0).reshape(c * n, 1, 1, 1)
        if ns.any():
            im_flat = im_flat + th.randn_like(im_flat) * ns

        im = im_flat.view(c, n, 3, h, w)

        b_mask = self._border_active & act
        if b_mask.any():
            rows = th.arange(h, device=im.device).view(1, 1, h, 1)
            cols = th.arange(w, device=im.device).view(1, 1, 1, w)
            top = self._border_tblr[:, :, 0].view(c, n, 1, 1)
            bot = self._border_tblr[:, :, 1].view(c, n, 1, 1)
            left = self._border_tblr[:, :, 2].view(c, n, 1, 1)
            right = self._border_tblr[:, :, 3].view(c, n, 1, 1)
            in_border = (
                (rows < top)
                | (rows >= (h - bot))
                | (cols < left)
                | (cols >= (w - right))
            ) & b_mask.view(c, n, 1, 1)
            im = th.where(in_border.unsqueeze(2), 0.0, im)

        cut_act = self._cutout_active & act.unsqueeze(-1)
        if cut_act.any():
            rows = th.arange(h, device=im.device).view(1, 1, h, 1)
            cols = th.arange(w, device=im.device).view(1, 1, 1, w)
            for b_idx in range(cut_act.shape[2]):
                b_on = cut_act[:, :, b_idx]
                if not b_on.any():
                    continue
                ys = self._cutout_yxhw[:, :, b_idx, 0].view(c, n, 1, 1)
                xs = self._cutout_yxhw[:, :, b_idx, 1].view(c, n, 1, 1)
                hs = self._cutout_yxhw[:, :, b_idx, 2].view(c, n, 1, 1)
                ws = self._cutout_yxhw[:, :, b_idx, 3].view(c, n, 1, 1)
                in_box = (
                    (rows >= ys)
                    & (rows < ys + hs)
                    & (cols >= xs)
                    & (cols < xs + ws)
                    & b_on.view(c, n, 1, 1)
                )
                fill = self._cutout_color[:, :, b_idx].view(c, n, 3, 1, 1)
                im = th.where(in_box.unsqueeze(2), fill, im)

        return im.reshape(c * n, 3, h, w).clamp(0.0, 1.0)


def _separable_gaussian_blur(
    imgs: th.Tensor, kernel_size: int, sigmas: th.Tensor
) -> th.Tensor:
    """Applies per-image Gaussian blur ``sigmas`` ``(B,)`` to ``imgs`` ``(B, 3, H, W)``."""
    b, ch, h, w = imgs.shape
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    pad = k // 2
    coords = th.arange(k, device=imgs.device, dtype=imgs.dtype).unsqueeze(0) - pad
    k1d = th.exp(-0.5 * (coords / sigmas.to(imgs.dtype).unsqueeze(1)).square())
    k1d = k1d / k1d.sum(dim=-1, keepdim=True)
    weights = k1d.repeat_interleave(ch, dim=0)
    flat = imgs.reshape(1, b * ch, h, w)
    horiz = F.conv2d(
        F.pad(flat, (pad, pad, 0, 0), mode="reflect"),
        weights.view(b * ch, 1, 1, k),
        groups=b * ch,
    )
    vert = F.conv2d(
        F.pad(horiz, (0, 0, pad, pad), mode="reflect"),
        weights.view(b * ch, 1, k, 1),
        groups=b * ch,
    )
    return vert.reshape(b, ch, h, w)

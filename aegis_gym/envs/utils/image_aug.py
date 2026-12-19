import math
from collections.abc import Sequence

import torch as th
import torch.nn.functional as F

from aegis_gym.config.types import ImageAugCfg


class PerCameraImageAugmenter:
    """Vectorized per-camera visual augmentation: textures, lighting gradients/shadows, temporal flicker, glare, blur."""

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
        h, w = self.image_hw
        ys = th.linspace(-1.0, 1.0, h, device=self.device)
        xs = th.linspace(-1.0, 1.0, w, device=self.device)
        gy, gx = th.meshgrid(ys, xs, indexing="ij")
        self._grid_y = gy.unsqueeze(0)  # (1, H, W)
        self._grid_x = gx.unsqueeze(0)  # (1, H, W)
        self._init_buffers()

    def _init_buffers(self) -> None:
        c, n = self.num_cams, self.num_envs
        h, w = self.image_hw
        dev = self.device
        k_boxes = max(1, int(self.cfg.cutout_count))
        k_glare = max(1, int(self.cfg.glare_max_spots))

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

        has_tex = (
            self.cfg.bg_texture_prob > 0.0
            or (self.cfg.scene_bg_texture_prob or 0.0) > 0.0
        )
        self._tex_active = th.zeros((c, n), dtype=th.bool, device=dev)
        self._tex_alpha = th.zeros((c, n), device=dev)
        self._tex_rgb = (
            th.zeros((c, n, 3, h, w), dtype=th.float16, device=dev) if has_tex else None
        )

        has_spatial_light = (
            self.cfg.light_gradient_prob > 0.0 or self.cfg.shadow_band_prob > 0.0
        )
        self._light_map = (
            th.ones((c, n, 1, h, w), dtype=th.float16, device=dev)
            if has_spatial_light
            else None
        )

        self._cable_active = th.zeros((c, n), dtype=th.bool, device=dev)
        self._cable_mask = (
            th.zeros((c, n, 1, h, w), dtype=th.bool, device=dev)
            if self.cfg.scene_cable_prob > 0.0
            else None
        )
        self._cable_color = th.zeros((c, n, 3), device=dev)

        self._glare_active = th.zeros((c, n, k_glare), dtype=th.bool, device=dev)
        # (cx, cy, sx, sy, angle, intensity)
        self._glare_params = th.zeros((c, n, k_glare, 6), device=dev)
        self._glare_color = th.ones((c, n, k_glare, 3), device=dev)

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
        h, w = self.image_hw

        def signed_gated(max_val: float, prob: float = 0.80) -> th.Tensor:
            if max_val <= 0.0:
                return th.zeros((c, m), device=dev)
            gate = (th.rand((c, m), device=dev) < prob).float()
            return gate * (th.rand((c, m), device=dev) * 2.0 - 1.0) * max_val

        self._brightness[:, envs_idx] = signed_gated(cfg.brightness_jitter)
        self._contrast[:, envs_idx] = signed_gated(cfg.contrast_jitter)
        self._gamma[:, envs_idx] = signed_gated(cfg.gamma_range)
        if cfg.gaussian_noise_std > 0.0:
            gate = (th.rand((c, m), device=dev) < 0.80).float()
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

        self._downscale_active[:, envs_idx] = (
            th.rand((c, m), device=dev) < cfg.downscale_prob
            if cfg.downscale_prob > 0.0
            else False
        )

        # Procedural background textures
        if self._tex_rgb is not None:
            for i in range(c):
                is_scene = bool(self._is_scene[i])
                t_prob = (
                    cfg.scene_bg_texture_prob
                    if (is_scene and cfg.scene_bg_texture_prob is not None)
                    else cfg.bg_texture_prob
                )
                act_i = th.rand(m, device=dev) < t_prob
                self._tex_active[i, envs_idx] = act_i
                self._tex_alpha[i, envs_idx] = (
                    0.45 + 0.55 * th.rand(m, device=dev)
                ) * cfg.bg_texture_strength
                if act_i.any():
                    self._tex_rgb[i, envs_idx] = _sample_procedural_textures(
                        m, h, w, self._grid_x, self._grid_y, dev
                    ).to(th.float16)

        # Spatial 2D lighting gradient + cast shadow bands
        if self._light_map is not None:
            lmap = th.ones((c * m, 1, h, w), device=dev)
            gx, gy = self._grid_x, self._grid_y  # (1, H, W)
            if cfg.light_gradient_prob > 0.0 and cfg.light_gradient_strength > 0.0:
                g_on = (
                    th.rand((c * m, 1, 1), device=dev) < cfg.light_gradient_prob
                ).float()
                ang = th.rand((c * m, 1, 1), device=dev) * (2.0 * math.pi)
                amp = (
                    (0.35 + 0.65 * th.rand((c * m, 1, 1), device=dev))
                    * cfg.light_gradient_strength
                    * g_on
                )
                proj = gx * th.cos(ang) + gy * th.sin(ang)
                lmap = lmap * (1.0 + amp * proj).unsqueeze(1).clamp(0.25, 1.85)
            if cfg.shadow_band_prob > 0.0 and cfg.shadow_band_strength > 0.0:
                s_on = (
                    th.rand((c * m, 1, 1), device=dev) < cfg.shadow_band_prob
                ).float()
                ang = th.rand((c * m, 1, 1), device=dev) * (2.0 * math.pi)
                center = (th.rand((c * m, 1, 1), device=dev) * 2.0 - 1.0) * 0.75
                width = 0.12 + 0.35 * th.rand((c * m, 1, 1), device=dev)
                depth = (
                    (0.35 + 0.65 * th.rand((c * m, 1, 1), device=dev))
                    * cfg.shadow_band_strength
                    * s_on
                )
                proj = gx * th.cos(ang) + gy * th.sin(ang)
                band = th.exp(-0.5 * ((proj - center) / width).square())
                lmap = lmap * (1.0 - depth * band).unsqueeze(1).clamp(0.20, 1.0)
            self._light_map[:, envs_idx] = lmap.view(c, m, 1, h, w).to(th.float16)

        # Peripheral cable / structural rail overlay on scene camera
        if self._cable_mask is not None:
            self._cable_active[:, envs_idx] = False
            self._cable_mask[:, envs_idx] = False
            for i in range(c):
                if not bool(self._is_scene[i]):
                    continue
                c_on = th.rand(m, device=dev) < cfg.scene_cable_prob
                self._cable_active[i, envs_idx] = c_on
                # Dark cable or metallic silver extrusion color (non-red)
                is_metal = (th.rand((m, 1), device=dev) < 0.4).float()
                dark = 0.04 + 0.10 * th.rand((m, 3), device=dev)
                metal = 0.55 + 0.20 * th.rand((m, 1), device=dev).expand(m, 3)
                self._cable_color[i, envs_idx] = (
                    is_metal * metal + (1.0 - is_metal) * dark
                )
                if c_on.any():
                    self._cable_mask[i, envs_idx] = _sample_peripheral_cables(
                        m, h, w, self._grid_x, self._grid_y, dev
                    ).unsqueeze(1)

        # Specular glare hotspots & anisotropic lens-flare streaks
        k_glare = self._glare_active.shape[2]
        if cfg.glare_prob > 0.0 and cfg.glare_intensity > 0.0:
            ep_on = th.rand((c, m, 1), device=dev) < cfg.glare_prob
            spot_on = ep_on & (th.rand((c, m, k_glare), device=dev) < 0.70)
            spot_on[:, :, 0] = ep_on.squeeze(-1)
            self._glare_active[:, envs_idx] = spot_on
            cx = (th.rand((c, m, k_glare), device=dev) * 2.0 - 1.0) * 0.90
            cy = (th.rand((c, m, k_glare), device=dev) * 2.0 - 1.0) * 0.90
            # Mix round specular hotspots and elongated flare streaks
            is_streak = th.rand((c, m, k_glare), device=dev) < 0.45
            sx = th.where(
                is_streak,
                0.18 + 0.35 * th.rand((c, m, k_glare), device=dev),
                0.05 + 0.18 * th.rand((c, m, k_glare), device=dev),
            )
            sy = th.where(
                is_streak,
                0.015 + 0.04 * th.rand((c, m, k_glare), device=dev),
                0.05 + 0.16 * th.rand((c, m, k_glare), device=dev),
            )
            ang = th.rand((c, m, k_glare), device=dev) * math.pi
            inten = (
                0.35 + 0.65 * th.rand((c, m, k_glare), device=dev)
            ) * cfg.glare_intensity
            self._glare_params[:, envs_idx] = th.stack(
                [cx, cy, sx, sy, ang, inten], dim=-1
            )
            # Warm / cool white LED glare tint (never pure saturated red)
            tint = 0.88 + 0.12 * th.rand((c, m, k_glare, 3), device=dev)
            self._glare_color[:, envs_idx] = tint
        else:
            self._glare_active[:, envs_idx] = False

        # Rectification border on scene camera
        if cfg.border_cutout_prob > 0.0 and cfg.border_max_px > 0:
            max_b = min(int(cfg.border_max_px), min(h, w) // 4)
            b_act = (
                th.rand((c, m), device=dev) < cfg.border_cutout_prob
            ) & self._is_scene.view(c, 1)
            self._border_active[:, envs_idx] = b_act
            top = th.randint(0, max(1, 2 * max_b + 1), (c, m), device=dev)
            rest = th.randint(0, max(1, max_b + 1), (c, m, 3), device=dev)
            self._border_tblr[:, envs_idx] = th.cat([top.unsqueeze(-1), rest], dim=-1)
        else:
            self._border_active[:, envs_idx] = False

        # Non-red random distractor patches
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
            col = th.rand((c, m, k_boxes, 3), device=dev)
            # Avoid mimicking the pure crimson target box (R >> G, B)
            too_red = (col[..., 0] - th.maximum(col[..., 1], col[..., 2])) > 0.25
            col[..., 1] = th.where(too_red, col[..., 0] * 0.85, col[..., 1])
            self._cutout_color[:, envs_idx] = col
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

        # 1. Background texture replacement on neutral table/floor pixels (preserving 3D shading & foreground objects)
        if self._tex_rgb is not None and (self._tex_active & act).any():
            t_mask = (self._tex_active & act).view(c, n, 1, 1, 1)
            lum = 0.299 * im[:, :, 0:1] + 0.587 * im[:, :, 1:2] + 0.114 * im[:, :, 2:3]
            chroma = im.amax(dim=2, keepdim=True) - im.amin(dim=2, keepdim=True)
            red_excess = im[:, :, 0:1] - th.maximum(im[:, :, 1:2], im[:, :, 2:3])
            w_bg = (
                th.sigmoid((lum - 0.48) * 18.0)
                * th.sigmoid((0.18 - chroma) * 26.0)
                * th.sigmoid((0.15 - red_excess) * 30.0)
            )
            shading = (lum / 0.92).clamp(0.28, 1.15)
            tex = self._tex_rgb.float()
            if (h, w) != self.image_hw:
                tex = F.interpolate(
                    tex.view(c * n, 3, *self.image_hw),
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                ).view(c, n, 3, h, w)
            alpha = self._tex_alpha.view(c, n, 1, 1, 1) * w_bg
            blended = im * (1.0 - alpha) + (tex * shading) * alpha
            im = th.where(t_mask, blended, im)

        # 2. Peripheral cable / rail overlay on scene camera (sparing red target pixels)
        if self._cable_mask is not None and (self._cable_active & act).any():
            red_excess = im[:, :, 0:1] - th.maximum(im[:, :, 1:2], im[:, :, 2:3])
            cmask = self._cable_mask
            if (h, w) != self.image_hw:
                cmask = (
                    F.interpolate(
                        cmask.float().view(c * n, 1, *self.image_hw),
                        size=(h, w),
                        mode="nearest",
                    ).view(c, n, 1, h, w)
                    > 0.5
                )
            draw = (
                cmask
                & (self._cable_active & act).view(c, n, 1, 1, 1)
                & (red_excess < 0.22)
            )
            ccol = self._cable_color.view(c, n, 3, 1, 1)
            im = th.where(draw, ccol, im)

        # 3. Spatial 2D illumination gradient & cast shadow bands
        if self._light_map is not None:
            lmap = self._light_map.float()
            if (h, w) != self.image_hw:
                lmap = F.interpolate(
                    lmap.view(c * n, 1, *self.image_hw),
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                ).view(c, n, 1, h, w)
            im = th.where(act.view(c, n, 1, 1, 1), im * lmap, im)

        # 4. Per-camera white balance, brightness, contrast, gamma + intra-episode temporal flicker
        ch = th.where(act.unsqueeze(-1), self._channel, 0.0).view(c, n, 3, 1, 1)
        br = th.where(act, self._brightness, 0.0).view(c, n, 1, 1, 1)
        if self.cfg.temporal_light_jitter > 0.0:
            t_jit = self.cfg.temporal_light_jitter
            step_br = (
                (th.rand((c, n, 1, 1, 1), device=im.device) * 2.0 - 1.0)
                * t_jit
                * act.view(c, n, 1, 1, 1).float()
            )
            step_wb = (
                (th.rand((c, n, 3, 1, 1), device=im.device) * 2.0 - 1.0)
                * (0.5 * t_jit)
                * act.view(c, n, 1, 1, 1).float()
            )
            br = br + step_br
            ch = ch + step_wb

        if ch.abs().any():
            im = im * (1.0 + ch)
        if br.abs().any():
            im = im * (1.0 + br)

        ct = th.where(act, self._contrast, 0.0).view(c, n, 1, 1, 1)
        if ct.abs().any():
            mean = im.mean(dim=(2, 3, 4), keepdim=True)
            im = (im - mean) * (1.0 + ct) + mean

        gm = th.where(act, self._gamma, 0.0).view(c, n, 1, 1, 1)
        if gm.abs().any():
            im = im.clamp(1e-5, 1.0).pow(1.0 + gm)

        # 5. Specular glare hotspots & lens-flare streaks (with subtle per-step shimmer)
        glare_on = self._glare_active & act.unsqueeze(-1)
        if glare_on.any():
            im = _apply_glare_spots(
                im,
                glare_on,
                self._glare_params,
                self._glare_color,
                shimmer=self.cfg.temporal_light_jitter > 0.0,
            )

        # 6. Defocus blur, gRPC 64px resize aliasing, sensor noise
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

        # 7. Rectification borders & non-red distractor patches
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
            red_excess = im[:, :, 0] - th.maximum(im[:, :, 1], im[:, :, 2])
            not_target = red_excess < 0.22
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
                    & not_target
                )
                fill = self._cutout_color[:, :, b_idx].view(c, n, 3, 1, 1)
                im = th.where(in_box.unsqueeze(2), fill, im)

        return im.reshape(c * n, 3, h, w).clamp(0.0, 1.0)


def _sample_non_red_palette(m: int, dev: th.device) -> tuple[th.Tensor, th.Tensor]:
    """Draws two distinct non-crimson RGB base colors ``(m, 3, 1, 1)`` for background textures."""
    c1 = 0.08 + 0.88 * th.rand((m, 3, 1, 1), device=dev)
    c2 = 0.08 + 0.88 * th.rand((m, 3, 1, 1), device=dev)
    for col in (c1, c2):
        too_red = (col[:, 0] - th.maximum(col[:, 1], col[:, 2])) > 0.18
        col[:, 1] = th.where(too_red, col[:, 0] * 0.88, col[:, 1])
    return c1, c2


def _sample_procedural_textures(
    m: int, h: int, w: int, gx: th.Tensor, gy: th.Tensor, dev: th.device
) -> th.Tensor:
    """Generates ``m`` diverse procedural RGB background textures ``(m, 3, h, w)`` across 5 families."""
    c1, c2 = _sample_non_red_palette(m, dev)
    fam = th.randint(0, 5, (m,), device=dev)
    ang = th.rand((m, 1, 1), device=dev) * math.pi
    u = gx * th.cos(ang) + gy * th.sin(ang)  # (m, H, W)
    v = -gx * th.sin(ang) + gy * th.cos(ang)

    # Family 0: Wood / marble sinusoidal grain
    f1 = 4.0 + 18.0 * th.rand((m, 1, 1), device=dev)
    f2 = 8.0 + 30.0 * th.rand((m, 1, 1), device=dev)
    ph = th.rand((m, 1, 1), device=dev) * (2.0 * math.pi)
    pat0 = 0.5 + 0.5 * th.sin(f1 * u + 0.35 * th.sin(f2 * v) + ph)

    # Family 1: 80/20 aluminum T-slot parallel stripes
    freq = 12.0 + 36.0 * th.rand((m, 1, 1), device=dev)
    pat1 = th.cos(freq * u + ph).square().square()

    # Family 2: Rotated checkerboard / tiled mat
    cfx = 4.0 + 18.0 * th.rand((m, 1, 1), device=dev)
    cfy = 4.0 + 18.0 * th.rand((m, 1, 1), device=dev)
    pat2 = ((th.sin(cfx * u + ph) * th.sin(cfy * v)) > 0.0).float()

    # Family 4: Half-plane split surface (e.g. A4 paper sheet on gray table)
    offset = (th.rand((m, 1, 1), device=dev) * 2.0 - 1.0) * 0.55
    sharp = 15.0 + 40.0 * th.rand((m, 1, 1), device=dev)
    pat4 = th.sigmoid((u - offset) * sharp)

    pat = th.where(fam.view(m, 1, 1) == 0, pat0, pat1)
    pat = th.where(fam.view(m, 1, 1) == 2, pat2, pat)
    pat = th.where(fam.view(m, 1, 1) == 4, pat4, pat).unsqueeze(1)  # (m, 1, H, W)
    tex = c1 * (1.0 - pat) + c2 * pat

    # Family 3 (+ subtle octave grit on all families): 3-octave FBM fractal surface texture
    o1 = F.interpolate(
        th.rand((m, 3, 6, 6), device=dev),
        size=(h, w),
        mode="bilinear",
        align_corners=False,
    )
    o2 = F.interpolate(
        th.rand((m, 3, 16, 16), device=dev),
        size=(h, w),
        mode="bilinear",
        align_corners=False,
    )
    o3 = F.interpolate(
        th.rand((m, 3, 40, 40), device=dev),
        size=(h, w),
        mode="bilinear",
        align_corners=False,
    )
    fbm = (0.55 * o1 + 0.30 * o2 + 0.15 * o3 - 0.5) * 0.85
    fbm_tex = (0.5 * (c1 + c2) + fbm).clamp(0.04, 0.98)
    too_red = (fbm_tex[:, 0] - th.maximum(fbm_tex[:, 1], fbm_tex[:, 2])) > 0.18
    fbm_tex[:, 1] = th.where(too_red, fbm_tex[:, 0] * 0.88, fbm_tex[:, 1])

    is_fbm = (fam == 3).view(m, 1, 1, 1)
    tex = th.where(is_fbm, fbm_tex, (tex + 0.14 * fbm).clamp(0.03, 0.98))
    return tex


def _sample_peripheral_cables(
    m: int, h: int, w: int, gx: th.Tensor, gy: th.Tensor, dev: th.device
) -> th.Tensor:
    """Draws 1-2 curved cables / extrusion bars ``(m, h, w)`` in the upper/peripheral scene view."""
    mask = th.zeros((m, h, w), dtype=th.bool, device=dev)
    for _ in range(2):
        ang = th.rand((m, 1, 1), device=dev) * math.pi
        u = gx * th.cos(ang) + gy * th.sin(ang)
        v = -gx * th.sin(ang) + gy * th.cos(ang)
        # Bias toward peripheral / upper frame (|offset| in [0.35, 0.88])
        sign = th.where(th.rand((m, 1, 1), device=dev) < 0.65, -1.0, 1.0)
        off = sign * (0.35 + 0.53 * th.rand((m, 1, 1), device=dev))
        bend = (th.rand((m, 1, 1), device=dev) * 2.0 - 1.0) * 0.18
        thick = 0.018 + 0.035 * th.rand((m, 1, 1), device=dev)
        curve = (u - off - bend * v.square()).abs() < thick
        mask = mask | curve
    return mask


def _apply_glare_spots(
    im: th.Tensor,
    glare_on: th.Tensor,
    params: th.Tensor,
    colors: th.Tensor,
    shimmer: bool,
) -> th.Tensor:
    """Adds anisotropic specular glare hotspots and lens-flare streaks to ``im`` ``(C, N, 3, H, W)``."""
    c, n, _, h, w = im.shape
    ys = th.linspace(-1.0, 1.0, h, device=im.device).view(1, 1, h, 1)
    xs = th.linspace(-1.0, 1.0, w, device=im.device).view(1, 1, 1, w)
    total_glare = th.zeros_like(im)
    for k in range(glare_on.shape[2]):
        on_k = glare_on[:, :, k]
        if not on_k.any():
            continue
        p = params[:, :, k]  # (C, N, 6)
        cx = p[:, :, 0].view(c, n, 1, 1)
        cy = p[:, :, 1].view(c, n, 1, 1)
        sx = p[:, :, 2].view(c, n, 1, 1).clamp(min=0.01)
        sy = p[:, :, 3].view(c, n, 1, 1).clamp(min=0.01)
        ang = p[:, :, 4].view(c, n, 1, 1)
        inten = p[:, :, 5].view(c, n, 1, 1, 1)
        if shimmer:
            cx = cx + (th.rand_like(cx) * 2.0 - 1.0) * 0.03
            cy = cy + (th.rand_like(cy) * 2.0 - 1.0) * 0.03
            inten = inten * (0.82 + 0.36 * th.rand_like(inten))
        dx = xs - cx
        dy = ys - cy
        cos_a, sin_a = th.cos(ang), th.sin(ang)
        u = dx * cos_a + dy * sin_a
        v = -dx * sin_a + dy * cos_a
        spot = th.exp(-0.5 * ((u / sx).square() + (v / sy).square()))
        # Add subtle orthogonal diffraction spike on intense hotspots
        spike = 0.25 * th.exp(-0.5 * ((u / (sx * 2.2)).square() + (v / 0.018).square()))
        profile = (spot + spike).unsqueeze(2) * on_k.view(c, n, 1, 1, 1).float()
        col = colors[:, :, k].view(c, n, 3, 1, 1)
        total_glare = total_glare + inten * col * profile
    return (im + total_glare).clamp(0.0, 1.0)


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

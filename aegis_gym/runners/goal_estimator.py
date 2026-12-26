"""
The episode's goal read from the scene camera: a network estimates the goal's planar pose with its
uncertainty from a single image, and a latch fuses the estimates over the episode. The goal doesn't move, so
this is a Kalman filter of a constant state (no process noise): images with the goal hidden get a
low precision and hardly change the estimate. It stands in for the privileged `goal_pose` state term of a BC
student trained with the true goal.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch as th
import torch.nn.functional as F
from torch import nn

from aegis_gym.aux.geom.geom import planar_pose

from .bc_policy import LATENT_POSE_XY_SCALE

GOAL_POSE_DIM = 4  # x, y, sin yaw, cos yaw
GOAL_POSE_STATE = "goal_pose"  # the state term it stands in for
GOAL_ESTIMATOR_ARTIFACT = "goal_estimator"  # of its ClearML training task
GOAL_ESTIMATOR_ARCHITECTURES = ("plain", "residual")
_LOG_VAR_MIN, _LOG_VAR_MAX = -9.0, 3.0
_RESIDUAL_MAP_CHANNELS = 64  # of the last feature map, before the flattening


def goal_target(goal_poses: th.Tensor) -> th.Tensor:
    """[N, 4] the network's target from the [N, 3] goals (x, y [m], yaw [rad]): x, y in dm, sin, cos."""
    return planar_pose(goal_poses[:, :2] * LATENT_POSE_XY_SCALE, goal_poses[:, 2])


def goal_errors(estimate: th.Tensor, target: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
    """[...] the position [m] and yaw [rad] errors of the `goal_target()` scaled [..., 4] estimates."""
    position = th.linalg.vector_norm(estimate[..., :2] - target[..., :2], dim=-1)
    yaw = th.atan2(estimate[..., 2], estimate[..., 3]) - th.atan2(
        target[..., 2], target[..., 3]
    )
    return position / LATENT_POSE_XY_SCALE, th.atan2(yaw.sin(), yaw.cos()).abs()


def goal_estimation_loss(
    mean: th.Tensor, log_var: th.Tensor, target: th.Tensor, nll_weight: float = 0.1
) -> th.Tensor:
    """The smooth L1 of the mean plus the weighted Gaussian NLL (alone it learns slowly from a poor mean)."""
    nll = 0.5 * (log_var + (mean - target).square() * (-log_var).exp())
    return F.smooth_l1_loss(mean, target, beta=0.1) + nll_weight * nll.mean()


class _ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels and stride == 1
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )

    def forward(self, x: th.Tensor) -> th.Tensor:
        return F.relu(self.body(x) + self.skip(x))


class GoalEstimator(nn.Module):
    """
    A CNN of the scene camera's image: the goal's mean and log variance (see `goal_target()`).

    `architecture` "plain": a strided convolution per entry of `channels`; "residual": the first of the
    `channels` at the full resolution, then two residual blocks per entry, the second one strided. No
    dropout: before a regression head it shifts the estimates in the evaluation mode. `target_mean`: the
    mean target of the training set, added to the network's output (the goals lie ~5 dm from the origin).
    """

    def __init__(
        self,
        image_resolution: tuple[int, int] = (64, 64),
        channels: Sequence[int] = (32, 64, 128, 128),
        hidden_dim: int = 512,
        architecture: str = "plain",
        target_mean: Sequence[float] | None = None,
    ):
        super().__init__()
        if architecture not in GOAL_ESTIMATOR_ARCHITECTURES:
            raise ValueError(
                f"architecture '{architecture}' not in {GOAL_ESTIMATOR_ARCHITECTURES}"
            )
        self.config: dict[str, Any] = {
            "image_resolution": tuple(image_resolution),
            "channels": tuple(channels),
            "hidden_dim": hidden_dim,
            "architecture": architecture,
            "target_mean": None if target_mean is None else tuple(target_mean),
        }
        # part of the config, not of the weights: the older checkpoints have none
        self.register_buffer(
            "_target_mean",
            th.tensor(target_mean or [0.0] * GOAL_POSE_DIM, dtype=th.float32),
            persistent=False,
        )
        width, height = image_resolution
        layers: list[nn.Module] = []
        in_channels = 3
        if architecture == "residual":
            in_channels = channels[0]
            layers += [
                nn.Conv2d(3, in_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(),
            ]
            for out_channels in channels[1:]:
                layers += [
                    _ResidualBlock(in_channels, in_channels, stride=1),
                    _ResidualBlock(in_channels, out_channels, stride=2),
                ]
                in_channels = out_channels
                width, height = (width + 1) // 2, (height + 1) // 2
            layers += [nn.Conv2d(in_channels, _RESIDUAL_MAP_CHANNELS, 1), nn.ReLU()]
            in_channels = _RESIDUAL_MAP_CHANNELS
        for out_channels in channels if architecture == "plain" else ():
            layers += [
                nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
            ]
            in_channels = out_channels
            width, height = (width + 1) // 2, (height + 1) // 2
        self.net = nn.Sequential(
            *layers,
            nn.Flatten(),
            nn.Linear(in_channels * width * height, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * GOAL_POSE_DIM),
        )

    def forward(self, images: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        """The means [N, 4] and log variances [N, 4] of the [N, 3, H, W] images in [0, 1]."""
        mean, log_var = self.net(images).split(GOAL_POSE_DIM, dim=-1)
        return mean + self._target_mean, log_var.clamp(_LOG_VAR_MIN, _LOG_VAR_MAX)

    def save(self, path: Path) -> None:
        th.save({"config": self.config, "model_state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: Path, device: th.device | str = "cpu") -> "GoalEstimator":
        """The estimator of `save()`, in the eval mode."""
        checkpoint = th.load(path, map_location=device, weights_only=True)
        estimator = cls(**checkpoint["config"])
        estimator.load_state_dict(checkpoint["model_state_dict"])
        return estimator.to(device).eval()


class GoalLatch:
    """The precision-weighted mean of the goal estimates since the episode's start, per env."""

    def __init__(self) -> None:
        self._weighted_sum: th.Tensor | None = None
        self._precision: th.Tensor | None = None

    def update(
        self, mean: th.Tensor, log_var: th.Tensor, episode_starts: th.Tensor
    ) -> th.Tensor:
        """[N, 4] the fused estimate after this step's; the envs in `episode_starts` [N] forget theirs."""
        precision = (-log_var).exp()
        weighted = precision * mean
        if self._weighted_sum is not None and self._weighted_sum.shape == mean.shape:
            keep = (~episode_starts.bool()).unsqueeze(-1).to(mean.dtype)
            weighted = weighted + keep * self._weighted_sum
            precision = precision + keep * self._precision
        self._weighted_sum, self._precision = weighted, precision
        return weighted / precision


class LatchedGoalPose:
    """The `goal_pose` state term (x, y [m], sin, cos of the yaw) from the scene camera's images."""

    def __init__(self, estimator: GoalEstimator):
        self._estimator = estimator.eval()
        self._latch = GoalLatch()

    @th.no_grad()
    def __call__(self, scene_images: th.Tensor, episode_starts: th.Tensor) -> th.Tensor:
        mean, log_var = self._estimator(scene_images)
        goal = self._latch.update(mean, log_var, episode_starts)
        return planar_pose(
            goal[:, :2] / LATENT_POSE_XY_SCALE, th.atan2(goal[:, 2], goal[:, 3])
        )

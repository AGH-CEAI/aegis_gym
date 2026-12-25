"""
Real scene camera frames with the goal marker moved: the red tee is removed from the image and drawn at
another goal, behind whatever hides the table (the arm, the cables, the tee). A recording with the marker glued at
one place gives images with many known goals, for the fine-tuning of the goal estimator.
"""

import math

import cv2
import numpy as np

from aegis_gym.config.types import SceneCameraCfg
from aegis_gym.envs.utils.camera_pose import pose_matrix
from aegis_gym.envs.utils.push_t_visibility import TEE_RECTANGLES

_SUPERSAMPLING = (
    32  # `fillPoly` draws the outline too: up to a pixel of the fine image too wide
)
_RED_MARGIN = 28  # [0-255] red above the other channels: a pixel touched by the marker
_RED_SOLID = 70  # ... a pixel of the marker alone
_TABLE_MAX_SATURATION = 0.18
_TABLE_MIN_BRIGHTNESS = 0.72  # of the table's in the frame


class GoalMarkerPaste:
    def __init__(
        self,
        camera: SceneCameraCfg,
        image_size: int,
        table_z: float,
        first_table_row: int,
    ):
        """`table_z` [m] the table top in the robot's frame, `first_table_row` the first image row of the table."""
        self._size = image_size
        transform = pose_matrix(camera.pos, camera.quat)
        self._rotation, self._position = transform[:3, :3], transform[:3, 3]
        self._focal = 0.5 * image_size / math.tan(math.radians(0.5 * camera.fov))
        self._table_z = table_z
        self._on_table = np.zeros((image_size, image_size), dtype=bool)
        self._on_table[first_table_row:] = True

    def draw_mask(self, goal: tuple[float, float, float]) -> np.ndarray:
        """[H, W] the share of each pixel covered by the marker at the `goal` (x, y [m], yaw [rad])."""
        size = self._size * _SUPERSAMPLING
        mask = np.zeros((size, size), dtype=np.uint8)
        x, y, yaw = goal
        turn = np.array(
            [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
        )
        for x_min, x_max, y_min, y_max in TEE_RECTANGLES:
            corners = np.array(
                [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
            )
            planar = corners @ turn.T + (x, y)
            points = np.column_stack([planar, np.full(4, self._table_z)])
            local = (points - self._position) @ self._rotation  # the optical frame
            pixels = 0.5 * self._size + self._focal * local[:, :2] / local[:, 2:]
            # `fillPoly` counts from the pixel centres, in 1/16 px
            fixed = np.round((pixels * _SUPERSAMPLING - 0.5) * 16).astype(np.int32)
            cv2.fillPoly(mask, [fixed], 255, shift=4)
        small = cv2.resize(mask, (self._size, self._size), interpolation=cv2.INTER_AREA)
        return small.astype(np.float32) / 255

    @staticmethod
    def marker_color(frames: np.ndarray) -> np.ndarray | None:
        """[3] the marker's median colour in the RGB `frames` [N, H, W, 3] uint8, None if it isn't seen."""
        pixels = frames.reshape(-1, 3).astype(np.float32)
        solid = pixels[_redness(pixels) > _RED_SOLID]
        return np.median(solid, axis=0) if len(solid) else None

    def remove(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """
        The RGB `frame` [H, W, 3] uint8 without the marker, [H, W] where the bare table is seen (1.0) and
        the table's brightness.
        """
        marker = (_redness(frame.astype(np.float32)) > _RED_MARGIN).astype(np.uint8)
        marker = cv2.dilate(marker, np.ones((3, 3), dtype=np.uint8))
        marker[~self._on_table] = 0
        clean = cv2.inpaint(frame, marker, 2, cv2.INPAINT_TELEA).astype(np.float32)
        brightness = clean.max(axis=-1)
        saturation = (brightness - clean.min(axis=-1)) / np.maximum(brightness, 1.0)
        table_brightness = float(
            max(np.percentile(brightness[self._on_table], 70), 1.0)
        )
        table = (saturation < _TABLE_MAX_SATURATION) & (
            brightness > _TABLE_MIN_BRIGHTNESS * table_brightness
        )
        table |= marker > 0
        return clean, (table & self._on_table).astype(np.float32), table_brightness

    def move(
        self, frame: np.ndarray, goal: tuple[float, float, float], color: np.ndarray
    ) -> np.ndarray:
        """The `frame` with the marker at the `goal` instead, in its `color` with the table's shading."""
        clean, table, table_brightness = self.remove(frame)
        cover = (self.draw_mask(goal) * table)[..., None]
        shading = (clean.max(axis=-1) / table_brightness).clip(0.5, 1.2)[..., None]
        moved = clean * (1.0 - cover) + color * shading * cover
        return moved.clip(0, 255).round().astype(np.uint8)


def _redness(pixels: np.ndarray) -> np.ndarray:
    return pixels[..., 0] - np.maximum(pixels[..., 1], pixels[..., 2])

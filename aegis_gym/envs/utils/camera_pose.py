import numpy as np

from aegis_gym.config.types import SceneCameraCfg

# optical frame (x right, y down, z forward) -> renderer's camera frame (x right, y up, z backward)
_OPTICAL_TO_RENDER = np.diag([1.0, -1.0, -1.0, 1.0])


def pose_matrix(pos, quat) -> np.ndarray:
    """[4, 4] of a position and a (w, x, y, z) quaternion."""
    w, x, y, z = np.asarray(quat, dtype=np.float64) / np.linalg.norm(quat)
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    T[:3, 3] = pos
    return T


def scene_camera_offset(
    cfg: SceneCameraCfg, link_pos: np.ndarray, link_quat: np.ndarray
) -> np.ndarray:
    """[4, 4] link -> camera offset that puts the renderer's camera at the calibrated pose `cfg`."""
    T_base_cam = pose_matrix(cfg.pos, cfg.quat) @ _OPTICAL_TO_RENDER
    return (np.linalg.inv(pose_matrix(link_pos, link_quat)) @ T_base_cam).astype(
        np.float32
    )

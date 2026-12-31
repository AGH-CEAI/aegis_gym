from types import SimpleNamespace

import numpy as np
import pytest
import torch as th

from aegis_gym.config.types import CameraName

pytest.importorskip("genesis")  # not installed in the CI
from aegis_gym.envs.scene.sim.genesis_scene import GenesisScene

NUM_ENVS = 6
SCENE, LEFT, RIGHT = (
    CameraName.CAMERA_SCENE,
    CameraName.CAMERA_TOOL_LEFT,
    CameraName.CAMERA_TOOL_RIGHT,
)


class FakeCamera:
    """Keeps the offset given to `attach()`, as the Genesis camera does."""

    def attach(self, _link, offset) -> None:
        self.offset = np.array(offset)

    def move_to_attach(self) -> None:
        pass


def _base_offset(x: float) -> np.ndarray:
    offset = np.eye(4, dtype=np.float32)
    offset[:3, :3] = np.diag([1.0, -1.0, -1.0])
    offset[0, 3] = x
    return offset


def _make_scene(enabled: bool = True) -> GenesisScene:
    """The scene with the cameras' state only (no simulator)."""
    scene = GenesisScene.__new__(GenesisScene)
    scene.num_envs = NUM_ENVS
    scene.manipulator = SimpleNamespace(get_robot_link=lambda link: link)
    scene._cameras = {name: FakeCamera() for name in (SCENE, LEFT, RIGHT)}
    scene._cfg_dr = SimpleNamespace(
        cameras_extrinsics=SimpleNamespace(
            enabled=enabled,
            scene_cam=SimpleNamespace(translation_std=0.0, rotation_std_deg=1.0),
            tool_cams=SimpleNamespace(translation_std=0.005, rotation_std_deg=2.0),
        )
    )
    scene._dr_cam_extrinsics_active = enabled
    scene._dr_cam_base_offsets = {
        SCENE: _base_offset(0.0),
        LEFT: _base_offset(0.1),
        RIGHT: _base_offset(0.2),
    }
    scene._reset_camera_offsets()
    scene._attach_cameras(offsets=scene._dr_cam_offsets)
    return scene


def _offsets(scene: GenesisScene) -> dict[CameraName, np.ndarray]:
    return {name: camera.offset.copy() for name, camera in scene._cameras.items()}


def test_each_env_gets_its_own_offset():
    np.random.seed(0)
    scene = _make_scene()
    scene._rand_cameras_extrinsics(th.arange(NUM_ENVS))
    for offset in _offsets(scene).values():
        assert offset.shape == (NUM_ENVS, 4, 4)
        assert len(np.unique(offset.reshape(NUM_ENVS, -1), axis=0)) == NUM_ENVS


def test_reset_of_some_envs_keeps_the_others():
    np.random.seed(0)
    scene = _make_scene()
    scene._rand_cameras_extrinsics(th.arange(NUM_ENVS))
    before = _offsets(scene)
    scene._rand_cameras_extrinsics(th.tensor([1, 4]))
    after = _offsets(scene)
    kept = [0, 2, 3, 5]
    for name in before:
        np.testing.assert_array_equal(after[name][kept], before[name][kept])
        for env in (1, 4):
            assert not np.allclose(after[name][env], before[name][env], atol=1e-6)


def test_no_envs_changes_nothing():
    scene = _make_scene()
    scene._rand_cameras_extrinsics(th.arange(NUM_ENVS))
    before = _offsets(scene)
    scene._rand_cameras_extrinsics(th.empty(0, dtype=th.long))
    for name, offset in _offsets(scene).items():
        np.testing.assert_array_equal(offset, before[name])


def test_disabled_keeps_the_nominal_offsets():
    scene = _make_scene(enabled=False)
    scene._rand_cameras_extrinsics(th.arange(NUM_ENVS))
    for name, offset in _offsets(scene).items():
        for env in range(NUM_ENVS):
            np.testing.assert_array_equal(offset[env], scene._dr_cam_base_offsets[name])


def test_reset_camera_offsets_restores_the_nominal_ones():
    scene = _make_scene()
    base = {name: o.copy() for name, o in scene._dr_cam_base_offsets.items()}
    scene._rand_cameras_extrinsics(th.arange(NUM_ENVS))
    scene._reset_camera_offsets()
    for name, offset in scene._dr_cam_offsets.items():
        np.testing.assert_array_equal(offset, np.repeat(base[name][None], NUM_ENVS, 0))


def test_perturbation_is_a_rigid_transform_with_the_given_spread():
    np.random.seed(0)
    T = GenesisScene._make_random_se3_perturbation(20000, 0.005, 2.0)
    R = T[:, :3, :3]
    np.testing.assert_allclose(
        R @ R.transpose(0, 2, 1), np.broadcast_to(np.eye(3), R.shape), atol=1e-5
    )
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-5)
    np.testing.assert_array_equal(T[:, 3], np.tile([0, 0, 0, 1], (len(T), 1)))
    assert T[:, :3, 3].std(axis=0) == pytest.approx([0.005] * 3, rel=0.05)
    # small angles: the antisymmetric part holds the angles around x, y, z
    angles = np.stack(
        [R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1
    )
    assert np.degrees(angles / 2).std(axis=0) == pytest.approx([2.0] * 3, rel=0.05)

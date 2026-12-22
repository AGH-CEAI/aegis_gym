import math

import pytest
import torch as th

from aegis_gym.envs.base_env import Modality
from aegis_gym.envs.push_t_env import PushTEnv

N = 3
DT = 0.04


def _env(prob: float, near_m: float = 0.07) -> PushTEnv:
    env = object.__new__(PushTEnv)
    env.num_envs = N
    env.device = th.device("cpu")
    env.policy_dt = DT
    env.tee_obs_mask_prob = prob
    env.tee_obs_mask_start_s = [1.0, 1.0]
    env.tee_obs_mask_len_s = [2.0, 2.0]
    env.tee_obs_mask_near_m = near_m
    env.mask_tee_obs = env.observe_tee_age = prob > 0.0
    env.episode_length_buf = th.zeros(N)
    env.tee_obs_mask_start = th.full((N,), float("inf"))
    env.tee_obs_mask_end = th.full((N,), float("inf"))
    env.tee_obs_masked = th.zeros(N, dtype=th.bool)
    env.tee_seen_centroid = th.zeros(N, 2)
    env.tee_seen_yaw = th.zeros(N)
    env.tee_seen_step = th.zeros(N)
    env._tcp_dist = th.full((N,), 1.0)
    env._tcp_to_tee_footprint_distance = lambda: env._tcp_dist
    return env


def _pose(x: float, yaw: float) -> tuple[th.Tensor, th.Tensor]:
    return th.tensor([[x, 0.0]] * N), th.full((N,), yaw)


def test_the_mask_windows_are_sampled_per_episode_with_the_probability():
    env = _env(prob=1.0)
    env._sample_tee_obs_masks(th.arange(N))
    assert th.equal(env.tee_obs_mask_start, th.full((N,), round(1.0 / DT)))
    assert th.equal(
        env.tee_obs_mask_end, th.full((N,), round(1.0 / DT) + round(2.0 / DT))
    )
    env = _env(prob=1e-9)
    env._sample_tee_obs_masks(th.arange(N))
    assert th.isinf(env.tee_obs_mask_start).all()


def test_inside_the_window_the_pose_is_the_last_seen_and_the_age_grows():
    env = _env(prob=1.0)
    env._sample_tee_obs_masks(th.arange(N))
    start = int(env.tee_obs_mask_start[0])
    env.episode_length_buf[:] = start - 1
    seen, yaw, age = env._update_tee_obs_mask(*_pose(0.1, 0.2))
    assert th.allclose(seen[:, 0], th.full((N,), 0.1)) and th.allclose(
        age, th.zeros(N, 1)
    )
    for k in range(3):
        env.episode_length_buf[:] = start + k
        seen, yaw, age = env._update_tee_obs_mask(*_pose(0.5, 1.0))
        assert th.allclose(seen[:, 0], th.full((N,), 0.1))
        assert th.allclose(yaw, th.full((N,), 0.2))
        assert th.allclose(age[:, 0], th.full((N,), (k + 1) * DT))
        assert env.tee_obs_masked.all()


def test_after_the_window_the_pose_is_current_again():
    env = _env(prob=1.0)
    env._sample_tee_obs_masks(th.arange(N))
    env.episode_length_buf[:] = env.tee_obs_mask_end[0]
    seen, _, age = env._update_tee_obs_mask(*_pose(0.5, 1.0))
    assert th.allclose(seen[:, 0], th.full((N,), 0.5)) and th.allclose(
        age, th.zeros(N, 1)
    )


def test_near_the_tee_the_pose_stays_current_inside_the_window():
    env = _env(prob=1.0)
    env._sample_tee_obs_masks(th.arange(N))
    env.episode_length_buf[:] = env.tee_obs_mask_start[0]
    env._tcp_dist = th.tensor([0.01, 1.0, 0.05])
    seen, _, age = env._update_tee_obs_mask(*_pose(0.5, 1.0))
    assert th.equal(env.tee_obs_masked, th.tensor([False, True, False]))
    assert th.allclose(seen[[0, 2], 0], th.full((2,), 0.5))
    assert age[1, 0] > 0 and age[0, 0] == 0


@pytest.mark.parametrize(
    ("prob", "age", "dim"), [(0.0, True, 10), (0.5, True, 11), (0.5, False, 10)]
)
def test_the_age_observation_is_appended_only_with_the_mask_on(
    prob: float, age: bool, dim: int
):
    env = _env(prob=prob)
    env.observe_tee_age = env.mask_tee_obs and age
    env.observe_reference = False
    env.observe_force = False
    env.goal_yaw = th.zeros(N)
    env.goal_pose = th.zeros(N, 7)
    env._tee_centroid = th.tensor([0.0, 0.0])
    env.extras = {"observations": {}}
    env._sample_tee_obs_masks(th.arange(N))
    tcp = th.zeros(N, 7)
    obj = th.zeros(N, 7)
    obj[:, 3] = 1.0  # identity quaternion (w, x, y, z)
    obs = env._build_agent_observations(
        {Modality.TCP_POSE: tcp, Modality.OBJECT_POSE: obj}
    )
    assert obs.shape[1] == dim
    assert env.extras["observations"]["critic"].shape == obs.shape
    assert math.isfinite(float(obs.sum()))

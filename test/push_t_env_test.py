import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch as th
from clearml.utilities.proxy_object import ProxyDictPreWrite

from aegis_gym.config.types import DomainRandomizationCfg, GoalPoseErrorCfg
from aegis_gym.envs import BaseEnv, PushTEnv, ReacherEnv
from aegis_gym.envs.base_env import Modality
from aegis_gym.envs.obs_history import ObsHistory

NUM_ENVS = 3
MAX_EPISODE_LENGTH = 5


class _Scene:
    def pre_step(self) -> None: ...

    def step(self) -> None: ...

    def shutdown(self) -> None: ...  # called by `BaseEnv.__del__()`


def _stepping_env(success: list[bool], off_table: list[bool]) -> PushTEnv:
    """
    The env with the simulation stubbed out: the tee's success and off table states are given,
    and `reset_idx()` only restarts the episode.
    """
    env = object.__new__(PushTEnv)
    env._scene = _Scene()
    env.device = th.device("cpu")
    env.num_envs = NUM_ENVS
    env.max_episode_length = MAX_EPISODE_LENGTH
    env.episode_length_buf = th.zeros(NUM_ENVS, dtype=th.long)
    env.success_thresh = 0.9
    env.terminate_on_success = True
    env.success_hold_steps = 0
    env.reward_functions, env.reward_scales, env.episode_sums = {}, {}, {}
    env.track_tee_contact = False
    env.action_squash, env.action_squash_beta = "clip", 5.0
    env.extras = {"observations": {}}
    env.manipulator = SimpleNamespace(ctrl_apply_vel_action=lambda *a, **kw: None)
    env._planar_action_to_tcp_twist = lambda actions: actions
    env._tee_projection_to_goal_intersection = lambda: th.tensor(success).float()
    env._tee_to_goal_pose_distance = lambda: th.zeros(NUM_ENVS)
    env._tcp_to_tee_footprint_distance = lambda: th.zeros(NUM_ENVS)
    env._is_tee_off_table = lambda: th.tensor(off_table)
    env.get_observations = lambda: None
    env.reset_calls = []

    def reset_idx(envs_idx: th.Tensor) -> None:
        env.reset_calls.append(envs_idx.tolist())
        env.extras["episode"] = {"success_rate": 1.0}
        env.episode_length_buf[envs_idx] = 0
        # as the env's reset, clears the buffers in place
        env.success_buf[envs_idx] = False
        env.tee_off_table_buf[envs_idx] = False
        env._is_tee_off_table = lambda: th.zeros(NUM_ENVS, dtype=th.bool)

    env.reset_idx = reset_idx
    return env


def test_push_t_step_reports_the_terminated_episodes():
    # env 0: times out, env 1: tee off the table, env 2: running
    env = _stepping_env(success=[False, False, False], off_table=[False, True, False])
    env.episode_length_buf[0] = MAX_EPISODE_LENGTH

    _, _, dones, extras = env._step(th.zeros(NUM_ENVS, 2))

    # The dones and time outs are of the ended episodes, not of the restarted ones
    assert dones.tolist() == [True, True, False]
    assert extras["time_outs"].tolist() == [1.0, 0.0, 0.0]
    assert extras["tee_off_table"].tolist() == [False, True, False]
    assert env.reset_calls == [[0, 1]]


def test_push_t_step_resets_a_success_once():
    env = _stepping_env(success=[True, False, False], off_table=[False, False, False])

    _, _, dones, extras = env._step(th.zeros(NUM_ENVS, 2))

    assert dones.tolist() == [True, False, False]
    # The flag of the ended episode, though the reset cleared the env's buffer
    assert extras["success"].tolist() == [True, False, False]
    assert env.reset_calls == [[0]]


def test_episode_metrics_are_of_the_resets_of_the_step_only():
    env = _stepping_env(success=[True, False, False], off_table=[False, False, False])

    *_, extras = env.step(th.zeros(NUM_ENVS, 2))
    assert extras["episode"] == {"success_rate": 1.0}

    # no reset on the next step, the rsl_rl logger would count the earlier metrics again
    env._tee_projection_to_goal_intersection = lambda: th.zeros(NUM_ENVS)
    *_, extras = env.step(th.zeros(NUM_ENVS, 2))
    assert env.reset_calls == [[0]]
    assert "episode" not in extras


@pytest.mark.parametrize("env_cls", [PushTEnv, ReacherEnv])
@pytest.mark.parametrize("read_only", [False, True])
def test_reward_scales_are_scaled_copies(env_cls: type, read_only: bool):
    given = {"a": 10.0, "b": 1.0}
    # The connected config under the ClearML agent ignores the writes
    config_scales = (
        ProxyDictPreWrite(False, False, **given) if read_only else dict(given)
    )
    env = object.__new__(env_cls)
    env._scene = None  # checked by `BaseEnv.__del__()`
    env.device, env.num_envs = th.device("cpu"), NUM_ENVS
    env.ctrl_dt, env.sim_substeps = 0.004, 10
    env.reward_scales = config_scales
    env._reward_a = env._reward_b = lambda: th.zeros(NUM_ENVS)

    env._init_reward_functions()

    assert env.reward_scales == pytest.approx({"a": 0.4, "b": 0.04})
    assert dict(config_scales) == given


def test_push_t_reset_reports_the_ended_episodes_metrics():
    env = object.__new__(PushTEnv)
    env._scene = _Scene()
    env.device, env.num_envs = th.device("cpu"), NUM_ENVS
    env._cfg_env = SimpleNamespace(episode_length_s=30.0)
    env.episode_length_buf = th.zeros(NUM_ENVS, dtype=th.long)
    env.manipulator = MagicMock()
    env.object = MagicMock()
    env.tcp_start_pose = th.zeros(NUM_ENVS, 7)
    env._sample_tcp_start_poses = lambda tee_pose, seeded: th.zeros(len(tee_pose), 7)
    env.goal_rand_enabled = False
    env._is_domain_randomized = lambda: False
    env._cfg_dr = DomainRandomizationCfg()
    env.goal_pose_error = th.ones(NUM_ENVS, 3)
    env._get_random_tee_pose = lambda num_reset, seeds: th.zeros(num_reset, 7)
    env._tee_to_goal_pose_distance = lambda: th.zeros(NUM_ENVS)
    env._tcp_to_tee_footprint_distance = lambda: th.zeros(NUM_ENVS)
    env.last_pose_dist, env.last_tcp_dist = th.zeros(NUM_ENVS), th.zeros(NUM_ENVS)
    env.episode_sums, env.extras = {}, {}
    env.track_tee_contact = False
    # the last step of the ended episodes (envs 0 and 1)
    env.success_hold_steps = 0
    env.success_buf = th.tensor([True, False, False])
    env.tee_off_table_buf = th.tensor([False, True, False])
    env.intersection_ratio = th.tensor([0.95, 0.15, 0.5])
    env.pose_dist = th.tensor([0.01, 0.2, 0.1])

    env.reset_idx(th.tensor([0, 1]))

    # per ended episode, the rsl_rl logger averages them over all the episodes of the iteration
    expected = {
        "success_rate": [1.0, 0.0],
        "tee_off_table_rate": [0.0, 1.0],
        "final_coverage": [0.95, 0.15],
        "final_pose_dist_cm": [1.0, 20.0],
    }
    episode = env.extras["episode"]
    assert episode.keys() == expected.keys()
    for key, values in expected.items():
        assert episode[key].tolist() == pytest.approx(values), key


def test_push_t_randomized_goals_stay_on_the_table():
    num = 2000
    env = object.__new__(PushTEnv)
    env._scene = _Scene()
    env.device = th.device("cpu")
    env.goal_offset_xy, env.goal_z_rot = [0.47, 0.0], 0.0
    env.goal_rand_x, env.goal_rand_y = [-0.05, 0.05], [-0.1, 0.1]
    env.goal_rand_z_rot = [-th.pi, th.pi]
    env.goal_table_margin = 0.01
    env.table_x, env.table_y = (0.32, 0.87), (-0.42, 0.42)
    env.goal_yaw, env.goal_pose = th.zeros(num), th.zeros(num, 7)
    env._build_goal_transform = lambda envs_idx: None
    env.goal_marker = MagicMock()

    env._randomize_goal(envs_idx=th.arange(num), seeds=list(range(num)))

    extent_min, extent_max = env._tee_footprint_extent(env.goal_yaw)
    footprint_min = env.goal_pose[:, :2] + extent_min
    footprint_max = env.goal_pose[:, :2] + extent_max
    assert footprint_min[:, 0].min() >= 0.32 + 0.01 - 1e-6
    assert footprint_max[:, 0].max() <= 0.87 - 0.01 + 1e-6
    assert footprint_min[:, 1].min() >= -0.42 + 0.01 - 1e-6
    assert footprint_max[:, 1].max() <= 0.42 - 0.01 + 1e-6
    # a subset of the configured ranges, so the teachers trained on them stay in distribution
    assert env.goal_pose[:, 0].min() >= 0.42 and env.goal_pose[:, 0].max() <= 0.52
    assert env.goal_pose[:, 1].abs().max() <= 0.1


def _state_obs_env(env_cls: type = PushTEnv) -> BaseEnv:
    """The env with its state terms on stubbed TCP, tee (90 deg about z) and goal poses."""
    env = object.__new__(env_cls)
    cfg = SimpleNamespace(
        env_cfg=SimpleNamespace(num_envs=NUM_ENVS),
        dr_cfg=None,
        get_device=lambda: th.device("cpu"),
    )
    BaseEnv.__init__(env, scene=_Scene(), cfg=cfg)
    tcp = th.zeros(NUM_ENVS, 7)
    tcp[:, :3] = th.tensor([0.5, 0.1, 0.2])
    reference = tcp.clone()
    reference[:, :2] += th.tensor([0.01, -0.02])
    tee = th.zeros(NUM_ENVS, 7)
    tee[:, :2] = th.tensor([0.4, 0.1])
    tee[:, 3] = math.cos(math.pi / 4)  # wxyz
    tee[:, 6] = math.sin(math.pi / 4)
    env._observation_fns = {
        Modality.TCP_POSE: lambda: tcp,
        Modality.OBJECT_POSE: lambda: tee,
    }
    env.manipulator = SimpleNamespace(get_tcp_reference=lambda: reference)
    env.goal_pose = th.zeros(NUM_ENVS, 7)
    env.goal_pose[:, 0] = 0.47
    env.goal_yaw = th.zeros(NUM_ENVS)
    env.goal_pose_error = th.zeros(NUM_ENVS, 3)
    env.get_observations = lambda: {"policy": th.full((NUM_ENVS, 3), 7.0)}
    return env


def test_state_obs_concatenates_the_named_terms():
    env = _state_obs_env()

    state = env.get_state_obs(["tcp_pose", "reference_offset", "teacher_obs"])

    assert state.shape == (NUM_ENVS, 7 + 2 + 3)
    assert state[0, :3].tolist() == pytest.approx([0.5, 0.1, 0.2])
    assert state[0, 7:9].tolist() == pytest.approx([0.01, -0.02])
    assert state[0, 9:].tolist() == [7.0, 7.0, 7.0]


def test_push_t_tee_and_goal_state_obs_are_planar():
    state = _state_obs_env().get_state_obs(["tee_pose", "goal_pose"])

    assert state[0].tolist() == pytest.approx(
        [0.4, 0.1, 1.0, 0.0, 0.47, 0.0, 0.0, 1.0], abs=1e-6
    )


def test_state_obs_rejects_the_unknown_names_and_allows_none():
    env = _state_obs_env(ReacherEnv)

    assert env.available_state_obs == {"tcp_pose", "teacher_obs"}
    with pytest.raises(ValueError, match="Unknown state_obs.*ReacherEnv"):
        env.get_state_obs(["tcp_pose", "tee_pose"])
    assert env.get_state_obs([]).shape == (NUM_ENVS, 0)


class _UnseededReacherEnv(ReacherEnv):
    _reset_idx_seeded = BaseEnv._reset_idx_seeded


@pytest.mark.parametrize(
    ("env_cls", "supported"),
    [(PushTEnv, True), (ReacherEnv, True), (_UnseededReacherEnv, False)],
)
def test_envs_report_the_seeded_reset_support(env_cls: type, supported: bool):
    env = object.__new__(env_cls)
    env._scene = _Scene()

    assert env.supports_seeded_reset is supported


def test_push_t_contact_force_is_the_world_xy_force_scaled():
    env = _state_obs_env()
    tcp = th.zeros(NUM_ENVS, 7)
    tcp[:, 3] = math.cos(math.pi / 4)  # wxyz, the sensor frame 90 deg about z
    tcp[:, 6] = math.sin(math.pi / 4)
    wrench = th.zeros(NUM_ENVS, 6)
    wrench[:, :3] = th.tensor([10.0, 0.0, 3.0])
    env._observation_fns[Modality.TCP_POSE] = lambda: tcp
    env.manipulator.get_ft_wrench = lambda: wrench
    env.force_obs_scale = 0.002

    state = env.get_state_obs(["contact_force"])

    assert state.shape == (NUM_ENVS, 2)
    assert state[0].tolist() == pytest.approx([0.0, 0.02], abs=1e-6)


def test_push_t_force_and_action_histories_are_state_terms():
    env = _state_obs_env()
    env._force_history = ObsHistory(4)
    env._action_history = ObsHistory(3, start_from_zero=True)
    env._observe_contact_force = lambda: th.full((NUM_ENVS, 2), 0.5)
    env.actions = th.ones(NUM_ENVS, 2)

    state = env.get_state_obs(["contact_force_history", "action_history"])

    assert state.shape == (NUM_ENVS, 2 * 4 + 2 * 3)
    assert state[0].tolist() == [0.5] * 8 + [0.0] * 6


def test_push_t_tee_contact_is_a_column_of_the_robot_touching_the_tee():
    env = _state_obs_env()
    env.object = object()
    touching = th.tensor([True, False, True])
    env.manipulator.get_contacts_with = lambda obj: (
        touching if obj is env.object else None
    )

    state = env.get_state_obs(["tee_contact"])

    assert state.tolist() == [[1.0], [0.0], [1.0]]


def _tcp_start_env(prob: float) -> PushTEnv:
    env = object.__new__(PushTEnv)
    env._scene = _Scene()
    env.device = th.device("cpu")
    env.tcp_start_xy, env.tcp_height, env.tcp_quat = (
        [0.2, 0.0],
        0.05,
        [0.0, 1.0, 0.0, 0.0],
    )
    env.tcp_start_rand_prob = prob
    env.tcp_start_rand_x, env.tcp_start_rand_y = [0.38, 0.56], [-0.1, 0.1]
    env.tcp_start_rand_min_tee_dist = 0.04
    return env


def _tees(num: int, x: float, y: float) -> th.Tensor:
    tee = th.zeros(num, 7)
    tee[:, 0], tee[:, 1], tee[:, 3] = x, y, 1.0  # yaw 0 (wxyz)
    return tee


def test_the_tcp_start_is_randomized_away_from_the_tee_in_training_only():
    num = 2000
    env = _tcp_start_env(prob=0.5)
    far = env._sample_tcp_start_poses(_tees(num, 0.8, 0.3), seeded=False)
    moved = (far[:, :2] != th.tensor([0.2, 0.0])).any(dim=-1)
    assert 0.45 < moved.float().mean() < 0.55
    assert far[moved, 0].min() >= 0.38 and far[moved, 0].max() <= 0.56
    assert far[moved, 1].abs().max() <= 0.1
    assert (far[:, 2:] == th.tensor([0.05, 0.0, 1.0, 0.0, 0.0])).all()

    # a tee in the middle of the range: the starts on its footprint fall back to the default
    near = env._sample_tcp_start_poses(_tees(num, 0.47, 0.0), seeded=False)
    moved = (near[:, :2] != th.tensor([0.2, 0.0])).any(dim=-1)
    dist = env._xy_to_tee_footprint_distance(near[:, :2], _tees(num, 0.47, 0.0))
    assert moved.any() and (dist[moved] >= 0.04).all()

    seeded = env._sample_tcp_start_poses(_tees(num, 0.8, 0.3), seeded=True)
    assert (seeded[:, :2] == th.tensor([0.2, 0.0])).all()
    off = _tcp_start_env(prob=0.0)._sample_tcp_start_poses(
        _tees(4, 0.8, 0.3), seeded=False
    )
    assert (off[:, :2] == th.tensor([0.2, 0.0])).all()


def test_the_action_rate_reward_is_the_action_change_from_the_second_step_on():
    env = _stepping_env(success=[False] * NUM_ENVS, off_table=[False] * NUM_ENVS)
    env.reward_functions = {"action_rate": env._reward_action_rate}
    env.reward_scales = {"action_rate": -1.0}
    env.episode_sums = {"action_rate": th.zeros(NUM_ENVS)}
    env.last_actions = th.zeros(NUM_ENVS, 2)
    first = th.tensor([[1.0, 0.0], [0.5, 0.5], [-1.0, 1.0]])
    # clipped to the env's [-1, 1] before the change is taken
    second = th.tensor([[-1.0, 0.0], [0.5, 0.5], [-2.0, 0.0]])

    _, reward, *_ = env._step(first)
    # the episode's first step: no previous action, though the actions are large
    assert reward.tolist() == [0.0, 0.0, 0.0]

    _, reward, *_ = env._step(second)
    assert reward.tolist() == pytest.approx([-4.0, 0.0, -1.0])
    assert env.last_actions.tolist() == [[-1.0, 0.0], [0.5, 0.5], [-1.0, 0.0]]


def test_the_action_rate_reward_is_off_by_default():
    assert (
        PushTEnv.get_default_env_specific_dict()["reward_scales"]["action_rate"] == 0.0
    )


def _contact_env(contacts: list[list[bool]], productive: bool = False) -> PushTEnv:
    """The stepping env with the contact rewards on, the robot touching the tee as given per step."""
    env = _stepping_env(success=[False] * NUM_ENVS, off_table=[False] * NUM_ENVS)
    env.track_tee_contact, env.tee_contact_productive = True, productive
    env.object = object()
    steps = iter(contacts)
    env.manipulator.get_contacts_with = lambda obj: th.tensor(next(steps))
    env.tee_contact = th.zeros(NUM_ENVS, dtype=th.bool)
    env.last_tee_contact = th.zeros(NUM_ENVS, dtype=th.bool)
    env.tee_contact_steps, env.tee_contact_breaks = (
        th.zeros(NUM_ENVS),
        th.zeros(NUM_ENVS),
    )
    env.tee_contact_run = th.zeros(NUM_ENVS)
    env.tee_contact_since_raw = th.zeros(NUM_ENVS)
    env.tee_contact_segment = th.zeros(NUM_ENVS)
    env.tee_contact_dwell_penalty = th.zeros(NUM_ENVS)
    env.tee_contact_dwell_steps, env.tee_contact_gap_steps = 10, 0
    env.tee_contact_gap_m = 0.015
    return env


def _with_rewards(env: PushTEnv, scales: dict[str, float]) -> PushTEnv:
    env.reward_scales = scales
    env.reward_functions = {name: getattr(env, "_reward_" + name) for name in scales}
    env.episode_sums = {name: th.zeros(NUM_ENVS) for name in scales}
    return env


def test_the_tee_contact_reward_is_paid_per_step_of_contact():
    env = _with_rewards(
        _contact_env([[True, False, True], [True, True, False]]), {"tee_contact": 2.0}
    )

    rewards = [env._step(th.zeros(NUM_ENVS, 2))[1].tolist() for _ in range(2)]

    assert rewards == [[2.0, 0.0, 2.0], [2.0, 2.0, 0.0]]
    assert env.tee_contact_steps.tolist() == [2.0, 1.0, 1.0]


def test_the_tee_contact_reward_isnt_paid_with_the_tee_at_the_goal():
    env = _with_rewards(_contact_env([[True, True, True]]), {"tee_contact": 1.0})
    env.terminate_on_success = False
    env._tee_projection_to_goal_intersection = lambda: th.tensor([1.0, 0.0, 0.0])

    _, reward, *_ = env._step(th.zeros(NUM_ENVS, 2))

    assert reward.tolist() == [0.0, 1.0, 1.0]


def test_the_productive_tee_contact_is_paid_only_while_the_tee_gets_closer_to_the_goal():
    env = _with_rewards(
        _contact_env([[True, True, False]], productive=True), {"tee_contact": 1.0}
    )
    env.last_pose_dist = th.tensor([0.10, 0.10, 0.10])
    env._tee_to_goal_pose_distance = lambda: th.tensor([0.09, 0.11, 0.09])

    _, reward, *_ = env._step(th.zeros(NUM_ENVS, 2))

    # env 1 pushes the tee away, env 2 gets closer without the contact
    assert reward.tolist() == [1.0, 0.0, 0.0]


def test_the_tee_contact_break_is_the_contact_lost_from_the_second_step_on():
    # step 1: env 0 touches; step 2: env 0 loses it, env 1 touches; step 3: env 1 loses it
    contacts = [[True, False, False], [False, True, False], [False, False, False]]
    env = _with_rewards(_contact_env(contacts), {"tee_contact_break": -1.0})

    rewards = [env._step(th.zeros(NUM_ENVS, 2))[1].tolist() for _ in range(3)]

    assert rewards == [[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
    assert env.tee_contact_breaks.tolist() == [1.0, 1.0, 0.0]


def test_the_contact_rewards_are_off_by_default():
    defaults = PushTEnv.get_default_env_specific_dict()
    assert defaults["reward_scales"]["tee_contact"] == 0.0
    assert defaults["reward_scales"]["tee_contact_break"] == 0.0
    assert defaults["tee_contact_productive"] is False
    assert defaults["log_tee_contact"] is False


def test_the_contact_rewards_are_zero_without_the_sim_contacts():
    # e.g. a student on the real robot under its teacher's config: the manipulator has no contact query
    env = _with_rewards(
        _contact_env([]), {"tee_contact": 1.0, "tee_contact_break": -1.0}
    )
    del env.manipulator.get_contacts_with

    _, reward, *_ = env._step(th.zeros(NUM_ENVS, 2))

    assert reward.tolist() == [0.0, 0.0, 0.0]


def _l2_env(
    tcp_dist: list[float], near: float = 0.05, far: float | None = 0.10
) -> PushTEnv:
    env = _with_rewards(
        _stepping_env(success=[False] * NUM_ENVS, off_table=[False] * NUM_ENVS),
        {"action_l2": -1.0},
    )
    env.action_l2_near_m, env.action_l2_far_m = near, far
    env._tcp_to_tee_footprint_distance = lambda: th.tensor(tcp_dist)
    return env


def test_the_action_l2_cost_is_full_near_the_tee_and_off_far_from_it():
    # env 0: at the tee, env 1: halfway between near and far, env 2: beyond far
    env = _l2_env([0.0, 0.075, 0.3])
    # clipped to [-1, 1] first: ||a||^2 = 2 for all three
    actions = th.tensor([[1.0, 1.0], [-1.0, 1.0], [3.0, -1.0]])

    _, reward, *_ = env._step(actions)

    assert reward.tolist() == pytest.approx([-2.0, -1.0, 0.0])


def test_the_action_l2_cost_without_far_is_global():
    env = _l2_env([0.0, 0.075, 0.3], far=None)

    _, reward, *_ = env._step(th.tensor([[0.5, 0.0], [0.0, 1.0], [1.0, 0.0]]))

    assert reward.tolist() == pytest.approx([-0.25, -1.0, -1.0])


def test_the_action_l2_cost_is_off_by_default():
    defaults = PushTEnv.get_default_env_specific_dict()
    assert defaults["reward_scales"]["action_l2"] == 0.0
    assert (defaults["action_l2_near_m"], defaults["action_l2_far_m"]) == (0.05, 0.10)


def test_the_tee_contact_streak_grows_with_the_uninterrupted_contact_while_the_tee_gets_closer():
    # per step (rows) and env (columns); env 0: 3 contact steps, env 1: contact, break, contact,
    # env 2: contact while the tee gets farther from the goal
    contacts = [[True, True, True], [True, False, True], [True, True, True]]
    env = _with_rewards(_contact_env(contacts), {"tee_contact_streak": 1.0})
    env.tee_contact_streak_steps = 2
    dists = iter(
        [
            th.tensor([0.09, 0.09, 0.11]),
            th.tensor([0.08, 0.08, 0.12]),
            th.tensor([0.07, 0.07, 0.13]),
        ]
    )
    env._tee_to_goal_pose_distance = lambda: next(dists)
    env.last_pose_dist = th.tensor([0.10, 0.10, 0.10])

    rewards = [env._step(th.zeros(NUM_ENVS, 2))[1].tolist() for _ in range(3)]

    # the ramp min(k, 2) / 2: env 1 restarts after its break, env 2 is never paid
    assert rewards == [[0.5, 0.5, 0.0], [1.0, 0.0, 0.0], [1.0, 0.5, 0.0]]


def test_the_tee_contact_streak_is_off_by_default():
    defaults = PushTEnv.get_default_env_specific_dict()
    assert defaults["reward_scales"]["tee_contact_streak"] == 0.0
    assert defaults["tee_contact_streak_steps"] == 10


def test_the_contact_filter_bridges_short_gaps_near_the_tee_only():
    # env 0: a 1-step gap at the tee edge (bridged), env 1: a 1-step gap 5 cm away (not bridged),
    # env 2: a 3-step gap at the edge, longer than the 2 bridged steps
    contacts = [
        [True, True, True],
        [False, False, False],
        [True, True, False],
        [True, True, False],
        [True, True, True],
    ]
    env = _with_rewards(_contact_env(contacts), {"tee_contact_dwell": -1.0})
    env.tee_contact_gap_steps = 2
    env._tcp_to_tee_footprint_distance = lambda: th.tensor([0.012, 0.05, 0.012])

    seen = []
    for _ in range(5):
        env._step(th.zeros(NUM_ENVS, 2))
        seen.append(env.tee_contact.tolist())

    assert seen == [
        [True, True, True],
        [True, False, True],
        [True, True, True],
        [True, True, False],
        [True, True, True],
    ]


def test_the_contact_dwell_penalizes_the_short_segments_of_either_state():
    # env 0: contact through, env 1: 2 steps of contact then a long gap, env 2: a 1-step retreat
    contacts = [
        [True, True, True],
        [True, True, False],
        [True, False, True],
        [True, False, True],
        [True, False, True],
    ]
    env = _with_rewards(_contact_env(contacts), {"tee_contact_dwell": -1.0})
    env.tee_contact_dwell_steps = 4

    rewards = [env._step(th.zeros(NUM_ENVS, 2))[1].tolist() for _ in range(5)]

    # env 1: its 2-step touch ends (1 - 2/4); env 2: its 1-step touch ends, then its 1-step retreat (1 - 1/4 each);
    # the episode's first step never counts
    assert rewards == [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, -0.75],
        [0.0, -0.5, -0.75],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]


def test_the_contact_hysteresis_is_off_by_default():
    defaults = PushTEnv.get_default_env_specific_dict()
    assert defaults["reward_scales"]["tee_contact_dwell"] == 0.0
    assert (defaults["tee_contact_gap_steps"], defaults["tee_contact_dwell_steps"]) == (
        0,
        10,
    )


def test_goal_pose_error_is_the_students_only_and_constant_in_an_episode():
    n = 2000
    env = object.__new__(PushTEnv)
    env._scene, env.device, env.num_envs = _Scene(), th.device("cpu"), n
    env.goal_pose = th.tensor([[0.47, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]).repeat(n, 1)
    env.goal_yaw = th.zeros(n)
    env.goal_pose_error = th.zeros(n, 3)
    env._cfg_dr = DomainRandomizationCfg(
        goal_pose_error=GoalPoseErrorCfg(
            enabled=True, position_std=0.006, yaw_std_deg=2.5
        )
    )
    everyone = th.arange(n)
    env._draw_goal_pose_error(everyone, randomize=True)
    seen = env._observe_planar_goal_pose()
    assert (seen[:, 0] - 0.47).std().item() == pytest.approx(0.006, rel=0.1)
    yaw = th.rad2deg(th.atan2(seen[:, 2], seen[:, 3]))
    assert yaw.std().item() == pytest.approx(2.5, rel=0.1)
    assert th.equal(seen, env._observe_planar_goal_pose())
    assert (env.goal_pose[:, 0] == env.goal_pose[0, 0]).all()
    # only the reset envs draw anew; none in the seeded (evaluation) episodes
    env._draw_goal_pose_error(th.arange(10), randomize=False)
    again = env._observe_planar_goal_pose()
    assert th.allclose(again[:10, :2], th.tensor([0.47, 0.0]))
    assert th.equal(again[10:], seen[10:])


def _holding_env(hold_steps: int) -> PushTEnv:
    env = _stepping_env(success=[False] * NUM_ENVS, off_table=[False] * NUM_ENVS)
    env.max_episode_length = 100
    env.policy_dt = 0.04
    env.success_hold_steps = hold_steps
    env.goal_held_steps = th.zeros(NUM_ENVS)
    env.last_goal_held_steps = th.zeros(NUM_ENVS)
    env.goal_reached = th.zeros(NUM_ENVS, dtype=th.bool)
    env.reward_functions = {
        "goal_hold": env._reward_goal_hold,
        "goal_action_l2": env._reward_goal_action_l2,
    }
    env.reward_scales = {"goal_hold": env.policy_dt, "goal_action_l2": -1.0}
    env.episode_sums = {name: th.zeros(NUM_ENVS) for name in env.reward_scales}
    return env


def _hold_steps(env: PushTEnv, at_goal: list[list[bool]], action: float = 0.0) -> list:
    """The reward and the ended episodes of every step, the tee at the goal as given."""
    steps = []
    for tee in at_goal:
        env._tee_projection_to_goal_intersection = lambda tee=tee: th.tensor(
            tee
        ).float()
        _, reward, dones, extras = env._step(th.full((NUM_ENVS, 2), action))
        steps.append((reward.tolist(), dones.tolist(), extras["success"].tolist()))
    return steps


def test_the_success_needs_the_tee_at_the_goal_for_the_whole_hold():
    env = _holding_env(hold_steps=3)
    # env 0 stays, env 1 leaves the goal once, env 2 never reaches it
    steps = _hold_steps(
        env,
        [[True, True, False], [True, False, False], [True, True, False]],
    )
    assert [s[2] for s in steps] == [[False] * 3, [False] * 3, [True, False, False]]
    assert [s[1] for s in steps] == [[False] * 3, [False] * 3, [True, False, False]]
    assert env.goal_reached[1:].tolist() == [True, False]


def test_the_hold_reward_sums_up_to_one_and_is_lost_when_the_tee_leaves():
    env = _holding_env(hold_steps=4)
    rewards = [
        s[0]
        for s in _hold_steps(
            env,
            [
                [True, True, False],
                [True, True, False],
                [True, False, False],
                [True, False, False],
            ],
        )
    ]
    total = th.tensor(rewards).sum(dim=0)
    assert total.tolist() == pytest.approx([1.0, 0.0, 0.0])
    assert rewards[2][1] == pytest.approx(-0.5)


def test_the_braking_cost_only_with_the_tee_at_the_goal():
    env = _holding_env(hold_steps=10)
    ((reward, _, _),) = _hold_steps(env, [[True, False, False]], action=0.5)
    # +0.1 of the hold, -(0.5^2 + 0.5^2) of the action
    assert reward == pytest.approx([0.1 - 0.5, 0.0, 0.0])


def test_without_the_hold_reaching_the_goal_is_a_success():
    env = _holding_env(hold_steps=0)
    ((reward, dones, success),) = _hold_steps(env, [[True, False, False]])
    assert reward == [0.0, 0.0, 0.0]
    assert dones == success == [True, False, False]

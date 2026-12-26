import math

import pytest
import torch as th

from aegis_gym.config.types import Modality
from aegis_gym.runners.goal_estimator import (
    GoalEstimator,
    GoalLatch,
    goal_errors,
    goal_estimation_loss,
    goal_target,
)
from aegis_gym.runners.policy_preview import make_visual_bc_policy

NUM_ENVS = 3


def _starts(*values: bool) -> th.Tensor:
    return th.tensor(values)


def test_target_and_errors():
    goals = th.tensor([[0.47, -0.1, math.pi / 2], [0.4, 0.0, -math.pi + 0.01]])
    target = goal_target(goals)
    assert th.allclose(target[0], th.tensor([4.7, -1.0, 1.0, 0.0]), atol=1e-6)
    other = goal_target(goals + th.tensor([[0.003, 0.004, 0.1], [0.0, 0.0, -0.02]]))
    position, yaw = goal_errors(other, target)
    assert th.allclose(position, th.tensor([0.005, 0.0]), atol=1e-6)
    # the second one across +-180 deg
    assert th.allclose(yaw, th.tensor([0.1, 0.02]), atol=1e-5)


def test_latch_ignores_uncertain_images():
    latch = GoalLatch()
    goal = th.tensor([[4.7, 0.0, 0.0, 1.0]]).expand(NUM_ENVS, -1)
    sure, unsure = th.full((NUM_ENVS, 4), -6.0), th.full((NUM_ENVS, 4), 3.0)
    none = _starts(False, False, False)
    latch.update(goal, sure, _starts(True, True, True))
    for _ in range(50):  # the goal hidden: wrong and uncertain estimates
        estimate = latch.update(goal + 3.0, unsure, none)
    assert (estimate - goal).abs().max() < 0.03 * 3.0


def test_latch_averages_the_noise():
    generator = th.Generator().manual_seed(0)
    goal = th.tensor([[4.7, 0.5, 0.0, 1.0]]).expand(500, -1)
    latch, log_var = GoalLatch(), th.full((500, 4), math.log(0.1**2))
    starts = th.zeros(500, dtype=th.bool)
    for _ in range(100):
        noisy = goal + 0.1 * th.randn(goal.shape, generator=generator)
        estimate = latch.update(noisy, log_var, starts)
    assert (estimate - goal).std() == pytest.approx(0.01, rel=0.1)


def test_latch_restarts_only_the_new_episodes():
    latch, log_var = GoalLatch(), th.zeros(NUM_ENVS, 4)
    first, second = th.zeros(NUM_ENVS, 4), th.ones(NUM_ENVS, 4)
    latch.update(first, log_var, _starts(True, True, True))
    estimate = latch.update(second, log_var, _starts(False, True, False))
    assert th.allclose(estimate[:, 0], th.tensor([0.5, 1.0, 0.5]))


def test_estimator_saves_and_loads(tmp_path):
    estimator = GoalEstimator(image_resolution=(32, 48), channels=(4, 8), hidden_dim=16)
    estimator(th.rand(8, 3, 48, 32))  # moves the running statistics
    estimator.eval().save(tmp_path / "estimator.pt")
    images = th.rand(NUM_ENVS, 3, 48, 32)
    loaded = GoalEstimator.load(tmp_path / "estimator.pt")
    for expected, value in zip(estimator(images), loaded(images), strict=True):
        assert value.shape == (NUM_ENVS, 4)
        assert th.equal(expected, value)


def test_residual_estimator_adds_its_target_mean_and_reloads(tmp_path):
    images, mean = th.rand(3, 3, 32, 48), (4.7, 0.1, 0.0, 0.5)
    settings = {"image_resolution": (48, 32), "channels": (4, 8, 8), "hidden_dim": 16}
    th.manual_seed(0)
    centred = GoalEstimator(**settings, architecture="residual", target_mean=mean)
    th.manual_seed(0)
    plain_output = GoalEstimator(**settings, architecture="residual").eval()(images)[0]
    centred.eval()
    assert th.allclose(centred(images)[0], plain_output + th.tensor(mean), atol=1e-6)
    centred.save(tmp_path / "estimator.pt")
    loaded = GoalEstimator.load(tmp_path / "estimator.pt")
    assert loaded.config == centred.config
    for a, b in zip(loaded(images), centred(images)):
        assert th.equal(a, b)
    with pytest.raises(ValueError, match="architecture"):
        GoalEstimator(architecture="transformer")


def test_a_checkpoint_from_before_the_architectures_loads(tmp_path):
    estimator = GoalEstimator(image_resolution=(16, 16), channels=(4, 8)).eval()
    old = {"image_resolution": (16, 16), "channels": (4, 8), "hidden_dim": 512}
    state = {"config": old, "model_state_dict": estimator.state_dict()}
    th.save(state, tmp_path / "old.pt")
    image = th.rand(2, 3, 16, 16)
    loaded = GoalEstimator.load(tmp_path / "old.pt")
    assert th.equal(loaded(image)[0], estimator(image)[0])


def test_loss_learns_the_goal_and_the_uncertainty():
    th.manual_seed(0)
    images = th.rand(256, 3, 16, 16)
    images[:128] *= 0.05  # dark: the target is noise there
    target = th.zeros(256, 4)
    target[:128] = th.randn(128, 4)
    target[128:, 0] = 5 * images[128:, 0].mean(dim=(1, 2))
    estimator = GoalEstimator(image_resolution=(16, 16), channels=(8, 16))
    optimizer = th.optim.Adam(estimator.parameters(), lr=1e-3)
    for _ in range(60):
        loss = goal_estimation_loss(*estimator(images), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    _, log_var = estimator.eval()(images)
    assert log_var[:128].mean() > log_var[128:].mean() + 1.0


class _GoalInImage(GoalEstimator):
    """The goal's mean is the image's mean per channel (x, y) and yaw 0."""

    def forward(self, images):
        mean = th.zeros(len(images), 4)
        mean[:, :2] = images.mean(dim=(2, 3))[:, :2] * 10
        mean[:, 3] = 1.0
        return mean, th.zeros(len(images), 4)


class _Env:
    device = th.device("cpu")
    num_envs = NUM_ENVS

    def __init__(self):
        self.episode_length_buf = th.zeros(NUM_ENVS, dtype=th.long)
        self.image = th.zeros(NUM_ENVS, 3, 4, 4)

    def get_modality_observations(self, modalities):
        images = {m: th.zeros(NUM_ENVS, 3, 4, 4) for m in modalities}
        images[Modality.CAMERA_SCENE_RGB] = self.image
        return images

    def get_state_obs(self, names):
        assert "goal_pose" not in names, "the true goal was read"
        return th.full((NUM_ENVS, 7 * len(names)), 7.0)


class _Student:
    has_memory = False
    latent_pose_head = None

    def __call__(self, rgb, state):
        self.state = state
        return state[:, :2]


def test_student_gets_the_latched_goal_in_its_place():
    env, student = _Env(), _Student()
    policy = make_visual_bc_policy(
        env=env,
        bc_policy=student,
        state_obs=["tcp_pose", "goal_pose", "reference_offset"],
        goal_estimator=_GoalInImage(image_resolution=(4, 4), channels=(2,)),
    )
    env.image = th.full((NUM_ENVS, 3, 4, 4), 0.4)
    policy(None)
    assert student.state.shape == (NUM_ENVS, 7 + 4 + 7)
    goal = student.state[:, 7:11]
    assert th.allclose(goal[0], th.tensor([0.4, 0.4, 0.0, 1.0]), atol=1e-6)
    env.episode_length_buf += 1
    env.episode_length_buf[1] = 0  # a new episode
    env.image = th.full((NUM_ENVS, 3, 4, 4), 0.2)
    policy(None)
    goal = student.state[:, 7]
    assert th.allclose(goal, th.tensor([0.3, 0.2, 0.3]), atol=1e-6)


def test_estimator_needs_the_goal_input():
    with pytest.raises(ValueError, match="goal_pose"):
        make_visual_bc_policy(
            env=_Env(),
            bc_policy=_Student(),
            state_obs=["tcp_pose"],
            goal_estimator=GoalEstimator(),
        )

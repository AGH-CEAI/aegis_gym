import copy
import math
from types import SimpleNamespace

import pytest
import torch as th

import aegis_gym.config  # noqa: F401
from aegis_gym.aux.action_squash import softclip
from aegis_gym.runners.bc_policy import ExperienceBuffer
from aegis_gym.runners.bc_runner import (
    BehaviorCloningRunner,
    _mean_episode_extras,
    _pose_errors,
)

NUM_ENVS = 2


class _FakeLogger:
    """Records the env steps passed to the rsl_rl logger."""

    def __init__(self):
        self.steps: list[tuple[list[bool], dict]] = []
        self.cur_reward_sum = th.ones(NUM_ENVS)
        self.cur_episode_length = th.ones(NUM_ENVS)

    def process_env_step(
        self, rewards: th.Tensor, dones: th.Tensor, extras: dict
    ) -> None:
        # a copy, the env clears the key on the next step
        self.steps.append((dones.tolist(), dict(extras)))


class _FakeEnv:
    """Ends the episode of env 0 on the 2nd step, with its `extras["episode"]` of that step only."""

    def __init__(self):
        self.num_steps = 0
        self.extras = {}

    def get_observations(self) -> dict:
        return {"policy": th.full((NUM_ENVS, 3), 7.0)}

    def get_modality_observation(self, modality) -> th.Tensor:
        return th.zeros(NUM_ENVS, 7)

    def get_modality_observations(self, modalities) -> dict:
        return {m: th.zeros(NUM_ENVS, 3, 4, 4) for m in modalities}

    def get_state_obs(self, names: list[str]) -> th.Tensor:
        return th.zeros(NUM_ENVS, 7 * len(names))

    def step(self, actions: th.Tensor):
        self.num_steps += 1
        self.extras.pop("episode", None)  # as `BaseEnv.step()`
        dones = th.tensor([self.num_steps == 2, False])
        if self.num_steps == 2:
            self.extras["episode"] = {"success_rate": 1.0}
        return self.get_observations(), th.zeros(NUM_ENVS), dones, self.extras


class _FixedStudent:
    """A memoryless student with fixed actions."""

    has_memory = False

    def __call__(self, rgb: th.Tensor, state: th.Tensor) -> th.Tensor:
        return th.tensor([[0.5, 0.0], [0.0, 0.0]])


def _collecting_runner(
    teacher_mixing: bool,
    clip: bool = False,
    squash: str = "clip",
    stored: list | None = None,
    transitions: list | None = None,
) -> BehaviorCloningRunner:
    runner = object.__new__(BehaviorCloningRunner)
    runner.env = _FakeEnv()
    runner.logger = _FakeLogger()
    runner._num_steps_per_env = 3
    runner._use_teacher_mixing = teacher_mixing
    runner._clip_teacher_actions = clip
    runner._action_squash = squash
    runner._action_squash_beta = 5.0
    runner._state_obs = ["tcp_pose"]
    # env 0: the student is close to the teacher, env 1: far (the teacher takes over)
    teacher_actions = th.tensor([[0.5, 0.0], [2.0, 0.0]])
    runner._teacher = lambda obs: teacher_actions
    runner._policy = _FixedStudent()
    stored = stored if stored is not None else []
    transitions = transitions if transitions is not None else []
    runner._buffer = SimpleNamespace(
        add=lambda *args, **kwargs: stored.append(args),
        set_last_transition=lambda actions, rewards: transitions.append(
            (actions, rewards)
        ),
    )
    return runner


def test_collection_reports_the_student_vs_teacher_statistics():
    stats = _collecting_runner(teacher_mixing=True)._collect_with_rl_teacher()

    assert stats["teacher_intervention_rate"] == pytest.approx(0.5)
    # (0 + 2^2) / 4 action entries
    assert stats["action_error_onpolicy"] == pytest.approx(1.0)
    # the executed (clamped) norms: student 0.5 / 2, teacher (0.5 + 1) / 2
    assert stats["action_norm_ratio"] == pytest.approx(0.5 / 1.5)
    assert stats["teacher_action_saturation"] == pytest.approx(0.25)


def test_clipped_labels_are_the_executed_teacher_actions():
    stored = []
    stats = _collecting_runner(
        teacher_mixing=True, clip=True, stored=stored
    )._collect_with_rl_teacher()

    _rgb, _state, _pose, labels = stored[0]
    assert labels.tolist() == [[0.5, 0.0], [1.0, 0.0]]
    # env 1: |0 - 1| = 1 is still a takeover
    assert stats["teacher_intervention_rate"] == pytest.approx(0.5)
    # the raw error stays comparable with the unclipped runs, the executed one: (0 + 1) / 4
    assert stats["action_error_onpolicy"] == pytest.approx(1.0)
    assert stats["action_error_onpolicy_executed"] == pytest.approx(0.25)


def test_softclip_env_keeps_the_raw_teacher_labels():
    stored, transitions = [], []
    _collecting_runner(
        teacher_mixing=False,
        clip=True,
        squash="softclip",
        stored=stored,
        transitions=transitions,
    )._collect_with_rl_teacher()

    _rgb, _state, _pose, labels = stored[0]
    # the student regresses the teacher's raw u, the env squashes what is executed
    assert labels.tolist() == [[0.5, 0.0], [2.0, 0.0]]
    executed, _reward = transitions[0]
    assert executed[0, 0].item() == pytest.approx(softclip(th.tensor(0.5), 5.0).item())


@pytest.mark.parametrize("image_dtype", [th.float32, th.uint8])
def test_buffer_returns_the_images_in_0_1(image_dtype):
    images = th.rand(NUM_ENVS, 3, 4, 4)
    buffer = ExperienceBuffer(
        num_envs=NUM_ENVS,
        max_size=1,
        img_shape=(3, 4, 4),
        state_dim=7,
        action_dim=2,
        dtype=th.float32,
        image_dtype=image_dtype,
    )
    buffer.add(
        images, th.zeros(NUM_ENVS, 7), th.zeros(NUM_ENVS, 7), th.zeros(NUM_ENVS, 2)
    )

    batch = next(buffer.get_batches(num_mini_batches=1, num_epochs=1))

    assert batch["rgb_obs"].dtype == th.float32
    assert th.allclose(batch["rgb_obs"], images, atol=0.5 / 255 + 1e-6)


def test_buffer_holds_an_empty_state_of_an_image_only_student():
    buffer = ExperienceBuffer(
        num_envs=NUM_ENVS,
        max_size=3,
        img_shape=(3, 4, 4),
        state_dim=0,
        action_dim=2,
        dtype=th.float32,
    )
    for _ in range(3):
        buffer.add(
            th.rand(NUM_ENVS, 3, 4, 4),
            th.zeros(NUM_ENVS, 0),
            th.zeros(NUM_ENVS, 7),
            th.zeros(NUM_ENVS, 2),
        )

    batch = next(buffer.get_batches(num_mini_batches=1, num_epochs=1))

    assert batch["robot_pose"].shape == (3 * NUM_ENVS, 0)
    assert batch["rgb_obs"].shape == (3 * NUM_ENVS, 3, 4, 4)


def test_buffer_memory_estimate_matches_the_allocation():
    args = {
        "num_envs": 4,
        "max_size": 5,
        "img_shape": (9, 8, 8),
        "state_dim": 9,
        "action_dim": 2,
        "dtype": th.float32,
        "image_dtype": th.uint8,
    }
    buffer = ExperienceBuffer(**args)
    allocated = sum(
        t.numel() * t.element_size()
        for t in (
            buffer._rgb_obs,
            buffer._robot_pose,
            buffer._object_poses,
            buffer._goal_poses,
            buffer._actions,
            buffer._episode_starts,
            buffer._executed_actions,
            buffer._rewards,
            buffer._contacts,
        )
    )

    assert ExperienceBuffer.estimate_bytes(**args) == allocated


def test_collection_without_mixing_has_no_intervention_rate():
    stats = _collecting_runner(teacher_mixing=False)._collect_with_rl_teacher()

    assert "teacher_intervention_rate" not in stats


def test_collection_passes_the_episode_metrics_of_the_ended_episodes():
    runner = _collecting_runner(teacher_mixing=False)

    runner._collect_with_rl_teacher()

    assert [extras for _, extras in runner.logger.steps] == [
        {},
        {"episode": {"success_rate": 1.0}},
        {},
    ]


def test_mean_episode_extras():
    ep_extras = [
        {"success_rate": 1.0, "rew_a": th.tensor(2.0)},
        {"success_rate": 0.0, "rew_a": th.tensor([4.0, 6.0])},
    ]

    assert _mean_episode_extras(ep_extras) == pytest.approx(
        {"success_rate": 0.5, "rew_a": 3.5}
    )


def test_pose_errors_in_physical_units():
    half_yaw = math.radians(90.0) / 2
    target = th.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
    # 2 heads: 1 cm off and rotated by 90 deg about z (sign flipped quaternion: the same rotation)
    pred = th.tensor(
        [
            [[0.01, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0, -math.cos(half_yaw), 0.0, 0.0, -math.sin(half_yaw)]],
        ]
    )

    pos_err, rot_err = _pose_errors(pred, target)

    assert pos_err == pytest.approx(0.005)
    assert math.degrees(rot_err) == pytest.approx(45.0, abs=1e-3)


def _best_model_runner(saved: list[int]) -> BehaviorCloningRunner:
    runner = object.__new__(BehaviorCloningRunner)
    runner.cfg_train = SimpleNamespace(best_model_skip_iters=0)
    runner._best_model_score = (-math.inf, -math.inf)
    runner._best_model_iter = -1
    runner._log_dir = "/nonexistent"
    runner.save = lambda path: None
    runner.logger = SimpleNamespace(save_model=lambda path, it: saved.append(it))
    return runner


def test_best_model_is_selected_by_the_preview_success_then_return():
    saved: list[int] = []
    runner = _best_model_runner(saved)

    runner._update_best_model(0, score=(-1.0, 50.0))  # without the preview: the reward
    runner._update_best_model(1, score=(0.2, 10.0))  # any preview success beats it
    runner._update_best_model(2, score=(0.2, 5.0))  # same success, lower return
    runner._update_best_model(3, score=(0.4, 1.0))

    assert saved == [1, 2, 4]
    assert runner._best_model_score == (0.4, 1.0)


def test_discard_interrupted_episodes():
    runner = object.__new__(BehaviorCloningRunner)
    runner.logger = _FakeLogger()

    runner._discard_interrupted_episodes()

    assert not runner.logger.cur_reward_sum.any()
    assert not runner.logger.cur_episode_length.any()


def test_the_executed_actions_and_rewards_follow_each_stored_step():
    transitions = []
    _collecting_runner(
        teacher_mixing=True, transitions=transitions
    )._collect_with_rl_teacher()

    assert len(transitions) == 3
    actions, rewards = transitions[0]
    # env 0 the student's 0.5, env 1 the teacher's 2.0 clamped to what the env executes
    assert actions.tolist() == [[0.5, 0.0], [1.0, 0.0]]
    assert rewards.tolist() == [0.0, 0.0]


def test_the_buffer_returns_the_executed_actions_and_rewards():
    buffer = ExperienceBuffer(
        num_envs=NUM_ENVS,
        max_size=2,
        img_shape=(3, 4, 4),
        state_dim=7,
        action_dim=2,
        dtype=th.float32,
    )
    for step in range(2):
        buffer.add(
            th.rand(NUM_ENVS, 3, 4, 4),
            th.zeros(NUM_ENVS, 7),
            th.zeros(NUM_ENVS, 7),
            th.zeros(NUM_ENVS, 2),
        )
        buffer.set_last_transition(
            th.full((NUM_ENVS, 2), float(step)), th.full((NUM_ENVS,), 10.0 + step)
        )

    batch = next(
        buffer.get_sequence_batches(
            num_mini_batches=1, num_epochs=1, sequence_length=2, burn_in=0
        )
    )

    assert batch["executed_actions"][:, 0, 0].tolist() == [0.0, 1.0]
    assert batch["rewards"][:, 0].tolist() == [10.0, 11.0]


def test_cosine_lr_schedule_decays_to_floor():
    runner = object.__new__(BehaviorCloningRunner)
    runner.cfg_train = SimpleNamespace(
        learning_rate=1e-3,
        lr_schedule="cosine",
        min_learning_rate=1e-4,
    )
    param = th.nn.Parameter(th.zeros(1))
    runner._optimizer = th.optim.Adam([param], lr=1e-3)

    runner._apply_lr_schedule(it=0, total_iters=101)
    assert runner._optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)

    runner._apply_lr_schedule(it=50, total_iters=101)
    assert runner._optimizer.param_groups[0]["lr"] == pytest.approx(5.5e-4)

    runner._apply_lr_schedule(it=100, total_iters=101)
    assert runner._optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)

    # Constant schedule leaves optimizer lr untouched
    runner.cfg_train.lr_schedule = "constant"
    runner._optimizer.param_groups[0]["lr"] = 7e-4
    runner._apply_lr_schedule(it=50, total_iters=101)
    assert runner._optimizer.param_groups[0]["lr"] == pytest.approx(7e-4)


def test_ema_updates_weights_syncs_bn_buffers_and_roundtrips_checkpoint(tmp_path):
    model = th.nn.Sequential(th.nn.Conv2d(3, 4, kernel_size=1), th.nn.BatchNorm2d(4))
    with th.no_grad():
        model[0].weight.fill_(1.0)
        model[0].bias.zero_()

    runner = object.__new__(BehaviorCloningRunner)
    runner.device = th.device("cpu")
    runner.cfg_train = SimpleNamespace(ema_decay=0.9)
    runner._policy = model
    runner._ema_policy = copy.deepcopy(model).eval()
    runner._ema_steps = 0
    runner._optimizer = th.optim.Adam(model.parameters(), lr=1e-3)
    runner._current_iter = 5
    runner._best_model_score = (0.5, 1.0)
    runner._best_model_iter = 5

    # Run a forward pass in train mode so BatchNorm running stats move away from 0/1
    model.train()
    _ = model(th.full((4, 3, 4, 4), 2.0))
    with th.no_grad():
        model[0].weight.fill_(3.0)

    runner._update_ema()

    # Step 1 warmup decay = min(0.9, 2/11): ema weight moves between 1.0 and 3.0
    ema_w = runner._ema_policy[0].weight.mean().item()
    assert 1.0 < ema_w < 3.0
    # BatchNorm running_mean / running_var are synced to the EMA copy
    assert th.allclose(runner._ema_policy[1].running_mean, model[1].running_mean)
    assert th.allclose(runner._ema_policy[1].running_var, model[1].running_var)
    assert runner.get_inference_policy(th.device("cpu")) is runner._ema_policy

    # Save & reload round-trip preserves both EMA (model_state_dict) and raw training weights
    ckpt_path = tmp_path / "ema_ckpt.pt"
    runner.save(ckpt_path)
    ckpt = th.load(ckpt_path, map_location="cpu", weights_only=False)
    assert th.allclose(
        ckpt["model_state_dict"]["0.weight"], runner._ema_policy[0].weight
    )
    assert th.allclose(ckpt["raw_model_state_dict"]["0.weight"], model[0].weight)
    assert ckpt["ema_steps"] == 1

    with th.no_grad():
        runner._policy[0].weight.zero_()
        runner._ema_policy[0].weight.zero_()
    runner._ema_steps = 0
    runner.load(ckpt_path)
    assert runner._ema_steps == 1
    assert runner._policy[0].weight.mean().item() == pytest.approx(3.0)
    assert runner._ema_policy[0].weight.mean().item() == pytest.approx(ema_w)

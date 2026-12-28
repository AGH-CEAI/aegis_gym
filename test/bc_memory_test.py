import copy
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch as th
import yaml

import aegis_gym.config
from aegis_gym.config.types import (
    IMAGE_MODALITIES,
    MemoryCfg,
    Modality,
    PolicyBCCfg,
)
from aegis_gym.runners.bc_policy import (
    ExperienceBuffer,
    Policy,
    build_memory,
    latent_pose_errors,
    latent_pose_target,
    student_cameras,
)
from aegis_gym.runners.bc_runner import BehaviorCloningRunner
from aegis_gym.runners.policy_preview import make_visual_bc_policy

NUM_ENVS = 3
CPU = th.device("cpu")
DEFAULT_BC_CFG = Path(aegis_gym.config.__file__).parent / "defaults" / "bc.yaml"


def _buffer(max_size: int, num_steps: int, starts_every: int = 4) -> ExperienceBuffer:
    """Step `t` of env `e` has the action label `(t, e)`; env `e` starts episodes every few steps."""
    buffer = ExperienceBuffer(
        num_envs=NUM_ENVS,
        max_size=max_size,
        img_shape=(3, 2, 2),
        state_dim=1,
        action_dim=2,
        dtype=th.float32,
        image_dtype=th.uint8,
    )
    for t in range(num_steps):
        envs = th.arange(NUM_ENVS, dtype=th.float32)
        buffer.add(
            rgb_obs=th.zeros(NUM_ENVS, 3, 2, 2),
            robot_pose=th.full((NUM_ENVS, 1), float(t)),
            object_poses=th.zeros(NUM_ENVS, 7),
            actions=th.stack([th.full((NUM_ENVS,), float(t)), envs], dim=-1),
            episode_starts=(t + th.arange(NUM_ENVS)) % starts_every == 0,
        )
    return buffer


def _sequence_batches(buffer: ExperienceBuffer, **kwargs) -> list[dict]:
    args = {"num_mini_batches": 2, "num_epochs": 1, "sequence_length": 3, "burn_in": 2}
    return list(buffer.get_sequence_batches(**(args | kwargs)))


def test_sequence_chunks_are_consecutive_steps_of_one_env_within_the_ring():
    # 13 steps into a ring of 10: the steps 3..12 are kept, the write position is inside the ring
    batches = _sequence_batches(_buffer(max_size=10, num_steps=13))
    trained = []
    for batch in batches:
        assert batch["burn_in"] == 2
        steps, envs = batch["actions"][..., 0], batch["actions"][..., 1]
        assert batch["actions"].shape[0] == 5
        assert th.all(steps[1:] - steps[:-1] == 1)
        assert th.all(envs == envs[0])
        assert steps.min() >= 3 and steps.max() <= 12
        assert th.equal(batch["robot_pose"][..., 0], steps)
        expected_starts = (steps.long() + envs.long()) % 4 == 0
        assert th.equal(batch["episode_starts"], expected_starts)
        trained += [
            (int(t), int(e)) for t, e in zip(steps[2:].flatten(), envs[2:].flatten())
        ]
    # the trained parts don't overlap
    assert len(trained) == len(set(trained))


def test_sequence_chunks_shrink_while_the_buffer_fills():
    batches = _sequence_batches(_buffer(max_size=10, num_steps=4), sequence_length=3)
    assert {b["burn_in"] for b in batches} == {1}
    assert all(b["actions"].shape[0] == 4 for b in batches)

    batches = _sequence_batches(_buffer(max_size=10, num_steps=2), sequence_length=3)
    assert {b["burn_in"] for b in batches} == {0}
    assert all(b["actions"].shape[0] == 2 for b in batches)


def test_sequence_mini_batches_cover_all_the_chunks_of_an_epoch():
    batches = _sequence_batches(
        _buffer(max_size=20, num_steps=20), num_mini_batches=3, burn_in=0
    )
    assert sum(b["actions"].shape[1] for b in batches) == 20 // 3 * NUM_ENVS
    assert len(batches) == 3


def _policy_cfg(latent_pose_loss_weight: float = 0.0, **memory) -> PolicyBCCfg:
    data = yaml.safe_load(DEFAULT_BC_CFG.read_text())["policy"]
    data["action_head_state_obs_dim"] = None
    data["use_pose_head"] = False
    data["memory"] = memory
    data["latent_pose_loss_weight"] = latent_pose_loss_weight
    return PolicyBCCfg.from_dict(data)


def _policy(latent_pose_loss_weight: float = 0.0, **memory) -> Policy:
    th.manual_seed(0)
    policy = Policy(
        cfg_policy=_policy_cfg(latent_pose_loss_weight, **memory),
        action_dim=2,
        state_obs_dim=4,
        num_cameras=3,
        image_height=16,
        image_width=16,
        device=CPU,
    )
    return (
        policy.eval()
    )  # BatchNorm with the running statistics: the same per step and chunk


def test_memoryless_policy_needs_no_enc_mem_dec():
    policy = _policy(type="none")
    assert not policy.has_memory
    assert policy(th.rand(NUM_ENVS, 9, 16, 16), th.rand(NUM_ENVS, 4)).shape == (
        NUM_ENVS,
        2,
    )
    with pytest.raises(ValueError, match="residual"):
        build_memory(MemoryCfg(type="none", residual=True), input_dim=4)


@pytest.mark.parametrize(
    "memory",
    [
        {"type": "gru", "hidden_dim": 8},
        {"type": "lstm", "hidden_dim": 8, "residual": True},
        {"type": "frame_stack", "num_frames": 3},
        {"type": "frame_stack", "num_frames": 3, "frame_stride": 2},
        {"type": "attention_window", "window": 3, "model_dim": 8, "num_heads": 2},
        {"type": "hopfield", "window": 3, "model_dim": 8, "update_steps": 2},
    ],
    ids=lambda m: (
        m["type"]
        + ("+residual" if m.get("residual") else "")
        + (f"_stride{m['frame_stride']}" if m.get("frame_stride") else "")
    ),
)
def test_policy_chunk_actions_equal_the_steps_after_the_burn_in(memory):
    pytest.importorskip("enc_mem_dec")
    policy = _policy(**memory)
    assert policy.has_memory
    with pytest.raises(RuntimeError, match="memory"):
        policy(th.rand(NUM_ENVS, 9, 16, 16), th.rand(NUM_ENVS, 4))

    num_steps, burn_in = 6, 2
    rgb = th.rand(num_steps, NUM_ENVS, 9, 16, 16)
    state = th.rand(num_steps, NUM_ENVS, 4)
    starts = th.zeros(num_steps, NUM_ENVS, dtype=th.bool)
    starts[1, 0] = starts[3, 1] = starts[4, 2] = True

    with th.no_grad():
        memory_state = policy.initial_memory_state(NUM_ENVS)
        stepped = []
        for t in range(num_steps):
            action, memory_state = policy.step(
                rgb[t], state[t], memory_state, starts[t]
            )
            stepped.append(action)
        chunk = policy.sequence(rgb, state, starts, burn_in=burn_in)

    assert chunk.shape == (num_steps - burn_in, NUM_ENVS, 2)
    assert th.allclose(chunk, th.stack(stepped)[burn_in:], atol=1e-5)


def _checkpoint_runner(policy: Policy) -> BehaviorCloningRunner:
    runner = object.__new__(BehaviorCloningRunner)
    runner.device = CPU
    runner.cfg_train = SimpleNamespace(ema_decay=0.9)
    runner._policy = policy
    runner._ema_policy = copy.deepcopy(policy)
    runner._ema_steps = 0
    runner._optimizer = th.optim.Adam(policy.parameters(), lr=1e-3)
    runner._current_iter = 7
    runner._best_model_score = (0.5, 1.0)
    runner._best_model_iter = 7
    return runner


def _train_step(runner: BehaviorCloningRunner, rgb, state, starts) -> None:
    policy = runner._policy
    actions, latent = policy.sequence(
        rgb, state, starts, burn_in=1, return_latents=True
    )
    loss = actions.square().mean() + policy.latent_pose_head(latent).square().mean()
    runner._optimizer.zero_grad()
    loss.backward()
    runner._optimizer.step()


def test_memoryless_checkpoint_continues_with_a_residual_memory(tmp_path):
    pytest.importorskip("enc_mem_dec")
    rgb, state = th.rand(5, NUM_ENVS, 9, 16, 16), th.rand(5, NUM_ENVS, 4)
    starts = th.zeros(5, NUM_ENVS, dtype=th.bool)
    old = _checkpoint_runner(_policy(1.0, type="identity"))
    _train_step(old, rgb, state, starts)
    old._ema_policy.load_state_dict(old._policy.state_dict())
    old.save(tmp_path / "checkpoint_7.pt")

    gru = {"type": "gru", "hidden_dim": 8, "residual": True}
    new = _checkpoint_runner(_policy(1.0, **gru))
    new._warn_on_config_mismatch = lambda cfg: None
    new.load(tmp_path / "checkpoint_7.pt")
    with th.no_grad():
        expected = old._policy.sequence(rgb, state, starts, burn_in=1)
        for policy in (new._policy, new._ema_policy):
            actions = policy.sequence(rgb, state, starts, burn_in=1)
            assert th.allclose(actions, expected, atol=1e-6)

    # the moments follow their weights, the memory has none yet
    old_moments = {
        name: old._optimizer.state[p]["exp_avg"]
        for name, p in old._policy.named_parameters()
        if p in old._optimizer.state
    }
    for name, p in new._policy.named_parameters():
        if name.startswith("memory."):
            assert p not in new._optimizer.state
        elif name in old_moments:
            moment = new._optimizer.state[p]["exp_avg"]
            assert moment.shape == p.shape
            assert th.equal(
                moment[..., -old_moments[name].shape[-1] :], old_moments[name]
            )

    # the first step trains the heads' weights of the memory, the next one the memory
    before = copy.deepcopy(new._policy.state_dict())
    for _ in range(2):
        _train_step(new, rgb, state, starts)
    assert new._policy.action_head[0].weight[:, :8].abs().sum() > 0
    after = new._policy.state_dict()
    assert any(
        not th.equal(after[k], before[k]) for k in after if k.startswith("memory.")
    )

    # its own checkpoint loads as it is
    new.save(tmp_path / "checkpoint_8.pt")
    again = _checkpoint_runner(_policy(1.0, **gru))
    again._warn_on_config_mismatch = lambda cfg: None
    again.load(tmp_path / "checkpoint_8.pt")
    for k, v in again._policy.state_dict().items():
        assert th.equal(v, after[k])


def test_memory_without_the_residual_is_not_added_to_a_checkpoint(tmp_path):
    pytest.importorskip("enc_mem_dec")
    old = _checkpoint_runner(_policy(type="identity"))
    old.save(tmp_path / "checkpoint_7.pt")
    new = _checkpoint_runner(_policy(type="gru", hidden_dim=8))
    with pytest.raises(ValueError, match="residual"):
        new.load(tmp_path / "checkpoint_7.pt")


class _RecordingMemoryStudent:
    """A student with a memory counting its steps per env: action = steps since the reset."""

    has_memory = True
    latent_pose_head = None

    def __init__(self):
        self.starts: list[list[bool]] = []

    def initial_memory_state(self, batch_size: int):
        return (th.zeros(batch_size),)

    def step(self, rgb, state, memory_state, episode_starts):
        self.starts.append(episode_starts.tolist())
        count = th.where(episode_starts, 0.0, memory_state[0]) + 1
        return count.unsqueeze(-1).repeat(1, 2), (count,)


class _CountingEnv:
    num_envs = 2

    def __init__(self):
        self.episode_length_buf = th.zeros(self.num_envs, dtype=th.long)

    def get_state_obs(self, names: list[str]) -> th.Tensor:
        assert names == ["tcp_pose"]
        return th.zeros(self.num_envs, 7)

    def get_modality_observation(self, modality: Modality) -> th.Tensor:
        return th.zeros(self.num_envs, 7)

    def get_modality_observations(self, modalities) -> dict:
        return {m: th.zeros(self.num_envs, 3, 2, 2) for m in modalities}


def test_inference_policy_carries_the_memory_and_resets_it_at_episode_starts():
    env, student = _CountingEnv(), _RecordingMemoryStudent()
    policy = make_visual_bc_policy(env=env, bc_policy=student, state_obs=["tcp_pose"])

    counts = []
    for t in range(4):
        counts.append(policy(None)[:, 0].tolist())
        env.episode_length_buf += 1
        if t == 1:
            env.episode_length_buf[1] = 0  # env 1 reset after its 2nd step

    assert student.starts[0] == [True, True]
    assert counts == [[1, 1], [2, 2], [3, 1], [4, 2]]


def _scene_only_cfg(cameras: list[str]) -> PolicyBCCfg:
    data = yaml.safe_load(DEFAULT_BC_CFG.read_text())["policy"]
    data |= {"action_head_state_obs_dim": None, "use_pose_head": False}
    data["cameras"] = cameras
    return PolicyBCCfg.from_dict(data)


def test_a_student_of_one_camera_gets_only_its_image():
    student = Policy(
        cfg_policy=_scene_only_cfg(["cam_scene"]),
        action_dim=2,
        state_obs_dim=7,
        num_cameras=1,
        image_height=16,
        image_width=16,
        device=CPU,
    ).eval()
    env, asked = _CountingEnv(), []

    def images(modalities) -> dict:
        asked.append(list(modalities))
        return {m: th.zeros(env.num_envs, 3, 16, 16) for m in modalities}

    env.get_modality_observations = images
    policy = make_visual_bc_policy(env=env, bc_policy=student, state_obs=["tcp_pose"])

    assert policy(None).shape == (env.num_envs, 2)
    assert asked == [[Modality.CAMERA_SCENE_RGB]]


def test_the_cameras_of_a_student_are_all_by_default_and_checked():
    assert student_cameras(_scene_only_cfg([])) == tuple(IMAGE_MODALITIES)
    both = student_cameras(_scene_only_cfg(["cam_tool_left", "cam_scene"]))
    assert both == (Modality.CAMERA_SCENE_RGB, Modality.CAMERA_TOOL_LEFT_RGB)
    with pytest.raises(ValueError, match="cameras"):
        student_cameras(_scene_only_cfg(["cam_front"]))


def test_collection_carries_the_student_memory_and_stores_the_episode_starts():
    env, student = _CountingEnv(), _RecordingMemoryStudent()
    stored = []
    runner = object.__new__(BehaviorCloningRunner)
    runner.env = env
    runner.logger = SimpleNamespace(process_env_step=lambda **kwargs: None)
    runner._num_steps_per_env = 3
    runner._use_teacher_mixing = False
    runner._clip_teacher_actions = False
    runner._action_squash, runner._action_squash_beta = "clip", 5.0
    runner._state_obs = ["tcp_pose"]
    runner._teacher = lambda obs: th.zeros(env.num_envs, 2)
    runner._policy = student
    runner._memory_state = None
    runner._buffer = SimpleNamespace(
        add=lambda *args, **kwargs: stored.append(kwargs),
        set_last_transition=lambda actions, rewards: None,
    )
    executed = []

    def step(actions):
        executed.append(actions[:, 0].tolist())
        env.episode_length_buf += 1
        env.episode_length_buf[0] = 0  # env 0 resets after every step
        return None, th.zeros(env.num_envs), th.zeros(env.num_envs), {}

    env.get_observations = lambda: None
    env.step = step
    runner._collect_with_rl_teacher()
    runner._collect_with_rl_teacher()  # the next iteration continues the episodes

    assert executed == [[1, 1], [1, 2], [1, 3], [1, 4], [1, 5], [1, 6]]
    assert stored[0]["episode_starts"].tolist() == [True, True]
    assert stored[1]["episode_starts"].tolist() == [True, False]


def _tee_poses(xy_yaw: list[tuple[float, float, float]]) -> th.Tensor:
    """[N, 7] (x, y, z, qw, qx, qy, qz) tee poses with the yaw about z."""
    rows = []
    for x, y, yaw in xy_yaw:
        rows.append([x, y, 0.02, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    return th.tensor(rows)


def test_latent_pose_target_is_planar_in_dm():
    target = latent_pose_target(_tee_poses([(0.47, -0.05, math.pi / 2)]))
    assert target.tolist()[0] == pytest.approx([4.7, -0.5, 1.0, 0.0], abs=1e-5)


def test_latent_pose_errors_in_m_and_rad_with_the_yaw_wrapped():
    poses = _tee_poses([(0.4, 0.0, math.radians(179)), (0.4, 0.0, 0.0)])
    pred = latent_pose_target(
        _tee_poses([(0.4, 0.1, math.radians(-179)), (0.43, 0.04, 0.0)])
    )
    pos_err, yaw_err = latent_pose_errors(pred, poses)
    assert pos_err.tolist() == pytest.approx([0.1, 0.05], abs=1e-5)
    assert yaw_err.tolist() == pytest.approx([math.radians(2), 0.0], abs=1e-5)


def test_latent_pose_target_in_the_goal_frame():
    tee = _tee_poses([(0.4, 0.2, math.pi / 2), (0.47, -0.05, math.pi / 2)])
    # the goal turned by 90 deg: the tee 0.1 m along the goal's y world axis = its x axis
    goals = th.tensor([[0.4, 0.1, math.pi / 2], [0.0, 0.0, 0.0]])
    target = latent_pose_target(tee, goals)
    assert target[0].tolist() == pytest.approx([1.0, 0.0, 0.0, 1.0], abs=1e-5)
    # the goal at the origin: the world frame
    assert th.allclose(target[1], latent_pose_target(tee[1:]), atol=1e-6)
    pos_err, yaw_err = latent_pose_errors(target, tee, goals)
    assert pos_err.abs().max() < 1e-6 and yaw_err.abs().max() < 1e-5
    # the same prediction read in the world frame is off by the goal offset
    pos_world, _ = latent_pose_errors(target[:1], tee[:1])
    assert pos_world.item() > 0.1


def test_buffer_returns_the_goal_poses_in_both_batch_kinds():
    buffer = ExperienceBuffer(
        num_envs=2, max_size=6, img_shape=(3, 4, 4), state_dim=2, action_dim=2
    )
    for step in range(6):
        goals = th.tensor([[0.1 * step, 0.0, 0.5], [0.0, 0.2, -0.5]])
        buffer.add(
            th.rand(2, 3, 4, 4),
            th.rand(2, 2),
            th.rand(2, 7),
            th.rand(2, 2),
            goal_poses=goals,
        )
    batch = next(buffer.get_batches(num_mini_batches=1, num_epochs=1))
    assert batch["goal_poses"].shape == (12, 3)
    assert set(batch["goal_poses"][:, 2].tolist()) == {0.5, -0.5}
    chunk = next(buffer.get_sequence_batches(1, 1, sequence_length=3, burn_in=1))
    assert chunk["goal_poses"].shape == (4, 2, 3)
    buffer.add(th.rand(2, 3, 4, 4), th.rand(2, 2), th.rand(2, 7), th.rand(2, 2))
    assert buffer._goal_poses[buffer._ptr].abs().sum() == 0  # without: zeros


def test_unknown_latent_pose_frame_is_rejected():
    cfg = _policy_cfg(latent_pose_loss_weight=1.0)
    cfg.latent_pose_frame = "tee"
    with pytest.raises(ValueError, match="latent_pose_frame"):
        Policy(
            cfg_policy=cfg,
            action_dim=2,
            state_obs_dim=4,
            num_cameras=3,
            image_height=16,
            image_width=16,
            device=CPU,
        )


def test_latent_pose_decoder_reads_the_action_head_input():
    rgb, state = th.rand(NUM_ENVS, 9, 16, 16), th.rand(NUM_ENVS, 4)
    assert _policy().latent_pose_head is None
    assert _policy().predict_latent_pose(th.rand(NUM_ENVS, 8)) is None

    policy = _policy(latent_pose_loss_weight=0.5)
    _, latent = policy.forward_with_latent(rgb, state)
    assert policy.predict_latent_pose(latent).shape == (NUM_ENVS, 4)


def test_latent_pose_decoder_on_the_memory_output():
    pytest.importorskip("enc_mem_dec")
    policy = _policy(
        latent_pose_loss_weight=0.5, type="gru", hidden_dim=8, residual=True
    )
    num_steps = 5
    starts = th.zeros(num_steps, NUM_ENVS, dtype=th.bool)
    actions, latents = policy.sequence(
        th.rand(num_steps, NUM_ENVS, 9, 16, 16),
        th.rand(num_steps, NUM_ENVS, 4),
        starts,
        burn_in=2,
        return_latents=True,
    )
    assert actions.shape == (3, NUM_ENVS, 2)
    assert latents.shape == (3, NUM_ENVS, policy.memory.output_dim)
    assert policy.predict_latent_pose(latents).shape == (3, NUM_ENVS, 4)


# the dimensions of the state inputs of the `_TrainingEnv`
_TRAINING_STATE_DIMS = {"tcp_pose": 7, "reference_offset": 2, "tee_contact": 1}


class _TrainingEnv:
    """3 envs with images, the tee pose and episodes of 7 steps (env e starts e steps later)."""

    num_envs = 3
    device = CPU

    def __init__(self):
        self.episode_length_buf = th.arange(self.num_envs)
        # per-env goals (x, y, z ... and the yaw), as the push_t env's
        self.goal_pose = th.cat(
            [th.rand(self.num_envs, 2) * 0.2, th.zeros(self.num_envs, 5)], -1
        )
        self.goal_yaw = th.rand(self.num_envs) * 2 * math.pi

    def get_state_obs(self, names: list[str]) -> th.Tensor:
        return th.cat(
            [th.rand(self.num_envs, _TRAINING_STATE_DIMS[n]) for n in names], dim=-1
        )

    def get_modality_observation(self, modality: Modality) -> th.Tensor:
        assert modality == Modality.OBJECT_POSE
        return self._tee_poses()

    def _tee_poses(self) -> th.Tensor:
        yaw = th.rand(self.num_envs) * 2 * math.pi
        xy = th.rand(self.num_envs, 2) * 0.2
        quat = th.stack(
            [th.cos(yaw / 2), th.zeros_like(yaw), th.zeros_like(yaw), th.sin(yaw / 2)],
            -1,
        )
        return th.cat([xy, th.full((self.num_envs, 1), 0.02), quat], dim=-1)

    def get_observations(self) -> th.Tensor:
        return th.rand(self.num_envs, 12)

    def get_modality_observations(self, modalities) -> dict:
        return {m: th.rand(self.num_envs, 3, 16, 16) for m in modalities}

    def step(self, actions: th.Tensor):
        self.episode_length_buf += 1
        dones = self.episode_length_buf >= 7
        self.episode_length_buf[dones] = 0
        return self.get_observations(), th.zeros(self.num_envs), dones, {}


class _TrainingLogger:
    def __init__(self):
        self.scalars: dict[str, list[float]] = {}
        self.writer = SimpleNamespace(add_scalar=self._add)
        self.rewbuffer, self.lenbuffer, self.ep_extras = [], [], []

    def _add(self, tag: str, value: float, it: int) -> None:
        self.scalars.setdefault(tag, []).append(float(value))

    def process_env_step(self, **kwargs) -> None: ...

    def save_model(self, **kwargs) -> None: ...


def _training_runner(
    tmp_path,
    latent_pose_loss_weight: float,
    memory: dict,
    frame: str = "world",
    contact_loss_weight: float = 0.0,
    variational: bool = False,
):
    from aegis_gym.config.types import BCCfg

    data = yaml.safe_load(DEFAULT_BC_CFG.read_text())
    data |= {
        "num_steps_per_env": 6,
        "buffer_size": 20,
        "num_epochs": 2,
        "num_mini_batches": 2,
        "save_freq": 1000,
        "use_teacher_mixing": True,
        "image_buffer_dtype": "uint8",
    }
    data["policy"] |= {
        "use_pose_head": False,
        "action_head_state_obs_dim": None,
        "memory": memory,
        "latent_pose_loss_weight": latent_pose_loss_weight,
        "latent_pose_frame": frame,
        "contact_loss_weight": contact_loss_weight,
        "latent_pose_variational": variational,
    }
    cfg = BCCfg.from_dict(data)
    env = _TrainingEnv()
    runner = object.__new__(BehaviorCloningRunner)
    runner.env, runner.device, runner.cfg_train = env, CPU, cfg
    runner._log_dir = tmp_path
    runner._teacher = lambda obs: th.rand(env.num_envs, 2) * 2 - 1
    runner._extract_config()
    runner.logger = _TrainingLogger()
    runner._current_iter, runner._best_model_iter = 0, -1
    runner._best_model_score = (-math.inf, -math.inf)
    th.manual_seed(0)
    runner._policy = Policy(
        cfg_policy=cfg.policy,
        action_dim=2,
        state_obs_dim=7,
        num_cameras=3,
        image_height=16,
        image_width=16,
        device=CPU,
    )
    runner._optimizer = th.optim.Adam(runner._policy.parameters(), lr=1e-3)
    runner._buffer = ExperienceBuffer(
        num_envs=env.num_envs,
        max_size=cfg.buffer_size,
        img_shape=(9, 16, 16),
        state_dim=7,
        action_dim=2,
        dtype=th.float32,
        image_dtype=th.uint8,
    )
    return runner


@pytest.mark.parametrize("latent_pose_loss_weight", [0.0, 1.0], ids=["", "latent_pose"])
@pytest.mark.parametrize(
    "memory",
    [
        {"type": "none"},
        {"type": "identity", "sequence_length": 4, "burn_in": 4},
        {
            "type": "gru",
            "hidden_dim": 8,
            "residual": True,
            "sequence_length": 4,
            "burn_in": 4,
        },
        {"type": "lstm", "hidden_dim": 8, "sequence_length": 4, "burn_in": 2},
        {"type": "frame_stack", "num_frames": 3, "sequence_length": 4, "burn_in": 2},
        {
            "type": "attention_window",
            "window": 5,
            "model_dim": 8,
            "num_heads": 2,
            "residual": True,
            "sequence_length": 4,
            "burn_in": 4,
        },
        {
            "type": "hopfield",
            "window": 5,
            "model_dim": 8,
            "residual": True,
            "sequence_length": 4,
            "burn_in": 4,
        },
    ],
    ids=lambda m: m["type"],
)
def test_training_iterations_update_the_student(
    tmp_path, memory, latent_pose_loss_weight
):
    if memory["type"] != "none":
        pytest.importorskip("enc_mem_dec")
    runner = _training_runner(tmp_path, latent_pose_loss_weight, memory)
    before = {k: v.clone() for k, v in runner._policy.state_dict().items()}

    # the buffer fills in 4 iterations of 6 steps: the chunks and the burn-in shrink at first
    runner.learn(num_learning_iterations=5)

    scalars = runner.logger.scalars
    assert len(scalars["Loss/action"]) == 5
    assert all(math.isfinite(v) for v in scalars["Loss/total"])
    after = runner._policy.state_dict()
    changed = {k for k in before if not th.equal(before[k], after[k])}
    assert any(k.startswith("action_head") for k in changed)
    if runner._policy.memory is not None and any(
        True for _ in runner._policy.memory.parameters()
    ):
        assert any(k.startswith("memory.") for k in changed)
    if latent_pose_loss_weight > 0:
        assert any(k.startswith("latent_pose_head") for k in changed)
        assert len(scalars["BC/latent_pose_pos_err_cm"]) == 5
        assert all(math.isfinite(v) for v in scalars["Loss/latent_pose"])
    else:
        assert "Loss/latent_pose" not in scalars


@pytest.mark.parametrize(
    "memory",
    [
        {"type": "none"},
        {
            "type": "gru",
            "hidden_dim": 8,
            "residual": True,
            "sequence_length": 4,
            "burn_in": 4,
        },
    ],
    ids=["none", "gru"],
)
def test_training_with_the_decoder_in_the_goal_frame(tmp_path, memory):
    if memory["type"] != "none":
        pytest.importorskip("enc_mem_dec")
    runner = _training_runner(tmp_path, 1.0, memory, frame="goal")
    assert runner._policy.latent_pose_frame == "goal"
    runner.learn(num_learning_iterations=3)
    scalars = runner.logger.scalars
    assert all(math.isfinite(v) for v in scalars["Loss/latent_pose"])
    assert len(scalars["BC/latent_pose_pos_err_cm"]) == 3
    # the collection stored the env's goals
    stored = runner._buffer._goal_poses[runner._buffer._ptr]
    assert th.allclose(stored[:, :2], runner.env.goal_pose[:, :2])
    assert th.allclose(stored[:, 2], runner.env.goal_yaw)


def test_identity_memory_is_the_memoryless_student_on_chunks():
    pytest.importorskip("enc_mem_dec")
    plain, identity = _policy(type="none"), _policy(type="identity")
    assert identity.has_memory
    assert identity.memory.output_dim == identity.action_head[0].in_features
    identity.load_state_dict(plain.state_dict())
    rgb, state = th.rand(4, NUM_ENVS, 9, 16, 16), th.rand(4, NUM_ENVS, 4)
    starts = th.zeros(4, NUM_ENVS, dtype=th.bool)
    with th.no_grad():
        chunk = identity.sequence(rgb, state, starts, burn_in=1)
        steps = th.stack([plain(rgb[t], state[t]) for t in range(1, 4)])
    assert th.allclose(chunk, steps, atol=1e-6)


@pytest.mark.parametrize(
    "memory",
    [{"type": "none"}, {"type": "gru", "hidden_dim": 8}],
    ids=lambda m: m["type"],
)
def test_visual_policy_exposes_the_latent_pose_of_the_decoder(memory):
    if memory["type"] != "none":
        pytest.importorskip("enc_mem_dec")
    env = _CountingEnv()
    images = {"rgb": th.rand(env.num_envs, 9, 16, 16)}
    env.get_modality_observations = lambda modalities: {
        m: images["rgb"][:, 3 * k : 3 * k + 3] for k, m in enumerate(modalities)
    }
    env.get_state_obs = lambda names: th.rand(env.num_envs, 4)

    with_decoder = make_visual_bc_policy(
        env=env, bc_policy=_policy(0.5, **memory), state_obs=["tcp_pose"]
    )
    actions = with_decoder(None)
    assert actions.shape == (env.num_envs, 2)
    assert with_decoder.latent_pose.shape == (env.num_envs, 4)

    without = make_visual_bc_policy(
        env=env, bc_policy=_policy(**memory), state_obs=["tcp_pose"]
    )
    without(None)
    assert without.latent_pose is None


@pytest.mark.parametrize(
    "memory",
    [
        {"type": "none"},
        {"type": "identity", "sequence_length": 4, "burn_in": 4},
    ],
    ids=["none", "identity"],
)
def test_training_with_the_contact_head(tmp_path, memory):
    if memory["type"] != "none":
        pytest.importorskip("enc_mem_dec")
    runner = _training_runner(tmp_path, 0.0, memory, contact_loss_weight=0.5)
    runner.env.get_state_obs = lambda names: (
        th.tensor([[1.0], [0.0], [1.0]])
        if names == ["tee_contact"]
        else th.rand(3, sum(_TRAINING_STATE_DIMS[n] for n in names))
    )
    before = {k: v.clone() for k, v in runner._policy.state_dict().items()}

    # the buffer is full after 4 iterations
    runner.learn(num_learning_iterations=5)

    scalars = runner.logger.scalars
    assert all(math.isfinite(v) for v in scalars["Loss/contact"])
    # the mini-batches cover the envs unevenly
    assert scalars["BC/contact_rate"][-1] == pytest.approx(2 / 3, abs=0.1)
    for name in ("BC/contact_accuracy", "BC/contact_recall"):
        assert all(0.0 <= v <= 1.0 for v in scalars[name])
    after = runner._policy.state_dict()
    assert any(
        k.startswith("contact_head") and not th.equal(before[k], after[k])
        for k in before
    )
    assert runner._buffer._contacts[runner._buffer._ptr].tolist() == [1.0, 0.0, 1.0]


def test_without_the_contact_head_no_contact_is_read_or_logged(tmp_path):
    runner = _training_runner(tmp_path, 0.0, {"type": "none"})
    runner.env.get_state_obs = lambda names: (
        pytest.fail("tee_contact read without the head")
        if "tee_contact" in names
        else th.rand(3, sum(_TRAINING_STATE_DIMS[n] for n in names))
    )

    runner.learn(num_learning_iterations=1)

    assert runner._policy.contact_head is None
    assert "Loss/contact" not in runner.logger.scalars


def test_the_variational_decoder_gives_a_mean_and_a_clamped_log_variance():
    cfg = _policy_cfg(latent_pose_loss_weight=0.5)
    cfg.latent_pose_variational = True
    policy = Policy(
        cfg_policy=cfg,
        action_dim=2,
        state_obs_dim=4,
        num_cameras=3,
        image_height=16,
        image_width=16,
        device=CPU,
    )
    _, latent = policy.forward_with_latent(
        th.rand(NUM_ENVS, 9, 16, 16), th.rand(NUM_ENVS, 4)
    )
    mean, log_var = policy.predict_latent_pose_dist(latent)
    assert mean.shape == log_var.shape == (NUM_ENVS, 4)
    assert th.equal(policy.predict_latent_pose(latent), mean)
    assert log_var.min() >= -8.0 and log_var.max() <= 4.0
    plain = _policy(latent_pose_loss_weight=0.5)
    _, latent = plain.forward_with_latent(
        th.rand(NUM_ENVS, 9, 16, 16), th.rand(NUM_ENVS, 4)
    )
    assert plain.predict_latent_pose_dist(latent)[1] is None


def test_the_variational_decoder_trains_with_the_nll_and_logs_its_std(tmp_path):
    runner = _training_runner(tmp_path, 1.0, {"type": "none"}, variational=True)
    before = {k: v.clone() for k, v in runner._policy.state_dict().items()}
    runner.learn(num_learning_iterations=3)
    scalars = runner.logger.scalars
    after = runner._policy.state_dict()
    assert any(
        k.startswith("latent_pose_head") and not th.equal(before[k], after[k])
        for k in before
    )
    assert len(scalars["BC/latent_pose_std"]) == 3 and all(
        v > 0 for v in scalars["BC/latent_pose_std"]
    )
    assert all(math.isfinite(v) for v in scalars["Loss/latent_pose"])

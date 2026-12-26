import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch as th
import yaml

import aegis_gym.config
from aegis_gym.config.types import LatentPredictorCfg, PolicyBCCfg
from aegis_gym.runners.bc_policy import ExperienceBuffer, Policy
from aegis_gym.runners.bc_runner import BehaviorCloningRunner
from aegis_gym.runners.latent_predictor import (
    LatentPredictor,
    clean_latent_loss,
    previous_actions,
)

NUM_ENVS = 3
STEPS = 7
CPU = th.device("cpu")
DEFAULT_BC_CFG = Path(aegis_gym.config.__file__).parent / "defaults" / "bc.yaml"


def _policy_cfg(latent_pose_loss_weight: float = 0.0, **memory) -> PolicyBCCfg:
    data = yaml.safe_load(DEFAULT_BC_CFG.read_text())["policy"]
    data["action_head_state_obs_dim"] = None
    data["use_pose_head"] = False
    data["memory"] = memory
    data["latent_pose_loss_weight"] = latent_pose_loss_weight
    return PolicyBCCfg.from_dict(data)


def _predictor(history: int = 3, trained: bool = True) -> LatentPredictor:
    th.manual_seed(0)
    predictor = LatentPredictor(
        LatentPredictorCfg(enabled=True, action_history=history, hidden_dim=16),
        features_dim=5,
        state_obs_dim=4,
        action_dim=2,
    )
    if trained:
        th.nn.init.normal_(predictor.correction[-1].weight)
    return predictor


def _policy(predictor: bool = True, history: int = 3) -> Policy:
    th.manual_seed(0)
    cfg = _policy_cfg(1.0, type="identity")
    cfg.latent_predictor = LatentPredictorCfg(
        enabled=predictor, action_history=history, hidden_dim=16
    )
    return Policy(
        cfg_policy=cfg,
        action_dim=2,
        state_obs_dim=4,
        num_cameras=3,
        image_height=16,
        image_width=16,
        device=CPU,
    ).eval()


def _chunk() -> tuple[th.Tensor, ...]:
    rgb, state = th.rand(STEPS, NUM_ENVS, 9, 16, 16), th.rand(STEPS, NUM_ENVS, 4)
    starts = th.zeros(STEPS, NUM_ENVS, dtype=th.bool)
    starts[0] = True
    starts[3, 1] = True
    return rgb, state, starts


def test_previous_actions_are_the_newest_first_within_the_episode():
    actions = th.arange(1.0, 6.0).view(5, 1, 1).expand(5, 2, 1)
    starts = th.zeros(5, 2, dtype=th.bool)
    starts[3, 1] = True
    past = previous_actions(actions, starts, 3)[..., 0]
    assert past[:, 0].tolist() == [
        [0, 0, 0],
        [1, 0, 0],
        [2, 1, 0],
        [3, 2, 1],
        [4, 3, 2],
    ]
    # the env 1 begins an episode at the step 3: nothing from before it
    assert past[3:, 1].tolist() == [[0, 0, 0], [4, 0, 0]]
    assert previous_actions(actions, starts, 0).shape == (5, 2, 0, 1)


@pytest.mark.parametrize("history", [0, 1, 3])
def test_steps_match_the_sequence(history):
    predictor = _predictor(history)
    features, state_obs = th.rand(STEPS, NUM_ENVS, 5), th.rand(STEPS, NUM_ENVS, 4)
    actions = th.rand(STEPS, NUM_ENVS, 2)
    starts = th.zeros(STEPS, NUM_ENVS, dtype=th.bool)
    starts[2, 0] = starts[5, 2] = True
    state, steps = predictor.initial_state(NUM_ENVS, CPU), []
    for t in range(STEPS):
        state = predictor.reset(state, starts[t])
        y, state = predictor.step(features[t], state_obs[t], state)
        # the student's own action first, then what the env executed
        state = predictor.push_action(state, th.zeros(NUM_ENVS, 2))
        state = state.with_last_action(actions[t])
        steps.append(y)
    chunk, _ = predictor.sequence(
        features,
        state_obs,
        previous_actions(actions, starts, history),
        predictor.initial_state(NUM_ENVS, CPU).hidden,
        starts,
    )
    assert th.allclose(chunk, th.stack(steps), atol=1e-6)


def test_the_loss_trains_the_predictor_only():
    predictor = _predictor()
    features = th.rand(STEPS, NUM_ENVS, 5, requires_grad=True)
    y, _ = predictor.sequence(
        features,
        th.rand(STEPS, NUM_ENVS, 4),
        th.zeros(STEPS, NUM_ENVS, 3, 2),
        th.zeros(NUM_ENVS, 16),
        th.zeros(STEPS, NUM_ENVS, dtype=th.bool),
    )
    clean_latent_loss(y, features, th.rand(STEPS, NUM_ENVS, 5)).backward()
    assert features.grad is None or features.grad.abs().sum() == 0
    assert all(p.grad.abs().sum() > 0 for p in predictor.parameters())


def test_the_prediction_recovers_a_feature_lost_during_a_freeze():
    """x moves by the last action; for 3 steps its feature is frozen: only the history tells it."""
    th.manual_seed(0)
    predictor = LatentPredictor(
        LatentPredictorCfg(enabled=True, action_history=3, hidden_dim=32), 1, 1, 1
    )
    optimizer = th.optim.Adam(predictor.parameters(), lr=3e-3)

    def rollout():
        actions = th.rand(12, 64, 1) * 2 - 1
        x = th.cat([th.zeros(1, 64, 1), actions[:-1].cumsum(0)])
        seen = x.clone()
        seen[8:11] = x[8]
        starts = th.zeros(12, 64, dtype=th.bool)
        starts[0] = True
        y, _ = predictor.sequence(
            seen,
            th.zeros_like(x),
            previous_actions(actions, starts, 3),
            th.zeros(64, 32),
            starts,
        )
        return y, seen, x

    for _ in range(300):
        y, seen, x = rollout()
        optimizer.zero_grad()
        clean_latent_loss(y, seen, x).backward()
        optimizer.step()
    with th.no_grad():
        y, seen, x = rollout()
    assert (y - x)[10].abs().mean() < 0.4 * (seen - x)[10].abs().mean()


def test_policy_steps_match_its_chunks_after_the_burn_in():
    pytest.importorskip("enc_mem_dec")
    policy = _policy()
    th.nn.init.normal_(policy.predictor.correction[-1].weight, std=0.1)
    rgb, state, starts = _chunk()
    memory, steps = policy.initial_memory_state(NUM_ENVS), []
    with th.no_grad():
        for t in range(STEPS):
            action, memory = policy.step(rgb[t], state[t], memory, starts[t])
            steps.append(action)
        steps = th.stack(steps)
        chunk = policy.sequence(
            rgb, state, starts, 2, executed_actions=steps.clamp(-1.0, 1.0)
        )
    assert th.allclose(chunk, steps[2:], atol=1e-5)
    with pytest.raises(ValueError, match="executed"):
        policy.sequence(rgb, state, starts, 2)


def test_predictor_needs_the_identity_memory():
    cfg = _policy_cfg(type="none")
    cfg.latent_predictor = LatentPredictorCfg(enabled=True)
    with pytest.raises(ValueError, match="identity"):
        Policy(
            cfg_policy=cfg,
            action_dim=2,
            state_obs_dim=4,
            num_cameras=3,
            image_height=16,
            image_width=16,
            device=CPU,
        )


def _runner(policy: Policy) -> BehaviorCloningRunner:
    runner = object.__new__(BehaviorCloningRunner)
    runner.device = CPU
    runner.cfg_train = SimpleNamespace(
        ema_decay=0.9,
        policy=SimpleNamespace(
            multimodal=SimpleNamespace(
                dynamics=SimpleNamespace(kl_weight=0.0, reward_weight=0.0)
            ),
            latent_predictor=LatentPredictorCfg(enabled=True, loss_weight=2.0),
        ),
    )
    runner._policy = policy
    runner._ema_policy = copy.deepcopy(policy)
    runner._ema_steps = 0
    runner._optimizer = th.optim.Adam(policy.parameters(), lr=1e-3)
    runner._current_iter = 7
    runner._best_model_score = (0.5, 1.0)
    runner._best_model_iter = 7
    runner._warn_on_config_mismatch = lambda cfg: None
    return runner


def test_a_finished_student_continues_with_the_predictor(tmp_path):
    pytest.importorskip("enc_mem_dec")
    rgb, state, starts = _chunk()
    executed = th.rand(STEPS, NUM_ENVS, 2)
    old = _runner(_policy(predictor=False))
    old._policy.sequence(rgb, state, starts, 0).square().mean().backward()
    old._optimizer.step()
    old._ema_policy.load_state_dict(old._policy.state_dict())
    old.save(tmp_path / "checkpoint_7.pt")

    new = _runner(_policy())
    new.load(tmp_path / "checkpoint_7.pt")
    with th.no_grad():
        expected = old._policy.sequence(rgb, state, starts, 0)
        for policy in (new._policy, new._ema_policy):
            actions = policy.sequence(rgb, state, starts, 0, executed_actions=executed)
            assert th.allclose(actions, expected, atol=1e-6)

    # a training step through the runner's own chunk code: the predictor learns, the copy still works
    batch = {
        "rgb_obs": rgb,
        "robot_pose": state,
        "episode_starts": starts,
        "executed_actions": executed,
        "rewards": th.zeros(STEPS, NUM_ENVS),
        "clean_latents": th.stack(
            [new._ema_policy.clean_features(r, s) for r, s in zip(rgb + 0.3, state)]
        ),
        "burn_in": 2,
    }
    before = copy.deepcopy(new._policy.state_dict())
    for _ in range(2):
        actions, _, _ = new._predict_chunk_actions(batch)
        world_model = new._weighted_world_model_loss()
        clean = new._world_model_losses["clean_latent"]
        assert world_model.item() == pytest.approx(2.0 * clean.item(), rel=1e-5)
        new._optimizer.zero_grad()
        world_model.backward()
        assert all(
            p.grad is None or p.grad.abs().sum() == 0
            for name, p in new._policy.named_parameters()
            if not name.startswith("predictor.")
        )
        new._optimizer.step()
    after = new._policy.state_dict()
    assert not th.equal(
        after["predictor.rnn.weight_hh"], before["predictor.rnn.weight_hh"]
    )
    copy.deepcopy(new._policy)
    new.save(tmp_path / "checkpoint_8.pt")
    again = _runner(_policy())
    again.load(tmp_path / "checkpoint_8.pt")
    for name, value in again._policy.state_dict().items():
        assert th.equal(value, after[name])


def test_buffer_gives_the_clean_latents_of_the_same_steps():
    sizes = {
        "num_envs": 2,
        "img_shape": (3, 2, 2),
        "state_dim": 1,
        "action_dim": 2,
        "dtype": th.float32,
        "image_dtype": th.uint8,
    }
    buffer = ExperienceBuffer(max_size=8, clean_latent_dim=3, **sizes)
    for t in range(11):
        step = {
            "rgb_obs": th.zeros(2, 3, 2, 2),
            "robot_pose": th.full((2, 1), float(t)),
            "object_poses": th.zeros(2, 7),
            "actions": th.zeros(2, 2),
        }
        buffer.add(**step, clean_latents=th.full((2, 3), float(t)))
    for batch in buffer.get_sequence_batches(2, 1, sequence_length=3, burn_in=2):
        assert th.equal(batch["clean_latents"][..., :1], batch["robot_pose"])
    with pytest.raises(ValueError, match="clean"):
        buffer.add(**step)
    extra = ExperienceBuffer.estimate_bytes(max_size=8, clean_latent_dim=3, **sizes)
    assert extra - ExperienceBuffer.estimate_bytes(max_size=8, **sizes) == 8 * 2 * 3 * 4

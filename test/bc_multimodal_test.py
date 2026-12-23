import math

import pytest
import torch as th
import yaml
from bc_memory_test import CPU, DEFAULT_BC_CFG, _TrainingEnv, _TrainingLogger

from aegis_gym.config.types import BCCfg, PolicyBCCfg
from aegis_gym.runners.bc_policy import (
    ExperienceBuffer,
    Policy,
    _stack_past_actions,
    camera_modality,
)
from aegis_gym.runners.bc_runner import BehaviorCloningRunner

pytest.importorskip("enc_mem_dec.multimodal")

STATE_OBS = ["tcp_pose", "reference_offset"]
STATE_DIMS = {"tcp_pose": 7, "reference_offset": 2}
FUSIONS = ["concat", "poe", "gpoe"]


def _multimodal(fusion: str, **kwargs) -> dict:
    return {
        "fusion": fusion,
        "feature_dim": 8,
        "latent_dim": 6,
        "state_hidden_dims": [16],
        "gate_hidden_dim": 12,
        **kwargs,
    }


def _policy_cfg(multimodal: dict, memory: dict | None = None, **policy) -> PolicyBCCfg:
    data = yaml.safe_load(DEFAULT_BC_CFG.read_text())["policy"]
    data |= {
        "action_head_state_obs_dim": None,
        "use_pose_head": False,
        "state_obs": STATE_OBS,
        "memory": memory or {"type": "none"},
        "multimodal": multimodal,
        **policy,
    }
    return PolicyBCCfg.from_dict(data)


def _policy(fusion: str, memory: dict | None = None, **multimodal) -> Policy:
    th.manual_seed(0)
    return Policy(
        cfg_policy=_policy_cfg(_multimodal(fusion, **multimodal), memory),
        action_dim=2,
        state_obs_dim=9,
        num_cameras=3,
        image_height=16,
        image_width=16,
        device=CPU,
        state_obs_dims=STATE_DIMS,
    )


def _inputs(batch: int = 4) -> tuple[th.Tensor, th.Tensor]:
    return th.rand(batch, 9, 16, 16), th.rand(batch, 9)


@pytest.mark.parametrize("fusion", FUSIONS)
def test_multimodal_policy_has_an_encoder_per_camera_and_state_input(fusion):
    policy = _policy(fusion)
    assert policy.vision_encoder is None and policy.feature_fusion is None
    names = [camera_modality(i) for i in range(3)] + STATE_OBS
    assert policy.multimodal.encoders.names == names
    rgb, state = _inputs()
    actions = policy(rgb, state)
    assert actions.shape == (4, 2)
    features = policy.last_fusion.features
    assert set(features) == set(names)
    expected_dim = 5 * 8 if fusion == "concat" else 6
    assert policy.action_head[0].in_features == expected_dim


def test_each_state_input_reaches_its_own_encoder():
    policy = _policy("concat").eval()
    rgb, state = _inputs()
    with th.no_grad():
        policy(rgb, state)
        before = {k: v.clone() for k, v in policy.last_fusion.features.items()}
        shifted = state.clone()
        shifted[:, 7:] += 1.0  # reference_offset only
        policy(rgb, shifted)
    after = policy.last_fusion.features
    assert th.equal(before["tcp_pose"], after["tcp_pose"])
    assert th.equal(before[camera_modality(0)], after[camera_modality(0)])
    assert not th.allclose(before["reference_offset"], after["reference_offset"])


def test_each_camera_reaches_its_own_encoder():
    policy = _policy("concat").eval()
    rgb, state = _inputs()
    with th.no_grad():
        policy(rgb, state)
        before = {k: v.clone() for k, v in policy.last_fusion.features.items()}
        changed = rgb.clone()
        changed[:, 3:6] = th.rand(4, 3, 16, 16)  # the second camera's channels
        policy(changed, state)
    after = policy.last_fusion.features
    assert th.equal(before[camera_modality(0)], after[camera_modality(0)])
    assert th.equal(before[camera_modality(2)], after[camera_modality(2)])
    assert not th.allclose(before[camera_modality(1)], after[camera_modality(1)])


@pytest.mark.parametrize("fusion", ["poe", "gpoe"])
def test_the_student_acts_on_the_joint_mean_and_trains_on_a_sample(fusion):
    policy = _policy(fusion)  # training mode, as in the collection
    rgb, state = _inputs()
    with th.inference_mode():
        acting = [policy(rgb, state) for _ in range(2)]
    assert th.equal(acting[0], acting[1])
    training = [policy(rgb, state) for _ in range(2)]
    assert not th.allclose(training[0], training[1])
    kl = policy.expert_kl()
    assert kl is not None and kl.requires_grad and kl.item() > 0


@pytest.mark.parametrize("fusion", ["poe", "gpoe"])
def test_fusion_stats_share_the_joint_between_the_modalities(fusion):
    policy = _policy(fusion, prior_expert=True)
    policy(*_inputs())
    stats = policy.fusion_stats()
    names = [camera_modality(i) for i in range(3)] + STATE_OBS + ["prior"]
    assert math.isclose(sum(stats[f"share_{n}"] for n in names), 1.0, rel_tol=1e-5)
    if fusion == "gpoe":
        assert math.isclose(sum(stats[f"weight_{n}"] for n in names), 1.0, rel_tol=1e-5)
        # the gate starts with equal weights
        assert all(
            math.isclose(stats[f"weight_{n}"], 1 / len(names), rel_tol=1e-5)
            for n in names
        )
        # equal weights in every dim: no specialisation
        assert math.isclose(stats["dim_entropy"], 1.0, rel_tol=1e-5)
        assert math.isclose(stats["dim_maxw"], 1 / len(names), rel_tol=1e-5)
        assert math.isclose(
            sum(stats[f"dimfrac_{n}"] for n in names), 1.0, rel_tol=1e-5
        )
    else:
        assert not any(k.startswith(("weight_", "dim")) for k in stats)


def test_fusion_stats_see_one_expert_owning_each_dim():
    policy = _policy("gpoe")
    policy(*_inputs())
    names = [camera_modality(i) for i in range(3)] + STATE_OBS
    out = policy.last_fusion
    latent_dim = out.log_weights.shape[-1]
    # dims 0..L/2-1 owned by the scene camera, the rest by the first state input
    owner = th.where(th.arange(latent_dim) < latent_dim // 2, 0, 3)
    weights = th.nn.functional.one_hot(owner, len(names)).T.float()
    out.log_weights = weights.clamp_min(1e-12).log().expand_as(out.log_weights).clone()
    stats = policy.fusion_stats()
    assert stats["dim_entropy"] < 1e-3 and math.isclose(
        stats["dim_maxw"], 1.0, rel_tol=1e-5
    )
    assert math.isclose(stats[f"dimfrac_{names[0]}"], 0.5, rel_tol=1e-5)
    assert math.isclose(stats[f"dimfrac_{names[3]}"], 0.5, rel_tol=1e-5)


def test_concat_has_no_experts():
    policy = _policy("concat")
    policy(*_inputs())
    assert policy.expert_kl() is None and policy.fusion_stats() == {}


def test_multimodal_with_a_memory_on_chunks():
    memory = {
        "type": "gru",
        "hidden_dim": 8,
        "residual": True,
        "sequence_length": 3,
        "burn_in": 2,
    }
    policy = _policy("gpoe", memory)
    assert policy.memory.input_dim == 6
    rgb = th.rand(5, 2, 9, 16, 16)
    state = th.rand(5, 2, 9)
    starts = th.zeros(5, 2, dtype=th.bool)
    starts[0] = True
    actions = policy.sequence(rgb, state, starts, burn_in=2)
    assert actions.shape == (3, 2, 2)
    # the KL of the trained steps (after the burn-in), with gradients
    assert policy.expert_kl().requires_grad


def test_multimodal_config_errors():
    cfg = _policy_cfg(_multimodal("gpoe"))
    kwargs = {
        "action_dim": 2,
        "num_cameras": 3,
        "image_height": 16,
        "image_width": 16,
        "device": CPU,
    }
    with pytest.raises(ValueError, match="state_obs_dims"):
        Policy(cfg_policy=cfg, state_obs_dim=9, **kwargs)
    with pytest.raises(ValueError, match="don't match"):
        Policy(
            cfg_policy=cfg, state_obs_dim=9, state_obs_dims={"tcp_pose": 9}, **kwargs
        )
    with pytest.raises(ValueError, match="use_pose_head"):
        Policy(
            cfg_policy=_policy_cfg(_multimodal("gpoe"), use_pose_head=True),
            state_obs_dim=9,
            state_obs_dims=STATE_DIMS,
            **kwargs,
        )
    # one state input: its dimension is the state_obs_dim
    single = _policy_cfg(_multimodal("poe"), state_obs=["tcp_pose"])
    policy = Policy(cfg_policy=single, state_obs_dim=7, **kwargs)
    assert policy.multimodal.encoders.names[-1] == "tcp_pose"


def _training_runner(
    tmp_path,
    fusion: str,
    kl_weight: float,
    memory: dict,
    policy: dict | None = None,
    **multimodal,
) -> BehaviorCloningRunner:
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
        "state_obs": STATE_OBS,
        "memory": memory,
        "multimodal": _multimodal(fusion, kl_weight=kl_weight, **multimodal),
    } | (policy or {})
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
        state_obs_dim=9,
        num_cameras=3,
        image_height=16,
        image_width=16,
        device=CPU,
        state_obs_dims=STATE_DIMS,
    )
    runner._optimizer = th.optim.Adam(runner._policy.parameters(), lr=1e-3)
    runner._buffer = ExperienceBuffer(
        num_envs=env.num_envs,
        max_size=cfg.buffer_size,
        img_shape=(9, 16, 16),
        state_dim=9,
        action_dim=2,
        dtype=th.float32,
        image_dtype=th.uint8,
    )
    return runner


@pytest.mark.parametrize(
    "memory",
    [{"type": "none"}, {"type": "identity", "sequence_length": 4, "burn_in": 4}],
    ids=["none", "identity"],
)
@pytest.mark.parametrize(
    "fusion,kl_weight", [("concat", 0.0), ("poe", 0.0), ("gpoe", 0.01)]
)
def test_training_iterations_update_the_multimodal_student(
    tmp_path, fusion, kl_weight, memory
):
    runner = _training_runner(tmp_path, fusion, kl_weight, memory)
    before = {k: v.clone() for k, v in runner._policy.state_dict().items()}
    runner.learn(num_learning_iterations=5)

    scalars = runner.logger.scalars
    assert len(scalars["Loss/action"]) == 5
    assert all(math.isfinite(v) for v in scalars["Loss/total"])
    after = runner._policy.state_dict()
    changed = {k for k in before if not th.equal(before[k], after[k])}
    for name in runner._policy.multimodal.encoders.names:
        assert any(
            k.startswith(f"multimodal.encoders.encoders.{name}.") for k in changed
        ), name
    if fusion == "concat":
        assert "Loss/expert_kl" not in scalars and "BC/expert_kl" not in scalars
        return
    assert any(k.startswith("multimodal.heads.") for k in changed)
    assert all(math.isfinite(v) and v > 0 for v in scalars["BC/expert_kl"])
    expected_kl_loss = [kl_weight * v for v in scalars["BC/expert_kl"]]
    assert scalars["Loss/expert_kl"] == pytest.approx(expected_kl_loss)
    assert len(scalars["BC/fusion_share_camera_0"]) == 5
    if fusion == "gpoe":
        assert any(k.startswith("multimodal.gate.") for k in changed)
        assert len(scalars["BC/fusion_weight_reference_offset"]) == 5


def test_modality_dropout_leaves_modalities_out_in_training_only():
    policy = _policy("gpoe", modality_dropout=0.5).train()
    rgb, state = _inputs(256)

    policy(rgb, state)
    weights = policy.last_fusion.weights  # [B, experts, latent]
    left_out = (weights == 0).all(dim=-1)
    with th.no_grad():
        policy.eval()(rgb, state)

    assert 0.3 < left_out.float().mean() < 0.6
    assert (~left_out).any(dim=1).all()  # at least one modality stays
    assert not (policy.last_fusion.weights == 0).any()


def test_modality_dropout_only_of_the_named_modalities():
    policy = _policy(
        "gpoe", modality_dropout=1.0, modality_dropout_names=["camera_0"]
    ).train()
    rgb, state = _inputs(32)

    policy(rgb, state)
    left_out = (policy.last_fusion.weights == 0).all(dim=-1)

    assert left_out[:, 0].all() and not left_out[:, 1:].any()


def test_modality_dropout_overrides_the_probability_of_the_named_modalities():
    policy = _policy(
        "gpoe",
        modality_dropout=0.1,
        modality_dropout_override_names=["tcp_pose"],
        modality_dropout_override_probs=[0.6],
    ).train()
    rgb, state = _inputs(2048)

    policy(rgb, state)
    left_out = (policy.last_fusion.weights == 0).all(dim=-1).float().mean(dim=0)
    names = policy.multimodal.encoders.names

    assert 0.55 < left_out[names.index("tcp_pose")] < 0.65
    others = [left_out[i] for i, n in enumerate(names) if n != "tcp_pose"]
    assert all(0.06 < p < 0.14 for p in others)


def test_modality_dropout_is_the_same_on_all_the_steps_of_a_chunk():
    policy = _policy("gpoe", modality_dropout=0.5).train()
    rgb, state = th.rand(5, 32, 9, 16, 16), th.rand(5, 32, 9)

    policy._chunk_features(rgb, state)
    left_out = (policy.last_fusion.weights == 0).all(dim=-1).view(5, 32, -1)

    assert (left_out == left_out[:1]).all()


DYNAMICS = {
    "enabled": True,
    "kl_weight": 0.1,
    "reward_weight": 0.5,
    "hidden_dims": [16],
}
IDENTITY = {"type": "identity", "sequence_length": 4, "burn_in": 4}


@pytest.mark.parametrize("dropout", [0.0, 0.3], ids=["all", "modality_dropout"])
def test_training_with_the_world_model_updates_its_transitions_and_rewards(
    tmp_path, dropout
):
    runner = _training_runner(
        tmp_path, "gpoe", 0.01, IDENTITY, dynamics=DYNAMICS, modality_dropout=dropout
    )
    before = {k: v.clone() for k, v in runner._policy.state_dict().items()}

    runner.learn(num_learning_iterations=3)

    scalars = runner.logger.scalars
    for name in ("BC/world_model_dynamics_kl", "BC/world_model_reward_nll"):
        assert len(scalars[name]) == 3 and all(math.isfinite(v) for v in scalars[name])
    after = runner._policy.state_dict()
    changed = {k for k in before if not th.equal(before[k], after[k])}
    assert any(k.startswith("dynamics.transitions.joint.") for k in changed)
    assert any(k.startswith("dynamics.rewards.camera_0.") for k in changed)


def _world_model_policy(detach: bool, **dynamics) -> Policy:
    th.manual_seed(0)
    return Policy(
        cfg_policy=_policy_cfg(
            _multimodal(
                "gpoe", dynamics=DYNAMICS | {"detach_policy": detach} | dynamics
            ),
            IDENTITY,
        ),
        action_dim=2,
        state_obs_dim=9,
        num_cameras=3,
        image_height=16,
        image_width=16,
        device=CPU,
        state_obs_dims=STATE_DIMS,
    ).train()


def _encoder_grad(policy: Policy) -> float:
    return sum(
        p.grad.abs().sum().item()
        for p in policy.multimodal.encoders.parameters()
        if p.grad is not None
    )


def test_past_actions_are_stacked_within_the_episode():
    actions = th.arange(1.0, 6.0).reshape(5, 1, 1)
    starts = th.tensor([True, False, False, True, False]).unsqueeze(-1)

    stacked = _stack_past_actions(actions, starts, length=3)

    assert stacked[:, 0].tolist() == [
        [1.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [3.0, 2.0, 1.0],
        [4.0, 0.0, 0.0],
        [5.0, 4.0, 0.0],
    ]


def test_world_model_predicts_from_the_last_actions():
    policy = _world_model_policy(detach=False, action_history=3)
    starts = th.zeros(4, 3, dtype=th.bool)
    policy.sequence(th.rand(4, 3, 9, 16, 16), th.rand(4, 3, 9), starts, burn_in=0)
    actions = th.rand(4, 3, 2, requires_grad=True)

    losses = policy.world_model_losses(actions, th.rand(4, 3), starts)
    losses["dynamics_kl"].backward()

    assert actions.grad[0].abs().sum() > 0
    with pytest.raises(ValueError, match="action_history"):
        _prior_policy(action_history=3)


@pytest.mark.parametrize("detach", [False, True])
def test_detached_policy_trains_the_encoders_only_by_the_world_model(detach):
    policy = _world_model_policy(detach)
    rgb, state = th.rand(4, 3, 9, 16, 16), th.rand(4, 3, 9)
    starts = th.zeros(4, 3, dtype=th.bool)

    actions = policy.sequence(rgb, state, starts, burn_in=0)
    actions.sum().backward(retain_graph=True)
    action_grad = _encoder_grad(policy)
    policy.zero_grad()
    losses = policy.world_model_losses(th.rand(4, 3, 2), th.rand(4, 3), starts)
    (losses["dynamics_kl"] + losses["reward_nll"]).backward()

    assert (action_grad == 0.0) == detach
    assert _encoder_grad(policy) > 0.0


def test_free_nats_reach_the_world_model_and_clip_its_kl():
    th.manual_seed(0)
    dynamics = DYNAMICS | {"kl_balance": 0.8, "free_nats": 1e6}
    policy = Policy(
        cfg_policy=_policy_cfg(_multimodal("gpoe", dynamics=dynamics), IDENTITY),
        action_dim=2,
        state_obs_dim=9,
        num_cameras=3,
        image_height=16,
        image_width=16,
        device=CPU,
        state_obs_dims=STATE_DIMS,
    ).train()
    rgb, state = th.rand(4, 3, 9, 16, 16), th.rand(4, 3, 9)
    starts = th.zeros(4, 3, dtype=th.bool)

    policy.sequence(rgb, state, starts, burn_in=0)
    losses = policy.world_model_losses(th.rand(4, 3, 2), th.rand(4, 3), starts)

    assert policy.dynamics.kl_balance == 0.8
    # the experts' mean plus the joint KL, each clipped
    assert losses["dynamics_kl"].item() == pytest.approx(2e6)


def test_a_transition_into_an_episode_start_is_not_counted():
    policy = _world_model_policy(detach=False)
    rgb, state = th.rand(2, 3, 9, 16, 16), th.rand(2, 3, 9)
    starts = th.ones(2, 3, dtype=th.bool)

    policy.sequence(rgb, state, starts, burn_in=0)
    losses = policy.world_model_losses(th.rand(2, 3, 2), th.rand(2, 3), starts)

    # Cross-episode transition is masked out of dynamics_kl, while the terminal step's reward is kept.
    assert losses["dynamics_kl"].item() == 0.0
    assert losses["reward_nll"].item() != 0.0


def test_the_world_model_needs_experts_and_a_memory():
    with pytest.raises(ValueError, match="dynamics"):
        _policy("gpoe", dynamics=DYNAMICS)
    with pytest.raises(ValueError, match="dynamics"):
        _policy("concat", IDENTITY, dynamics=DYNAMICS)


def _prior_policy(**dynamics) -> Policy:
    th.manual_seed(0)
    return Policy(
        cfg_policy=_policy_cfg(
            _multimodal("gpoe", dynamics=DYNAMICS | {"prior_expert": True} | dynamics),
            IDENTITY,
        ),
        action_dim=2,
        state_obs_dim=9,
        num_cameras=3,
        image_height=16,
        image_width=16,
        device=CPU,
        state_obs_dims=STATE_DIMS,
    )


def test_the_prior_expert_is_missing_at_the_start_and_weighted_after():
    policy = _prior_policy().eval()
    rgb, state = th.rand(4, 2, 9, 16, 16), th.rand(4, 2, 9)
    starts = th.zeros(4, 2, dtype=th.bool)
    starts[0] = True
    starts[2, 1] = True

    with th.no_grad():
        policy.sequence(
            rgb, state, starts, burn_in=0, executed_actions=th.rand(4, 2, 2)
        )
    weights = policy.last_fusion.weights.view(4, 2, policy.multimodal.num_experts, -1)
    dynamics = len(
        policy.multimodal.encoders.names
    )  # the extra expert after the modalities

    missing = (weights[:, :, dynamics] == 0).all(dim=-1)
    assert missing.tolist() == [
        [True, True],
        [False, False],
        [False, True],
        [False, False],
    ]


def test_the_prior_step_loop_matches_the_sequence():
    policy = _prior_policy().eval()
    rgb, state = th.rand(5, 2, 9, 16, 16), th.rand(5, 2, 9)
    starts = th.zeros(5, 2, dtype=th.bool)
    starts[0] = True
    starts[3, 1] = True

    with th.no_grad():
        memory = policy.initial_memory_state(2)
        stepped = []
        for t in range(5):
            action, memory = policy.step(rgb[t], state[t], memory, starts[t])
            stepped.append(action)
        executed = th.stack(stepped).clamp(-1.0, 1.0)
        actions = policy.sequence(
            rgb, state, starts, burn_in=0, executed_actions=executed
        )

    assert th.allclose(actions, th.stack(stepped), atol=1e-5)


def test_episode_start_does_not_leak_previous_episode_latent_to_prior():
    policy = _prior_policy(prior_input="moments").train()
    rgb, state = th.rand(3, 2, 9, 16, 16), th.rand(3, 2, 9, requires_grad=True)
    starts = th.zeros(3, 2, dtype=th.bool)
    starts[0] = True
    starts[2] = True  # episode resets at step 2

    actions = policy.sequence(
        rgb, state, starts, burn_in=0, executed_actions=th.rand(3, 2, 2)
    )
    # Neither step 2's action nor its (masked) prior may differentiate back into steps 0..1
    prior_step2, _ = policy._chunk_priors[2]
    (actions[2].square().sum() + prior_step2.mean.square().sum()).backward()
    assert th.count_nonzero(state.grad[:2]) == 0


def test_poe_observation_posterior_and_fusion_stats_preserve_poe_contract():
    from aegis_gym.runners.bc_policy import _observation_posterior

    policy = Policy(
        cfg_policy=_policy_cfg(
            _multimodal(
                "poe",
                prior_expert=True,
                dynamics=DYNAMICS | {"prior_expert": True},
            ),
            IDENTITY,
        ),
        action_dim=2,
        state_obs_dim=9,
        num_cameras=3,
        image_height=16,
        image_width=16,
        device=CPU,
        state_obs_dims=STATE_DIMS,
    ).eval()
    rgb, state = th.rand(3, 2, 9, 16, 16), th.rand(3, 2, 9)
    starts = th.zeros(3, 2, dtype=th.bool)
    starts[0] = True

    with th.no_grad():
        policy.sequence(
            rgb, state, starts, burn_in=0, executed_actions=th.zeros(3, 2, 2)
        )
    out = policy.last_fusion
    assert out.log_weights is None and out.weights is None

    # fusion_stats must not emit bogus gPoE weight/entropy metrics for PoE
    stats = policy.fusion_stats()
    assert "share_camera_0" in stats and "share_dynamics" in stats
    assert not any(k.startswith(("weight_", "dimfrac_", "dim_")) for k in stats)

    # At step 0 dynamics is absent -> observation posterior with static prior matches full joint
    M = len(policy.multimodal.encoders.names)
    obs_post = _observation_posterior(out, M, include_static_prior=True)
    assert th.allclose(obs_post.mean[:2], out.joint.mean[:2], atol=1e-5)
    assert th.allclose(obs_post.log_var[:2], out.joint.log_var[:2], atol=1e-5)


def test_moments_prior_does_not_double_count_joint_dynamics_kl():
    policy = _prior_policy(prior_input="moments").train()
    rgb, state = th.rand(4, 2, 9, 16, 16), th.rand(4, 2, 9)
    starts = th.zeros(4, 2, dtype=th.bool)
    starts[0] = True

    policy.sequence(rgb, state, starts, burn_in=0, executed_actions=th.rand(4, 2, 2))
    losses = policy.world_model_losses(th.rand(4, 2, 2), th.rand(4, 2), starts)
    losses["dynamics_kl"].backward()

    assert all(
        p.grad is None or th.count_nonzero(p.grad) == 0
        for p in policy.dynamics.transitions["joint"].parameters()
    )
    assert any(
        p.grad is not None and th.count_nonzero(p.grad) > 0
        for p in policy.prior_transition.parameters()
    )


def test_the_prior_expert_trains_with_the_world_model(tmp_path):
    runner = _training_runner(
        tmp_path, "gpoe", 0.01, IDENTITY, dynamics=DYNAMICS | {"prior_expert": True}
    )
    before = {k: v.clone() for k, v in runner._policy.state_dict().items()}

    runner.learn(num_learning_iterations=2)

    scalars = runner.logger.scalars
    assert all(math.isfinite(v) for v in scalars["BC/world_model_dynamics_kl"])
    assert len(scalars["BC/fusion_weight_dynamics"]) == 2
    after = runner._policy.state_dict()
    assert any(
        not th.equal(before[k], after[k])
        for k in before
        if k.startswith("dynamics.transitions.joint.")
    )


def test_the_world_model_target_excludes_the_prior_expert():
    policy = _prior_policy().train()
    rgb, state = th.rand(4, 3, 9, 16, 16), th.rand(4, 3, 9)
    starts = th.zeros(4, 3, dtype=th.bool)
    starts[0] = True

    policy.sequence(rgb, state, starts, burn_in=0, executed_actions=th.rand(4, 3, 2))
    losses = policy.world_model_losses(th.rand(4, 3, 2), th.rand(4, 3), starts)

    # with the prior expert in the target, a collapse makes the KL ~0 at once; here it stays positive
    assert losses["dynamics_kl"].item() > 0.0
    losses["dynamics_kl"].backward()
    assert _encoder_grad(policy) > 0.0


def test_the_prior_expert_drops_out_per_chunk_in_training_only():
    policy = _prior_policy()
    policy._cfg.multimodal.dynamics.prior_dropout = 1.0
    rgb, state = th.rand(4, 8, 9, 16, 16), th.rand(4, 8, 9)
    starts = th.zeros(4, 8, dtype=th.bool)
    dynamics = len(policy.multimodal.encoders.names)

    policy.train().sequence(
        rgb, state, starts, burn_in=0, executed_actions=th.rand(4, 8, 2)
    )
    trained = policy.last_fusion.weights.view(4, 8, policy.multimodal.num_experts, -1)[
        1:, :, dynamics
    ]
    with th.no_grad():
        policy.eval().sequence(
            rgb, state, starts, burn_in=0, executed_actions=th.rand(4, 8, 2)
        )
    acting = policy.last_fusion.weights.view(4, 8, policy.multimodal.num_experts, -1)[
        1:, :, dynamics
    ]

    assert (trained == 0).all() and (acting > 0).all()


def test_the_moments_prior_carries_the_joint_mean_and_log_variance():
    policy = _prior_policy(prior_input="moments").eval()
    latent_dim = policy._cfg.multimodal.latent_dim
    assert policy.prior_transition is not None
    memory = policy.initial_memory_state(2)
    assert memory.latent.shape == (2, 2 * latent_dim)
    rgb, state = th.rand(2, 9, 16, 16), th.rand(2, 9)
    with th.no_grad():
        _, memory = policy.step(rgb, state, memory, th.ones(2, dtype=th.bool))
        joint = policy.last_fusion.joint
        assert th.allclose(memory.latent, th.cat([joint.mean, joint.log_var], dim=-1))
        actions = policy.sequence(
            th.rand(4, 2, 9, 16, 16),
            th.rand(4, 2, 9),
            th.zeros(4, 2, dtype=th.bool),
            burn_in=1,
            executed_actions=th.zeros(4, 2, 2),
        )
    assert actions.shape == (3, 2, 2)
    with pytest.raises(ValueError, match="prior_input"):
        _prior_policy(prior_input="latent")


def test_the_action_rate_is_logged_and_its_loss_trains_with_a_memory(tmp_path):
    runner = _training_runner(
        tmp_path, "gpoe", 0.0, IDENTITY, policy={"action_rate_loss_weight": 1.0}
    )
    runner.learn(num_learning_iterations=2)

    rates = runner.logger.scalars["BC/action_rate"]
    assert len(rates) == 2 and all(math.isfinite(v) and v >= 0 for v in rates)


def test_the_action_rate_loss_needs_a_memory(tmp_path):
    with pytest.raises(ValueError, match="action_rate_loss_weight"):
        _training_runner(
            tmp_path,
            "gpoe",
            0.0,
            {"type": "none"},
            policy={"action_rate_loss_weight": 1.0},
        )


def test_the_moments_prior_trains_with_its_kl(tmp_path):
    runner = _training_runner(
        tmp_path,
        "gpoe",
        0.01,
        IDENTITY,
        dynamics=DYNAMICS | {"prior_expert": True, "prior_input": "moments"},
    )
    before = {k: v.clone() for k, v in runner._policy.state_dict().items()}
    runner.learn(num_learning_iterations=2)
    after = runner._policy.state_dict()
    assert all(
        math.isfinite(v) for v in runner.logger.scalars["BC/world_model_dynamics_kl"]
    )
    assert any(
        not th.equal(before[k], after[k])
        for k in before
        if k.startswith("prior_transition.")
    )


def test_a_trained_moments_student_can_be_deep_copied_for_the_evaluation():
    import copy

    policy = _prior_policy(prior_input="moments").train()
    rgb, state = th.rand(4, 2, 9, 16, 16), th.rand(4, 2, 9)
    policy.sequence(
        rgb,
        state,
        th.zeros(4, 2, dtype=th.bool),
        burn_in=0,
        executed_actions=th.rand(4, 2, 2),
    )
    with pytest.raises(RuntimeError):
        copy.deepcopy(policy)  # the graph's tensors cached by the training pass
    policy.clear_transient_state()
    clone = copy.deepcopy(policy)
    assert clone.prior_transition is not None


def test_the_per_expert_pose_decoders_read_each_camera_expert(tmp_path):
    cfg = _policy_cfg(_multimodal("gpoe"), IDENTITY)
    cfg.expert_pose_loss_weight = 1.0
    cfg.expert_pose_modalities = ["camera_1", "camera_2"]
    policy = Policy(
        cfg_policy=cfg,
        action_dim=2,
        state_obs_dim=9,
        num_cameras=3,
        image_height=16,
        image_width=16,
        device=CPU,
        state_obs_dims=STATE_DIMS,
    )
    rgb, state = th.rand(4, 2, 9, 16, 16), th.rand(4, 2, 9)
    policy.sequence(rgb, state, th.zeros(4, 2, dtype=th.bool), burn_in=0)
    preds = policy.predict_expert_poses((4, 2))
    assert set(preds) == {"camera_1", "camera_2"} and all(
        p.shape == (4, 2, 4) for p in preds.values()
    )
    cfg.expert_pose_modalities = ["camera_9"]
    with pytest.raises(ValueError, match="expert_pose_modalities"):
        Policy(
            cfg_policy=cfg,
            action_dim=2,
            state_obs_dim=9,
            num_cameras=3,
            image_height=16,
            image_width=16,
            device=CPU,
            state_obs_dims=STATE_DIMS,
        )


def test_the_per_expert_pose_decoders_train_and_log_their_errors(tmp_path):
    assert (
        _training_runner(tmp_path, "gpoe", 0.0, IDENTITY)._policy.expert_pose_heads
        is None
    )
    runner = _training_runner(
        tmp_path,
        "gpoe",
        0.0,
        IDENTITY,
        policy={
            "expert_pose_loss_weight": 1.0,
            "expert_pose_modalities": ["camera_1", "camera_2"],
        },
    )
    before = {k: v.clone() for k, v in runner._policy.state_dict().items()}
    runner.learn(num_learning_iterations=2)
    after = runner._policy.state_dict()
    assert any(
        not th.equal(before[k], after[k])
        for k in before
        if k.startswith("expert_pose_heads.camera_1")
    )
    assert len(runner.logger.scalars["BC/expert_pose_err_cm_camera_1"]) == 2


def test_modality_dropout_overrides_work_when_base_dropout_is_zero_and_reject_unknown_names():
    policy = Policy(
        cfg_policy=_policy_cfg(
            _multimodal(
                "gpoe",
                modality_dropout=0.0,
                modality_dropout_override_names=["tcp_pose"],
                modality_dropout_override_probs=[1.0],
            ),
            IDENTITY,
        ),
        action_dim=2,
        state_obs_dim=9,
        num_cameras=3,
        image_height=16,
        image_width=16,
        device=CPU,
        state_obs_dims=STATE_DIMS,
    ).train()

    present = policy._modality_presence(batch_size=4, device=CPU)
    assert present is not None
    assert not present["tcp_pose"].any()
    assert present["camera_0"].all()

    with pytest.raises(ValueError, match="modality_dropout_override_names"):
        Policy(
            cfg_policy=_policy_cfg(
                _multimodal(
                    "gpoe",
                    modality_dropout_override_names=["cam_scene"],
                    modality_dropout_override_probs=[0.5],
                ),
                IDENTITY,
            ),
            action_dim=2,
            state_obs_dim=9,
            num_cameras=3,
            image_height=16,
            image_width=16,
            device=CPU,
            state_obs_dims=STATE_DIMS,
        )


def test_identity_memory_skips_burn_in_without_prior_expert(tmp_path):
    runner = _training_runner(tmp_path, "gpoe", 0.0, IDENTITY | {"burn_in": 4})
    runner._collect_with_rl_teacher()
    batches = list(runner._training_batches())
    assert all(b["burn_in"] == 0 for b in batches)

    policy = runner._policy.train()
    calls = []
    orig = policy._chunk_features

    def spy(rgb, state):
        calls.append(rgb.shape[0])
        return orig(rgb, state)

    policy._chunk_features = spy
    out = policy.sequence(
        th.rand(6, 2, 9, 16, 16),
        th.rand(6, 2, 9),
        th.zeros(6, 2, dtype=th.bool),
        burn_in=2,
    )
    assert out.shape == (4, 2, 2)
    assert calls == [4]  # burn_in=2 frames were not encoded


def test_collection_runs_in_eval_and_records_dagger_executed_action_in_prior_state(
    tmp_path,
):
    from aegis_gym.runners.bc_policy import PriorMemoryState

    runner = _training_runner(
        tmp_path,
        "gpoe",
        0.0,
        IDENTITY,
        dynamics=DYNAMICS | {"prior_expert": True},
    )
    runner._use_teacher_mixing = True
    runner._clip_teacher_actions = True
    runner._memory_state = None
    # Force teacher takeover on every step (huge teacher action)
    runner._teacher = lambda obs: th.full((runner.env.num_envs, 2), 10.0)

    seen_training_flags = []
    orig_step = runner._policy.step

    def spy_step(*args, **kwargs):
        seen_training_flags.append(runner._policy.training)
        return orig_step(*args, **kwargs)

    runner._policy.step = spy_step
    runner._policy.train()
    runner._collect_with_rl_teacher()

    assert seen_training_flags and all(not f for f in seen_training_flags)
    assert runner._policy.training  # restored after collection
    assert isinstance(runner._memory_state, PriorMemoryState)
    # Executed (clamped teacher) action [1.0, 1.0], not student action
    assert th.allclose(
        runner._memory_state.action, th.ones_like(runner._memory_state.action)
    )


def test_expert_pose_loss_masks_dropped_modalities_and_logs_in_total(tmp_path):
    runner = _training_runner(
        tmp_path,
        "gpoe",
        0.01,
        IDENTITY,
        dynamics=DYNAMICS,
        modality_dropout=0.0,
        modality_dropout_override_names=["camera_1"],
        modality_dropout_override_probs=[1.0],
        policy={
            "expert_pose_loss_weight": 1.0,
            "expert_pose_modalities": ["camera_1", "camera_2"],
            "action_rate_loss_weight": 0.5,
        },
    )
    before = {k: v.clone() for k, v in runner._policy.state_dict().items()}
    runner.learn(num_learning_iterations=1)
    after = runner._policy.state_dict()

    # camera_1 was dropped on 100% of samples -> its pose head must not change
    assert all(
        th.equal(before[k], after[k])
        for k in before
        if k.startswith("expert_pose_heads.camera_1.")
    )
    # camera_2 was present -> its pose head must update
    assert any(
        not th.equal(before[k], after[k])
        for k in before
        if k.startswith("expert_pose_heads.camera_2.")
    )

    scalars = runner.logger.scalars
    assert "BC/expert_pose_err_cm_camera_1" not in scalars
    assert len(scalars["BC/expert_pose_err_cm_camera_2"]) == 1
    expected_total = sum(
        scalars[k][0]
        for k in (
            "Loss/action",
            "Loss/pose",
            "Loss/recon",
            "Loss/expert_pose",
            "Loss/expert_kl",
            "Loss/world_model",
            "Loss/action_rate",
        )
    )
    assert scalars["Loss/total"][0] == pytest.approx(expected_total, rel=1e-5)


def _cnn(norm: str, **kwargs) -> th.nn.Sequential:
    from aegis_gym.config.types.bc import VisionEncoderCfg

    layers = yaml.safe_load(DEFAULT_BC_CFG.read_text())["policy"]["vision_encoder"]
    cfg = VisionEncoderCfg.from_dict(layers | {"norm": norm} | kwargs)
    return Policy._build_cnn(cfg)


def test_the_vision_encoder_norm_is_batch_by_default_or_group():
    batch = _cnn("batch")
    group = _cnn("group", norm_groups=4)

    assert any(isinstance(m, th.nn.BatchNorm2d) for m in batch)
    assert not any(isinstance(m, th.nn.BatchNorm2d) for m in group)
    assert all(m.num_groups == 4 for m in group if isinstance(m, th.nn.GroupNorm))
    # the same layer indices: a checkpoint maps to either variant by its parameter names
    assert [type(m) for m in batch][::3] == [type(m) for m in group][::3]


def test_the_group_norm_encodes_each_image_on_its_own_in_training():
    th.manual_seed(0)
    cnn = _cnn("group").train()
    images = th.rand(4, 3, 16, 16)

    alone = cnn(images[:1])
    in_batch = cnn(images)[:1]

    assert th.allclose(alone, in_batch, atol=1e-5)


@pytest.mark.parametrize(
    "norm, kwargs",
    [("layer", {}), ("group", {"norm_groups": 3})],
    ids=["unknown", "groups"],
)
def test_a_wrong_vision_encoder_norm_is_rejected(norm, kwargs):
    with pytest.raises(ValueError):
        _cnn(norm, **kwargs)


def test_a_multimodal_student_with_group_norm_cameras_trains_and_acts():
    data = yaml.safe_load(DEFAULT_BC_CFG.read_text())["policy"]["vision_encoder"]
    cfg = _policy_cfg(_multimodal("gpoe"), vision_encoder=data | {"norm": "group"})
    th.manual_seed(0)
    policy = Policy(
        cfg_policy=cfg,
        action_dim=2,
        state_obs_dim=9,
        num_cameras=3,
        image_height=16,
        image_width=16,
        device=CPU,
        state_obs_dims=STATE_DIMS,
    )
    rgb, state = _inputs()

    policy.train()(rgb, state).sum().backward()
    with th.no_grad():
        actions = policy.eval()(rgb, state)

    assert actions.shape == (4, 2)
    assert not any(isinstance(m, th.nn.BatchNorm2d) for m in policy.modules())
    assert any(isinstance(m, th.nn.GroupNorm) for m in policy.modules())

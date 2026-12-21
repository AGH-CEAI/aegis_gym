import pytest
import torch as th
from tensordict import TensorDict

import aegis_gym.config  # noqa: F401
from aegis_gym.config.types import RLCfg

pytest.importorskip("enc_mem_dec.multimodal")

from rsl_rl.algorithms import PPO

from aegis_gym.runners.gpoe_actor import (
    GPOE_ACTOR_CLASS,
    GPoEMLPModel,
)

OBS_DIM, NUM_ACTIONS, LATENT_DIM = 14, 6, 8
EXPERTS = {"tcp": [0, 4], "goal": [4, 10], "reference": [10, 14]}


def _obs(batch: int = 5) -> TensorDict:
    return TensorDict({"policy": th.randn(batch, OBS_DIM)}, batch_size=batch)


def _actor(**gpoe) -> GPoEMLPModel:
    return GPoEMLPModel(
        _obs(),
        {"actor": ["policy"]},
        "actor",
        NUM_ACTIONS,
        hidden_dims=[32, 16],
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
        gpoe={"experts": EXPERTS, "latent_dim": LATENT_DIM, "feature_dim": 16} | gpoe,
    )


def test_actor_shapes_and_latent():
    actor = _actor()
    obs = _obs()
    assert actor(obs).shape == (5, NUM_ACTIONS)
    assert actor(obs, stochastic_output=True).shape == (5, NUM_ACTIONS)
    mean, log_var = actor.latent_distribution(obs)
    assert mean.shape == log_var.shape == (5, LATENT_DIM)
    assert actor.last_fusion.experts.mean.shape == (5, len(EXPERTS) + 1, LATENT_DIM)
    # the head acts on the joint's mean: the deterministic action of the latent is the forward's
    th.testing.assert_close(actor.action_from_latent(mean), actor(obs))


def test_latent_is_deterministic_in_training():
    actor = _actor().train()
    obs = _obs()
    th.testing.assert_close(actor.get_latent(obs), actor.get_latent(obs))


def test_poe_joint_is_the_precision_weighted_product():
    actor = _actor(fusion="poe", prior_expert=False)
    obs = _obs()
    mean, log_var = actor.latent_distribution(obs)
    experts = actor.last_fusion.experts
    precision = (-experts.log_var).exp()
    th.testing.assert_close(log_var, -precision.sum(dim=-2).log())
    th.testing.assert_close(
        mean, (precision * experts.mean).sum(dim=-2) / precision.sum(dim=-2)
    )


@pytest.mark.parametrize(
    "experts", [{}, {"tcp": [0, 20]}, {"tcp": [3, 3]}], ids=["none", "out", "empty"]
)
def test_invalid_expert_slices(experts):
    with pytest.raises(ValueError):
        _actor(experts=experts)


def test_gpoe_config_is_required():
    with pytest.raises(ValueError):
        GPoEMLPModel(_obs(), {"actor": ["policy"]}, "actor", NUM_ACTIONS)


def test_default_rl_config_keeps_the_mlp_actor():
    from aegis_gym.config import ConfigManager

    cfg = RLCfg.from_dict(ConfigManager._get_default_config_dict()["rl"])
    assert cfg.policy.actor.class_name == "MLPModel"
    assert cfg.policy.actor.gpoe is None
    # an older stored config without the key
    data = cfg.as_dict()
    del data["policy"]["actor"]["gpoe"]
    assert RLCfg.from_dict(data).policy.actor.gpoe is None


def test_ppo_update_with_the_gpoe_actor():
    """One PPO rollout + update through rsl_rl with the gPoE actor (resolved by its class name)."""

    class _Env:
        num_envs, num_actions = 16, NUM_ACTIONS

    obs = _obs(_Env.num_envs)
    cfg = {
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": 1,
            "num_mini_batches": 2,
        },
        "actor": {
            "class_name": GPOE_ACTOR_CLASS,
            "hidden_dims": [32],
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
            "gpoe": {"experts": EXPERTS, "latent_dim": LATENT_DIM},
        },
        "critic": {"class_name": "MLPModel", "hidden_dims": [32]},
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "num_steps_per_env": 4,
        "multi_gpu": None,
    }
    alg = PPO.construct_algorithm(obs, _Env(), cfg, device="cpu")
    assert isinstance(alg.get_policy(), GPoEMLPModel)
    fusion_before = [p.clone() for p in alg.get_policy().fusion.parameters()]
    for _ in range(4):
        alg.act(obs)
        alg.process_env_step(obs, th.randn(_Env.num_envs), th.zeros(_Env.num_envs), {})
    alg.compute_returns(obs)
    alg.update()
    changed = [
        not th.equal(a, b)
        for a, b in zip(fusion_before, alg.get_policy().fusion.parameters())
    ]
    assert any(changed)

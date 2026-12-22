"""The MVDeepMDP actor (FusionReadoutModel) and WorldModelPPO on fake feature maps."""

import pytest
import torch as th
from tensordict import TensorDict

pytest.importorskip("enc_mem_dec.multimodal")
pytest.importorskip("enc_mem_dec.readouts")

from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage

from aegis_gym.runners.mvdeepmdp import FusionReadoutModel, WorldModelPPO

NUM_ENVS, STEPS, ACTIONS = 6, 5, 3
GROUPS = {"actor": ["policy", "z_a", "z_b"], "critic": ["critic"]}
READOUT = {"class_name": "enc_mem_dec.readouts:AttentionPool", "num_heads": 2}


def _obs(batch: int = NUM_ENVS) -> TensorDict:
    return TensorDict(
        {
            "policy": th.randn(batch, 7),
            "z_a": th.randn(batch, 8, 4, 4).half(),
            "z_b": th.randn(batch, 8, 4, 4).half(),
            "critic": th.randn(batch, 10),
        },
        batch_size=batch,
    )


def _actor(fusion: str = "gpoe", world_model: bool = True, detach: bool = False):
    return FusionReadoutModel(
        _obs(),
        GROUPS,
        "actor",
        ACTIONS,
        readout_cfg=READOUT,
        fusion_cfg={
            "fusion": fusion,
            "latent_dim": 16,
            "feature_dim": 16,
            "state_hidden_dims": [32],
            "gate_hidden_dim": 32,
            "detach_policy": detach,
        },
        world_model_cfg={"hidden_dims": [32]} if world_model else None,
        hidden_dims=[32],
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0},
    )


@pytest.mark.parametrize("fusion", ["concat", "poe", "gpoe"])
def test_actor_acts_on_the_fused_latent(fusion):
    actor = _actor(fusion, world_model=fusion != "concat")
    out = actor(_obs(), stochastic_output=True)
    assert out.shape == (NUM_ENVS, ACTIONS)
    assert actor.fusion.encoders.names == ["z_a", "z_b", "proprio"]


def test_detach_policy_keeps_the_ppo_gradient_off_the_encoders():
    actor = _actor(detach=True)
    actor(_obs()).sum().backward()
    assert all(p.grad is None for p in actor.world_model_parameters())
    assert any(p.grad is not None for p in actor.mlp.parameters())


def test_world_model_ppo_trains_the_encoders_on_rollout_transitions():
    actor = _actor(detach=True)
    critic = MLPModel(_obs(), GROUPS, "critic", 1, hidden_dims=[16])
    storage = RolloutStorage("rl", NUM_ENVS, STEPS, _obs(), [ACTIONS], "cpu")
    ppo = WorldModelPPO(
        actor,
        critic,
        storage,
        num_mini_batches=1,
        num_learning_epochs=1,
        world_model={"num_updates": 2, "envs_per_batch": 4},
    )
    obs = _obs()
    for t in range(STEPS):
        ppo.act(obs)
        obs = _obs()
        dones = th.zeros(NUM_ENVS, dtype=th.long)
        dones[0] = int(t == 1)
        ppo.process_env_step(obs, th.full((NUM_ENVS,), float(t)), dones, {})
    assert th.equal(ppo.wm_rewards[:, 0], th.arange(STEPS, dtype=th.float))
    ppo.compute_returns(obs)
    before = [p.detach().clone() for p in actor.fusion.parameters()]
    losses = ppo.update()
    assert {
        "wm_dynamics_kl",
        "wm_reward_nll",
        "wm_expert_kl",
        "wm_weight_proprio",
    } <= set(losses)
    assert any(
        not th.equal(b, p)
        for b, p in zip(before, actor.fusion.parameters(), strict=True)
    )


def test_world_model_needs_experts():
    with pytest.raises(ValueError):
        _actor("concat", world_model=True)

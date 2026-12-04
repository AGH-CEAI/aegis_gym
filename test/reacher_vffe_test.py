"""Camera model and observation assembly of ``reacher_vffe`` (no simulator needed)."""

import pytest
import torch as th
from tensordict import TensorDict

pytest.importorskip("enc_mem_dec")

from aegis_gym.config.types import Modality
from aegis_gym.envs.reacher_vffe_env import ReacherVffeEnv, build_camera_model

CFG = {
    "weights": None,
    "precision": "fp32",
    "native_hw": [64, 64],
}  # random weights: no download, CPU


def test_camera_model_is_frozen_and_deterministic():
    model = build_camera_model({**CFG, "readout": "spatial_softmax"})
    frames = th.randint(0, 256, (2, 3, 48, 48), dtype=th.uint8)
    with th.inference_mode():
        z1, z2 = model(frames), model(frames)
    assert z1.shape == (
        2,
        2 * 128,
    )  # resnet18 layer2: 128 channels, x and y per channel
    assert th.equal(z1, z2)
    assert not model.training


def test_channel_projection_reduces_channels(tmp_path):
    c = 128
    q, _ = th.linalg.qr(th.randn(c, c))
    path = tmp_path / "pca.pt"
    th.save(
        {
            "pca_mean": th.zeros(c),
            "pca_components": q.T,
            "pca_explained": th.full((c,), 1 / c),
        },
        path,
    )
    model = build_camera_model(
        {**CFG, "readout": "mean_pool", "pca_stats": str(path), "pca_dim": 8}
    )
    with th.inference_mode():
        z = model(th.randint(0, 256, (3, 3, 64, 64), dtype=th.uint8))
    assert z.shape == (3, 8)


def test_actor_sees_tcp_and_z_while_critic_keeps_state():
    env = ReacherVffeEnv.__new__(
        ReacherVffeEnv
    )  # bypass the scene: only the observation assembly is tested
    env._scene = None
    env._camera_model = build_camera_model({**CFG, "readout": "mean_pool"})
    env.extras = {"observations": {}}
    n = 4
    obs = TensorDict(
        {
            Modality.TCP_POSE.value: th.rand(n, 7),
            Modality.OBJECT_POSE.value: th.rand(n, 7),
            Modality.CAMERA_SCENE_RGB.value: th.rand(n, 3, 48, 48),
        },
        batch_size=[n],
    )
    actor = env._build_agent_observations(obs)
    assert actor.shape == (n, 7 + 128)
    assert th.equal(actor[:, :7], obs[Modality.TCP_POSE.value])
    assert env.extras["observations"]["critic"].shape == (
        n,
        3 + 4 + 3 + 4,
    )  # privileged state of ReacherEnv
    assert not actor.is_inference()  # usable in the PPO update


def test_rslrl_observations_have_policy_and_critic_groups():
    env = ReacherVffeEnv.__new__(ReacherVffeEnv)
    env._scene = None
    env._camera_model = build_camera_model({**CFG, "readout": "mean_pool"})
    env.extras, env.num_envs, env.device = {"observations": {}}, 2, "cpu"
    obs = TensorDict(
        {
            Modality.TCP_POSE.value: th.rand(2, 7),
            Modality.OBJECT_POSE.value: th.rand(2, 7),
            Modality.CAMERA_SCENE_RGB.value: th.rand(2, 3, 32, 32),
        },
        batch_size=[2],
    )
    td = env._format_rslrl_observations(env._build_agent_observations(obs))
    assert set(td.keys()) == {"policy", "critic"}
    assert td["policy"].shape == (2, 7 + 128) and td["critic"].shape == (2, 14)

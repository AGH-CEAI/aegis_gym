"""Camera model and observation assembly of ``reacher_vffe`` (no simulator needed)."""

import pytest
import torch as th
from tensordict import TensorDict

# enc_mem_dec is installed separately (not a dependency of aegis_gym), with the frozen encoders and readouts
pytest.importorskip("enc_mem_dec.frozen")
pytest.importorskip("enc_mem_dec.readouts")

from aegis_gym.config.types import Modality
from aegis_gym.envs.reacher_vffe_env import (
    CAMERA_MODALITIES,
    ReacherVffeEnv,
    build_camera_model,
)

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
    env._set_cameras(["scene"])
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
    env._set_cameras(["scene"])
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


def _fake_env(readout: str, n: int, cameras=("scene", "tool_left", "tool_right")):
    env = ReacherVffeEnv.__new__(ReacherVffeEnv)
    env._scene = None
    env._set_cameras(list(cameras))
    env._camera_model = build_camera_model({**CFG, "readout": readout})
    env.extras, env.num_envs, env.device = {"observations": {}}, n, "cpu"
    obs = TensorDict(
        {
            Modality.TCP_POSE.value: th.rand(n, 7),
            Modality.OBJECT_POSE.value: th.rand(n, 7),
            **{m.value: th.rand(n, 3, 48, 48) for m in CAMERA_MODALITIES.values()},
        },
        batch_size=[n],
    )
    return env, obs


def test_three_cameras_by_default_and_rendered_only_when_configured():
    env = ReacherVffeEnv.__new__(ReacherVffeEnv)
    env._scene = None
    env._set_cameras(["scene", "tool_left", "tool_right"])
    front = {Modality.CAMERA_FRONT_RGB}
    assert set(CAMERA_MODALITIES.values()) - front <= env.DEFAULT_MODALITIES
    assert not front & env.DEFAULT_MODALITIES
    env._set_cameras(["scene"])
    assert Modality.CAMERA_TOOL_LEFT_RGB not in env.DEFAULT_MODALITIES
    with pytest.raises(ValueError):
        env._set_cameras(["wrist"])


def test_vector_readout_concatenates_cameras_in_order():
    env, obs = _fake_env("mean_pool", n=3)
    actor = env._build_agent_observations(obs)
    assert actor.shape == (3, 7 + 3 * 128)
    for i, camera in enumerate(["scene", "tool_left", "tool_right"]):
        alone = env.encode(
            obs[CAMERA_MODALITIES[camera].value]
        )  # batched pass == per-camera pass
        th.testing.assert_close(actor[:, 7 + 128 * i : 7 + 128 * (i + 1)], alone)


def test_attention_pool_camera_model_ends_at_the_feature_map():
    model = build_camera_model({**CFG, "readout": "attention_pool"})
    with th.inference_mode():
        z = model(th.randint(0, 256, (2, 3, 48, 48), dtype=th.uint8))
    assert z.shape == (2, 128, 8, 8)  # resnet18 layer2 at 64 px: stride 8
    assert not model.training


def test_attention_pool_observation_groups():
    env, obs = _fake_env("attention_pool", n=3)
    td = env._format_rslrl_observations(env._build_agent_observations(obs))
    maps = ["z_scene", "z_tool_left", "z_tool_right"]
    assert set(td.keys()) == {"policy", "critic", *maps}
    assert th.equal(td["policy"], obs[Modality.TCP_POSE.value])
    for group in maps:
        assert (
            td[group].shape == (3, 128, 8, 8) and td[group].dtype == th.float32
        )  # fp32 camera model
        assert not td[
            group
        ].is_inference()  # stored in the rollout, used in the PPO update
    assert not th.equal(td["z_scene"], td["z_tool_left"])
    env._map_dtype = (
        th.float16
    )  # precision fp16: the maps are stored as the camera sends them
    td = env._format_rslrl_observations(env._build_agent_observations(obs))
    assert all(td[group].dtype == th.float16 for group in maps)
    assert td["critic"].shape == (3, 14)


def test_readout_model_from_the_attn_preset_trains_the_attention_pool():
    """The preset's actor (ReadoutModel + AttentionPool) builds on the env groups and gets gradients in the pool."""
    from pathlib import Path

    import yaml
    from rsl_rl.utils import resolve_callable

    preset = yaml.safe_load(
        (
            Path(__file__).parent.parent
            / "aegis_gym/config/presets/reacher_vffe_attn.yaml"
        ).read_text()
    )
    rl = preset["rl"]
    assert (
        preset["env"]["env_specific_dict"]["camera_encoder"]["readout"]
        == "attention_pool"
    )
    env, obs = _fake_env("attention_pool", n=4)
    td = env._format_rslrl_observations(env._build_agent_observations(obs))
    actor_cfg = dict(rl["policy"]["actor"])
    cls = resolve_callable(actor_cfg.pop("class_name"))
    actor = cls(td, rl["obs_groups"], "actor", 6, **actor_cfg)
    out = actor(td)
    assert out.shape == (4, 6)
    out.sum().backward()
    assert set(actor.readouts) == {
        "z_scene",
        "z_tool_left",
        "z_tool_right",
    }  # one pool per camera
    for readout in actor.readouts.values():
        assert readout.queries.grad is not None
        assert readout.queries.grad.abs().sum() > 0
    assert actor.obs_dim == 7  # only the TCP pose is a 1D group
    half = td.clone()
    for (
        group
    ) in actor.readouts:  # maps stored in FP16 (the camera's precision) are accepted
        half[group] = td[group].half()
    th.testing.assert_close(actor(half), out.detach(), atol=1e-2, rtol=1e-2)


def _recurrent_actor(td, num_actions=6):
    from aegis_gym.runners.readout_model import RecurrentReadoutModel

    return RecurrentReadoutModel(
        td,
        {"actor": ["policy", "z_scene"], "critic": ["critic"]},
        "actor",
        num_actions,
        readout_cfg={
            "class_name": "enc_mem_dec.readouts:AttentionPool",
            "num_heads": 4,
            "num_queries": 1,
        },
        hidden_dims=[32],
        rnn_type="gru",
        rnn_hidden_dim=16,
    )


def test_recurrent_readout_batch_update_matches_the_rollout():
    """The padded-trajectory update (masks + saved hidden state, as rsl_rl's recurrent PPO) gives the actions of the
    step-by-step rollout with the memory reset at the dones; gradients reach the readout and the RNN."""
    from rsl_rl.utils import split_and_pad_trajectories

    th.manual_seed(0)
    T, n = 5, 3
    env, _ = _fake_env("attention_pool", n=n, cameras=("scene",))
    steps = []
    for _ in range(T):
        _, obs = _fake_env("attention_pool", n=n, cameras=("scene",))
        steps.append(env._format_rslrl_observations(env._build_agent_observations(obs)))
    dones = th.zeros(T, n)
    dones[1, 0] = 1  # env 0: a new episode from step 2
    dones[3, 2] = 1
    actor = _recurrent_actor(steps[0])
    assert actor.is_recurrent

    rollout, hidden = [], []
    with th.no_grad():
        for t in range(T):
            h = actor.get_hidden_state()
            hidden.append(th.zeros(1, n, 16) if h is None else h.clone())
            rollout.append(actor(steps[t]))
            actor.reset(dones[t])
    rollout = th.stack(rollout)  # (T, n, actions)

    batch = th.stack(steps)  # TensorDict (T, n)
    padded, masks = split_and_pad_trajectories(batch, dones.unsqueeze(-1))
    # the hidden state at the first step of every trajectory, in the order of split_and_pad_trajectories
    last_was_done = th.zeros(T, n, dtype=th.bool)
    last_was_done[0] = True
    last_was_done[1:] = dones[:-1].bool()
    h0 = th.stack(hidden).permute(2, 0, 1, 3)[last_was_done.T].transpose(1, 0)
    out = actor(padded, masks=masks, hidden_state=h0.contiguous())
    th.testing.assert_close(out, rollout, atol=1e-5, rtol=1e-5)

    out.sum().backward()
    assert actor.readouts["z_scene"].queries.grad.abs().sum() > 0
    assert all(p.grad is not None for p in actor.rnn.parameters())


def test_reset_policy_memory_resets_only_recurrent_policies():
    from aegis_gym.runners.policy_preview import reset_policy_memory

    env, obs = _fake_env("attention_pool", n=2, cameras=("scene",))
    td = env._format_rslrl_observations(env._build_agent_observations(obs))
    actor = _recurrent_actor(td)
    with th.no_grad():
        actor(td)
    reset_policy_memory(actor, th.tensor([1.0, 0.0]))
    h = actor.get_hidden_state()
    assert th.all(h[:, 0] == 0) and th.any(h[:, 1] != 0)
    reset_policy_memory(actor)
    assert actor.get_hidden_state() is None
    reset_policy_memory(lambda o: o)  # a plain callable: no-op


def test_canonicalize_tcp_pose_quat_matches_genesis_and_flips_ros_tf2_antipodal():
    from aegis_gym.envs.reacher_vffe_env import canonicalize_tcp_pose_quat

    genesis_pose = th.tensor([[0.2805, 0.1337, 0.2104, -5e-5, -1.0, -6.6e-4, 3.8e-4]])
    ros_tf2_pose = th.tensor([[0.2805, 0.1337, 0.2104, 5e-5, 1.0, 6.6e-4, -3.8e-4]])
    assert th.equal(canonicalize_tcp_pose_quat(genesis_pose), genesis_pose)
    th.testing.assert_close(canonicalize_tcp_pose_quat(ros_tf2_pose), genesis_pose)

    env, obs = _fake_env("attention_pool", n=1)
    env._canonicalize_tcp_quat = True
    obs[Modality.TCP_POSE.value] = ros_tf2_pose
    actor_obs = env._build_agent_observations(obs)
    th.testing.assert_close(actor_obs, genesis_pose)


def test_per_camera_image_augmenter_alters_features_only_when_active():
    from pathlib import Path

    import yaml

    from aegis_gym.config.types import DomainRandomizationCfg
    from aegis_gym.envs.utils.image_aug import PerCameraImageAugmenter

    preset = yaml.safe_load(
        (
            Path(__file__).parent.parent
            / "aegis_gym/config/presets/reacher_vffe_attn_realdr.yaml"
        ).read_text()
    )
    dr_cfg = DomainRandomizationCfg.from_dict(preset["dr"])
    env, obs = _fake_env("attention_pool", n=4)
    for m in CAMERA_MODALITIES.values():
        obs[m.value] = th.full((4, 3, 48, 48), 0.5)
    env._image_augmenter = PerCameraImageAugmenter(
        cameras=env._cameras,
        num_envs=4,
        image_hw=(48, 48),
        cfg=dr_cfg.image_aug,
        device="cpu",
    )
    clean_td = env._format_rslrl_observations(
        env._build_agent_observations(obs)
    ).clone()

    th.manual_seed(123)
    env._image_augmenter.resample(th.tensor([0, 2]))
    aug_td = env._format_rslrl_observations(env._build_agent_observations(obs)).clone()
    assert th.equal(aug_td["z_scene"][1], clean_td["z_scene"][1])
    assert th.equal(aug_td["z_tool_left"][3], clean_td["z_tool_left"][3])
    assert not th.equal(aug_td["z_tool_left"][0], clean_td["z_tool_left"][0])
    assert not th.equal(aug_td["z_tool_left"][0], aug_td["z_tool_right"][0])

    env._image_augmenter.clear_all()
    restored_td = env._format_rslrl_observations(env._build_agent_observations(obs))
    assert th.equal(restored_td["z_tool_left"], clean_td["z_tool_left"])


def test_two_tool_realdr_preset_builds_actor():
    from pathlib import Path

    import yaml
    from rsl_rl.utils import resolve_callable

    preset = yaml.safe_load(
        (
            Path(__file__).parent.parent
            / "aegis_gym/config/presets/reacher_vffe_attn_2tool_realdr.yaml"
        ).read_text()
    )
    cams = preset["env"]["env_specific_dict"]["camera_encoder"]["cameras"]
    assert cams == ["tool_left", "tool_right"]
    env, obs = _fake_env("attention_pool", n=2, cameras=cams)
    td = env._format_rslrl_observations(env._build_agent_observations(obs))
    assert set(td.keys()) == {"policy", "critic", "z_tool_left", "z_tool_right"}
    actor_cfg = dict(preset["rl"]["policy"]["actor"])
    cls = resolve_callable(actor_cfg.pop("class_name"))
    actor = cls(td, preset["rl"]["obs_groups"], "actor", 6, **actor_cfg)
    assert actor(td).shape == (2, 6)


def test_sceneaug_textures_lighting_glare_and_3d_distractor_clearance():
    from pathlib import Path

    import yaml

    from aegis_gym.config.types import DomainRandomizationCfg
    from aegis_gym.envs.utils.image_aug import PerCameraImageAugmenter

    preset = yaml.safe_load(
        (
            Path(__file__).parent.parent
            / "aegis_gym/config/presets/reacher_vffe_attn_sceneaug.yaml"
        ).read_text()
    )
    dr_cfg = DomainRandomizationCfg.from_dict(preset["dr"])
    aug = PerCameraImageAugmenter(
        cameras=["scene", "tool_left", "tool_right"],
        num_envs=8,
        image_hw=(64, 64),
        cfg=dr_cfg.image_aug,
        device="cpu",
    )
    # Neutral cream table (0.95, 0.94, 0.92) with a crimson target patch (0.85, 0.02, 0.02) in the middle
    frames = (
        th.tensor([0.95, 0.94, 0.92]).view(1, 3, 1, 1).expand(24, 3, 64, 64).clone()
    )
    frames[:, :, 28:36, 28:36] = th.tensor([0.85, 0.02, 0.02]).view(1, 3, 1, 1)

    th.manual_seed(7)
    aug.resample(th.arange(8))
    out1 = aug(frames)
    out2 = aug(frames)
    assert out1.shape == (24, 3, 64, 64)
    assert out1.min() >= 0.0 and out1.max() <= 1.0
    # Temporal lighting jitter + glare shimmer varies frame to frame within an episode
    assert not th.allclose(out1, out2)
    # Spatial texture / lighting / glare creates non-uniform background variance on the formerly flat table
    bg_patch = out1[:8, :, 4:20, 4:20]
    assert bg_patch.std() > 0.04

    # 3D distractor clearance pushes solid blocks outside clearance radius of goal_pose and hides in nominal
    class _DummyBox:
        def __init__(self):
            self.last_pose = None

        def set_pose(self, pose, envs_idx=None):
            self.last_pose = pose.clone()

    env, _ = _fake_env("attention_pool", n=16)
    env.table_size = (0.8, 0.8, 0.75)
    env.workbench_size = (0.8, 0.8, 0.75)
    env.goal_pose = th.zeros((16, 7))
    env.goal_pose[:, 0] = 0.45
    env.goal_pose[:, 1] = 0.05
    b_block = _DummyBox()
    env._distractors = [(b_block, (0.05, 0.05, 0.03), 0.12)]
    th.manual_seed(0)
    env._randomize_distractors(th.arange(16))
    poses = b_block.last_pose
    on_table = poses[:, 2] > -0.5
    assert on_table.any()
    dists = th.linalg.vector_norm(
        poses[on_table, :2] - env.goal_pose[on_table, :2], dim=-1
    )
    assert (dists >= 0.119).all()
    env._hide_distractors()
    assert (b_block.last_pose[:, 2] == -1.0).all()


def test_sceneaug_q4_preset_builds_four_query_actor():
    from pathlib import Path

    import yaml
    from rsl_rl.utils import resolve_callable

    preset = yaml.safe_load(
        (
            Path(__file__).parent.parent
            / "aegis_gym/config/presets/reacher_vffe_attn_sceneaug_q4.yaml"
        ).read_text()
    )
    cams = preset["env"]["env_specific_dict"]["camera_encoder"]["cameras"]
    env, obs = _fake_env("attention_pool", n=2, cameras=cams)
    td = env._format_rslrl_observations(env._build_agent_observations(obs))
    actor_cfg = dict(preset["rl"]["policy"]["actor"])
    cls = resolve_callable(actor_cfg.pop("class_name"))
    actor = cls(td, preset["rl"]["obs_groups"], "actor", 6, **actor_cfg)
    assert actor.readouts["z_scene"].queries.shape[1] == 4
    assert actor._readout_dim == 3 * 4 * 128
    assert actor(td).shape == (2, 6)

    from aegis_gym.config.types import DomainRandomizationCfg

    eval_dr = yaml.safe_load(
        (
            Path(__file__).parent.parent
            / "aegis_gym/config/presets/eval_sceneaug_dr.yaml"
        ).read_text()
    )
    assert "rl" not in eval_dr
    assert DomainRandomizationCfg.from_dict(eval_dr["dr"]).image_aug.glare_prob == 0.80

    q4w = yaml.safe_load(
        (
            Path(__file__).parent.parent
            / "aegis_gym/config/presets/reacher_vffe_attn_sceneaug_q4w.yaml"
        ).read_text()
    )
    q4w_aug = DomainRandomizationCfg.from_dict(q4w["dr"]).image_aug
    assert q4w_aug.bg_texture_prob == 0.0
    assert q4w_aug.scene_bg_texture_prob == 0.88


def test_clean_consistency_pairs_pulls_augmented_towards_clean():
    """The consistency loss (rsl_rl Symmetry mirror loss) compares the actor on the augmented maps with its detached
    output on the clean maps ``zc_<camera>``."""
    import torch as th
    from rsl_rl.extensions import Symmetry
    from tensordict import TensorDict

    from aegis_gym.envs.reacher_vffe_env import clean_consistency_pairs

    obs = TensorDict(
        {
            "policy": th.randn(4, 7),
            "z_scene": th.randn(4, 2, 3, 3).half(),
            "zc_scene": th.zeros(4, 2, 3, 3).half(),
        },
        batch_size=4,
    )
    pairs, actions = clean_consistency_pairs(None, obs, th.ones(4, 6))
    assert pairs.batch_size[0] == 8 and actions.shape == (8, 6)
    assert (pairs["z_scene"][:4] == 0).all()
    assert (pairs["z_scene"][4:] == obs["z_scene"]).all()

    class Batch:
        observations = obs

    def actor(td):
        return td["z_scene"].float().flatten(1)[:, :6]

    sym = Symmetry(
        env=None,
        data_augmentation_func=clean_consistency_pairs,
        use_mirror_loss=True,
        mirror_loss_coeff=1.0,
    )
    loss = sym.compute_loss(actor, Batch(), 4)
    expected = (obs["z_scene"].float().flatten(1)[:, :6] ** 2).mean()
    assert th.isclose(loss, expected)


def test_camera_delay_gives_the_actor_the_maps_of_k_steps_ago():
    from aegis_gym.envs.camera_delay import CameraDelay

    env, _ = _fake_env("attention_pool", n=2)
    env._camera_delay = CameraDelay(num_envs=2, min_steps=2, max_steps=2, device="cpu")
    env._camera_delay.reset(th.arange(2))
    groups = ["z_scene", "z_tool_left", "z_tool_right"]
    seen = []
    for t in range(4):
        if t:
            env._camera_delay.advance()
        _, obs = _fake_env("attention_pool", n=2)  # new frames every step
        env.extras = {"observations": {}}
        td = env._format_rslrl_observations(env._build_agent_observations(obs))
        undelayed = env._camera_model(
            th.cat([obs[CAMERA_MODALITIES[c]] for c in env._cameras])
            .mul(255)
            .round()
            .to(th.uint8)
        ).chunk(3)
        seen.append([u.clone() for u in undelayed])
        src = max(t - 2, 0)  # the history starts at the first frame
        for group, z in zip(groups, seen[src], strict=True):
            th.testing.assert_close(td[group], z.to(td[group].dtype))
        assert td["policy"].shape == (2, 7)  # the TCP pose stays current
        assert not td["z_scene"].is_inference()


def test_camera_delay_is_off_by_default_and_on_the_real_robot():
    from aegis_gym.envs.reacher_vffe_env import (
        DEFAULT_CAMERA_ENCODER,
        build_camera_delay,
    )

    assert build_camera_delay(DEFAULT_CAMERA_ENCODER, 2, "cpu") is None
    assert build_camera_delay({}, 2, "cpu") is None  # a config stored before the option
    cfg = {"delay_steps": [0, 3]}
    delay = build_camera_delay(cfg, 2, "cpu")
    assert (delay.num_envs, delay.min_steps, delay.max_steps) == (2, 0, 3)
    assert build_camera_delay(cfg, 2, "cpu", is_real_robot=True) is None
    with pytest.raises(ValueError):
        build_camera_delay({"delay_steps": [1, 0]}, 2, "cpu")

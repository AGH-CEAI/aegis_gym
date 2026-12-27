from types import SimpleNamespace

import pytest
import torch as th
from tensordict import TensorDict

# the wrappers package imports cv2, provided by the container's system packages
pytest.importorskip("cv2")

from aegis_gym.config.types import (
    IMAGE_MODALITIES,
    CutoutCfg,
    EnergyChainCfg,
    GlareCfg,
    ImageAugCfg,
)
from aegis_gym.envs.base_env import StepReturn
from aegis_gym.envs.wrappers import VisionAugEnvWrapper

NUM_ENVS = 64
RES = (16, 16)


def _aug_with(**parts) -> ImageAugCfg:
    """Only the given parts, the other augmentations off."""
    off = dict.fromkeys(
        (
            "brightness_jitter",
            "contrast_jitter",
            "gaussian_noise_std",
            "gamma_range",
            "channel_jitter",
            "blur_prob",
        ),
        0.0,
    )
    return ImageAugCfg(enabled=True, cutout=CutoutCfg(prob=0.0), **off, **parts)


def _wrapper(cfg: ImageAugCfg) -> VisionAugEnvWrapper:
    env = SimpleNamespace(num_envs=NUM_ENVS, device=th.device("cpu"), _scene=None)
    return VisionAugEnvWrapper(
        env=env, cfg_image_aug=cfg, cfg_env=SimpleNamespace(image_resolution=RES)
    )


def _images(value: float = 0.5) -> TensorDict:
    return TensorDict(
        {m.value: th.full((NUM_ENVS, 3, *RES), value) for m in IMAGE_MODALITIES},
        batch_size=[NUM_ENVS],
    )


def _chain_wrapper(**cfg) -> VisionAugEnvWrapper:
    """The camera at the origin looks down (90 deg, 1 m away: 2 m wide); the chain from the left to the right through the centre."""
    links = {"start_links": ["forearm_link"], "end_links": ["wrist_3_link"]}
    wrapper = _wrapper(_aug_with(energy_chain=EnergyChainCfg(**links | cfg)))
    wrapper._env.get_robot_link_positions = lambda names: th.tensor(
        [[-0.75, 0.0, -1.0], [0.75, 0.0, -1.0]]
    ).expand(NUM_ENVS, 2, 3)
    wrapper._env.get_camera_view = lambda camera: (
        th.eye(4).expand(NUM_ENVS, 4, 4),
        90.0,
        RES,
    )
    return wrapper


def test_the_energy_chain_joins_the_links_and_swings():
    wrapper = _chain_wrapper(prob=1.0)
    prof = wrapper._aug_profile
    prof["chain_offset"][:] = prof["chain_bulge"][:] = 0.0
    prof["chain_width"][:], prof["chain_value"][:] = 2, 0.1
    prof["chain_phase"][:] = 0.0
    prof["chain_frequency"][:] = th.pi / 2
    prof["chain_swing"][:] = th.tensor([0.0, -0.5, 0.0])  # down the image

    straight = wrapper._augment(_images())["cam_scene"][0, 0] == 0.1
    assert straight.nonzero()[:, 0].min() >= 7 and straight.nonzero()[:, 0].max() <= 9
    assert straight.any(dim=0)[2:14].all()  # without gaps between the links

    wrapper._episode_steps[:] = 1  # a quarter of the period: the largest swing
    bent = wrapper._augment(_images())["cam_scene"][0, 0] == 0.1
    # the middle by 0.5 m = 1/4 of the image, the ends stay at the links
    middle = bent[:, 8].nonzero().float().mean()
    assert middle == pytest.approx(12, abs=1.0)
    assert bent[:, 2].nonzero().float().mean() < 10


def test_the_energy_chain_only_on_its_cameras_and_with_prob_0_none():
    on = _chain_wrapper(prob=1.0, width=[4, 6])._augment(_images())
    off = _chain_wrapper(prob=0.0)._augment(_images())
    assert (on["cam_tool_left"] == 0.5).all() and (on["cam_scene"] < 0.2).any()
    assert all((off[m.value] == 0.5).all() for m in IMAGE_MODALITIES)


def test_glare_is_constant_over_the_episode_and_redrawn_after_it():
    wrapper = _wrapper(_aug_with(glare=GlareCfg(prob=1.0)))
    first = wrapper._augment(_images())["cam_scene"]
    assert th.equal(first, wrapper._augment(_images())["cam_scene"])
    assert (wrapper._augment(_images())["cam_tool_left"] == 0.5).all()
    assert (first.flatten(1).std(dim=1) > 0).all()

    wrapper._resample_aug_profile(th.tensor([0]))
    second = wrapper._augment(_images())["cam_scene"]
    assert not th.equal(first[0], second[0]) and th.equal(first[1:], second[1:])


def test_glare_grooves_are_dark_rows_of_the_background():
    cfg = GlareCfg(prob=1.0, patch=[0.0, 0.0], streaks=[0.0, 0.0], background_share=0.5)
    out = _wrapper(_aug_with(glare=cfg))._augment(_images())["cam_scene"]
    assert (out[:, :, 8:] == 0.5).all()
    assert (out[:, :, :8].amin(dim=(1, 2, 3)) < 0.5).all() and (out <= 0.5).all()
    assert (out == out[..., :1]).all()  # the same over the width


def test_glare_streaks_stay_above_the_table():
    cfg = GlareCfg(prob=1.0, patch=[0.0, 0.0], background_share=0.5)
    out = _wrapper(_aug_with(glare=cfg))._augment(_images())["cam_scene"]
    assert (out[:, :, 8:] == 0.5).all() and (out[:, :, :8] != 0.5).any()


def test_the_ended_episodes_get_a_new_augmentation():
    wrapper = _wrapper(_aug_with(glare=GlareCfg(prob=1.0)))
    dones = th.zeros(NUM_ENVS, dtype=th.bool)
    dones[3] = True
    wrapper._env.step = lambda actions: StepReturn(None, None, dones, {})
    before = wrapper._augment(_images())["cam_scene"]

    wrapper.step(th.zeros(NUM_ENVS, 2))

    after = wrapper._augment(_images())["cam_scene"]
    changed = (before != after).flatten(1).any(dim=1)
    assert changed.nonzero().flatten().tolist() == [3]
    assert wrapper._episode_steps[3] == 0 and wrapper._episode_steps[4] == 1


def test_the_observations_are_augmented_once():
    wrapper = _wrapper(_aug_with(glare=GlareCfg(prob=1.0)))
    wrapper._env.get_modality_observations = lambda modalities=None: _images()
    wrapper._build_agent_observations = lambda obs: obs
    wrapper._format_rslrl_observations = lambda obs: obs

    seen = wrapper.get_observations()["cam_scene"]

    assert th.equal(seen, wrapper._augment(_images())["cam_scene"])

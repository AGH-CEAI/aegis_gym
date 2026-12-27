from types import SimpleNamespace

import pytest
import torch as th
from tensordict import TensorDict

import aegis_gym.config  # noqa: F401
from aegis_gym.config.types import (
    IMAGE_MODALITIES,
    ArmDistractorCfg,
    CameraDropoutCfg,
    CutoutCfg,
    EnergyChainCfg,
    GlareCfg,
    ImageAugCfg,
    TargetOcclusionCfg,
)
from aegis_gym.envs.wrappers import VisionAugEnvWrapper

NUM_ENVS = 64
RES = (16, 16)


def _no_photometric(
    camera_dropout: CameraDropoutCfg | None = None, **cutout
) -> ImageAugCfg:
    """Only the cut-out, the other augmentations off."""
    return ImageAugCfg(
        enabled=True,
        per_episode_aug=True,
        brightness_jitter=0.0,
        contrast_jitter=0.0,
        gaussian_noise_std=0.0,
        gamma_range=0.0,
        channel_jitter=0.0,
        blur_prob=0.0,
        cutout=CutoutCfg(**({"prob": 0.0} | cutout)),
        camera_dropout=camera_dropout or CameraDropoutCfg(),
    )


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


def test_cutout_boxes_are_black_and_stay_within_the_drawn_sizes():
    wrapper = _wrapper(_no_photometric(prob=1.0, min_size=3, max_size=5))

    out = wrapper._augment(_images())

    covered = (out[IMAGE_MODALITIES[0].value] == 0.0).all(dim=1).sum(dim=(1, 2))
    assert ((covered >= 9) & (covered <= 25)).all()


def test_cutout_is_off_with_prob_0_and_on_in_every_env_with_prob_1():
    off = _wrapper(_no_photometric(prob=0.0, max_size=8))._augment(_images())
    on = _wrapper(_no_photometric(prob=1.0, max_size=8))._augment(_images())

    assert (off[IMAGE_MODALITIES[0].value] == 0.5).all()
    assert (on[IMAGE_MODALITIES[0].value] == 0.0).flatten(1).any(dim=1).all()


def test_boxes_larger_than_half_the_image_fit_in_it():
    wrapper = _wrapper(_no_photometric(prob=1.0, min_size=12, max_size=16))

    out = wrapper._augment(_images())

    covered = (
        (out[IMAGE_MODALITIES[0].value] == 0.0).all(dim=1).float().mean(dim=(1, 2))
    )
    assert (covered >= 144 / 256).all()


def test_several_boxes_per_image():
    one = _wrapper(_no_photometric(prob=1.0, min_size=2, max_size=2, count=1))._augment(
        _images()
    )
    many = _wrapper(
        _no_photometric(prob=1.0, min_size=2, max_size=2, count=6)
    )._augment(_images())

    def covered(out):
        return (
            (out[IMAGE_MODALITIES[0].value] == 0.0)
            .all(dim=1)
            .sum(dim=(1, 2))
            .float()
            .mean()
        )

    assert covered(many) > 2 * covered(one)


def test_the_boxes_are_the_same_on_all_cameras_unless_per_camera():
    shared = _wrapper(_no_photometric(prob=1.0, max_size=8))._augment(_images())
    own = _wrapper(_no_photometric(prob=1.0, max_size=8, per_camera=True))._augment(
        _images()
    )

    first, second = (m.value for m in IMAGE_MODALITIES[:2])
    assert th.equal(shared[first], shared[second])
    assert not th.equal(own[first], own[second])


def test_the_boxes_last_the_episode_until_resampled():
    wrapper = _wrapper(_no_photometric(prob=1.0, max_size=8))
    key = IMAGE_MODALITIES[0].value

    first = wrapper._augment(_images())[key]
    again = wrapper._augment(_images())[key]
    wrapper.resample_augmentation()
    redrawn = wrapper._augment(_images())[key]

    assert th.equal(first, again)
    assert not th.equal(first, redrawn)


def test_color_fill_paints_a_solid_colour_per_box():
    wrapper = _wrapper(_no_photometric(prob=1.0, min_size=4, max_size=4, fill="color"))

    out = wrapper._augment(_images())[IMAGE_MODALITIES[0].value]

    changed = (out != 0.5).any(dim=1)  # [N, H, W]
    colors = wrapper._aug_profile["cutout_color"][:, 0, 0]  # [N, 3]
    for i in range(NUM_ENVS):
        assert th.allclose(
            out[i][:, changed[i]], colors[i][:, None].expand(3, int(changed[i].sum()))
        )


def test_noise_fill_changes_every_frame():
    wrapper = _wrapper(_no_photometric(prob=1.0, min_size=8, max_size=8, fill="noise"))
    key = IMAGE_MODALITIES[0].value

    first, second = wrapper._augment(_images())[key], wrapper._augment(_images())[key]

    assert not th.equal(first, second)
    assert th.equal(first == 0.5, second == 0.5)  # the same boxes


def test_unknown_fill_is_rejected():
    wrapper = _wrapper(_no_photometric(prob=1.0, fill="checkerboard"))

    with pytest.raises(ValueError, match="checkerboard"):
        wrapper._augment(_images())


def test_an_auto_reset_episode_gets_new_boxes_the_others_keep_theirs():
    wrapper = _wrapper(_no_photometric(prob=1.0, max_size=8))
    dones = th.zeros(NUM_ENVS, dtype=th.bool)
    dones[0] = True
    wrapper._env.step = lambda actions: (None, None, dones, {})
    before = {k: v.clone() for k, v in wrapper._aug_profile.items()}

    wrapper.step(th.zeros(NUM_ENVS, 2))

    corners = ("cutout_y", "cutout_x", "cutout_h", "cutout_w")
    assert any(not th.equal(before[k][0], wrapper._aug_profile[k][0]) for k in corners)
    assert all(th.equal(before[k][1:], wrapper._aug_profile[k][1:]) for k in before)


def _dropout_wrapper(**dropout) -> VisionAugEnvWrapper:
    wrapper = _wrapper(
        _no_photometric(camera_dropout=CameraDropoutCfg(prob=1.0, **dropout))
    )
    wrapper._env.step = lambda actions: (
        None,
        None,
        th.zeros(NUM_ENVS, dtype=th.bool),
        {},
    )
    return wrapper


def _steps(wrapper: VisionAugEnvWrapper, n: int) -> None:
    for _ in range(n):
        wrapper.step(th.zeros(NUM_ENVS, 2))


def test_a_dropped_camera_is_black_for_the_whole_episode():
    wrapper = _dropout_wrapper()
    _steps(wrapper, 5)

    out = wrapper._augment(_images())

    assert all((out[m.value] == 0.0).all() for m in IMAGE_MODALITIES)


def test_no_camera_drops_with_prob_0():
    wrapper = _wrapper(_no_photometric(camera_dropout=CameraDropoutCfg(prob=0.0)))

    out = wrapper._augment(_images())

    assert all((out[m.value] == 0.5).all() for m in IMAGE_MODALITIES)


def test_a_drop_segment_starts_and_ends_on_its_steps():
    wrapper = _dropout_wrapper(max_start_steps=0, min_steps=3, max_steps=3)
    key = IMAGE_MODALITIES[0].value
    seen = []
    for _ in range(5):
        seen.append(bool((wrapper._augment(_images())[key] == 0.0).all()))
        _steps(wrapper, 1)

    assert seen == [True, True, True, False, False]


def test_a_drop_segment_starts_no_earlier_than_its_min_start():
    wrapper = _dropout_wrapper(
        min_start_steps=2, max_start_steps=2, min_steps=2, max_steps=2
    )
    key = IMAGE_MODALITIES[0].value
    seen = []
    for _ in range(6):
        seen.append(bool((wrapper._augment(_images())[key] == 0.0).all()))
        _steps(wrapper, 1)

    assert seen == [False, False, True, True, False, False]


def test_a_new_episode_restarts_the_drop_clock():
    wrapper = _dropout_wrapper(max_start_steps=0, min_steps=2, max_steps=2)
    key = IMAGE_MODALITIES[0].value
    _steps(wrapper, 4)
    assert (wrapper._augment(_images())[key] == 0.5).all()

    wrapper.resample_augmentation()

    assert (wrapper._augment(_images())[key] == 0.0).all()


def test_color_fill_is_one_solid_colour_per_camera():
    wrapper = _dropout_wrapper(fill="color")

    out = wrapper._augment(_images())

    for i, m in enumerate(IMAGE_MODALITIES):
        colors = wrapper._aug_profile["dropout_color"][:, i]
        assert th.allclose(
            out[m.value], colors[:, :, None, None].expand_as(out[m.value])
        )


def test_freeze_repeats_the_last_image_before_the_drop():
    wrapper = _dropout_wrapper(
        max_start_steps=2, min_steps=0, max_steps=0, fill="freeze"
    )
    wrapper._aug_profile["dropout_start"][:] = 2
    key = IMAGE_MODALITIES[0].value
    frames = []
    for value in (0.1, 0.2, 0.3, 0.4):
        frames.append(wrapper._augment(_images(value))[key])
        _steps(wrapper, 1)

    assert th.allclose(frames[1], th.full_like(frames[1], 0.2))
    assert th.allclose(frames[2], frames[1]) and th.allclose(frames[3], frames[1])


def test_mixed_fill_draws_each_kind_and_keeps_it_over_the_drop():
    wrapper = _dropout_wrapper(fill="mixed")
    key = IMAGE_MODALITIES[0].value

    first, second = (wrapper._augment(_images())[key].flatten(2) for _ in range(2))

    flat = (first == first[..., :1]).all(dim=-1).all(dim=-1)
    black = (first == 0.0).all(dim=-1).all(dim=-1)
    assert black.any() and (flat & ~black).any() and (~flat).any()
    assert th.equal(first[flat], second[flat])
    assert not th.equal(first[~flat], second[~flat])


def test_mixed_freeze_repeats_the_last_image_only_for_the_frozen_envs():
    wrapper = _dropout_wrapper(
        min_start_steps=1,
        max_start_steps=1,
        min_steps=2,
        max_steps=2,
        fill="mixed_freeze",
    )
    key = IMAGE_MODALITIES[0].value
    frames = []
    for value in (0.2, 0.4, 0.6, 0.8):
        frames.append(wrapper._augment(_images(value))[key].clone())
        _steps(wrapper, 1)

    frozen = wrapper._aug_profile["dropout_kind"][:, 0] == 3
    assert frozen.any() and not frozen.all()
    assert th.allclose(frames[1][frozen], frames[0][frozen])
    assert th.allclose(frames[2][frozen], frames[0][frozen])
    changed = (frames[1] - frames[0]).abs().flatten(1).max(dim=1).values > 1e-6
    assert changed[~frozen].all()
    assert (frames[0] == 0.2).all() and (frames[3] == 0.8).all()


def test_exposure_fill_scales_the_image_out_of_its_usual_range():
    wrapper = _dropout_wrapper(fill="exposure")
    key = IMAGE_MODALITIES[0].value

    out = wrapper._augment(_images(0.5))[key]

    brightness = out.mean(dim=(1, 2, 3))
    assert ((brightness < 0.25) | (brightness > 0.75)).all()
    assert (brightness < 0.25).any() and (brightness > 0.75).any()
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_unknown_dropout_fill_is_rejected():
    wrapper = _dropout_wrapper(fill="checkerboard")

    with pytest.raises(ValueError, match="checkerboard"):
        wrapper._augment(_images())


def test_only_the_listed_cameras_drop():
    wrapper = _wrapper(
        _no_photometric(
            camera_dropout=CameraDropoutCfg(prob=1.0, cameras=["cam_scene"])
        )
    )

    out = wrapper._augment(_images())

    assert (out["cam_scene"] == 0.0).all()
    assert all(
        (out[m.value] == 0.5).all() for m in IMAGE_MODALITIES if m.value != "cam_scene"
    )


def _distractor_wrapper(**cfg) -> VisionAugEnvWrapper:
    """A camera at the origin looking along -z (fov 90 deg), the anchor link 1 m in front of it."""
    aug = _no_photometric()
    aug = ImageAugCfg(
        **{f: getattr(aug, f) for f in aug.__slots__}
        | {"arm_distractors": ArmDistractorCfg(**cfg)}
    )
    wrapper = _wrapper(aug)
    wrapper._env.get_robot_link_positions = lambda links: th.tensor(
        [0.0, 0.0, -1.0]
    ).expand(NUM_ENVS, len(links), 3)
    wrapper._env.get_camera_view = lambda camera: (
        th.eye(4).expand(NUM_ENVS, 4, 4),
        90.0,
        RES,
    )
    prof = wrapper._aug_profile
    prof["distr_offset"][:] = 0.0
    prof["distr_segment"][:] = th.tensor(
        [0.5, 0.0, 0.0]
    )  # to the right, 1/4 of the image
    prof["distr_width"][:] = 2
    prof["distr_value"][:] = 0.1
    return wrapper


def test_an_arm_distractor_is_a_segment_from_the_projected_link():
    wrapper = _distractor_wrapper(prob=1.0, links=["wrist_1_link"])

    out = wrapper._augment(_images())["cam_scene"][0, 0]  # [H, W]

    painted = (out == 0.1).nonzero()
    assert painted[:, 0].min() >= 7 and painted[:, 0].max() <= 9  # the centre rows
    # from the centre (8) to the right (12), with the round caps of the 1 px radius
    assert painted[:, 1].min() == 7 and painted[:, 1].max() == 13
    assert (out[:, :7] == 0.5).all()


def test_arm_distractors_only_on_their_cameras_and_with_prob_0_none():
    on = _distractor_wrapper(prob=1.0)._augment(_images())
    off = _distractor_wrapper(prob=0.0)._augment(_images())

    assert (on["cam_tool_left"] == 0.5).all() and (on["cam_scene"] == 0.1).any()
    assert all((off[m.value] == 0.5).all() for m in IMAGE_MODALITIES)


def _aug_with(**parts) -> ImageAugCfg:
    aug = _no_photometric()
    return ImageAugCfg(**{f: getattr(aug, f) for f in aug.__slots__} | parts)


def _chain_wrapper(**cfg) -> VisionAugEnvWrapper:
    """The camera of `_distractor_wrapper()`; the chain from the left to the right through the centre."""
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


def test_step_resampling_draws_new_boxes_every_step():
    per_step = _wrapper(_no_photometric(prob=1.0, max_size=8, resample="step"))
    per_episode = _wrapper(_no_photometric(prob=1.0, max_size=8))
    for w in (per_step, per_episode):
        w._env.step = lambda actions: (
            None,
            None,
            th.zeros(NUM_ENVS, dtype=th.bool),
            {},
        )
    key = IMAGE_MODALITIES[0].value

    frames = {}
    for name, w in (("step", per_step), ("episode", per_episode)):
        first = w._augment(_images())[key]
        w.step(th.zeros(NUM_ENVS, 2))
        frames[name] = (first, w._augment(_images())[key])

    assert not th.equal(*frames["step"])
    assert th.equal(*frames["episode"])


def _target_wrapper(**cfg) -> VisionAugEnvWrapper:
    """A camera at the origin looking along -z (fov 90 deg), the goal 1 m in front of it (the image centre)."""
    aug = _no_photometric()
    aug = ImageAugCfg(
        **{f: getattr(aug, f) for f in aug.__slots__}
        | {
            "target_occlusion": TargetOcclusionCfg(
                **({"fill": "black", "size": [4, 4], "offset": 0} | cfg)
            )
        }
    )
    wrapper = _wrapper(aug)
    wrapper._env.goal_pose = th.tensor([0.0, 0.0, -1.0]).expand(NUM_ENVS, 3)
    wrapper._env.get_camera_view = lambda camera: (
        th.eye(4).expand(NUM_ENVS, 4, 4),
        90.0,
        RES,
    )
    wrapper._env.step = lambda actions: (
        None,
        None,
        th.zeros(NUM_ENVS, dtype=th.bool),
        {},
    )
    return wrapper


def test_the_target_box_covers_the_goal_projection():
    out = _target_wrapper(prob=1.0)._augment(_images())["cam_scene"][:, 0]  # [N, H, W]

    covered = (out == 0.0).nonzero()
    assert (
        covered[:, 1].min() >= 6 and covered[:, 1].max() <= 10
    )  # rows around the centre (8)
    assert covered[:, 2].min() >= 6 and covered[:, 2].max() <= 10
    assert (out == 0.0).flatten(1).any(dim=1).all()  # every env
    assert (out[:, :5] == 0.5).all()


def test_the_target_box_only_on_its_cameras_with_its_window_and_needs_a_goal():
    on = _target_wrapper(prob=1.0)._augment(_images())
    assert (on["cam_tool_left"] == 0.5).all() and (on["cam_scene"] == 0.0).any()
    assert all(
        (_target_wrapper(prob=0.0)._augment(_images())[m.value] == 0.5).all()
        for m in IMAGE_MODALITIES
    )

    windowed = _target_wrapper(prob=1.0, max_start_steps=0, min_steps=2, max_steps=2)
    seen = []
    for _ in range(4):
        seen.append(bool((windowed._augment(_images())["cam_scene"] == 0.0).any()))
        windowed.step(th.zeros(NUM_ENVS, 2))
    assert seen == [True, True, False, False]

    no_goal = _wrapper(
        ImageAugCfg(
            **{f: getattr(_no_photometric(), f) for f in _no_photometric().__slots__}
            | {"target_occlusion": TargetOcclusionCfg(prob=1.0)}
        )
    )
    assert all(
        (no_goal._augment(_images())[m.value] == 0.5).all() for m in IMAGE_MODALITIES
    )


def test_per_episode_photometric_aug_is_constant_within_episode_and_changes_on_resample():
    cfg = ImageAugCfg(
        enabled=True,
        per_episode_aug=True,
        brightness_jitter=0.4,
        contrast_jitter=0.4,
        gaussian_noise_std=0.0,
        gamma_range=0.4,
        channel_jitter=0.2,
        blur_prob=0.0,
    )
    wrapper = _wrapper(cfg)
    wrapper.resample_augmentation()
    key = IMAGE_MODALITIES[0].value
    # Non-uniform image so contrast and gamma have visible effect
    base_im = (
        th.linspace(0.2, 0.8, RES[0] * RES[1])
        .view(1, 1, *RES)
        .expand(NUM_ENVS, 3, *RES)
        .clone()
    )
    td1 = TensorDict(
        {m.value: base_im.clone() for m in IMAGE_MODALITIES}, batch_size=[NUM_ENVS]
    )
    td2 = TensorDict(
        {m.value: base_im.clone() for m in IMAGE_MODALITIES}, batch_size=[NUM_ENVS]
    )

    first = wrapper._augment(td1)[key]
    second = wrapper._augment(td2)[key]
    assert th.equal(first, second)

    wrapper.resample_augmentation()
    td3 = TensorDict(
        {m.value: base_im.clone() for m in IMAGE_MODALITIES}, batch_size=[NUM_ENVS]
    )
    after_resample = wrapper._augment(td3)[key]
    assert not th.equal(first, after_resample)


def test_freeze_does_not_leak_previous_episode_frame_after_reset():
    wrapper = _dropout_wrapper(
        max_start_steps=2, min_steps=0, max_steps=0, fill="freeze"
    )
    wrapper._aug_profile["dropout_start"][:] = 2
    key = IMAGE_MODALITIES[0].value

    # Episode 1 records frame value 0.8
    wrapper._augment(_images(0.8))
    _steps(wrapper, 1)

    # Episode 2 resets and starts immediately dropped (start == 0): must not show 0.8
    wrapper.resample_augmentation()
    wrapper._aug_profile["dropout_start"][:] = 0
    out = wrapper._augment(_images(0.3))[key]
    assert (out == 0.0).all()


def test_cutouts_use_width_height_order_for_nonsquare_resolution():
    # image_resolution follows (W, H) across aegis_gym envs
    env = SimpleNamespace(num_envs=NUM_ENVS, device=th.device("cpu"), _scene=None)
    cfg = _no_photometric(prob=1.0, min_size=12, max_size=24)
    wrapper = VisionAugEnvWrapper(
        env=env, cfg_image_aug=cfg, cfg_env=SimpleNamespace(image_resolution=(24, 12))
    )
    assert (wrapper._aug_profile["cutout_h"] <= 12).all()
    assert (wrapper._aug_profile["cutout_w"] <= 24).all()
    assert (wrapper._aug_profile["cutout_w"] > 12).any()

    im = TensorDict(
        {m.value: th.full((NUM_ENVS, 3, 12, 24), 0.5) for m in IMAGE_MODALITIES},
        batch_size=[NUM_ENVS],
    )
    out = wrapper._augment(im)[IMAGE_MODALITIES[0].value]
    assert out.shape == (NUM_ENVS, 3, 12, 24)
    assert (out == 0.0).any()


def test_get_observations_applies_augmentation_once():
    wrapper = _wrapper(_no_photometric(prob=1.0, max_size=4))
    wrapper._env.get_modality_observations = lambda modalities=None: _images()
    wrapper._env._build_agent_observations = lambda obs: obs
    wrapper._env._format_rslrl_observations = lambda obs: obs

    calls = 0
    orig = wrapper._augment

    def spy(obs):
        nonlocal calls
        calls += 1
        return orig(obs)

    wrapper._augment = spy
    wrapper.get_observations()
    assert calls == 1

import torch as th

from eval import camera_blackout_aug, parse_blackout_segment, run_eval

NUM_ENVS = 2


class _Env:
    num_envs = NUM_ENVS

    def __init__(self):
        self.actions: list[th.Tensor] = []

    def step(self, actions: th.Tensor):
        self.actions.append(actions)
        return th.zeros(NUM_ENVS, 3), th.ones(NUM_ENVS), th.zeros(NUM_ENVS), {}


def test_run_eval_steps_the_policy_without_the_autograd_graph():
    env = _Env()
    weight = th.ones(3, 2, requires_grad=True)
    modes = []

    def policy(obs: th.Tensor) -> th.Tensor:
        modes.append(th.is_inference_mode_enabled())
        return obs @ weight

    metrics = run_eval(
        env=env,
        policy=policy,
        max_steps=4,
        obs=th.zeros(NUM_ENVS, 3),
        device=th.device("cpu"),
    )

    assert modes == [True] * 4
    assert not any(a.requires_grad for a in env.actions)
    assert metrics["mean_reward"] == 4.0
    assert metrics["mean_episode_length"] == 4.0


def test_the_eval_tee_colour_takes_a_palette_name_or_rgb():
    import pytest

    from eval import parse_tee_color

    assert parse_tee_color("green") == ("green", (0.1, 0.6, 0.15))
    assert parse_tee_color("black") == ("black", (0.02, 0.02, 0.02))
    assert parse_tee_color("0.5,0.25,1") == ("rgb0.5_0.25_1", (0.5, 0.25, 1.0))
    with pytest.raises(ValueError, match="eval-tee-color"):
        parse_tee_color("1.5,0,0")
    with pytest.raises(ValueError, match="eval-tee-color"):
        parse_tee_color("red")


def test_the_eval_tee_colour_overrides_the_env_and_switches_off_its_randomization():
    from types import SimpleNamespace

    from aegis_gym.config.types import ExpConfig
    from aegis_gym.config.types.domain_randomization import DomainRandomizationCfg
    from eval import apply_eval_tee_color

    # the configs are frozen dataclasses: the DR one is real, the others aren't touched
    orig_env_dict = {
        "tee_color": [0.02, 0.02, 0.02],
        "tee_render_color": [0.02, 0.02, 0.02],
    }
    cfg = ExpConfig(
        logger_cfg=None,
        rl_cfg=None,
        bc_cfg=None,
        env_cfg=SimpleNamespace(env_specific_dict=orig_env_dict),
        robot_cfg=None,
        dr_cfg=DomainRandomizationCfg.from_dict({"object_color": {"enabled": True}}),
        debug_cfg=None,
        args=None,
    )
    evaluated, name = apply_eval_tee_color(cfg, "green")
    assert name == "green"
    assert evaluated.env_cfg.env_specific_dict["tee_color"] == [0.1, 0.6, 0.15]
    # The render colour stays as in training (only a warning for a dark one)
    assert evaluated.env_cfg.env_specific_dict["tee_render_color"] == [0.02, 0.02, 0.02]
    # Original env_specific_dict is not mutated in-place (ProxyDictPreWrite safety)
    assert orig_env_dict["tee_color"] == [0.02, 0.02, 0.02]
    assert orig_env_dict["tee_render_color"] == [0.02, 0.02, 0.02]
    assert evaluated.dr_cfg.object_color.enabled is False
    assert evaluated.dr_cfg.image_aug == cfg.dr_cfg.image_aug


def test_the_blackout_segment_is_parsed_to_policy_steps_and_tagged():
    tag, steps = parse_blackout_segment("1,6,1,4", policy_dt=0.04)

    assert tag == "seg1-6s1-4s"
    assert steps == (25, 150, 25, 100)


def test_a_malformed_blackout_segment_is_rejected():
    for spec in ("1,6,1", "6,1,1,4", "1,6,4,1", "1,6,0,0"):
        try:
            parse_blackout_segment(spec, policy_dt=0.04)
        except ValueError:
            continue
        raise AssertionError(spec)


def test_the_blackout_aug_is_whole_episode_or_a_segment():
    whole = camera_blackout_aug("cam_scene", "black").camera_dropout
    seg = camera_blackout_aug(
        "cam_scene", "black", segment_steps=(25, 150, 25, 100)
    ).camera_dropout

    assert (whole.prob, whole.max_steps, whole.cameras) == (1.0, 0, ["cam_scene"])
    assert (seg.min_start_steps, seg.max_start_steps, seg.min_steps, seg.max_steps) == (
        25,
        150,
        25,
        100,
    )

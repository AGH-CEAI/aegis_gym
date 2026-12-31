import math

import pytest
import torch as th

from aegis_gym.aux.geom import transform_quat_by_quat
from aegis_gym.config import parse_arguments
from aegis_gym.runners.target_trials import box_yaw, run_target_trials, save_trials


def _pose(yaw: float) -> th.Tensor:
    q_yaw = th.tensor([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]])
    q = transform_quat_by_quat(q_yaw, th.tensor([[0.0, 1.0, 0.0, 0.0]]))
    return th.cat([th.tensor([[0.4, 0.1, 0.027]]), q], dim=-1)


class _Manipulator:
    def __init__(self, log):
        self.log = log

    def ctrl_go_to_home(self, envs_idx=None):
        self.log.append("home")


class _Env:
    """Succeeds from the 2nd step on for even seeds."""

    device = "cpu"

    def __init__(self):
        self.log = []
        self.manipulator = _Manipulator(self.log)

    def get_policy_dt(self):
        return 0.04

    def get_seeded_object_pose(self, seeds):
        return _pose(0.1 * seeds[0])

    def reset_seeded(self, envs_idx, seeds):
        self.log.append(f"reset {seeds[0]}")
        self.seed, self.steps = seeds[0], 0
        return th.zeros(1, 1)

    def step(self, actions):
        self.steps += 1
        ok = self.seed % 2 == 0 and self.steps >= 2
        self.tcp_pos_err = th.tensor([0.005 if ok else 0.03])
        self.tcp_rot_err = th.tensor([0.0])
        return th.zeros(1, 1), th.zeros(1), th.zeros(1), {"success": th.tensor([ok])}


@pytest.mark.parametrize("yaw", [-0.78, -0.2, 0.0, 0.5, 0.78])
def test_box_yaw_undoes_the_downward_flip(yaw):
    assert box_yaw(_pose(yaw)[0, 3:]) == pytest.approx(yaw, abs=1e-5)


def test_robot_is_home_before_the_operator_and_waits_for_the_answer(tmp_path):
    env, sent = _Env(), []
    answers = iter(["", "", "s", "q"])

    def ask(prompt):
        env.log.append("ask")
        return next(answers)

    rows = run_target_trials(
        env,
        policy=lambda obs: th.zeros(1, 6),
        seeds=[0, 1, 2, 3, 4],
        max_steps=3,
        ask=ask,
        send=lambda pose, label: sent.append(label),
    )
    assert env.log == [
        *["home", "ask", "reset 0"],
        *["home", "ask", "reset 1"],
        *["home", "ask", "home", "ask"],
    ]
    assert [r["success"] for r in rows] == [1.0, 0.0]
    assert rows[0]["first_success_s"] == pytest.approx(0.08)
    assert math.isnan(rows[1]["first_success_s"])
    assert sent[1] == "trial 2/5, seed 1" and len(sent) == 4
    save_trials(rows, tmp_path / "log" / "trials.csv")
    assert (tmp_path / "log" / "trials.csv").read_text().count("\n") == 3


def test_target_seeds_argument():
    assert parse_arguments(["", "--target-seeds", "3", "5"]).target_seeds == [3, 5]
